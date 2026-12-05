"""
LesionMetadataWindow — Julia port of the Slicer Lesion Text Extension annotation panel.

Architecture:
  - Reads annotation schema from extension/data/def.json  (20 questions, matches Python source)
  - Reads RadLex ontology from extension/data/RadLex.csv  (~45k terms, cached to 2000 for performance)
  - Renders a GLMakie Figure with per-question comboboxes (Menu) or textboxes
  - Persists annotations as JSON in ~/medeye3d_lesion_annotations.json
  - Exposes Observables for integration with the MedEye3d GLFW viewer channel

Usage:
    win = LesionMetadataWindow.create_metadata_window(
        active_lesion_id,   # Observable{String}
        lesion_ids,         # Observable{Vector{String}}
        ui_hooks            # Dict{Symbol,Observable}
    )

ui_hooks keys:
    :scroll      => Observable{Int}           — set ±1 to scroll a slice
    :windowing   => Observable{Tuple{Float32,Float32}} — (min,max) CT window
    :paint_val   => Observable{Int}           — 1=paint 0=erase
    :sync_lesion => Observable{Bool}          — trigger lesion sync
"""
module LesionMetadataWindow

using GLMakie
using Observables
using Rocket
using JSON
using HDF5
using Dates
using SQLite
using DBInterface
using ..MakieEvents
import ..SegmentationDisplay: synchronized_makie_renderloop, GLOBAL_OPENGL_LOCK
import ..SegmentationDisplay.MakieEventHandlers as _MEH
import ..LesionAssociation as LA
import ..LLMDictation
import ..EPSMAStructuredReport as ESR
import ..EPSMAReportWindow as ERW
import ..PriorReportWindow as PRW
import ..SegmentationDisplay.ReactOnMouseClickAndDrag as _ROMCAD
import ..XnatAuth
import ..XnatClient
import ..XnatPreloader
import ..XnatLoginWindow: open_xnat_login_window, close_xnat_login_window, is_login_window_open, login_tb_user_ref, login_tb_pass_ref

export create_metadata_window, display_metadata_window, get_active_lesion_db, get_mask_ids, lookup_anatomy, PRW,
       DEFAULT_SAVE_PATH,
       compute_lesion_suv_metrics, precompute_all_suv_metrics!, get_lesion_suv_metrics, _get_suv_max, _get_suv_mean, _get_suv_peak,
       load_metadata_presets, save_metadata_presets!, add_metadata_preset!,
       propagate_metadata_to_descendants!, find_linked_descendants, is_field_manually_set_in_lesion,
       _validate_or_repair_hdf5!, _select_healthy_local_h5_candidate

# Registry of all Menu widgets for global click-outside-to-close dismiss
const _ALL_MENUS = Makie.Menu[]
const _last_menu_filter_text = Dict{UInt64, String}()
const ALLOWED_XNAT_PROJECTS = String[
    "FDM_DPI-2024-7-KRN_Prostata_bimodal_PIPELINE",
    "FDM_DPI-2024-7-KRN_Prostata_bimodal",
    "FDM_DPI-2024-7-KRN_Lu177_PSMA_PIPELINE",
    "FDM_DPI-2024-7-KRN_Lu177_PSMA"
]

abstract type DBMessage end
struct SaveDBMessage <: DBMessage
    db::Dict
    global_app_state::Dict
    path_json::String
    path_hdf5::String
end
struct LoadDBMessage <: DBMessage
    path_json::String
    reply_channel::Channel{Dict}
    path_hdf5::String
    LoadDBMessage(path_json::String, reply_channel::Channel{Dict}, path_hdf5::String=DEFAULT_HDF5_PATH) = new(path_json, reply_channel, path_hdf5)
end

export create_metadata_window, load_annotations, save_annotations, load_annotations_hdf5, save_annotations_hdf5, persist_to_active_dataset_h5!, get_lesion_state, display_metadata_window, parse_lesion_id, focus_metadata_window!, compact_hdf5_lossless!

const _HDF5_MAGIC = UInt8[0x89, 0x48, 0x44, 0x46, 0x0d, 0x0a, 0x1a, 0x0a]

function _has_hdf5_magic(path::AbstractString)::Bool
    (!isfile(path) || islink(path) || filesize(path) <= 1024) && return false
    try
        open(path, "r") do io
            hdr = read(io, 8)
            return length(hdr) == 8 && hdr == _HDF5_MAGIC
        end
    catch
        return false
    end
end

function _clear_hdf5_consistency_flags!(path::AbstractString)::Bool
    h5clear_bin = Sys.which("h5clear")
    h5clear_bin === nothing && return false
    try
        run(pipeline(`$h5clear_bin -s $path`; stdout=devnull, stderr=devnull))
        return true
    catch
        return false
    end
end

"""
    _validate_or_repair_hdf5!(path; allow_h5clear=true) -> Bool

Verify that `path` is a readable non-empty HDF5 file (magic header + openable).
If opening fails due to stale libhdf5 write consistency flags (`status_flags != 0`
from an interrupted session) and `allow_h5clear` is true, clear flags with
`h5clear -s` under `_hdf5_io_lock` and re-test readability before returning.
"""
function _validate_or_repair_hdf5!(path::AbstractString; allow_h5clear::Bool=true)::Bool
    _has_hdf5_magic(path) || return false
    _can_open = () -> begin
        HDF5.h5open(path, "r") do f
            return haskey(f, "BASELINE") || !isempty(keys(f))
        end
    end
    try
        return lock(_MEH._hdf5_io_lock) do
            _can_open()
        end
    catch e
        err_str = sprint(showerror, e)
        is_dirty_flag = occursin("already open for write", err_str) || occursin("h5clear", err_str)
        if allow_h5clear && is_dirty_flag
            @warn "[XNAT-CACHE] Detected dirty HDF5 consistency flag in $path — attempting h5clear -s recovery..."
            repaired = lock(_MEH._hdf5_io_lock) do
                _clear_hdf5_consistency_flags!(path) || return false
                try
                    return _can_open()
                catch
                    return false
                end
            end
            if repaired
                @info "[XNAT-CACHE] Recovered dirty HDF5 cache cleanly via h5clear: $path"
                return true
            end
        end
        @warn "[XNAT-CACHE] Unreadable/corrupted HDF5 file $path: $err_str"
        return false
    end
end

"""
    _select_healthy_local_h5_candidate(repo_h5, cache_cands; allow_h5clear=true) -> Union{String, Nothing}

Rank `repo_h5` and `cache_cands` by `mtime`, validating each HDF5 before selecting
so an unopenable or corrupted cache file never masks a clean `repo_h5` or XNAT
re-download. Unrepairable cache files and their `.xnat_meta.json` sidecars are purged.
"""
function _select_healthy_local_h5_candidate(
    repo_h5::AbstractString,
    cache_cands::AbstractVector{<:AbstractString};
    allow_h5clear::Bool=true
)::Union{String, Nothing}
    raw_cands = String[]
    !isempty(repo_h5) && isfile(repo_h5) && !islink(repo_h5) && filesize(repo_h5) > 1024 && push!(raw_cands, String(repo_h5))
    for cand in cache_cands
        if isfile(cand) && !islink(cand) && filesize(cand) > 1024
            push!(raw_cands, String(cand))
        end
    end
    isempty(raw_cands) && return nothing

    # Check newest candidates first; purge unrepairable cache files so XNAT download can heal them
    for cand in sort(unique(raw_cands); by=mtime, rev=true)
        if _validate_or_repair_hdf5!(cand; allow_h5clear=allow_h5clear)
            return cand
        elseif cand != repo_h5
            @warn "[XNAT-CACHE] Removing corrupted cache HDF5 so clean source can be used: $cand"
            try rm(cand; force=true) catch; end
            try rm("$(cand).xnat_meta.json"; force=true) catch; end
        end
    end
    return nothing
end

function _read_hdf5_attrs_dict(obj)::Dict{String, Any}
    out = Dict{String, Any}()
    try
        ad = HDF5.attrs(obj)
        for ak in keys(ad)
            out[string(ak)] = ad[ak]
        end
    catch
    end
    return out
end

function _hdf5_attrs_equal(a::Dict{String, Any}, b::Dict{String, Any})::Bool
    keys(a) == keys(b) || return false
    for k in keys(a)
        isequal(a[k], b[k]) || return false
    end
    return true
end

function _collect_hdf5_manifest(file::HDF5.File)
    groups = Dict{String, Dict{String, Any}}()
    datasets = Dict{String, Any}()
    live_bytes = Ref{Int64}(0)

    groups["/"] = _read_hdf5_attrs_dict(file)

    function _walk(parent, prefix::String)
        for name in sort(collect(keys(parent)))
            full_path = prefix == "/" ? "/" * string(name) : prefix * "/" * string(name)
            obj = parent[name]
            if obj isa HDF5.Group
                groups[full_path] = _read_hdf5_attrs_dict(obj)
                _walk(obj, full_path)
            elseif obj isa HDF5.Dataset
                sb = Int64(HDF5.API.h5d_get_storage_size(obj.id))
                live_bytes[] += sb
                datasets[full_path] = (
                    dims = size(obj),
                    dtype = eltype(obj),
                    attrs = _read_hdf5_attrs_dict(obj),
                    storage_bytes = sb
                )
            end
        end
    end

    _walk(file, "/")
    return (groups=groups, datasets=datasets, live_bytes=live_bytes[])
end

function _verify_compacted_hdf5(src_path::AbstractString, dst_path::AbstractString, src_manifest)::Bool
    dst_manifest = HDF5.h5open(dst_path, "r") do f_dst
        _collect_hdf5_manifest(f_dst)
    end
    keys(src_manifest.groups) == keys(dst_manifest.groups) || return false
    for g in keys(src_manifest.groups)
        _hdf5_attrs_equal(src_manifest.groups[g], dst_manifest.groups[g]) || return false
    end
    keys(src_manifest.datasets) == keys(dst_manifest.datasets) || return false
    for (p, s_ds) in src_manifest.datasets
        d_ds = dst_manifest.datasets[p]
        s_ds.dims == d_ds.dims || return false
        s_ds.dtype == d_ds.dtype || return false
        _hdf5_attrs_equal(s_ds.attrs, d_ds.attrs) || return false
        (s_ds.storage_bytes > 0 && d_ds.storage_bytes <= 0) && return false
    end

    HDF5.h5open(src_path, "r") do f_src
        HDF5.h5open(dst_path, "r") do f_dst
            for (p, s_ds) in src_manifest.datasets
                rel = lstrip(p, '/')
                is_meta = startswith(p, "/_meta_/") || startswith(rel, "_meta_/")
                if is_meta || s_ds.storage_bytes <= 4 * 1024 * 1024
                    isequal(read(f_src[rel]), read(f_dst[rel])) || return false
                elseif !isempty(s_ds.dims) && all(>(0), s_ds.dims)
                    last_dim = s_ds.dims[end]
                    prefix_colons = ntuple(_ -> Colon(), length(s_ds.dims) - 1)
                    ds_src = f_src[rel]
                    ds_dst = f_dst[rel]
                    for sl in unique((1, cld(last_dim, 2), last_dim))
                        isequal(ds_src[prefix_colons..., sl], ds_dst[prefix_colons..., sl]) || return false
                    end
                end
            end
        end
    end
    return true
end

"""
    compact_hdf5_lossless!(h5_path; min_reclaim_ratio=0.15, min_reclaim_bytes=64*1024*1024, force=false)

Runs bit-for-bit lossless `h5repack` (without lossy filters) to reclaim unreferenced free-space
holes left by repeated `delete_object`/rewrite cycles, verifying all groups, attributes, dataset
shapes/dtypes, `_meta_/*` payloads, and datasets before atomically swapping `h5_path`.
"""
function compact_hdf5_lossless!(
    h5_path::AbstractString;
    min_reclaim_ratio::Float64=0.15,
    min_reclaim_bytes::Int64=Int64(64 * 1024 * 1024),
    force::Bool=false
)
    path_s = String(h5_path)
    if isempty(path_s) || !isfile(path_s)
        return (compacted=false, reason="missing", before_bytes=Int64(0), after_bytes=Int64(0), live_bytes=Int64(0))
    end
    h5repack_bin = Sys.which("h5repack")
    if h5repack_bin === nothing
        sz = Int64(filesize(path_s))
        return (compacted=false, reason="no_h5repack", before_bytes=sz, after_bytes=sz, live_bytes=sz)
    end

    disk_bytes, mt_before, src_manifest = lock(_MEH._hdf5_io_lock) do
        sz = Int64(filesize(path_s))
        mt = mtime(path_s)
        mf = HDF5.h5open(path_s, "r") do f
            _collect_hdf5_manifest(f)
        end
        (sz, mt, mf)
    end

    dead_bytes = max(Int64(0), disk_bytes - src_manifest.live_bytes)
    if !force && (dead_bytes < min_reclaim_bytes || (dead_bytes / max(1, disk_bytes)) < min_reclaim_ratio)
        return (compacted=false, reason="already_compact", before_bytes=disk_bytes, after_bytes=disk_bytes, live_bytes=src_manifest.live_bytes)
    end

    tmp_out = "$(path_s).repack.$(getpid())_$(round(Int, time() * 1000)).tmp"
    try
        run(pipeline(`$h5repack_bin $path_s $tmp_out`; stdout=devnull, stderr=devnull))
        if !isfile(tmp_out) || filesize(tmp_out) <= 1024
            return (compacted=false, reason="repack_failed", before_bytes=disk_bytes, after_bytes=disk_bytes, live_bytes=src_manifest.live_bytes)
        end
        after_bytes = Int64(filesize(tmp_out))
        if after_bytes >= disk_bytes
            return (compacted=false, reason="no_size_reduction", before_bytes=disk_bytes, after_bytes=disk_bytes, live_bytes=src_manifest.live_bytes)
        end
        ok_verify = try
            lock(_MEH._hdf5_io_lock) do
                _verify_compacted_hdf5(path_s, tmp_out, src_manifest)
            end
        catch e
            @warn "Lossless HDF5 compaction verification failed for $path_s: $e"
            false
        end
        if !ok_verify
            return (compacted=false, reason="verification_failed", before_bytes=disk_bytes, after_bytes=disk_bytes, live_bytes=src_manifest.live_bytes)
        end
        swapped = lock(_MEH._hdf5_io_lock) do
            if !isfile(path_s) || mtime(path_s) != mt_before || Int64(filesize(path_s)) != disk_bytes
                return false
            end
            mv(tmp_out, path_s; force=true)
            return true
        end
        if !swapped
            return (compacted=false, reason="concurrent_modification", before_bytes=disk_bytes, after_bytes=disk_bytes, live_bytes=src_manifest.live_bytes)
        end
        return (compacted=true, reason="ok", before_bytes=disk_bytes, after_bytes=after_bytes, live_bytes=src_manifest.live_bytes)
    catch e
        @warn "Lossless HDF5 compaction failed for $path_s: $e"
        return (compacted=false, reason="error", before_bytes=disk_bytes, after_bytes=disk_bytes, live_bytes=src_manifest.live_bytes)
    finally
        isfile(tmp_out) && (try rm(tmp_out; force=true) catch; end)
    end
end

# ── Skip no-op Observable updates (each avoided update saves ~1-5ms) ─────────
"""
    _set!(obs, val) — Set Observable only if value changed. Avoids Makie reactive cascade.
"""
@inline function _set!(obs::Observable, val)
    obs[] == val && return false
    obs[] = val
    return true
end
"""
    _set_menu!(menu, selection_val) — Set Menu selection only if changed.
"""
@inline function _set_menu!(menu, val)
    menu.selection[] == val && return
    menu.selection[] = val
end
"""
    _set_menu_idx!(menu, idx) — Set Menu i_selected only if changed.
"""
@inline function _set_menu_idx!(menu, idx::Integer)
    opts = menu.options[]
    val = (idx >= 1 && idx <= length(opts)) ? opts[idx] : nothing
    
    if menu.i_selected[] != idx
        menu.i_selected[] = idx
    end
    if menu.selection[] != val
        menu.selection[] = val
    end
end

"""
    _set_menu_selection_string!(menu, val; all_opts=nothing)

Safely select string `val` in `menu`.
If `val` is empty (or whitespace), selects the empty option `""`. If no empty option exists,
prepends `""` at index 1 and selects it.
If `val` is non-empty:
- If `val` is in `menu.options[]`, selects its index.
- If not in `menu.options[]`, inserts `val` while ensuring `""` is preserved at index 1
  (inserting at index 2 if index 1 is `""`), and selects it.
This ensures subsequent resets to `""` will always resolve to `""`, never mistakenly
selecting `val` for subsequent lesions!
"""
function _set_menu_selection_string!(menu::Makie.Menu, val::Union{AbstractString, Nothing}; all_opts=nothing)
    v_clean = val === nothing ? "" : String(strip(val))
    opts = copy(menu.options[])
    
    if isempty(v_clean)
        empty_idx = findfirst(opt -> isempty(strip(string(opt))), opts)
        if empty_idx !== nothing
            _set_menu_idx!(menu, empty_idx)
        else
            new_opts = vcat([""], opts)
            menu.options[] = new_opts
            _set_menu_idx!(menu, 1)
        end
        return
    end

    idx = findfirst(==(v_clean), opts)
    if idx !== nothing
        _set_menu_idx!(menu, idx)
    else
        empty_idx = findfirst(opt -> isempty(strip(string(opt))), opts)
        if empty_idx == 1
            new_opts = vcat([opts[1], v_clean], opts[2:end])
            menu.options[] = new_opts
            _set_menu_idx!(menu, 2)
        else
            new_opts = vcat([v_clean], opts)
            menu.options[] = new_opts
            _set_menu_idx!(menu, 1)
        end
        if all_opts !== nothing && all_opts isa Observable
            if !(v_clean in all_opts[])
                all_opts[] = vcat(all_opts[], [v_clean])
            end
        end
    end
end
export current_has_expert_edits, current_seg_origin, mark_expert_correction!, mark_prompt_segmentation!, mark_reverted_to_ai!, request_autosave, get_lesion_has_expert_edits, get_lesion_segmentation_origin, _current_user

"""
    _format_lesion_display_name(lid, base_anat, side="") -> (clean_organ, full_name, display_name)

Format a canonical display name `"\$lid: \$full_name"` from `base_anat` and optional `side`,
ignoring placeholder sides (`""`, `"None"`, `"NA"`, `"N/A"`) and avoiding duplicated `(Left)`/`(Right)` tokens.
"""
function _format_lesion_display_name(lid::Int, base_anat::AbstractString, side::AbstractString="")::Tuple{String, String, String}
    raw_clean = strip(replace(string(base_anat), r"\s*\(UBERON\)\s*" => ""))
    isempty(raw_clean) && return ("", "", string(lid))
    clean_name = titlecase(replace(raw_clean, "_" => " "))
    s = strip(string(side))
    s_lc = lowercase(s)
    has_valid_side = !isempty(s) && !(s_lc in ("none", "na", "n/a"))
    full_name = if has_valid_side
        if occursin(r"\s*\((Left|Right)\)\s*$"i, clean_name)
            s_lc in ("left", "right") ? replace(clean_name, r"\s*\((Left|Right)\)\s*$"i => " ($(titlecase(s)))") : clean_name
        elseif startswith(lowercase(clean_name), s_lc * " ") || occursin(" " * s_lc * " ", " " * lowercase(clean_name) * " ")
            clean_name
        else
            "$(titlecase(s)) $clean_name"
        end
    else
        clean_name
    end
    return (clean_name, full_name, "$lid: $full_name")
end

"""Check whether `base_anat` is anatomically consistent with `loc` / `lesion_type`."""
function _is_anatomy_compatible_with_location(base_anat::AbstractString, loc::AbstractString, lesion_type::AbstractString="")::Bool
    ba = lowercase(strip(string(base_anat)))
    (isempty(ba) || ba in ("unknown", "(select)", "(none)", "lesion")) && return false
    l = lowercase(strip(string(loc)))
    lt = lowercase(strip(string(lesion_type)))

    is_ln_ba = any(k -> occursin(k, ba), (
        "lymph", "node", "obturator", "inguinal", "axillary", "para-aortic", "paraaortic",
        "mediastin", "supraclavicular", "paratracheal", "subcarinal", "retropharyngeal",
        "paracardial", "splenic hilum", "celiac", "rotter", "hilar"
    ))
    is_prostate_ba = occursin("prostate", ba) || occursin("seminal", ba) || occursin("urethra", ba)
    is_bone_ba = !is_ln_ba && any(k -> occursin(k, ba), (
        "bone", "vertebra", "rib", "femur", "pelvis", "pelvic", "sacr", "stern",
        "clavic", "scapul", "humer", "skull", "calvarium", "mandible", "coccyx",
        "tibia", "fibula", "radius", "ulna", "skeleton", "hip bone", "innominate", "iliac bone"
    ))

    if occursin("lymph node", l) || lt == "lymph node meta"
        return is_ln_ba || occursin("iliac", ba)
    elseif occursin("prostate", l) || lt == "prostate"
        return is_prostate_ba
    elseif occursin("skeleton", l) || lt == "bone meta"
        return is_bone_ba
    elseif occursin("urinary bladder", l)
        return occursin("bladder", ba)
    elseif occursin("adrenal", l)
        return occursin("adrenal", ba)
    elseif occursin("lacrimal", l)
        return occursin("lacrimal", ba)
    elseif occursin("salivary", l)
        return occursin("salivary", ba) || occursin("parotid", ba) || occursin("submandibular", ba) || occursin("sublingual", ba)
    elseif occursin("seminal vesicle", l)
        return occursin("seminal", ba)
    elseif occursin("breast", l)
        return occursin("breast", ba) || occursin("mammary", ba)
    elseif occursin("solid organ", l) || lt == "organ meta" || occursin("soft tissue", l)
        return !is_prostate_ba && !is_ln_ba && !is_bone_ba
    end
    return true
end

@inline function _is_generic_location_anatomy(base_anat::AbstractString)::Bool
    return lowercase(strip(string(base_anat))) in (
        "", "pelvic lymph node", "distant lymph node", "axillary lymph node",
        "axial skeleton", "appendicular skeleton", "solid organ", "soft tissue",
        "neural ganglion", "lymph node", "prostate gland"
    )
end

"""Derive a clean fallback anatomy label when `Anatomic Location` / `LesionType` changes away from a conflicting organ."""
function _fallback_anatomy_from_location(loc::AbstractString, subloc::AbstractString="", detail_struct::AbstractString="")::String
    det = strip(string(detail_struct))
    if !isempty(det) && _is_anatomy_compatible_with_location(det, loc, "")
        return det
    end
    ll = lowercase(strip(string(loc)))
    sl = strip(string(subloc))
    sl_lc = lowercase(sl)
    if occursin("lymph", ll) && !isempty(sl) && !startswith(sl_lc, "n/a") &&
       _is_anatomy_compatible_with_location(sl, loc, "Lymph Node Meta") &&
       !(sl_lc in ("- select -", "lymph node hilum", "intranodal cortex (asymmetric gradient)",
                   "ipsilateral regional drainage", "contralateral regional drainage"))
        sl_clean = strip(replace(sl, r"\s*\([^)]*\)\s*$" => ""))
        if !isempty(sl_clean)
            return (occursin("lymph", lowercase(sl_clean)) || occursin("node", lowercase(sl_clean))) ? sl_clean : "$(sl_clean) Lymph Node"
        end
    end
    if occursin("solid organ", ll)
        return "Solid Organ"
    elseif occursin("soft tissue", ll)
        return "Soft Tissue"
    elseif occursin("neural ganglion", ll)
        return "Neural Ganglion"
    end
    return strip(replace(string(loc), r"\s*\([^)]*\)\s*$" => ""))
end

# ─── Paths ────────────────────────────────────────────────────────────────────
function _find_metadata_data_file(filename::String)::String
    app_root = dirname(Sys.BINDIR)
    candidates = [
        joinpath(app_root, "data", filename),
        joinpath(app_root, "assets", filename),
        joinpath(Sys.BINDIR, "data", filename),
        joinpath(Sys.BINDIR, "assets", filename),
        joinpath(get(ENV, "APPDATA", ""), "MedEye3D", "data", filename),
        joinpath(get(ENV, "APPDATA", ""), "MedEye3D", "assets", filename),
        joinpath(homedir(), "AppData", "Local", "Programs", "MedEye3D", "data", filename),
        joinpath(homedir(), "AppData", "Local", "Programs", "MedEye3D", "assets", filename),
        normpath(joinpath(@__DIR__, "..", "..", "assets", filename)),
        normpath(joinpath(@__DIR__, "..", "..", "data", filename)),
        normpath(joinpath(@__DIR__, "..", "..", "extension", "data", filename))
    ]
    for c in candidates
        try
            if isfile(c)
                return c
            end
        catch
        end
    end
    return joinpath(app_root, "data", filename)
end

# Dynamic path accessors that evaluate at runtime on the active installation machine
get_def_json_path()::String          = _find_metadata_data_file("def.json")
get_radlex_csv_path()::String        = _find_metadata_data_file("RadLex.csv")
get_anatomy_csv_path()::String       = _find_metadata_data_file("FoundationalAnatomy.csv")
get_custom_opts_path()::String       = _find_metadata_data_file("custom_options.json")
get_metadata_presets_path()::String  = _find_metadata_data_file("metadata_presets.json")
get_anatomy_mapping_path()::String   = _find_metadata_data_file("max_anatomy_to_ontology.json")

# Module-level anatomy visibility state (mirrored from the local vis_anatomy_active Ref)
# Allows MakieEventHandlers to query anatomy toggle state without direct access
const _anatomy_visible_global = Ref(false)
const _crosshair_visible_global = Ref(false)
is_crosshair_visible() = _crosshair_visible_global[]
is_anatomy_visible() = _anatomy_visible_global[]

# Global observable registry accessible by MakieEventHandlers
const _lmw_observables = Dict{Symbol, Any}()
Base.haskey(m::Module, s::Symbol) = (m == LesionMetadataWindow && haskey(_lmw_observables, s))
Base.getindex(m::Module, s::Symbol) = (m == LesionMetadataWindow ? _lmw_observables[s] : throw(KeyError(s)))

# Registry of all Textbox widgets — used by focus guard to suppress shortcuts when typing
const _all_textboxes = Any[]
const _is_syncing_m2_from_backend = Ref(false)

"""Check if any Textbox has focus or any Menu dropdown is open (typing/interaction guard)."""
function _is_any_typing_active()
    # Guard: if login modal is visible and unauthenticated, typing/interaction is strictly confined to login
    if !_login_authenticated[] && _login_visible[]
        return true
    end
    for tb in _all_textboxes
        try
            if tb.focused[]
                return true
            end
        catch; end
    end
    for m in _ALL_MENUS
        try
            if m.is_open[]
                return true
            end
        catch; end
    end
    return false
end

const _active_open_menu = Ref{Union{Makie.Menu, Nothing}}(nothing)
const _menu_just_closed_time = Ref{Float64}(0.0)
const _dropdown_event_active = Ref{Bool}(false)

"""Check if any Makie.Menu dropdown is currently open."""
function _any_menu_open()::Bool
    if _active_open_menu[] !== nothing
        try
            if _active_open_menu[].is_open[]
                return true
            end
        catch
        end
    end
    for m in _ALL_MENUS
        try
            if m.is_open[]
                _active_open_menu[] = m
                return true
            end
        catch
        end
    end
    return false
end

"""Get the currently open Makie.Menu, or nothing if no menu is open."""
function _get_active_open_menu()::Union{Makie.Menu, Nothing}
    if _active_open_menu[] !== nothing
        try
            if _active_open_menu[].is_open[]
                if hasproperty(_active_open_menu[], :blockscene) && !_active_open_menu[].blockscene.visible[]
                    _active_open_menu[].is_open[] = false
                    _active_open_menu[] = nothing
                else
                    return _active_open_menu[]
                end
            end
        catch
        end
    end
    for m in _ALL_MENUS
        try
            if m.is_open[]
                if hasproperty(m, :blockscene) && !m.blockscene.visible[]
                    m.is_open[] = false
                    continue
                end
                _active_open_menu[] = m
                return m
            end
        catch
        end
    end
    _active_open_menu[] = nothing
    return nothing
end

"""Check if a 2D point (pos) is inside a Makie.Menu's button or expanded options scene."""
function _is_inside_menu(pos, m::Makie.Menu)::Bool
    try
        bb = m.layoutobservables.computedbbox[]
        (pos[1] >= bb.origin[1] && pos[1] <= bb.origin[1] + bb.widths[1] &&
         pos[2] >= bb.origin[2] && pos[2] <= bb.origin[2] + bb.widths[2]) && return true
    catch
    end
    try
        if hasproperty(m, :blockscene) && !isempty(m.blockscene.children)
            vp = m.blockscene.children[1].viewport[]
            (pos[1] >= vp.origin[1] && pos[1] <= vp.origin[1] + vp.widths[1] &&
             pos[2] >= vp.origin[2] && pos[2] <= vp.origin[2] + vp.widths[2]) && return true
        end
    catch
    end
    return false
end


const current_has_expert_edits = Observable(false)
const current_seg_origin = Observable("AI_PRESEGMENTATION")
const _global_trigger_autosave = Ref{Any}(nothing)
const _current_user = Ref{String}("")
const _login_authenticated = Observable{Bool}(false)
const _login_visible = Observable(false)
_lmw_observables[:login_authenticated] = _login_authenticated
_lmw_observables[:login_visible] = _login_visible
const _login_success_time = Ref{Float64}(0.0)
const _active_xnat_creds = Ref{Union{XnatAuth.XnatCredentials, Nothing}}(nothing)

"""
    _parse_subject_id(s::AbstractString) -> String

Extracts clean subject ID from strings with status badges, e.g. "[OK] pat6 (PROCESSED)" -> "pat6".
"""
function _parse_subject_id(s::AbstractString)::String
    m = match(r"^(?:(?:\[[^\]]+\]|[🟢🟡🔴🔵])\s*)*([a-zA-Z0-9_\-]+)", strip(s))
    return m !== nothing ? String(m.captures[1]) : String(strip(s))
end

"""
    _get_current_username() -> String

Returns the current active username (from login dialog or environment variables fallback).
"""
function _get_current_username()::String
    if !isempty(_current_user[])
        return _current_user[]
    end
    creds = _active_xnat_creds[]
    if creds !== nothing && !isempty(creds.username)
        return creds.username
    end
    u = get(ENV, "USER", get(ENV, "LOGNAME", get(ENV, "USERNAME", "")))
    return isempty(u) ? "user" : u
end

function _push_unique_user!(out::Vector{String}, val)
    if val isa AbstractVector
        for item in val
            _push_unique_user!(out, item)
        end
    elseif val !== nothing
        for tok in split(string(val), r"[,;]+")
            u = String(strip(tok))
            isempty(u) && continue
            lc = lowercase(u)
            (lc in ("none", "unknown", "null", "nothing", "unmodified", "na", "n/a")) && continue
            any(x -> lowercase(x) == lc, out) || push!(out, u)
        end
    end
    return out
end

"""Read all modifying users recorded in `_meta_/modification_status.json` and `_meta_/lesion_annotations.json`."""
function read_h5_modification_users(h5_path::String)::Vector{String}
    users = String[]
    (!isfile(h5_path) || filesize(h5_path) < 1024) && return users
    try
        HDF5.h5open(h5_path, "r") do f
            if haskey(f, "_meta_/modification_status.json")
                d = JSON.parse(String(read(f["_meta_/modification_status.json"])))
                if d isa AbstractDict
                    _push_unique_user!(users, get(d, "modified_users", nothing))
                    _push_unique_user!(users, get(d, "modified_by", nothing))
                end
            end
            if haskey(f, "_meta_/lesion_annotations.json")
                ann = JSON.parse(String(read(f["_meta_/lesion_annotations.json"])))
                if ann isa AbstractDict
                    gst = get(ann, "_GLOBAL_APP_STATE", nothing)
                    gst isa AbstractDict && _push_unique_user!(users, get(gst, "_current_user", nothing))
                    for (k, v) in ann
                        startswith(string(k), "_") && continue
                        v isa AbstractDict || continue
                        _push_unique_user!(users, get(v, "_last_modified_by", nothing))
                        eh = get(v, "edit_history", nothing)
                        if eh isa AbstractVector
                            for item in eh
                                item isa AbstractDict || continue
                                _push_unique_user!(users, get(item, "user", get(item, "editor", nothing)))
                            end
                        end
                    end
                end
            end
        end
    catch
    end
    return users
end

"""Read `_meta_/modification_status.json` from `h5_path`, returning `(manually_modified, modified_by, last_modified)`."""
function read_h5_modification_status(h5_path::String)::Tuple{Bool, String, String}
    (!isfile(h5_path) || filesize(h5_path) < 1024) && return (false, "", "")
    try
        return HDF5.h5open(h5_path, "r") do f
            if haskey(f, "_meta_/modification_status.json")
                d = JSON.parse(String(read(f["_meta_/modification_status.json"])))
                users = String[]
                if d isa AbstractDict
                    _push_unique_user!(users, get(d, "modified_users", nothing))
                    _push_unique_user!(users, get(d, "modified_by", nothing))
                end
                mod_flag = Bool(get(d, "manually_modified", !isempty(users)))
                mod_str = mod_flag && !isempty(users) ? join(users, ", ") : String(get(d, "modified_by", ""))
                return (mod_flag, mod_str, String(get(d, "last_modified", "")))
            end
            has_exp = haskey(f, "BASELINE/PET_Lesions_0.nii.gz_expert") || haskey(f, "_meta_/lesion_annotations.json")
            users = has_exp ? read_h5_modification_users(h5_path) : String[]
            return (has_exp, join(users, ", "), "")
        end
    catch
        return (false, "", "")
    end
end

"""Write `_meta_/modification_status.json` into an open `_meta_` HDF5 group, preserving prior editors."""
function write_h5_modification_status!(meta_grp, modified::Bool, user::String; ts::String=string(Dates.now()), extra_users::Vector{String}=String[])
    users = String[]
    if haskey(meta_grp, "modification_status.json")
        try
            old_d = JSON.parse(String(read(meta_grp["modification_status.json"])))
            if old_d isa AbstractDict
                _push_unique_user!(users, get(old_d, "modified_users", nothing))
                _push_unique_user!(users, get(old_d, "modified_by", nothing))
            end
        catch; end
        delete_object(meta_grp, "modification_status.json")
    end
    if modified
        _push_unique_user!(users, extra_users)
        _push_unique_user!(users, user)
    end
    payload = Dict{String, Any}(
        "manually_modified" => modified,
        "modified_by" => modified ? (!isempty(strip(user)) ? strip(user) : join(users, ", ")) : "",
        "modified_users" => modified ? users : String[],
        "last_modified" => modified ? ts : "",
    )
    meta_grp["modification_status.json"] = JSON.json(payload, 2)
end

_lmw_observables[:has_expert_edits] = current_has_expert_edits
_lmw_observables[:seg_origin] = current_seg_origin

"""
    mark_expert_correction!(lid=nothing)

Updates the active lesion's tracking to EXPERT_CORRECTION and sets has_expert_edits = true.
"""
function mark_expert_correction!(lid=nothing)
    current_has_expert_edits[] = true
    current_seg_origin[] = "EXPERT_CORRECTION"
    if lid !== nothing && _active_lesion_db[] !== nothing
        lid_str = string(lid isa String ? (parse_lesion_id(lid) !== nothing ? parse_lesion_id(lid) : lid) : lid)
        db = copy(_active_lesion_db[][])
        if haskey(db, lid_str) && db[lid_str] isa AbstractDict
            db[lid_str]["has_expert_edits"] = true
            db[lid_str]["SegmentationOrigin"] = "EXPERT_CORRECTION"
            # Audit: record last segmentation edit (last change only to preserve storage)
            db[lid_str]["_last_seg_edit_by"] = _get_current_username()
            db[lid_str]["_last_seg_edit_at"] = Dates.format(Dates.now(), "yyyy-mm-ddTHH:MM:SS")
            db[lid_str]["_last_seg_edit_tool"] = "paint_brush"
            _active_lesion_db[][] = db
        end
    end
    request_autosave(skip_dictation=true)
end

"""
    mark_prompt_segmentation!(lid=nothing)

Updates the active lesion's tracking to PROMPT_SEGMENTATION.
"""
function mark_prompt_segmentation!(lid=nothing)
    current_seg_origin[] = "PROMPT_SEGMENTATION"
    if lid !== nothing && _active_lesion_db[] !== nothing
        lid_str = string(lid isa String ? (parse_lesion_id(lid) !== nothing ? parse_lesion_id(lid) : lid) : lid)
        db = copy(_active_lesion_db[][])
        if haskey(db, lid_str) && db[lid_str] isa AbstractDict
            db[lid_str]["SegmentationOrigin"] = "PROMPT_SEGMENTATION"
            db[lid_str]["_last_seg_edit_by"] = _get_current_username()
            db[lid_str]["_last_seg_edit_at"] = Dates.format(Dates.now(), "yyyy-mm-ddTHH:MM:SS")
            db[lid_str]["_last_seg_edit_tool"] = "prompt_segmentation"
            _active_lesion_db[][] = db
        end
    end
    request_autosave(skip_dictation=true)
end

"""
    mark_reverted_to_ai!(lid=nothing)

Resets the active lesion's tracking to AI_PRESEGMENTATION and has_expert_edits = false.
"""
function mark_reverted_to_ai!(lid=nothing)
    current_has_expert_edits[] = false
    current_seg_origin[] = "AI_PRESEGMENTATION"
    if lid !== nothing && _active_lesion_db[] !== nothing
        lid_str = string(lid isa String ? (parse_lesion_id(lid) !== nothing ? parse_lesion_id(lid) : lid) : lid)
        db = copy(_active_lesion_db[][])
        if haskey(db, lid_str) && db[lid_str] isa AbstractDict
            db[lid_str]["has_expert_edits"] = false
            db[lid_str]["SegmentationOrigin"] = "AI_PRESEGMENTATION"
            _active_lesion_db[][] = db
        end
    end
    request_autosave(skip_dictation=true)
end

"""
    request_autosave(; skip_dictation=false)

Triggers autosave on the active metadata window if available.
"""
function request_autosave(; skip_dictation=false)
    if _global_trigger_autosave[] !== nothing
        try
            _global_trigger_autosave[](skip_dictation=skip_dictation)
        catch e
            @debug "Error executing request_autosave: $e"
        end
    end
end

const _global_flush_lesion = Ref{Any}(nothing)

"""
    flush_current_lesion!(lid=nothing)

Synchronously flushes current widget state of lesion `lid` to database and disk channel.
"""
function flush_current_lesion!(lid=nothing)
    if _global_flush_lesion[] !== nothing
        try
            _global_flush_lesion[](lid)
        catch e
            @debug "Error executing flush_current_lesion!: $e"
        end
    end
end
export flush_current_lesion!

"""
    get_lesion_has_expert_edits(lid)::Bool

Returns whether the specified lesion has expert edits.
"""
function get_lesion_has_expert_edits(lid)::Bool
    if _active_lesion_db[] !== nothing
        db = _active_lesion_db[][]
        st = get_lesion_state(db, string(lid))
        if haskey(st, "has_expert_edits")
            v = st["has_expert_edits"]
            return (v === true || v == "true" || v == 1 || v == "1")
        elseif get(st, "SegmentationOrigin", "") == "EXPERT_CORRECTION"
            return true
        end
    end
    return false
end

"""
    get_lesion_segmentation_origin(lid)::String

Returns the SegmentationOrigin for the specified lesion ("AI_PRESEGMENTATION", "EXPERT_CORRECTION", "PROMPT_SEGMENTATION").
"""
function get_lesion_segmentation_origin(lid)::String
    if _active_lesion_db[] !== nothing
        db = _active_lesion_db[][]
        st = get_lesion_state(db, string(lid))
        return String(get(st, "SegmentationOrigin", "AI_PRESEGMENTATION"))
    end
    return "AI_PRESEGMENTATION"
end

const DEFAULT_SAVE_PATH   = joinpath(homedir(), "medeye3d_lesion_annotations.json")
const DEFAULT_HDF5_PATH   = joinpath(homedir(), "medeye3d_lesion_annotations.h5")
# ANATOMY_MAPPING_PATH resolved dynamically via get_anatomy_mapping_path()
const GLOBAL_CUSTOM_OPTS_PATH = joinpath(homedir(), ".medeye3d_custom_options.json")
const GLOBAL_METADATA_PRESETS_PATH = joinpath(homedir(), ".medeye3d_metadata_presets.json")
const GLOBAL_CUSTOM_FIELDS_PATH = joinpath(homedir(), ".medeye3d_custom_fields.json")

const _custom_opts_cache = Ref{Dict{String,Any}}(Dict{String,Any}())
const _custom_fields_cache = Ref{Dict{String,String}}(Dict{String,String}())
const _metadata_presets_cache = Ref{Dict{String,Any}}(Dict{String,Any}())

# Persistent display preferences (PET/CT blend, Label Opacity)
const GLOBAL_DISPLAY_CONFIG_PATH = joinpath(homedir(), ".medeye3d_display_config.json")

function _get_active_h5_path()::String
    try
        _MEH_mod = parentmodule(@__MODULE__).SegmentationDisplay.MakieEventHandlers
        p = _MEH_mod.h5_path_ref[]
        if !isempty(p) && isfile(p)
            return p
        end
        p2 = _MEH_mod.h5_save_path_ref[]
        if !isempty(p2) && isfile(p2)
            return p2
        end
    catch
    end
    return ""
end

function _write_meta_json_to_h5!(key::String, data, h5_path::String = _get_active_h5_path())::Bool
    (isempty(h5_path) || !isfile(h5_path)) && return false
    try
        _MEH_mod = parentmodule(@__MODULE__).SegmentationDisplay.MakieEventHandlers
        lock(_MEH_mod._hdf5_io_lock) do
            HDF5.h5open(h5_path, "r+") do file
                meta_grp = haskey(file, "_meta_") ? file["_meta_"] : create_group(file, "_meta_")
                if haskey(meta_grp, key)
                    delete_object(meta_grp, key)
                end
                meta_grp[key] = JSON.json(data, 2)
            end
        end
        return true
    catch e
        @warn "Failed to write _meta_/$key to HDF5 $h5_path: $e"
        return false
    end
end

function _read_meta_json_from_h5(key::String, h5_path::String = _get_active_h5_path())
    (isempty(h5_path) || !isfile(h5_path)) && return nothing
    try
        _MEH_mod = parentmodule(@__MODULE__).SegmentationDisplay.MakieEventHandlers
        return lock(_MEH_mod._hdf5_io_lock) do
            HDF5.h5open(h5_path, "r") do file
                if haskey(file, "_meta_") && haskey(file["_meta_"], key)
                    raw = read(file["_meta_"][key])
                    return JSON.parse(String(raw))
                end
                return nothing
            end
        end
    catch e
        @warn "Failed to read _meta_/$key from HDF5 $h5_path: $e"
        return nothing
    end
end

function load_display_config()::Dict{String,Any}
    cfg = Dict{String,Any}(
        "label_opacity" => 0.5,
        "pet_ct_blend" => 0.5,
        "heatgdt_ramp_speed" => 5.0
    )
    h5_cfg = _read_meta_json_from_h5("display_config.json")
    if h5_cfg isa AbstractDict
        for (k, v) in h5_cfg
            string(k) == "windowing" && continue
            cfg[string(k)] = v
        end
    end
    _MEH_mod = try parentmodule(@__MODULE__).SegmentationDisplay.MakieEventHandlers catch; nothing end
    g_path = _MEH_mod !== nothing ? _MEH_mod.get_global_display_config_path() : GLOBAL_DISPLAY_CONFIG_PATH
    if isfile(g_path)
        try
            g_cfg = JSON.parse(read(g_path, String))
            if g_cfg isa AbstractDict
                for (k, v) in g_cfg
                    cfg[string(k)] = v
                end
            end
        catch e
            @warn "Failed to parse $g_path: $e"
        end
    end
    return cfg
end

function save_display_config(cfg::Dict{String,Any})
    _write_meta_json_to_h5!("display_config.json", cfg)
    _MEH_mod = try parentmodule(@__MODULE__).SegmentationDisplay.MakieEventHandlers catch; nothing end
    g_path = _MEH_mod !== nothing ? _MEH_mod.get_global_display_config_path() : GLOBAL_DISPLAY_CONFIG_PATH
    save_fn = () -> begin
        merged = Dict{String,Any}()
        if isfile(g_path)
            try
                existing = JSON.parse(read(g_path, String))
                if existing isa AbstractDict
                    for (k, v) in existing
                        merged[string(k)] = v
                    end
                end
            catch; end
        end
        for (k, v) in cfg
            merged[string(k)] = v
        end
        if _MEH_mod !== nothing && _MEH_mod isa Module
            _MEH_mod._write_global_display_config_atomic(g_path, merged)
        else
            write(g_path, JSON.json(merged, 4))
        end
    end
    try
        if _MEH_mod !== nothing && isdefined(_MEH_mod, :_windowing_config_lock)
            lock(_MEH_mod._windowing_config_lock) do
                save_fn()
            end
        else
            save_fn()
        end
    catch e
        @warn "Failed to save $g_path: $e"
    end
end

function get_global_custom_opts_path()::String
    env_p = strip(get(ENV, "MEDEYE3D_CUSTOM_OPTIONS_PATH", ""))
    return !isempty(env_p) ? env_p : GLOBAL_CUSTOM_OPTS_PATH
end

const _CUSTOM_OPT_SKIP_KEYS = Set(["metadata_version"])

function _is_valid_custom_option_val(v_str::AbstractString)::Bool
    s = strip(String(v_str))
    isempty(s) && return false
    s in ("- select -", "Select...", "(none)") && return false
    (startswith(s, "(type to filter") || startswith(s, "(no match for ")) && return false
    return true
end

"""Merge option lists from `src` into `dest`, checking first that each option is not already present."""
function _merge_option_lists!(dest::Dict{String,Any}, src::AbstractDict; skip_keys= _CUSTOM_OPT_SKIP_KEYS)::Bool
    changed = false
    for (raw_k, raw_v) in src
        k = string(raw_k)
        k in skip_keys && continue
        # Normalize single string only if not a metadata scalar version tag
        items = raw_v isa AbstractVector ? raw_v : (raw_v isa AbstractString ? Any[raw_v] : Any[])
        isempty(items) && continue
        cur_raw = get(dest, k, Any[])
        cur = cur_raw isa AbstractVector ? Any[string(x) for x in cur_raw if _is_valid_custom_option_val(string(x))] : Any[]
        for item in items
            s = String(strip(string(item)))
            _is_valid_custom_option_val(s) || continue
            if !(s in cur)
                push!(cur, s)
                changed = true
            end
        end
        if !isempty(cur)
            dest[k] = cur
        end
    end
    return changed
end

function _normalize_custom_opts_dict(raw::AbstractDict)::Dict{String,Any}
    out = Dict{String,Any}()
    _merge_option_lists!(out, raw)
    return out
end

function _read_user_disk_custom_options()::Dict{String,Any}
    res = Dict{String,Any}()
    g_path = get_global_custom_opts_path()
    # Read package/assets custom options when running without test path override
    if isempty(strip(get(ENV, "MEDEYE3D_CUSTOM_OPTIONS_PATH", "")))
        custom_opts_p = get_custom_opts_path()
        if isfile(custom_opts_p)
            try
                parsed = JSON.parse(read(custom_opts_p, String))
                parsed isa AbstractDict && _merge_option_lists!(res, parsed)
            catch e
                @warn "Failed to load custom_options.json: $e"
            end
        end
    end
    if isfile(g_path)
        try
            g_opts = JSON.parse(read(g_path, String))
            g_opts isa AbstractDict && _merge_option_lists!(res, g_opts)
        catch e
            @warn "Failed to load global custom options: $e"
        end
    end
    return res
end

function _save_user_disk_custom_options!(db::AbstractDict)
    targets = if !isempty(strip(get(ENV, "MEDEYE3D_CUSTOM_OPTIONS_PATH", "")))
        String[get_global_custom_opts_path()]
    else
        unique(String[get_global_custom_opts_path(), get_custom_opts_path()])
    end
    clean = _normalize_custom_opts_dict(db)
    for p in targets
        try
            mkpath(dirname(p))
            open(p, "w") do f
                JSON.print(f, clean, 4)
            end
        catch e
            @warn "Failed to save custom options to $p: $e"
        end
    end
end

"""Scan loaded lesion annotations for custom dropdown selections missing from built-in schema options."""
function _extract_custom_options_from_db(db::AbstractDict, schema_list::AbstractVector)::Dict{String,Any}
    out = Dict{String,Any}()
    dropdown_qs = [q for q in schema_list if !isempty(q.options) && q.options[1] != "slider"]
    isempty(dropdown_qs) && return out
    builtin_sets = Dict(q.short => Set(String[strip(o) for o in q.options]) for q in dropdown_qs)
    for (k, v) in db
        startswith(string(k), "_") && continue
        v isa AbstractDict || continue
        for q in dropdown_qs
            haskey(v, q.short) || continue
            val_s = String(strip(string(v[q.short])))
            _is_valid_custom_option_val(val_s) || continue
            (val_s in builtin_sets[q.short]) && continue
            cur = get!(out, q.short, Any[])
            if !(val_s in cur)
                push!(cur, val_s)
            end
            alias_k = get(DISPLAY_LABEL_OVERRIDES, q.short, "")
            if !isempty(alias_k)
                cur_a = get!(out, alias_k, Any[])
                !(val_s in cur_a) && push!(cur_a, val_s)
            end
        end
    end
    return out
end

function _canonical_field_options(opts_db::AbstractDict, q_short::String, builtin_opts::Vector{String}=String[])::Vector{String}
    out = String[]
    builtin_set = Set(String[strip(o) for o in builtin_opts])
    for key in (q_short, get(DISPLAY_LABEL_OVERRIDES, q_short, ""))
        isempty(key) && continue
        raw_list = get(opts_db, key, Any[])
        raw_list isa AbstractVector || continue
        for item in raw_list
            s = String(strip(string(item)))
            _is_valid_custom_option_val(s) || continue
            (s in builtin_set) && continue
            !(s in out) && push!(out, s)
        end
    end
    return out
end

function load_custom_options(; h5_path::String = _get_active_h5_path(), persist_new_from_h5::Bool = true)::Dict{String,Any}
    res = _read_user_disk_custom_options()
    disk_before = deepcopy(res)
    h5_opts = _read_meta_json_from_h5("custom_options.json", h5_path)
    if !isempty(_custom_opts_cache[]) && h5_opts === nothing && isempty(res)
        return _custom_opts_cache[]
    end
    if !isempty(_custom_opts_cache[])
        _merge_option_lists!(res, _custom_opts_cache[])
    end
    if h5_opts isa AbstractDict
        _merge_option_lists!(res, h5_opts)
        if persist_new_from_h5
            if _merge_option_lists!(disk_before, h5_opts)
                _save_user_disk_custom_options!(disk_before)
            end
        end
    end
    _custom_opts_cache[] = res
    return _custom_opts_cache[]
end

function _prepare_custom_options_for_h5(db::AbstractDict; h5_path::String = "")::Dict{String,Any}
    merged = Dict{String,Any}()
    if !isempty(h5_path) && isfile(h5_path)
        existing_h5 = _read_meta_json_from_h5("custom_options.json", h5_path)
        existing_h5 isa AbstractDict && _merge_option_lists!(merged, existing_h5)
    end
    _merge_option_lists!(merged, load_custom_options(; h5_path=h5_path, persist_new_from_h5=false))
    if !isempty(_schema_cache[])
        _merge_option_lists!(merged, _extract_custom_options_from_db(db, _schema_cache[]))
    else
        _merge_option_lists!(merged, _extract_custom_options_from_db(db, _builtin_schema()))
    end
    return merged
end

function save_custom_options!(db::Dict)
    clean = _normalize_custom_opts_dict(db)
    _custom_opts_cache[] = clean
    _write_meta_json_to_h5!("custom_options.json", clean)
    _save_user_disk_custom_options!(clean)
end

function add_global_custom_option(category::String, option::String)
    cat = String(strip(category))
    opt = String(strip(option))
    (isempty(cat) || !_is_valid_custom_option_val(opt)) && return
    opts = load_custom_options()
    cur = get(opts, cat, Any[])
    cur_vec = cur isa AbstractVector ? Any[string(x) for x in cur] : Any[]
    if !(opt in cur_vec)
        push!(cur_vec, opt)
        opts[cat] = cur_vec
    end
    save_custom_options!(opts)
    @info "Persisted global custom option: [$cat] -> '$opt'"
end

function load_global_custom_fields(; h5_path::String = _get_active_h5_path())::Dict{String,String}
    h5_fields = !isempty(h5_path) ? _read_meta_json_from_h5("custom_fields.json", h5_path) : nothing
    if !isempty(_custom_fields_cache[]) && h5_fields === nothing
        return _custom_fields_cache[]
    end
    res = Dict{String,String}()
    if isfile(GLOBAL_CUSTOM_FIELDS_PATH)
        try
            raw = JSON.parse(read(GLOBAL_CUSTOM_FIELDS_PATH, String))
            for (k, v) in raw
                res[string(k)] = string(v)
            end
        catch e
            @warn "Failed to load global custom fields: $e"
        end
    end
    if h5_fields isa AbstractDict
        for (k, v) in h5_fields
            res[string(k)] = string(v)
        end
    end
    for (k, v) in _custom_fields_cache[]
        res[string(k)] = string(v)
    end
    _custom_fields_cache[] = res
    return _custom_fields_cache[]
end

function save_global_custom_fields(fields::Dict)
    _custom_fields_cache[] = Dict{String,String}(string(k) => string(v) for (k, v) in fields)
    _write_meta_json_to_h5!("custom_fields.json", _custom_fields_cache[])
    try
        mkpath(dirname(GLOBAL_CUSTOM_FIELDS_PATH))
        open(GLOBAL_CUSTOM_FIELDS_PATH, "w") do f
            JSON.print(f, fields, 4)
        end
    catch e
        @warn "Failed to save global custom fields: $e"
    end
end

# ─── Metadata Presets & Downstream Propagation ──────────────────────────────

function load_metadata_presets(; h5_path::String = _get_active_h5_path())::Dict{String,Any}
    h5_presets = !isempty(h5_path) ? _read_meta_json_from_h5("metadata_presets.json", h5_path) : nothing
    if !isempty(_metadata_presets_cache[]) && h5_presets === nothing
        return _metadata_presets_cache[]
    end
    res = Dict{String,Any}()
    
    # Built-in fallback presets for frequently-used benign findings and technical artifacts
    default_builtin = Dict{String,Any}(
        "Left Lacrimal Gland (Benign)" => Dict{String,Any}(
            "BaseAnatomy" => "lacrimal gland",
            "BaseAnatomySide" => "Left",
            "LesionType" => "Organ Meta",
            "Certainty" => "0",
            "NoCTCorrelate" => "true",
            "Alternative Hypothesis (False Positive)" => "Physiological uptake",
            "ObservationState" => "ACCEPTED"
        ),
        "Right Lacrimal Gland (Benign)" => Dict{String,Any}(
            "BaseAnatomy" => "lacrimal gland",
            "BaseAnatomySide" => "Right",
            "LesionType" => "Organ Meta",
            "Certainty" => "0",
            "NoCTCorrelate" => "true",
            "Alternative Hypothesis (False Positive)" => "Physiological uptake",
            "ObservationState" => "ACCEPTED"
        ),
        "Trigeminal Ganglion (Benign)" => Dict{String,Any}(
            "BaseAnatomy" => "trigeminal ganglion",
            "BaseAnatomySide" => "None",
            "LesionType" => "Organ Meta",
            "Certainty" => "0",
            "NoCTCorrelate" => "true",
            "Alternative Hypothesis (False Positive)" => "Trigeminal Ganglion",
            "ObservationState" => "ACCEPTED"
        ),
        "Technical Artifact (Edge Slices / Benign)" => Dict{String,Any}(
            "LesionType" => "Technical Artifact",
            "Certainty" => "0",
            "NoCTCorrelate" => "true",
            "Alternative Hypothesis (False Positive)" => "Technical Artifact",
            "ObservationState" => "ACCEPTED"
        )
    )
    
    # 1. Base assets presets
    meta_presets_p = get_metadata_presets_path()
    if isfile(meta_presets_p)
        try
            merge!(res, JSON.parse(read(meta_presets_p, String)))
        catch e
            @warn "Failed to load $(meta_presets_p): $e"
        end
    end
    # Ensure default builtins exist
    for (k, v) in default_builtin
        if !haskey(res, k)
            res[k] = v
        end
    end
    
    # 2. User presets from GLOBAL_METADATA_PRESETS_PATH
    if isfile(GLOBAL_METADATA_PRESETS_PATH)
        try
            user_presets = JSON.parse(read(GLOBAL_METADATA_PRESETS_PATH, String))
            for (k, v) in user_presets
                res[k] = v
            end
        catch e
            @warn "Failed to load global presets from $GLOBAL_METADATA_PRESETS_PATH: $e"
        end
    end
    
    # 3. Active HDF5 presets
    if h5_presets isa AbstractDict
        for (k, v) in h5_presets
            res[string(k)] = v
        end
    end
    for (k, v) in _metadata_presets_cache[]
        res[string(k)] = v
    end
    
    _metadata_presets_cache[] = res
    return _metadata_presets_cache[]
end

function save_metadata_presets!(presets::Dict)
    _metadata_presets_cache[] = copy(presets)
    _write_meta_json_to_h5!("metadata_presets.json", presets)
    for p in [GLOBAL_METADATA_PRESETS_PATH, get_metadata_presets_path()]
        try
            mkpath(dirname(p))
            open(p, "w") do f
                JSON.print(f, presets, 4)
            end
        catch e
            @warn "Failed to save metadata presets to $p: $e"
        end
    end
end

const _PRESET_EXCLUDED_FIELDS = Set{String}([
    "_last_modified_by", "_last_modified_at",
    "_CT_Min", "_CT_Max", "_PET_Min", "_PET_Max", "_SPECT_Min", "_SPECT_Max",
    "_display_name", "_Centroid", "_Diameter_mm", "_Volume_cc", "_Volume_mm3",
    "_Slice_Z", "_TimePoint", "_Modality", "_NodeName",
    "_last_seg_edit_by", "_last_seg_edit_at", "_last_seg_edit_tool",
    "_edit_history", "_user_edited_anatomy", "_manually_edited_fields",
    "KeyImage", "RegistrationQC", "RegistrationComment",
    "SUV max", "SUV mean", "SUV peak", "SUV Volume (cc)",
    "Lesion tracking name?",
    "RadiologicalDictation", "RadiologicalDictationEN", "RadiologicalReportOutput",
    "has_expert_edits", "SegmentationOrigin"
])

function add_metadata_preset!(name::String, preset_data::AbstractDict)
    (isempty(strip(name)) || isempty(preset_data)) && return load_metadata_presets()
    presets = load_metadata_presets()
    clean_name = String(strip(name))
    
    clean_data = Dict{String,Any}()
    for (k, v) in preset_data
        startswith(string(k), "_") && continue
        string(k) in _PRESET_EXCLUDED_FIELDS && continue
        v_str = string(v)
        isempty(strip(v_str)) && continue
        clean_data[string(k)] = v
    end
    
    presets[clean_name] = clean_data
    save_metadata_presets!(presets)
    @info "Persisted metadata preset: '$clean_name' ($(length(clean_data)) fields)"
    return presets
end

function _extract_tp_from_node(node::AbstractString)::Int
    s = strip(string(node))
    m = match(r"(\d+)$", s)
    if m !== nothing
        p = tryparse(Int, m.captures[1])
        p !== nothing && return p
    end
    parts = split(s, "_")
    p = tryparse(Int, parts[end])
    return p !== nothing ? p : 999
end

function find_linked_descendants(src_lid::Int, src_tp::Int)::Vector{Tuple{Int, Int}}
    (src_lid <= 0 || src_tp < 0) && return Tuple{Int, Int}[]
    results = Tuple{Int, Int}[]
    
    LA_mod = try
        _MEH._get_la()
    catch
        try parentmodule(@__MODULE__).LesionAssociation catch; nothing end
    end
    
    if LA_mod !== nothing
        mg = LA_mod.get_match_groups()
        for (gid, members) in mg
            in_group = false
            for (node, seg_int, name) in members
                m_tp = _extract_tp_from_node(node)
                if seg_int == src_lid && (m_tp == src_tp || m_tp == 999)
                    in_group = true
                    break
                end
            end
            if in_group
                for (node, seg_int, name) in members
                    dst_tp = _extract_tp_from_node(node)
                    if dst_tp > src_tp && seg_int > 0
                        push!(results, (dst_tp, seg_int))
                    end
                end
            end
        end
        
        if isdefined(LA_mod, :OVERLAP_MAPPING)
            for ((p_name, c_name, p_sid), c_ids) in LA_mod.OVERLAP_MAPPING
                p_tp = _extract_tp_from_node(p_name)
                c_tp = _extract_tp_from_node(c_name)
                p_lid = parse_lesion_id(p_sid)
                if p_lid == src_lid && p_tp == src_tp && c_tp > src_tp
                    for cid in c_ids
                        c_lid = parse_lesion_id(cid)
                        if c_lid !== nothing && c_lid > 0
                            push!(results, (c_tp, c_lid))
                        end
                    end
                end
            end
        end
    end
    
    return unique(results)
end

function is_field_manually_set_in_lesion(lesion_dict::AbstractDict, field::String)::Bool
    # 1. Direct explicit record of manually edited fields
    if haskey(lesion_dict, "_manually_edited_fields")
        m_fields = lesion_dict["_manually_edited_fields"]
        if m_fields isa AbstractVector && field in m_fields
            return true
        end
    end
    # 2. Check user-edited anatomy flag for anatomy fields
    if field in ("BaseAnatomy", "BaseAnatomySide")
        if get(lesion_dict, "_user_edited_anatomy", false) in (true, "true", 1, "1")
            return true
        end
    end
    # 3. Check _edit_history entries
    if haskey(lesion_dict, "_edit_history")
        hist = lesion_dict["_edit_history"]
        if hist isa AbstractVector
            for entry in hist
                if entry isa AbstractDict && haskey(entry, "changes")
                    chgs = entry["changes"]
                    if chgs isa AbstractVector
                        for c in chgs
                            if c isa AbstractDict && get(c, "field", "") == field
                                return true
                            end
                        end
                    end
                end
            end
        end
    end
    return false
end

const _PROPAGATION_EXCLUDED_FIELDS = _PRESET_EXCLUDED_FIELDS

function propagate_metadata_to_descendants!(src_lid::Int, src_tp::Int, src_data::AbstractDict, db::Dict)
    descendants = find_linked_descendants(src_lid, src_tp)
    isempty(descendants) && return db
    
    # Collect non-internal, non-empty metadata fields from src_data
    to_propagate = Dict{String, Any}()
    for (k, v) in src_data
        startswith(string(k), "_") && continue
        string(k) in _PROPAGATION_EXCLUDED_FIELDS && continue
        v_str = string(v)
        isempty(strip(v_str)) && continue
        to_propagate[string(k)] = v
    end
    isempty(to_propagate) && return db
    
    for (dst_tp, dst_lid) in descendants
        dst_key = string(dst_lid)
        dst_data = nothing
        if haskey(db, dst_key) && db[dst_key] isa AbstractDict
            dst_data = db[dst_key]
        else
            for (k, v) in db
                if parse_lesion_id(string(k)) == dst_lid && v isa AbstractDict
                    dst_key = string(k)
                    dst_data = v
                    break
                end
            end
        end
        if dst_data === nothing
            dst_data = Dict{String, Any}()
            db[dst_key] = dst_data
        end
        
        # Copy each entry if NOT manually set in dst_data
        for (field, val) in to_propagate
            if !is_field_manually_set_in_lesion(dst_data, field)
                dst_data[field] = val
            end
        end
    end
    
    return db
end

# ─── Schema ───────────────────────────────────────────────────────────────────
struct QuestionDef
    short::String
    full::String
    options::Vector{String}
    categories::Vector{String}
    mode::String
    default_answer::String
end

# 5-argument constructor fallback (derives short label if omitted)
QuestionDef(full::String, options::Vector{String}, categories::Vector{String}, mode::String, default_answer::String) =
    QuestionDef(isempty(categories) ? "Question" : categories[1], full, options, categories, mode, default_answer)

const _schema_cache = Ref{Vector{QuestionDef}}(QuestionDef[])

function _builtin_schema()::Vector{QuestionDef}
    QuestionDef[
        QuestionDef("Radioligand", "The specific radioligand used for this PSMA-PET scan, influencing pharmacokinetic thresholds.",
            String["68Ga-PSMA-11", "18F-PSMA-1007", "18F-DCFPyL", "Other"],
            String["Technical Parameters"], "both", "68Ga-PSMA-11"),
        QuestionDef("Lesion tracking name?", "What is the specific anatomical descriptor or tracking name for this lesion?",
            String[],
            String["Identification", "Longitudinal Tracking"], "both", ""),
        QuestionDef("Anatomic Location", "Primary anatomical site of the lesion in the body, which dictates spread pathway probability and pre-test likelihood.",
            String["Prostate Gland", "Axial Skeleton (Spine, Pelvis, Ribs, Skull, Sternum, Clavicles)", "Appendicular Skeleton (Limbs, Scapulae, Hands, Feet)", "Pelvic Lymph Node", "Distant Lymph Node (Common Iliac, Retroperitoneal, Inguinal, Supraclavicular, Axillary)", "Solid Organ / Viscera", "Neural Ganglion / Sympathetic Chain", "General Soft Tissue (Muscles, Subcutaneous)", "Direct Rectal Infiltration", "Direct Bladder Infiltration", "Lacrimal Gland", "Salivary Gland", "Urinary Bladder", "Blood Vessel", "Head / Skull Base / Intracranial", "Neck / Thyroid Region", "Chest / Mediastinum / Thorax", "Seminal Vesicles", "Adrenal Gland", "Breast / Chest Wall"],
            String["Location"], "both", ""),
        QuestionDef("Anatomical Sublocation", "Fine-grained compartment within the anatomic location, aiding in distinguishing neoplastic infiltration from physiological uptake or benign mimics.",
            String["Medullary Cavity (Intramedullary/Marrow)", "Cortical Bone (Intracortical)", "Juxtacortical / Surface", "Subchondral (Extends to Articular Surface)", "Metadiaphysis / Metaphysis / Diaphysis", "Epiphysis", "Vertebral Endplate", "Prostate Peripheral Zone (PZ)", "Prostate Transition/Central Zone (TZ/CZ)", "Prostate Capsule / Apex", "Intranodal Cortex (Asymmetric Gradient)", "Lymph Node Hilum", "Liver Lobe", "Pancreatic Tail / Left Upper Quadrant (LUQ)", "Brain Extra-Axial / Dural-Based", "Adrenal Cortex", "Anal Canal (Below Levator Ani)", "Rectal Ampulla (Above Levator Ani)", "Thyroid Upper Two-Thirds", "Unilateral Left Lobe", "Unilateral Right Lobe", "Ipsilateral Regional Drainage", "Contralateral Regional Drainage", "Bladder Wall / Detrusor Muscle", "Rectal Wall / Muscularis Layer", "Trigeminal Ganglion (Meckel's Cave)", "Stellate Ganglion (Cervicothoracic / Thyroid Level)", "Coeliac Ganglion (Para-aortic / Kidney Level)", "Hypogastric Ganglion (Para-vertebral / Iliac Level)", "Sacral Ganglion (Pre-sacral Area)", "Anterior Cortex of Tibia", "Internal Auditory Canal", "Anterior Fibromuscular Stroma (Prostate)", "Testicular Lymph Node Route (Para-aortic / Renal Hilum)", "N/A (General Organ)", "Vascular (Arterial/Venous)", "Muscular / Fascial", "Intertrochanteric Region (Femur)", "Seminal Vesicle Lumen", "Neural Foramen / Nerve Root", "Splenic Hilum", "Subscapular / Infrascapular", "Subareolar / Breast Fat Pad", "Anterior Mediastinum", "Gallbladder Fossa"],
            String["Location"], "both", ""),
        QuestionDef("Inner Texture / Density / Attenuation", "Internal density and matrix structure evaluated on CT (Hounsfield Units) or contrast dynamics, revealing cellular composition.",
            String["Sclerotic / Blastic / Ivory (>1000 HU)", "Lytic / Lucent (Bone Destruction)", "Mixed Lytic & Sclerotic", "Ground-Glass / Fibrous (70-130 HU)", "Fluid-Filled / Cystic (Water Density)", "Fat Density / Trapped Fat", "Coarse Trabeculation", "Corduroy / Polka-Dot Trabeculation", "Honeycomb / Swiss Cheese Trabeculation", "Chondroid Ring-and-Arc Calcification", "Microcalcifications (Psammomatous)", "Coarse Central Calcification", "Central Necrosis (Low Density)", "Gas-Generating / Emphysematous", "Uniformly Homogeneous", "Reticular / Septal Thickening", "Traction Bronchiectasis", "Honeycombing"],
            String["Morphology"], "both", ""),
        QuestionDef("Border and Margin", "Outer transition zone and margins of the lesion, reflecting local growth rate and aggressiveness.",
            String["Reactive Sclerotic Rim (Sharp Outer, Fuzzy Inner)", "Serpiginous (Snake-like) Margin", "Ill-Defined / Permeative / Moth-Eaten Margins", "Sharp / Well-Defined (Non-Sclerotic)", "Spiculated / Feathered / Thorny (Blending)", "Smooth / Well-Defined Margins", "Incomplete or Absent Halo", "Complete Halo / Fibrous Capsule", "Rind Sign (Thick Sclerotic Reactive Rim)", "Overhanging Edges (Apple Core)", "Irregular Extramural Fat Stranding"],
            String["Morphology"], "both", ""),
        QuestionDef("Lesion Shape", "Morphological shape in three dimensions (3D planes), crucial for distinguishing standard lymph node layouts, ganglia, and bone remodeling.",
            String["Spherical", "Oval / Bean-Shaped", "Round", "Teardrop / Comma-Shaped", "Elongated (Spanning >3 Vertebrae / Parallel to Bone)", "Wedge-Shaped", "Annular / Constricting ('Apple Core')", "Dumbbell Shaped", "Broad-Based / Dural-Based", "Tuberous / Lobulated", "Expansile / Ballooning / Blowout"],
            String["Morphology"], "both", ""),
        QuestionDef("Lesion Orientation", "The spatial alignment of the lesion relative to anatomical landmarks (such as the long axis of bone, joints, or vessels).",
            String["Parallel to the Long Axis of Bone", "Anterior-Posterior (AP) Orientation of Long Axis", "anterior posterior orientation of long axis", "Horizontal", "Vertical", "Radial / Sunburst", "Centripetal Enhancement", "Perilymphatic Distribution", "Symmetric / Bilateral"],
            String["Morphology"], "both", ""),
        QuestionDef("Macroscopic Pattern", "Multi-lesion spatial distributions or alignment patterns across the scan volume, highly indicative of etiology.",
            String["Linear Alignment Across Ribs ('Pearls on a string')", "Bilateral and Symmetric Distribution", "Asymmetric / Unilateral Focus", "Solitary / Isolated Focus", "Multifocal / Polyostotic (>5 foci)", "Monostotic (Single Bone)", "Scattered / Spotted Sclerosis"],
            String["Morphology"], "both", ""),
        QuestionDef("Relation to Bone Marrow (Surrounding Changes Part A)", "The impact of the lesion on the adjacent spongy marrow cavity and fat signals.",
            String["Infiltrative (Replaces Marrow Fat)", "Non-Infiltrative (Spares Marrow Fat)"],
            String["Morphology"], "bone_meta", ""),
        QuestionDef("Periosteal Reaction (Surrounding Changes Part B)", "Outer cortical bone reactions, indicative of slow remodeling vs aggressive breakthrough.",
            String["None", "Diffuse Cortical Expansion (Pagetoid)", "Thick / Solid Reaction (Callus)", "Aggressive / Sunburst / Spiculated", "Codman Triangle", "Local Cortical Hypertrophy / Pressure Erosion", "Focal/Localized Periosteal Reaction", "Multilamellated / Onion-Skin"],
            String["Morphology"], "bone_meta", ""),
        QuestionDef("Other Structural & Soft Tissue Changes (Surrounding Changes Part C)", "Pathognomonic radiological signs in adjacent soft tissues or bone cortex.",
            String["multiselect", "Cortical Thinning / Endosteal Scalloping", "Cortical Breakthrough / Destruction", "Soft-Tissue Edema / Swelling", "Associated Soft-Tissue Mass", "Hematoma-like morphology (Mimic)", "Fascicular Sign (Schwannoma MR signature)", "Beveled Edge Sign / Sequestrum (Calvarium LCH)", "Dripping Candle Wax (Melorheostosis)", "Dense Linear Striations (Osteopathia Striata)", "Lipohaemarthrosis (Fat-Fluid Level)", "Vacuum Cleft Sign (Gas in vertebral body)", "Puzzle Sign (Cortical fragment alignment)", "Fallen Fragment Sign", "Dural Tail Sign (Tapering enhancement)", "Local Tissue Infiltration (Trachea/Esophagus/Carotid)", "Perivesical Fat Stranding / Haziness", "Soap-Bubble Appearance (Pseudotrabeculation)", "Blowout Appearance (Highly Expansile)", "Nodular Septal Enhancement (Malignant septa)", "Vascularized Nidus with CT/MRI Groove", "Blade of Grass / Flame-Shaped Margin (Osteolytic Paget)", "Yarmulke Sign (Skull Paget)", "Abe Lincoln / Black Beard Sign (Mandible Paget)", "Split-Fat Sign", "Fluid-Fluid Level", "Adrenal Washout", "Seminal Vesicle Invasion (SVI)", "Direct Bladder Detrusor Infiltration", "Direct Rectal Muscularis Infiltration", "Vacuum Cleft Sign", "Puzzle Sign", "Dural Tail Sign", "Architectural Distortion", "Shepherd's Crook Deformity (Proximal Femur FD)", "Picture Frame Vertebra (Paget's)", "Eggshell Calcification (Hilar Nodes)", "Bamboo Spine (Ankylosing Spondylitis)", "Popcorn Calcification (Chondroid)"],
            String["Morphology"], "both", ""),
        QuestionDef("SUV Quantitative Metrics & References", "Standardized Uptake Value (SUV) metrics and comparisons to reference organs, acting as quantitative gates in the decision tree.",
            String["multiselect", "SUVpeak > Blood Pool SUVmean (PSMA Avid)", "SUVpeak > Spleen SUVmean", "SUVmax > 12 (Definite Primary)", "TZ Uptake > 2x Background Transition Zone", "18F-PSMA-1007 Bone Lesion with SUV < 10 (FPR 51.4%)", "Unspecified Bone Uptake (UBU)", "SUVpeak > Liver SUVmean (PROMISE ≥ 2)", "SUVpeak > Parotid SUVmean (PROMISE = 3)", "SUVpeak < Blood Pool SUVmean (PSMA Cold)", "Lesion-to-Background Ratio (LBR) > 2.5"],
            String["Quantitative"], "both", ""),
        QuestionDef("Clinical Context & Staging Variables", "Patient demographic data, treatment status, and tumor biology history which adjust diagnostic probability.",
            String["multiselect", "Patient Age < 40 Years Old (Out of Scope)", "Patient Age >= 40 Years Old", "Gleason Score > 6", "Serum PSA > 20 ng/mL", "Recent Treatment (<2mo post-radiation/surgery, or 2-4wk post-ADT)", "Heavily Pre-treated (Advanced ADT / Chemo)", "Original Primary Tumor was PSMA-Cold (~10%)", "Previously Treated Lesion (Irradiated / ADT)", "Widespread Disease (>5 malignant findings)", "Post-Splenectomy Status", "Recent COVID-19 / Viral Pneumonia (Lung uptake trap)", "Short PSA Doubling Time (PSADT < 6 months)", "History of Hyperparathyroidism (Brown Tumor risk)", "NEPC Phenotype (AR-negative / FDG-active / AR0Glyc1)", "High Genomic Risk (Decipher/Oncotype/Prolaris)", "Has >5 Other PSMA-Avid Metastases", "High Tumor Burden (>=5 Metastases)", "Low Tumor Burden (<5 Metastases)", "PSA Persistence (>0.1 ng/mL at 6wk post-RP)", "Post-BCG Treatment History", "Prior Pelvic Radiation Therapy", "History of Bisphosphonate Use", "History of Corticosteroid Use", "Sickle Cell Disease"],
            String["Clinical Context"], "both", ""),
        QuestionDef("SUV max", "Maximum & Peak SUV values in this lesion",
            String[],
            String["Quantitative"], "both", "0.0"),
        QuestionDef("SUV mean", "Mean SUV value across all voxels in this lesion",
            String[],
            String["Quantitative"], "both", "0.0"),
        QuestionDef("PRIMARY score pattern?", "Automatically calculated PRIMARY score (v1.0) based on zonal location and SUVmax.",
            String[],
            String["Prostate Analysis", "PROMISE V2"], "prostate", "Pending..."),
        QuestionDef("PSMA-RADS 2.0", "Automatically calculated PSMA-RADS v2.0 score based on location, SUV, and morphology.",
            String[],
            String["Final Assessment"], "both", "Pending..."),
        QuestionDef("Alternative Hypothesis (False Positive)", "Inferred alternative diagnosis or benign mimic based on morphological and clinical criteria.",
            String["Inflammation", "None / Malignant Suspected", "Technical Artifact", "Physiological uptake", "Small blood vessel / tubular structure", "Bone Scar / Hardware Graft", "Bone Island / Enostosis", "Osteopoikilosis / Dysplasia", "Bone Infarction / Osteonecrosis", "Trauma / Stress Fracture", "Benign Osteoporotic Collapse", "Fibrous Dysplasia", "Liposclerosing Myxofibrous Tumor (LSMFT)", "Degenerative Osteoarthritis", "Enchondroma", "Paget's Disease", "Osseous Hemangioma", "Osteoma", "Severe Osteoporosis (RID39300)", "Multiple Myeloma", "Chronic Osteomyelitis", "Brodie Abscess", "Giant Cell Tumor (GCT)", "Telangiectatic Osteosarcoma", "Osteosarcoma", "Desmoplastic Fibroma", "Blowout Metastasis (RCC / Thyroid)", "Low-Grade Central Osteosarcoma", "Trigeminal Ganglion", "Stellate Ganglion", "Coeliac Ganglion", "Hypogastric Ganglion", "Sacral Ganglion", "Sympathetic Ganglion", "Testicular Distant Nodal Route", "Sarcoidosis", "Lung Fibrosis", "Reactive Lymph Node", "Suspicious Lymph Node", "Benign Adrenal Adenoma", "Adrenal Metastasis / Malignancy", "Pancreatic Neuroendocrine Tumor (PanNET)", "Pancreatic Ductal Adenocarcinoma (PDAC)", "Accessory Spleen / Splenosis", "Schwannoma / Nerve Sheath Tumor", "Vestibular Schwannoma", "Glomus Tumor (Paraganglioma)", "Meningioma", "Liver Hemangioma", "Liver Hematoma", "CZ Mickey Mouse Base", "Symmetric BPH", "Prostatitis", "Extraprostatic extension (T3b/T4)", "PZ Prostate Cancer", "TZ Prostate Cancer", "PSMA-Cold Malignancy Suspected", "Aneurysmal Bone Cyst (ABC)", "Simple Bone Cyst (SBC)", "Radiation-Induced Sarcoma", "Brown Tumor (Hyperparathyroidism)", "Modic Type 1 Endplate Changes", "Diffuse Bone Marrow Activation (Anemia)", "Inflammatory Spondylitis (AS)", "Osteoid Osteoma", "Desmoid Tumor (Aggressive Fibromatosis)", "Nodular Fasciitis", "Lipoma / Angiolipoma / Hibernoma", "Intramuscular Myxoma", "Gynecomastia / PASH", "Elastofibroma Dorsi", "Thyroid / Parathyroid Adenoma", "Thymoma / Thymic Hyperplasia", "Cerebral Infarction (Stroke)", "Synchronous Colorectal Cancer", "Primary Lung Cancer", "Malignant Melanoma Metastasis", "Lymphoma (DLBCL / FL)", "Tuberculosis (TB)", "Diverticulitis", "Cholelithiasis (Gallbladder Stones)", "Dermatofibroma / Acrochordon", "Active Vascular Calcification", "Esophagitis / Swallowed Saliva", "Bronchogenic Cyst", "Pheochromocytoma"],
            String["Final Assessment"], "both", "Inflammation"),
        QuestionDef("Certainty", "Degree of diagnostic certainty: 0 = sure alternative hypothesis / benign mimic, 10 = sure prostate cancer",
            String["slider", "0", "10"],
            String["Final Assessment"], "both", "10"),
        QuestionDef("Comment", "Additional clinical comments or observations.",
            String[],
            String["Reporting"], "both", ""),
        QuestionDef("Caption", "Auto-generated caption for key images.",
            String[],
            String["Reporting"], "both", ""),
    ]
end

const DISPLAY_LABEL_OVERRIDES = Dict{String, String}(
    "Other Structural & Soft Tissue Changes (Surrounding Changes Part C)" => "Other Structural",
    "Relation to Bone Marrow (Surrounding Changes Part A)" => "Marrow Changes",
    "Periosteal Reaction (Surrounding Changes Part B)" => "Periosteal React",
    "Macroscopic Pattern" => "Macro Pattern",
    "Inner Texture / Density / Attenuation" => "Inner Texture/HU",
    "Border and Margin" => "Border / Margin",
    "Lesion Shape" => "Shape",
    "Lesion Orientation" => "Orientation",
    "SUV Quantitative Metrics & References" => "SUV Metrics/Ref",
    "Clinical Context & Staging Variables" => "Clinical Context",
    "Alternative Hypothesis (False Positive)" => "Alt. Hypothesis",
    "PRIMARY score pattern?" => "PRIMARY Pattern",
    "Lesion tracking name?" => "Tracking Name",
    "SUV max" => "SUV max",
    "SUV mean" => "SUV mean",
)

function load_schema()::Vector{QuestionDef}
    isempty(_schema_cache[]) || return _schema_cache[]
    def_json_p = get_def_json_path()
    if !isfile(def_json_p)
        @warn "def.json not found at $(def_json_p), falling back to builtin 20-question schema"
        _schema_cache[] = _builtin_schema()
        return _schema_cache[]
    end
    raw = JSON.parse(read(def_json_p, String))
    result = QuestionDef[]
    for q in raw
        # JSON.parse returns String keys
        short_q = get(q, "short q", get(q, "short_q", ""))
        opts = String[string(s) for s in get(q, "allowed_answer", Any[])]
        cats = String[string(c) for c in get(q, "category",       Any[])]
        push!(result, QuestionDef(
            string(short_q),
            string(get(q, "full", "")),
            opts,
            cats,
            string(get(q, "meta_or_prostate", "both")),
            string(get(q, "default_answer", ""))
        ))
    end
    if !any(q -> q.short == "SUV mean", result)
        suv_max_idx = findfirst(q -> q.short == "SUV max", result)
        suv_mean_q = QuestionDef("SUV mean", "Mean SUV value across all voxels in this lesion", String[], String["Quantitative"], "both", "0.0")
        if suv_max_idx !== nothing
            insert!(result, suv_max_idx + 1, suv_mean_q)
        else
            push!(result, suv_mean_q)
        end
    end
    if !any(q -> q.short == "Caption", result)
        push!(result, QuestionDef("Caption", "Auto-generated caption for key images.", String[], String["Reporting"], "both", ""))
    end
    _schema_cache[] = result
    return result
end

# ─── RadLex ──────────────────────────────────────────────────────────────────
const _radlex_cache = Ref{Vector{String}}(String[])
const RADLEX_MAX_TERMS = 2000

function load_radlex()::Vector{String}
    isempty(_radlex_cache[]) || return _radlex_cache[]
    terms = String[]
    radlex_p = get_radlex_csv_path()
    if isfile(radlex_p)
        for (i, line) in enumerate(eachline(radlex_p))
            i == 1 && continue   # skip header
            parts = split(line, ','; limit = 4)
            length(parts) >= 2 || continue
            rid   = strip(parts[1])
            label = strip(parts[2])
            (isempty(rid) || isempty(label)) && continue
            push!(terms, "$(rid) - $(label)")
            # Removed truncation to load all 45k terms for SQLite FTS5 search
        end
        @info "Loaded $(length(terms)) RadLex terms"
    else
        @warn "RadLex CSV not found at $(get_radlex_csv_path())"
    end
    _radlex_cache[] = isempty(terms) ? ["(none)"] : sort(terms)
    _build_fts!("radlex_fts", _radlex_cache[])
    return _radlex_cache[]
end

# ─── Anatomy Ontology (FoundationalAnatomy.csv) for Base Anatomy autocomplete ─
const _anatomy_cache = Ref{Vector{String}}(String[])
const _searchable_lc_cache = Ref{Vector{String}}(String[])  # Pre-computed lowercase for fast filtering

# Common clinical anatomy terms that clinicians actually search for
const CLINICAL_ANATOMY_ALIASES = [
    "Iliac Bone", "Pelvic Bone", "Hip Bone", "Innominate Bone",
    "Thoracic Vertebra", "Lumbar Vertebra", "Cervical Vertebra", "Sacral Vertebra",
    "Sacrum", "Coccyx", "Rib", "Costal Bone",
    "Femur", "Humerus", "Tibia", "Fibula", "Radius", "Ulna",
    "Scapula", "Clavicle", "Sternum", "Mandible", "Skull", "Calvarium",
    "Prostate Gland", "Seminal Vesicle", "Urinary Bladder",
    "Kidney", "Liver", "Lung", "Spleen", "Adrenal Gland", "Pancreas",
    "Lymph Node", "Inguinal Lymph Node", "Iliac Lymph Node", "Para-aortic Lymph Node",
    "Obturator Lymph Node", "External Iliac Lymph Node", "Internal Iliac Lymph Node",
    "Aorta", "Iliac Artery", "Iliac Vein",
    "Gluteal Muscle", "Psoas Muscle", "Sartorius Muscle", "Quadriceps Muscle",
    # ── Clinical lymph node station names (for Anatomical Details searchable menus) ──
    # Pelvic / Abdominal non-station
    "Obturator Lymph Node (Left)", "Obturator Lymph Node (Right)",
    "Internal Iliac Lymph Node (Left)", "Internal Iliac Lymph Node (Right)",
    "External Iliac Lymph Node (Left)", "External Iliac Lymph Node (Right)",
    "Common Iliac Lymph Node (Left)", "Common Iliac Lymph Node (Right)",
    "Presacral Lymph Node", "Pararectal Lymph Node",
    "Mesenteric Interenteric Lymph Node",
    "Renal Hilar Lymph Node (Left)", "Renal Hilar Lymph Node (Right)",
    "Para-Aortic Lymph Node",
    # JGCA gastric stations
    "Station 10 Splenic Hilum Lymph Node",
    "Station 11 Splenic Artery Lymph Node",
    "Station 13 Posterior Pancreaticoduodenal Lymph Node",
    "Station 14 Superior Mesenteric Artery (SMA) Lymph Node",
    "Station 16a1 Aortic Hiatus Lymph Node",
    "Station 16a2 Upper Middle Paraaortic Lymph Node",
    "Station 16b1 Lower Middle Paraaortic Lymph Node",
    "Station 16b2 Caudal Paraaortic Lymph Node",
    "Station 17 Anterior Pancreaticoduodenal Lymph Node",
    "Station 1/2 Paracardial Lymph Node",
    "Station 1 Right Paracardial Lymph Node",
    "Station 2 Left Paracardial Lymph Node",
    "Station 3 Lesser Curvature Lymph Node",
    "Station 4 Greater Curvature Lymph Node",
    "Station 5/6 Pyloric Lymph Node",
    "Station 5 Suprapyloric Lymph Node",
    "Station 6 Infrapyloric Lymph Node",
    "Station 7 Left Gastric Lymph Node",
    "Station 8 Common Hepatic Lymph Node",
    "Station 9 Celiac Lymph Node",
    "Inferior Pancreatic Lymph Node",
    # Inguinal
    "Deep Inguinal Lymph Node (Left)", "Deep Inguinal Lymph Node (Right)",
    "Superficial Inguinal Lymph Node (Left)", "Superficial Inguinal Lymph Node (Right)",
    # Axillary
    "Axillary Level I Lymph Node (Left)", "Axillary Level I Lymph Node (Right)",
    "Axillary Level II Lymph Node (Left)", "Axillary Level II Lymph Node (Right)",
    "Axillary Level III Lymph Node (Left)", "Axillary Level III Lymph Node (Right)",
    "Rotter Interpectoral Lymph Node (Left)", "Rotter Interpectoral Lymph Node (Right)",
    # Thoracic / Mediastinal (IASLC)
    "Internal Mammary Lymph Node (Left)", "Internal Mammary Lymph Node (Right)",
    "Station 2L Upper Paratracheal Lymph Node", "Station 2R Upper Paratracheal Lymph Node",
    "Station 3A Prevascular Lymph Node (Left)", "Station 3A Prevascular Lymph Node (Right)",
    "Station 3P Retrotracheal Lymph Node (Left)", "Station 3P Retrotracheal Lymph Node (Right)",
    "Station 4L Lower Paratracheal Lymph Node", "Station 4R Lower Paratracheal Lymph Node",
    "Station 5 Subaortic (AP Window) Lymph Node",
    "Station 6 Paraaortic (Ascending Aorta) Lymph Node",
    "Station 7 Subcarinal Lymph Node",
    "Station 8 Paraesophageal Lymph Node (Left)", "Station 8 Paraesophageal Lymph Node (Right)",
    "Station 10/11 Hilar / Interlobar Lymph Node (Left)", "Station 10/11 Hilar / Interlobar Lymph Node (Right)",
    "Prepericardial Lymph Node (Left)", "Prepericardial Lymph Node (Right)",
    "Supraclavicular Lymph Node (Left)", "Supraclavicular Lymph Node (Right)",
    # Neck levels
    "Neck Level Ia Submental Lymph Node",
    "Neck Level Ib Submandibular Lymph Node (Left)", "Neck Level Ib Submandibular Lymph Node (Right)",
    "Neck Level IIa Upper Jugular Lymph Node (Left)", "Neck Level IIa Upper Jugular Lymph Node (Right)",
    "Neck Level IIb Upper Jugular Lymph Node (Left)", "Neck Level IIb Upper Jugular Lymph Node (Right)",
    "Neck Level III Middle Jugular Lymph Node (Left)", "Neck Level III Middle Jugular Lymph Node (Right)",
    "Neck Level IV Lower Jugular Lymph Node (Left)", "Neck Level IV Lower Jugular Lymph Node (Right)",
    "Neck Level Va Upper Posterior Triangle Lymph Node (Left)", "Neck Level Va Upper Posterior Triangle Lymph Node (Right)",
    "Neck Level VI Anterior Cervical Lymph Node",
    "Neck Level Xb Occipital Lymph Node (Left)", "Neck Level Xb Occipital Lymph Node (Right)",
    "Parotid Lymph Node (Left)", "Parotid Lymph Node (Right)",
    "Retropharyngeal Lymph Node"
]

"""Load UBERON anatomy terms from FoundationalAnatomy.csv for Base Anatomy search/autocomplete.
Only loads actual anatomy terms (UBERON: IDs), skipping GO, CHEBI, CL, NCBITaxon etc.
Prepends common clinical aliases for quick access."""
function load_anatomy_ontology()::Vector{String}
    isempty(_anatomy_cache[]) || return _anatomy_cache[]
    terms = String[]
    anatomy_p = get_anatomy_csv_path()
    if isfile(anatomy_p)
        seen = Set{String}()
        for (i, line) in enumerate(eachline(anatomy_p))
            i == 1 && continue   # header: Name,ID
            parts = split(strip(line), ','; limit = 2)
            length(parts) >= 2 || continue
            label = strip(parts[1])
            id_str = strip(parts[2])
            isempty(label) && continue
            # Only keep UBERON terms (actual anatomy structures)
            startswith(id_str, "UBERON:") || continue
            lbl_low = lowercase(label)
            if !(lbl_low in seen)
                push!(seen, lbl_low)
                push!(terms, label)
            end
        end
        @info "Loaded $(length(terms)) UBERON anatomy terms for Base Anatomy autocomplete (filtered from CSV)"
    else
        @warn "FoundationalAnatomy CSV not found at $(get_anatomy_csv_path())"
    end
    # Prepend clinical aliases (deduped against UBERON terms)
    alias_terms = String[]
    for a in CLINICAL_ANATOMY_ALIASES
        if !(lowercase(a) in Set(lowercase(t) for t in terms))
            push!(alias_terms, a)
        end
    end
    combined = vcat(sort(alias_terms), sort(terms))
    _anatomy_cache[] = isempty(combined) ? ["(none)"] : combined
    # Pre-compute lowercase for fast searchable_menu filtering
    _searchable_lc_cache[] = [lowercase(t) for t in _anatomy_cache[]]
    # Build FTS5 index for high-performance ranked search
    _build_fts!("anatomy_fts", _anatomy_cache[])
    return _anatomy_cache[]
end

# ─── In-Memory SQLite FTS5 Anatomy Search Engine ─────────────────────────────
const _fts_db = Ref{Union{Nothing, SQLite.DB}}(nothing)

function _init_fts_db!()
    if _fts_db[] === nothing
        _fts_db[] = SQLite.DB()
    end
    return _fts_db[]
end

# Clinical synonym expansion for search queries
const CLINICAL_SYNONYMS = Dict{String, String}(
    "cortical bone" => "compact bone",
    "spongy bone" => "trabecular bone",
    "cancellous bone" => "trabecular bone",
    "spinal canal" => "vertebral foramen",
    "backbone" => "vertebral column",
    "kneecap" => "patella",
    "shoulder blade" => "scapula",
    "collar bone" => "clavicle",
    "shin bone" => "tibia",
    "thigh bone" => "femur",
    "hip bone" => "innominate bone",
    "breast bone" => "sternum",
    "voice box" => "larynx",
    "windpipe" => "trachea",
)

"""Build in-memory SQLite FTS5 index from terms for high-performance search."""
function _build_fts!(table::String, terms::Vector{String})
    try
        db = _init_fts_db!()
        DBInterface.execute(db, "DROP TABLE IF EXISTS $(table);")
        DBInterface.execute(db, """CREATE VIRTUAL TABLE $(table) USING fts5(
            term, tokenize="unicode61", prefix="1,2,3"
        );""")
        for t in terms
            DBInterface.execute(db, "INSERT INTO $(table) (term) VALUES (?);", [t])
        end
        @info "[FTS] Built FTS5 index '$table' with $(length(terms)) terms"
    catch e
        @warn "[FTS] Failed to build FTS5 index for '$table': $e"
    end
end

"""Search terms using FTS5 with BM25 ranking and prefix matching."""
function fts_search(table::String, query::String; limit::Int=25)::Vector{String}
    db = _fts_db[]
    db === nothing && return String[]
    q = lowercase(strip(query))
    isempty(q) && return String[]
    
    if table == "anatomy_fts"
        # Expand clinical synonyms
        for (syn, canonical) in CLINICAL_SYNONYMS
            if occursin(syn, q)
                q = replace(q, syn => canonical)
            end
        end
        # Normalize plurals
        q = replace(q, r"(ae|es|s)$" => "")
    end
    
    # Build FTS5 query: last token gets * for prefix/autocomplete matching
    tokens = split(q)
    isempty(tokens) && return String[]
    fts_query = if length(tokens) == 1
        tokens[1] * "*"
    else
        join(tokens[1:end-1], " ") * " " * tokens[end] * "*"
    end
    
    results = String[]
    try
        for row in DBInterface.execute(db,
            "SELECT term FROM $(table) WHERE $(table) MATCH ? ORDER BY rank LIMIT ?;",
            [fts_query, limit])
            push!(results, row.term)
        end
    catch e
        @debug "[FTS] Query failed on '$table' for '$fts_query': $e"
    end
    return results
end

# ─── JSON Anatomy Mapping (max_anatomy → ontology) ──────────────────────────
const _anatomy_mapping_cache = Ref{Dict{String,Any}}(Dict{String,Any}())

"""Load the hand-crafted max_anatomy → UBERON ontology mapping from JSON."""
function load_anatomy_mapping()::Dict{String,Any}
    isempty(_anatomy_mapping_cache[]) || return _anatomy_mapping_cache[]
    mapping_p = get_anatomy_mapping_path()
    if isfile(mapping_p)
        try
            raw = JSON.parsefile(mapping_p)
            # Normalize all keys to lowercase for reliable lookup
            normalized = Dict{String,Any}()
            for (k, v) in raw
                normalized[lowercase(k)] = v
                # Also keep original case key for backward compatibility
                normalized[k] = v
            end
            _anatomy_mapping_cache[] = normalized
            println("[ANATOMY] Loaded $(length(raw)) max_anatomy→ontology mappings ($(length(normalized)) with normalized keys)"); flush(stdout)
        catch e
            println("[ANATOMY] Failed to load anatomy mapping JSON: $e"); flush(stdout)
            @warn "Failed to load anatomy mapping JSON: $e"
        end
    else
        println("[ANATOMY] Anatomy mapping JSON not found at $(mapping_p)"); flush(stdout)
        @warn "Anatomy mapping JSON not found at $(mapping_p)"
    end
    return _anatomy_mapping_cache[]
end

"""
    lookup_anatomy(raw_organ) → Dict or nothing

Look up a raw max_anatomy organ name in the JSON mapping.
Returns a Dict with keys: "detailed", "generalized", "side", "anatomic_location", "lesion_type".
"""
function _lookup_numbered_rib_entry(mapping::Dict{String, Any}, key::AbstractString)
    norm = lowercase(strip(replace(string(key), r"[\s\-]+" => "_")))
    # e.g. "nvseg_left_rib_5", "left_rib_5", "rib_left_5", "right rib 12", "left rib 10 (uberon)"
    m = match(r"^(?:nvseg_)?(left|right)_rib_(\d{1,2})(?:_\(uberon\))?$", norm)
    if m === nothing
        m = match(r"^rib_(left|right)_(\d{1,2})(?:_\(uberon\))?$", norm)
    end
    if m !== nothing
        num = tryparse(Int, m.captures[2])
        if num !== nothing && 1 <= num <= 12
            canon = "rib_$(m.captures[1])_$(num)"
            haskey(mapping, canon) && return mapping[canon]
        end
    end
    # Side-less numbered rib: "rib 5", "rib_5", "rib 10 (UBERON)"
    m_bare = match(r"^rib_(\d{1,2})(?:_\(uberon\))?$", norm)
    if m_bare !== nothing
        num = tryparse(Int, m_bare.captures[1])
        if num !== nothing && 1 <= num <= 12
            return Dict{String, Any}(
                "detailed" => "rib $(num) (UBERON)",
                "generalized" => "rib (UBERON)",
                "side" => "",
                "anatomic_location" => "Axial Skeleton (Spine, Pelvis, Ribs, Skull, Sternum, Clavicles)",
                "lesion_type" => "Bone Meta",
                "anatomical_sublocation" => "Medullary Cavity (Intramedullary/Marrow)"
            )
        end
    end
    return nothing
end

function lookup_anatomy(raw_organ::AbstractString)
    isempty(raw_organ) && return nothing
    mapping = load_anatomy_mapping()
    key = lowercase(strip(raw_organ))
    if haskey(mapping, key)
        return mapping[key]
    end
    # Try case-preserving exact match as fallback
    stripped = strip(raw_organ)
    if haskey(mapping, stripped)
        return mapping[stripped]
    end
    # Resolve numbered rib aliases before suffix/substring fallbacks (prevents rib 10..12 matching rib 1)
    rib_hit = _lookup_numbered_rib_entry(mapping, key)
    rib_hit !== nothing && return rib_hit
    # Try stripping _left/_right suffix
    for suffix in ["_left", "_right"]
        if endswith(key, suffix)
            base = key[1:end-length(suffix)]
            if haskey(mapping, base)
                return mapping[base]
            end
        end
    end
    # Try substring match: find the JSON key that contains the query or vice versa
    # e.g., "adductor" matches "thigh_medial_compartment" → no, but "adductor_left" matches "adductor_left"
    # This handles cases where the raw_organ is a shortened/alias name
    best_match = nothing
    best_len = 0
    for (mk, mv) in mapping
        # Check if the raw_organ key contains a JSON key or vice versa
        if occursin(key, mk) || occursin(mk, key)
            if length(mk) > best_len  # prefer longer (more specific) matches
                best_match = mv
                best_len = length(mk)
            end
        end
    end
    best_match !== nothing && return best_match
    # NOT FOUND is normal for clinical lesion names — no log needed
    return nothing
end

# ─── Static TotalSegmentator → Anatomy Mapping ──────────────────────────────
# Deterministic mapping from raw TS segment names to clean anatomy labels.
# Matches the Slicer extension's parseAndMapToOntology output.
const TS_TO_ANATOMY = Dict{String, String}(
    # Bones
    "femur" => "Femur", "hip" => "Hip Bone", "sacrum" => "Sacrum",
    "skull" => "Skull", "sternum" => "Sternum", "scapula" => "Scapula",
    "clavicula" => "Clavicle", "humerus" => "Humerus",
    # Vertebrae (individual)
    "vertebrae_c1" => "C1 Vertebra", "vertebrae_c2" => "C2 Vertebra",
    "vertebrae_c3" => "C3 Vertebra", "vertebrae_c4" => "C4 Vertebra",
    "vertebrae_c5" => "C5 Vertebra", "vertebrae_c6" => "C6 Vertebra",
    "vertebrae_c7" => "C7 Vertebra",
    "vertebrae_t1" => "T1 Vertebra", "vertebrae_t2" => "T2 Vertebra",
    "vertebrae_t3" => "T3 Vertebra", "vertebrae_t4" => "T4 Vertebra",
    "vertebrae_t5" => "T5 Vertebra", "vertebrae_t6" => "T6 Vertebra",
    "vertebrae_t7" => "T7 Vertebra", "vertebrae_t8" => "T8 Vertebra",
    "vertebrae_t9" => "T9 Vertebra", "vertebrae_t10" => "T10 Vertebra",
    "vertebrae_t11" => "T11 Vertebra", "vertebrae_t12" => "T12 Vertebra",
    "vertebrae_l1" => "L1 Vertebra", "vertebrae_l2" => "L2 Vertebra",
    "vertebrae_l3" => "L3 Vertebra", "vertebrae_l4" => "L4 Vertebra",
    "vertebrae_l5" => "L5 Vertebra", "vertebrae_s1" => "S1 Vertebra",
    "vertebrae" => "Vertebra",
    # Ribs (base name — number appended dynamically)
    "rib" => "Rib",
    # Organs
    "liver" => "Liver", "spleen" => "Spleen", "kidney" => "Kidney",
    "pancreas" => "Pancreas", "stomach" => "Stomach",
    "gallbladder" => "Gallbladder", "esophagus" => "Esophagus",
    "colon" => "Colon", "duodenum" => "Duodenum", "small_bowel" => "Small Bowel",
    "lung_upper_lobe" => "Lung Upper Lobe", "lung_lower_lobe" => "Lung Lower Lobe",
    "lung_middle_lobe" => "Lung Middle Lobe",
    "brain" => "Brain", "prostate" => "Prostate Gland", "prostate_gland" => "Prostate Gland",
    "peripheral_zone" => "Peripheral Zone", "transition_zone" => "Transition Zone",
    "central_zone" => "Central Zone", "anterior_fibromuscular_stroma" => "Anterior Fibromuscular Stroma",
    "urethra" => "Prostatic Urethra", "periurethral_glands" => "Periurethral Glands",
    "seminal_vesicle" => "Seminal Vesicle", "seminal_vesicle_left" => "Seminal Vesicle Left",
    "seminal_vesicle_right" => "Seminal Vesicle Right",
    "lacrimal_gland" => "Lacrimal Gland", "lacrimal_gland_left" => "Lacrimal Gland Left",
    "lacrimal_gland_right" => "Lacrimal Gland Right",
    "pituitary_gland" => "Pituitary Gland", "optic_chiasm" => "Optic Chiasm",
    "sigmoid_colon" => "Sigmoid Colon",
    "urinary_bladder" => "Urinary Bladder", "thyroid_gland" => "Thyroid Gland",
    "adrenal_gland" => "Adrenal Gland",
    # Vasculature
    "aorta" => "Aorta", "pulmonary_artery" => "Pulmonary Artery",
    "iliac_artery" => "Iliac Artery", "iliac_vena" => "Iliac Vein",
    # Heart
    "heart_myocardium" => "Heart Myocardium",
    "heart_atrium" => "Heart Atrium", "heart_ventricle" => "Heart Ventricle",
    # Muscles
    "gluteus_maximus" => "Gluteus Maximus", "gluteus_medius" => "Gluteus Medius",
    "gluteus_minimus" => "Gluteus Minimus", "psoas_major" => "Psoas Major",
    "rectus_abdominis" => "Rectus Abdominis", "autocad_muscle" => "Muscle",
    # Other
    "trachea" => "Trachea", "face" => "Face",
)

"""
    map_ts_to_anatomy(raw_ts_name) → (anatomy_label, side)

Maps raw TotalSegmentator segment names to clean anatomy labels + side.
Handles all TS naming patterns:
- Simple: "liver" → ("Liver", "")
- Sided: "femur_left" → ("Femur", "Left")
- Numbered+Sided: "rib_left_4" → ("Rib 4", "Left")
- Vertebrae: "vertebrae_T5" → ("T5 Vertebra", "")
"""
function map_ts_to_anatomy(raw_ts_name::String)
    isempty(raw_ts_name) && return ("", "")
    name_low = replace(lowercase(strip(raw_ts_name)), r"^nvseg_" => "")
    side = ""
    
    # Extract side from anywhere in name: "rib_left_4" -> side="Left", core="rib_4";
    # "left_rib_4" -> side="Left", core="rib_4"
    if occursin("_left", name_low)
        side = "Left"
        name_low = replace(name_low, "_left" => ""; count=1)
    elseif startswith(name_low, "left_")
        side = "Left"
        name_low = replace(name_low, r"^left_" => ""; count=1)
    elseif occursin("_right", name_low)
        side = "Right"
        name_low = replace(name_low, "_right" => ""; count=1)
    elseif startswith(name_low, "right_")
        side = "Right"
        name_low = replace(name_low, r"^right_" => ""; count=1)
    end
    
    # Clean up doubled/trailing underscores: "rib__4" → "rib_4"
    name_low = replace(name_low, "__" => "_")
    name_low = strip(name_low, '_')
    
    # 1. Exact match in static table
    haskey(TS_TO_ANATOMY, name_low) && return (TS_TO_ANATOMY[name_low], side)
    
    # 2. Strip trailing number for numbered items: "rib_4" → base="rib", num="4"
    last_us = findlast('_', name_low)
    if last_us !== nothing
        base = name_low[1:last_us-1]
        num = name_low[last_us+1:end]
        if !isempty(num) && all(isdigit, num)
            if haskey(TS_TO_ANATOMY, base)
                return ("$(TS_TO_ANATOMY[base]) $num", side)
            end
        end
    end
    
    # 3. Fallback: title-case with underscores→spaces
    return (titlecase(replace(name_low, "_" => " ")), side)
end

# ─── Persistence ─────────────────────────────────────────────────────────────

"""
    parse_lesion_id(id_str::String) -> Union{Int, Nothing}

Extract the numeric lesion ID from a display string.
Handles formats: "1: Femur", "1 - New Lesion", "1: liver [Grp 1, 3 TPs]", "1", etc.
"""
function parse_lesion_id(id_str::String)::Union{Int, Nothing}
    cp = findfirst(':', id_str)
    dash = cp === nothing ? findfirst(" - ", id_str) : nothing
    ns = if cp !== nothing
        strip(id_str[1:cp-1])
    elseif dash !== nothing
        strip(id_str[1:first(dash)-1])
    else
        strip(id_str)
    end
    return tryparse(Int, ns)
end

"""
    remove_lesion_from_ui!(lid::Int) -> Union{Nothing, Int}

Removes a deleted lesion from the UI dropdown and selection list, selecting
the previous lesion in the queue (or the first remaining entry if none preceded it).
"""
function remove_lesion_from_ui!(lid::Int)::Union{Nothing, Int}
    if haskey(_lmw_observables, :lesion_ids) && haskey(_lmw_observables, :active_lesion_id)
        l_ids = _lmw_observables[:lesion_ids]
        act_id = _lmw_observables[:active_lesion_id]
        curr = copy(l_ids[])
        del_idx = findfirst(opt -> parse_lesion_id(opt) == lid, curr)
        filtered = filter(opt -> parse_lesion_id(opt) != lid, curr)
        if isempty(filtered)
            filtered = ["(none)"]
        end
        target_opt = if del_idx !== nothing && del_idx > 1
            filtered[min(del_idx - 1, length(filtered))]
        else
            filtered[1]
        end
        l_ids[] = filtered
        cur_lid = parse_lesion_id(act_id[])
        if cur_lid == lid || !(act_id[] in filtered)
            act_id[] = target_opt
        end
        return parse_lesion_id(act_id[])
    end
    return nothing
end

"""
    add_or_restore_lesion_in_ui!(lid::Int, d_name::String="Lesion")

Restores or adds a lesion to the UI dropdown and selects it.
"""
function add_or_restore_lesion_in_ui!(lid::Int, d_name::String="Lesion")
    if haskey(_lmw_observables, :lesion_ids) && haskey(_lmw_observables, :active_lesion_id)
        l_ids = _lmw_observables[:lesion_ids]
        act_id = _lmw_observables[:active_lesion_id]
        curr = copy(l_ids[])
        filter!(opt -> opt != "(none)" && parse_lesion_id(opt) != lid, curr)
        clean_disp = replace(d_name, Regex("^$(lid):\\s*") => "")
        new_entry = "$lid: $clean_disp"
        push!(curr, new_entry)
        sort!(curr, by = opt -> (p = parse_lesion_id(opt); p === nothing ? 9999 : p))
        l_ids[] = curr
        act_id[] = new_entry
    end
end
export remove_lesion_from_ui!, add_or_restore_lesion_in_ui!

"""
    _extract_z_from_entry(entry::AbstractDict, lid::Union{Int,Nothing}=nothing) -> Int

Extract physical Z coordinate from an annotation entry or cache.
Checks `_Centroid`, `Centroid`, `_Slice_Z`, `Slice_Z`, and `_MEH.lesion_centroids_cache`.
"""
function _extract_z_from_entry(entry::AbstractDict, lid::Union{Int,Nothing}=nothing)::Int
    # 1. From _Centroid or Centroid
    for ck in ("_Centroid", "Centroid")
        if haskey(entry, ck)
            c = entry[ck]
            if (c isa AbstractVector || c isa Tuple) && length(c) >= 3
                pz = tryparse(Float64, string(c[3]))
                pz !== nothing && return Int(round(pz))
            elseif c isa AbstractString
                m = match(r"\[?\s*([0-9\.\-]+)\s*,\s*([0-9\.\-]+)\s*,\s*([0-9\.\-]+)\s*\]?", c)
                if m !== nothing
                    pz = tryparse(Float64, m.captures[3])
                    pz !== nothing && return Int(round(pz))
                end
            end
        end
    end
    # 2. From _Slice_Z or Slice_Z
    for zk in ("_Slice_Z", "Slice_Z")
        if haskey(entry, zk)
            v = entry[zk]
            if v isa Number
                return Int(round(v))
            elseif v isa AbstractString
                pz = tryparse(Float64, v)
                pz !== nothing && return Int(round(pz))
            end
        end
    end
    # 3. From MakieEventHandlers lesion_centroids_cache
    if lid !== nothing && lid > 0
        try
            _MEH = parentmodule(@__MODULE__).SegmentationDisplay.MakieEventHandlers
            cur_tp = try _MEH.current_tp_index[] catch; 0 end
            cent = get(_MEH.lesion_centroids_cache, (cur_tp, lid), get(_MEH.lesion_centroids_cache, (0, lid), get(_MEH.lesion_centroids_cache, lid, nothing)))
            if cent !== nothing && length(cent) >= 3
                return Int(round(cent[3]))
            end
        catch; end
    end
    return 0
end

"""
    get_lesion_state(db::Dict, key::String) -> Dict{String,Any}

Robust lookup of lesion metadata from database `db` by exact key match or numeric lesion ID.
Handles keys like "1", "1: Femur", "1: Femur [Grp 1, 3 TPs]", etc.
"""
function get_lesion_state(db::Dict, key::String)::Dict{String,Any}
    res = Dict{String,Any}()
    lid = parse_lesion_id(key)
    
    # 1. Prefer canonical integer string key (e.g. "1") since modern saves and flushes use this
    if lid !== nothing
        lid_str = string(lid)
        if haskey(db, lid_str)
            v = db[lid_str]
            res = v isa AbstractDict ? Dict{String,Any}(string(ik) => iv for (ik, iv) in v) : Dict{String,Any}()
        end
    end
    
    # 2. Exact match on display key if not found under canonical key
    if isempty(res) && haskey(db, key)
        v = db[key]
        res = v isa AbstractDict ? Dict{String,Any}(string(ik) => iv for (ik, iv) in v) : Dict{String,Any}()
    end
    
    # 3. Backward compat: search all display-name keys, prefer the one with most data
    if isempty(res) && lid !== nothing
        best_v = Dict{String,Any}()
        best_count = 0
        for (k, v) in db
            k_lid = parse_lesion_id(k)
            if k_lid == lid && v isa AbstractDict && length(v) > best_count
                best_v = Dict{String,Any}(string(ik) => iv for (ik, iv) in v)
                best_count = length(v)
            end
        end
        res = best_v
    end
    
    # Sanitize loaded BaseAnatomy against physical Z-axis location
    # Skip when user explicitly edited the anatomy — respect their choice
    is_user_edited = let v = get(res, "_user_edited_anatomy", false)
        v === true || v == "true" || v == 1 || v == "1"
    end
    if !is_user_edited && !isempty(res) && haskey(res, "BaseAnatomy")
        ba = res["BaseAnatomy"]
        lid = parse_lesion_id(key)
        cz = _extract_z_from_entry(res, lid)
        if cz > 0
            LA_mod = try _MEH._get_la() catch; try parentmodule(@__MODULE__).LesionAssociation catch; nothing end end
            if LA_mod !== nothing
                tot_z = try _MEH.volume_z_size[] catch; 0 end
                tot_z = tot_z > 0 ? tot_z : 326
                _, clean_ba = LA_mod.sanitize_anatomy_by_z("", ba, cz, tot_z)
                if isempty(clean_ba)
                    delete!(res, "BaseAnatomy")
                    delete!(res, "BaseAnatomySide")
                    delete!(res, "Anatomic Location")
                    delete!(res, "Anatomical Sublocation")
                end
            end
        end
    end
    
    return res
end

# ─── Edit History Tracking ────────────────────────────────────────────────────
# Tracks all metadata modifications per lesion (excluding imaging tensor data).

"""Fields excluded from edit history diff tracking (internal/computed/windowing/meta-meta)."""
const _EDIT_HISTORY_EXCLUDED_FIELDS = Set{String}([
    "_last_modified_by", "_last_modified_at",
    "_CT_Min", "_CT_Max", "_PET_Min", "_PET_Max", "_SPECT_Min", "_SPECT_Max",
    "_display_name", "_Centroid", "_Diameter_mm", "_Volume_cc", "_Volume_mm3",
    "_Slice_Z", "_TimePoint", "_Modality", "_NodeName",
    "_last_seg_edit_by", "_last_seg_edit_at", "_last_seg_edit_tool",
    "_edit_history", "_user_edited_anatomy",
])

"""Maximum number of edit history entries per lesion (safety cap)."""
const _MAX_EDIT_HISTORY = 500

"""
    _compute_metadata_diff(old, new) -> Vector{Dict{String,String}}

Computes field-level differences between old and new lesion states,
excluding internal/computed/windowing fields and imaging tensor data.
"""
function _compute_metadata_diff(old::AbstractDict, new::AbstractDict)
    changes = Dict{String,String}[]
    all_keys = union(keys(old), keys(new))
    for k in all_keys
        k in _EDIT_HISTORY_EXCLUDED_FIELDS && continue
        startswith(k, "_") && continue  # skip all internal fields
        old_v = string(get(old, k, ""))
        new_v = string(get(new, k, ""))
        if old_v != new_v
            push!(changes, Dict{String,String}("field" => k, "old" => old_v, "new" => new_v))
        end
    end
    return changes
end

"""
    _append_edit_history!(new_state, old_state)

Compares new_state against old_state, and if there are meaningful metadata changes,
appends an edit record to new_state["_edit_history"].
Carries over existing history from old_state. Caps at _MAX_EDIT_HISTORY entries.
"""
function _append_edit_history!(new_state::Dict, old_state::AbstractDict)
    existing = get(old_state, "_edit_history", Any[])
    if existing isa AbstractString
        try existing = JSON.parse(existing) catch; existing = Any[] end
    end
    if !(existing isa AbstractArray)
        existing = Any[]
    end
    existing = collect(Any, existing)
    
    changes = _compute_metadata_diff(old_state, new_state)
    
    if !isempty(changes)
        entry = Dict{String,Any}(
            "user"      => _get_current_username(),
            "timestamp" => Dates.format(Dates.now(), "yyyy-mm-ddTHH:MM:SS"),
            "action"    => "metadata_edit",
            "changes"   => changes
        )
        push!(existing, entry)
        if length(existing) > _MAX_EDIT_HISTORY
            existing = existing[end-_MAX_EDIT_HISTORY+1:end]
        end
    end
    
    new_state["_edit_history"] = existing

    # Accumulate manually edited fields
    manual_fields = Set{String}()
    if haskey(old_state, "_manually_edited_fields")
        m_old = old_state["_manually_edited_fields"]
        if m_old isa AbstractVector
            union!(manual_fields, string.(m_old))
        end
    end
    for c in changes
        f_name = get(c, "field", "")
        !isempty(f_name) && push!(manual_fields, f_name)
    end
    if get(new_state, "_user_edited_anatomy", false) in (true, "true", 1, "1") || get(old_state, "_user_edited_anatomy", false) in (true, "true", 1, "1")
        push!(manual_fields, "BaseAnatomy")
        push!(manual_fields, "BaseAnatomySide")
    end
    new_state["_manually_edited_fields"] = sort(collect(manual_fields))
end

"""
    _append_seg_edit_to_history!(lesion_data, user, tool)

Records the last segmentation edit event (user, timestamp, tool) directly on the lesion dict.
Does not add image mask edits to the full _edit_history list to conserve disk and memory space.
"""
function _append_seg_edit_to_history!(lesion_data::AbstractDict, user::String, tool::String="paint_brush")
    u = isempty(user) ? _get_current_username() : user
    lesion_data["_last_seg_edit_by"] = u
    lesion_data["_last_seg_edit_at"] = Dates.format(Dates.now(), "yyyy-mm-ddTHH:MM:SS")
    lesion_data["_last_seg_edit_tool"] = tool
end

"""
    _migrate_db(raw_db::Dict) -> Dict{String,Any}

Migrate database keys to canonical numeric IDs (e.g. "1", "2").
Merges duplicate/stale entries for the same lesion ID by retaining all fields,
preferring newer/more populated entries when keys collide.
"""
function _migrate_db(raw_db::Dict)::Dict{String,Any}
    migrated = Dict{String, Any}()
    for (k, v) in raw_db
        sk = string(k)
        if startswith(sk, "_")
            migrated[sk] = v
            continue
        end
        lid = parse_lesion_id(sk)
        canonical = lid !== nothing ? string(lid) : sk
        
        if haskey(migrated, canonical)
            existing = migrated[canonical]
            if v isa AbstractDict && existing isa AbstractDict
                if length(v) > length(existing)
                    merged = Dict{String,Any}(string(ik) => iv for (ik, iv) in v)
                    for (ik, iv) in existing
                        sik = string(ik)
                        if !haskey(merged, sik); merged[sik] = iv; end
                    end
                    migrated[canonical] = merged
                else
                    merged = Dict{String,Any}(string(ik) => iv for (ik, iv) in existing)
                    for (ik, iv) in v
                        sik = string(ik)
                        if !haskey(merged, sik); merged[sik] = iv; end
                    end
                    migrated[canonical] = merged
                end
            end
        else
            migrated[canonical] = v isa AbstractDict ? Dict{String,Any}(string(ik) => iv for (ik, iv) in v) : v
        end
    end
    
    # Sanitize migrated entries against physical Z-axis location
    LA_mod = try parentmodule(@__MODULE__).LesionAssociation catch; nothing end
    for (k, entry) in migrated
        if entry isa AbstractDict
            user_edited = let v = get(entry, "_user_edited_anatomy", false)
                v === true || v == "true" || v == 1 || v == "1"
            end
            lid = parse_lesion_id(k)
            cz = _extract_z_from_entry(entry, lid)
            ba = string(get(entry, "BaseAnatomy", ""))
            raw_org = string(get(entry, "OriginalName", get(entry, "ClinicalLesionName", "")))
            if !user_edited && cz > 0 && LA_mod !== nothing && (!isempty(ba) || !isempty(raw_org))
                san_org, san_ba = LA_mod.sanitize_anatomy_by_z(raw_org, ba, cz, 326)
                if isempty(san_ba) && !isempty(ba)
                    delete!(entry, "BaseAnatomy")
                    delete!(entry, "BaseAnatomySide")
                    loc = string(get(entry, "Anatomic Location", ""))
                    if (loc == "Appendicular Skeleton" || loc == "Lower Extremity") && cz > 180
                        delete!(entry, "Anatomic Location")
                        delete!(entry, "Anatomical Sublocation")
                    end
                elseif san_ba != ba
                    entry["BaseAnatomy"] = san_ba
                end
                if isempty(san_org) && !isempty(raw_org)
                    delete!(entry, "ClinicalLesionName")
                    delete!(entry, "OriginalName")
                end
            end
        end
    end
    
    return migrated
end

const ln_validation_db = Ref{Dict{String, Any}}(Dict{String, Any}())
const _lesion_only_db_backup = Ref{Dict{String, Any}}(Dict{String, Any}())

"""
    load_ln_validations(h5_path::String = _get_active_h5_path())::Dict{String, Dict{String, Any}}
Load per-lymph-node-area validation metadata from `_meta_/lymph_node_validations.json` in the active HDF5 file.
"""
function load_ln_validations(h5_path::String = _get_active_h5_path())::Dict{String, Dict{String, Any}}
    out = Dict{String, Dict{String, Any}}()
    raw = _read_meta_json_from_h5("lymph_node_validations.json", h5_path)
    if raw isa AbstractDict
        for (k, v) in raw
            if v isa AbstractDict
                inner = Dict{String, Any}()
                for (ik, iv) in v
                    inner[string(ik)] = iv
                end
                out[string(k)] = inner
            end
        end
    end
    return out
end

function _write_shared_meta_to_group!(
    meta_grp,
    db::AbstractDict;
    custom_opts_override::Union{AbstractDict, Nothing}=nothing,
    presets_override::Union{AbstractDict, Nothing}=nothing
)
    # 1. metadata_presets.json (load from disk/cache without re-opening active HDF5)
    merged_presets = Dict{String, Any}()
    if haskey(meta_grp, "metadata_presets.json")
        try
            raw_p = JSON.parse(String(read(meta_grp["metadata_presets.json"])))
            if raw_p isa AbstractDict
                for (k, v) in raw_p
                    merged_presets[string(k)] = v
                end
            end
        catch; end
    end
    for (k, v) in load_metadata_presets(; h5_path="")
        merged_presets[string(k)] = v
    end
    if presets_override !== nothing
        for (k, v) in presets_override
            merged_presets[string(k)] = v
        end
    end
    if !isempty(merged_presets)
        if haskey(meta_grp, "metadata_presets.json")
            delete_object(meta_grp, "metadata_presets.json")
        end
        meta_grp["metadata_presets.json"] = JSON.json(merged_presets, 2)
    end

    # 2. custom_options.json (existing HDF5 + disk/cache + schema-extracted DB + override)
    merged_co = _prepare_custom_options_for_h5(db; h5_path="")
    if haskey(meta_grp, "custom_options.json")
        try
            raw_co = JSON.parse(String(read(meta_grp["custom_options.json"])))
            raw_co isa AbstractDict && _merge_option_lists!(merged_co, raw_co)
        catch; end
        delete_object(meta_grp, "custom_options.json")
    end
    if custom_opts_override !== nothing
        _merge_option_lists!(merged_co, custom_opts_override)
    end
    if !isempty(merged_co)
        _custom_opts_cache[] = _normalize_custom_opts_dict(merged_co)
        meta_grp["custom_options.json"] = JSON.json(merged_co, 2)
    end

    # 3. custom_fields.json
    merged_cf = Dict{String, String}()
    if haskey(meta_grp, "custom_fields.json")
        try
            raw_cf = JSON.parse(String(read(meta_grp["custom_fields.json"])))
            if raw_cf isa AbstractDict
                for (k, v) in raw_cf
                    merged_cf[string(k)] = string(v)
                end
            end
        catch; end
    end
    for (k, v) in load_global_custom_fields(; h5_path="")
        merged_cf[string(k)] = string(v)
    end
    if !isempty(merged_cf)
        if haskey(meta_grp, "custom_fields.json")
            delete_object(meta_grp, "custom_fields.json")
        end
        meta_grp["custom_fields.json"] = JSON.json(merged_cf, 2)
    end

    # 4. Explicit manual modification status & user
    write_h5_modification_status!(meta_grp, true, _get_current_username())
end

"""
    save_ln_validations(db::Dict, h5_path::String = _get_active_h5_path(); custom_opts_override=nothing, presets_override=nothing)::Bool
Persist per-lymph-node-area validation metadata to `_meta_/lymph_node_validations.json`
alongside shared custom options, presets, custom fields, and modification status in the active HDF5 file.
"""
function save_ln_validations(
    db::Dict,
    h5_path::String = _get_active_h5_path();
    custom_opts_override::Union{AbstractDict, Nothing}=nothing,
    presets_override::Union{AbstractDict, Nothing}=nothing
)::Bool
    ln_validation_db[] = deepcopy(Dict{String, Any}(string(k) => v for (k, v) in db))
    ok = _write_meta_json_to_h5!("lymph_node_validations.json", db, h5_path)
    if ok && !isempty(h5_path) && isfile(h5_path)
        try
            _MEH_mod = parentmodule(@__MODULE__).SegmentationDisplay.MakieEventHandlers
            lock(_MEH_mod._hdf5_io_lock) do
                HDF5.h5open(h5_path, "r+") do file
                    meta_grp = haskey(file, "_meta_") ? file["_meta_"] : create_group(file, "_meta_")
                    _write_shared_meta_to_group!(
                        meta_grp,
                        db;
                        custom_opts_override=custom_opts_override,
                        presets_override=presets_override
                    )
                end
            end
        catch e
            @warn "Failed writing shared _meta_ during LN validation save on $h5_path: $e"
        end
    end
    return ok
end
export ln_validation_db, load_ln_validations, save_ln_validations

"""
    _sanitize_annotation_db(db::Dict) -> Dict{String, Any}

Filters out any non-lesion groups (e.g. volume datasets, BASELINE, ATLAS, TFM transforms)
and ensures multi-dimensional image arrays are never serialized into JSON or annotations.
"""
function _sanitize_annotation_db(db::Dict)
    clean_db = Dict{String, Any}()
    for (k, v) in db
        k_str = string(k)
        if startswith(k_str, "_")
            if v isa AbstractDict
                clean_db[k_str] = v
            end
            continue
        end
        lid = parse_lesion_id(k_str)
        if lid === nothing && tryparse(Int, k_str) === nothing
            # Skip non-lesion groups like "BASELINE", "ATLAS", "TFM_..."
            continue
        end
        if v isa AbstractDict
            clean_lesion = Dict{String, Any}()
            for (field_k, field_v) in v
                # Never keep multi-dimensional arrays (volumes) inside lesion annotations
                if field_v isa AbstractArray && ndims(field_v) > 1
                    continue
                end
                clean_lesion[string(field_k)] = field_v
            end
            clean_db[k_str] = clean_lesion
        end
    end
    return clean_db
end

"""
    persist_to_active_dataset_h5!(db::Dict, h5_path::String)

Persist the newest anatomical names, organ mappings, segment names, and full lesion
annotations into the active dataset HDF5 file in "r+" mode under the HDF5 IO lock.
Updates `_meta_/organ_mapping`, `_meta_/segment_names.json`, and `_meta_/lesion_annotations.json`
(or `_meta_/lymph_node_validations.json` when in Lymph Node Validation Mode).
"""
function persist_to_active_dataset_h5!(
    db::Dict,
    h5_path::String;
    custom_opts_override::Union{AbstractDict, Nothing}=nothing,
    presets_override::Union{AbstractDict, Nothing}=nothing
)
    (isempty(h5_path) || !isfile(h5_path)) && return
    _MEH = parentmodule(@__MODULE__).SegmentationDisplay.MakieEventHandlers
    if isdefined(_MEH, :lymph_node_validation_mode) && _MEH.lymph_node_validation_mode[]
        save_ln_validations(db, h5_path; custom_opts_override=custom_opts_override, presets_override=presets_override)
        return
    end
    lock(_MEH._hdf5_io_lock) do
        try
            HDF5.h5open(h5_path, "r+") do file
                meta_grp = if !haskey(file, "_meta_")
                    create_group(file, "_meta_")
                else
                    file["_meta_"]
                end

                # 1. Update _meta_/organ_mapping
                existing_om = Dict{String, Any}()
                if haskey(meta_grp, "organ_mapping")
                    try
                        existing_om = JSON.parse(read(meta_grp["organ_mapping"]))
                    catch; end
                end
                for (tp_i, lmap) in _MEH.tp_organ_mapping
                    tp_str = string(tp_i)
                    sub = get!(existing_om, tp_str, Dict{String, Any}())
                    for (lid_i, organ) in lmap
                        sub[string(lid_i)] = string(organ)
                    end
                end
                cur_tp = string(try _MEH.current_tp_index[] catch; 0 end)
                sub_cur = get!(existing_om, cur_tp, Dict{String, Any}())
                for (k, v) in db
                    if !startswith(string(k), "_") && v isa AbstractDict
                        lid = parse_lesion_id(string(k))
                        if lid !== nothing
                            anat = strip(string(get(v, "BaseAnatomy", "")))
                            user_edited = get(v, "_user_edited_anatomy", false) == true
                            existing_org = strip(string(get(sub_cur, string(lid), "")))
                            has_valid_existing = !isempty(existing_org) && !(lowercase(existing_org) in ("unknown", "(select)"))
                            if !isempty(anat) && !(lowercase(anat) in ("unknown", "(select)")) && (user_edited || !has_valid_existing)
                                organ = replace(anat, r"\s*\(UBERON\)" => "")
                                sub_cur[string(lid)] = organ
                            end
                        end
                    end
                end
                if haskey(meta_grp, "organ_mapping")
                    delete_object(meta_grp, "organ_mapping")
                end
                meta_grp["organ_mapping"] = JSON.json(existing_om, 2)

                # 2. Update _meta_/segment_names.json
                existing_sn = Dict{String, Any}()
                if haskey(meta_grp, "segment_names.json")
                    try
                        existing_sn = JSON.parse(read(meta_grp["segment_names.json"]))
                    catch; end
                end
                for (tp_i, smap) in _MEH.tp_segment_names
                    tp_str = string(tp_i)
                    sub = get!(existing_sn, tp_str, Dict{String, Any}())
                    for (lid_i, sname) in smap
                        sub[string(lid_i)] = string(sname)
                    end
                end
                sub_sn_cur = get!(existing_sn, cur_tp, Dict{String, Any}())
                for (k, v) in db
                    if !startswith(string(k), "_") && v isa AbstractDict
                        lid = parse_lesion_id(string(k))
                        if lid !== nothing
                            anat = get(v, "BaseAnatomy", "")
                            side = get(v, "BaseAnatomySide", "")
                            disp = get(v, "_display_name", "")
                            clean_disp = !isempty(disp) ? replace(disp, Regex("^$(lid):\\s*") => "") : ""
                            if !isempty(clean_disp) && !startswith(clean_disp, "Lesion ")
                                sub_sn_cur[string(lid)] = clean_disp
                            elseif !isempty(anat)
                                clean = replace(string(anat), r"\s*\(UBERON\)" => "")
                                clean = titlecase(replace(clean, "_" => " "))
                                name = (isempty(side) || side == "None" ? "" : "$side ") * clean
                                sub_sn_cur[string(lid)] = name
                            end
                        end
                    end
                end
                if haskey(meta_grp, "segment_names.json")
                    delete_object(meta_grp, "segment_names.json")
                end
                meta_grp["segment_names.json"] = JSON.json(existing_sn, 2)

                # 3. Update _meta_/lesion_annotations.json
                clean_db = _sanitize_annotation_db(db)
                if haskey(meta_grp, "lesion_annotations.json")
                    delete_object(meta_grp, "lesion_annotations.json")
                end
                meta_grp["lesion_annotations.json"] = JSON.json(clean_db, 2)

                # 4 & 5. Persist shared presets, custom dropdown options, custom fields, and modification status
                _write_shared_meta_to_group!(
                    meta_grp,
                    db;
                    custom_opts_override=custom_opts_override,
                    presets_override=presets_override
                )
            end
            @debug "[HDF5] Persisted lesion metadata to $h5_path"
        catch e
            @warn "Failed to persist to active dataset HDF5 $h5_path: $e"
        end
    end
end

"""
    load_annotations_hdf5(path = DEFAULT_HDF5_PATH) -> Dict{String,Dict{String,Any}}

Load all lesion metadata, button states, and global app states from HDF5 database.
"""
function load_annotations_hdf5(path::String = DEFAULT_HDF5_PATH)::Dict{String,Dict{String,Any}}
    isfile(path) || return Dict{String,Dict{String,Any}}()
    try
        out = Dict{String,Dict{String,Any}}()
        _MEH = parentmodule(@__MODULE__).SegmentationDisplay.MakieEventHandlers
        lock(_MEH._hdf5_io_lock) do
            h5open(path, "r") do file
                # 1. First check if unified _meta_/lesion_annotations.json is present
                if haskey(file, "_meta_") && haskey(file["_meta_"], "lesion_annotations.json")
                    try
                        raw_str = read(file["_meta_/lesion_annotations.json"])
                        parsed = JSON.parse(String(raw_str))
                        if parsed isa AbstractDict
                            for (k, v) in parsed
                                if v isa AbstractDict
                                    inner = Dict{String, Any}()
                                    for (ik, iv) in v
                                        inner[string(ik)] = iv
                                    end
                                    out[string(k)] = inner
                                end
                            end
                        end
                    catch e
                        @warn "Error reading _meta_/lesion_annotations.json in $(path): $e"
                    end
                end
                # 2. If out is empty, read per-lesion groups
                if isempty(out)
                    for id in keys(file)
                        id in ("_meta_", "CENTROIDS", "BONE_SUBSEG", "TOTAL_SEG", "BASELINE", "ATLAS") && continue
                        (startswith(id, "timepoint_") || startswith(id, "TFM_")) && continue
                        # Only consider groups that represent lesion IDs (digits or lesion_X)
                        parse_lesion_id(id) === nothing && tryparse(Int, id) === nothing && !startswith(id, "lesion_") && continue
                        obj = file[id]
                        if obj isa HDF5.Group
                            inner = Dict{String,Any}()
                            for k in keys(obj)
                                dset = obj[k]
                                # NEVER read 3D arrays or volumes into annotations
                                if dset isa HDF5.Dataset && ndims(dset) > 1
                                    continue
                                end
                                try
                                    val = read(dset)
                                    if val isa AbstractString && (startswith(strip(val), "{") || startswith(strip(val), "["))
                                        try
                                            parsed = JSON.parse(val)
                                            inner[k] = parsed
                                        catch
                                            inner[k] = val
                                        end
                                    elseif val isa Number || val isa AbstractString || val isa Bool
                                        inner[k] = val
                                    end
                                catch e
                                    @warn "Error reading HDF5 key $k in group $id: $e"
                                end
                            end
                            out[id] = inner
                        end
                    end
                end
            end
        end
        @debug "Annotations loaded from HDF5 → $path ($(length(out)) entries)"
        if !isempty(out)
            migrated = _migrate_db(out)
            needs_rewrite = any(k -> begin
                if startswith(string(k), "_"); return false; end
                lid = parse_lesion_id(string(k))
                return lid !== nothing && string(lid) != string(k)
            end, keys(out))
            if needs_rewrite
                save_annotations_hdf5(migrated, path)
            end
            return migrated
        end
        return out
    catch e
        @warn "Cannot load annotations from HDF5 $(path): $(e)"
        return Dict{String,Dict{String,Any}}()
    end
end

function load_annotations(path::String = DEFAULT_SAVE_PATH)::Dict{String,Dict{String,Any}}
    if endswith(lowercase(path), ".h5") || endswith(lowercase(path), ".hdf5")
        return load_annotations_hdf5(path)
    end

    out = Dict{String,Dict{String,Any}}()
    # If loading from default save path and an active HDF5 is configured, check active HDF5 first
    h5_act = _get_active_h5_path()
    if path == DEFAULT_SAVE_PATH && !isempty(h5_act) && isfile(h5_act)
        out = load_annotations_hdf5(h5_act)
    end

    if isfile(path)
        try
            raw = JSON.parse(read(path, String))
            for (k, v) in raw
                if v isa AbstractDict
                    inner = Dict{String,Any}()
                    for (ik, iv) in v
                        inner[string(ik)] = iv
                    end
                    if !haskey(out, string(k))
                        out[string(k)] = inner
                    end
                end
            end
        catch e
            @warn "Cannot load annotations from JSON $(path): $(e)"
        end
    end
    
    # If JSON is empty or missing, try loading from active HDF5 if set, or default HDF5
    if isempty(out) && !isempty(h5_act) && isfile(h5_act)
        out = load_annotations_hdf5(h5_act)
    end
    if isempty(out) && path == DEFAULT_SAVE_PATH && isfile(DEFAULT_HDF5_PATH)
        out = load_annotations_hdf5(DEFAULT_HDF5_PATH)
    end
    
    if !isempty(out)
        migrated = _migrate_db(out)
        needs_rewrite = any(k -> begin
            if startswith(string(k), "_"); return false; end
            lid = parse_lesion_id(string(k))
            return lid !== nothing && string(lid) != string(k)
        end, keys(out))
        if needs_rewrite
            save_annotations(migrated, path)
        end
        return migrated
    end
    return out
end

function save_annotations_hdf5(db::Dict, path::String=DEFAULT_HDF5_PATH)
    try
        # Guard: If path is the active dataset HDF5 (contains volumes / images), NEVER overwrite with "w"!
        active_h5 = _get_active_h5_path()
        if !isempty(active_h5) && (path == active_h5 || normpath(path) == normpath(active_h5))
            persist_to_active_dataset_h5!(db, path)
            return
        end
        # Also guard any existing HDF5 file that already contains timepoint_0 or TOTAL_SEG
        if isfile(path)
            is_dataset_h5 = try
                HDF5.h5open(path, "r") do f
                    haskey(f, "timepoint_0") || haskey(f, "TOTAL_SEG")
                end
            catch
                false
            end
            if is_dataset_h5
                persist_to_active_dataset_h5!(db, path)
                return
            end
        end

        h5open(path, "w") do file
            for (id, lesion_data) in db
                g = create_group(file, string(id))
                if lesion_data isa AbstractDict
                    for (k, v) in lesion_data
                        if v isa AbstractArray
                            try
                                write(g, string(k), v)
                            catch
                                write(g, string(k), JSON.json(v))
                            end
                        elseif v isa AbstractDict
                            write(g, string(k), JSON.json(v))
                        else
                            write(g, string(k), string(v))
                        end
                    end
                else
                    write(g, "value", string(lesion_data))
                end
            end
            meta_grp = create_group(file, "_meta_")
            clean_db = _sanitize_annotation_db(db)
            meta_grp["lesion_annotations.json"] = JSON.json(clean_db, 2)
            merged_co = _prepare_custom_options_for_h5(db; h5_path="")
            if !isempty(merged_co)
                meta_grp["custom_options.json"] = JSON.json(merged_co, 2)
            end
        end
        @debug "Annotations saved to HDF5 → $path ($(length(db)) entries)"
    catch e
        @error "Failed to save annotations to HDF5" exception=(e, catch_backtrace())
    end
end

function save_annotations(db::Dict,
                          path::String = DEFAULT_SAVE_PATH)
    _MEH_loc = parentmodule(@__MODULE__).SegmentationDisplay.MakieEventHandlers
    if isdefined(_MEH_loc, :lymph_node_validation_mode) && _MEH_loc.lymph_node_validation_mode[]
        active_h5_ln = _get_active_h5_path()
        if !isempty(active_h5_ln) && isfile(active_h5_ln)
            save_ln_validations(db, active_h5_ln)
        end
        return
    end
    clean_db = _sanitize_annotation_db(db)
    if endswith(lowercase(path), ".h5") || endswith(lowercase(path), ".hdf5")
        save_annotations_hdf5(clean_db, path)
        return
    end
    active_h5 = _get_active_h5_path()
    if !isempty(active_h5) && isfile(active_h5)
        persist_to_active_dataset_h5!(clean_db, active_h5)
    end
    try
        open(path, "w") do io
            JSON.print(io, clean_db, 2)
        end
        @debug "Annotations saved → $(path) ($(length(clean_db)) lesions)"
    catch e
        @warn "Cannot save annotations: $(e)"
    end
end

# ─── Measurement Persistence ─────────────────────────────────────────────────

const DEFAULT_MEASUREMENTS_PATH = joinpath(homedir(), "medeye3d_measurements.json")

"""
    save_measurements(spheres::Vector, lines::Vector, path::String)

Save both sphere and line measurements as JSON array.
"""
function save_measurements(spheres::Vector, lines::Vector, path::String=DEFAULT_MEASUREMENTS_PATH)
    try
        data = Any[]
        for m in spheres
            push!(data, Dict{String,Any}(
                "type" => "sphere",
                "id" => m.id,
                "center_idx" => [m.center_idx[1], m.center_idx[2], m.center_idx[3]],
                "radius_mm" => m.radius_mm,
                "suv_mean" => m.suv_mean,
                "suv_max" => m.suv_max,
                "is_active" => false
            ))
        end
        for lm in lines
            push!(data, Dict{String,Any}(
                "type" => "line",
                "id" => lm.id,
                "start_idx" => [lm.start_idx[1], lm.start_idx[2], lm.start_idx[3]],
                "end_idx" => [lm.end_idx[1], lm.end_idx[2], lm.end_idx[3]],
                "length_mm" => lm.length_mm,
                "is_active" => false
            ))
        end
        open(path, "w") do io
            JSON.print(io, data, 2)
        end
        @debug "Measurements saved → $(path) ($(length(spheres)) spheres, $(length(lines)) lines)"
    catch e
        @warn "Cannot save measurements: $(e)"
    end
end

# Backward compat: save only spheres
function save_measurements(measurements::Vector, path::String=DEFAULT_MEASUREMENTS_PATH)
    save_measurements(measurements, Any[], path)
end

"""
    load_measurements(path::String) -> (Vector{SphereMeasurement}, Vector{LineMeasurement})

Load measurements from JSON file. Returns tuple of (spheres, lines).
"""
function load_measurements(path::String=DEFAULT_MEASUREMENTS_PATH)
    Meas = parentmodule(@__MODULE__).Measurements
    spheres = Meas.SphereMeasurement[]
    lines = Meas.LineMeasurement[]
    if !isfile(path)
        return (spheres, lines)
    end
    try
        data = JSON.parsefile(path)
        for entry in data
            entry_type = get(entry, "type", "sphere")
            if entry_type == "sphere"
                center = entry["center_idx"]
                push!(spheres, Meas.SphereMeasurement(
                    id = get(entry, "id", length(spheres) + 1),
                    center_idx = (Float32(center[1]), Float32(center[2]), Float32(center[3])),
                    radius_mm = Float32(get(entry, "radius_mm", 10.0)),
                    suv_mean = Float32(get(entry, "suv_mean", 0.0)),
                    suv_max = Float32(get(entry, "suv_max", 0.0)),
                    is_active = false
                ))
            elseif entry_type == "line"
                s = entry["start_idx"]
                e = entry["end_idx"]
                push!(lines, Meas.LineMeasurement(
                    id = get(entry, "id", length(lines) + 1),
                    start_idx = (Float32(s[1]), Float32(s[2]), Float32(s[3])),
                    end_idx = (Float32(e[1]), Float32(e[2]), Float32(e[3])),
                    length_mm = Float32(get(entry, "length_mm", 0.0)),
                    is_active = false
                ))
            end
        end
        @debug "Loaded $(length(spheres)) spheres + $(length(lines)) lines from $path"
    catch e
        @warn "Cannot load measurements: $(e)"
    end
    return (spheres, lines)
end

export save_measurements, load_measurements

# ─── SUV Computation ─────────────────────────────────────────────────────────

function _get_display_spacing()::Tuple{Float64, Float64, Float64}
    native_spacing = try
        Main.first_spacing
    catch
        (1.0, 1.0, 2.0)
    end
    hires_factor = try
        Main.HIRES_FACTOR
    catch
        2.0
    end
    sp_x = Float64(native_spacing[1]) / Float64(hires_factor)
    sp_y = Float64(native_spacing[2]) / Float64(hires_factor)
    sp_z = Float64(native_spacing[3])
    return (sp_x, sp_y, sp_z)
end

function _get_tp_pet_and_mask(tp_idx::Int)
    _MEH === nothing && return (nothing, nothing)
    
    pet = try
        lock(_MEH._centroids_lock) do
            get(_MEH.pet_volumes_cache, tp_idx, nothing)
        end
    catch
        get(_MEH.pet_volumes_cache, tp_idx, nothing)
    end
    
    entry = try
        lock(_MEH._tp_cache_lock) do
            get(_MEH.tp_data_cache, tp_idx, nothing)
        end
    catch
        get(_MEH.tp_data_cache, tp_idx, nothing)
    end
    if entry === nothing
        try
            entry = _MEH.get_or_load_tp_data(tp_idx)
        catch
            entry = nothing
        end
    end
    
    mask = nothing
    if entry !== nothing
        if pet === nothing && isdefined(entry, :pet)
            pet = entry.pet
        end
        if isdefined(_MEH, :lymph_node_validation_mode) && _MEH.lymph_node_validation_mode[]
            mask = if isdefined(entry, :anat_i16) && entry.anat_i16 !== nothing
                entry.anat_i16
            elseif isdefined(entry, :anatomy) && entry.anatomy !== nothing
                entry.anatomy
            else
                _MEH.global_ts_atlas[]
            end
        else
            mask = if isdefined(entry, :mask_i16) && entry.mask_i16 !== nothing
                entry.mask_i16
            elseif isdefined(entry, :mask) && entry.mask !== nothing
                entry.mask
            else
                nothing
            end
        end
    end
    
    return (pet, mask)
end

"""
    compute_suv_max_at_centroid(pet_vol, centroid) -> Float32

Compute SUVmax in a 3x3x3 voxel neighborhood around the lesion centroid (fallback).
`centroid` is [x, y, z] in voxel coordinates (1-indexed).
"""
function compute_suv_max_at_centroid(pet_vol::AbstractArray{<:Real, 3}, centroid::Vector{Int})::Float32
    suv_max = 0.0f0
    cx, cy, cz = centroid
    for dz in -1:1, dy in -1:1, dx in -1:1
        nx, ny, nz = cx + dx, cy + dy, cz + dz
        if 1 <= nx <= size(pet_vol, 1) && 1 <= ny <= size(pet_vol, 2) && 1 <= nz <= size(pet_vol, 3)
            val = Float32(pet_vol[nx, ny, nz])
            if isfinite(val) && val > suv_max
                suv_max = val
            end
        end
    end
    return suv_max
end

"""
    compute_lesion_suv_metrics(pet_vol, mask_vol, lesion_id; sp_x=1.0, sp_y=1.0, sp_z=1.0) -> (max::Float32, mean::Float32, peak::Float32)

Compute SUVmax, SUVmean, and SUVpeak strictly across the voxels belonging to `lesion_id` in `mask_vol`.
- `suv_max`: Maximum PET voxel value where `mask_vol == lesion_id`.
- `suv_mean`: Arithmetic mean of PET voxel values where `mask_vol == lesion_id`.
- `suv_peak`: Mean SUV in a 1cm³ spherical ROI centered at the maximum SUV voxel and intersected with the lesion mask.
"""
function compute_lesion_suv_metrics(pet_vol::AbstractArray{<:Real, 3},
                                     mask_vol::AbstractArray{<:Real, 3},
                                     lesion_id::Int;
                                     sp_x::Float64 = 1.0,
                                     sp_y::Float64 = 1.0,
                                     sp_z::Float64 = 1.0)::NamedTuple{(:max, :mean, :peak), Tuple{Float32, Float32, Float32}}
    lesion_id <= 0 && return (max=0.0f0, mean=0.0f0, peak=0.0f0)
    
    # 1. Collect lesion voxel indices
    lesion_vox = findall(mask_vol .== lesion_id)
    if isempty(lesion_vox)
        return (max=0.0f0, mean=0.0f0, peak=0.0f0)
    end
    
    sx, sy, sz = size(pet_vol)
    if size(mask_vol) != (sx, sy, sz)
        @warn "Dimension mismatch between PET $(size(pet_vol)) and Mask $(size(mask_vol))"
        return (max=0.0f0, mean=0.0f0, peak=0.0f0)
    end
    
    # 2. Compute SUV max, mean, and find coordinate of maximum
    max_suv = -Inf32
    max_idx = lesion_vox[1]
    sum_suv = 0.0
    n_vox = 0
    
    for idx in lesion_vox
        val = Float32(pet_vol[idx])
        if isfinite(val)
            val_clamped = max(0.0f0, val)
            sum_suv += val_clamped
            n_vox += 1
            if val_clamped > max_suv
                max_suv = val_clamped
                max_idx = idx
            end
        end
    end
    
    if n_vox == 0 || max_suv < 0.0f0
        return (max=0.0f0, mean=0.0f0, peak=0.0f0)
    end
    
    suv_mean = Float32(sum_suv / n_vox)
    
    # 3. Compute SUV peak (1cm³ sphere around max_idx, intersected with lesion mask)
    radius_mm = 6.2035  # (3/(4*pi)*1000)^(1/3) ≈ 6.2035 mm
    radius_mm_sq = radius_mm^2
    
    rad_x = max(1, ceil(Int, radius_mm / sp_x))
    rad_y = max(1, ceil(Int, radius_mm / sp_y))
    rad_z = max(1, ceil(Int, radius_mm / sp_z))
    
    cx, cy, cz = Tuple(max_idx)
    xmin, xmax = max(1, cx - rad_x), min(sx, cx + rad_x)
    ymin, ymax = max(1, cy - rad_y), min(sy, cy + rad_y)
    zmin, zmax = max(1, cz - rad_z), min(sz, cz + rad_z)
    
    peak_sum = 0.0
    peak_count = 0
    for z in zmin:zmax
        dz_sq = ((z - cz) * sp_z)^2
        for y in ymin:ymax
            dy_sq = ((y - cy) * sp_y)^2
            for x in xmin:xmax
                dx_sq = ((x - cx) * sp_x)^2
                if dx_sq + dy_sq + dz_sq <= radius_mm_sq
                    if mask_vol[x, y, z] == lesion_id
                        v = Float32(pet_vol[x, y, z])
                        if isfinite(v)
                            peak_sum += max(0.0f0, v)
                            peak_count += 1
                        end
                    end
                end
            end
        end
    end
    
    suv_peak = peak_count > 0 ? Float32(peak_sum / peak_count) : max_suv
    
    return (max=max_suv, mean=suv_mean, peak=suv_peak)
end

"""
    compute_suv_peak(pet_vol, mask_vol, target_id, sp_x, sp_y, sp_z) -> Float32

Compute SUVpeak as the mean SUV in a 1cm³ spherical ROI centered at the voxel
with the highest SUV strictly within the lesion mask.
"""
function compute_suv_peak(pet_vol::AbstractArray{<:Real, 3}, mask_vol::AbstractArray{<:Real, 3}, target_id::Int, sp_x::Float64, sp_y::Float64, sp_z::Float64)::Float32
    m = compute_lesion_suv_metrics(pet_vol, mask_vol, target_id; sp_x=sp_x, sp_y=sp_y, sp_z=sp_z)
    return m.peak
end

"""
    compute_background_suvs(pet_vol, ts_atlas, ts_names) -> Dict{String, Float32}

Compute mean SUV in reference organs (liver, parotid, blood pool) using
TotalSegmentator atlas overlay on the PET volume.
Returns Dict("liver" => mean, "parotid" => mean, "blood" => mean).
"""
function compute_background_suvs(pet_vol::AbstractArray{Float32, 3},
                                  ts_atlas::AbstractArray,
                                  ts_names::Dict{Int, String})::Dict{String, Float32}
    result = Dict{String, Float32}("liver" => 0.0f0, "parotid" => 0.0f0, "blood" => 0.0f0)
    target_keywords = Dict("liver" => ["liver"],
                           "parotid" => ["parotid"],
                           "blood" => ["vena_cava", "aorta", "blood", "heart"])
    
    organ_labels = Dict{String, Vector{Int}}("liver" => Int[], "parotid" => Int[], "blood" => Int[])
    for (label_id, name) in ts_names
        name_low = lowercase(name)
        for (organ_key, keywords) in target_keywords
            if any(kw -> occursin(kw, name_low), keywords)
                push!(organ_labels[organ_key], label_id)
            end
        end
    end
    
    label_to_organ = Dict{Int, String}()
    for (organ_key, label_ids) in organ_labels
        for lid in label_ids
            label_to_organ[lid] = organ_key
        end
    end
    
    # 1. Collect coords in TS space in ONE fast pass
    pts_dict = Dict{String, Vector{CartesianIndex{3}}}("liver" => [], "parotid" => [], "blood" => [])
    for i in CartesianIndices(ts_atlas)
        val = Int(ts_atlas[i])
        if val > 0 && haskey(label_to_organ, val)
            push!(pts_dict[label_to_organ[val]], i)
        end
    end
    
    needs_scale = size(ts_atlas) != size(pet_vol)
    sx = needs_scale ? size(pet_vol, 1) / size(ts_atlas, 1) : 1.0
    sy = needs_scale ? size(pet_vol, 2) / size(ts_atlas, 2) : 1.0
    sz = needs_scale ? size(pet_vol, 3) / size(ts_atlas, 3) : 1.0
    
    for (organ_key, pts) in pts_dict
        isempty(pts) && continue
        kept_pts = CartesianIndex{3}[]
        
        if organ_key == "blood"
            z_vals = [p[3] for p in pts]
            z_min, z_max = minimum(z_vals), maximum(z_vals)
            # Center 1/3 of the blood vessel (descending aorta) or heart
            z_start = round(Int, z_min + (z_max - z_min)/3)
            z_end = round(Int, z_max - (z_max - z_min)/3)
            
            z_groups = Dict{Int, Vector{CartesianIndex{3}}}()
            for p in pts
                if z_start <= p[3] <= z_end
                    push!(get!(z_groups, p[3], CartesianIndex{3}[]), p)
                end
            end
            
            # For each slice, grab exactly the 1cm center (radius ~4-6mm)
            for (z, z_pts) in z_groups
                cx = sum(p[1] for p in z_pts) / length(z_pts)
                cy = sum(p[2] for p in z_pts) / length(z_pts)
                for p in z_pts
                    if (p[1] - cx)^2 + (p[2] - cy)^2 <= 16
                        push!(kept_pts, p)
                    end
                end
            end
            
        elseif organ_key == "liver"
            # Sphere radius 30mm directly in the centroid of the liver
            cx = sum(p[1] for p in pts) / length(pts)
            cy = sum(p[2] for p in pts) / length(pts)
            cz = sum(p[3] for p in pts) / length(pts)
            for p in pts
                if (p[1] - cx)^2 + (p[2] - cy)^2 + (p[3] - cz)^2 <= 625
                    push!(kept_pts, p)
                end
            end
            
        elseif organ_key == "parotid"
            # Separate left and right, take center of each
            cx_all = sum(p[1] for p in pts) / length(pts)
            left_pts = [p for p in pts if p[1] < cx_all]
            right_pts = [p for p in pts if p[1] >= cx_all]
            
            for sub_pts in (left_pts, right_pts)
                if !isempty(sub_pts)
                    cx = sum(p[1] for p in sub_pts) / length(sub_pts)
                    cy = sum(p[2] for p in sub_pts) / length(sub_pts)
                    cz = sum(p[3] for p in sub_pts) / length(sub_pts)
                    for p in sub_pts
                        if (p[1] - cx)^2 + (p[2] - cy)^2 + (p[3] - cz)^2 <= 9
                            push!(kept_pts, p)
                        end
                    end
                end
            end
        end
        
        # 2. Average in PET space
        total_val = 0.0
        for p in kept_pts
            px = needs_scale ? clamp(round(Int, p[1] * sx), 1, size(pet_vol, 1)) : p[1]
            py = needs_scale ? clamp(round(Int, p[2] * sy), 1, size(pet_vol, 2)) : p[2]
            pz = needs_scale ? clamp(round(Int, p[3] * sz), 1, size(pet_vol, 3)) : p[3]
            total_val += pet_vol[px, py, pz]
        end
        
        if !isempty(kept_pts)
            result[organ_key] = Float32(total_val / length(kept_pts))
        end
    end
    return result
end

# Background SUVs cache (computed once per TP, reused for all lesions)
const _bg_suv_cache = Dict{Int, Dict{String, Float32}}()
const _lesion_suv_cache = Dict{Tuple{Int,Int}, String}()  # (tp_idx, lesion_id) → SUV string
const _lesion_suv_metrics_cache = Dict{Tuple{Int,Int}, NamedTuple{(:max, :mean, :peak), Tuple{Float32, Float32, Float32}}}()

"""
    precompute_all_suv_metrics!(pet_vol, mask_vol, tp_idx)

Single O(N) pass over the volume to compute SUVmax, SUVmean, and SUVpeak for ALL lesions on a TP.
Populates `_lesion_suv_metrics_cache`.
"""
function precompute_all_suv_metrics!(pet_vol::AbstractArray{<:Real, 3},
                                     mask_vol::AbstractArray{<:Real, 3},
                                     tp_idx::Int)
    sp_x, sp_y, sp_z = _get_display_spacing()
    counts = Dict{Int, Int}()
    sums = Dict{Int, Float64}()
    maxs = Dict{Int, Float32}()
    max_coords = Dict{Int, CartesianIndex{3}}()
    
    sx, sy, sz = size(pet_vol)
    if size(mask_vol) != (sx, sy, sz)
        return
    end
    
    @inbounds for idx in CartesianIndices(mask_vol)
        v = Int(round(mask_vol[idx]))
        if v > 0
            val = Float32(pet_vol[idx])
            if isfinite(val)
                val_c = max(0.0f0, val)
                counts[v] = get(counts, v, 0) + 1
                sums[v] = get(sums, v, 0.0) + val_c
                cur_max = get(maxs, v, -Inf32)
                if val_c > cur_max
                    maxs[v] = val_c
                    max_coords[v] = idx
                end
            end
        end
    end
    
    radius_mm = 6.2035
    radius_mm_sq = radius_mm^2
    rad_x = max(1, ceil(Int, radius_mm / sp_x))
    rad_y = max(1, ceil(Int, radius_mm / sp_y))
    rad_z = max(1, ceil(Int, radius_mm / sp_z))
    
    for (lid, count) in counts
        count == 0 && continue
        s_max = maxs[lid]
        s_mean = Float32(sums[lid] / count)
        
        # SUV peak
        max_idx = max_coords[lid]
        cx, cy, cz = Tuple(max_idx)
        xmin, xmax = max(1, cx - rad_x), min(sx, cx + rad_x)
        ymin, ymax = max(1, cy - rad_y), min(sy, cy + rad_y)
        zmin, zmax = max(1, cz - rad_z), min(sz, cz + rad_z)
        
        peak_sum = 0.0
        peak_cnt = 0
        for z in zmin:zmax
            dz_sq = ((z - cz) * sp_z)^2
            for y in ymin:ymax
                dy_sq = ((y - cy) * sp_y)^2
                for x in xmin:xmax
                    dx_sq = ((x - cx) * sp_x)^2
                    if dx_sq + dy_sq + dz_sq <= radius_mm_sq
                        if Int(round(mask_vol[x, y, z])) == lid
                            v = Float32(pet_vol[x, y, z])
                            if isfinite(v)
                                peak_sum += max(0.0f0, v)
                                peak_cnt += 1
                            end
                        end
                    end
                end
            end
        end
        s_peak = peak_cnt > 0 ? Float32(peak_sum / peak_cnt) : s_max
        
        _lesion_suv_metrics_cache[(tp_idx, lid)] = (max=s_max, mean=s_mean, peak=s_peak)
    end
end

"""
    get_background_suvs(tp_idx) -> Dict{String, Float32}

Get cached or compute background SUVs for the given time point.
"""
function get_background_suvs(tp_idx::Int)::Dict{String, Float32}
    haskey(_bg_suv_cache, tp_idx) && return _bg_suv_cache[tp_idx]
    pet_vol = get(_MEH.pet_volumes_cache, tp_idx, nothing)
    ts_atlas = _MEH.global_ts_atlas[]
    ts_names = _MEH.global_ts_names[]
    if pet_vol === nothing || ts_atlas === nothing || isempty(ts_names)
        return Dict{String, Float32}("liver" => 0.0f0, "parotid" => 0.0f0, "blood" => 0.0f0)
    end
    bg = compute_background_suvs(pet_vol, ts_atlas, ts_names)
    _bg_suv_cache[tp_idx] = bg
    return bg
end

"""
    get_lesion_suv_metrics(lid, tp_idx) -> NamedTuple{(:max, :mean, :peak), Tuple{Float32, Float32, Float32}}

Get cached or compute fresh SUV metrics strictly within the lesion segmentation mask.
"""
function get_lesion_suv_metrics(lid::Int, tp_idx::Int)::NamedTuple{(:max, :mean, :peak), Tuple{Float32, Float32, Float32}}
    cache_key = (tp_idx, lid)
    if haskey(_lesion_suv_metrics_cache, cache_key)
        return _lesion_suv_metrics_cache[cache_key]
    end
    
    pet_vol, mask_vol = _get_tp_pet_and_mask(tp_idx)
    if pet_vol !== nothing && mask_vol !== nothing
        sp_x, sp_y, sp_z = _get_display_spacing()
        metrics = compute_lesion_suv_metrics(pet_vol, mask_vol, lid; sp_x=sp_x, sp_y=sp_y, sp_z=sp_z)
        _lesion_suv_metrics_cache[cache_key] = metrics
        return metrics
    end
    
    # Fallback to string cache or centroid
    cached_str = get(_lesion_suv_cache, cache_key, "")
    if !isempty(cached_str)
        fields = parse_suv_fields(cached_str)
        m = get(fields, "max", 0.0f0)
        mn = get(fields, "mean", 0.0f0)
        p = get(fields, "peak", m)
        return (max=m, mean=mn, peak=p)
    end
    
    return (max=0.0f0, mean=0.0f0, peak=0.0f0)
end

"""
    compute_lesion_suv_string(lesion_id, tp_idx) -> String

Auto-compute lesion SUV metrics and background references, returning formatted string:
"Max: X.X ; Mean: X.X ; Peak: X.X ; Blood: X.X ; Liver: X.X ; Parotid: X.X"
"""
function compute_lesion_suv_string(lesion_id::Int, tp_idx::Int)::String
    metrics = get_lesion_suv_metrics(lesion_id, tp_idx)
    suv_max = metrics.max
    suv_mean = metrics.mean
    suv_peak = metrics.peak
    bg = get_background_suvs(tp_idx)
    return "Max: $(round(suv_max, digits=1)) ; Mean: $(round(suv_mean, digits=1)) ; Peak: $(round(suv_peak, digits=1)) ; Blood: $(round(bg["blood"], digits=1)) ; Liver: $(round(bg["liver"], digits=1)) ; Parotid: $(round(bg["parotid"], digits=1))"
end

"""
    generate_tracking_name(lesion_id, organ_name, tp_idx, modality, patient_id) -> String

Auto-generate a lesion tracking name like "Liver_L1_PET_TP0_PAT123"
"""
function generate_tracking_name(lesion_id::Int, organ_name::String, tp_idx::Int,
                                 modality::String, patient_id_str::String)::String
    organ_clean = isempty(organ_name) ? "Lesion" : replace(strip(organ_name), " " => "_")
    return "$(organ_clean)_L$(lesion_id)_$(modality)_TP$(tp_idx)_$(patient_id_str)"
end

"""
    parse_suv_fields(suv_str) -> Dict{String,Float32}

Parse SUV string into a Dict with keys "max", "mean", "peak", "blood", "liver", "parotid".
Supports both formatted strings ("Max: 4.5 ; Mean: 2.1 ; ...") and plain float numbers ("4.5").
"""
function parse_suv_fields(suv_str::String)::Dict{String, Float32}
    result = Dict{String, Float32}()
    sp_str = strip(suv_str)
    isempty(sp_str) && return result
    
    if occursin(":", sp_str) || occursin(";", sp_str)
        for part in split(sp_str, ";")
            sp = strip(part)
            colon = findfirst(':', sp)
            colon === nothing && continue
            key = lowercase(strip(sp[1:colon-1]))
            val = tryparse(Float32, strip(sp[colon+1:end]))
            val !== nothing && (result[key] = val)
        end
    else
        val = tryparse(Float32, sp_str)
        if val !== nothing
            result["max"] = val
        end
    end
    return result
end

"""
    compute_promise_score(suv_max, bg_suvs) -> Int

PROMISE scoring: 0=<blood, 1=blood≤x<liver, 2=liver≤x<parotid, 3=≥parotid.
Returns -1 if references are missing/zero.
"""
function compute_promise_score(suv_max::Float32, bg::Dict{String, Float32})::Int
    blood = get(bg, "blood", 0.0f0)
    liver = get(bg, "liver", 0.0f0)
    parotid = get(bg, "parotid", 0.0f0)
    (blood <= 0 || liver <= 0 || parotid <= 0) && return -1
    suv_max < blood  && return 0
    suv_max < liver  && return 1
    suv_max < parotid && return 2
    return 3
end

"""
    compute_suv_comparison_string(suv_max, bg_suvs) -> String

Generate human-readable SUV comparison:
"SUVmax X.X > Liver (Y.Y) — PROMISE 2" or "SUVmax X.X < Liver (Y.Y) — PROMISE 1"
"""
function compute_suv_comparison_string(suv_max::Float32, bg::Dict{String, Float32})::String
    liver = get(bg, "liver", 0.0f0)
    parotid = get(bg, "parotid", 0.0f0)
    blood = get(bg, "blood", 0.0f0)
    promise = compute_promise_score(suv_max, bg)
    
    parts = String[]
    if liver > 0
        cmp = suv_max >= liver ? "≥" : "<"
        push!(parts, "Liver: $(cmp) ($(round(suv_max/liver, digits=2))×)")
    end
    if parotid > 0
        cmp = suv_max >= parotid ? "≥" : "<"
        push!(parts, "Parotid: $(cmp) ($(round(suv_max/parotid, digits=2))×)")
    end
    if blood > 0
        cmp = suv_max >= blood ? "≥" : "<"
        push!(parts, "Blood: $(cmp) ($(round(suv_max/blood, digits=2))×)")
    end
    promise_str = promise >= 0 ? " | PROMISE $promise" : ""
    return join(parts, " ; ") * promise_str
end

# ─── Volume Computation ──────────────────────────────────────────────────────

# Cache: (tp_idx, lid) → Dict("volume_mm3" => ..., "volume_cc" => ..., "voxel_count" => ...)
const _volume_cache = Dict{Tuple{Int,Int}, Dict{String, Float64}}()

# Active lesion DB reference for cross-module queries (EPSMA, LLM Dictation)
const _active_lesion_db = Ref{Any}(nothing)

function get_active_lesion_db()::Dict{String, Any}
    if _active_lesion_db[] !== nothing
        val = _active_lesion_db[][]
        if val isa Dict
            return Dict{String, Any}(string(k) => v for (k, v) in val)
        end
    end
    return Dict{String, Any}()
end

const _MASK_IDS_CACHE = Dict{Int, Vector{Int}}()

"""
    get_mask_ids(tp::Int) -> Vector{Int}

Returns all positive lesion mask IDs present at time point `tp`.
Uses cached `_volume_cache` keys when available, falling back to scanning mask volume.
"""
function get_mask_ids(tp::Int)::Vector{Int}
    if haskey(_MASK_IDS_CACHE, tp)
        return _MASK_IDS_CACHE[tp]
    end
    # 1. Fast path: check _volume_cache keys
    cached_ids = Int[lid for (tp_idx, lid) in keys(_volume_cache) if tp_idx == tp && lid > 0]
    if !isempty(cached_ids)
        ids = sort!(unique!(cached_ids))
        _MASK_IDS_CACHE[tp] = ids
        return ids
    end
    # 2. Check MEH tp_data_cache
    mask_ref = lock(_MEH._tp_cache_lock) do
        haskey(_MEH.tp_data_cache, tp) ? _MEH.tp_data_cache[tp].mask : nothing
    end
    if mask_ref !== nothing
        pos = filter(x -> x > 0, unique(mask_ref))
        if !isempty(pos)
            ids = sort!(Int.(pos))
            _MASK_IDS_CACHE[tp] = ids
            return ids
        end
    end
    # 3. Check MEH pet_volumes_cache or centroids
    c_ids = Int[k[2] for (k, _) in _MEH.lesion_centroids_cache if k isa Tuple && length(k) == 2 && k[1] == tp && k[2] isa Integer && k[2] > 0]
    if !isempty(c_ids)
        ids = sort!(unique!(c_ids))
        _MASK_IDS_CACHE[tp] = ids
        return ids
    end
    return Int[]
end

"""
    compute_lesion_volume(lid, tp_idx) -> Dict{String, Float64}

Compute lesion volume from the cached mask at a specific time point.
Uses display-space voxel spacing from Main.first_spacing.
Returns Dict("volume_mm3", "volume_cc", "voxel_count", "diameter_mm").
"""
function compute_lesion_volume(lid::Int, tp_idx::Int)::Dict{String, Float64}
    cache_key = (tp_idx, lid)
    haskey(_volume_cache, cache_key) && return _volume_cache[cache_key]
    
    result = Dict{String, Float64}("volume_mm3" => 0.0, "volume_cc" => 0.0, 
                                     "voxel_count" => 0.0, "diameter_mm" => 0.0)
    try
        entry = _MEH.get_or_load_tp_data(tp_idx)
        entry === nothing && return result
        mask = if isdefined(_MEH, :lymph_node_validation_mode) && _MEH.lymph_node_validation_mode[]
            entry.anat_i16 !== nothing ? entry.anat_i16 : (entry.anatomy !== nothing ? entry.anatomy : _MEH.global_ts_atlas[])
        else
            entry.mask
        end
        mask === nothing && return result
        
        # Count voxels with this label
        voxel_count = count(x -> x == lid, mask)
        voxel_count == 0 && return result
        
        # Get spacing: display space = native / HIRES_FACTOR for x,y
        native_spacing = try
            Main.first_spacing
        catch
            (1.0, 1.0, 1.0)
        end
        hires_factor = try
            Main.HIRES_FACTOR
        catch
            2.0
        end
        
        # Display spacing
        sp_x = native_spacing[1] / hires_factor
        sp_y = native_spacing[2] / hires_factor
        sp_z = native_spacing[3]
        
        voxel_vol_mm3 = sp_x * sp_y * sp_z
        volume_mm3 = voxel_count * voxel_vol_mm3
        volume_cc = volume_mm3 / 1000.0
        
        # Equivalent sphere diameter
        diameter_mm = 2.0 * (3.0 * volume_mm3 / (4.0 * π))^(1.0/3.0)
        
        result["volume_mm3"] = volume_mm3
        result["volume_cc"] = volume_cc
        result["voxel_count"] = Float64(voxel_count)
        result["diameter_mm"] = diameter_mm
    catch e
        @warn "Volume computation failed for lesion $lid at TP $tp_idx: $e"
    end
    
    _volume_cache[cache_key] = result
    return result
end

"""
    precompute_all_volumes!(mask_vol, tp_idx)

Single O(N) pass over the mask volume to accumulate voxel counts for ALL lesion IDs.
Populates `_volume_cache` so that subsequent `compute_lesion_volume` calls are O(1) cache hits.
Should be called once per TP at load time (alongside `precompute_mask_centroids!`).
"""
function precompute_all_volumes!(mask_vol::AbstractArray{T, 3}, tp_idx::Int) where T
    # Single pass: count voxels per label
    voxel_counts = Dict{Int, Int}()
    @inbounds for v in mask_vol
        iv = Int(round(v))
        if iv > 0
            voxel_counts[iv] = get(voxel_counts, iv, 0) + 1
        end
    end
    
    isempty(voxel_counts) && return
    
    # Get spacing
    native_spacing = try
        Main.first_spacing
    catch
        (1.0, 1.0, 1.0)
    end
    hires_factor = try
        Main.HIRES_FACTOR
    catch
        2.0
    end
    sp_x = native_spacing[1] / hires_factor
    sp_y = native_spacing[2] / hires_factor
    sp_z = native_spacing[3]
    voxel_vol_mm3 = sp_x * sp_y * sp_z
    
    for (lid, vc) in voxel_counts
        volume_mm3 = vc * voxel_vol_mm3
        volume_cc = volume_mm3 / 1000.0
        diameter_mm = 2.0 * (3.0 * volume_mm3 / (4.0 * π))^(1.0/3.0)
        _volume_cache[(tp_idx, lid)] = Dict{String, Float64}(
            "volume_mm3" => volume_mm3,
            "volume_cc" => volume_cc,
            "voxel_count" => Float64(vc),
            "diameter_mm" => diameter_mm
        )
    end
    if _MEH.PERF_LOG[]; println("[PERF] Precomputed volumes for $(length(voxel_counts)) lesions at TP $tp_idx"); flush(stdout); end
end

# ─── Match Analysis ──────────────────────────────────────────────────────────

"""
    MatchAnalysisResult

Contains volume/SUV comparison data for a lesion tracked across time points.
"""
struct MatchAnalysisResult
    group_id::Int
    current_volume_mm3::Float64
    current_volume_cc::Float64
    current_diameter_mm::Float64
    current_suv_max::Float32
    current_suv_peak::Float32
    # Baseline comparison
    baseline_volume_mm3::Float64
    baseline_volume_cc::Float64
    baseline_suv_max::Float32
    baseline_suv_peak::Float32
    baseline_node::String
    baseline_lid::Int
    # Deltas
    volume_delta_pct::Float64
    volume_delta_abs_cc::Float64
    suv_max_delta_abs::Float32
    suv_max_delta_pct::Float64
    suv_peak_delta_abs::Float32
    suv_peak_delta_pct::Float64
    recip_category::String       # CR, PR, SD, PD, or N/A
    n_timepoints::Int            # total TPs in this match group
end

"""
    compute_match_analysis(lid, tp_idx) -> Union{MatchAnalysisResult, Nothing}

Compute longitudinal match analysis for a lesion. Finds the earliest
time point in the same match group (baseline), computes volume and SUV
at both time points, and calculates deltas.
"""
function compute_match_analysis(lid::Int, tp_idx::Int)::Union{MatchAnalysisResult, Nothing}
    # Find match group for this lesion
    current_node = _MEH.get_node_name_for_tp(tp_idx)
    match_groups = LA.get_match_groups()
    
    group_id = nothing
    members = nothing
    for (gid, mems) in match_groups
        if any(m -> m[1] == current_node && m[2] == lid, mems)
            group_id = gid
            members = mems
            break
        end
    end
    
    group_id === nothing && return nothing
    length(members) < 2 && return nothing
    
    # Find baseline (earliest TP in group)
    sorted_members = sort(members, by = m -> LA._tp_index_from_node(m[1]))
    baseline_member = sorted_members[1]
    baseline_node = baseline_member[1]
    baseline_lid = baseline_member[2]
    baseline_tp_idx = LA._tp_index_from_node(baseline_node)
    
    # Skip if current IS the baseline
    if baseline_node == current_node && baseline_lid == lid
        # Still report volume but no delta
        cur_vol = compute_lesion_volume(lid, tp_idx)
        cur_suv = _get_suv_max(lid, tp_idx)
        cur_suv_peak = _get_suv_peak(lid, tp_idx)
        return MatchAnalysisResult(
            group_id,
            cur_vol["volume_mm3"], cur_vol["volume_cc"], cur_vol["diameter_mm"], cur_suv, cur_suv_peak,
            0.0, 0.0, 0.0f0, 0.0f0, "", 0,
            0.0, 0.0, 0.0f0, 0.0, 0.0f0, 0.0,
            "N/A (baseline)", length(members)
        )
    end
    
    # Compute volumes
    cur_vol = compute_lesion_volume(lid, tp_idx)
    base_vol = compute_lesion_volume(baseline_lid, baseline_tp_idx)
    
    # Compute SUV
    cur_suv = _get_suv_max(lid, tp_idx)
    base_suv = _get_suv_max(baseline_lid, baseline_tp_idx)
    cur_suv_peak = _get_suv_peak(lid, tp_idx)
    base_suv_peak = _get_suv_peak(baseline_lid, baseline_tp_idx)
    
    # Compute deltas
    vol_delta_abs = cur_vol["volume_cc"] - base_vol["volume_cc"]
    vol_delta_pct = base_vol["volume_cc"] > 0.001 ? (vol_delta_abs / base_vol["volume_cc"]) * 100.0 : 0.0
    
    suv_max_delta_abs = cur_suv - base_suv
    suv_max_delta_pct = base_suv > 0.1f0 ? Float64(suv_max_delta_abs / base_suv) * 100.0 : 0.0
    
    suv_peak_delta_abs = cur_suv_peak - base_suv_peak
    suv_peak_delta_pct = base_suv_peak > 0.1f0 ? Float64(suv_peak_delta_abs / base_suv_peak) * 100.0 : 0.0
    
    # RECIP classification based on volume change
    recip = if cur_vol["volume_cc"] < 0.001 && base_vol["volume_cc"] > 0.001
        "RECIP-CR"  # Complete Response (disappeared)
    elseif vol_delta_pct < -30.0
        "RECIP-PR"  # Partial Response (>30% decrease)
    elseif vol_delta_pct > 20.0
        "RECIP-PD"  # Progressive Disease (>20% increase)
    else
        "RECIP-SD"  # Stable Disease
    end
    
    return MatchAnalysisResult(
        group_id,
        cur_vol["volume_mm3"], cur_vol["volume_cc"], cur_vol["diameter_mm"], cur_suv, cur_suv_peak,
        base_vol["volume_mm3"], base_vol["volume_cc"], base_suv, base_suv_peak, baseline_node, baseline_lid,
        vol_delta_pct, vol_delta_abs, suv_max_delta_abs, suv_max_delta_pct, suv_peak_delta_abs, suv_peak_delta_pct,
        recip, length(members)
    )
end

"""
    _get_suv_max(lid, tp_idx) -> Float32

Get SUVmax for a lesion (maximum across all voxels strictly within the lesion mask).
"""
function _get_suv_max(lid::Int, tp_idx::Int)::Float32
    return get_lesion_suv_metrics(lid, tp_idx).max
end

"""
    _get_suv_mean(lid, tp_idx) -> Float32

Get SUVmean for a lesion (mean across all voxels strictly within the lesion mask).
"""
function _get_suv_mean(lid::Int, tp_idx::Int)::Float32
    return get_lesion_suv_metrics(lid, tp_idx).mean
end

"""
    _get_suv_peak(lid, tp_idx) -> Float32

Get SUVpeak for a lesion (mean SUV in 1cm³ sphere around max voxel within the lesion mask).
"""
function _get_suv_peak(lid::Int, tp_idx::Int)::Float32
    return get_lesion_suv_metrics(lid, tp_idx).peak
end

"""
    precompute_metrics_for_tp!(tp_idx::Int)

Pre-computes metrics (background SUVs, volume, SUV max, SUV mean, SUV peak) for all lesions on a TP in the background.
"""
function precompute_metrics_for_tp!(tp_idx::Int)
    Threads.@spawn begin
        try
            # Pre-compute background SUVs (slowest first-call)
            try get_background_suvs(tp_idx) catch; end
            
            pet_vol, mask_vol = _get_tp_pet_and_mask(tp_idx)
            if pet_vol !== nothing && mask_vol !== nothing
                precompute_all_suv_metrics!(pet_vol, mask_vol, tp_idx)
            end
            
            mask = mask_vol !== nothing ? mask_vol : lock(_MEH._tp_cache_lock) do
                if haskey(_MEH.tp_data_cache, tp_idx)
                    entry = _MEH.tp_data_cache[tp_idx]
                    isdefined(entry, :mask_i16) ? entry.mask_i16 : entry.mask
                else
                    nothing
                end
            end
            mask === nothing && return
            lesion_ids = filter(x -> x > 0, unique(mask))
            
            for lid in lesion_ids
                try compute_lesion_volume(Int(lid), tp_idx) catch; end
                try get_lesion_suv_metrics(Int(lid), tp_idx) catch; end
                try compute_lesion_suv_string(Int(lid), tp_idx) catch; end
            end
            @debug "[PRECOMPUTE] TP $tp_idx: $(length(lesion_ids)) lesions done"
        catch e
            @warn "[PRECOMPUTE] Failed for TP $tp_idx" e
        end
    end
end

function get_cached_organ_name(sid::Int, tp::Int)
    get!(_organ_classification_cache, (sid, tp)) do
        entry = lock(_MEH._tp_cache_lock) do
            get(_MEH.tp_data_cache, tp, nothing)
        end
        entry === nothing && return ""
        entry.anatomy === nothing && return ""
        try
            # Use per-TP label map (prostate zones for MRI TPs, body labels for CT/PET)
            ts_names_for_tp = get(_MEH.anatomy_labels_cache, tp, _MEH.global_ts_names[])
            organ = LA.classify_and_pick_best_organ(entry.mask_i16, entry.anatomy, ts_names_for_tp, sid)
            organ === nothing && return ""
            formatted = try LA.lookup_anatomy(organ) catch; "" end
            if isempty(formatted) || formatted == organ
                return replace(organ, "_" => " ")
            end
            return formatted
        catch
            return ""
        end
    end
end

"""
    format_match_analysis(result::MatchAnalysisResult) -> String

Format match analysis result for display in the metadata panel.
"""
function format_match_analysis(r::MatchAnalysisResult)::String
    parts = String[]
    push!(parts, "Vol: $(round(r.current_volume_cc, digits=2))cc ($(round(r.current_diameter_mm, digits=1))mm⌀)")
    
    if r.baseline_volume_cc > 0.001
        sign = r.volume_delta_pct >= 0 ? "+" : ""
        push!(parts, "ΔVol: $(sign)$(round(r.volume_delta_pct, digits=1))% ($(sign)$(round(r.volume_delta_abs_cc, digits=2))cc)")
    end
    
    if r.baseline_suv_max > 0.1f0
        sign_m = r.suv_max_delta_abs >= 0 ? "+" : ""
        push!(parts, "ΔSUVmax: $(sign_m)$(round(r.suv_max_delta_abs, digits=1)) ($(sign_m)$(round(r.suv_max_delta_pct, digits=1))%)")
    end
    if r.baseline_suv_peak > 0.1f0
        sign_p = r.suv_peak_delta_abs >= 0 ? "+" : ""
        push!(parts, "ΔSUVpeak: $(sign_p)$(round(r.suv_peak_delta_abs, digits=1)) ($(sign_p)$(round(r.suv_peak_delta_pct, digits=1))%)")
    end
    
    push!(parts, "Grp $(r.group_id) [$(r.n_timepoints) TPs] $(r.recip_category)")
    
    return join(parts, " | ")
end

# ─── UI helpers ──────────────────────────────────────────────────────────────
function all_categories(schema::Vector{QuestionDef})::Vector{String}
    # Fixed order to match the Slicer extension layout
    SLICER_ORDER = [
        "Technical Parameters",
        "Identification",
        "Location",
        "Morphology",
        "Quantitative",
        "Clinical Context",
        "Prostate Analysis",
        "Final Assessment",
        "Reporting",
    ]
    cats_in_schema = Set{String}()
    for q in schema, c in q.categories; push!(cats_in_schema, c) end
    # Use Slicer order, then append any extra categories
    result = String[]
    for cat in SLICER_ORDER
        cat in cats_in_schema && push!(result, cat)
    end
    for cat in sort(collect(cats_in_schema))
        cat in result || push!(result, cat)
    end
    return result
end

# ─── SearchableMenu: Menu with type-to-filter ────────────────────────────────
# A factory that wraps a standard Menu with per-instance keyboard handlers.
# When the dropdown is open, typing filters options in real time.
# Returns the Menu itself so `.i_selected[]` / `.selection[]` code is unchanged.

"""Compute character-bigram Dice + token/substring/prefix overlap score for ranking dropdown options."""
function _string_overlap_score(query::AbstractString, candidate::AbstractString)::Float64
    q = lowercase(strip(query))
    c = lowercase(strip(candidate))
    (isempty(q) || isempty(c)) && return 0.0

    # Extract trailing identifier token (e.g. "Pat27" from "[PRE] FDM_...__Pat27" or "Pat27")
    c_clean = replace(c, r"^\[[^\]]+\]\s*" => "")
    c_tail = occursin("__", c_clean) ? split(c_clean, "__")[end] : c_clean

    (c_tail == q || c_clean == q || c == q) && return 1000.0
    if startswith(c_tail, q)
        return 700.0 + length(q) / max(1, length(c_tail))
    elseif startswith(c_clean, q)
        return 600.0 + length(q) / max(1, length(c_clean))
    end
    if occursin(q, c_tail)
        return 350.0 + length(q) / max(1, length(c_tail))
    elseif occursin(q, c_clean)
        return 250.0 + length(q) / max(1, length(c_clean))
    elseif occursin(q, c)
        return 200.0 + length(q) / max(1, length(c))
    end

    # Plural/suffix tolerance
    q_norm = replace(q, r"(ae|es|s)$" => "")
    if q_norm != q && !isempty(q_norm) && occursin(q_norm, c_clean)
        return 180.0 + length(q_norm) / max(1, length(c_clean))
    end

    # Multi-token overlap
    q_toks = [String(t) for t in split(replace(q, r"[^a-z0-9]+" => " ")) if !isempty(t)]
    c_toks = Set(String(t) for t in split(replace(c_clean, r"[^a-z0-9]+" => " ")) if !isempty(t))
    tok_hits = 0
    if !isempty(q_toks) && !isempty(c_toks)
        for qt in q_toks
            if qt in c_toks || any(ct -> occursin(qt, ct), c_toks)
                tok_hits += 1
            end
        end
    end
    if tok_hits == length(q_toks) && tok_hits > 0
        return 120.0 + length(q) / max(1, length(c_clean))
    end

    # If the query contains numeric IDs (e.g. "pat27" -> "27"), don't fuzzy-match unrelated patient numbers (e.g. "pat3")
    q_nums = [m.match for m in eachmatch(r"\d+", q)]
    if !isempty(q_nums) && !all(d -> occursin(d, c_clean), q_nums)
        return 0.0
    end

    # Character bigram Dice overlap (handles slight typos / partial order)
    bigram_dice = 0.0
    if length(q) >= 2 && length(c_clean) >= 2
        q_bg = Set{SubString{String}}()
        i = firstindex(q)
        while i < lastindex(q)
            ni = nextind(q, i)
            push!(q_bg, SubString(q, i, ni))
            i = ni
        end
        c_bg = Set{SubString{String}}()
        j = firstindex(c_clean)
        while j < lastindex(c_clean)
            nj = nextind(c_clean, j)
            push!(c_bg, SubString(c_clean, j, nj))
            j = nj
        end
        if !isempty(q_bg) && !isempty(c_bg)
            inter = length(intersect(q_bg, c_bg))
            bigram_dice = (2.0 * inter) / (length(q_bg) + length(c_bg))
        end
    end

    if tok_hits > 0 && length(q_toks) > 1
        return 60.0 * (tok_hits / length(q_toks)) + 25.0 * bigram_dice
    elseif bigram_dice >= 0.40
        return 50.0 * bigram_dice
    end
    return 0.0
end

function _rank_best_overlap_matches(query::AbstractString, candidates::Vector{String}; limit::Int=50)::Vector{String}
    q = strip(String(query))
    isempty(q) && return length(candidates) > limit ? candidates[1:limit] : copy(candidates)
    direct = Tuple{Float64, Int, String}[]
    fuzzy = Tuple{Float64, Int, String}[]
    for (idx, cand) in enumerate(candidates)
        sc = _string_overlap_score(q, cand)
        if sc >= 120.0
            push!(direct, (sc, idx, cand))
        elseif sc > 0.0
            push!(fuzzy, (sc, idx, cand))
        end
    end
    chosen = !isempty(direct) ? direct : fuzzy
    sort!(chosen; by = x -> (-x[1], x[2]))
    n_out = min(limit, length(chosen))
    return String[chosen[k][3] for k in 1:n_out]
end

"""
    searchable_menu(g, row, cols; options, default=1, fontsize=10, fts_table="anatomy_fts", allow_custom=true, suppress_selection_ref=nothing)

Create a searchable dropdown.  Returns a standard **Menu** widget.

When the dropdown is open, typing characters filters and ranks the visible options
by best string overlap (backed by an in-memory option list and SQLite FTS5 index).
Backspace removes a character from the filter. Escape resets the filter.
Enter selects the top match. Closing the dropdown restores all options.
"""
function searchable_menu(g, row, cols;
        options,
        default = 1,
        fts_table = "anatomy_fts",
        allow_custom::Bool = true,
        suppress_selection_ref::Union{Nothing, Ref{Bool}} = nothing,
        fontsize = 10,
        width = nothing,
        tellwidth::Bool = true)

    # Snapshot original full options
    opts_vec = options isa Observable ? copy(options[]) : collect(String, options)
    isempty(opts_vec) && (opts_vec = ["(none)"])
    all_opts = Ref(opts_vec)

    # Standard Menu — limit initial options only if large ontology (>150 items)
    MAX_INIT = 50
    init_opts = length(all_opts[]) > 150 ?
        vcat(all_opts[][1:MAX_INIT], ["(type to filter $(length(all_opts[])) items...)"]) :
        copy(all_opts[])
    menu = if width === nothing
        Menu(g[row, cols];
            options   = init_opts,
            default   = default,
            fontsize  = fontsize,
            tellwidth = tellwidth)
    else
        Menu(g[row, cols];
            options   = init_opts,
            default   = default,
            fontsize  = fontsize,
            width     = width,
            tellwidth = tellwidth)
    end

    filter_buf = Ref("")

    # ── When menu opens → reset filter; when it closes → restore limited options ──
    on(menu.is_open) do is_open
        if is_open
            filter_buf[] = ""
        else
            if !isempty(filter_buf[])
                _last_menu_filter_text[objectid(menu)] = filter_buf[]
            end
            sel = menu.selection[]
            
            # If the user typed something but clicked away without selecting, commit custom text (only when allow_custom=true)
            if allow_custom && !isempty(filter_buf[]) && (sel === nothing || isempty(string(sel)))
                typed_str = filter_buf[]
                current_opts = all_opts[]
                if !(typed_str in current_opts)
                    empty_idx = findfirst(opt -> isempty(strip(string(opt))), current_opts)
                    if empty_idx == 1
                        menu.options[] = vcat([current_opts[1], typed_str], current_opts[2:end])
                        sel = typed_str
                        menu.i_selected[] = 2
                    else
                        menu.options[] = vcat([typed_str], current_opts)
                        sel = typed_str
                        menu.i_selected[] = 1
                    end
                else
                    menu.options[] = current_opts
                    idx = findfirst(==(typed_str), current_opts)
                    sel = typed_str
                    menu.i_selected[] = idx !== nothing ? idx : 1
                end
                filter_buf[] = ""
            else
                if !isempty(filter_buf[])
                    _apply_searchable_filter!(menu, "", all_opts[], fts_table; suppress_selection_ref=suppress_selection_ref)
                end
                if sel !== nothing && !isempty(string(sel)) && !startswith(string(sel), "(no match for ")
                    sel_str = string(sel)
                    prev_sup = suppress_selection_ref === nothing ? false : suppress_selection_ref[]
                    suppress_selection_ref !== nothing && (suppress_selection_ref[] = true)
                    try
                        _set_menu_selection_string!(menu, sel_str; all_opts = (options isa Observable ? options : nothing))
                    finally
                        suppress_selection_ref !== nothing && (suppress_selection_ref[] = prev_sup)
                    end
                end
                filter_buf[] = ""
            end
        end
    end

    # ── Keyboard: type to filter (scoped to this menu's blockscene) ──
    bscene = menu.blockscene
    _filter_pending = Ref(false)
    
    function _debounced_filter!()
        _filter_pending[] && return
        _filter_pending[] = true
        @async begin
            sleep(0.08)  # 80ms debounce for rapid typing
            _filter_pending[] = false
            _apply_searchable_filter!(menu, filter_buf[], all_opts[], fts_table; suppress_selection_ref=suppress_selection_ref)
        end
    end

    on(bscene, events(bscene).unicode_input, priority = 100) do char
        !menu.is_open[] && return Consume(false)
        filter_buf[] *= string(char)
        menu.prompt[] = "Filter: $(filter_buf[])"  # instant visual feedback
        _debounced_filter!()
        return Consume(true)
    end

    on(bscene, events(bscene).keyboardbutton, priority = 100) do event
        !menu.is_open[] && return Consume(false)
        act = event.action
        (act == Makie.Keyboard.press || act == Makie.Keyboard.repeat) || return Consume(false)

        if event.key == Makie.Keyboard.backspace && !isempty(filter_buf[])
            filter_buf[] = filter_buf[][1:prevind(filter_buf[], end)]
            menu.prompt[] = isempty(filter_buf[]) ? "Select..." : "Filter: $(filter_buf[])"
            _debounced_filter!()
            return Consume(true)
        elseif event.key == Makie.Keyboard.enter
            # Apply immediately if debounce hasn't run yet, then commit top best-overlap match
            if !isempty(filter_buf[])
                _apply_searchable_filter!(menu, filter_buf[], all_opts[], fts_table; suppress_selection_ref=suppress_selection_ref)
            end
            opts = menu.options[]
            top_sel = nothing
            if !isempty(opts) && !startswith(string(opts[1]), "(no match for ") && !startswith(string(opts[1]), "(type to filter")
                top_sel = opts[1]
                filter_buf[] = ""
                menu.i_selected[] = 1
            else
                filter_buf[] = ""
            end
            menu.is_open[] = false
            if top_sel !== nothing && menu.selection[] != top_sel
                menu.selection[] = top_sel
            elseif top_sel !== nothing
                notify(menu.selection)
            end
            return Consume(true)
        elseif event.key == Makie.Keyboard.escape
            filter_buf[] = ""
            _apply_searchable_filter!(menu, "", all_opts[], fts_table; suppress_selection_ref=suppress_selection_ref)
            menu.is_open[] = false   # Close the dropdown
            return Consume(true)
        end
        return Consume(false)
    end

    # ── Track Observable option changes ──
    if options isa Observable
        on(options) do new_opts
            all_opts[] = collect(String, new_opts)
            if !menu.is_open[]
                _apply_searchable_filter!(menu, "", all_opts[], fts_table; suppress_selection_ref=suppress_selection_ref)
            end
        end
    end

    return _register_menu!(menu)
end

const _REGISTERED_MENUS = Set{UInt64}()

"""Register a Menu widget in the global registry and enforce that opening any menu closes all others."""
function _register_menu!(m::Makie.Menu)
    !(m in _ALL_MENUS) && push!(_ALL_MENUS, m)
    m_id = objectid(m)
    if !(m_id in _REGISTERED_MENUS)
        push!(_REGISTERED_MENUS, m_id)
        on(m.is_open) do is_open
            if is_open
                _active_open_menu[] = m
                # Ensure popup scene and all its option plots are visible when menu opens.
                # This is needed because _set_widget_visible! may have set menuscene.visible=false
                # or plot.visible=false when hiding/showing section rows. Without this,
                # the dropdown options list would not render even though is_open=true.
                if hasproperty(m, :blockscene) && !isempty(m.blockscene.children)
                    menuscene = m.blockscene.children[1]
                    menuscene.visible[] = true
                    for p in menuscene.plots
                        try; p.visible[] = true; catch; end
                    end
                end
                for other in _ALL_MENUS
                    if other !== m
                        try
                            if other.is_open[]
                                other.is_open[] = false
                            end
                        catch; end
                    end
                end
            else
                if _active_open_menu[] === m
                    _active_open_menu[] = nothing
                end
                _menu_just_closed_time[] = time()
            end
        end
    end
    return m
end

"""Apply the current filter text to a searchable menu's options.
Uses SQLite FTS5 for ranked search with BM25 relevance scoring on large option sets (anatomy).
Falls back to linear substring scan for small sets or when FTS5 returns empty."""
function _apply_searchable_filter!(menu, query::String, full_opts::Vector{String}, fts_table="anatomy_fts"; suppress_selection_ref::Union{Nothing, Ref{Bool}}=nothing)
    MAX_DISPLAY = 50  # Limit displayed matches to prevent Makie layout rebuild bottleneck
    prev_sup = suppress_selection_ref === nothing ? false : suppress_selection_ref[]
    suppress_selection_ref !== nothing && (suppress_selection_ref[] = true)
    try
        if isempty(query)
            # Show all items if <= 150 items (small schema dropdowns), else first MAX_DISPLAY items
            if length(full_opts) > 150
                new_opts = vcat(full_opts[1:MAX_DISPLAY], ["(type to filter $(length(full_opts)) items...)"])
                # CRITICAL: Preserve current selection in new_opts so Makie does not erase it!
                cur_sel = menu.selection[]
                if cur_sel !== nothing && !isempty(string(cur_sel))
                    cur_str = string(cur_sel)
                    if !(cur_str in new_opts)
                        empty_idx = findfirst(opt -> isempty(strip(string(opt))), new_opts)
                        if empty_idx == 1
                            new_opts = vcat([new_opts[1], cur_str], new_opts[2:end])
                        else
                            new_opts = vcat([cur_str], new_opts)
                        end
                    end
                end
            else
                new_opts = copy(full_opts)
            end
            # Skip no-op: avoid Makie layout rebuild if options haven't changed
            if menu.options[] != new_opts
                cur_s = menu.selection[]
                menu.options[] = new_opts
                if cur_s !== nothing && !isempty(string(cur_s))
                    idx = findfirst(==(string(cur_s)), new_opts)
                    if idx !== nothing
                        _set_menu_idx!(menu, idx)
                    end
                end
            end
            if menu.prompt[] != "Select..."
                menu.prompt[]  = "Select..."
            end
        else
            # Combine in-memory FTS5 search (for large sets >= 100 items) with best-overlap ranking
            use_fts = (fts_table != "") && length(full_opts) >= 100
            fts_hits = use_fts ? fts_search(fts_table, query; limit = max(MAX_DISPLAY * 2, 100)) : String[]
            pool = if length(full_opts) <= 2000
                full_opts
            elseif !isempty(fts_hits)
                fts_hits
            else
                full_opts
            end
            filtered = _rank_best_overlap_matches(query, pool; limit = MAX_DISPLAY)
            if isempty(filtered) && !isempty(fts_hits)
                filtered = fts_hits[1:min(MAX_DISPLAY, length(fts_hits))]
            end

            new_opts = if isempty(filtered)
                ["(no match for '$query')"]
            else
                filtered
            end
            # Preserve selection only if not actively narrowing a non-custom picker away from stale selection,
            # OR keep best overlap at index 1 when query is non-empty!
            if menu.options[] != new_opts
                cur_s = menu.selection[]
                menu.options[] = new_opts
                if cur_s !== nothing && (string(cur_s) in new_opts)
                    idx = findfirst(==(string(cur_s)), new_opts)
                    idx !== nothing && _set_menu_idx!(menu, idx)
                elseif !isempty(new_opts)
                    _set_menu_idx!(menu, 1)
                end
            end
            new_prompt = "Filter: $query"
            if menu.prompt[] != new_prompt
                menu.prompt[] = new_prompt
            end
        end
    finally
        suppress_selection_ref !== nothing && (suppress_selection_ref[] = prev_sup)
    end
end

# ─── Channel Proxy for deferred connection (parallel startup) ────────────────

"""
    ChannelProxy

Wraps a `Ref{Union{Channel, Nothing}}` so that `put!(proxy, event)` silently
drops events when the channel is not yet connected (= `nothing`).
This enables creating the Makie GUI before the Vulkan display channel exists.
"""
struct ChannelProxy
    ref::Ref{Union{Base.Channel, Nothing}}
    queue::Vector{Any}
    ChannelProxy(ref) = new(ref, Any[])
end

function Base.put!(proxy::ChannelProxy, event)
    ch = proxy.ref[]
    if ch !== nothing
        try
            put!(ch, event)
        catch e
            @warn "ChannelProxy put! failed: $e"
        end
    else
        push!(proxy.queue, event)
    end
end

"""Holds references returned by create_metadata_window for later channel connection."""
mutable struct MetadataWindowResult
    fig::Any
    channel_ref::Ref{Union{Base.Channel, Nothing}}
    lesion_db::Any
    trigger_m2::Observable{Bool}
    m2_mode::Observable{String}
    set_compare_mode::Observable{Bool}
    ui_queue::Vector{Function}
    ui_lock::ReentrantLock
    proxy::Union{ChannelProxy, Nothing}
    on_switch_case::Observable{String}
    MetadataWindowResult(fig, ch_ref, ldb=nothing, proxy=nothing) = new(fig, ch_ref, ldb, Observable(false), Observable("Pure PET (Current TP)"), Observable(false), Function[], ReentrantLock(), proxy, Observable{String}(""))
end

"""Connect a live channel to a previously created metadata window (greyed-out → active)."""
function connect_channel!(win::MetadataWindowResult, ch::Base.Channel)
    win.channel_ref[] = ch
    if win.proxy !== nothing
        @async try
            for ev in win.proxy.queue
                put!(ch, ev)
            end
            empty!(win.proxy.queue)
        catch; end
    end
    println("  [MAKIE] Channel connected — all controls now active"); flush(stdout)
end

export connect_channel!, MetadataWindowResult

const _is_autosaving = Ref(false)
const _autosave_pending = Ref(false)
const _cached_lesion_ids = Dict{Int, Vector{Int}}()
const _organ_classification_cache = Dict{Tuple{Int,Int}, String}()

# ─── Main window ─────────────────────────────────────────────────────────────
function create_metadata_window(
        active_lesion_id::Observable{String},
        lesion_ids::Observable{Vector{String}},
        channel_arg::Union{Base.Channel, Nothing};
        save_path::String = DEFAULT_SAVE_PATH,
        ui_hooks::Dict{Symbol, Observable} = Dict{Symbol, Observable}())
    empty!(_all_textboxes)  # clear textbox registry on (re-)creation
    empty!(_ALL_MENUS)
    empty!(_REGISTERED_MENUS)
    _active_open_menu[] = nothing
    _dropdown_event_active[] = false
    obs_m2 = Observable(false)
    obs_set_compare_mode = Observable(false)
    obs_on_switch_case = Observable{String}("")
    _lmw_observables[:obs_set_compare_mode] = obs_set_compare_mode
    _lmw_observables[:on_switch_case] = obs_on_switch_case
    _lmw_observables[:active_lesion_id] = active_lesion_id
    _lmw_observables[:lesion_ids] = lesion_ids
    _current_displayed_lid = Ref{Int}(-1)
    _skip_apply_state = Ref{Bool}(false)
    _is_switching_case = Ref{Bool}(false)
    ui_queue = Function[]
    ui_lock = ReentrantLock()
    _safe_ui_update(f::Function) = f()
    # Wrap channel in Ref for deferred connection (parallel startup)
    channel_ref = Ref{Union{Base.Channel, Nothing}}(channel_arg)
    # Proxy that queues events when channel is not yet connected
    channel = ChannelProxy(channel_ref)

    display_cfg = load_display_config()
    _display_cfg_save_subject = Subject(Bool)
    _display_cfg_save_debounced = _display_cfg_save_subject |> debounce_time(500)
    subscribe!(_display_cfg_save_debounced, lambda(
        on_next = (_) -> save_display_config(display_cfg)
    ))
    local _build_match_display!
    local sec_map_lesions = nothing
    schema   = load_schema()
    radlex   = load_radlex()
    anatomy_ontology = load_anatomy_ontology()  # FoundationalAnatomy labels for Base Anatomy autocomplete
    all_cats = all_categories(schema)

    # In-memory DB with synchronous initial load for instant startup consistency
    init_h5 = save_path == DEFAULT_SAVE_PATH ? DEFAULT_HDF5_PATH : replace(save_path, r"\.json$"i => ".h5")
    try
        h5_act = _get_active_h5_path()
        if !isempty(h5_act) && isfile(h5_act)
            init_h5 = h5_act
        end
    catch; end
    initial_db = try
        raw = isfile(init_h5) ? load_annotations_hdf5(init_h5) : Dict{String,Dict{String,Any}}()
        if isempty(raw)
            raw = load_annotations(save_path)
        end
        _migrate_db(raw)
    catch e
        @warn "Direct load of annotations failed: $e"
        Dict{String,Dict{String,Any}}()
    end
    lesion_db = Observable{Dict}(initial_db)
    is_starred = Observable(false)
    _active_lesion_db[] = lesion_db
    _db_dirty = Ref(false)
    global_app_state = Dict{String, Any}("windowing" => (0.0f0, 0.0f0))
    
    save_status_text = Observable("Ready")
    save_status_color = Observable(RGBf(0.4, 0.9, 0.4))
    _xnat_upload_in_progress = Threads.Atomic{Bool}(false)
    _pending_post_upload_persist = Ref(false)
    local _flush_lesion!
    _lmw_observables[:save_status_text] = save_status_text
    _lmw_observables[:xnat_upload_in_progress] = _xnat_upload_in_progress

    db_channel = Channel{Any}(32)
    Threads.@spawn begin
        for msg in db_channel
            try
                if msg isa SaveDBMessage
                    try
                        db_to_save = copy(msg.db)
                        if isdefined(_MEH, :lymph_node_validation_mode) && _MEH.lymph_node_validation_mode[]
                            if _xnat_upload_in_progress[]
                                _pending_post_upload_persist[] = true
                            else
                                h5_active = _get_active_h5_path()
                                if !isempty(h5_active) && isfile(h5_active)
                                    save_ln_validations(db_to_save, h5_active)
                                end
                            end
                        else
                            save_annotations(db_to_save, msg.path_json)
                            save_annotations_hdf5(db_to_save, msg.path_hdf5)
                            if _xnat_upload_in_progress[]
                                _pending_post_upload_persist[] = true
                            else
                                try
                                    h5_active = _get_active_h5_path()
                                    if !isempty(h5_active) && isfile(h5_active)
                                        persist_to_active_dataset_h5!(db_to_save, h5_active)
                                    end
                                catch e
                                    @warn "Active HDF5 dataset persistence failed" e
                                end
                            end
                        end
                        # Also save measurements alongside annotations (both to HDF5 and companion JSON)
                        try
                            _MEH = parentmodule(@__MODULE__).SegmentationDisplay.MakieEventHandlers
                            meas_path = replace(msg.path_json, ".json" => "_measurements.json")
                            if @isdefined(_viewer_state_ref) && _viewer_state_ref[] !== nothing
                                obj = _viewer_state_ref[].mainForDisplayObjects
                                if !_xnat_upload_in_progress[]
                                    try _MEH.save_measurements_to_h5(_MEH.current_tp_index[]; obj = obj) catch; end
                                else
                                    _pending_post_upload_persist[] = true
                                end
                                saved_spheres = filter(m -> !m.is_active, obj.measurements)
                                saved_lines = filter(m -> !m.is_active, obj.line_measurements)
                                if !isempty(saved_spheres) || !isempty(saved_lines)
                                    save_measurements(saved_spheres, saved_lines, meas_path)
                                end
                            elseif !_xnat_upload_in_progress[]
                                try _MEH.save_measurements_to_h5() catch; end
                            else
                                _pending_post_upload_persist[] = true
                            end
                        catch; end
                        if !_xnat_upload_in_progress[]
                            @async begin
                                save_status_text[] = "Saved OK $(Dates.format(Dates.now(), "HH:MM:SS"))"
                                save_status_color[] = RGBf(0.4, 0.9, 0.4)
                            end
                        end
                    catch e
                        @warn "Database save failed" e
                        @async begin
                            save_status_text[] = "Save failed!"
                            save_status_color[] = RGBf(0.9, 0.2, 0.2)
                        end
                    end
                elseif msg isa LoadDBMessage
                    try
                        db = isfile(msg.path_hdf5) ? load_annotations_hdf5(msg.path_hdf5) : Dict{String,Dict{String,Any}}()
                        if isempty(db)
                            db = load_annotations(msg.path_json)
                        end
                        put!(msg.reply_channel, db)
                    catch e
                        @warn "Database load failed" e
                        put!(msg.reply_channel, Dict{String,Dict{String,Any}}())
                    end
                end
            catch e
                @warn "DB channel consumer error" e
                @async begin
                    save_status_text[] = "Save failed!"
                    save_status_color[] = RGBf(0.9, 0.2, 0.2)
                end
            end
        end
    end

    # Helper for safely extracting and stripping text from Makie Textboxes
    _safe_strip(x) = x === nothing ? "" : String(strip(x))

    # Helper for safely updating Textbox displayed and stored values simultaneously.
    # Resets the internal EditableText cursor to position 0 before changing text
    # to prevent a Makie BoundsError in selection_rects_for_range when the stale
    # cursor position from previous (longer) text exceeds the new text's line_idx bounds.
    function _set_tb_val!(tb, val)
        if tb isa Textbox
            v = _safe_strip(val)
            tb.stored_string[] == v && return  # skip if unchanged
            # Reset cursor to avoid BoundsError in Makie's editabletext internals
            try
                et = getfield(tb, :editor)
                if et !== nothing && hasproperty(et, :cursors)
                    et.cursors[] = [Makie.EditCursor(0)]
                end
            catch; end
            tb.displayed_string[] = v
            tb.stored_string[] = v
        elseif hasproperty(tb, :stored_string)
            v = _safe_strip(val)
            try tb.stored_string[] = v catch; end
            try tb.displayed_string[] = v catch; end
        end
    end

    # ── Theme ──────────────────────────────────────────────────────────────
    BG      = RGBf(0.10, 0.12, 0.15)
    BG_PNL  = RGBf(0.13, 0.15, 0.19)
    ACCENT  = RGBf(0.20, 0.60, 1.00)
    TXT     = :white
    SUBTXT  = RGBf(0.70, 0.75, 0.80)
    GRN     = RGBf(0.15, 0.45, 0.15)
    RED_BTN = RGBf(0.50, 0.10, 0.10)
    BLU_BTN = RGBf(0.20, 0.35, 0.60)
    SEC_HDR = RGBf(0.16, 0.18, 0.22)  # slightly lighter bg for section headers
    LBL_FG  = RGBf(0.90, 0.92, 0.95)  # high-contrast label text on dark bg

    # ── Figure ──────────────────────────────────────────────────────────────
    fig = Figure(size = (920, 900), backgroundcolor = BG, figure_padding = 0)
    
    main_layout = GridLayout(fig[1,1])

    # ── Phase Indicator Bar ──────────────────────────────────────────────────
    phase_layout = GridLayout(main_layout[1, 1:2], tellheight = true)
    btn_prev_phase = Button(phase_layout[1, 1], label = "◀ Prev", buttoncolor = BLU_BTN, labelcolor = LBL_FG)
    phase_lbl = Label(phase_layout[1, 2], "READ", color = ACCENT, font = :bold, fontsize = 18)
    btn_next_phase = Button(phase_layout[1, 3], label = "Next ▶", buttoncolor = BLU_BTN, labelcolor = LBL_FG)
    colsize!(phase_layout, 1, Auto())
    colsize!(phase_layout, 2, Auto())
    colsize!(phase_layout, 3, Auto())
    
    on(btn_prev_phase.clicks) do _
        put!(channel, PrevPhaseEvent())
    end
    on(btn_next_phase.clicks) do _
        put!(channel, NextPhaseEvent())
    end
    _lmw_observables[:clinical_phase_obs] = phase_lbl.text

    sl = Slider(main_layout[2, 2], range = 0:0.01:1, startvalue = 1, horizontal = false, tellheight = false)
    
    g = GridLayout(main_layout[2,1], tellheight = false, halign = :left, valign = :top)
    
    # ── Debounced scroll with startup guard ──────────────────────────────
    # Problem: each sl.value[] update triggers a full GridLayout re-solve (80+ rows).
    # Fix: heavy debounce (200ms, ~5 Hz) + startup guard (5s) to prevent freeze.
    _cached_content_h = Ref(3000.0)
    _scroll_acc = Ref(0.0)
    _scroll_ready = Ref(false)  # Enabled by coordinated startup (see bottom of function)

    # Update cached height when layout actually changes
    on(g.layoutobservables.computedbbox) do bbox
        _cached_content_h[] = bbox.widths[2]
    end

    # ── Direct BBox Scroll (bypasses layout solver, ~54x faster) ──────────
    # Instead of changing valign (which triggers a full layout re-solve on all
    # ~90 rows), we cache widget positions and apply a direct Y-offset.
    # Benchmark: 3.7ms/scroll vs ~200ms/scroll with layout solver.
    _scroll_offset_px = Ref(0.0f0)   # current scroll offset in pixels
    _bbox_cache = Dict{Int, Makie.GeometryBasics.HyperRectangle{2, Float32}}()
    _sub_bbox_cache = Dict{Tuple{Int, Int}, Makie.GeometryBasics.HyperRectangle{2, Float32}}()
    _bbox_cache_ready = Ref(false)
    Rect2f_scroll = Makie.GeometryBasics.HyperRectangle{2, Float32}
    _row_visibility_state = Dict{Int, Bool}()  # tracks current visibility to skip no-ops and bound scroll
    
    _max_scroll_px = Ref(0.0f0)  # pre-computed max scrollable range
    
    function _cache_widget_bboxes!()
        empty!(_bbox_cache)
        empty!(_sub_bbox_cache)
        for (i, c) in enumerate(g.content)
            w = c.content
            bb = w.layoutobservables.computedbbox[]
            _bbox_cache[i] = Rect2f_scroll(Float32[bb.origin[1], bb.origin[2]], Float32[bb.widths[1], bb.widths[2]])
            if w isa Makie.GridLayoutBase.GridLayout
                for (j, sc) in enumerate(w.content)
                    sw = sc.content
                    sbb = sw.layoutobservables.computedbbox[]
                    _sub_bbox_cache[(i, j)] = Rect2f_scroll(Float32[sbb.origin[1], sbb.origin[2]], Float32[sbb.widths[1], sbb.widths[2]])
                end
            end
        end
        # Pre-compute scrollable range using only visible rows
        if !isempty(_bbox_cache)
            vis_bbs = [
                _bbox_cache[i] for (i, c) in enumerate(g.content)
                if any(r_idx -> get(_row_visibility_state, r_idx, true), c.span.rows.start:c.span.rows.stop)
            ]
            if !isempty(vis_bbs)
                min_y = minimum(bb.origin[2] for bb in vis_bbs)
                max_y = maximum(bb.origin[2] + bb.widths[2] for bb in vis_bbs)
                window_h = Float32(size(fig.scene)[2])
                _max_scroll_px[] = max(0.0f0, (max_y - min_y) - window_h + 100.0f0)
            else
                _max_scroll_px[] = 0.0f0
            end
        else
            _max_scroll_px[] = 0.0f0
        end
        _bbox_cache_ready[] = true
    end

    is_syncing_sl = Ref(false)
    _suppress_menu_close = Ref(false)  # Set true during tooltip layout updates to prevent _apply_scroll! from closing menus
    
    function _apply_scroll!(offset_px::Float32)
        # Close any open dropdowns before scrolling to prevent floating overlays
        # (but NOT when called from tooltip show/hide — the menu triggered the tooltip)
        if !_suppress_menu_close[]
            for m in _ALL_MENUS
                try; m.is_open[] && (m.is_open[] = false); catch; end
            end
        end
        _scroll_offset_px[] = offset_px
        !_bbox_cache_ready[] && return
        for (i, c) in enumerate(g.content)
            w = c.content
            orig = get(_bbox_cache, i, nothing)
            orig === nothing && continue
            new_bbox = Rect2f_scroll(Float32[orig.origin[1], orig.origin[2] + offset_px], orig.widths)
            w.layoutobservables.computedbbox[] = new_bbox
            if w isa Makie.GridLayoutBase.GridLayout
                for (j, sc) in enumerate(w.content)
                    sw = sc.content
                    sorig = get(_sub_bbox_cache, (i, j), nothing)
                    sorig === nothing && continue
                    snew_bbox = Rect2f_scroll(Float32[sorig.origin[1], sorig.origin[2] + offset_px], sorig.widths)
                    sw.layoutobservables.computedbbox[] = snew_bbox
                end
            end
        end

        # Keep vertical slider in sync with current scroll position
        if !is_syncing_sl[] && _max_scroll_px[] > 0.0f0
            sl_val = clamp(1.0f0 - (offset_px / _max_scroll_px[]), 0.0f0, 1.0f0)
            is_syncing_sl[] = true
            try
                sl.value[] = sl_val
            finally
                is_syncing_sl[] = false
            end
        end
    end

    # Connect vertical slider drag to scroll
    on(sl.value) do v
        is_syncing_sl[] && return
        !_bbox_cache_ready[] && return
        is_syncing_sl[] = true
        try
            offset = (1.0f0 - Float32(v)) * _max_scroll_px[]
            _apply_scroll!(offset)
        finally
            is_syncing_sl[] = false
        end
    end
    
    # Rocket Subject for scroll — debounce at 50ms (20 Hz, now feasible)
    _scroll_subject = Subject(Float64)
    _scroll_debounced = _scroll_subject |> debounce_time(16)  # ~60fps, feasible at 3.7ms/scroll
    subscribe!(_scroll_debounced, lambda(
        on_next = (delta) -> begin
            !_bbox_cache_ready[] && return
            # Use pre-computed max_scroll from cache (avoids min/max scan on every scroll)
            new_offset = clamp(_scroll_offset_px[] + Float32(delta * _max_scroll_px[]), 0.0f0, _max_scroll_px[])
            _apply_scroll!(new_offset)
        end
    ))
    
    on(fig.scene.events.scroll) do scroll
        if !_scroll_ready[] || !_bbox_cache_ready[] || _any_menu_open()
            return Consume(true)
        end
        if scroll[2] != 0 && _MEH.is_heatgdt_mode_active()
            kstate = events(fig).keyboardstate
            is_lctrl = Makie.Keyboard.left_control in kstate
            is_rctrl = Makie.Keyboard.right_control in kstate
            is_lalt = Makie.Keyboard.left_alt in kstate
            is_ralt = Makie.Keyboard.right_alt in kstate
            if is_lctrl && !is_rctrl && !is_lalt && !is_ralt
                is_shift = (Makie.Keyboard.left_shift in kstate) || (Makie.Keyboard.right_shift in kstate)
                put!(channel, MakieEvents.HeatGDTSliderScrollEvent(:size, Float64(scroll[2]), is_shift))
                return Consume(true)
            elseif is_lalt && !is_ralt && !is_lctrl && !is_rctrl
                put!(channel, MakieEvents.HeatGDTSliderScrollEvent(:dilation, Float64(scroll[2]), false))
                return Consume(true)
            end
        end
        # Push each scroll delta directly — debounce_time(16) handles coalescing
        delta = -scroll[2] * 0.03
        if abs(delta) > 0.0001
            next!(_scroll_subject, delta)
        end
        return Consume(true)
    end
    
    rowgap!(g, 3)   # 3px gap — prevents text bleed between rows
    colgap!(g, 2)   # compact columns
    colsize!(g, 1, Fixed(115))  # compact label column (Fixed 115) to prevent overlap
    r = [0]  # row counter as array for mutation in closures
    nr!() = (r[1] += 1; r[1])

    # High-contrast textbox helper for dark theme
    function styled_textbox(grid_pos; placeholder="", stored_string="", fontsize=10, width=Auto(), tellwidth=false, tellheight=false, kwargs...)
        tb = Textbox(grid_pos;
            placeholder = placeholder,
            stored_string = stored_string,
            fontsize = fontsize,
            textcolor = RGBf(0.95, 0.95, 0.95),
            textcolor_placeholder = RGBf(0.55, 0.58, 0.65),
            boxcolor = RGBf(0.14, 0.16, 0.20),
            boxcolor_focused = RGBf(0.20, 0.24, 0.32),
            boxcolor_hover = RGBf(0.17, 0.20, 0.27),
            bordercolor = RGBf(0.30, 0.35, 0.45),
            bordercolor_focused = ACCENT,
            cursorcolor = RGBf(0.95, 0.95, 0.95),
            width = width,
            tellwidth = tellwidth,
            tellheight = tellheight,
            kwargs...)
        push!(_all_textboxes, tb)  # register for focus guard
        return tb
    end

    # Registry of rows with explicit Fixed heights (Menu, Slider, Textbox rows).
    # set_row_visible! uses this to restore the correct Fixed height instead of Auto()
    # when re-showing a row after it was hidden (e.g., during compare mode toggle).
    _row_fixed_heights = Dict{Int, Int}()  # row_index => pixel_height
    function register_fixed_row!(row_idx::Int, height::Int)
        _row_fixed_heights[row_idx] = height
    end

    # Tracking for inline expandable custom-option add rows (must only be visible when '+' is clicked)
    _custom_add_row_open = Dict{Int, Base.RefValue{Bool}}()
    _custom_add_row_closers = Dict{Int, Function}()
    function _close_all_add_rows!()
        for closer in values(_custom_add_row_closers)
            closer()
        end
    end

    # Row→widget index: maps row_idx → Vector of (blockscene_or_visible_obs) for O(1) lookup
    _row_widget_cache = Dict{Int, Vector{Any}}()
    _row_cache_ready = Ref(false)  # Set to true AFTER construction is complete
    
    function _ensure_row_cache_built!()
        _row_cache_ready[] || return  # Don't cache during construction
        isempty(_row_widget_cache) || return
        for c in g.content
            for row_idx in c.span.rows.start:c.span.rows.stop
                widgets = get!(() -> Any[], _row_widget_cache, row_idx)
                push!(widgets, c.content)
            end
        end
    end
    
    function _invalidate_row_cache!()
        empty!(_row_widget_cache)
    end

    function _set_scene_plots_visible!(sc::Scene, visible::Bool)
        sc.visible[] = visible
        for p in sc.plots
            try; p.visible[] = visible; catch; end
        end
        for ch in sc.children
            # Do NOT recursively hide plots inside menuscene (Makie Menu popup).
            # Menuscene visibility is managed directly by Menu.is_open and its plots must stay visible=true.
            is_menuscene = false
            for m in _ALL_MENUS
                if hasproperty(m, :blockscene) && !isempty(m.blockscene.children) && m.blockscene.children[1] === ch
                    is_menuscene = true
                    break
                end
            end
            if is_menuscene
                ch.visible[] = false
                for p in ch.plots
                    try; p.visible[] = true; catch; end
                end
            else
                _set_scene_plots_visible!(ch, visible)
            end
        end
    end

    function _set_widget_visible!(w, visible::Bool)
        if @isdefined(meas_list_grid) && w === meas_list_grid
            if !visible
                if @isdefined(_empty_meas_lbl)
                    _empty_meas_lbl.visible[] = false
                    hasproperty(_empty_meas_lbl, :blockscene) && _set_scene_plots_visible!(_empty_meas_lbl.blockscene, false)
                end
                if @isdefined(_meas_pool)
                    for p in _meas_pool
                        p.visible[] = false
                    end
                end
            else
                if @isdefined(_rebuild_measurement_list!) && haskey(_lmw_observables, :obs_refresh_measurements)
                    _rebuild_measurement_list!(meas_list_grid, _lmw_observables[:obs_refresh_measurements][])
                end
            end
            return
        end
        if w isa Makie.Menu
            if !visible
                try; w.is_open[] = false; catch; end
            end
            if hasproperty(w, :blockscene) && w.blockscene !== nothing
                w.blockscene.visible[] = visible
                for p in w.blockscene.plots
                    try; p.visible[] = visible; catch; end
                end
                if !isempty(w.blockscene.children)
                    menuscene = w.blockscene.children[1]
                    menuscene.visible[] = visible && (try w.is_open[] catch; false end)
                    for p in menuscene.plots
                        try; p.visible[] = true; catch; end
                    end
                end
            end
            if hasproperty(w, :visible) && (w.visible isa Observable)
                w.visible[] = visible
            end
        elseif w isa Makie.GridLayoutBase.GridLayout
            for elem in contents(w)
                _set_widget_visible!(elem, visible)
            end
        elseif hasproperty(w, :blockscene)
            if w.blockscene !== nothing
                _set_scene_plots_visible!(w.blockscene, visible)
            end
            if hasproperty(w, :visible) && (w.visible isa Observable)
                w.visible[] = visible
            end
        elseif hasproperty(w, :visible) && (w.visible isa Observable)
            w.visible[] = visible
        end
    end

    function set_row_visible!(row_idx::Int, visible::Bool)
        # Custom add-option rows can only be visible if explicitly opened via its '+' button
        if haskey(_custom_add_row_open, row_idx)
            if visible && !_custom_add_row_open[row_idx][]
                visible = false
            end
        end
        # Skip if this row is already in the desired state
        if haskey(_row_visibility_state, row_idx) && _row_visibility_state[row_idx] == visible
            return
        end
        _row_visibility_state[row_idx] = visible
        
        if visible
            if haskey(_row_fixed_heights, row_idx)
                rowsize!(g, row_idx, Fixed(_row_fixed_heights[row_idx]))
            else
                rowsize!(g, row_idx, Auto())
            end
        else
            rowsize!(g, row_idx, Fixed(0))
        end
        if row_idx < r[1]
            rowgap!(g, row_idx, visible ? 2 : 0)
        end
        # Use cached row→widget mapping if ready, otherwise fall back to scanning g.content
        _ensure_row_cache_built!()
        if !isempty(_row_widget_cache)
            widgets = get(_row_widget_cache, row_idx, Any[])
            for w in widgets
                _set_widget_visible!(w, visible)
            end
        else
            # Fallback: scan g.content directly (during construction or before cache is ready)
            for c in g.content
                if c.span.rows.start <= row_idx && c.span.rows.stop >= row_idx
                    _set_widget_visible!(c.content, visible)
                end
            end
        end
    end

    # Header removed for compactness — title was decorative only

    # ── Section helper ──────────────────────────────────────────────────────
    all_section_buttons = Button[]
    function begin_section!(title; default_open=true)
        is_open = Observable(default_open)
        header_r = nr!()
        btn = Button(g[header_r, 1:4], label = @lift($is_open ? "▼  $(title)" : "▶  $(title)"),
            buttoncolor = SEC_HDR, labelcolor = ACCENT, fontsize = 11, halign = :left, width = Relative(1.0))
        push!(all_section_buttons, btn)
        rowsize!(g, header_r, Fixed(26)); register_fixed_row!(header_r, 26)
        
        start_row = r[1] + 1
        end_row_ref = Ref(start_row)  # updated by end_section!
        return (is_open, start_row, header_r, btn, end_row_ref)
    end
    
    function end_section!(sec_data; post_toggle=nothing)
        is_open, start_row, header_r, btn, end_row_ref = sec_data
        end_row = r[1]
        end_row_ref[] = end_row
        
        # If default_open is false, collapse immediately (DURING CONSTRUCTION — use raw scans, not cache)
        if !is_open[]
            for i in start_row:end_row
                _row_visibility_state[i] = false
                rowsize!(g, i, Fixed(0))
            end
            for i in (start_row > 1 ? start_row - 1 : start_row):min(end_row, r[1] - 1)
                rowgap!(g, i, 0)
            end
            for c in g.content
                if c.span.rows.start >= start_row && c.span.rows.stop <= end_row
                    _set_widget_visible!(c.content, false)
                end
            end
        end
        
        on(btn.clicks) do _
            is_open[] = !is_open[]
            println("[MAKIE-SECTION] $(btn.label[]) -> is_open=$(is_open[])"); flush(stdout)
            # Temporarily unblock layout solver for section collapse/expand
            g.block_updates = false
            try
                for i in start_row:end_row
                    set_row_visible!(i, is_open[])
                end
                if post_toggle !== nothing
                    post_toggle(is_open[])
                end
                _invalidate_row_cache!()
                try
                    Makie.GridLayoutBase.update!(fig.layout)
                catch
                    Makie.GridLayoutBase.update!(g)
                end
                Makie.GridLayoutBase.update!(g)
                _cache_widget_bboxes!()
            finally
                g.block_updates = true
                _scroll_offset_px[] = clamp(_scroll_offset_px[], 0.0f0, _max_scroll_px[])
                _apply_scroll!(_scroll_offset_px[])
            end
        end
    end
    
    # Hide/show an entire section (header + content) for compare mode
    function hide_section!(sec_data)
        _, start_row, header_r, _, end_row_ref = sec_data
        for i in header_r:end_row_ref[]
            set_row_visible!(i, false)
        end
    end
    function show_section!(sec_data)
        is_open, start_row, header_r, _, end_row_ref = sec_data
        set_row_visible!(header_r, true)
        if is_open[]
            for i in start_row:end_row_ref[]
                set_row_visible!(i, true)
            end
        end
    end

    # ── Cursor Info (throttled to reduce Makie text re-layout overhead) ──────
    # cursor_info_text updates on every mouse move (~100+ Hz). Throttle to 10Hz
    # to avoid saturating the Makie rendering thread with text layout updates.
    _throttled_cursor_info = Observable("")
    _throttled_cursor_study = Observable("")
    _cursor_throttle_subject = Subject(String)
    _cursor_throttle_debounced = _cursor_throttle_subject |> debounce_time(100)  # 10Hz
    subscribe!(_cursor_throttle_debounced, lambda(
        on_next = (val) -> begin
            _throttled_cursor_info[] = string(_MEH.cursor_info_text[])
            _throttled_cursor_study[] = string(_MEH.cursor_study_text[])
        end
    ))
    on(_MEH.cursor_info_text) do _
        next!(_cursor_throttle_subject, "")
    end
    
    # Study name — compare mode shows both studies
    Label(g[nr!(), 1:4], _throttled_cursor_study,
        fontsize = 11, color = RGBAf(0.6, 0.8, 1.0, 1.0), halign = :left, tellwidth=false, tellheight=false)
    # HU / SUV / Lesion / View / Slice
    Label(g[nr!(), 1:4], _throttled_cursor_info,
        fontsize = 11, color = RGBAf(0.95, 0.85, 0.55, 1.0), halign = :left, tellwidth=false, tellheight=false)
    # Live measurement info (sphere SUV / line distance)
    Label(g[nr!(), 1:4], @lift(string($(_MEH.measurement_info_text))),
        fontsize = 11, color = RGBAf(0.55, 1.0, 0.55, 1.0), halign = :left, tellwidth=false, tellheight=false)
    # Save Status
    Label(g[nr!(), 1:4], save_status_text,
        fontsize = 10, color = save_status_color, halign = :left, tellwidth=false, tellheight=false)

    # ── XNAT Case Navigator ──────────────────────────────────────────────────
    sec_xnat = begin_section!("XNAT Case Navigator"; default_open=false)
    
    function _format_xnat_subject_entry(status::Symbol, users::Vector{String}, subj::AbstractString)::String
        u_clean = String[]
        _push_unique_user!(u_clean, users)
        u_str = join(u_clean, ", ")
        badge = if status == :PROCESSED
            isempty(u_str) ? "[OK]" : "[OK: $u_str]"
        elseif status == :IN_PROGRESS
            isempty(u_str) ? "[..]" : "[..: $u_str]"
        elseif status == :PREPROCESSED
            isempty(u_str) ? "[PRE]" : "[PRE: $u_str]"
        else
            "[RAW]"
        end
        return "$badge $subj"
    end

    function build_xnat_filter_options(subject_users::AbstractDict{String, Vector{String}})::Vector{String}
        opts = String[
            "All Cases",
            "Preprocessed (PRE + OK)",
            "Unreviewed (PRE Only)",
            "Validated / Modified (OK)",
            "Multi-User Modified (>=2 Users)",
            "Raw Scans (RAW)"
        ]
        all_users_map = Dict{String, String}()
        observed_combos = Set{Vector{String}}()
        for (_, us) in subject_users
            clean_us = String[]
            _push_unique_user!(clean_us, us)
            canonical = String[]
            for u in clean_us
                lc = lowercase(u)
                if !haskey(all_users_map, lc)
                    all_users_map[lc] = u
                end
                canon = all_users_map[lc]
                !(canon in canonical) && push!(canonical, canon)
            end
            if length(canonical) >= 2
                sort!(canonical, by=lowercase)
                push!(observed_combos, canonical)
            end
        end
        sorted_users = sort(collect(values(all_users_map)), by=lowercase)
        for u in sorted_users
            lbl = "User: $u"
            !(lbl in opts) && push!(opts, lbl)
        end

        combo_strs = Set{String}()
        # Add every observed multi-user combination first
        for combo in sort(collect(observed_combos), by = c -> (length(c), lowercase(join(c, " + "))))
            lbl = "Users: " * join(combo, " + ")
            push!(combo_strs, lbl)
            push!(opts, lbl)
        end
        # Also present all pairwise (and triple when <= 5 users) combinations of discovered users
        pair_pool = length(sorted_users) <= 8 ? sorted_users : sorted_users[1:8]
        for i in 1:length(pair_pool)
            for j in (i+1):length(pair_pool)
                lbl = "Users: $(pair_pool[i]) + $(pair_pool[j])"
                if !(lbl in combo_strs)
                    push!(combo_strs, lbl)
                    push!(opts, lbl)
                end
            end
        end
        if length(sorted_users) >= 3 && length(sorted_users) <= 5
            for i in 1:length(sorted_users), j in (i+1):length(sorted_users), k in (j+1):length(sorted_users)
                lbl = "Users: $(sorted_users[i]) + $(sorted_users[j]) + $(sorted_users[k])"
                if !(lbl in combo_strs)
                    push!(combo_strs, lbl)
                    push!(opts, lbl)
                end
            end
        end
        return opts
    end

    function matches_xnat_filter(entry_str::AbstractString, filt::AbstractString, subj_users::Vector{String})::Bool
        f = String(strip(filt))
        if isempty(f) || f == "All Cases"
            return true
        elseif f == "Preprocessed (PRE + OK)"
            return !occursin("[RAW]", entry_str)
        elseif f == "Unreviewed (PRE Only)" || f == "Unreviewed (PRE)"
            return occursin("[PRE", entry_str) || occursin("PREPROCESSED", entry_str)
        elseif f == "Validated / Modified (OK)" || f == "Validated (OK)"
            return occursin("[OK", entry_str) || occursin("PROCESSED", entry_str)
        elseif f == "Multi-User Modified (>=2 Users)"
            return length(subj_users) >= 2
        elseif f == "Raw Scans (RAW)"
            return occursin("[RAW]", entry_str) || occursin("RAW", entry_str)
        elseif startswith(f, "User: ")
            target_u = lowercase(strip(f[7:end]))
            return any(u -> lowercase(strip(u)) == target_u, subj_users)
        elseif startswith(f, "Users: ")
            req_users = [lowercase(strip(p)) for p in split(f[8:end], "+") if !isempty(strip(p))]
            isempty(req_users) && return true
            low_u = [lowercase(strip(u)) for u in subj_users]
            return all(r -> r in low_u, req_users)
        end
        return true
    end

    xnat_server_status_text = Observable("XNAT: Checking...")
    xnat_server_status_color = Observable(RGBf(0.8, 0.7, 0.2))
    xnat_projects = Observable(copy(ALLOWED_XNAT_PROJECTS))
    xnat_filter_opts = Observable(build_xnat_filter_options(Dict{String, Vector{String}}()))
    xnat_subjects = Observable(String["(Select Project First)"])
    xnat_subject_status_text = Observable("Status: --")
    xnat_subject_status_color = Observable(RGBf(0.7, 0.7, 0.7))
    raw_subjects_cache = Dict{String, Vector{String}}()
    raw_subject_users_cache = Dict{String, Dict{String, Vector{String}}}()
    is_filtering_patients = Ref(false)
    is_updating_filter_opts = Ref(false)

    xnat_r1 = nr!()
    lbl_xnat_status = Label(g[xnat_r1, 1:3], xnat_server_status_text, fontsize = 10, color = xnat_server_status_color, halign = :left, tellwidth = false)
    btn_xnat_login = Button(g[xnat_r1, 4], label = "Connect", buttoncolor = BLU_BTN, labelcolor = LBL_FG, fontsize = 9)
    rowsize!(g, xnat_r1, Fixed(26)); register_fixed_row!(xnat_r1, 26)

    xnat_r2 = nr!()
    lbl_proj = Label(g[xnat_r2, 1], "Project:", fontsize = 10, halign = :left, color = SUBTXT)
    menu_xnat_proj = searchable_menu(g, xnat_r2, 2; options = xnat_projects, default = "FDM_DPI-2024-7-KRN_Prostata_bimodal_PIPELINE", fts_table = "", allow_custom = false, fontsize = 10)
    lbl_filt = Label(g[xnat_r2, 3], "Filter:", fontsize = 10, halign = :right, color = SUBTXT)
    menu_xnat_filter = searchable_menu(g, xnat_r2, 4; options = xnat_filter_opts, default = "All Cases", fts_table = "", allow_custom = false, suppress_selection_ref = is_updating_filter_opts, fontsize = 9)
    rowsize!(g, xnat_r2, Fixed(28)); register_fixed_row!(xnat_r2, 28)

    xnat_r3 = nr!()
    lbl_subj = Label(g[xnat_r3, 1], "Patient:", fontsize = 10, halign = :left, color = SUBTXT)
    menu_xnat_subj = searchable_menu(g, xnat_r3, 2:4; options = xnat_subjects, default = "(Select Project First)", fts_table = "patient_fts", allow_custom = false, suppress_selection_ref = is_filtering_patients, fontsize = 10, tellwidth = false)
    rowsize!(g, xnat_r3, Fixed(28)); register_fixed_row!(xnat_r3, 28)

    xnat_r3_status = nr!()
    lbl_xnat_subj_status = Label(g[xnat_r3_status, 2:4], xnat_subject_status_text, fontsize = 9, color = xnat_subject_status_color, halign = :left, tellwidth = false)
    rowsize!(g, xnat_r3_status, Fixed(20)); register_fixed_row!(xnat_r3_status, 20)

    xnat_r_search = nr!()
    lbl_search = Label(g[xnat_r_search, 1], "Search/Load:", fontsize = 10, halign = :left, color = SUBTXT)
    tb_patient_search = Textbox(g[xnat_r_search, 2:3], placeholder = "Type patient ID (e.g. pat15 or filter)...", fontsize = 10,
        textcolor = TXT, boxcolor = BG_PNL, boxcolor_focused = RGBf(0.25, 0.30, 0.40),
        bordercolor = RGBf(0.35, 0.40, 0.50), cursorcolor = :white)
    push!(_all_textboxes, tb_patient_search)
    btn_load_patient = Button(g[xnat_r_search, 4], label = "Fetch/Load", buttoncolor = BLU_BTN, labelcolor = LBL_FG, fontsize = 9)
    rowsize!(g, xnat_r_search, Fixed(28)); register_fixed_row!(xnat_r_search, 28)

    xnat_r4 = nr!()
    btn_xnat_prev = Button(g[xnat_r4, 1], label = "◀ Prev", buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 10)
    btn_xnat_save = Button(g[xnat_r4, 2], label = "Save XNAT", buttoncolor = RGBf(0.15, 0.45, 0.15), labelcolor = TXT, fontsize = 10)
    btn_xnat_next = Button(g[xnat_r4, 3], label = "Next ▶", buttoncolor = BLU_BTN, labelcolor = TXT, fontsize = 10)
    btn_xnat_preproc = Button(g[xnat_r4, 4], label = "Preprocess", buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 10)
    rowsize!(g, xnat_r4, Fixed(28)); register_fixed_row!(xnat_r4, 28)

    # Row 5: Prefetch All Project button
    xnat_r5 = nr!()
    btn_xnat_prefetch_all = Button(g[xnat_r5, 1:2], label = "Prefetch All Project", buttoncolor = RGBf(0.18, 0.35, 0.55), labelcolor = LBL_FG, fontsize = 9)
    btn_xnat_cancel_prefetch = Button(g[xnat_r5, 3], label = "Cancel", buttoncolor = RGBf(0.55, 0.18, 0.18), labelcolor = LBL_FG, fontsize = 9)
    _xnat_prefetch_cancel = Ref(false)
    _xnat_prefetch_running = Observable(false)
    lbl_xnat_prefetch_info = Label(g[xnat_r5, 4], "Idle", fontsize = 9, color = SUBTXT, halign = :center)
    rowsize!(g, xnat_r5, Fixed(28)); register_fixed_row!(xnat_r5, 28)

    # Progress & Status Bar for XNAT Fetch / Load / GPU Upload
    xnat_load_progress_pct = Observable(0.0)
    xnat_load_progress_text = Observable("Idle — Select a patient and click Fetch/Load")
    xnat_load_progress_color = Observable(RGBf(0.55, 0.65, 0.75))

    function _make_progress_bar_str(pct::Real, stage_msg::AbstractString)
        p = clamp(Float64(pct), 0.0, 100.0)
        n_bars = 18
        filled = round(Int, (p / 100.0) * n_bars)
        bar = repeat("█", filled) * repeat("░", n_bars - filled)
        pct_int = round(Int, p)
        return "[$(bar)] $(lpad(pct_int, 3))%  $(stage_msg)"
    end

    function _set_xnat_progress!(pct::Real, stage_msg::AbstractString; state::Symbol=:active)
        p = clamp(Float64(pct), 0.0, 100.0)
        xnat_load_progress_pct[] = p
        bar_str = _make_progress_bar_str(p, stage_msg)
        xnat_load_progress_text[] = bar_str
        save_status_text[] = bar_str
        col = if state == :ready
            RGBf(0.3, 0.95, 0.45)
        elseif state == :error
            RGBf(0.95, 0.3, 0.3)
        elseif state == :warn
            RGBf(0.95, 0.8, 0.25)
        else
            RGBf(0.35, 0.80, 1.0)
        end
        xnat_load_progress_color[] = col
        save_status_color[] = col
    end

    _lmw_observables[:set_xnat_progress] = _set_xnat_progress!

    xnat_r_prog = nr!()
    box_xnat_prog = Box(g[xnat_r_prog, 1:4], color = RGBf(0.08, 0.10, 0.13), strokecolor = RGBf(0.25, 0.32, 0.42), strokewidth = 1)
    lbl_xnat_prog = Label(g[xnat_r_prog, 1:4], xnat_load_progress_text, fontsize = 10, font = :bold,
        color = xnat_load_progress_color, halign = :left, padding = (6, 6, 2, 2), tellwidth = false)
    rowsize!(g, xnat_r_prog, Fixed(26)); register_fixed_row!(xnat_r_prog, 26)

    end_section!(sec_xnat)

    function _update_auth_status!(creds::Union{XnatAuth.XnatCredentials, Nothing}; offline::Bool=false)
        if creds !== nothing
            _active_xnat_creds[] = creds
            time_left_sec = creds.expires_at - time()
            if time_left_sec > 0
                hrs = Int(floor(time_left_sec / 3600))
                mins = Int(floor(mod(time_left_sec, 3600) / 60))
                uname = isempty(creds.username) ? creds.alias : creds.username
                xnat_server_status_text[] = "[OK] XNAT: $(uname) ($(hrs)h $(mins)m)"
                xnat_server_status_color[] = RGBf(0.4, 0.9, 0.4)
                btn_xnat_login.label[] = "Refresh"
            else
                xnat_server_status_text[] = "[X] XNAT: Token Expired"
                xnat_server_status_color[] = RGBf(0.9, 0.3, 0.3)
                btn_xnat_login.label[] = "Renew Token"
            end
        else
            _active_xnat_creds[] = nothing
            if offline
                xnat_server_status_text[] = "[Offline Mode]"
                xnat_server_status_color[] = RGBf(0.55, 0.65, 0.75)
                btn_xnat_login.label[] = "Connect"
            else
                xnat_server_status_text[] = "[X] XNAT: Offline (Maintenance)"
                xnat_server_status_color[] = RGBf(0.8, 0.5, 0.3)
                btn_xnat_login.label[] = "Connect"
            end
        end
    end

    function _refresh_xnat_filter_options!(proj::AbstractString)
        users_map = get(raw_subject_users_cache, String(proj), Dict{String, Vector{String}}())
        new_opts = build_xnat_filter_options(users_map)
        if xnat_filter_opts[] != new_opts
            cur_sel = menu_xnat_filter.selection[] === nothing ? "All Cases" : String(menu_xnat_filter.selection[])
            is_updating_filter_opts[] = true
            try
                xnat_filter_opts[] = new_opts
                target_sel = (cur_sel in new_opts) ? cur_sel : "All Cases"
                _set_menu_selection_string!(menu_xnat_filter, target_sel; all_opts = xnat_filter_opts)
            finally
                is_updating_filter_opts[] = false
            end
        end
    end

    function _filter_and_set_subjects!(; query::AbstractString="")
        proj = menu_xnat_proj.selection[]
        (proj === nothing || !haskey(raw_subjects_cache, proj)) && return
        all_s = raw_subjects_cache[proj]
        users_map = get(raw_subject_users_cache, proj, Dict{String, Vector{String}}())
        filt = menu_xnat_filter.selection[]
        filt_str = filt === nothing ? "All Cases" : String(filt)

        filtered = if filt_str == "All Cases"
            all_s
        else
            filter(all_s) do entry_s
                sid = _parse_subject_id(entry_s)
                subj_u = get(users_map, sid, String[])
                matches_xnat_filter(entry_s, filt_str, subj_u)
            end
        end
        
        q = strip(query)
        if !isempty(q)
            filtered = _rank_best_overlap_matches(q, filtered; limit = max(length(filtered), 50))
        end
        
        prev_sid = menu_xnat_subj.selection[] === nothing ? "" : _parse_subject_id(string(menu_xnat_subj.selection[]))
        is_filtering_patients[] = true
        try
            new_subj_list = isempty(filtered) ? ["(No matching patients)"] : filtered
            xnat_subjects[] = new_subj_list
            if !menu_xnat_subj.is_open[] && !isempty(prev_sid)
                match_idx = findfirst(s -> _parse_subject_id(s) == prev_sid, menu_xnat_subj.options[])
                if match_idx !== nothing
                    _set_menu_idx!(menu_xnat_subj, match_idx)
                end
            end
        finally
            is_filtering_patients[] = false
        end
    end

    schema_opts_obs = Dict{String, Observable{Vector{String}}}()
    schema_builtin_opts = Dict{String, Vector{String}}()

    function _sync_case_custom_options!(h5_path::String = _get_active_h5_path(), db::AbstractDict = lesion_db[])
        opts = load_custom_options(; h5_path = h5_path, persist_new_from_h5 = true)
        db_extra = _extract_custom_options_from_db(db, schema)
        if !isempty(db_extra)
            disk_cur = _read_user_disk_custom_options()
            _merge_option_lists!(opts, db_extra)
            _custom_opts_cache[] = opts
            if _merge_option_lists!(disk_cur, db_extra)
                _save_user_disk_custom_options!(disk_cur)
            end
        end
        prev_sync = is_syncing_selection[]
        is_syncing_selection[] = true
        try
            for (q_short, obs) in schema_opts_obs
                builtins = get(schema_builtin_opts, q_short, String[])
                custom_for_q = _canonical_field_options(opts, q_short, builtins)
                merged_opts = String["- select -"]
                for item in builtins
                    s = String(item)
                    !(s in merged_opts) && push!(merged_opts, s)
                end
                for item in custom_for_q
                    !(item in merged_opts) && push!(merged_opts, item)
                end
                if obs[] != merged_opts
                    cur_sel = haskey(field_widgets, q_short) && field_widgets[q_short] isa Menu ?
                        (field_widgets[q_short].selection[] === nothing ? "" : String(field_widgets[q_short].selection[])) : ""
                    obs[] = merged_opts
                    if haskey(field_widgets, q_short) && field_widgets[q_short] isa Menu && !isempty(cur_sel) && cur_sel != "- select -"
                        _set_menu_selection_string!(field_widgets[q_short], cur_sel; all_opts = obs)
                    end
                end
            end
        finally
            is_syncing_selection[] = prev_sync
        end
        return opts
    end

    local _switch_to_hdf5!
    function _switch_to_hdf5!(target_h5::String)
        !isfile(target_h5) && return
        println("[SWITCH-CASE] Switching active dataset to $target_h5"); flush(stdout)
        _set_xnat_progress!(55.0, "Reading HDF5 metadata & lesion annotations...")
        _is_switching_case[] = true
        try
            try
                _MEH_mod = parentmodule(@__MODULE__).SegmentationDisplay.MakieEventHandlers
                # Flush any pending dirty masks/anatomy/bone subsegments for the outgoing patient
                # BEFORE rebinding h5_path_ref[] to the incoming patient HDF5.
                try
                    if !isempty(_MEH_mod.dirty_mask_tps) || !isempty(_MEH_mod.dirty_anatomy_tps) || !isempty(_MEH_mod.dirty_bone_subsegs)
                        _MEH_mod.flush_all_dirty_masks!()
                    end
                catch e
                    @debug "Outgoing flush_all_dirty_masks! skipped on switch: $e"
                end
                try
                    empty!(_MEH_mod.dirty_mask_tps)
                    empty!(_MEH_mod.dirty_anatomy_tps)
                    empty!(_MEH_mod.dirty_bone_subsegs)
                catch; end
                empty!(_cached_lesion_ids)
                empty!(_MASK_IDS_CACHE)
                empty!(_organ_classification_cache)
                empty!(_lesion_suv_cache)
                empty!(_lesion_suv_metrics_cache)
                empty!(_volume_cache)
                _current_displayed_lid[] = -1
                _MEH_mod.h5_path_ref[] = target_h5
                _MEH_mod.h5_save_path_ref[] = target_h5
                _MEH_mod.patient_id[] = basename(target_h5)
                lock(_MEH_mod._tp_cache_lock) do
                    empty!(_MEH_mod.tp_data_cache)
                end
                lock(_MEH_mod._centroids_lock) do
                    empty!(_MEH_mod.lesion_centroids_cache)
                    empty!(_MEH_mod.ln_centroids_cache)
                    empty!(_MEH_mod.pet_volumes_cache)
                end
                empty!(_MEH_mod.bone_subsegments_cache)
                if isdefined(_MEH_mod, :unfiltered_lesion_masks)
                    empty!(_MEH_mod.unfiltered_lesion_masks)
                end
                empty!(_MEH_mod.tp_organ_mapping)
                _MEH_mod.global_organ_mapping[] = Dict{Int, String}()
                empty!(_MEH_mod.tp_segment_names)
                empty!(_MEH_mod.anatomy_labels_cache)
                _MEH_mod.global_ts_atlas[] = nothing
                _MEH_mod.global_ts_names[] = Dict{Int, String}()
                _MEH_mod.global_bone_atlas[] = nothing
                empty!(_MEH_mod.tp_descriptions)
                empty!(_MEH_mod.tp_english_descriptions)
                _MEH_mod.volume_z_size[] = 0
                ln_validation_db[] = Dict{String, Any}()
                _lesion_only_db_backup[] = Dict{String, Any}()
            catch; end

            new_lids = String["(none)"]
            try
                new_db = load_annotations_hdf5(target_h5)
                if isempty(new_db)
                    companion = replace(target_h5, r"\.(h5|hdf5)$"i => "_annotations.json")
                    if isfile(companion)
                        new_db = load_annotations(companion)
                    end
                end
                lesion_db[] = _migrate_db(new_db)
                try
                    _sync_case_custom_options!(target_h5, lesion_db[])
                catch e
                    @warn "Failed syncing custom options during case switch" e
                end

                all_lids_set = Set{Int}()
                for k in keys(lesion_db[])
                    if !startswith(k, "_")
                        lid = parse_lesion_id(k)
                        lid !== nothing && lid > 0 && push!(all_lids_set, lid)
                    end
                end
                tp0_names = Dict{Int, String}()
                tp0_organs = Dict{Int, String}()
                try
                    _MEH_mod = parentmodule(@__MODULE__).SegmentationDisplay.MakieEventHandlers
                    lock(_MEH_mod._hdf5_io_lock) do
                        HDF5.h5open(target_h5, "r") do h5_f
                            if haskey(h5_f, "_meta_/organ_mapping")
                                raw_om = JSON.parse(read(h5_f["_meta_/organ_mapping"]))
                                new_global_om = Dict{Int, String}()
                                if !isempty(raw_om)
                                    first_val = first(values(raw_om))
                                    if first_val isa AbstractDict
                                        sorted_tps = sort(collect(keys(raw_om)); by = k -> (parse(Int, string(k)) == 0 ? typemax(Int) : parse(Int, string(k))))
                                        for tp_str in sorted_tps
                                            tp_map = raw_om[tp_str]
                                            tp_idx = parse(Int, string(tp_str))
                                            tp_dict = Dict{Int, String}()
                                            for (lid_str, organ) in tp_map
                                                lid = tryparse(Int, string(lid_str))
                                                lid === nothing && continue
                                                org_s = string(organ)
                                                tp_dict[lid] = org_s
                                                if tp_idx == 0
                                                    tp0_organs[lid] = org_s
                                                    lid > 0 && push!(all_lids_set, lid)
                                                end
                                                if tp_idx == 0 || !haskey(new_global_om, lid) || isempty(new_global_om[lid]) || new_global_om[lid] == "Unknown"
                                                    new_global_om[lid] = org_s
                                                end
                                            end
                                            _MEH_mod.tp_organ_mapping[tp_idx] = tp_dict
                                        end
                                    else
                                        for (lid_str, organ) in raw_om
                                            lid = tryparse(Int, string(lid_str))
                                            lid === nothing && continue
                                            org_s = string(organ)
                                            tp0_organs[lid] = org_s
                                            new_global_om[lid] = org_s
                                            lid > 0 && push!(all_lids_set, lid)
                                        end
                                        _MEH_mod.tp_organ_mapping[0] = copy(tp0_organs)
                                    end
                                end
                                _MEH_mod.global_organ_mapping[] = new_global_om
                            end
                            if haskey(h5_f, "_meta_/segment_names.json")
                                raw_sn = JSON.parse(read(h5_f["_meta_/segment_names.json"]))
                                for (tp_str, sdict) in raw_sn
                                    tp_i = tryparse(Int, string(tp_str))
                                    (tp_i !== nothing && sdict isa AbstractDict) || continue
                                    tdict = get!(_MEH_mod.tp_segment_names, tp_i, Dict{Int, String}())
                                    for (sk, sv) in sdict
                                        lid = tryparse(Int, string(sk))
                                        if lid !== nothing && lid > 0
                                            sv_s = string(sv)
                                            tdict[lid] = sv_s
                                            if tp_i == 0
                                                tp0_names[lid] = sv_s
                                                push!(all_lids_set, lid)
                                            end
                                        end
                                    end
                                end
                            end
                            if haskey(h5_f, "_meta_/max_anatomy_labels.json")
                                raw_labels = JSON.parse(read(h5_f["_meta_/max_anatomy_labels.json"]))
                                _MEH_mod.global_ts_names[] = Dict{Int, String}(parse(Int, string(k)) => string(v) for (k, v) in raw_labels)
                            end
                            if haskey(h5_f, "CENTROIDS")
                                for ckey in keys(h5_f["CENTROIDS"])
                                    parts = split(ckey, "_lid")
                                    if length(parts) == 2
                                        tp_idx = tryparse(Int, replace(parts[1], "tp" => ""))
                                        lid = tryparse(Int, parts[2])
                                        if tp_idx !== nothing && lid !== nothing
                                            coords = read(h5_f["CENTROIDS/$ckey"])
                                            c = [Int(coords[1]), Int(coords[2]), Int(coords[3])]
                                            lock(_MEH_mod._centroids_lock) do
                                                _MEH_mod.lesion_centroids_cache[(tp_idx, lid)] = c
                                                if tp_idx == 0
                                                    _MEH_mod.lesion_centroids_cache[lid] = c
                                                    lid > 0 && push!(all_lids_set, lid)
                                                end
                                            end
                                        end
                                        continue
                                    end
                                    parts_ln = split(ckey, "_ln")
                                    if length(parts_ln) == 2
                                        tp_idx = tryparse(Int, replace(parts_ln[1], "tp" => ""))
                                        aid = tryparse(Int, parts_ln[2])
                                        if tp_idx !== nothing && aid !== nothing
                                            coords = read(h5_f["CENTROIDS/$ckey"])
                                            c = [Int(coords[1]), Int(coords[2]), Int(coords[3])]
                                            lock(_MEH_mod._centroids_lock) do
                                                _MEH_mod.ln_centroids_cache[(tp_idx, aid)] = c
                                                if tp_idx == 0
                                                    _MEH_mod.ln_centroids_cache[aid] = c
                                                end
                                            end
                                        end
                                    end
                                end
                            end
                        end
                    end
                catch; end

                LA_sw = try parentmodule(@__MODULE__).LesionAssociation catch; nothing end
                new_lids = String[]
                for lid in sort(collect(all_lids_set))
                    d_name = ""
                    sn = get(tp0_names, lid, "")
                    if !isempty(sn)
                        lc_sn = lowercase(strip(sn))
                        is_generic = startswith(lc_sn, "unknown_") || occursin("unknown_", lc_sn) || startswith(lc_sn, "segment") || startswith(lc_sn, "artificial_") || startswith(lc_sn, "lesion") || occursin("postprocessed", lc_sn)
                        if !is_generic
                            d_name = sn
                        end
                    end
                    if isempty(d_name) && haskey(tp0_organs, lid)
                        raw_o = tp0_organs[lid]
                        if !isempty(raw_o) && lowercase(raw_o) != "unknown"
                            d_name = LA_sw !== nothing ? (try LA_sw.lookup_anatomy(raw_o) catch; "" end) : ""
                            if isempty(d_name) || d_name == raw_o
                                d_name = replace(raw_o, "_" => " ")
                            end
                        end
                    end
                    if isempty(d_name)
                        st = get(lesion_db[], string(lid), Dict())
                        d_name = get(st, "_display_name", get(st, "BaseAnatomy", "Lesion $lid"))
                        if occursin(": ", string(d_name))
                            d_name = split(string(d_name), ": "; limit=2)[2]
                        end
                    end
                    push!(new_lids, "$lid: $d_name")
                end
                if isempty(new_lids)
                    new_lids = ["(none)"]
                end
            catch e
                @warn "Failed reloading annotations for $target_h5" e
            end

            _set_xnat_progress!(65.0, "Loading 3D volumes & GPU diffusivity...")
            obs_on_switch_case[] = target_h5
            if haskey(ui_hooks, :on_switch_case)
                ui_hooks[:on_switch_case][] = target_h5
            end

            # Apply lesion list & active lesion AFTER clearing/loading the new case's organ_mapping & firing on_switch_case
            lesion_ids[] = new_lids
            if active_lesion_id[] == new_lids[1]
                notify(active_lesion_id)
            else
                active_lesion_id[] = new_lids[1]
            end
        finally
            _is_switching_case[] = false
        end
    end

    local _run_preprocess_and_upload
    function _run_preprocess_and_upload(proj::String, subj::String, target_h5::String; force::Bool=false)
        creds = _active_xnat_creds[]
        if creds === nothing
            save_status_text[] = "Please connect to XNAT first"
            save_status_color[] = RGBf(0.9, 0.3, 0.3)
            return
        end

        xnat_subject_status_text[] = "Status: Preprocessing..."
        xnat_subject_status_color[] = RGBf(0.9, 0.7, 0.2)
        save_status_text[] = "Preprocessing $subj from XNAT..."
        save_status_color[] = RGBf(0.9, 0.7, 0.2)

        Threads.@spawn begin
            script_path = joinpath(dirname(dirname(@__DIR__)), "scripts", "xnat", "xnat_preprocess_patient.sh")
            worker_path = joinpath(dirname(dirname(@__DIR__)), "scripts", "xnat", "xnat_preproc_worker.jl")
            target_dir = dirname(target_h5)
            mkpath(target_dir)

            try
                if isfile(script_path)
                    cmd = force ? `bash $script_path --project $proj --subject $subj --overwrite` : `bash $script_path --project $proj --subject $subj`
                    run(cmd)
                elseif isfile(worker_path)
                    cmd = `julia -t 1 --project=. $worker_path full --project $proj --subject $subj --work-dir $target_dir`
                    run(cmd)
                end
            catch e
                @warn "Preprocessing execution error: $e"
            end

            # Ensure preprocessed HDF5 is present at target_h5
            if !isfile(target_h5)
                m_pat_sub = match(r"[pP]at\d+$", subj)
                short_pat_sub = m_pat_sub !== nothing ? "Pat" * match(r"\d+", m_pat_sub.match).match : subj
                candidate_paths = String[
                    joinpath("/tmp", "medeye3d_xnat_preproc", proj, subj, "$(subj)_preprocessed.h5"),
                    joinpath("/tmp", "medeye3d_xnat_preproc", proj, subj, "preprocessed_volumes.h5"),
                    joinpath(target_dir, "preprocessed_volumes.h5"),
                    joinpath("/tmp", "xnat_work", proj, subj, "preprocessed_volumes.h5"),
                    joinpath("/tmp", "xnat_work", proj, subj, "$(subj)_preprocessed.h5"),
                    ((proj == "FDM_DPI-2024-7-KRN_Lu177_PSMA_PIPELINE" || proj == "Lu177_PSMA_PIPELINE") && occursin(r"[pP]at_?6$"i, subj)) ?
                        joinpath(dirname(dirname(@__DIR__)), "data", "pat_6_files", "preprocessed_volumes.h5") : "",
                    ((proj == "FDM_DPI-2024-7-KRN_Prostata_bimodal_PIPELINE" || proj == "Prostata_bimodal_PIPELINE") && (occursin(r"[pP]at_?1$"i, subj) || subj == "psma_patient_all_tp")) ?
                        joinpath(dirname(dirname(@__DIR__)), "data", "cases", "psma_patient_all_tp", "preprocessed_volumes.h5") : "",
                    m_pat_sub !== nothing ?
                        joinpath(dirname(dirname(@__DIR__)), "data", "cases", "Prostata_bimodal", short_pat_sub, "preprocessed_volumes.h5") : ""
                ]
                for cp_path in candidate_paths
                    if !isempty(cp_path) && isfile(cp_path)
                        cp(cp_path, target_h5, force=true)
                        break
                    end
                end
            end

            if isfile(target_h5)
                # Upload to XNAT MEDEYE3D resource and update status
                try
                    println("[XNAT] Uploading preprocessed HDF5 to XNAT for $subj..."); flush(stdout)
                    XnatClient.upload_preprocessed_hdf5(creds, proj, subj, target_h5)
                    status_dict = Dict{String, Any}(
                        "project_id" => proj,
                        "subject_id" => subj,
                        "status" => "PREPROCESSED",
                        "assigned_user" => _get_current_username(),
                        "last_modified" => string(Dates.now()),
                        "software_version" => "0.5.11",
                        "summary" => Dict(
                            "preprocessed_file" => basename(target_h5),
                            "file_size_bytes" => filesize(target_h5)
                        )
                    )
                    XnatClient.save_annotations_to_xnat(creds, proj, subj, status_dict)
                catch e
                    @warn "Failed uploading to XNAT: $e"
                end

                @async begin
                    xnat_subject_status_text[] = "Status: PREPROCESSED [PRE]"
                    xnat_subject_status_color[] = RGBf(0.9, 0.9, 0.2)
                    save_status_text[] = "Preprocessed & Uploaded $subj OK"
                    save_status_color[] = RGBf(0.4, 0.9, 0.4)
                    _switch_to_hdf5!(target_h5)

                    if haskey(raw_subjects_cache, proj)
                        for (i, entry) in enumerate(raw_subjects_cache[proj])
                            if occursin(subj, entry)
                                raw_subjects_cache[proj][i] = "[PRE] $subj (PREPROCESSED)"
                                break
                            end
                        end
                        _filter_and_set_subjects!()
                    end
                end
            else
                @async begin
                    xnat_subject_status_text[] = "Status: Preproc Failed [!]"
                    xnat_subject_status_color[] = RGBf(0.9, 0.2, 0.2)
                    save_status_text[] = "Preprocessing failed for $subj"
                    save_status_color[] = RGBf(0.9, 0.2, 0.2)
                end
            end
        end
    end

    function _resolve_save_xnat_target(h5_active::AbstractString, menu_proj, menu_subj_raw)::Tuple{String, String}
        if !isempty(h5_active)
            m_path = match(r"xnat_cache[\\/]([^\\/]+)[\\/]([^\\/]+)[\\/]", h5_active)
            if m_path !== nothing
                return (String(m_path.captures[1]), String(m_path.captures[2]))
            end
        end
        p = menu_proj === nothing ? "" : String(strip(string(menu_proj)))
        s = menu_subj_raw !== nothing ? _parse_subject_id(string(menu_subj_raw)) : ""
        return (p, s)
    end

    function _do_save_to_xnat(show_status::Bool=true)
        h5_active = _get_active_h5_path()
        _MEH_mod = parentmodule(@__MODULE__).SegmentationDisplay.MakieEventHandlers
        is_ln_val = isdefined(_MEH_mod, :lymph_node_validation_mode) && _MEH_mod.lymph_node_validation_mode[]

        # Flush any in-progress / debounced widget edits on the currently displayed lesion
        # into lesion_db[] before snapshotting for persistence & XNAT upload.
        cur_lid_live = parse_lesion_id(active_lesion_id[])
        if cur_lid_live !== nothing && cur_lid_live > 0 && !_is_switching_case[] && @isdefined(_flush_lesion!)
            try
                _flush_lesion!(cur_lid_live; enqueue_async=false)
            catch e
                @debug "Pre-XNAT live lesion flush skipped: $e"
            end
        end

        db_snap = deepcopy(lesion_db[])
        viewer_obj = (@isdefined(_viewer_state_ref) && _viewer_state_ref[] !== nothing) ? _viewer_state_ref[].mainForDisplayObjects : nothing
        local_opts_snap = try
            _prepare_custom_options_for_h5(db_snap; h5_path=h5_active)
        catch
            deepcopy(_custom_opts_cache[])
        end
        local_presets_snap = try
            deepcopy(load_metadata_presets(; h5_path=h5_active))
        catch
            deepcopy(_metadata_presets_cache[])
        end

        creds = _active_xnat_creds[]
        proj, subj = _resolve_save_xnat_target(h5_active, menu_xnat_proj.selection[], menu_xnat_subj.selection[])
        has_xnat = creds !== nothing && !isempty(proj) && proj != "(None)" && !isempty(subj) && subj != "(Select Project First)"

        mod_user = _get_current_username()
        is_mod = current_has_expert_edits[] || isfile(h5_active)
        all_mod_users = String[]
        if !isempty(proj) && !isempty(subj)
            proj_u_map = get(raw_subject_users_cache, String(proj), Dict{String, Vector{String}}())
            _push_unique_user!(all_mod_users, get(proj_u_map, subj, String[]))
        end
        isfile(h5_active) && _push_unique_user!(all_mod_users, read_h5_modification_users(h5_active))
        is_mod && _push_unique_user!(all_mod_users, mod_user)
        mod_users_display = join(all_mod_users, ", ")

        status_dict = has_xnat ? Dict{String, Any}(
            "project_id" => proj,
            "subject_id" => subj,
            "status" => is_mod ? "PROCESSED" : "PREPROCESSED",
            "manually_modified" => is_mod,
            "modified_by" => is_mod ? mod_user : "",
            "modified_users" => is_mod ? all_mod_users : String[],
            "assigned_user" => mod_user,
            "last_modified" => Dates.format(Dates.now(Dates.UTC), dateformat"yyyy-mm-dd\THH:MM:SS.sss") * "Z",
            "software_version" => "0.5.11",
            "summary" => Dict(
                "num_lesions" => length(lesion_ids[]),
                "has_expert_mask_edits" => is_mod,
                "manually_modified" => is_mod,
                "modified_by" => is_mod ? mod_user : "",
                "modified_users" => is_mod ? all_mod_users : String[],
                "lymph_nodes_validated" => is_ln_val
            )
        ) : nothing

        edits_h5 = try
            LER = parentmodule(@__MODULE__).LesionEditsRecorder
            p = LER.get_edits_h5_path()
            if isempty(p) && !isempty(h5_active)
                base = replace(basename(h5_active), r"\.h5$"i => "")
                fname = base == "preprocessed_volumes" ? "lesion_edits.h5" : "$(base)_lesion_edits.h5"
                p = joinpath(dirname(h5_active), fname)
            end
            p
        catch
            ""
        end

        if has_xnat && Threads.atomic_cas!(_xnat_upload_in_progress, false, true) != false
            if show_status
                save_status_text[] = "XNAT upload already running..."
                save_status_color[] = RGBf(0.9, 0.8, 0.2)
            end
            return
        end

        if show_status
            save_status_text[] = has_xnat ? "Flushing local HDF5 & options before XNAT upload..." : "Saving HDF5..."
            save_status_color[] = ACCENT
        end

        Threads.@spawn begin
            try
                # 1. If connected to XNAT, merge remote custom options & presets first so we never drop another user's dropdown additions
                if has_xnat
                    try
                        rem_opts = XnatClient.download_custom_options_from_xnat(creds, proj, subj)
                        if !isempty(rem_opts) && _merge_option_lists!(local_opts_snap, rem_opts)
                            _custom_opts_cache[] = _normalize_custom_opts_dict(local_opts_snap)
                            _save_user_disk_custom_options!(local_opts_snap)
                        end
                    catch e
                        @debug "Pre-upload remote custom_options fetch failed: $e"
                    end
                    try
                        rem_presets = XnatClient.download_metadata_presets_from_xnat(creds, proj, subj)
                        if !isempty(rem_presets)
                            for (pk, pv) in rem_presets
                                !haskey(local_presets_snap, pk) && (local_presets_snap[pk] = pv)
                            end
                            _metadata_presets_cache[] = copy(local_presets_snap)
                        end
                    catch e
                        @debug "Pre-upload remote metadata_presets fetch failed: $e"
                    end
                end

                # 2. Flush all dirty segmentation masks, anatomy volumes, bone subsegments,
                #    LesionEditsRecorder, measurements, and cross-TP matches into h5_active
                try
                    _MEH_mod.flush_all_dirty_masks!()
                    if viewer_obj !== nothing
                        _MEH_mod.save_measurements_to_h5(_MEH_mod.current_tp_index[]; obj = viewer_obj)
                    else
                        _MEH_mod.save_measurements_to_h5()
                    end
                catch e
                    @warn "Async mask/measurement flush failed" e
                end
                if !isempty(h5_active) && isfile(h5_active)
                    try
                        LA_mod = parentmodule(@__MODULE__).LesionAssociation
                        LA_mod.save_matches_to_h5(h5_active)
                    catch e
                        @debug "Match persistence skipped/failed before XNAT upload: $e"
                    end
                    try
                        if is_ln_val
                            save_ln_validations(db_snap, h5_active; custom_opts_override=local_opts_snap, presets_override=local_presets_snap)
                        else
                            save_annotations(db_snap, save_path)
                            save_annotations_hdf5(db_snap, DEFAULT_HDF5_PATH)
                            persist_to_active_dataset_h5!(db_snap, h5_active; custom_opts_override=local_opts_snap, presets_override=local_presets_snap)
                        end
                    catch e
                        @warn "Failed persisting to active HDF5" e
                    end
                end

                if has_xnat
                    if show_status
                        @async begin
                            if _xnat_upload_in_progress[]
                                save_status_text[] = "Compacting HDF5 (lossless) before XNAT upload..."
                                save_status_color[] = ACCENT
                            end
                        end
                    end
                    for (lbl_c, p_c) in (("main", h5_active), ("edits", edits_h5))
                        (!isempty(p_c) && isfile(p_c)) || continue
                        try
                            c_res = compact_hdf5_lossless!(p_c)
                            if c_res.compacted
                                println("[SAVE-XNAT] Lossless HDF5 compaction ($lbl_c) on $(basename(p_c)): $(round(c_res.before_bytes/1048576; digits=1)) MB -> $(round(c_res.after_bytes/1048576; digits=1)) MB (reclaimed $(round((c_res.before_bytes - c_res.after_bytes)/1048576; digits=1)) MB)"); flush(stdout)
                            end
                        catch e
                            @warn "Pre-upload lossless HDF5 compaction failed for $p_c: $e"
                        end
                    end

                    _mk_prog(stage::String) = (now_b::Int64, tot_b::Int64) -> begin
                        mb_now = round(now_b / 1048576; digits=0)
                        mb_tot = max(1.0, round(tot_b / 1048576; digits=0))
                        pct = tot_b > 0 ? clamp(round(Int, 100 * now_b / tot_b), 0, 100) : 0
                        @async begin
                            if _xnat_upload_in_progress[]
                                save_status_text[] = "Uploading XNAT ($stage): $(Int(mb_now))/$(Int(mb_tot)) MB ($(pct)%)"
                                save_status_color[] = ACCENT
                            end
                        end
                    end

                    println("[SAVE-XNAT] Starting XNAT upload for $proj/$subj (edits=$(!isempty(edits_h5) && isfile(edits_h5)), main=$(isfile(h5_active)), custom_opts=$(length(local_opts_snap)) keys)"); flush(stdout)
                    ok_annot = XnatClient.save_annotations_to_xnat(creds, proj, subj, status_dict)
                    ok_opts, merged_rem_opts = try
                        XnatClient.sync_custom_options_to_xnat(creds, proj, subj, local_opts_snap)
                    catch e
                        @warn "Failed syncing custom_options.json to XNAT: $e"
                        (false, local_opts_snap)
                    end
                    if ok_opts && !isempty(merged_rem_opts)
                        try
                            _custom_opts_cache[] = _normalize_custom_opts_dict(merged_rem_opts)
                            _save_user_disk_custom_options!(merged_rem_opts)
                        catch; end
                    end
                    if !isempty(local_presets_snap)
                        try
                            XnatClient.sync_metadata_presets_to_xnat(creds, proj, subj, local_presets_snap)
                        catch; end
                    end
                    # Upload compact lesion_edits HDF5 before multi-GB main HDF5
                    ok_edits = (!isempty(edits_h5) && isfile(edits_h5)) ? XnatClient.upload_lesion_edits_hdf5(creds, proj, subj, edits_h5; progress_cb=_mk_prog("edits")) : true
                    ok_h5 = isfile(h5_active) ? XnatClient.upload_preprocessed_hdf5(creds, proj, subj, h5_active; progress_cb=_mk_prog("main")) : true

                    # If uploading a local repo HDF5 (e.g. data/cases/.../Pat23/preprocessed_volumes.h5),
                    # clear any stale xnat_cache copy so reloading from XNAT won't serve older pre-edit bytes.
                    if ok_h5 && isfile(h5_active)
                        try
                            cache_h5 = joinpath(XnatPreloader.get_local_cache_dir(proj, subj), "$(subj)_preprocessed.h5")
                            if abspath(cache_h5) != abspath(h5_active) && (ispath(cache_h5) || islink(cache_h5))
                                rm(cache_h5; force=true)
                                meta_cache = cache_h5 * ".xnat_meta.json"
                                isfile(meta_cache) && rm(meta_cache; force=true)
                            end
                        catch; end
                    end

                    println("[SAVE-XNAT] Upload finished for $proj/$subj: ok_annot=$ok_annot ok_opts=$ok_opts ok_edits=$ok_edits ok_h5=$ok_h5"); flush(stdout)
                    _xnat_upload_in_progress[] = false
                    @async begin
                        if ok_annot && ok_h5 && ok_edits
                            save_status_text[] = ok_opts ?
                                "Saved to XNAT OK $(Dates.format(Dates.now(), "HH:MM:SS"))" :
                                "Saved HDF5 to XNAT (custom options sync failed)"
                            save_status_color[] = ok_opts ? RGBf(0.4, 0.9, 0.4) : RGBf(0.95, 0.75, 0.2)
                            u_disp = isempty(mod_users_display) ? mod_user : mod_users_display
                            xnat_subject_status_text[] = is_mod ? "Status: PROCESSED [Modified by $u_disp]" : "Status: PREPROCESSED [Unmodified]"
                            xnat_subject_status_color[] = is_mod ? RGBf(0.4, 0.9, 0.4) : RGBf(0.9, 0.8, 0.2)
                            if is_mod && !isempty(proj) && !isempty(subj)
                                umap = get!(raw_subject_users_cache, String(proj), Dict{String, Vector{String}}())
                                umap[subj] = copy(all_mod_users)
                                if haskey(raw_subjects_cache, String(proj))
                                    for (idx_s, es) in enumerate(raw_subjects_cache[String(proj)])
                                        if _parse_subject_id(es) == subj
                                            raw_subjects_cache[String(proj)][idx_s] = _format_xnat_subject_entry(:PROCESSED, all_mod_users, subj)
                                            break
                                        end
                                    end
                                    _build_fts!("patient_fts", raw_subjects_cache[String(proj)])
                                    _refresh_xnat_filter_options!(String(proj))
                                    _filter_and_set_subjects!(query = tb_patient_search.displayed_string[])
                                end
                            end
                        else
                            save_status_text[] = "XNAT Upload Partial/Failed (a=$(ok_annot ? "✓" : "✗") o=$(ok_opts ? "✓" : "✗") e=$(ok_edits ? "✓" : "✗") m=$(ok_h5 ? "✓" : "✗"))"
                            save_status_color[] = RGBf(0.9, 0.2, 0.2)
                        end
                    end
                else
                    @async begin
                        save_status_text[] = "Saved Locally $(Dates.format(Dates.now(), "HH:MM:SS"))"
                        save_status_color[] = RGBf(0.4, 0.9, 0.4)
                    end
                end
            finally
                if has_xnat
                    _xnat_upload_in_progress[] = false
                    if _pending_post_upload_persist[]
                        _pending_post_upload_persist[] = false
                        try
                            h5_cur = _get_active_h5_path()
                            if !isempty(h5_cur) && isfile(h5_cur)
                                cur_db = deepcopy(lesion_db[])
                                if isdefined(_MEH_mod, :lymph_node_validation_mode) && _MEH_mod.lymph_node_validation_mode[]
                                    save_ln_validations(cur_db, h5_cur)
                                else
                                    persist_to_active_dataset_h5!(cur_db, h5_cur)
                                end
                            end
                        catch; end
                    end
                end
            end
        end
    end

    local _refresh_xnat_projects_and_subjects!
    local _fetch_and_populate_subjects!

    _is_opening_login = Ref(false)
    function _open_login_dialog()
        _is_opening_login[] && return
        if is_login_window_open()
            open_xnat_login_window()
            return
        end
        _is_opening_login[] = true
        try
            if !_login_visible[]
                _login_visible[] = true
            end
            open_xnat_login_window(;
                on_success = (creds; offline=false) -> begin
                    _login_authenticated[] = true
                    _login_visible[] = false
                    tb_u = login_tb_user_ref[]
                    tb_p = login_tb_pass_ref[]
                    filter!(x -> (tb_u === nothing || x !== tb_u) && (tb_p === nothing || x !== tb_p), _all_textboxes)
                    if !offline && creds !== nothing
                        _active_xnat_creds[] = creds
                        _current_user[] = creds.username
                        _update_auth_status!(creds; offline=false)
                        _refresh_xnat_projects_and_subjects!(creds)
                    else
                        _update_auth_status!(nothing; offline=offline)
                        cur_proj = menu_xnat_proj.selection[]
                        if cur_proj !== nothing && cur_proj != "(None)"
                            _fetch_and_populate_subjects!(String(strip(cur_proj)))
                        end
                    end
                end,
                on_close = () -> begin
                    _login_visible[] = false
                    tb_u = login_tb_user_ref[]
                    tb_p = login_tb_pass_ref[]
                    filter!(x -> (tb_u === nothing || x !== tb_u) && (tb_p === nothing || x !== tb_p), _all_textboxes)
                end
            )
            if login_tb_user_ref[] !== nothing
                _lmw_observables[:login_user] = login_tb_user_ref[]
                push!(_all_textboxes, login_tb_user_ref[])
            end
            if login_tb_pass_ref[] !== nothing
                push!(_all_textboxes, login_tb_pass_ref[])
            end
        finally
            _is_opening_login[] = false
        end
    end

    on(btn_xnat_login.clicks) do _
        println("[XNAT] Login button in sidebar clicked, opening dialog..."); flush(stdout)
        _open_login_dialog()
    end

    on(_login_visible) do vis
        if vis
            if !_is_opening_login[] && !is_login_window_open()
                _open_login_dialog()
            end
        else
            if is_login_window_open()
                close_xnat_login_window()
            end
        end
    end

    function _pull_and_merge_remote_shared_options!(creds, proj::String, subj::String; async_ui_sync::Bool=true)::Bool
        creds === nothing && return false
        opts_changed = false
        try
            rem_opts = XnatClient.download_custom_options_from_xnat(creds, proj, subj)
            if !isempty(rem_opts)
                cur_opts = load_custom_options(; persist_new_from_h5=false)
                merged_opts = deepcopy(cur_opts)
                if _merge_option_lists!(merged_opts, rem_opts)
                    _custom_opts_cache[] = _normalize_custom_opts_dict(merged_opts)
                    _save_user_disk_custom_options!(merged_opts)
                    opts_changed = true
                end
            end
        catch; end
        try
            rem_presets = XnatClient.download_metadata_presets_from_xnat(creds, proj, subj)
            if !isempty(rem_presets)
                cur_p = copy(load_metadata_presets(; h5_path=""))
                p_changed = false
                for (pk, pv) in rem_presets
                    if !haskey(cur_p, pk) && pv isa AbstractDict
                        cur_p[pk] = pv
                        p_changed = true
                    end
                end
                if p_changed
                    _metadata_presets_cache[] = cur_p
                    for p in [GLOBAL_METADATA_PRESETS_PATH, get_metadata_presets_path()]
                        try
                            mkpath(dirname(p))
                            open(p, "w") do f
                                JSON.print(f, cur_p, 4)
                            end
                        catch; end
                    end
                end
            end
        catch; end
        if opts_changed && async_ui_sync
            @async try
                _sync_case_custom_options!(_get_active_h5_path(), lesion_db[])
            catch; end
        end
        return opts_changed
    end

    _patient_load_gen = Threads.Atomic{Int}(0)

    function _load_patient_direct(proj::String, subj::String; force_xnat_download::Bool=false)
        isempty(subj) && return
        (isempty(proj) || proj == "(None)") && return
        my_load_gen = Threads.atomic_add!(_patient_load_gen, 1) + 1
        
        _set_xnat_progress!(5.0, "Preparing patient $subj ($proj)...")
        creds = _active_xnat_creds[]
        all_subjs = String[_parse_subject_id(s) for s in menu_xnat_subj.options[] if s != "(No matching patients)"]
        if creds !== nothing
            XnatPreloader.notify_patient_selected(creds, proj, subj, all_subjs)
        end
        
        target_dir = XnatPreloader.get_local_cache_dir(proj, subj)
        target_h5 = joinpath(target_dir, "$(subj)_preprocessed.h5")
        
        # 1. Local cache check (only in ~/.medeye3d/xnat_cache, skipped when force_xnat_download=true)
        # Anchor Pat<N> at end-of-string so suffixed variants (e.g. Pat23_fused, Pat23_rabczak_recovered)
        # remain completely isolated from Pat23's flat/repo paths.
        m_pat = match(r"[pP]at\d+$", subj)
        short_pat = m_pat !== nothing ? "Pat" * match(r"\d+", m_pat.match).match : subj
        flat_cache_h5 = joinpath(dirname(dirname(target_dir)), "$(proj)_$(subj)_preprocessed.h5")
        flat_short_h5 = m_pat !== nothing ? joinpath(dirname(dirname(target_dir)), "$(proj)_$(short_pat)_preprocessed.h5") : ""
        # Resolve any ground-truth preprocessed HDF5 present in local repository
        repo_h5 = ""
        if m_pat !== nothing
            if (proj == "FDM_DPI-2024-7-KRN_Lu177_PSMA_PIPELINE" || proj == "Lu177_PSMA_PIPELINE") && occursin(r"[pP]at_?6$"i, subj)
                cand = joinpath(dirname(dirname(@__DIR__)), "data", "pat_6_files", "preprocessed_volumes.h5")
                if isfile(cand); repo_h5 = cand; end
            elseif proj == "FDM_DPI-2024-7-KRN_Prostata_bimodal_PIPELINE" || proj == "Prostata_bimodal_PIPELINE" || proj == "Prostata_bimodal"
                cand = joinpath(dirname(dirname(@__DIR__)), "data", "cases", "Prostata_bimodal", short_pat, "preprocessed_volumes.h5")
                if isfile(cand)
                    repo_h5 = cand
                elseif occursin(r"[pP]at_?1$"i, subj)
                    cand2 = joinpath(dirname(dirname(@__DIR__)), "data", "cases", "psma_patient_all_tp", "preprocessed_volumes.h5")
                    if isfile(cand2); repo_h5 = cand2; end
                end
            end
        elseif subj == "psma_patient_all_tp" && (proj == "FDM_DPI-2024-7-KRN_Prostata_bimodal_PIPELINE" || proj == "Prostata_bimodal_PIPELINE" || proj == "Prostata_bimodal")
            cand2 = joinpath(dirname(dirname(@__DIR__)), "data", "cases", "psma_patient_all_tp", "preprocessed_volumes.h5")
            if isfile(cand2); repo_h5 = cand2; end
        end

        remote_is_newer = false
        dl_reason = ""
        if force_xnat_download
            for cand_h5 in filter(!isempty, (target_h5, flat_cache_h5, flat_short_h5))
                if ispath(cand_h5) || islink(cand_h5)
                    try rm(cand_h5; force=true) catch; end
                end
            end
        else
            cache_cands = filter(!isempty, String[target_h5, flat_cache_h5, flat_short_h5])
            freshest_local = _select_healthy_local_h5_candidate(repo_h5, cache_cands; allow_h5clear=true)

            if freshest_local !== nothing
                if creds !== nothing
                    remote_is_newer, dl_reason = try
                        XnatClient.is_remote_newer_than_local(creds, proj, subj, freshest_local)
                    catch e
                        @warn "[XNAT] Remote freshness check failed for $subj: $e"
                        (false, "check_error")
                    end
                    if remote_is_newer
                        println("[XNAT] Remote XNAT version differs for $subj ($dl_reason vs $(basename(freshest_local))) — downloading authoritative XNAT version..."); flush(stdout)
                    end
                end

                if !remote_is_newer
                    if !isempty(repo_h5) && freshest_local == repo_h5
                        if !isfile(target_h5) || filesize(target_h5) <= 1024 || mtime(repo_h5) > mtime(target_h5) + 2.0 || !_validate_or_repair_hdf5!(target_h5; allow_h5clear=true)
                            mkpath(target_dir)
                            tmp_seed = "$(target_h5).seed.$(getpid()).tmp"
                            try
                                cp(repo_h5, tmp_seed, force=true)
                                run(`touch -r $repo_h5 $tmp_seed`)
                                mv(tmp_seed, target_h5; force=true)
                            catch
                                try rm(tmp_seed; force=true) catch; end
                            end
                        end
                        use_h5 = _validate_or_repair_hdf5!(target_h5; allow_h5clear=true) ? target_h5 : repo_h5
                        println("[XNAT] Using local repo preprocessed HDF5 for $subj: $use_h5 ($(round(filesize(use_h5)/1048576, digits=1)) MB)"); flush(stdout)
                        xnat_subject_status_text[] = "Status: PREPROCESSED [PRE]"
                        xnat_subject_status_color[] = RGBf(0.9, 0.8, 0.2)
                        _set_xnat_progress!(50.0, "Found local repo HDF5 for $short_pat ($(round(filesize(use_h5)/1048576, digits=1)) MB)...")
                        _switch_to_hdf5!(use_h5)
                        creds !== nothing && Threads.@spawn _pull_and_merge_remote_shared_options!(creds, proj, subj; async_ui_sync=true)
                        return
                    end
                    println("[XNAT] Patient '$subj' preprocessed HDF5 found in local xnat_cache: $freshest_local"); flush(stdout)
                    xnat_subject_status_text[] = "Status: PREPROCESSED [PRE]"
                    xnat_subject_status_color[] = RGBf(0.9, 0.8, 0.2)
                    _set_xnat_progress!(50.0, "Found cached HDF5 for $short_pat ($(round(filesize(freshest_local)/1048576, digits=1)) MB)...")
                    _switch_to_hdf5!(freshest_local)
                    creds !== nothing && Threads.@spawn _pull_and_merge_remote_shared_options!(creds, proj, subj; async_ui_sync=true)
                    return
                end
            end
        end
        
        # 2. Check XNAT for preprocessed HDF5 with streaming progress bar
        if creds !== nothing
            _set_xnat_progress!(10.0, remote_is_newer ? "Downloading newer XNAT HDF5 ($dl_reason) for $subj..." : "Connecting to XNAT for $subj...")
            xnat_subject_status_text[] = "Status: Fetching [..]"
            xnat_subject_status_color[] = RGBf(0.35, 0.80, 1.0)
            last_prog_time = Ref(time())
            prog_cb = (total_b, now_b) -> begin
                t_now = time()
                if t_now - last_prog_time[] >= 0.12 || (total_b > 0 && now_b >= total_b)
                    last_prog_time[] = t_now
                    mb_now = round(now_b / 1048576.0, digits=1)
                    if total_b > 0
                        mb_tot = round(total_b / 1048576.0, digits=1)
                        dl_frac = clamp(now_b / total_b, 0.0, 1.0)
                        ui_pct = 10.0 + 40.0 * dl_frac
                        @async _set_xnat_progress!(ui_pct, "Downloading $subj: $(mb_now) / $(mb_tot) MB")
                    else
                        ui_pct = clamp(10.0 + 40.0 * min(now_b / (220.0 * 1048576.0), 0.98), 10.0, 49.0)
                        @async _set_xnat_progress!(ui_pct, "Downloading $subj: $(mb_now) MB...")
                    end
                end
            end
            dl_force = force_xnat_download || remote_is_newer
            Threads.@spawn begin
                ok = XnatClient.download_preprocessed_hdf5(creds, proj, subj, target_h5; force=dl_force, progress_cb=prog_cb)
                if _patient_load_gen[] != my_load_gen
                    println("[XNAT] Stale patient load ignored for $subj (superseded by newer selection)"); flush(stdout)
                    return
                end
                if ok && isfile(target_h5) && filesize(target_h5) > 1024
                    if remote_is_newer
                        for stale_cand in filter(!isempty, (flat_cache_h5, flat_short_h5))
                            if abspath(stale_cand) != abspath(target_h5)
                                for p in (stale_cand, XnatClient._xnat_meta_path(stale_cand))
                                    if ispath(p) || islink(p)
                                        try rm(p; force=true) catch; end
                                    end
                                end
                            end
                        end
                    end
                    try
                        base = replace(basename(target_h5), r"\.h5$"i => "")
                        edits_dest = joinpath(dirname(target_h5), base == "preprocessed_volumes" ? "lesion_edits.h5" : "$(base)_lesion_edits.h5")
                        XnatClient.download_lesion_edits_hdf5(creds, proj, subj, edits_dest; force=dl_force)
                    catch; end
                    _pull_and_merge_remote_shared_options!(creds, proj, subj; async_ui_sync=false)
                    is_valid_h5 = _validate_or_repair_hdf5!(target_h5; allow_h5clear=true)
                    _patient_load_gen[] != my_load_gen && return
                    @async begin
                        _patient_load_gen[] != my_load_gen && return
                        if !is_valid_h5
                            @warn "[XNAT] Downloaded remote HDF5 for $subj is corrupted/unreadable: $target_h5"
                            xnat_subject_status_text[] = "Status: CORRUPT REMOTE H5"
                            xnat_subject_status_color[] = RGBf(1.0, 0.35, 0.35)
                            _set_xnat_progress!(0.0, "Remote XNAT HDF5 for $subj is corrupted/unreadable!", state=:warn)
                        else
                            mb_final = round(filesize(target_h5) / 1048576.0, digits=1)
                            _set_xnat_progress!(50.0, "Downloaded $subj ($(mb_final) MB) — initializing viewer...")
                            xnat_subject_status_text[] = "Status: PREPROCESSED [PRE]"
                            xnat_subject_status_color[] = RGBf(0.9, 0.8, 0.2)
                            _switch_to_hdf5!(target_h5)
                        end
                    end
                else
                    # 3. No preprocessed HDF5 on XNAT: run preprocessing, save local copy, and upload to XNAT!
                    println("[XNAT] No preprocessed HDF5 found on XNAT for $subj. Starting preprocessing pipeline..."); flush(stdout)
                    @async begin
                        _patient_load_gen[] != my_load_gen && return
                        _set_xnat_progress!(15.0, "No .h5 on XNAT for $subj — running preprocessing...", state=:warn)
                        _run_preprocess_and_upload(proj, subj, target_h5; force=false)
                    end
                end
            end
        else
            _set_xnat_progress!(0.0, "Offline Mode: no local HDF5 found for $subj", state=:error)
        end
    end

    function _fetch_and_populate_subjects!(proj::String)
        creds = _active_xnat_creds[]
        @async begin
            subjs = String[]
            if creds !== nothing
                try
                    subjs_raw = XnatClient.list_subjects(creds, proj)
                    subjs = String[String(get(item, "label", get(item, "ID", ""))) for item in subjs_raw if !isempty(get(item, "label", get(item, "ID", "")))]
                    println("[XNAT] Fetched $(length(subjs)) subjects for project '$proj' from XNAT"); flush(stdout)
                catch e
                    @warn "Failed listing XNAT subjects: $e"
                end
            end
            if isempty(subjs)
                cache_base = XnatPreloader.get_local_cache_dir(proj, "")
                proj_cache = dirname(cache_base)
                if isdir(proj_cache)
                    subjs = sort(filter(d -> isdir(joinpath(proj_cache, d)) && !startswith(d, "."), readdir(proj_cache)))
                end
            end
            if isempty(subjs)
                subjs = occursin(r"Lu177"i, proj) ? ["pat6", "pat7", "pat8"] : ["pat1", "pat2", "pat3"]
            end
            
            # Instantaneous local cache badging first, then async remote XNAT multi-user status refresh
            formatted = String[]
            users_map = Dict{String, Vector{String}}()
            for s in subjs
                local_h5 = joinpath(XnatPreloader.get_local_cache_dir(proj, s), "$(s)_preprocessed.h5")
                if isfile(local_h5) && filesize(local_h5) > 1024
                    is_mod, _, _ = read_h5_modification_status(local_h5)
                    u_vec = read_h5_modification_users(local_h5)
                    users_map[s] = u_vec
                    st_sym = is_mod ? :PROCESSED : :PREPROCESSED
                    push!(formatted, _format_xnat_subject_entry(st_sym, is_mod ? u_vec : String[], s))
                else
                    users_map[s] = String[]
                    push!(formatted, _format_xnat_subject_entry(:RAW, String[], s))
                end
            end

            raw_subjects_cache[proj] = formatted
            raw_subject_users_cache[proj] = users_map
            _build_fts!("patient_fts", formatted)
            _refresh_xnat_filter_options!(proj)
            _filter_and_set_subjects!(query = tb_patient_search.displayed_string[])

            if creds !== nothing && !isempty(subjs)
                Threads.@spawn begin
                    try
                        remote_statuses = XnatClient.fetch_project_case_statuses(creds, proj, subjs; include_file_users=true)
                        @async begin
                            cur_proj_now = menu_xnat_proj.selection[] === nothing ? "" : String(strip(menu_xnat_proj.selection[]))
                            (cur_proj_now == proj || isempty(cur_proj_now)) || return
                            upd_formatted = String[]
                            upd_users_map = Dict{String, Vector{String}}()
                            for s in subjs
                                local_u = get(users_map, s, String[])
                                info = get(remote_statuses, s, nothing)
                                merged_u = String[]
                                _push_unique_user!(merged_u, local_u)
                                if info !== nothing
                                    _push_unique_user!(merged_u, XnatClient.extract_status_users(info.raw_dict))
                                end
                                upd_users_map[s] = merged_u
                                st_sym = if info !== nothing
                                    info.status
                                else
                                    local_h5 = joinpath(XnatPreloader.get_local_cache_dir(proj, s), "$(s)_preprocessed.h5")
                                    (isfile(local_h5) && filesize(local_h5) > 1024) ? (read_h5_modification_status(local_h5)[1] ? :PROCESSED : :PREPROCESSED) : :RAW
                                end
                                push!(upd_formatted, _format_xnat_subject_entry(st_sym, merged_u, s))
                            end
                            raw_subjects_cache[proj] = upd_formatted
                            raw_subject_users_cache[proj] = upd_users_map
                            _build_fts!("patient_fts", upd_formatted)
                            _refresh_xnat_filter_options!(proj)
                            _filter_and_set_subjects!(query = tb_patient_search.displayed_string[])
                        end
                    catch e
                        @debug "Background XNAT multi-user status refresh failed" e
                    end
                end
            end
        end
    end

    function _refresh_xnat_projects_and_subjects!(creds)
        creds === nothing && return
        @async begin
            try
                remote_projs = XnatClient.list_projects(creds)
                if !isempty(remote_projs)
                    p_list = String[]
                    for primary in ALLOWED_XNAT_PROJECTS
                        resolved_primary = XnatClient.resolve_project_id(primary)
                        if any(p -> get(p, "ID", "") == primary || get(p, "name", "") == primary || get(p, "ID", "") == resolved_primary, remote_projs)
                            push!(p_list, primary)
                        end
                    end
                    for p in remote_projs
                        pid = String(get(p, "ID", ""))
                        pname = String(get(p, "name", ""))
                        for cand in (pid, pname)
                            if !isempty(cand) && !(cand in p_list)
                                push!(p_list, cand)
                            end
                        end
                    end
                    if !isempty(p_list)
                        xnat_projects[] = p_list
                        menu_xnat_proj.options[] = p_list
                        if "FDM_DPI-2024-7-KRN_Prostata_bimodal_PIPELINE" in p_list && menu_xnat_proj.selection[] != "FDM_DPI-2024-7-KRN_Prostata_bimodal_PIPELINE"
                            _set_menu_selection_string!(menu_xnat_proj, "FDM_DPI-2024-7-KRN_Prostata_bimodal_PIPELINE"; all_opts = xnat_projects)
                        end
                    end
                end
            catch e
                @warn "Failed querying XNAT project list: $e"
            end
            
            cur_proj = menu_xnat_proj.selection[]
            if cur_proj !== nothing && cur_proj != "(None)"
                _fetch_and_populate_subjects!(String(strip(cur_proj)))
            end
        end
    end

    function _load_patient_by_query(query_str::String; force_xnat_download::Bool=false)
        q = String(strip(query_str))
        isempty(q) && return
        clean_id = _parse_subject_id(q)
        isempty(clean_id) && return
        
        proj = menu_xnat_proj.selection[]
        (proj === nothing || proj == "(None)") && return
        
        # Check if matching subject exists in options
        opts = menu_xnat_subj.options[]
        exact_match = findfirst(s -> _parse_subject_id(s) == clean_id, opts)
        if exact_match !== nothing
            if menu_xnat_subj.i_selected[] == exact_match
                _load_patient_direct(String(strip(proj)), _parse_subject_id(opts[exact_match]); force_xnat_download=force_xnat_download)
            else
                menu_xnat_subj.i_selected[] = exact_match
                if force_xnat_download
                    _load_patient_direct(String(strip(proj)), _parse_subject_id(opts[exact_match]); force_xnat_download=true)
                end
            end
            return
        end
        
        partial = findfirst(s -> occursin(lowercase(clean_id), lowercase(s)), opts)
        if partial !== nothing
            if menu_xnat_subj.i_selected[] == partial
                _load_patient_direct(String(strip(proj)), _parse_subject_id(opts[partial]); force_xnat_download=force_xnat_download)
            else
                menu_xnat_subj.i_selected[] = partial
                if force_xnat_download
                    _load_patient_direct(String(strip(proj)), _parse_subject_id(opts[partial]); force_xnat_download=true)
                end
            end
            return
        end
        
        println("[XNAT] Directly requesting patient '$clean_id' from project '$proj'..."); flush(stdout)
        _load_patient_direct(proj, clean_id; force_xnat_download=force_xnat_download)
    end

    on(btn_load_patient.clicks) do _
        q_txt = strip(tb_patient_search.displayed_string[])
        if !isempty(q_txt)
            _load_patient_by_query(String(q_txt); force_xnat_download=false)
        else
            subj_sel = menu_xnat_subj.selection[]
            proj = menu_xnat_proj.selection[]
            if subj_sel !== nothing && subj_sel != "(Select Project First)" && subj_sel != "(No matching patients)" && proj !== nothing && proj != "(None)"
                subj = _parse_subject_id(subj_sel)
                !isempty(subj) && _load_patient_direct(String(strip(proj)), subj; force_xnat_download=false)
            end
        end
    end

    _is_clearing_patient_search = Ref(false)

    on(tb_patient_search.stored_string) do q_str
        (_is_clearing_patient_search[] || q_str === nothing) && return
        _load_patient_by_query(String(q_str))
    end

    on(tb_patient_search.displayed_string) do q_text
        (_is_clearing_patient_search[] || q_text === nothing) && return
        _filter_and_set_subjects!(query = String(q_text))
    end

    on(menu_xnat_proj.selection) do proj_name
        proj_name === nothing && return
        proj = String(strip(proj_name))
        (isempty(proj) || proj == "(None)") && return
        _fetch_and_populate_subjects!(proj)
    end

    on(menu_xnat_filter.selection) do _
        is_updating_filter_opts[] && return
        _filter_and_set_subjects!(query = _safe_strip(tb_patient_search.displayed_string[]))
    end

    on(menu_xnat_subj.selection) do subj_sel
        is_filtering_patients[] && return
        subj_sel === nothing && return
        (subj_sel == "(Select Project First)" || subj_sel == "(No matching patients)") && return
        
        proj = menu_xnat_proj.selection[]
        (proj === nothing || proj == "(None)") && return
        
        subj = _parse_subject_id(subj_sel)
        isempty(subj) && return

        # Clear any stale search box filter after a patient is explicitly chosen so the full
        # list remains accessible for selecting the next patient and Fetch/Load uses the active selection.
        if !isempty(_safe_strip(tb_patient_search.displayed_string[])) || !isempty(_safe_strip(tb_patient_search.stored_string[]))
            _is_clearing_patient_search[] = true
            try
                tb_patient_search.displayed_string[] = ""
                tb_patient_search.stored_string[] = ""
                _filter_and_set_subjects!(query = "")
            finally
                _is_clearing_patient_search[] = false
            end
        end
        
        if occursin("[OK", subj_sel) || occursin("PROCESSED", subj_sel)
            m_u = match(r"\[OK:\s*([^\]]+)\]", subj_sel)
            u_str = m_u !== nothing ? strip(m_u.captures[1]) : ""
            xnat_subject_status_text[] = isempty(u_str) ? "Status: PROCESSED [Modified]" : "Status: PROCESSED [Modified by $u_str]"
            xnat_subject_status_color[] = RGBf(0.4, 0.9, 0.4)
        elseif occursin("[PRE", subj_sel) || occursin("PREPROCESSED", subj_sel)
            m_u = match(r"\[PRE:\s*([^\]]+)\]", subj_sel)
            u_str = m_u !== nothing ? strip(m_u.captures[1]) : ""
            xnat_subject_status_text[] = isempty(u_str) ? "Status: PREPROCESSED [Unmodified]" : "Status: PREPROCESSED [Uploaded by $u_str]"
            xnat_subject_status_color[] = RGBf(0.9, 0.8, 0.2)
        elseif occursin("[..", subj_sel) || occursin("IN_PROGRESS", subj_sel)
            m_u = match(r"\[\.\.:\s*([^\]]+)\]", subj_sel)
            u_str = m_u !== nothing ? strip(m_u.captures[1]) : ""
            xnat_subject_status_text[] = isempty(u_str) ? "Status: IN PROGRESS [..]" : "Status: IN PROGRESS [By $u_str]"
            xnat_subject_status_color[] = RGBf(0.4, 0.7, 1.0)
        else
            xnat_subject_status_text[] = "Status: RAW [!]"
            xnat_subject_status_color[] = RGBf(0.9, 0.3, 0.3)
        end

        # Query remote XNAT ANNOTATIONS/status.json + file uploaders asynchronously
        creds_q = _active_xnat_creds[]
        if creds_q !== nothing
            Threads.@spawn begin
                try
                    info = XnatClient.get_case_status(creds_q, proj, subj; include_file_users=true)
                    raw_d = info.raw_dict
                    rem_mod = Bool(get(raw_d, "manually_modified", info.status == :PROCESSED))
                    rem_users = XnatClient.extract_status_users(raw_d)
                    rem_user = isempty(rem_users) ? info.user : join(rem_users, ", ")
                    @async begin
                        umap = get!(raw_subject_users_cache, String(proj), Dict{String, Vector{String}}())
                        merged_u = String[]
                        _push_unique_user!(merged_u, get(umap, subj, String[]))
                        _push_unique_user!(merged_u, rem_users)
                        umap[subj] = merged_u
                        if haskey(raw_subjects_cache, String(proj))
                            new_entry = _format_xnat_subject_entry(info.status, merged_u, subj)
                            for (i_s, es) in enumerate(raw_subjects_cache[String(proj)])
                                if _parse_subject_id(es) == subj
                                    raw_subjects_cache[String(proj)][i_s] = new_entry
                                    break
                                end
                            end
                            _refresh_xnat_filter_options!(String(proj))
                        end
                        disp_u = isempty(merged_u) ? rem_user : join(merged_u, ", ")
                        if rem_mod
                            xnat_subject_status_text[] = isempty(disp_u) ? "Status: PROCESSED [Modified]" : "Status: PROCESSED [Modified by $disp_u]"
                            xnat_subject_status_color[] = RGBf(0.4, 0.9, 0.4)
                        elseif info.status == :PREPROCESSED
                            xnat_subject_status_text[] = isempty(disp_u) ? "Status: PREPROCESSED [Unmodified]" : "Status: PREPROCESSED [Uploaded by $disp_u]"
                            xnat_subject_status_color[] = RGBf(0.9, 0.8, 0.2)
                        end
                    end
                catch; end
            end
        end
        
        _load_patient_direct(proj, subj)
    end

    on(btn_xnat_save.clicks) do _
        _do_save_to_xnat(true)
    end

    function _step_xnat_subject!(delta::Int; save_before::Bool=false)
        if save_before && (_db_dirty[] || current_has_expert_edits[])
            try; _do_save_to_xnat(false); catch; end
        end
        if length(menu_xnat_subj.options[]) <= 1 && !isempty(_safe_strip(tb_patient_search.displayed_string[]))
            _is_clearing_patient_search[] = true
            try
                tb_patient_search.displayed_string[] = ""
                tb_patient_search.stored_string[] = ""
                _filter_and_set_subjects!(query = "")
            finally
                _is_clearing_patient_search[] = false
            end
        end
        opts = menu_xnat_subj.options[]
        isempty(opts) && return false
        (length(opts) == 1 && (opts[1] == "(Select Project First)" || opts[1] == "(No matching patients)")) && return false

        sel_str = menu_xnat_subj.selection[] === nothing ? "" : string(menu_xnat_subj.selection[])
        sel_sid = _parse_subject_id(sel_str)
        cur_idx = if !isempty(sel_sid)
            findfirst(o -> _parse_subject_id(o) == sel_sid, opts)
        else
            nothing
        end
        if cur_idx === nothing
            i_sel = menu_xnat_subj.i_selected[]
            if i_sel !== nothing && 1 <= i_sel <= length(opts)
                cur_idx = i_sel
            end
        end
        base_idx = cur_idx === nothing ? (delta > 0 ? 0 : length(opts) + 1) : cur_idx
        target_idx = clamp(base_idx + delta, 1, length(opts))
        (cur_idx !== nothing && target_idx == cur_idx) && return false

        target_entry = opts[target_idx]
        prev_sel = menu_xnat_subj.selection[]
        menu_xnat_subj.i_selected[] = target_idx
        if string(prev_sel) == string(target_entry)
            notify(menu_xnat_subj.selection)
        else
            menu_xnat_subj.selection[] = target_entry
        end
        return true
    end

    on(btn_xnat_next.clicks) do _
        _step_xnat_subject!(1; save_before=true)
    end

    on(btn_xnat_prev.clicks) do _
        _step_xnat_subject!(-1; save_before=false)
    end

    on(btn_xnat_preproc.clicks) do _
        proj = menu_xnat_proj.selection[]
        subj_sel = menu_xnat_subj.selection[]
        (proj === nothing || proj == "(None)" || subj_sel === nothing) && return
        subj = _parse_subject_id(subj_sel)
        isempty(subj) && return
        target_dir = XnatPreloader.get_local_cache_dir(proj, subj)
        target_h5 = joinpath(target_dir, "$(subj)_preprocessed.h5")
        _run_preprocess_and_upload(proj, subj, target_h5; force=true)
    end

    # ── Prefetch All Project handler ──
    on(btn_xnat_prefetch_all.clicks) do _
        _xnat_prefetch_running[] && return   # already running

        creds = _active_xnat_creds[]
        proj = menu_xnat_proj.selection[]
        if creds === nothing
            _set_xnat_progress!(0, "Connect to XNAT first"; state=:error)
            return
        end
        if proj === nothing || proj == "(None)"
            _set_xnat_progress!(0, "Select a project first"; state=:error)
            return
        end

        _xnat_prefetch_cancel[] = false
        _xnat_prefetch_running[] = true
        btn_xnat_prefetch_all.label[] = "Prefetching..."
        lbl_xnat_prefetch_info.text[] = "Starting..."

        Threads.@spawn begin
            try
                function _prefetch_progress(done, total, subj_id, status_msg)
                    pct = (done / max(total, 1)) * 100.0
                    tag = if status_msg == "downloaded"
                        "downloaded"
                    elseif status_msg == "cached"
                        "cached"
                    elseif status_msg == "no_hdf5"
                        "no data"
                    else
                        status_msg
                    end
                    @async begin
                        _set_xnat_progress!(pct, "$done/$total  $subj_id ($tag)"; state=:active)
                        lbl_xnat_prefetch_info.text[] = "$done/$total"
                    end
                end

                ok, skip, fail = XnatClient.prefetch_all_project_hdf5(
                    creds, proj;
                    progress_cb = _prefetch_progress,
                    cancel_ref = _xnat_prefetch_cancel
                )

                msg = "Prefetch done: $(ok) new, $(skip) cached, $(fail) no-data"
                @async begin
                    _set_xnat_progress!(100, msg; state=:ready)
                    lbl_xnat_prefetch_info.text[] = "$(ok+skip) ready"
                    btn_xnat_prefetch_all.label[] = "Prefetch All Project"
                    _xnat_prefetch_running[] = false
                end
            catch e
                @warn "[XNAT-PREFETCH] Error" exception=e
                @async begin
                    _set_xnat_progress!(0, "Prefetch error: $(sprint(showerror, e))"; state=:error)
                    btn_xnat_prefetch_all.label[] = "Prefetch All Project"
                    _xnat_prefetch_running[] = false
                end
            end
        end
    end

    on(btn_xnat_cancel_prefetch.clicks) do _
        if _xnat_prefetch_running[]
            _xnat_prefetch_cancel[] = true
            lbl_xnat_prefetch_info.text[] = "Cancelling..."
            _set_xnat_progress!(0, "Prefetch cancelled by user"; state=:warn)
        end
    end

    # Auto-detection from active HDF5 path (e.g. CLI or preloaded)
    try
        h5_act = _get_active_h5_path()
        if !isempty(h5_act)
            m_path = match(r"xnat_cache[\\/]([^\\/]+)[\\/]([^\\/]+)", h5_act)
            if m_path !== nothing
                act_proj = String(m_path.captures[1])
                act_subj = String(m_path.captures[2])
                if (act_proj in ALLOWED_XNAT_PROJECTS)
                    _set_menu_selection_string!(menu_xnat_proj, act_proj)
                end
            end
        end
    catch; end

    # Startup auto-verification of credentials
    Threads.@spawn begin
        cached = XnatAuth.load_cached_credentials()
        if cached !== nothing
            ok, creds, msg = XnatAuth.auto_verify_credentials()
            if ok && creds !== nothing
                _active_xnat_creds[] = creds
                _current_user[] = creds.username
                _login_authenticated[] = true
                @async begin
                    _update_auth_status!(creds)
                    _refresh_xnat_projects_and_subjects!(creds)
                end
                println("[XNAT] Auto-verified credentials on startup for user '$(creds.username)'"); flush(stdout)
            else
                println("[XNAT] Cached credentials expired or invalid: $msg"); flush(stdout)
                _active_xnat_creds[] = nothing
                @async begin
                    _update_auth_status!(nothing)
                    if occursin("401", msg) || occursin("expired", lowercase(msg))
                        xnat_server_status_text[] = "[X] XNAT: Token Expired"
                        xnat_server_status_color[] = RGBf(0.9, 0.3, 0.3)
                        btn_xnat_login.label[] = "Renew Token"
                    elseif occursin("502", msg) || occursin("503", msg) || occursin("Connection", msg) || occursin("timeout", lowercase(msg))
                        xnat_server_status_text[] = "[X] XNAT: Offline (Maintenance)"
                        xnat_server_status_color[] = RGBf(0.8, 0.5, 0.3)
                        btn_xnat_login.label[] = "Connect"
                    end
                    cur_proj = menu_xnat_proj.selection[]
                    if cur_proj !== nothing && cur_proj != "(None)"
                        _fetch_and_populate_subjects!(String(strip(cur_proj)))
                    end
                end
            end
        else
            @async begin
                _update_auth_status!(nothing)
                cur_proj = menu_xnat_proj.selection[]
                if cur_proj !== nothing && cur_proj != "(None)"
                    _fetch_and_populate_subjects!(String(strip(cur_proj)))
                end
            end
        end
    end

    # ── Lesion Navigation ────────────────────────────────────────────────────
    sec_nav = begin_section!("Lesion Navigation"; default_open=true)
    
    queue_r = nr!()
    filter_opts = ["All", "Unreviewed", "Accepted", "Corrected", "Rejected", "Uncertain", "New", "Resolved", "Key Images"]
    sort_opts = ["By Index", "By SUVmax", "By Volume", "By State"]
    menu_filter = Menu(g[queue_r, 1:2], options = filter_opts, default = "All", fontsize = 10); _register_menu!(menu_filter)
    menu_sort = Menu(g[queue_r, 3:4], options = sort_opts, default = "By Index", fontsize = 10); _register_menu!(menu_sort)
    rowsize!(g, queue_r, Fixed(28)); register_fixed_row!(queue_r, 28)
    
    unrev_r = nr!()
    btn_next_unreviewed = Button(g[unrev_r, 1:2], label = "Next Unreviewed (Space)", buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 10)
    btn_ln_validation = Button(g[unrev_r, 3:4], label = "LN Validation Mode: OFF", buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 10)
    rowsize!(g, unrev_r, Fixed(28)); register_fixed_row!(unrev_r, 28)
    
    nav_r = nr!()
    btn_prev = Button(g[nav_r, 1], label = "<< Prev",
        buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 10)
    les_menu = searchable_menu(g, nav_r, 2:3;
        options = @lift(isempty($lesion_ids) ? ["(none)"] : $lesion_ids),
        fts_table = "", allow_custom = false, fontsize = 10)
    btn_next = Button(g[nav_r, 4], label = "Next >>",
        buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 10)
    rowsize!(g, nav_r, Fixed(28)); register_fixed_row!(nav_r, 28)

    # Delete lesion button + confirmation row
    del_r = nr!()
    _confirm_delete_active = Observable(false)
    _confirm_delete_lid = Observable(0)
    # Visibility toggling for delete confirmation is handled via _set_widget_visible! below
    confirm_label = Label(g[del_r, 1:2], text = @lift($(_confirm_delete_active) ? "Delete lesion $($(_confirm_delete_lid))?" : ""),
        fontsize = 10, color = :red, halign = :left)
    btn_del_yes = Button(g[del_r, 3], label = "Yes, Delete",
        buttoncolor = RGBf(0.6, 0.15, 0.15), labelcolor = :white, fontsize = 9)
    btn_del_cancel = Button(g[del_r, 4], label = "Cancel",
        buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 9)
    btn_delete_lesion = Button(g[del_r, 5], label = "[x]",
        buttoncolor = RGBf(0.5, 0.15, 0.15), labelcolor = :white, fontsize = 12,
        width = 30, tellwidth = false)
    # Button/Label do NOT support `visible` as constructor kwarg — toggle via blockscene.visible
    _set_widget_visible!(confirm_label, false)
    _set_widget_visible!(btn_del_yes, false)
    _set_widget_visible!(btn_del_cancel, false)
    # btn_delete_lesion starts visible (confirm not active)
    on(_confirm_delete_active; update=true) do is_confirming
        _set_widget_visible!(confirm_label, is_confirming)
        _set_widget_visible!(btn_del_yes, is_confirming)
        _set_widget_visible!(btn_del_cancel, is_confirming)
        _set_widget_visible!(btn_delete_lesion, !is_confirming)
    end
    rowsize!(g, del_r, Fixed(26)); register_fixed_row!(del_r, 26)

    on(btn_delete_lesion.clicks) do _
        lid_str = active_lesion_id[]
        lid_str == "(none)" && return
        lid_str == "" && return
        lid = parse_lesion_id(lid_str)
        lid <= 0 && return
        _confirm_delete_lid[] = lid
        _confirm_delete_active[] = true
    end
    on(btn_del_cancel.clicks) do _
        _confirm_delete_active[] = false
    end
    on(btn_del_yes.clicks) do _
        lid = _confirm_delete_lid[]
        _confirm_delete_active[] = false
        lid <= 0 && return
        try
            put!(channel, MakieEvents.DeleteLesionEvent(lid))
        catch e
            @warn "[LMW-DELETE] Failed to send delete event: $e"
        end
    end

    # Active lesion display kept for callbacks (no visible label — shown in dropdown)
    active_lesion_display = Observable{String}("(none)")

    # Prominent Lesion & Bone Subsegments & Anatomy Layer Visibility Controls
    vis_row = nr!()
    vis_lesion_active = Ref(true)
    vis_surface_active = Ref(true)
    vis_marrow_active = Ref(true)
    vis_anatomy_active = Ref(false)
    
    btn_vis_lesion  = Button(g[vis_row, 1], label = "Lesion: ON",   buttoncolor = GRN, labelcolor = TXT, fontsize = 9)
    btn_vis_surface = Button(g[vis_row, 2], label = "Surf: ON",     buttoncolor = RGBf(0.0, 0.75, 0.75), labelcolor = TXT, fontsize = 9)
    btn_vis_marrow  = Button(g[vis_row, 3], label = "Marrow: ON",   buttoncolor = RGBf(0.75, 0.75, 0.1), labelcolor = TXT, fontsize = 9)
    btn_vis_anatomy = Button(g[vis_row, 4], label = "Anatomy: OFF", buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 9)

    vis_crosshair_active = Ref(false)
    crosshair_row = nr!()
    btn_vis_crosshair = Button(g[crosshair_row, 1:2], label = "Crosshair: OFF", buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 9)

    btn_sync_scroll = Button(g[crosshair_row, 3:4], label = "Sync: ON", buttoncolor = RGBf(0.2, 0.6, 0.3), labelcolor = TXT, fontsize = 9)
    on(btn_sync_scroll.clicks) do _
        try
            put!(channel, MakieEvents.ToggleSyncScrollEvent())
        catch; end
    end

    on(btn_vis_lesion.clicks) do _
        vis_lesion_active[] = !vis_lesion_active[]
        btn_vis_lesion.label[] = vis_lesion_active[] ? "Lesion: ON" : "Lesion: OFF"
        btn_vis_lesion.buttoncolor[] = vis_lesion_active[] ? GRN : BG_PNL
        if _MEH.PERF_LOG[]; println("BTN_VIS_LESION clicked: $(vis_lesion_active[])"); flush(stdout); end
        put!(channel, ShowMaskLayerEvent(1, vis_lesion_active[]))
    end
    
    on(btn_vis_surface.clicks) do _
        vis_surface_active[] = !vis_surface_active[]
        btn_vis_surface.label[] = vis_surface_active[] ? "Surf: ON" : "Surf: OFF"
        btn_vis_surface.buttoncolor[] = vis_surface_active[] ? RGBf(0.0, 0.75, 0.75) : BG_PNL
        if _MEH.PERF_LOG[]; println("BTN_VIS_SURFACE clicked: $(vis_surface_active[])"); flush(stdout); end
        put!(channel, ShowMaskLayerEvent(2, vis_surface_active[]))
    end
    
    on(btn_vis_marrow.clicks) do _
        vis_marrow_active[] = !vis_marrow_active[]
        btn_vis_marrow.label[] = vis_marrow_active[] ? "Marrow: ON" : "Marrow: OFF"
        btn_vis_marrow.buttoncolor[] = vis_marrow_active[] ? RGBf(0.75, 0.75, 0.1) : BG_PNL
        if _MEH.PERF_LOG[]; println("BTN_VIS_MARROW clicked: $(vis_marrow_active[])"); flush(stdout); end
        put!(channel, ShowMaskLayerEvent(3, vis_marrow_active[]))
    end

    on(btn_vis_crosshair.clicks) do _
        vis_crosshair_active[] = !vis_crosshair_active[]
        _crosshair_visible_global[] = vis_crosshair_active[]
        btn_vis_crosshair.label[] = vis_crosshair_active[] ? "Crosshair: ON" : "Crosshair: OFF"
        btn_vis_crosshair.buttoncolor[] = vis_crosshair_active[] ? RGBf(0.0, 0.8, 0.0) : BG_PNL
        put!(channel, ShowMaskLayerEvent(5, vis_crosshair_active[])) # Send a dummy layer to trigger re-render
    end

    on(btn_vis_anatomy.clicks) do _
        vis_anatomy_active[] = !vis_anatomy_active[]
        _anatomy_visible_global[] = vis_anatomy_active[]
        btn_vis_anatomy.label[] = vis_anatomy_active[] ? "Anatomy: ON" : "Anatomy: OFF"
        btn_vis_anatomy.buttoncolor[] = vis_anatomy_active[] ? RGBf(0.5, 0.0, 0.8) : BG_PNL
        if _MEH.PERF_LOG[]; println("BTN_VIS_ANATOMY clicked: $(vis_anatomy_active[])"); flush(stdout); end
        put!(channel, ShowMaskLayerEvent(4, vis_anatomy_active[]))
    end

    is_syncing_selection = Ref(false)
    _skip_sync_on_lesion_change = Ref(false)  # set by btn_new_lesion to prevent SyncLesionEvent jump

    on(les_menu.selection) do sel
        is_syncing_selection[] && return
        sel === nothing && return
        s = string(sel)
        if s != active_lesion_id[]
            is_syncing_selection[] = true
            try
                active_lesion_id[] = s
            finally
                is_syncing_selection[] = false
            end
        end
    end
    function _find_lesion_opt_index(target_str::AbstractString, opts::Vector{String})
        idx = findfirst(==(target_str), opts)
        idx !== nothing && return idx
        lid = parse_lesion_id(String(target_str))
        if lid !== nothing && lid > 0
            idx = findfirst(opt -> parse_lesion_id(opt) == lid, opts)
            idx !== nothing && return idx
        end
        cur_lid = _current_displayed_lid[]
        if cur_lid > 0
            idx = findfirst(opt -> parse_lesion_id(opt) == cur_lid, opts)
            idx !== nothing && return idx
        end
        return nothing
    end
    on(active_lesion_id) do id
        active_lesion_display[] = id
        # Sync Menu widget — set both i_selected and selection for visual update
        opts = lesion_ids[]
        isempty(opts) && return
        idx = _find_lesion_opt_index(id, opts)
        idx === nothing && return
        is_syncing_selection[] = true
        try
            les_menu.i_selected[] = idx
            les_menu.selection[] = opts[idx]
        finally
            is_syncing_selection[] = false
        end
    end
    local _step_lesion_selection!
    on(btn_prev.clicks) do _
        t = time_ns()
        _step_lesion_selection!(-1)
        if _MEH.PERF_LOG[]; println("[BENCH] Next/Prev Lesion (UI Update): $(round((time_ns()-t)/1e6, digits=1))ms"); flush(stdout); end
    end
    on(btn_next.clicks) do _
        t = time_ns()
        _step_lesion_selection!(1)
        if _MEH.PERF_LOG[]; println("[BENCH] Next/Prev Lesion (UI Update): $(round((time_ns()-t)/1e6, digits=1))ms"); flush(stdout); end
    end

    end_section!(sec_nav)

    # ── Segmentation Mini Manager (compact) ────────────────────────────────
    sec_seg = begin_section!("Segmentation & AI"; default_open=true)
    
    # Mode indicator
    mode_r = nr!()
    workflow_mode_obs = Observable("VIEW MODE")
    _lmw_observables[:workflow_mode] = workflow_mode_obs
    Label(g[mode_r, 1:4], workflow_mode_obs, halign=:center, fontsize=12, color=ACCENT, font=:bold)
    rowsize!(g, mode_r, Fixed(20)); register_fixed_row!(mode_r, 20)
    
    # Row 1: New Lesion + Paint/Erase/View
    seg_r1 = nr!()
    btn_new_lesion = Button(g[seg_r1, 1], label = "New", buttoncolor = BLU_BTN, labelcolor = TXT, fontsize = 10)
    btn_paint      = Button(g[seg_r1, 2], label = "Paint", buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 10)
    btn_erase      = Button(g[seg_r1, 3], label = "Erase", buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 10)
    btn_view_mode  = Button(g[seg_r1, 4], label = "View", buttoncolor = BLU_BTN, labelcolor = TXT, fontsize = 10)
    rowsize!(g, seg_r1, Fixed(28)); register_fixed_row!(seg_r1, 28)
    
    current_paint_mode = Observable(:view)
    
    on(btn_new_lesion.clicks) do _
        println("[LMW] btn_new_lesion clicked! Computing new_id..."); flush(stdout)
        # Flush any pending autosaves for the PREVIOUS lesion before switching
        if _is_autosaving[] == false && active_lesion_id[] != ""
            try trigger_autosave(skip_dictation=true) catch; end
        end
        
        max_id = 0
        for opt in lesion_ids[]
            cp = findfirst(':', opt)
            dash = cp === nothing ? findfirst(" - ", opt) : nothing
            ns = if cp !== nothing
                strip(opt[1:cp-1])
            elseif dash !== nothing
                strip(opt[1:first(dash)-1])
            else
                opt
            end
            p = tryparse(Int, ns)
            # Skip sweep IDs (≥ 1000) — those are synthetic match group entries
            p !== nothing && p < 1000 && (max_id = max(max_id, p))
        end
        for k in keys(lesion_db[])
            p = parse_lesion_id(k)
            p !== nothing && p < 1000 && (max_id = max(max_id, p))
        end
        # Also check actual mask for highest real segment ID
        try
            entry = lock(_MEH._tp_cache_lock) do
                get(_MEH.tp_data_cache, _MEH.current_tp_index[], nothing)
            end
            if entry !== nothing && entry.mask_i16 !== nothing
                mask_max = Int(maximum(entry.mask_i16))
                if mask_max > 0 && mask_max < 1000
                    max_id = max(max_id, mask_max)
                end
            end
        catch; end
        new_id = max_id + 1
        
        # Auto-name from anatomy atlas at the CURRENT cursor position
        display_name = "New Lesion"
        entry = nothing
        is_mri_new = false
        try
            # In MRI quad view or compare mode, resolve active MRI timepoint
            tp_idx_new = _MEH.current_tp_index[]
            if _MEH.mri_main_multimodal_mode[]
                p_hov = _MEH.current_hovered_panel[]
                if p_hov in (1, 2, 3, 4) && length(_MEH.mri_compare_tps) >= p_hov
                    tp_idx_new = _MEH.mri_compare_tps[p_hov]
                elseif !isempty(_MEH.mri_compare_tps)
                    tp_idx_new = _MEH.mri_compare_tps[1]
                end
            end
            
            is_mri_new = uppercase(get(_MEH.tp_modalities, tp_idx_new, "")) in ("T2", "MRI", "MR", "T1", "ADC", "DWI", "DCE", "DYNAMIC", "PROSTATE") || _MEH.mri_main_multimodal_mode[]
            
            # Load TP data to ensure native anatomy is cached
            tp_entry_new = if isdefined(_MEH, :get_or_load_tp_data)
                _MEH.get_or_load_tp_data(tp_idx_new)
            else
                lock(_MEH._tp_cache_lock) do
                    get(_MEH.tp_data_cache, tp_idx_new, nothing)
                end
            end
            atlas = if tp_entry_new !== nothing && tp_entry_new.anatomy !== nothing
                tp_entry_new.anatomy
            elseif !is_mri_new
                _MEH.global_ts_atlas[]   # CT atlas fallback only for non-MRI TPs
            else
                nothing  # MRI TPs must NOT use CT atlas
            end
            
            prostate_default_labels = Dict{Int,String}(
                1 => "Peripheral Zone (PZ)", 2 => "Transition Zone (TZ)", 3 => "Central Zone (CZ)",
                4 => "Anterior Fibromuscular Stroma (AFS)", 5 => "Urethra (UR)", 6 => "Periurethral Glands (PG)",
                7 => "Seminal Vesicle Left (SV_L)", 8 => "Seminal Vesicle Right (SV_R)"
            )
            ts_names = if is_mri_new
                cached_p = get(_MEH.anatomy_labels_cache, tp_idx_new, Dict{Int,String}())
                !isempty(cached_p) ? cached_p : prostate_default_labels
            else
                get(_MEH.anatomy_labels_cache, tp_idx_new, _MEH.global_ts_names[])
            end
            println("[NEW LESION] tp=$tp_idx_new (is_mri=$is_mri_new) atlas=$(atlas !== nothing ? "$(size(atlas))" : "null"), ts_names=$(ts_names !== nothing ? "$(length(ts_names)) entries" : "null")")
            if atlas !== nothing && ts_names !== nothing
                # Use the actual viewer cursor position (tracked in ReactOnMouseClickAndDrag)
                vpos = _MEH.current_viewer_position[]
                println("[NEW LESION] cursor_pos=$vpos → atlas_size=$(size(atlas))")
                cx = clamp(vpos[1], 1, size(atlas, 1))
                cy = clamp(vpos[2], 1, size(atlas, 2))
                cz = clamp(vpos[3], 1, size(atlas, 3))
                
                # Direct lookup at cursor position
                anat_val = Int(atlas[cx, cy, cz])
                println("[NEW LESION] atlas[$cx,$cy,$cz]=$anat_val")
                
                # If exact voxel is unlabeled, try expanding sphere search with tissue priority
                if anat_val <= 0
                    candidates = Dict{Int,Int}()
                    for radius in [1, 2, 4, 8, 16, 24, 32]
                        for dz in -radius:radius, dy in -radius:radius, dx in -radius:radius
                            dx*dx + dy*dy + dz*dz > radius*radius && continue
                            nx = clamp(cx + dx, 1, size(atlas, 1))
                            ny = clamp(cy + dy, 1, size(atlas, 2))
                            nz = clamp(cz + dz, 1, size(atlas, 3))
                            v = Int(atlas[nx, ny, nz])
                            if v > 0 && haskey(ts_names, v)
                                candidates[v] = get(candidates, v, 0) + 1
                            end
                        end
                        if !isempty(candidates)
                            LA = parentmodule(@__MODULE__).LesionAssociation
                            best_organ = LA.pick_best_organ(candidates, ts_names)
                            if !isempty(best_organ)
                                for (k, v) in ts_names
                                    if v == best_organ && haskey(candidates, k)
                                        anat_val = k
                                        break
                                    end
                                end
                            end
                            break
                        end
                    end
                end
                
                organ_name = ""
                if anat_val > 0
                    organ_name = get(ts_names, anat_val, "")
                elseif is_mri_new
                    organ_name = "Prostate"
                end
                
                if !isempty(organ_name)
                    _MEH.global_organ_mapping[][new_id] = organ_name
                    get!(_MEH.tp_organ_mapping, tp_idx_new, Dict{Int,String}())[new_id] = organ_name
                    @info "[NEW LESION] Mapped lesion $new_id → '$organ_name' from atlas (is_mri=$is_mri_new)"
                    entry = lookup_anatomy(organ_name)
                    if entry !== nothing
                        detailed = get(entry, "detailed", "")
                        clean_disp = replace(detailed, r"\s*\(UBERON\)" => "")
                        clean_disp = titlecase(replace(clean_disp, "_" => " "))
                        display_name = !isempty(clean_disp) ? clean_disp : organ_name
                    else
                        display_name = organ_name
                    end
                end
            end
        catch e
            @warn "Anatomy lookup for new lesion failed: $e"
        end
        
        new_name = "$(new_id): $(display_name)"
        db = copy(lesion_db[])
        new_annot = Dict{String, Any}(
            "_display_name" => new_name,
            "SegmentationOrigin" => "MANUAL"
        )
        if entry !== nothing
            new_annot["BaseAnatomy"] = get(entry, "detailed", "")
            new_annot["BaseAnatomySide"] = get(entry, "side", "")
            new_annot["LesionType"] = get(entry, "lesion_type", is_mri_new ? "Prostate" : "Organ Meta")
            new_annot["Anatomic Location"] = get(entry, "anatomic_location", is_mri_new ? "Prostate Gland" : "")
            new_annot["Anatomical Sublocation"] = get(entry, "anatomical_sublocation", "")
        elseif is_mri_new
            new_annot["BaseAnatomy"] = "prostate gland (UBERON)"
            new_annot["LesionType"] = "Prostate"
            new_annot["Anatomic Location"] = "Prostate Gland"
        end
        db[string(new_id)] = new_annot
        lesion_db[] = db
        opts = copy(lesion_ids[]); push!(opts, new_name)
        is_syncing_selection[] = true
        try
            lesion_ids[] = opts; les_menu.options[] = opts
            les_menu.selection[] = new_name; les_menu.i_selected[] = length(opts)
        finally; is_syncing_selection[] = false; end
        _skip_sync_on_lesion_change[] = true  # prevent SyncLesionEvent → no jump to center
        active_lesion_id[] = new_name
        current_paint_mode[] = :paint
        btn_paint.buttoncolor[] = GRN; btn_erase.buttoncolor[] = BG_PNL; btn_view_mode.buttoncolor[] = BG_PNL
        empty!(_MASK_IDS_CACHE)
        empty!(_cached_lesion_ids)
        empty!(_organ_classification_cache)
        # Activate painting and show the new lesion (or all lesions if in multi mode)
        if _MEH.is_single_lesion_mode[]
            put!(channel, ShowSingleLesionEvent(new_id))
        else
            put!(channel, ShowSingleLesionEvent(0))
        end
        _MEH.current_active_lesion_id[] = new_id
        put!(channel, PaintValEvent(new_id, true))
        println("[NEW LESION] Created lesion $new_id, paint mode active, val=$new_id (single_mode=$(_MEH.is_single_lesion_mode[]))")
        flush(stdout)
    end
    on(btn_paint.clicks) do _
        current_paint_mode[] = :paint
        btn_paint.buttoncolor[] = GRN; btn_erase.buttoncolor[] = BG_PNL; btn_view_mode.buttoncolor[] = BG_PNL
        empty!(_MASK_IDS_CACHE)
        empty!(_cached_lesion_ids)
        empty!(_organ_classification_cache)
        val = (p = parse_lesion_id(active_lesion_id[])) !== nothing ? p : 1
        if _MEH.is_single_lesion_mode[]
            put!(channel, ShowSingleLesionEvent(val))
        else
            put!(channel, ShowSingleLesionEvent(0))
        end
        _MEH.current_active_lesion_id[] = val
        put!(channel, PaintValEvent(val, true))
        _MEH.set_workflow_state!(_MEH.ScientificWorkflow.WF_EDIT_MASK)
    end
    on(btn_erase.clicks) do _
        current_paint_mode[] = :erase
        btn_paint.buttoncolor[] = BG_PNL; btn_erase.buttoncolor[] = RED_BTN; btn_view_mode.buttoncolor[] = BG_PNL
        empty!(_MASK_IDS_CACHE)
        empty!(_cached_lesion_ids)
        empty!(_organ_classification_cache)
        put!(channel, PaintValEvent(0, true))
        _MEH.set_workflow_state!(_MEH.ScientificWorkflow.WF_EDIT_MASK)
    end
    on(btn_view_mode.clicks) do _
        current_paint_mode[] = :view
        btn_paint.buttoncolor[] = BG_PNL; btn_erase.buttoncolor[] = BG_PNL; btn_view_mode.buttoncolor[] = BLU_BTN
        move_lesion_active[] = false
        btn_move_lesion.buttoncolor[] = BG_PNL
        _ROMCAD._heatgdt_mode_active[] = false
        _MEH._vk_heat_active[] = false
        put!(channel, MakieEvents.ViewModeEvent())
        _MEH.set_workflow_state!(_MEH.ScientificWorkflow.WF_LESION_REVIEW)
    end
    
    # Row 2: Brush slider + Move button (fixed height to prevent slider overlap)
    seg_r2 = nr!()
    Label(g[seg_r2, 1], "Brush:", halign=:right, fontsize=10, color=LBL_FG)
    slider_brush = Slider(g[seg_r2, 2:3], range = 1:20, startvalue = 1)
    on(slider_brush.value) do val; put!(channel, ChangeBrushSizeEvent(val)) end
    btn_move_lesion = Button(g[seg_r2, 4], label = "Move", buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 10)
    rowsize!(g, seg_r2, Fixed(30)); register_fixed_row!(seg_r2, 30)
    move_lesion_active = Ref(false)
    on(btn_move_lesion.clicks) do _
        move_lesion_active[] = !move_lesion_active[]
        btn_move_lesion.buttoncolor[] = move_lesion_active[] ? GRN : BG_PNL
        put!(channel, ToggleMoveLesionModeEvent(move_lesion_active[]))
    end
    
    # Row 3: Algorithm dropdown (default: Heat-GDT)
    seg_r3 = nr!()
    Label(g[seg_r3, 1], "AI:", halign=:right, fontsize=10, color=LBL_FG)
    algo_combo = Menu(g[seg_r3, 2:3], options = ["Heat-GDT", "HELPNet (AI)", "NNInteractive", "Traditional (PETTumor)"], default = "Heat-GDT", fontsize = 10); _register_menu!(algo_combo)
    btn_add_ai = Button(g[seg_r3, 4], label = "Run AI", buttoncolor = GRN, labelcolor = TXT, fontsize = 10)
    rowsize!(g, seg_r3, Fixed(30)); register_fixed_row!(seg_r3, 30)

    # Row 3_mode: Heat-GDT Operation Mode (1-Click vs Wand / Hold)
    seg_r3_mode = nr!()
    Label(g[seg_r3_mode, 1], "Mode:", halign=:right, fontsize=10, color=LBL_FG)
    init_1click = get(display_cfg, "heatgdt_one_click_mode", _MEH.heatgdt_one_click_mode[])
    _MEH.heatgdt_one_click_mode[] = init_1click
    btn_mode_1click = Button(g[seg_r3_mode, 2], label = "1-Click",
        buttoncolor = (init_1click ? GRN : BG_PNL),
        labelcolor = TXT, fontsize = 10)
    btn_mode_wand = Button(g[seg_r3_mode, 3:4], label = "Wand (Hold)",
        buttoncolor = (!init_1click ? GRN : BG_PNL),
        labelcolor = TXT, fontsize = 10)
    rowsize!(g, seg_r3_mode, Fixed(30)); register_fixed_row!(seg_r3_mode, 30)

    function update_heatgdt_mode_btn_colors!(is_1click::Bool)
        btn_mode_1click.buttoncolor[] = (is_1click ? GRN : BG_PNL)
        btn_mode_wand.buttoncolor[]   = (!is_1click ? GRN : BG_PNL)
    end

    on(btn_mode_1click.clicks) do _
        _MEH.toggle_heatgdt_one_click_mode!(true)
        update_heatgdt_mode_btn_colors!(true)
        display_cfg["heatgdt_one_click_mode"] = true
        next!(_display_cfg_save_subject, true)
    end
    on(btn_mode_wand.clicks) do _
        _MEH.toggle_heatgdt_one_click_mode!(false)
        update_heatgdt_mode_btn_colors!(false)
        display_cfg["heatgdt_one_click_mode"] = false
        next!(_display_cfg_save_subject, true)
    end

    if _MEH.heatgdt_one_click_mode isa Observable
        on(_MEH.heatgdt_one_click_mode) do is_1click
            update_heatgdt_mode_btn_colors!(is_1click)
        end
    end

    # Row 3b: Heat-GDT parameters (visible by default when Heat-GDT selected)
    seg_r3b = nr!()
    Label(g[seg_r3b, 1], "θ:", halign=:right, fontsize=10, color=LBL_FG)
    slider_heatgdt_theta = Slider(g[seg_r3b, 2], range = 0.0001:0.0001:0.01, startvalue = 0.001)
    Label(g[seg_r3b, 3], "K:", halign=:right, fontsize=10, color=LBL_FG)
    slider_heatgdt_K = Slider(g[seg_r3b, 4], range = 10:5:200, startvalue = 40)
    rowsize!(g, seg_r3b, Fixed(30)); register_fixed_row!(seg_r3b, 30)
    
    seg_r3c = nr!()
    Label(g[seg_r3c, 1], "Speed:", halign=:right, fontsize=10, color=LBL_FG)
    init_ramp_speed = clamp(Float32(get(display_cfg, "heatgdt_ramp_speed", 12.0)), 0.2f0, 25.0f0)
    _MEH.HEAT_DISPLAY_RAMP_RATE[] = init_ramp_speed
    slider_heatgdt_ramp = Slider(g[seg_r3c, 2:3], range = 0.2:0.2:25.0, startvalue = Float64(init_ramp_speed))
    lbl_ramp_val = Label(g[seg_r3c, 4], "$(round(init_ramp_speed, digits=1))x", halign=:left, fontsize=10, color=LBL_FG)
    rowsize!(g, seg_r3c, Fixed(30)); register_fixed_row!(seg_r3c, 30)

    seg_r3c_steps = nr!()
    Label(g[seg_r3c_steps, 1], "Steps/f:", halign=:right, fontsize=10, color=LBL_FG)
    init_steps_pf = clamp(Int(get(display_cfg, "heatgdt_steps_per_frame", 5)), 1, 20)
    _MEH.heatgdt_steps_per_frame[] = init_steps_pf
    slider_heatgdt_steps = Slider(g[seg_r3c_steps, 2:3], range = 1:1:20, startvalue = init_steps_pf)
    lbl_steps_val = Label(g[seg_r3c_steps, 4], "$(init_steps_pf) st", halign=:left, fontsize=10, color=LBL_FG)
    rowsize!(g, seg_r3c_steps, Fixed(30)); register_fixed_row!(seg_r3c_steps, 30)

    on(slider_heatgdt_theta.value) do val
        _MEH.heatgdt_theta[] = Float32(val)
    end
    on(slider_heatgdt_K.value) do val
        _MEH.heatgdt_K[] = Int(val)
    end
    on(slider_heatgdt_ramp.value) do val
        v = Float32(val)
        _MEH.HEAT_DISPLAY_RAMP_RATE[] = v
        lbl_ramp_val.text = "$(round(v, digits=1))x"
        display_cfg["heatgdt_ramp_speed"] = v
        next!(_display_cfg_save_subject, true)
    end
    on(slider_heatgdt_steps.value) do val
        st = clamp(round(Int, val), 1, 20)
        _MEH.heatgdt_steps_per_frame[] = st
        lbl_steps_val.text = "$(st) st"
        display_cfg["heatgdt_steps_per_frame"] = st
        next!(_display_cfg_save_subject, true)
    end

    seg_r3d = nr!()
    Label(g[seg_r3d, 1], "Size ±:", halign=:right, fontsize=10, color=LBL_FG)
    slider_heatgdt_posthoc = Slider(g[seg_r3d, 2:3], range = -10.0:0.1:6.0, startvalue = 0.0)
    btn_posthoc_reset = Button(g[seg_r3d, 4], label="Reset", buttoncolor=BG_PNL, labelcolor=TXT, fontsize=10)
    rowsize!(g, seg_r3d, Fixed(30)); register_fixed_row!(seg_r3d, 30)

    # Row 3e: Edge guidance modality toggle buttons (Both / CT / PET)
    seg_r3e = nr!()
    Label(g[seg_r3e, 1], "Edge:", halign=:right, fontsize=10, color=LBL_FG)
    init_mod = _MEH.heatgdt_edge_modality[]
    btn_edge_both = Button(g[seg_r3e, 2], label = "Both",
        buttoncolor = (init_mod === :combined ? GRN : BG_PNL),
        labelcolor = TXT, fontsize = 10)
    btn_edge_ct = Button(g[seg_r3e, 3], label = "CT",
        buttoncolor = (init_mod === :ct_only ? GRN : BG_PNL),
        labelcolor = TXT, fontsize = 10)
    btn_edge_pet = Button(g[seg_r3e, 4], label = "PET",
        buttoncolor = (init_mod === :pet_only ? GRN : BG_PNL),
        labelcolor = TXT, fontsize = 10)
    rowsize!(g, seg_r3e, Fixed(30)); register_fixed_row!(seg_r3e, 30)

    function update_edge_btn_colors!(active_mod::Symbol)
        btn_edge_both.buttoncolor[] = (active_mod === :combined ? GRN : BG_PNL)
        btn_edge_ct.buttoncolor[]   = (active_mod === :ct_only   ? GRN : BG_PNL)
        btn_edge_pet.buttoncolor[]  = (active_mod === :pet_only  ? GRN : BG_PNL)
    end

    on(btn_edge_both.clicks) do _
        _MEH.switch_heatgdt_edge_modality!(:combined)
        update_edge_btn_colors!(:combined)
    end
    on(btn_edge_ct.clicks) do _
        _MEH.switch_heatgdt_edge_modality!(:ct_only)
        update_edge_btn_colors!(:ct_only)
    end
    on(btn_edge_pet.clicks) do _
        _MEH.switch_heatgdt_edge_modality!(:pet_only)
        update_edge_btn_colors!(:pet_only)
    end

    if _MEH.heatgdt_edge_modality isa Observable
        on(_MEH.heatgdt_edge_modality) do mod
            update_edge_btn_colors!(mod)
        end
    end

    # Row 3f: Adaptive local contrast toggle & sensitivity slider
    seg_r3f = nr!()
    Label(g[seg_r3f, 1], "Adapt:", halign=:right, fontsize=10, color=LBL_FG)
    cb_adaptive = Toggle(g[seg_r3f, 2], active = true)
    Label(g[seg_r3f, 3], "Sens:", halign=:right, fontsize=10, color=LBL_FG)
    slider_sens = Slider(g[seg_r3f, 4], range = 0.5:0.1:2.0, startvalue = 1.0)
    rowsize!(g, seg_r3f, Fixed(30)); register_fixed_row!(seg_r3f, 30)

    on(cb_adaptive.active) do is_act
        _MEH.heatgdt_adaptive_contrast[] = is_act
    end
    on(slider_sens.value) do val
        _MEH.heatgdt_sensitivity[] = Float32(val)
    end

    # Row 3g: Morphological Dilation slider (0..3 voxels)
    seg_r3g = nr!()
    Label(g[seg_r3g, 1], "Dilate:", halign=:right, fontsize=10, color=LBL_FG)
    slider_dilate = Slider(g[seg_r3g, 2:3], range = 0:1:3, startvalue = _MEH.heatgdt_dilation[])
    lbl_dilate_val = Label(g[seg_r3g, 4], "$(_MEH.heatgdt_dilation[]) vox", halign=:left, fontsize=10, color=LBL_FG)
    rowsize!(g, seg_r3g, Fixed(28)); register_fixed_row!(seg_r3g, 28)

    # Row 3h: Reversible Gaussian Edge Smoothing slider (sigma 0.0..3.0)
    seg_r3h = nr!()
    Label(g[seg_r3h, 1], "Smooth:", halign=:right, fontsize=10, color=LBL_FG)
    slider_smooth = Slider(g[seg_r3h, 2:3], range = 0.0:0.25:3.0, startvalue = Float64(_MEH.heatgdt_smoothing_sigma[]))
    lbl_smooth_val = Label(g[seg_r3h, 4], "σ=$(round(_MEH.heatgdt_smoothing_sigma[], digits=2))", halign=:left, fontsize=10, color=LBL_FG)
    rowsize!(g, seg_r3h, Fixed(28)); register_fixed_row!(seg_r3h, 28)

    _syncing_dilate_slider = Ref{Bool}(false)
    on(slider_dilate.value) do val
        d_val = round(Int, val)
        lbl_dilate_val.text = (_MEH.heatgdt_auto_dilation_active[] && d_val == 2) ? "2 vox (Auto)" : "$(d_val) vox"
        if !_syncing_dilate_slider[]
            _MEH.heatgdt_auto_dilation_active[] = false
            _MEH.heatgdt_dilation[] = d_val
            lbl_dilate_val.text = "$(d_val) vox"
            @async try
                put!(channel, MakieEvents.HeatGDTDilationChangeEvent(d_val))
            catch e
                @warn "Failed to dispatch dilation change event: $e"
            end
        end
    end
    if _MEH.heatgdt_dilation isa Observable
        on(_MEH.heatgdt_dilation) do d_val
            lbl_dilate_val.text = (_MEH.heatgdt_auto_dilation_active[] && d_val == 2) ? "2 vox (Auto)" : "$(d_val) vox"
            if round(Int, slider_dilate.value[]) != d_val
                _syncing_dilate_slider[] = true
                try
                    set_close_to!(slider_dilate, d_val)
                finally
                    _syncing_dilate_slider[] = false
                end
            end
        end
    end

    _syncing_smooth_slider = Ref{Bool}(false)
    on(slider_smooth.value) do val
        s_val = Float32(val)
        lbl_smooth_val.text = "σ=$(round(s_val, digits=2))"
        if !_syncing_smooth_slider[]
            _MEH.heatgdt_smoothing_sigma[] = s_val
            @async try
                put!(channel, MakieEvents.HeatGDTSmoothingChangeEvent(s_val))
            catch e
                @warn "Failed to dispatch smoothing change event: $e"
            end
        end
    end
    if _MEH.heatgdt_smoothing_sigma isa Observable
        on(_MEH.heatgdt_smoothing_sigma) do s_val
            lbl_smooth_val.text = "σ=$(round(s_val, digits=2))"
            if abs(Float32(slider_smooth.value[]) - s_val) > 1.0f-3
                _syncing_smooth_slider[] = true
                try
                    set_close_to!(slider_smooth, Float64(s_val))
                finally
                    _syncing_smooth_slider[] = false
                end
            end
        end
    end

    seg_r3_tt = nr!()
    Label(g[seg_r3_tt, 1:4], "Edge: ⇧G Cycle, ⇧B Both, ⇧T CT, ⇧P PET | LCtrl+Scr Size, LAlt+Scr Dilate", halign=:center, fontsize=9, color=SUBTXT)
    rowsize!(g, seg_r3_tt, Fixed(15)); register_fixed_row!(seg_r3_tt, 15)

    _syncing_posthoc_slider = Ref{Bool}(false)
    on(slider_heatgdt_posthoc.value) do val
        if !_syncing_posthoc_slider[]
            _MEH.heatgdt_posthoc_size_offset[] = Float64(val)
            base_theta = _MEH.heatgdt_theta[]
            new_theta = _MEH._compute_posthoc_theta(base_theta, val)
            @async try
                put!(channel, MakieEvents.HeatGDTPosthocSizeEvent(new_theta, Float64(val)))
            catch e
                @warn "Failed to dispatch posthoc size event: $e"
            end
        end
    end
    if _MEH.heatgdt_posthoc_size_offset isa Observable
        on(_MEH.heatgdt_posthoc_size_offset) do off_val
            if abs(Float64(slider_heatgdt_posthoc.value[]) - Float64(off_val)) > 1.0e-4
                _syncing_posthoc_slider[] = true
                try
                    set_close_to!(slider_heatgdt_posthoc, Float64(off_val))
                finally
                    _syncing_posthoc_slider[] = false
                end
            end
        end
    end

    on(btn_posthoc_reset.clicks) do _
        _MEH.heatgdt_posthoc_size_offset[] = 0.0
        set_close_to!(slider_heatgdt_posthoc, 0.0)
    end

    # Show/hide Heat-GDT params based on algorithm selection with proper layout updates
    heatgdt_rows = (seg_r3_mode, seg_r3b, seg_r3c, seg_r3c_steps, seg_r3d, seg_r3e, seg_r3f, seg_r3g, seg_r3h, seg_r3_tt)
    function _set_heatgdt_rows_visible!(vis::Bool)
        g.block_updates = false
        try
            for r_idx in heatgdt_rows
                set_row_visible!(r_idx, vis)
            end
            _invalidate_row_cache!()
            try
                Makie.GridLayoutBase.update!(fig.layout)
            catch
                Makie.GridLayoutBase.update!(g)
            end
            _cache_widget_bboxes!()
        finally
            g.block_updates = true
            _apply_scroll!(_scroll_offset_px[])
        end
    end

    heatgdt_row_visible = Observable(true)
    on(algo_combo.selection) do sel
        is_hg = (sel == "Heat-GDT")
        heatgdt_row_visible[] = is_hg
        _set_heatgdt_rows_visible!(is_hg)
        _ROMCAD._heatgdt_mode_active[] = is_hg
    end

    on(btn_add_ai.clicks) do _
        @async try
            put!(channel, AddAutoPetEvent(algo_combo.selection[], channel))
        catch e
            @warn "Failed to dispatch AddAutoPetEvent: $e"
        end
    end

    # Row 4: Segmentation origin & Revert to AI button
    seg_r_rev = nr!()
    Label(g[seg_r_rev, 1:2], @lift("Origin: $(string($current_seg_origin))"), fontsize = 10, color = SUBTXT, halign = :left)
    btn_revert_ai = Button(g[seg_r_rev, 3:4], label = "Revert to AI", buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 10)
    rowsize!(g, seg_r_rev, Fixed(28)); register_fixed_row!(seg_r_rev, 28)
    
    on(btn_revert_ai.clicks) do _
        active_str = active_lesion_id[]
        lid = parse_lesion_id(active_str)
        if lid !== nothing
            put!(channel, RevertToAIEvent(lid, _MEH.current_tp_index[]))
        end
    end

    # Row 5: AI status (fixed height)
    seg_r4 = nr!()
    Label(g[seg_r4, 1:4], @lift(string($(_MEH.ai_status_text))),
        fontsize=10, color=RGBAf(0.7, 0.9, 0.7, 1.0), halign=:center)
    rowsize!(g, seg_r4, Fixed(20)); register_fixed_row!(seg_r4, 20)

    end_section!(sec_seg)

    # ── Viewport Controls ────────────────────────────────────────────────────
    sec_view = begin_section!("Viewport & Multi-Planar Layout"; default_open=false)
    
    m2_r = nr!()
    btn_m2 = Button(g[m2_r, 1], label = "[M2]", buttoncolor = RGBf(0.2, 0.4, 0.6), labelcolor = TXT, fontsize = 10)
    btn_fit = Button(g[m2_r, 2], label = "Fit (0)", buttoncolor = BLU_BTN, labelcolor = TXT, fontsize = 10)
    menu_m2_mode = Menu(g[m2_r, 3:4], options = ["Pure PET (Current TP)", "Compare Curr/Next TP", "MRI Comparison", "Flicker", "Overlay"], default = "Pure PET (Current TP)", fontsize = 10); _register_menu!(menu_m2_mode)
    rowsize!(g, m2_r, Fixed(28)); register_fixed_row!(m2_r, 28)
    on(btn_fit.clicks) do _
        put!(channel, MakieEvents.ZoomToFitEvent(0))
    end
    m2_ref_r = nr!()
    Label(g[m2_ref_r, 1:2], "Reference TP:", fontsize = 10, color = LBL_FG, halign = :left)
    menu_m2_ref = Menu(g[m2_ref_r, 3:4], options = ["Next TP", "Baseline (TP0)"], default = "Next TP", fontsize = 10); _register_menu!(menu_m2_ref)
    rowsize!(g, m2_ref_r, Fixed(28)); register_fixed_row!(m2_ref_r, 28)

    
    on(menu_m2_ref.selection) do sel
        if sel !== nothing
            sel_str = string(sel)
            if sel_str == "Next TP"
                put!(channel, SetM2ReferenceEvent(-1))
            elseif sel_str == "Baseline (TP0)"
                put!(channel, SetM2ReferenceEvent(0))
            else
                # It's "1: <label>"
                m = match(r"^(\d+):", sel_str)
                if m !== nothing
                    put!(channel, SetM2ReferenceEvent(parse(Int, m.captures[1])))
                end
            end
        end
    end
    on(btn_m2.clicks) do _
        obs_m2[] = !obs_m2[]
    end

    
    vc0_r = nr!()
    btn_ax  = Button(g[vc0_r, 1], label = "Axial",    buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 10)
    btn_cor = Button(g[vc0_r, 2], label = "Coronal",  buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 10)
    btn_sag = Button(g[vc0_r, 3], label = "Sagittal", buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 10)
    btn_cv  = Button(g[vc0_r, 4], label = "Compare",  buttoncolor = BLU_BTN, labelcolor = TXT, fontsize = 10)

    on(btn_ax.clicks) do _; put!(channel, ChangePlaneEvent(:Axial)) end
    on(btn_cor.clicks) do _; put!(channel, ChangePlaneEvent(:Coronal)) end
    on(btn_sag.clicks) do _; put!(channel, ChangePlaneEvent(:Sagittal)) end
    
    cv_active = Ref(false)
    local update_tp_dropdown_visibility!
    local sync_tp_menus_to_current!
    local load_clinical_info_for_tp! = nothing
    local apply_compare_mode_ui! = nothing
    local update_old_report_display! = nothing
    on(btn_cv.clicks) do _
        obs_set_compare_mode[] = !cv_active[]
    end
    
    on(obs_set_compare_mode) do val
        if apply_compare_mode_ui! !== nothing && cv_active[] != val
            apply_compare_mode_ui!(val)
        end
    end

    vmri_r = nr!()
    btn_mri_main = Button(g[vmri_r, 1:2], label = "MRI Multi (Main)", buttoncolor = _MEH.mri_main_multimodal_mode[] ? BLU_BTN : BG_PNL, labelcolor = TXT, fontsize = 10)
    btn_mri_comp = Button(g[vmri_r, 3:4], label = "MRI Comp (M2)",   buttoncolor = _MEH.mri_compare_mode[] ? BLU_BTN : BG_PNL, labelcolor = TXT, fontsize = 10)
    rowsize!(g, vmri_r, Fixed(28)); register_fixed_row!(vmri_r, 28)

    # ── 4-Corner Layout Display (Shows modality in each viewer quadrant) ───────
    obs_quad_hdr = Observable("⊞ Quad View: Multi-Planar + PET")
    obs_quad_tl  = Observable("↖ TL: Axial (CT / Overlay)")
    obs_quad_tr  = Observable("↗ TR: Pure PET / SPECT")
    obs_quad_bl  = Observable("↙ BL: Sagittal (CT / Overlay)")
    obs_quad_br  = Observable("↘ BR: Coronal (CT / Overlay)")

    try
        init_q = _MEH.quad_corner_info[]
        obs_quad_hdr[] = init_q.header
        obs_quad_tl[]  = init_q.tl
        obs_quad_tr[]  = init_q.tr
        obs_quad_bl[]  = init_q.bl
        obs_quad_br[]  = init_q.br
    catch; end

    on(_MEH.quad_corner_info) do q
        obs_quad_hdr[] = q.header
        obs_quad_tl[]  = q.tl
        obs_quad_tr[]  = q.tr
        obs_quad_bl[]  = q.bl
        obs_quad_br[]  = q.br
    end

    quad_info_hdr_r = nr!()
    lbl_quad_hdr = Label(g[quad_info_hdr_r, 1:4], obs_quad_hdr,
        fontsize = 9, font = :bold, color = ACCENT, halign = :left)
    rowsize!(g, quad_info_hdr_r, Fixed(16)); register_fixed_row!(quad_info_hdr_r, 16)

    quad_r1 = nr!()
    lbl_quad_tl = Label(g[quad_r1, 1:2], obs_quad_tl, fontsize = 9, color = RGBf(0.3, 0.8, 1.0), halign = :left)
    lbl_quad_tr = Label(g[quad_r1, 3:4], obs_quad_tr, fontsize = 9, color = RGBf(0.4, 0.9, 0.5), halign = :left)
    rowsize!(g, quad_r1, Fixed(16)); register_fixed_row!(quad_r1, 16)

    quad_r2 = nr!()
    lbl_quad_bl = Label(g[quad_r2, 1:2], obs_quad_bl, fontsize = 9, color = RGBf(1.0, 0.75, 0.3), halign = :left)
    lbl_quad_br = Label(g[quad_r2, 3:4], obs_quad_br, fontsize = 9, color = RGBf(0.85, 0.6, 0.95), halign = :left)
    rowsize!(g, quad_r2, Fixed(16)); register_fixed_row!(quad_r2, 16)

    on(btn_mri_main.clicks) do _
        put!(channel, MakieEvents.ToggleMRIMultimodalEvent(true))
        btn_mri_main.buttoncolor = _MEH.mri_main_multimodal_mode[] ? BLU_BTN : BG_PNL
    end
    on(btn_mri_comp.clicks) do _
        obs_toggle_mri_compare[] = obs_toggle_mri_compare[] + 1
        btn_mri_comp.buttoncolor = (_MEH.mri_compare_mode[] || menu_m2_mode.selection[] == "MRI Comparison") ? BLU_BTN : BG_PNL
    end

    vc_r = nr!()
    btn_ps = Button(g[vc_r, 1], label = "<< Slice",  buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 10)
    btn_ns = Button(g[vc_r, 2], label = "Slice >>",  buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 10)
    btn_pt = Button(g[vc_r, 3], label = "<< TP",     buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 10)
    btn_nt = Button(g[vc_r, 4], label = "TP >>",     buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 10)
    on(btn_ps.clicks) do _; put!(channel, MakieEvents.ScrollEvent(-1, 1)) end
    on(btn_ns.clicks) do _; put!(channel, MakieEvents.ScrollEvent(1, 1)) end
    on(btn_pt.clicks) do _; put!(channel, ChangeTimePointEvent(-1)) end
    on(btn_nt.clicks) do _; put!(channel, ChangeTimePointEvent(1)) end

    # ── Time Point Dropdown(s) ────────────────────────────────────────────────
    # Single TP view: 1 full-width dropdown (cols 1:4)
    # Compare Volumes view: 2 side-by-side dropdowns (Left: cols 1:2, Right: cols 3:4)
    tp_single_r = nr!()
    menu_tp_single = Menu(g[tp_single_r, 1:4], options = ["(none)"], fontsize = 10); _register_menu!(menu_tp_single)
    rowsize!(g, tp_single_r, Fixed(28)); register_fixed_row!(tp_single_r, 28)

    tp_comp_lbl_r = nr!()
    lbl_tp_left  = Label(g[tp_comp_lbl_r, 1:2], "Left (Panel 1)", fontsize = 9, color = ACCENT, halign = :center)
    lbl_tp_right = Label(g[tp_comp_lbl_r, 3:4], "Right (Panel 5)", fontsize = 9, color = ACCENT, halign = :center)
    rowsize!(g, tp_comp_lbl_r, Fixed(16)); register_fixed_row!(tp_comp_lbl_r, 16)

    tp_comp_r = nr!()
    menu_tp_left  = Menu(g[tp_comp_r, 1:2], options = ["(none)"], fontsize = 10); _register_menu!(menu_tp_left)
    menu_tp_right = Menu(g[tp_comp_r, 3:4], options = ["(none)"], fontsize = 10); _register_menu!(menu_tp_right)
    rowsize!(g, tp_comp_r, Fixed(28)); register_fixed_row!(tp_comp_r, 28)

    is_syncing_tp = Ref(false)

    function update_tp_dropdown_visibility!()
        is_comp = cv_active[]
        set_row_visible!(tp_single_r, !is_comp)
        set_row_visible!(tp_comp_lbl_r, is_comp)
        set_row_visible!(tp_comp_r, is_comp)
    end

    function sync_tp_menus_to_current!()
        is_syncing_tp[] = true
        try
            opts = menu_tp_single.options[]
            isempty(opts) && return
            
            cur_idx = _MEH.current_tp_index[]
            idx_cur = findfirst(opt -> startswith(opt, "$cur_idx:"), opts)
            if idx_cur !== nothing
                menu_tp_single.i_selected[] = idx_cur
                menu_tp_single.selection[] = opts[idx_cur]
                menu_tp_left.i_selected[] = idx_cur
                menu_tp_left.selection[] = opts[idx_cur]
            end
            
            r_idx = _MEH.compare_right_tp[]
            if r_idx < 0
                tp_indices = sort(collect(keys(_MEH.tp_labels)))
                if length(tp_indices) > 1
                    cur_pos = findfirst(==(cur_idx), tp_indices)
                    next_pos = (cur_pos !== nothing && cur_pos < length(tp_indices)) ? cur_pos + 1 : 1
                    r_idx = tp_indices[next_pos]
                else
                    r_idx = cur_idx
                end
            end
            if r_idx >= 0
                idx_r = findfirst(opt -> startswith(opt, "$r_idx:"), opts)
                if idx_r !== nothing
                    menu_tp_right.i_selected[] = idx_r
                    menu_tp_right.selection[] = opts[idx_r]
                end
            end
        finally
            is_syncing_tp[] = false
        end
    end

    local menu_map_tp_left = nothing
    local menu_map_tp_right = nothing

    function refresh_tp_dropdown_options!()
        tp_indices = sort(collect(keys(_MEH.tp_labels)))
        opts = if isempty(tp_indices)
            ["(none)"]
        else
            ["$idx: $(get(_MEH.tp_labels, idx, "TP $idx"))" for idx in tp_indices]
        end
        is_syncing_tp[] = true
        try
            menu_tp_single.options[] = opts
            menu_m2_ref.options[] = vcat(["Next TP", "Baseline (TP0)"], opts)
            menu_tp_left.options[] = opts
            menu_tp_right.options[] = opts
            if menu_map_tp_left !== nothing
                menu_map_tp_left.options[] = vcat(["(current)"], opts)
            end
            if menu_map_tp_right !== nothing
                menu_map_tp_right.options[] = vcat(["(compare)"], opts)
            end
        finally
            is_syncing_tp[] = false
        end
        sync_tp_menus_to_current!()
    end

    on(menu_tp_single.selection) do sel
        is_syncing_tp[] && return
        sel === nothing && return
        s = string(sel)
        s == "(none)" && return
        try
            tp_idx = parse(Int, split(s, ':')[1])
            if tp_idx != _MEH.current_tp_index[]
                put!(channel, SetTimePointEvent(tp_idx, 0))
            end
        catch e
            @warn "Failed to parse TP index from '$s': $e"
        end
    end

    on(menu_tp_left.selection) do sel
        is_syncing_tp[] && return
        sel === nothing && return
        s = string(sel)
        s == "(none)" && return
        try
            tp_idx = parse(Int, split(s, ':')[1])
            if tp_idx != _MEH.current_tp_index[]
                put!(channel, SetTimePointEvent(tp_idx, 1))
            end
        catch e
            @warn "Failed to parse Left TP index from '$s': $e"
        end
    end

    on(menu_tp_right.selection) do sel
        is_syncing_tp[] && return
        sel === nothing && return
        s = string(sel)
        s == "(none)" && return
        try
            tp_idx = parse(Int, split(s, ':')[1])
            if !cv_active[]
                obs_set_compare_mode[] = true
            end
            if tp_idx != _MEH.compare_right_tp[]
                put!(channel, SetTimePointEvent(tp_idx, 5))
            end
        catch e
            @warn "Failed to parse Right TP index from '$s': $e"
        end
    end

    # TP label removed — modality/timepoint info is in the viewer title bar
    tp_status = Observable{String}("")  # kept for internal use
    function update_tp_label()
        idx = _MEH.current_tp_index[]
        label = get(_MEH.tp_labels, idx, "TP $idx")
        if cv_active[]
            right_idx = _MEH.compare_right_tp[]
            right_label = get(_MEH.tp_labels, right_idx, "TP $right_idx")
            put!(channel, SetWindowTitleEvent("MedEye3d - Compare: L [$label]  |  R [$right_label]"))
        else
            put!(channel, SetWindowTitleEvent("MedEye3d - Viewing: $label"))
        end
    end
    update_semantic_filter_ui_ref = Ref{Function}(() -> nothing)
    on(_MEH.tp_switched) do _
        if cv_active[] != _MEH.compare_mode[]
            # Route through apply_compare_mode_ui! to properly show/hide sections
            # (including auto-opening Map Lesions when compare mode activates)
            if apply_compare_mode_ui! !== nothing
                apply_compare_mode_ui!(_MEH.compare_mode[])
            else
                # Fallback: shallow sync if apply_compare_mode_ui! not yet assigned
                cv_active[] = _MEH.compare_mode[]
                btn_cv.buttoncolor[] = cv_active[] ? GRN : BLU_BTN
                update_tp_dropdown_visibility!()
            end
        end
        update_tp_label()
        
        # Sync TP dropdown menus directly (ui_queue was never drained)
        try
            tp_indices = sort(collect(keys(_MEH.tp_labels)))
            expected_count = max(1, length(tp_indices))
            if length(menu_tp_single.options[]) != expected_count
                refresh_tp_dropdown_options!()
            else
                sync_tp_menus_to_current!()
            end
            if cv_active[] || (sec_map_lesions !== nothing && sec_map_lesions[1][])
                _build_match_display!()
            end
            refresh_lesion_dropdown_for_tp!(_MEH.current_tp_index[])
            if load_clinical_info_for_tp! !== nothing
                load_clinical_info_for_tp!(_MEH.current_tp_index[])
            end
            if update_old_report_display! !== nothing
                update_old_report_display!()
            end
            try
                update_semantic_filter_ui_ref[]()
            catch; end
        catch e
            @warn "[tp_switched] Error syncing UI: $e"
        end
        # Force Makie redraw (safe — tp_switched fires from consumer thread)
        if haskey(_lmw_observables, :redraw_trigger)
            _lmw_observables[:redraw_trigger][] = _lmw_observables[:redraw_trigger][] + 1
        end
    end

    function refresh_lesion_dropdown_for_tp!(tp::Int)
        is_ln_mode = isdefined(_MEH, :lymph_node_validation_mode) && _MEH.lymph_node_validation_mode[]
        seg_names = get(_MEH.tp_segment_names, tp, Dict{Int, String}())
        
        # 1. Determine lesion or lymph-node-area integer IDs present at this time point
        l_ints = Int[]
        if is_ln_mode
            ln_set = _MEH.get_lymph_node_label_ids(tp)
            anat_ref = lock(_MEH._tp_cache_lock) do
                if haskey(_MEH.tp_data_cache, tp)
                    e = _MEH.tp_data_cache[tp]
                    e.anat_i16 !== nothing ? e.anat_i16 : e.anatomy
                else
                    nothing
                end
            end
            if anat_ref === nothing && _MEH.global_ts_atlas[] !== nothing
                anat_ref = _MEH.global_ts_atlas[]
            end
            if anat_ref !== nothing
                if isempty(_MEH.ln_centroids_cache)
                    try _MEH.precompute_anatomy_ln_centroids!(anat_ref, tp, _MEH.get_node_name_for_tp(tp)) catch; end
                end
                l_ints = get!(_cached_lesion_ids, tp) do
                    present = filter(x -> x > 0 && (Int(x) in ln_set), sort(unique(Int.(anat_ref))))
                    isempty(present) ? sort(collect(ln_set)) : present
                end
            else
                l_ints = sort(collect(ln_set))
            end
            # Ensure any previously validated/edited LN IDs in lesion_db are also included
            for k in keys(lesion_db[])
                if !startswith(string(k), "_")
                    aid = parse_lesion_id(string(k))
                    if aid !== nothing && (aid in ln_set) && !(aid in l_ints)
                        push!(l_ints, aid)
                    end
                end
            end
            sort!(l_ints)
        else
            unfilt_ref = isdefined(_MEH, :unfiltered_lesion_masks) ? lock(_MEH._tp_cache_lock) do
                get(_MEH.unfiltered_lesion_masks, tp, nothing)
            end : nothing
            mask_ref = lock(_MEH._tp_cache_lock) do
                haskey(_MEH.tp_data_cache, tp) ? _MEH.tp_data_cache[tp].mask : nothing
            end
            if unfilt_ref !== nothing
                l_ints = filter(x -> x > 0, sort(unique(unfilt_ref)))
                if mask_ref !== nothing
                    for x in unique(mask_ref)
                        x > 0 && !(Int(x) in l_ints) && push!(l_ints, Int(x))
                    end
                    sort!(l_ints)
                end
            elseif mask_ref !== nothing
                l_ints = get!(_cached_lesion_ids, tp) do
                    filter(x -> x > 0, sort(unique(mask_ref)))
                end
            elseif haskey(_MEH.lesion_centroids_cache, tp)
                l_ints = sort([k[2] for k in keys(_MEH.lesion_centroids_cache) if k isa Tuple && k[1] == tp])
            end
            if isempty(l_ints) && !isempty(seg_names)
                l_ints = sort(collect(keys(seg_names)))
            end
        end
        
        # --- Apply filter & sort ---
        filter_val = menu_filter.selection[] === nothing ? "All" : String(menu_filter.selection[])
        sort_val = menu_sort.selection[] === nothing ? "By Index" : String(menu_sort.selection[])
        sem_active = !is_ln_mode && isdefined(_MEH, :semantic_filter_active) && _MEH.semantic_filter_active[]
        
        filtered_l_ints = Int[]
        db = lesion_db[]
        for sid in l_ints
            s_id_str = string(sid)
            data = get(db, s_id_str, Dict{String, Any}())
            obs = get(data, "ObservationState", "UNREVIEWED")
            is_ki = get(data, "KeyImage", "false") == "true"
            
            keep = true
            if filter_val == "Key Images"
                keep = is_ki
            elseif filter_val == "Unreviewed"
                keep = obs == "UNREVIEWED"
            elseif filter_val == "Accepted"
                keep = obs == "ACCEPTED"
            elseif filter_val == "Corrected"
                keep = obs == "CORRECTED"
            elseif filter_val == "Rejected"
                keep = obs == "REJECTED"
            elseif filter_val == "Uncertain"
                keep = obs == "UNCERTAIN"
            elseif filter_val == "New"
                keep = obs == "NEW"
            elseif filter_val == "Resolved"
                keep = obs == "RESOLVED"
            end
            if keep && sem_active
                keep = _MEH.is_semantic_lesion_allowed(tp, sid; organ_hint=get(data, "BaseAnatomy", ""))
            end
            if keep
                push!(filtered_l_ints, sid)
            end
        end
        
        if sort_val == "By SUVmax"
            sort!(filtered_l_ints, by = sid -> tryparse(Float64, get(get(db, string(sid), Dict()), "SUV max", "0.0")) === nothing ? 0.0 : tryparse(Float64, get(get(db, string(sid), Dict()), "SUV max", "0.0")), rev=true)
        elseif sort_val == "By Volume"
            sort!(filtered_l_ints, by = sid -> tryparse(Float64, get(get(db, string(sid), Dict()), "Volume (mL)", "0.0")) === nothing ? 0.0 : tryparse(Float64, get(get(db, string(sid), Dict()), "Volume (mL)", "0.0")), rev=true)
        elseif sort_val == "By State"
            state_order = Dict("UNREVIEWED" => 1, "UNCERTAIN" => 2, "NEW" => 3, "CORRECTED" => 4, "ACCEPTED" => 5, "REJECTED" => 6, "RESOLVED" => 7)
            sort!(filtered_l_ints, by = sid -> get(state_order, get(get(db, string(sid), Dict()), "ObservationState", "UNREVIEWED"), 99))
        else
            sort!(filtered_l_ints)
        end
        
        new_list = if isempty(filtered_l_ints)
            ["(none)"]
        else
            map(filtered_l_ints) do sid
                if is_ln_mode
                    ts_map = get(_MEH.anatomy_labels_cache, tp, _MEH.global_ts_names[])
                    if isempty(ts_map)
                        ts_map = _MEH.global_ts_names[]
                    end
                    raw_ln = get(ts_map, sid, "LN_$sid")
                    d_name = try LA.format_clinical_station_name(raw_ln) catch; replace(raw_ln, "_" => " ") end
                    if isempty(d_name)
                        d_name = "LN Area $sid"
                    end
                    return "$sid: $d_name"
                end
                d_name = ""
                is_mri_tp_cur = uppercase(get(_MEH.tp_modalities, tp, "")) in ("T2", "MRI", "MR", "T1", "ADC", "DWI", "DCE", "DYNAMIC", "PROSTATE")
                lid_data_tp = get(db, string(sid), Dict{String,Any}())
                if !is_mri_tp_cur && get(lid_data_tp, "_user_edited_anatomy", false) in (true, "true", 1, "1")
                    saved_ua = strip(string(get(lid_data_tp, "BaseAnatomy", "")))
                    if !isempty(saved_ua) && !(lowercase(saved_ua) in ("unknown", "(select)", "(none)"))
                        _, d_name, _ = _format_lesion_display_name(sid, saved_ua, get(lid_data_tp, "BaseAnatomySide", ""))
                    end
                end
                
                # 1. Try seg_names, but skip generic placeholders
                if isempty(d_name) && haskey(seg_names, sid) && !isempty(seg_names[sid])
                    sn = seg_names[sid]
                    lc_sn = lowercase(strip(sn))
                    if !startswith(lc_sn, "unknown_") && !occursin("unknown_", lc_sn) && !startswith(lc_sn, "segment") && !startswith(lc_sn, "artificial_") && !occursin("postprocessed", lc_sn)
                        d_name = sn
                    end
                end
                
                # 2. Try per-TP organ mapping (from preprocessing)
                if isempty(d_name)
                    tp_organs = get(_MEH.tp_organ_mapping, tp, Dict{Int,String}())
                    if haskey(tp_organs, sid)
                        raw = tp_organs[sid]
                        centroid = get(_MEH.lesion_centroids_cache, (tp, sid), get(_MEH.lesion_centroids_cache, sid, nothing))
                        cz = centroid !== nothing ? centroid[3] : 0
                        raw, _ = LA.sanitize_anatomy_by_z(raw, "", cz, _MEH.volume_z_size[])
                        if !isempty(raw)
                            d_name = try LA.lookup_anatomy(raw) catch; "" end
                            if isempty(d_name) || d_name == raw
                                d_name = replace(raw, "_" => " ")
                            end
                        end
                    end
                end
                
                # 3. Try global_organ_mapping (legacy baseline fallback)
                if isempty(d_name) && haskey(_MEH.global_organ_mapping[], sid)
                    raw = _MEH.global_organ_mapping[][sid]
                    centroid = get(_MEH.lesion_centroids_cache, (tp, sid), get(_MEH.lesion_centroids_cache, sid, nothing))
                    cz = centroid !== nothing ? centroid[3] : 0
                    raw, _ = LA.sanitize_anatomy_by_z(raw, "", cz, _MEH.volume_z_size[])
                    if !isempty(raw)
                        d_name = try LA.lookup_anatomy(raw) catch; replace(raw, "_" => " ") end
                    end
                end
                
                # 4. Try user-saved BaseAnatomy from lesion_db
                if isempty(d_name)
                    lid_data = get(db, string(sid), Dict{String,Any}())
                    saved_anat = get(lid_data, "BaseAnatomy", "")
                    centroid = get(_MEH.lesion_centroids_cache, (tp, sid), get(_MEH.lesion_centroids_cache, sid, nothing))
                    cz = centroid !== nothing ? centroid[3] : 0
                    _, saved_anat = LA.sanitize_anatomy_by_z("", saved_anat, cz, _MEH.volume_z_size[])
                    if !isempty(saved_anat) && saved_anat != "Unknown" && saved_anat != "(select)"
                        d_name = replace(saved_anat, r"\s*\(UBERON\)" => "")
                    end
                end
                
                # 5. For NEW manual lesions: classify on-the-fly using atlas  
                if isempty(d_name)
                    d_name = try get_cached_organ_name(sid, tp) catch; "" end
                end
                
                # 6. Ultimate fallback
                if isempty(d_name)
                    d_name = "Lesion $sid"
                end
                
                "$sid: $d_name"
            end
        end
        
        is_syncing_selection[] = true
        try
            lesion_ids[] = new_list
            les_menu.options[] = new_list
            
            cur_active = active_lesion_id[]
            if cur_active in new_list
                les_menu.selection[] = cur_active
                les_menu.i_selected[] = findfirst(==(cur_active), new_list)
            elseif !isempty(new_list) && new_list[1] != "(none)"
                active_lesion_id[] = new_list[1]
                les_menu.selection[] = new_list[1]
                les_menu.i_selected[] = 1
            else
                active_lesion_id[] = "(none)"
                les_menu.selection[] = "(none)"
                les_menu.i_selected[] = 1
            end
        finally
            is_syncing_selection[] = false
        end
        precompute_metrics_for_tp!(tp)
    end
    obs_refresh_dropdown_tp = Observable(-1)
    on(obs_refresh_dropdown_tp) do target_tp
        target_tp >= 0 && refresh_lesion_dropdown_for_tp!(target_tp)
    end
    _lmw_observables[:refresh_dropdown_tp] = obs_refresh_dropdown_tp
    update_tp_label()
    update_tp_dropdown_visibility!()
    refresh_tp_dropdown_options!()

    on(menu_filter.selection) do _
        if _MEH !== nothing
            refresh_lesion_dropdown_for_tp!(_MEH.current_tp_index[])
        end
    end
    
    on(menu_sort.selection) do _
        if _MEH !== nothing
            refresh_lesion_dropdown_for_tp!(_MEH.current_tp_index[])
        end
    end
    
    on(btn_next_unreviewed.clicks) do _
        if _MEH !== nothing
            opts = les_menu.options[]
            db = lesion_db[]
            found = false
            cur_sel = les_menu.selection[]
            start_idx = 1
            if cur_sel !== nothing
                idx = findfirst(==(cur_sel), opts)
                if idx !== nothing
                    start_idx = idx + 1
                end
            end
            for i in start_idx:length(opts)
                opt = opts[i]
                opt == "(none)" && continue
                sid = parse_lesion_id(opt)
                if sid !== nothing
                    obs = get(get(db, string(sid), Dict()), "ObservationState", "UNREVIEWED")
                    if obs == "UNREVIEWED"
                        active_lesion_id[] = opt
                        les_menu.selection[] = opt
                        found = true
                        break
                    end
                end
            end
            if !found
                # Wrap around
                for i in 1:min(start_idx-1, length(opts))
                    opt = opts[i]
                    opt == "(none)" && continue
                    sid = parse_lesion_id(opt)
                    if sid !== nothing
                        obs = get(get(db, string(sid), Dict()), "ObservationState", "UNREVIEWED")
                        if obs == "UNREVIEWED"
                            active_lesion_id[] = opt
                            les_menu.selection[] = opt
                            break
                        end
                    end
                end
            end
        end
    end
    
    # Observable for GLFW KEY_V handler to trigger move lesion toggle
    obs_toggle_move_lesion = Observable(0)
    _lmw_observables[:obs_toggle_move_lesion] = obs_toggle_move_lesion
    on(obs_toggle_move_lesion) do _
        btn_move_lesion.clicks[] = btn_move_lesion.clicks[] + 1
    end

    # Observable for GLFW Ctrl+R / F10 handler to open the translated English Prior Report window
    obs_open_prior_report = Observable(0)
    _lmw_observables[:obs_open_prior_report] = obs_open_prior_report

    # Observable for GLFW KEY_Y / Shift+KEY_C handler to toggle MRI Comparison mode
    obs_toggle_mri_compare = Observable(0)
    _lmw_observables[:obs_toggle_mri_compare] = obs_toggle_mri_compare
    on(obs_toggle_mri_compare) do _
        cur_sel = menu_m2_mode.selection[]
        new_mode = (cur_sel == "MRI Comparison") ? "Pure PET (Current TP)" : "MRI Comparison"
        idx = findfirst(==(new_mode), menu_m2_mode.options[])
        if idx !== nothing
            menu_m2_mode.i_selected[] = idx
            menu_m2_mode.selection[] = new_mode
        end
        btn_mri_comp.buttoncolor = (new_mode == "MRI Comparison") ? BLU_BTN : BG_PNL
    end

    on(events(fig).keyboardbutton) do event
        if _login_visible[]
            if (event.action == Makie.Keyboard.release || event.action == Makie.Keyboard.press) && event.key == Makie.Keyboard.escape
                _login_authenticated[] = true
                _login_success_time[] = time()
                _login_visible[] = false
                close_xnat_login_window()
                return Consume(true)
            end
        end

        # Typing/dropdown guard: never trigger shortcuts if user is typing in a Textbox or has a Menu open
        if _is_any_typing_active()
            return Consume(false)
        end

        if event.action == Makie.Keyboard.press && event.key == Makie.Keyboard.e
            is_ctrl = (Makie.Keyboard.left_control in events(fig).keyboardstate) || (Makie.Keyboard.right_control in events(fig).keyboardstate)
            is_alt = (Makie.Keyboard.left_alt in events(fig).keyboardstate) || (Makie.Keyboard.right_alt in events(fig).keyboardstate)
            if !is_ctrl && !is_alt
                put!(channel, MakieEvents.EditModeEvent())
                return Consume(true)
            end
        elseif event.action == Makie.Keyboard.press && event.key == Makie.Keyboard.escape
            put!(channel, MakieEvents.ViewModeEvent())
            return Consume(true)
        elseif event.action == Makie.Keyboard.release && event.key == Makie.Keyboard.space
            btn_next_unreviewed.clicks[] = btn_next_unreviewed.clicks[] + 1
            return Consume(true)
        elseif (event.action == Makie.Keyboard.press || event.action == Makie.Keyboard.repeat) && (event.key == Makie.Keyboard.up || event.key == Makie.Keyboard.down)
            if event.key == Makie.Keyboard.up
                obs_prev_lesion[] = obs_prev_lesion[] + 1
            else
                obs_next_lesion[] = obs_next_lesion[] + 1
            end
            return Consume(true)
        elseif (event.action == Makie.Keyboard.press || event.action == Makie.Keyboard.release) && event.key == Makie.Keyboard.m
            if event.action == Makie.Keyboard.press
                put!(channel, MakieEvents.ToggleSingleMultiLesionEvent())
                return Consume(true)
            end
        elseif (event.action == Makie.Keyboard.press || event.action == Makie.Keyboard.release) && event.key == Makie.Keyboard.v
            if event.action == Makie.Keyboard.press
                # Toggle move lesion mode by simulating button click
                btn_move_lesion.clicks[] = btn_move_lesion.clicks[] + 1
                return Consume(true)
            end
        elseif event.action == Makie.Keyboard.press && (event.key == Makie.Keyboard._0 || event.key == Makie.Keyboard.kp_0 || event.key == Makie.Keyboard.z)
            is_ctrl = (Makie.Keyboard.left_control in events(fig).keyboardstate) || (Makie.Keyboard.right_control in events(fig).keyboardstate)
            if is_ctrl && event.key == Makie.Keyboard.z
                println("[MAKIE_KEY] Ctrl+Z triggered Undo"); flush(stdout)
                put!(channel, MakieEvents.UndoEvent())
            else
                put!(channel, MakieEvents.ZoomToFitEvent(0))
            end
            return Consume(true)
        elseif event.action == Makie.Keyboard.press && (event.key == Makie.Keyboard.delete || event.key == Makie.Keyboard.backspace)
            is_ctrl = (Makie.Keyboard.left_control in events(fig).keyboardstate) || (Makie.Keyboard.right_control in events(fig).keyboardstate)
            if is_ctrl
                lid_str = active_lesion_id[]
                lid = parse_lesion_id(lid_str)
                if lid !== nothing && lid > 0
                    println("[MAKIE_KEY] Ctrl+Del / Ctrl+Backspace triggered delete for lesion $lid"); flush(stdout)
                    put!(channel, MakieEvents.DeleteLesionEvent(lid))
                    return Consume(true)
                end
            end
        elseif event.action == Makie.Keyboard.press && (event.key == Makie.Keyboard.y)
            if (Makie.Keyboard.left_shift in events(fig).keyboardstate) || (Makie.Keyboard.right_shift in events(fig).keyboardstate)
                obs_toggle_mri_compare[] = obs_toggle_mri_compare[] + 1
            else
                put!(channel, MakieEvents.ToggleMRIMultimodalEvent(true))
                btn_mri_main.buttoncolor = _MEH.mri_main_multimodal_mode[] ? BLU_BTN : BG_PNL
            end
            return Consume(true)
        elseif event.action == Makie.Keyboard.press && event.key == Makie.Keyboard.c
            if (Makie.Keyboard.left_shift in events(fig).keyboardstate) || (Makie.Keyboard.right_shift in events(fig).keyboardstate)
                obs_toggle_mri_compare[] = obs_toggle_mri_compare[] + 1
            else
                obs_set_compare_mode[] = !cv_active[]
            end
            return Consume(true)
        elseif event.action == Makie.Keyboard.press && (
            event.key == Makie.Keyboard.f10 ||
            (event.key == Makie.Keyboard.r && ((Makie.Keyboard.left_control in events(fig).keyboardstate) || (Makie.Keyboard.right_control in events(fig).keyboardstate)))
        )
            obs_open_prior_report[] = obs_open_prior_report[] + 1
            return Consume(true)
        elseif event.action == Makie.Keyboard.press && ((Makie.Keyboard.left_shift in events(fig).keyboardstate) || (Makie.Keyboard.right_shift in events(fig).keyboardstate))
            if event.key == Makie.Keyboard.g
                put!(channel, MakieEvents.CycleHeatGDTEdgeModeEvent())
                return Consume(true)
            elseif event.key == Makie.Keyboard.b
                put!(channel, MakieEvents.SwitchHeatGDTEdgeModeEvent(:combined))
                return Consume(true)
            elseif event.key == Makie.Keyboard.t
                put!(channel, MakieEvents.SwitchHeatGDTEdgeModeEvent(:ct_only))
                return Consume(true)
            elseif event.key == Makie.Keyboard.p
                put!(channel, MakieEvents.SwitchHeatGDTEdgeModeEvent(:pet_only))
                return Consume(true)
            end
        end
        return Consume(false)
    end

    # Merged overlay/single/all/refresh into one compact row
    vc2_r = nr!()
    btn_tl = Button(g[vc2_r, 1], label = "Overlay", buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 10)
    btn_single = Button(g[vc2_r, 2], label = "Single", buttoncolor = _MEH.is_single_lesion_mode[] ? BLU_BTN : BG_PNL, labelcolor = TXT, fontsize = 10)
    btn_all = Button(g[vc2_r, 3], label = "All",    buttoncolor = !_MEH.is_single_lesion_mode[] ? BLU_BTN : BG_PNL, labelcolor = TXT, fontsize = 10)
    btn_rf = Button(g[vc2_r, 4], label = "Refresh",  buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 10)

    obs_single_multi_mode = Observable(_MEH.is_single_lesion_mode[])
    _lmw_observables[:obs_single_multi_mode] = obs_single_multi_mode
    on(obs_single_multi_mode) do is_single
        if is_single
            btn_single.buttoncolor[] = BLU_BTN
            btn_all.buttoncolor[] = BG_PNL
        else
            btn_single.buttoncolor[] = BG_PNL
            btn_all.buttoncolor[] = BLU_BTN
        end
    end

    on(btn_tl.clicks) do _; put!(channel, ToggleLesionEvent()) end
    on(btn_rf.clicks) do _; put!(channel, RefreshListEvent()) end
    on(btn_single.clicks) do _
        id_str = active_lesion_id[]
        parsed = parse_lesion_id(id_str)
        target_id = parsed !== nothing ? parsed : 1
        put!(channel, ShowSingleLesionEvent(target_id))
        obs_single_multi_mode[] = true
    end
    on(btn_all.clicks) do _
        put!(channel, ShowSingleLesionEvent(0))
        obs_single_multi_mode[] = false
    end
    
    end_section!(sec_view; post_toggle = (open) -> begin
        if open
            update_tp_dropdown_visibility!()
        end
    end)
    on(sec_view[1]) do is_open
        if is_open
            update_tp_dropdown_visibility!()
        end
    end

    # ── Lesion Mapping (Cross-Timepoint & Modalities) ──────────────────────────
    sec_map_lesions = begin_section!("Lesion Mapping (Timepoints & Modalities)"; default_open=true)
    
    # Awareness banner: multi-parametric MRI & PET/CT same timepoint reminder
    map_banner_r = nr!()
    Label(g[map_banner_r, 1:4], "[Info] MRI modalities (T2/ADC/DWI/T1) share mapping; PET+CT share mapping.",
        fontsize=9, color=SUBTXT, halign=:left)
    rowsize!(g, map_banner_r, Fixed(18)); register_fixed_row!(map_banner_r, 18)

    map_info_r = nr!()
    lbl_map_left = Label(g[map_info_r, 1:2], "Current TP: ...", fontsize=10, font=:bold, color=LBL_FG, halign=:left)
    lbl_map_right = Label(g[map_info_r, 3:4], "Compare TP: ...", fontsize=10, font=:bold, color=LBL_FG, halign=:left)
    rowsize!(g, map_info_r, Fixed(20)); register_fixed_row!(map_info_r, 20)

    # TP Selector menus: allow user to choose which two time points / studies to map
    map_menus_r = nr!()
    Label(g[map_menus_r, 1], "Left Study:", fontsize=9, color=LBL_FG, halign=:right)
    menu_map_tp_left = Menu(g[map_menus_r, 2], options=Observable(["(current)"]), fontsize=9); _register_menu!(menu_map_tp_left)
    Label(g[map_menus_r, 3], "Right Study:", fontsize=9, color=LBL_FG, halign=:right)
    menu_map_tp_right = Menu(g[map_menus_r, 4], options=Observable(["(compare)"]), fontsize=9); _register_menu!(menu_map_tp_right)
    rowsize!(g, map_menus_r, Fixed(26)); register_fixed_row!(map_menus_r, 26)

    map_ctrl_r = nr!()
    btn_map_mode_toggle = Button(g[map_ctrl_r, 1:2],
        label = _MEH.compare_all_lesions_mode[] ? "Interactive Map: ON" : "Interactive Map: OFF",
        buttoncolor = _MEH.compare_all_lesions_mode[] ? GRN : BG_PNL,
        labelcolor = TXT, fontsize = 10)
    btn_refresh_map = Button(g[map_ctrl_r, 3:4], label="Refresh Associations", buttoncolor = BG_PNL, labelcolor = TXT, fontsize=10)
    rowsize!(g, map_ctrl_r, Fixed(28)); register_fixed_row!(map_ctrl_r, 28)

    on(btn_map_mode_toggle.clicks) do _
        _MEH.compare_all_lesions_mode[] = !_MEH.compare_all_lesions_mode[]
        btn_map_mode_toggle.label[] = _MEH.compare_all_lesions_mode[] ? "Interactive Map: ON" : "Interactive Map: OFF"
        btn_map_mode_toggle.buttoncolor[] = _MEH.compare_all_lesions_mode[] ? GRN : BG_PNL
        cur_lid = _MEH.current_active_lesion_id[] > 0 ? _MEH.current_active_lesion_id[] : 1
        put!(channel, SyncLesionEvent(cur_lid))
        trigger_autosave()
    end

    # Differential Opacity Sliders (Linked vs Unlinked)
    sl_link_r = nr!()
    Label(g[sl_link_r, 1], "Linked α:", fontsize = 10, color = LBL_FG, halign = :right)
    slider_alpha_linked = Slider(g[sl_link_r, 2:3], range = 0.05:0.05:1.0, startvalue = _MEH.mapping_alpha_linked[],
        color_active = ACCENT, color_inactive = RGBf(0.3, 0.3, 0.35))
    lbl_alpha_linked = Label(g[sl_link_r, 4], @lift(string(round($(slider_alpha_linked.value), digits=2))),
        fontsize = 10, color = TXT, halign = :left)
    rowsize!(g, sl_link_r, Fixed(26)); register_fixed_row!(sl_link_r, 26)

    sl_unlink_r = nr!()
    Label(g[sl_unlink_r, 1], "Unlinked α:", fontsize = 10, color = LBL_FG, halign = :right)
    slider_alpha_unlinked = Slider(g[sl_unlink_r, 2:3], range = 0.10:0.05:1.0, startvalue = _MEH.mapping_alpha_unlinked[],
        color_active = ACCENT, color_inactive = RGBf(0.3, 0.3, 0.35))
    lbl_alpha_unlinked = Label(g[sl_unlink_r, 4], @lift(string(round($(slider_alpha_unlinked.value), digits=2))),
        fontsize = 10, color = TXT, halign = :left)
    rowsize!(g, sl_unlink_r, Fixed(26)); register_fixed_row!(sl_unlink_r, 26)

    on(slider_alpha_linked.value) do val
        _MEH.mapping_alpha_linked[] = Float32(val)
        cur_lid = _MEH.current_active_lesion_id[] > 0 ? _MEH.current_active_lesion_id[] : 1
        put!(channel, SyncLesionEvent(cur_lid))
        trigger_autosave()
    end

    on(slider_alpha_unlinked.value) do val
        _MEH.mapping_alpha_unlinked[] = Float32(val)
        cur_lid = _MEH.current_active_lesion_id[] > 0 ? _MEH.current_active_lesion_id[] : 1
        put!(channel, SyncLesionEvent(cur_lid))
        trigger_autosave()
    end

    _lmw_observables[:btn_map_mode_toggle] = btn_map_mode_toggle
    _lmw_observables[:slider_alpha_linked] = slider_alpha_linked
    _lmw_observables[:slider_alpha_unlinked] = slider_alpha_unlinked
    
    map_container_r = nr!()
    map_grid = GridLayout(g[map_container_r, 1:4])
    MAX_MAP_DISPLAY_ROWS = 10    # max lesion mapping rows visible
    MAP_ROW_PX = 22              # approx height per lesion label row
    MAP_HEADER_PX = 52           # "Add Lesion:" labels (24px) + menu row (28px)
    MAX_MAP_DISPLAY_HEIGHT = MAP_HEADER_PX + MAX_MAP_DISPLAY_ROWS * MAP_ROW_PX  # ~272px
    rowsize!(g, map_container_r, Fixed(MAX_MAP_DISPLAY_HEIGHT)); register_fixed_row!(map_container_r, MAX_MAP_DISPLAY_HEIGHT)
    
    map_selected_left = Observable{Vector{Int}}(Int[])
    map_selected_right = Observable{Vector{Int}}(Int[])

    function _build_match_display!()
        is_cmp = cv_active[] || _MEH.compare_mode[] || (isdefined(_MEH, :mri_compare_mode) && _MEH.mri_compare_mode[]) || sec_map_lesions[1][]
        if !is_cmp
            for elem in contents(map_grid); try delete!(elem) catch; end; end
            return
        end
        
        tp_left = _MEH.current_tp_index[]
        if menu_map_tp_left !== nothing && menu_map_tp_left.selection[] !== nothing
            s = string(menu_map_tp_left.selection[])
            if s != "(current)" && occursin(':', s)
                p = tryparse(Int, split(s, ':')[1])
                p !== nothing && (tp_left = p)
            end
        end

        tp_right = _MEH.compare_right_tp[]
        if menu_map_tp_right !== nothing && menu_map_tp_right.selection[] !== nothing
            s = string(menu_map_tp_right.selection[])
            if s != "(compare)" && occursin(':', s)
                p = tryparse(Int, split(s, ':')[1])
                p !== nothing && (tp_right = p)
            end
        end

        if tp_right < 0 || tp_right == tp_left
            tp_indices = sort(collect(keys(_MEH.tp_labels)))
            if !isempty(tp_indices)
                cur_pos = findfirst(==(tp_left), tp_indices)
                cur_pos = cur_pos === nothing ? 1 : cur_pos
                next_pos = mod1(cur_pos + 1, length(tp_indices))
                tp_right = tp_indices[next_pos]
            else
                tp_right = (tp_left == 0 ? 1 : 0)
            end
        end
        
        left_node = _MEH.get_node_name_for_tp(tp_left)
        right_node = _MEH.get_node_name_for_tp(tp_right)
        
        left_lbl = get(_MEH.tp_labels, tp_left, "TP $tp_left")
        right_lbl = get(_MEH.tp_labels, tp_right, "TP $tp_right")
        
        cur_act = active_lesion_id[]
        cur_lesion_ids = copy(lesion_ids[])

        _trunc(s, maxlen=28) = length(s) > maxlen ? first(s, maxlen) * "…" : s

        function _lesion_display_name(lid::Int, lesion_id_list)
            for opt in lesion_id_list
                p = parse_lesion_id(opt)
                if p == lid; return opt; end
            end
            organ = get(_MEH.global_organ_mapping[], lid, "")
            if !isempty(organ) && organ != "Unknown"
                entry = lookup_anatomy(organ)
                detailed = entry !== nothing ? get(entry, "detailed", organ) : organ
                return "ID $lid: $detailed"
            end
            return "ID $lid"
        end

        begin
            try
                l_ids = get_mask_ids(tp_left)
                r_ids = get_mask_ids(tp_right)
                
                active_lid = parse_lesion_id(cur_act)
                active_lid = active_lid !== nothing ? active_lid : (isempty(l_ids) ? 0 : l_ids[1])
                
                connected_right = Int[]
                if active_lid > 0
                    connected_right = LA.find_cross_tp_lesion(left_node, active_lid, right_node)
                end
                connected_right = filter(rid -> rid in r_ids, connected_right)
                
                active_left_name = active_lid > 0 ? _trunc(_lesion_display_name(active_lid, cur_lesion_ids)) : "(none)"
                right_names = [_trunc(_lesion_display_name(rid, cur_lesion_ids)) for rid in connected_right]

                l_opts = String["- select lesion -"]
                for lid in l_ids
                    push!(l_opts, _lesion_display_name(lid, cur_lesion_ids))
                end
                r_opts = String["- select lesion -"]
                for rid in r_ids
                    push!(r_opts, _lesion_display_name(rid, cur_lesion_ids))
                end
                
                begin
                    try
                        (cv_active[] || _MEH.compare_mode[] || (isdefined(_MEH, :mri_compare_mode) && _MEH.mri_compare_mode[]) || sec_map_lesions[1][]) || return
                        g.block_updates = false
                        try
                            for elem in contents(map_grid); try delete!(elem) catch; end; end
                            
                            lbl_map_left.text[] = "Left: $left_lbl ($left_node)"
                            lbl_map_right.text[] = "Right: $right_lbl ($right_node)"
                            
                            map_selected_left[] = active_lid > 0 ? Int[active_lid] : Int[]
                            map_selected_right[] = copy(connected_right)
                            
                            Label(map_grid[1, 1:2], "Add Left Lesion:", fontsize=9, color=LBL_FG, halign=:left)
                            Label(map_grid[1, 3:5], "Add Right Lesion:", fontsize=9, color=LBL_FG, halign=:left)
                            
                            menu_l = searchable_menu(map_grid, 2, 1:2, options = Observable(l_opts), fontsize = 9)
                            menu_r = searchable_menu(map_grid, 2, 3:5, options = Observable(r_opts), fontsize = 9)
                            
                            on(menu_l.selection) do sel
                                _is_applying_state[] && return
                                sel_str = string(sel)
                                (isempty(sel_str) || sel_str == "- select lesion -") && return
                                lid = parse_lesion_id(sel_str)
                                if lid !== nothing && !(lid in map_selected_left[])
                                    push!(map_selected_left[], lid)
                                    notify(map_selected_left)
                                    h5_path = _MEH.h5_path_ref[]
                                    if isempty(h5_path) || !isfile(h5_path)
                                        h5_path = _MEH.h5_save_path_ref[]
                                    end
                                    if !isempty(h5_path) && !isempty(map_selected_right[])
                                        left_companions = _MEH.get_companion_nodes_for_tp(tp_left)
                                        right_companions = _MEH.get_companion_nodes_for_tp(tp_right)
                                        for r_id in map_selected_right[]
                                            for l_node in left_companions
                                                for r_node in right_companions
                                                    LA.update_match_group!(l_node, lid, r_node, r_id, h5_path)
                                                end
                                            end
                                        end
                                    end
                                    put!(channel, SyncLesionEvent(lid, false))
                                    _build_match_display!()
                                end
                            end
                            
                            on(menu_r.selection) do sel
                                _is_applying_state[] && return
                                sel_str = string(sel)
                                (isempty(sel_str) || sel_str == "- select lesion -") && return
                                rid = parse_lesion_id(sel_str)
                                if rid !== nothing && !(rid in map_selected_right[])
                                    push!(map_selected_right[], rid)
                                    notify(map_selected_right)
                                    h5_path = _MEH.h5_path_ref[]
                                    if isempty(h5_path) || !isfile(h5_path)
                                        h5_path = _MEH.h5_save_path_ref[]
                                    end
                                    if !isempty(h5_path) && !isempty(map_selected_left[])
                                        left_companions = _MEH.get_companion_nodes_for_tp(tp_left)
                                        right_companions = _MEH.get_companion_nodes_for_tp(tp_right)
                                        for l_id in map_selected_left[]
                                            for l_node in left_companions
                                                for r_node in right_companions
                                                    LA.update_match_group!(l_node, l_id, r_node, rid, h5_path)
                                                end
                                            end
                                        end
                                    end
                                    if !isempty(map_selected_left[])
                                        put!(channel, SyncLesionEvent(map_selected_left[][1], false))
                                    end
                                    _build_match_display!()
                                end
                            end
                            
                            row_offset = 3
                            if active_lid > 0
                                Label(map_grid[row_offset, 1], active_left_name, fontsize=8,
                                    color=isempty(connected_right) ? TXT : RGBf(0.4, 0.85, 0.4), halign=:left)
                                # Jump-to button for active left lesion
                                btn_jump_l = Button(map_grid[row_offset, 2], label=">>",
                                    buttoncolor=BG_PNL, labelcolor=RGBf(0.5, 0.8, 1.0), fontsize=8,
                                    width=22, height=18, tellwidth=true, tellheight=true)
                                let jump_lid = active_lid
                                    on(btn_jump_l.clicks) do _
                                        try
                                            put!(channel, SyncLesionEvent(jump_lid, true))
                                        catch e
                                            @warn "Jump to left lesion failed" e
                                        end
                                    end
                                end
                            else
                                Label(map_grid[row_offset, 1:2], "(no active lesion)", fontsize=8, color=SUBTXT, halign=:left)
                            end
                            
                            if isempty(connected_right)
                                Label(map_grid[row_offset, 3:5], "(unmapped)", fontsize=8, color=SUBTXT, halign=:left)
                            else
                                n_display = length(connected_right)
                                n_truncated = 0
                                if n_display > MAX_MAP_DISPLAY_ROWS
                                    n_truncated = n_display - MAX_MAP_DISPLAY_ROWS + 1
                                    n_display = MAX_MAP_DISPLAY_ROWS - 1
                                end
                                for j in 1:n_display
                                    lbl_txt = right_names[j]
                                    rid = connected_right[j]
                                    Label(map_grid[row_offset + j - 1, 3], lbl_txt, fontsize=8,
                                        color=RGBf(0.4, 0.85, 0.4), halign=:left)
                                    # Jump-to button for right-side mapped lesion
                                    let jump_rid = rid, jump_tp = tp_right, cur_left_lid = active_lid
                                        btn_jump_r = Button(map_grid[row_offset + j - 1, 4], label=">>",
                                            buttoncolor=BG_PNL, labelcolor=RGBf(0.5, 0.8, 1.0), fontsize=8,
                                            width=22, height=18, tellwidth=true, tellheight=true)
                                        on(btn_jump_r.clicks) do _
                                            try
                                                # Find centroid of right-TP lesion and jump viewer to it
                                                centroid = get(_MEH.lesion_centroids_cache, (jump_tp, jump_rid), nothing)
                                                if centroid === nothing
                                                    r_node = _MEH.get_node_name_for_tp(jump_tp)
                                                    centroid = get(_MEH.lesion_centroids_cache, (r_node, jump_rid), nothing)
                                                end
                                                if centroid === nothing
                                                    # Compute centroid from right TP's mask volume
                                                    r_entry = lock(_MEH._tp_cache_lock) do
                                                        get(_MEH.tp_data_cache, jump_tp, nothing)
                                                    end
                                                    if r_entry !== nothing
                                                        mask_vol = r_entry.mask_i16 !== nothing ? r_entry.mask_i16 : r_entry.mask
                                                        if mask_vol !== nothing && !(mask_vol isa PermutedDimsArray)
                                                            centroid = _MEH.find_lesion_center(mask_vol, Float32(jump_rid))
                                                            if centroid !== nothing
                                                                _MEH.lesion_centroids_cache[(jump_tp, jump_rid)] = centroid
                                                            end
                                                        end
                                                    end
                                                end
                                                if centroid !== nothing
                                                    # Pre-cache centroid under current TP so SyncLesionEvent can find it
                                                    # (coordinates are valid across TPs since volumes are spatially registered)
                                                    cur_tp = _MEH.current_tp_index[]
                                                    _MEH.lesion_centroids_cache[(cur_tp, jump_rid)] = centroid
                                                    _MEH.lesion_centroids_cache[jump_rid] = centroid
                                                    # Jump viewer to the right-TP lesion's position
                                                    put!(channel, SyncLesionEvent(jump_rid, true))
                                                else
                                                    @warn "[MAP-JUMP] Could not find centroid for lesion $jump_rid in TP $jump_tp"
                                                end
                                            catch e
                                                @warn "Jump to right lesion failed" e
                                            end
                                        end
                                    end
                                    btn_un = Button(map_grid[row_offset + j - 1, 5], label="[x]",
                                        buttoncolor=BG_PNL, labelcolor=RGBf(0.9, 0.3, 0.3), fontsize=8,
                                        width=22, height=18, tellwidth=true, tellheight=true)
                                    on(btn_un.clicks) do _
                                        h5_path = _MEH.h5_path_ref[]
                                        if isempty(h5_path) || !isfile(h5_path)
                                            h5_path = _MEH.h5_save_path_ref[]
                                        end
                                        left_companions = _MEH.get_companion_nodes_for_tp(tp_left)
                                        right_companions = _MEH.get_companion_nodes_for_tp(tp_right)
                                        for (gid, members) in LA.get_match_groups()
                                            for r_node in right_companions
                                                idx_r = findfirst(m -> m[1] == r_node && m[2] == rid, members)
                                                has_l = any(m -> m[1] in left_companions && m[2] == active_lid, members)
                                                if idx_r !== nothing && has_l
                                                    deleteat!(members, idx_r)
                                                end
                                            end
                                            if length(members) <= 1
                                                delete!(LA.get_match_groups(), gid)
                                            end
                                        end
                                        if !isempty(h5_path) && isfile(h5_path)
                                            LA.save_matches_to_h5(h5_path)
                                        end
                                        put!(channel, SyncLesionEvent(active_lid, false))
                                        _build_match_display!()
                                    end
                                end
                                if n_truncated > 0
                                    Label(map_grid[row_offset + n_display, 3:5],
                                        "(+$n_truncated more)",
                                        fontsize=8, color=SUBTXT, halign=:left)
                                end
                            end
                            Makie.GridLayoutBase.update!(g)
                            _cache_widget_bboxes!()
                        finally
                            g.block_updates = true
                            _apply_scroll!(_scroll_offset_px[])
                        end
                    catch e
                        @warn "Match display UI building failed" e
                    end
                end
            catch e
                @warn "Match display computation failed" e
            end
        end
    end
    
    on(btn_refresh_map.clicks) do _
        empty!(_MASK_IDS_CACHE)
        empty!(_cached_lesion_ids)
        empty!(_organ_classification_cache)
        _build_match_display!()
    end
    on(menu_map_tp_left.selection) do _
        _build_match_display!()
    end
    on(menu_map_tp_right.selection) do _
        _build_match_display!()
    end

    end_section!(sec_map_lesions)
    on(sec_map_lesions[1]) do is_open
        if is_open
            _build_match_display!()
        end
    end
    _lmw_observables[:build_match_display] = () -> _build_match_display!()

    # ── Dedicated Windowing & Image Offsets Subpanel ─────────────────────────
    sec_win = begin_section!("Windowing & Image Offsets"; default_open=true)

    init_blend = Float32(get(display_cfg, "pet_ct_blend", 0.5))
    init_label_opacity = Float32(get(display_cfg, "label_opacity", 0.5))

    # PET/CT Blend slider (0.0 = CT only, 1.0 = full PET overlay)
    blend_r = nr!()
    Label(g[blend_r, 1], "PET/CT:", fontsize = 10, color = LBL_FG, halign = :right)
    slider_blend = Slider(g[blend_r, 2:3], range = 0.0f0:0.01f0:1.0f0, startvalue = init_blend)
    lbl_blend_val = Label(g[blend_r, 4], @lift(string(round($(slider_blend.value), digits=2))),
        fontsize = 10, color = TXT)
    rowsize!(g, blend_r, Fixed(28)); register_fixed_row!(blend_r, 28)
    is_syncing_blend = Ref(false)

    on(slider_blend.value) do val
        is_syncing_blend[] && return
        v = Float32(val)
        display_cfg["pet_ct_blend"] = v
        next!(_display_cfg_save_subject, true)  # debounced save (500ms)
        put!(channel, PetBlendEvent(v, 1))
    end

    # Label / Mask Opacity slider (0.0 = transparent, 1.0 = opaque)
    opac_r = nr!()
    Label(g[opac_r, 1], "Label Opacity:", fontsize = 10, color = LBL_FG, halign = :right)
    slider_label_opacity = Slider(g[opac_r, 2:3], range = 0.0f0:0.01f0:1.0f0, startvalue = init_label_opacity)
    lbl_opac_val = Label(g[opac_r, 4], @lift(string(round($(slider_label_opacity.value), digits=2))),
        fontsize = 10, color = TXT)
    rowsize!(g, opac_r, Fixed(28)); register_fixed_row!(opac_r, 28)
    is_syncing_label_opacity = Ref(false)
    on(slider_label_opacity.value) do val
        is_syncing_label_opacity[] && return
        v = Float32(val)
        display_cfg["label_opacity"] = v
        next!(_display_cfg_save_subject, true)  # debounced save (500ms)
        put!(channel, LabelOpacityEvent(v))
    end

    # ── Compact Multi-Modality Windowing (2x2 Quad Grid: T2, ADC, DWI, T1 + CT & PET) ──
    mri_hdr_r = nr!()
    Label(g[mri_hdr_r, 1:4], "-- MRI Quad Windowing (T2, ADC, DWI, T1) --", fontsize = 10, color = ACCENT, halign = :center, tellwidth = false)
    rowsize!(g, mri_hdr_r, Fixed(20)); register_fixed_row!(mri_hdr_r, 20)

    if _MEH !== nothing && isdefined(_MEH, :load_persistent_windowing!)
        try; _MEH.load_persistent_windowing!(); catch; end
    end
    _win_gui_syncers = Dict{String, Function}()

    function build_compact_modality_block(h_row::Int, s_row::Int, col_span, mod_name::String, display_title::String, slider_range, default_range, presets::Vector{Tuple{String, Float32, Float32}})
        up_mod = uppercase(mod_name)
        init_min = Float32(default_range[1])
        init_max = Float32(default_range[2])
        if _MEH !== nothing && isdefined(_MEH, :has_persistent_windowing) && _MEH.has_persistent_windowing(up_mod) && haskey(_MEH.current_windowing, up_mod)
            saved_v = _MEH.current_windowing[up_mod]
            if length(saved_v) == 2
                init_min = Float32(saved_v[1])
                init_max = Float32(saved_v[2])
            end
        end

        title_obs = Observable("$display_title: [$(round(Int, init_min))-$(round(Int, init_max))]")
        Label(g[h_row, col_span[1]], title_obs, fontsize = 9, color = ACCENT, halign = :left, tellwidth = false)
        
        sub_p = g[h_row, col_span[2]] = GridLayout()
        colgap!(sub_p, 2)
        
        sr_lo = Float32(first(slider_range))
        sr_hi = Float32(last(slider_range))
        sl_start_min = clamp(init_min, sr_lo, sr_hi)
        sl_start_max = clamp(init_max, sl_start_min, sr_hi)
        islider = IntervalSlider(g[s_row, col_span], range = slider_range, startvalues = (sl_start_min, sl_start_max))
        
        tb_min_obs = Observable(string(round(init_min, digits=1)))
        tb_max_obs = Observable(string(round(init_max, digits=1)))
        tb_min = (stored_string = tb_min_obs, displayed_string = tb_min_obs)
        tb_max = (stored_string = tb_max_obs, displayed_string = tb_max_obs)

        is_syncing = Ref(false)
        function sync_gui(min_v::Real, max_v::Real)
            is_syncing[] && return
            is_syncing[] = true
            try
                tb_min_obs[] = string(round(min_v, digits=1))
                tb_max_obs[] = string(round(max_v, digits=1))
                set_close_to!(islider, clamp(Float32(min_v), sr_lo, sr_hi), clamp(Float32(max_v), sr_lo, sr_hi))
                title_obs[] = "$display_title: [$(round(Int, min_v))-$(round(Int, max_v))]"
            finally
                is_syncing[] = false
            end
        end

        function apply_win(min_v::Real, max_v::Real)
            is_syncing[] && return
            sync_gui(min_v, max_v)
            put!(channel, WindowingEvent(mod_name, Float32(min_v), Float32(max_v)))
            println("[GUI-WINDOWING] Sent $(mod_name): [$(Float32(min_v)), $(Float32(max_v))]"); flush(stdout)
        end

        for (pi, (p_lbl, p_min, p_max)) in enumerate(presets[1:min(3, length(presets))])
            btn_p = Button(sub_p[1, pi], label = p_lbl, buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 8, height = 18)
            on(btn_p.clicks) do _
                if up_mod == "CT" && _MEH !== nothing && isdefined(_MEH, :get_ct_preset_windowing)
                    pkey = pi == 1 ? "CT_SOFT" : (pi == 2 ? "CT_BONE" : "CT_LUNG")
                    wmin, wmax = _MEH.get_ct_preset_windowing(pkey)
                    apply_win(wmin, wmax)
                else
                    apply_win(p_min, p_max)
                end
            end
        end
        
        on(islider.interval) do (min_v, max_v)
            is_syncing[] && return
            title_obs[] = "$display_title: [$(round(Int, min_v))-$(round(Int, max_v))]"
            tb_min_obs[] = string(round(min_v, digits=1))
            tb_max_obs[] = string(round(max_v, digits=1))
            put!(channel, WindowingEvent(mod_name, Float32(min_v), Float32(max_v)))
        end

        _win_gui_syncers[up_mod] = sync_gui
        if up_mod == "T2"
            _win_gui_syncers["MRI"] = sync_gui
            _win_gui_syncers["MR"] = sync_gui
        elseif up_mod == "DCE"
            _win_gui_syncers["DYNAMIC"] = sync_gui
        end
        
        return (apply_win, tb_min, tb_max, islider)
    end

    # Row pair 1: Top-Left T2 and Top-Right ADC
    r_top_hdr = nr!()
    r_top_sl  = nr!()
    (apply_t2_win, tb_t2_min, tb_t2_max, islider_t2) = build_compact_modality_block(r_top_hdr, r_top_sl, 1:2, "T2", "T2 (TL)", 0.0:10.0:3000.0, (0.0f0, 1000.0f0), [("Std [0-1k]", 0.0f0, 1000.0f0), ("Contrast [100-800]", 100.0f0, 800.0f0), ("Wide [0-1.5k]", 0.0f0, 1500.0f0)])
    (apply_adc_win, tb_adc_min, tb_adc_max, islider_adc) = build_compact_modality_block(r_top_hdr, r_top_sl, 3:4, "ADC", "ADC (TR)", 0.0:10.0:3500.0, (0.0f0, 2200.0f0), [("Std [0-2.2k]", 0.0f0, 2200.0f0), ("PI-RADS [700-2.1k]", 700.0f0, 2100.0f0), ("Wide [0-3k]", 0.0f0, 3000.0f0)])
    rowsize!(g, r_top_hdr, Fixed(20)); register_fixed_row!(r_top_hdr, 20)
    rowsize!(g, r_top_sl,  Fixed(22)); register_fixed_row!(r_top_sl,  22)

    # Row pair 2: Bottom-Left DWI and Bottom-Right T1
    r_bot_hdr = nr!()
    r_bot_sl  = nr!()
    (apply_dwi_win, tb_dwi_min, tb_dwi_max, islider_dwi) = build_compact_modality_block(r_bot_hdr, r_bot_sl, 1:2, "DWI", "DWI (BL)", 0.0:5.0:2500.0, (0.0f0, 600.0f0), [("Std [0-600]", 0.0f0, 600.0f0), ("Contrast [0-400]", 0.0f0, 400.0f0), ("Wide [0-1k]", 0.0f0, 1000.0f0)])
    (apply_t1_win, tb_t1_min, tb_t1_max, islider_t1) = build_compact_modality_block(r_bot_hdr, r_bot_sl, 3:4, "T1", "T1 (BR)", 0.0:10.0:2500.0, (0.0f0, 700.0f0), [("Std [0-700]", 0.0f0, 700.0f0), ("Hem [100-800]", 100.0f0, 800.0f0), ("Wide [0-1.2k]", 0.0f0, 1200.0f0)])
    rowsize!(g, r_bot_hdr, Fixed(20)); register_fixed_row!(r_bot_hdr, 20)
    rowsize!(g, r_bot_sl,  Fixed(22)); register_fixed_row!(r_bot_sl,  22)

    # Row pair 3: CT (Left) and PET (Right)
    ct_pet_hdr_r = nr!()
    Label(g[ct_pet_hdr_r, 1:4], "-- CT & PET Windowing --", fontsize = 10, color = ACCENT, halign = :center, tellwidth = false)
    rowsize!(g, ct_pet_hdr_r, Fixed(20)); register_fixed_row!(ct_pet_hdr_r, 20)
    
    r_ctpet_hdr = nr!()
    r_ctpet_sl  = nr!()
    (apply_ct_win, tb_ct_min, tb_ct_max, islider_ct) = build_compact_modality_block(r_ctpet_hdr, r_ctpet_sl, 1:2, "CT", "CT (HU)", -1500.0:10.0:3000.0, (-160.0f0, 240.0f0), [("Soft [-160,240]", -160.0f0, 240.0f0), ("Bone [-450,1050]", -450.0f0, 1050.0f0), ("Lung [-1350,150]", -1350.0f0, 150.0f0)])
    (apply_pet_win, tb_pet_min, tb_pet_max, islider_pet) = build_compact_modality_block(r_ctpet_hdr, r_ctpet_sl, 3:4, "PET", "PET (SUV)", 0.1:0.1:100.0, (0.1f0, 10.0f0), [("SUV 5", 0.1f0, 5.0f0), ("SUV 10", 0.1f0, 10.0f0), ("SUV 15", 0.1f0, 15.0f0)])
    rowsize!(g, r_ctpet_hdr, Fixed(20)); register_fixed_row!(r_ctpet_hdr, 20)
    rowsize!(g, r_ctpet_sl,  Fixed(22)); register_fixed_row!(r_ctpet_sl,  22)

    # Row pair 4: DCE (Left) and SPECT (Right)
    r_dcespect_hdr = nr!()
    r_dcespect_sl  = nr!()
    (apply_dce_win, tb_dce_min, tb_dce_max, islider_dce) = build_compact_modality_block(r_dcespect_hdr, r_dcespect_sl, 1:2, "DCE", "DCE (MR)", 0.0:10.0:2000.0, (0.0f0, 500.0f0), [("Std [0-500]", 0.0f0, 500.0f0), ("Early [50-400]", 50.0f0, 400.0f0), ("Wide [0-1k]", 0.0f0, 1000.0f0)])
    (apply_spect_win, tb_spect_min, tb_spect_max, islider_spect) = build_compact_modality_block(r_dcespect_hdr, r_dcespect_sl, 3:4, "SPECT", "SPECT", 0.0:0.1:100.0, (0.0f0, 10.0f0), [("0-5", 0.0f0, 5.0f0), ("0-10", 0.0f0, 10.0f0), ("0-20", 0.0f0, 20.0f0)])
    rowsize!(g, r_dcespect_hdr, Fixed(20)); register_fixed_row!(r_dcespect_hdr, 20)
    rowsize!(g, r_dcespect_sl,  Fixed(22)); register_fixed_row!(r_dcespect_sl,  22)

    # Row pairs 5-6: Dedicated F1 (Soft Tissue), F2 (Bone), F3 (Lung) persistent preset sliders
    ct_preset_hdr_r = nr!()
    Label(g[ct_preset_hdr_r, 1:4], "-- CT Presets (F1: Soft Tissue | F2: Bone | F3: Lung) --", fontsize = 10, color = ACCENT, halign = :center, tellwidth = false)
    rowsize!(g, ct_preset_hdr_r, Fixed(20)); register_fixed_row!(ct_preset_hdr_r, 20)

    r_f1f2_hdr = nr!()
    r_f1f2_sl  = nr!()
    (apply_ct_soft_win, tb_ct_soft_min, tb_ct_soft_max, islider_ct_soft) = build_compact_modality_block(
        r_f1f2_hdr, r_f1f2_sl, 1:2, "CT_SOFT", "Soft (F1)", -1500.0:10.0:3000.0, (-160.0f0, 240.0f0),
        [("Def [-160,240]", -160.0f0, 240.0f0)])
    (apply_ct_bone_win, tb_ct_bone_min, tb_ct_bone_max, islider_ct_bone) = build_compact_modality_block(
        r_f1f2_hdr, r_f1f2_sl, 3:4, "CT_BONE", "Bone (F2)", -1500.0:10.0:3000.0, (-450.0f0, 1050.0f0),
        [("Def [-450,1050]", -450.0f0, 1050.0f0)])
    rowsize!(g, r_f1f2_hdr, Fixed(20)); register_fixed_row!(r_f1f2_hdr, 20)
    rowsize!(g, r_f1f2_sl,  Fixed(22)); register_fixed_row!(r_f1f2_sl,  22)

    r_f3_hdr = nr!()
    r_f3_sl  = nr!()
    (apply_ct_lung_win, tb_ct_lung_min, tb_ct_lung_max, islider_ct_lung) = build_compact_modality_block(
        r_f3_hdr, r_f3_sl, 1:2, "CT_LUNG", "Lung (F3)", -1500.0:10.0:3000.0, (-1350.0f0, 150.0f0),
        [("Def [-1350,150]", -1350.0f0, 150.0f0)])
    rowsize!(g, r_f3_hdr, Fixed(20)); register_fixed_row!(r_f3_hdr, 20)
    rowsize!(g, r_f3_sl,  Fixed(22)); register_fixed_row!(r_f3_sl,  22)

    end_section!(sec_win)

    # ── Clinical Information & Patient History ───────────────────────────────
    sec_clinical = begin_section!("Clinical Information & Indication"; default_open=false)
    
    # 0. Profile & Radioligand
    clin_prof_r = nr!()
    Label(g[clin_prof_r, 1], "Profile:", fontsize = 10, color = LBL_FG, halign = :right)
    menu_profile = Menu(g[clin_prof_r, 2], options = ["INITIAL_STAGING", "BCR", "PRE_RLT", "POST_RLT", "RESPONSE", "GENERAL"], fontsize = 10); _register_menu!(menu_profile)
    Label(g[clin_prof_r, 3], "Radioligand:", fontsize = 10, color = LBL_FG, halign = :right)
    menu_radioligand = Menu(g[clin_prof_r, 4], options = ["68Ga-PSMA-11", "18F-PSMA-1007", "18F-DCFPyL", "Other"], fontsize = 10); _register_menu!(menu_radioligand)
    rowsize!(g, clin_prof_r, Fixed(28)); register_fixed_row!(clin_prof_r, 28)

    
    # 1. Indication
    clin_ind_r = nr!()
    Label(g[clin_ind_r, 1], "Indication:", fontsize = 10, color = LBL_FG, halign = :right)
    clin_ind_opts = Observable(["- select -",
        "Biochemical Recurrence (BCR)",
        "Primary Staging (High-Risk PCa)",
        "177Lu-PSMA RLT Workup",
        "Therapy Response Assessment",
        "Active Surveillance / Restaging",
        "Other / Suspected Metastasis"])
    menu_indication = searchable_menu(g, clin_ind_r, 2:4, options = clin_ind_opts, default = 1, fontsize = 10)
    rowsize!(g, clin_ind_r, Fixed(28)); register_fixed_row!(clin_ind_r, 28)
    
    # 2. PSA & Kinetics
    clin_psa_r = nr!()
    Label(g[clin_psa_r, 1], "PSA (ng/mL):", fontsize = 10, color = LBL_FG, halign = :right)
    tb_psa = styled_textbox(g[clin_psa_r, 2]; placeholder = "e.g. 14.8", width = Auto())
    Label(g[clin_psa_r, 3], "PSA Kinetics:", fontsize = 10, color = LBL_FG, halign = :right)
    tb_psa_dt = styled_textbox(g[clin_psa_r, 4]; placeholder = "e.g. PSAdt 4.5 mo", width = Auto())
    rowsize!(g, clin_psa_r, Fixed(28)); register_fixed_row!(clin_psa_r, 28)
    
    # 3. Histology (Gleason/ISUP) & Initial TNM
    clin_hist_r = nr!()
    Label(g[clin_hist_r, 1], "Gleason / ISUP:", fontsize = 10, color = LBL_FG, halign = :right)
    clin_gl_opts = Observable(["- select -",
        "Gleason 3+4=7a (ISUP 2)",
        "Gleason 4+3=7b (ISUP 3)",
        "Gleason 4+4=8 (ISUP 4)",
        "Gleason 4+5=9 (ISUP 5)",
        "Gleason 5+4=9 (ISUP 5)",
        "Gleason 5+5=10 (ISUP 5)",
        "Gleason 3+3=6 (ISUP 1)",
        "Unknown / Not Performed"])
    menu_gleason = searchable_menu(g, clin_hist_r, 2, options = clin_gl_opts, default = 1, fontsize = 10)
    Label(g[clin_hist_r, 3], "Initial TNM:", fontsize = 10, color = LBL_FG, halign = :right)
    tb_tnm = styled_textbox(g[clin_hist_r, 4]; placeholder = "e.g. pT3a pN1 cM0", width = Auto())
    rowsize!(g, clin_hist_r, Fixed(28)); register_fixed_row!(clin_hist_r, 28)
    
    # 4. Prior Therapies (Quick-Toggle Buttons)
    clin_tx_lbl_r = nr!()
    Label(g[clin_tx_lbl_r, 1:4], "Prior Therapies (click to toggle):", fontsize = 9, color = ACCENT, halign = :left, padding = (8, 0, 2, 2))
    rowsize!(g, clin_tx_lbl_r, Fixed(18)); register_fixed_row!(clin_tx_lbl_r, 18)
    
    clin_tx1_r = nr!()
    btn_tx_rpe   = Button(g[clin_tx1_r, 1], label = "RPE (Surg)", buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 9)
    btn_tx_rt    = Button(g[clin_tx1_r, 2], label = "Radiation",  buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 9)
    btn_tx_adt   = Button(g[clin_tx1_r, 3], label = "ADT",        buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 9)
    btn_tx_arsi  = Button(g[clin_tx1_r, 4], label = "AR-Inhib",   buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 9)
    rowsize!(g, clin_tx1_r, Fixed(26)); register_fixed_row!(clin_tx1_r, 26)
    
    clin_tx2_r = nr!()
    btn_tx_chemo = Button(g[clin_tx2_r, 1], label = "Chemotherapy", buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 9)
    btn_tx_lu    = Button(g[clin_tx2_r, 2], label = "177Lu-PSMA",   buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 9)
    btn_tx_bone  = Button(g[clin_tx2_r, 3], label = "Bone Protect", buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 9)
    btn_tx_none  = Button(g[clin_tx2_r, 4], label = "None / Naive",  buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 9)
    rowsize!(g, clin_tx2_r, Fixed(26)); register_fixed_row!(clin_tx2_r, 26)
    
    active_prior_therapies = Set{String}()
    function toggle_prior_tx!(name::String, btn::Button)
        if name == "None / Naive"
            empty!(active_prior_therapies)
            push!(active_prior_therapies, name)
        else
            delete!(active_prior_therapies, "None / Naive")
            if name in active_prior_therapies
                delete!(active_prior_therapies, name)
            else
                push!(active_prior_therapies, name)
            end
        end
        btn_tx_rpe.buttoncolor[]   = ("RPE (Surg)" in active_prior_therapies) ? ACCENT : BG_PNL
        btn_tx_rt.buttoncolor[]    = ("Radiation" in active_prior_therapies) ? ACCENT : BG_PNL
        btn_tx_adt.buttoncolor[]   = ("ADT" in active_prior_therapies) ? ACCENT : BG_PNL
        btn_tx_arsi.buttoncolor[]  = ("AR-Inhib" in active_prior_therapies) ? ACCENT : BG_PNL
        btn_tx_chemo.buttoncolor[] = ("Chemotherapy" in active_prior_therapies) ? ACCENT : BG_PNL
        btn_tx_lu.buttoncolor[]    = ("177Lu-PSMA" in active_prior_therapies) ? ACCENT : BG_PNL
        btn_tx_bone.buttoncolor[]  = ("Bone Protect" in active_prior_therapies) ? ACCENT : BG_PNL
        btn_tx_none.buttoncolor[]  = ("None / Naive" in active_prior_therapies) ? ACCENT : BG_PNL
        sync_clinical_info_to_db!()
    end
    
    on(btn_tx_rpe.clicks)   do _; toggle_prior_tx!("RPE (Surg)", btn_tx_rpe); end
    on(btn_tx_rt.clicks)    do _; toggle_prior_tx!("Radiation", btn_tx_rt); end
    on(btn_tx_adt.clicks)   do _; toggle_prior_tx!("ADT", btn_tx_adt); end
    on(btn_tx_arsi.clicks)  do _; toggle_prior_tx!("AR-Inhib", btn_tx_arsi); end
    on(btn_tx_chemo.clicks) do _; toggle_prior_tx!("Chemotherapy", btn_tx_chemo); end
    on(btn_tx_lu.clicks)    do _; toggle_prior_tx!("177Lu-PSMA", btn_tx_lu); end
    on(btn_tx_bone.clicks)  do _; toggle_prior_tx!("Bone Protect", btn_tx_bone); end
    on(btn_tx_none.clicks)  do _; toggle_prior_tx!("None / Naive", btn_tx_none); end
    
    # 4b. Clinical Context & Staging Variables (moved from per-lesion to patient-level)
    clin_ctx_lbl_r = nr!()
    Label(g[clin_ctx_lbl_r, 1:4], "Clinical Context & Staging (click to toggle):", fontsize = 9, color = ACCENT, halign = :left, padding = (8, 0, 2, 2))
    rowsize!(g, clin_ctx_lbl_r, Fixed(18)); register_fixed_row!(clin_ctx_lbl_r, 18)
    
    # Define all clinical context items with short labels for buttons
    _CC_ITEMS = [
        # Row 1: Age / PSA / Gleason
        ("Age<40", "Patient Age < 40 Years Old (Out of Scope)"),
        ("Age≥40", "Patient Age >= 40 Years Old"),
        ("Gleason>6", "Gleason Score > 6"),
        ("PSA>20", "Serum PSA > 20 ng/mL"),
        # Row 2: Treatment status
        ("Recent Tx", "Recent Treatment (<2mo post-radiation/surgery, or 2-4wk post-ADT)"),
        ("Heavy PreTx", "Heavily Pre-treated (Advanced ADT / Chemo)"),
        ("PSMA-Cold 1°", "Original Primary Tumor was PSMA-Cold (~10%)"),
        ("Prev Treated", "Previously Treated Lesion (Irradiated / ADT)"),
        # Row 3: Disease extent
        ("Widespread", "Widespread Disease (>5 malignant findings)"),
        ("High Burden", "High Tumor Burden (>=5 Metastases)"),
        ("Low Burden", "Low Tumor Burden (<5 Metastases)"),
        (">5 PSMA+", "Has >5 Other PSMA-Avid Metastases"),
        # Row 4: Biology / risk
        ("Short PSAdt", "Short PSA Doubling Time (PSADT < 6 months)"),
        ("PSA Persist", "PSA Persistence (>0.1 ng/mL at 6wk post-RP)"),
        ("NEPC", "NEPC Phenotype (AR-negative / FDG-active / AR0Glyc1)"),
        ("High Genomic", "High Genomic Risk (Decipher/Oncotype/Prolaris)"),
        # Row 5: History / traps
        ("Post-Splen", "Post-Splenectomy Status"),
        ("COVID Trap", "Recent COVID-19 / Viral Pneumonia (Lung uptake trap)"),
        ("Hyperparathyr", "History of Hyperparathyroidism (Brown Tumor risk)"),
        ("Post-BCG", "Post-BCG Treatment History"),
        # Row 6: Other history
        ("Pelvic RT", "Prior Pelvic Radiation Therapy"),
        ("Bisphosph", "History of Bisphosphonate Use"),
        ("Steroids", "History of Corticosteroid Use"),
        ("Sickle Cell", "Sickle Cell Disease"),
    ]
    
    active_clinical_context = Set{String}()
    cc_buttons = Dict{String, Button}()
    
    for row_start in 1:4:length(_CC_ITEMS)
        cc_r = nr!()
        row_end = min(row_start + 3, length(_CC_ITEMS))
        for (col_offset, idx) in enumerate(row_start:row_end)
            short_lbl, _ = _CC_ITEMS[idx]
            btn = Button(g[cc_r, col_offset], label = short_lbl, buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 8)
            cc_buttons[short_lbl] = btn
            let full_name = _CC_ITEMS[idx][2], short = short_lbl
                on(btn.clicks) do _
                    if full_name in active_clinical_context
                        delete!(active_clinical_context, full_name)
                        cc_buttons[short].buttoncolor[] = BG_PNL
                    else
                        push!(active_clinical_context, full_name)
                        cc_buttons[short].buttoncolor[] = ACCENT
                    end
                    sync_clinical_info_to_db!()
                end
            end
        end
        rowsize!(g, cc_r, Fixed(24)); register_fixed_row!(cc_r, 24)
    end
    
    # 5. Clinical History / Anamnese Notes (Multi-line)
    clin_notes_r = nr!()
    Label(g[clin_notes_r, 1], "Anamnese Notes:", fontsize = 10, color = LBL_FG, halign = :right)
    tb_clinical_notes = styled_textbox(g[clin_notes_r, 2:4];
        placeholder = "Clinical history, symptoms, previous imaging...",
        width = Auto())
    rowsize!(g, clin_notes_r, Fixed(64)); register_fixed_row!(clin_notes_r, 64)
    
    # 6. LLM-Based Field Extraction from Anamnese Notes
    clin_extract_r = nr!()
    extract_status_text = Observable{String}("")
    btn_extract_fields = Button(g[clin_extract_r, 1:2], label = "[>] Extract Fields",
        buttoncolor = BLU_BTN, labelcolor = TXT, fontsize = 9)
    lbl_extract_status = Label(g[clin_extract_r, 3:4], extract_status_text,
        fontsize = 9, color = SUBTXT, halign = :left)
    rowsize!(g, clin_extract_r, Fixed(26)); register_fixed_row!(clin_extract_r, 26)

    # Provenance tracking: which fields were auto-filled by LLM vs manually entered
    field_provenance = Dict{String, String}()  # field_name => "LLM_EXTRACTED" | "MANUAL"
    is_applying_extraction = Ref(false)

    # Map LLM extraction keys to the therapy button labels used in the UI
    _THERAPY_LABEL_MAP = Dict{String, String}(
        "rpe"            => "RPE (Surg)",
        "rp"             => "RPE (Surg)",
        "prostatectomy"  => "RPE (Surg)",
        "surgery"        => "RPE (Surg)",
        "radiation"      => "Radiation",
        "radiotherapy"   => "Radiation",
        "ebrt"           => "Radiation",
        "adt"            => "ADT",
        "androgen"       => "ADT",
        "lhrh"           => "ADT",
        "ar-inhibitor"   => "AR-Inhib",
        "arsi"           => "AR-Inhib",
        "enzalutamide"   => "AR-Inhib",
        "abiraterone"    => "AR-Inhib",
        "apalutamide"    => "AR-Inhib",
        "darolutamide"   => "AR-Inhib",
        "chemotherapy"   => "Chemotherapy",
        "chemo"          => "Chemotherapy",
        "docetaxel"      => "Chemotherapy",
        "cabazitaxel"    => "Chemotherapy",
        "177lu-psma"     => "177Lu-PSMA",
        "lu-psma"        => "177Lu-PSMA",
        "radioligand"    => "177Lu-PSMA",
        "rlt"            => "177Lu-PSMA",
        "bone protective" => "Bone Protect",
        "bisphosphonate" => "Bone Protect",
        "denosumab"      => "Bone Protect",
        "zoledronic"     => "Bone Protect",
    )

    function _apply_extracted_fields!(fields::Dict{String, Any})
        is_applying_extraction[] = true
        is_syncing_clinical[] = true
        try
            # PSA value
            psa_val = get(fields, "psa_value", "")
            if psa_val isa String && !isempty(strip(psa_val))
                tb_psa.stored_string[] = strip(psa_val)
                field_provenance["PSA"] = "LLM_EXTRACTED"
            end

            # PSA kinetics / doubling time
            psa_kin = get(fields, "psa_kinetics", "")
            if psa_kin isa String && !isempty(strip(psa_kin))
                tb_psa_dt.stored_string[] = strip(psa_kin)
                field_provenance["PSADoublingTime"] = "LLM_EXTRACTED"
            end

            # Gleason / ISUP — match against the dropdown options
            gleason_raw = get(fields, "gleason_score", "")
            isup_raw = get(fields, "isup_grade", "")
            if (gleason_raw isa String && !isempty(strip(gleason_raw))) ||
               (isup_raw isa String && !isempty(strip(isup_raw)))
                gl_str = lowercase(string(gleason_raw))
                isup_str = strip(string(isup_raw))
                opts = menu_gleason.options[]
                best_idx = 1  # "- select -"
                for (i, opt) in enumerate(opts)
                    opt_lc = lowercase(opt)
                    # Try to match by Gleason pattern
                    if !isempty(gl_str) && occursin(gl_str, opt_lc)
                        best_idx = i; break
                    end
                    # Try to match by ISUP grade
                    if !isempty(isup_str) && occursin("isup $(isup_str)", opt_lc)
                        best_idx = i; break
                    end
                end
                if best_idx > 1
                    menu_gleason.i_selected[] = best_idx
                    field_provenance["Gleason"] = "LLM_EXTRACTED"
                end
            end

            # TNM staging
            tnm_val = get(fields, "initial_tnm", "")
            if tnm_val isa String && !isempty(strip(tnm_val))
                tb_tnm.stored_string[] = strip(tnm_val)
                field_provenance["TNMStage"] = "LLM_EXTRACTED"
            end

            # Indication — match against dropdown options
            ind_val = get(fields, "indication", "")
            if ind_val isa String && !isempty(strip(ind_val))
                ind_lc = lowercase(strip(ind_val))
                ind_opts = menu_indication.options[]
                for (i, opt) in enumerate(ind_opts)
                    if occursin(ind_lc, lowercase(opt)) || occursin(lowercase(opt), ind_lc)
                        menu_indication.i_selected[] = i
                        field_provenance["Indication"] = "LLM_EXTRACTED"
                        break
                    end
                end
            end

            # Prior therapies — match against therapy buttons
            prior_raw = get(fields, "prior_therapies", [])
            if prior_raw isa AbstractVector && !isempty(prior_raw)
                for therapy in prior_raw
                    t_lc = lowercase(strip(string(therapy)))
                    # Try direct match against label map
                    matched_label = get(_THERAPY_LABEL_MAP, t_lc, "")
                    if isempty(matched_label)
                        # Fuzzy: check if any key is a substring
                        for (k, v) in _THERAPY_LABEL_MAP
                            if occursin(k, t_lc) || occursin(t_lc, k)
                                matched_label = v; break
                            end
                        end
                    end
                    if !isempty(matched_label) && !(matched_label in active_prior_therapies)
                        delete!(active_prior_therapies, "None / Naive")
                        push!(active_prior_therapies, matched_label)
                    end
                end
                # Update button colors
                btn_tx_rpe.buttoncolor[]   = ("RPE (Surg)" in active_prior_therapies) ? ACCENT : BG_PNL
                btn_tx_rt.buttoncolor[]    = ("Radiation" in active_prior_therapies) ? ACCENT : BG_PNL
                btn_tx_adt.buttoncolor[]   = ("ADT" in active_prior_therapies) ? ACCENT : BG_PNL
                btn_tx_arsi.buttoncolor[]  = ("AR-Inhib" in active_prior_therapies) ? ACCENT : BG_PNL
                btn_tx_chemo.buttoncolor[] = ("Chemotherapy" in active_prior_therapies) ? ACCENT : BG_PNL
                btn_tx_lu.buttoncolor[]    = ("177Lu-PSMA" in active_prior_therapies) ? ACCENT : BG_PNL
                btn_tx_bone.buttoncolor[]  = ("Bone Protect" in active_prior_therapies) ? ACCENT : BG_PNL
                btn_tx_none.buttoncolor[]  = ("None / Naive" in active_prior_therapies) ? ACCENT : BG_PNL
                field_provenance["PriorTherapies"] = "LLM_EXTRACTED"
            end
        finally
            is_syncing_clinical[] = false
            is_applying_extraction[] = false
        end
        # Trigger a single sync after all fields are populated
        sync_clinical_info_to_db!()
    end

    on(btn_extract_fields.clicks) do _
        notes_text = tb_clinical_notes.stored_string[]
        if isempty(strip(notes_text))
            extract_status_text[] = "[!] No anamnese text to extract from"
            return
        end
        extract_status_text[] = "Extracting fields via LLM..."
        btn_extract_fields.buttoncolor[] = BG_PNL  # dim while running
        LLMDictation.extract_clinical_fields_async(
            notes_text;
            on_complete = (fields, elapsed) -> begin
                if haskey(fields, "_error")
                    extract_status_text[] = "[FAIL] $(fields["_error"])"
                    btn_extract_fields.buttoncolor[] = BLU_BTN
                    return
                end
                n_fields = count(v -> v isa String ? !isempty(strip(v)) : (v isa AbstractVector && !isempty(v)), values(fields))
                _apply_extracted_fields!(fields)
                extract_status_text[] = "[OK] Extracted $(n_fields) fields ($(elapsed)s) — review & modify"
                btn_extract_fields.buttoncolor[] = BLU_BTN
            end,
            on_error = (err) -> begin
                extract_status_text[] = "[FAIL] Error: $(sprint(showerror, err))"
                btn_extract_fields.buttoncolor[] = BLU_BTN
            end
        )
    end

    # Track manual edits: when user changes a field after extraction, mark as MANUAL
    for (obs, key) in [
        (tb_psa.stored_string, "PSA"),
        (tb_psa_dt.stored_string, "PSADoublingTime"),
        (tb_tnm.stored_string, "TNMStage"),
    ]
        on(obs) do _
            if !is_applying_extraction[] && !is_syncing_clinical[]
                field_provenance[key] = "MANUAL"
            end
        end
    end
    on(menu_gleason.i_selected) do _
        if !is_applying_extraction[] && !is_syncing_clinical[]
            field_provenance["Gleason"] = "MANUAL"
        end
    end
    on(menu_indication.i_selected) do _
        if !is_applying_extraction[] && !is_syncing_clinical[]
            field_provenance["Indication"] = "MANUAL"
        end
    end
    
    # Synchronization & Persistence for Clinical Info
    is_syncing_clinical = Ref(false)
    function sync_clinical_info_to_db!()
        is_syncing_clinical[] && return
        tp = _MEH.current_tp_index[]
        ind_val = (menu_indication.i_selected[] > 1 && menu_indication.i_selected[] <= length(menu_indication.options[])) ?
            menu_indication.options[][menu_indication.i_selected[]] : ""
        gl_val = (menu_gleason.i_selected[] > 1 && menu_gleason.i_selected[] <= length(menu_gleason.options[])) ?
            menu_gleason.options[][menu_gleason.i_selected[]] : ""
        p_str = join(sort(collect(active_prior_therapies)), ", ")
        
        info = Dict{String, Any}(
            "Profile" => menu_profile.selection[] !== nothing ? String(menu_profile.selection[]) : "INITIAL_STAGING",
            "Radioligand" => menu_radioligand.selection[] !== nothing ? String(menu_radioligand.selection[]) : "68Ga-PSMA-11",
            "Indication" => ind_val,
            "PSA" => tb_psa.stored_string[],
            "PSADoublingTime" => tb_psa_dt.stored_string[],
            "Gleason" => gl_val,
            "TNMStage" => tb_tnm.stored_string[],
            "PriorTherapies" => p_str,
            "ClinicalContext" => join(sort(collect(active_clinical_context)), " | "),
            "ClinicalNotes" => tb_clinical_notes.stored_string[],
            "FieldProvenance" => copy(field_provenance)
        )
        _db = copy(lesion_db[])
        _db["Clinical_Info_TP$(tp)"] = info
        _db["Patient_Clinical_Info"] = info
        lesion_db[] = _db
        try trigger_autosave() catch; end
    end
    
    function apply_profile_ui(prof_str)
        prof_enum = if prof_str == "INITIAL_STAGING"
            _MEH.ScientificWorkflow.PROFILE_INITIAL_STAGING
        elseif prof_str == "BCR"
            _MEH.ScientificWorkflow.PROFILE_BCR
        elseif prof_str == "PRE_RLT"
            _MEH.ScientificWorkflow.PROFILE_PRE_RLT
        elseif prof_str == "POST_RLT"
            _MEH.ScientificWorkflow.PROFILE_POST_RLT
        elseif prof_str == "RESPONSE"
            _MEH.ScientificWorkflow.PROFILE_RESPONSE
        else
            _MEH.ScientificWorkflow.PROFILE_GENERAL
        end
        _MEH._case_profile[] = prof_enum

        if prof_str == "POST_RLT" && !is_syncing_clinical[]
            m2_idx = findfirst(==("Compare Curr/Next TP"), menu_m2_mode.options[])
            if m2_idx !== nothing; menu_m2_mode.i_selected[] = m2_idx; end
        end
    end

    on(menu_profile.selection) do p
        p !== nothing && apply_profile_ui(String(p))
        sync_clinical_info_to_db!()
    end
    on(menu_radioligand.selection) do _; sync_clinical_info_to_db!(); end
    on(menu_indication.i_selected) do _; sync_clinical_info_to_db!(); end
    on(tb_psa.stored_string)       do _; sync_clinical_info_to_db!(); end
    on(tb_psa_dt.stored_string)    do _; sync_clinical_info_to_db!(); end
    on(menu_gleason.i_selected)    do _; sync_clinical_info_to_db!(); end
    on(tb_tnm.stored_string)       do _; sync_clinical_info_to_db!(); end
    on(tb_clinical_notes.stored_string) do _; sync_clinical_info_to_db!(); end
    
    load_clinical_info_for_tp! = function (tp::Int)
        is_syncing_clinical[] = true
        try
            _db = lesion_db[]
            info = if haskey(_db, "Clinical_Info_TP$(tp)")
                _db["Clinical_Info_TP$(tp)"]
            elseif haskey(_db, "Patient_Clinical_Info")
                _db["Patient_Clinical_Info"]
            else
                Dict{String, Any}()
            end
            
            prof = get(info, "Profile", "")
            p_idx = findfirst(==(prof), menu_profile.options[])
            if p_idx !== nothing; menu_profile.i_selected[] = p_idx; menu_profile.selection[] = prof; end
            
            rad = get(info, "Radioligand", "")
            r_idx = findfirst(==(rad), menu_radioligand.options[])
            if r_idx !== nothing; menu_radioligand.i_selected[] = r_idx; menu_radioligand.selection[] = rad; end
            
            ind = get(info, "Indication", "")
            idx = findfirst(==(ind), menu_indication.options[])
            menu_indication.i_selected[] = idx !== nothing ? idx : 1
            
            tb_psa.stored_string[] = get(info, "PSA", "")
            tb_psa_dt.stored_string[] = get(info, "PSADoublingTime", "")
            
            gl = get(info, "Gleason", "")
            g_idx = findfirst(==(gl), menu_gleason.options[])
            menu_gleason.i_selected[] = g_idx !== nothing ? g_idx : 1
            
            tb_tnm.stored_string[] = get(info, "TNMStage", "")
            
            p_str = get(info, "PriorTherapies", "")
            empty!(active_prior_therapies)
            for item in split(p_str, ",")
                s = strip(item)
                !isempty(s) && push!(active_prior_therapies, s)
            end
            btn_tx_rpe.buttoncolor[]   = ("RPE (Surg)" in active_prior_therapies) ? ACCENT : BG_PNL
            btn_tx_rt.buttoncolor[]    = ("Radiation" in active_prior_therapies) ? ACCENT : BG_PNL
            btn_tx_adt.buttoncolor[]   = ("ADT" in active_prior_therapies) ? ACCENT : BG_PNL
            btn_tx_arsi.buttoncolor[]  = ("AR-Inhib" in active_prior_therapies) ? ACCENT : BG_PNL
            btn_tx_chemo.buttoncolor[] = ("Chemotherapy" in active_prior_therapies) ? ACCENT : BG_PNL
            btn_tx_lu.buttoncolor[]    = ("177Lu-PSMA" in active_prior_therapies) ? ACCENT : BG_PNL
            btn_tx_bone.buttoncolor[]  = ("Bone Protect" in active_prior_therapies) ? ACCENT : BG_PNL
            btn_tx_none.buttoncolor[]  = ("None / Naive" in active_prior_therapies) ? ACCENT : BG_PNL
            
            # Restore Clinical Context toggles
            cc_str = get(info, "ClinicalContext", "")
            empty!(active_clinical_context)
            for item in split(cc_str, " | ")
                s = strip(item)
                !isempty(s) && push!(active_clinical_context, s)
            end
            for (short_lbl, full_name) in _CC_ITEMS
                if haskey(cc_buttons, short_lbl)
                    cc_buttons[short_lbl].buttoncolor[] = (full_name in active_clinical_context) ? ACCENT : BG_PNL
                end
            end
            
            tb_clinical_notes.stored_string[] = get(info, "ClinicalNotes", "")

            # Restore provenance tracking
            empty!(field_provenance)
            saved_prov = get(info, "FieldProvenance", nothing)
            if saved_prov isa Dict
                for (k, v) in saved_prov
                    field_provenance[string(k)] = string(v)
                end
            end
            extract_status_text[] = ""
        finally
            is_syncing_clinical[] = false
        end
    end
    
    # Load clinical info for initial time point
    load_clinical_info_for_tp!(_MEH.current_tp_index[])
    
    # Reload clinical info when the async DB loader populates lesion_db
    on(lesion_db) do _
        (_is_autosaving[] || _is_applying_state[]) && return
        try load_clinical_info_for_tp!(_MEH.current_tp_index[]) catch; end
    end
    
    end_section!(sec_clinical)

    # ── All Annotation Fields (single section, like Slicer extension) ─────────
    field_widgets = Dict{String, Any}()
    q_row_indices = Dict{String, Vector{Int}}()
    q_add_rows = Dict{String, Int}()
    add_opt_buttons = Dict{String, Any}()
    all_metadata_rows = Int[]
    
    schema_dict = Dict(q.short => q for q in schema)
    
    # All fields in order, grouped by visual sub-headers
    metadata_groups = [
        "Identification" => [
            "Lesion tracking name?",
            "Anatomic Location",
            "Anatomical Sublocation"
        ],
        "Morphology" => [
            "Inner Texture / Density / Attenuation",
            "Border and Margin",
            "Lesion Shape",
            "Lesion Orientation",
            "Macroscopic Pattern",
            "Relation to Bone Marrow (Surrounding Changes Part A)",
            "Periosteal Reaction (Surrounding Changes Part B)",
            "Other Structural & Soft Tissue Changes (Surrounding Changes Part C)"
        ],
        "Clinical Context" => [
            "SUV max",
            "SUV mean",
            "SUV Quantitative Metrics & References"
        ],
        "PRIMARY Score" => [
            "PRIMARY score pattern?"
        ],
        "Assessment" => [
            "PSMA-RADS 2.0",
            "Alternative Hypothesis (False Positive)",
            "Certainty"
        ],
        "Reporting" => [
            "Comment"
        ]
    ]

    # (set_row_visible! defined above at L1500)

    section_headers = Dict{String, Int}()
    
    # Load & persist custom options from active/init HDF5 and existing lesion annotations
    custom_opts_db = _sync_case_custom_options!(init_h5, lesion_db[])
    
    # Registration QC section
    sec_reg_qc = begin_section!("Registration QC"; default_open=false)
    reg_r1 = nr!()
    Label(g[reg_r1, 1], "Reg QC:", fontsize = 10, color = LBL_FG, halign = :left)
    menu_reg_qc = Menu(g[reg_r1, 2:3],
        options = ["UNREVIEWED", "GOOD", "QUESTIONABLE", "LOCAL_ADJUSTED", "POOR_MANUAL_MATCH", "FAILED_NOT_EVALUABLE"],
        default = "UNREVIEWED", fontsize = 10); _register_menu!(menu_reg_qc)
    btn_flag_reg = Button(g[reg_r1, 4], label = "Flag", buttoncolor = RGBf(0.8, 0.4, 0.2), labelcolor = TXT, fontsize = 10)
    rowsize!(g, reg_r1, Fixed(28)); register_fixed_row!(reg_r1, 28)
    
    reg_r2 = nr!()
    tb_reg_comment = styled_textbox(g[reg_r2, 1:4], placeholder="Registration notes...", fontsize=10)
    rowsize!(g, reg_r2, Fixed(28)); register_fixed_row!(reg_r2, 28)
    
    _lmw_observables[:reg_qc_status] = menu_reg_qc.selection
    
    on(menu_reg_qc.selection) do val
        if val !== nothing
            put!(channel, SetRegistrationQCEvent(String(val)))
            try trigger_autosave() catch; end
        end
    end
    
    on(btn_flag_reg.clicks) do _
        put!(channel, FlagRegistrationEvent())
        menu_reg_qc.selection[] = "QUESTIONABLE"
        try trigger_autosave() catch; end
    end
    
    on(tb_reg_comment.stored_string) do _
        try trigger_autosave() catch; end
    end
    
    end_section!(sec_reg_qc)

    # Single collapsible section for all metadata
    sec_meta = begin_section!("Lesion Metadata"; default_open=true)
    is_meta_open, meta_start_row, meta_header_r, meta_btn, _ = sec_meta
    push!(all_metadata_rows, meta_header_r)
    
    # --- Scientific Workflow & Key Image ---
    wf_r = nr!()
    wf_subgrid = GridLayout(g[wf_r, 1:4], tellwidth = false)
    btn_accept = Button(wf_subgrid[1, 1], label = "Accept", buttoncolor = GRN, labelcolor = TXT, fontsize = 10)
    btn_reject = Button(wf_subgrid[1, 2], label = "Reject", buttoncolor = RGBf(0.8, 0.2, 0.2), labelcolor = TXT, fontsize = 10)
    btn_correct = Button(wf_subgrid[1, 3], label = "Correct", buttoncolor = RGBf(0.8, 0.8, 0.2), labelcolor = TXT, fontsize = 10)
    btn_export = Button(wf_subgrid[1, 4], label = "Export", buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 10)
    btn_validate = Button(wf_subgrid[1, 5], label = "Validate", buttoncolor = RGBf(0.2, 0.4, 0.8), labelcolor = TXT, fontsize = 10)
    btn_qc = Button(wf_subgrid[1, 6], label = "Case QC", buttoncolor = RGBf(0.6, 0.2, 0.8), labelcolor = TXT, fontsize = 10)
    rowsize!(g, wf_r, Fixed(28)); register_fixed_row!(wf_r, 28)
    push!(all_metadata_rows, wf_r)

    val_r = nr!()
    lbl_val_status = Label(g[val_r, 1:4], "", fontsize = 10, color = RGBf(0.8, 0.8, 0.2), halign = :left, justification = :left, word_wrap=true)
    rowsize!(g, val_r, Fixed(60)); register_fixed_row!(val_r, 60)
    push!(all_metadata_rows, val_r)

    state_r = nr!()
    Label(g[state_r, 1], "State:", fontsize = 10, color = LBL_FG, halign = :right)
    menu_obs_state = Menu(g[state_r, 2], options = ["UNREVIEWED", "ACCEPTED", "REJECTED", "CORRECTED", "UNCERTAIN", "NEW", "RESOLVED"], fontsize = 10); _register_menu!(menu_obs_state)
    btn_star = Button(g[state_r, 3:4], label = "☆ Key Image", buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 10)
    rowsize!(g, state_r, Fixed(28)); register_fixed_row!(state_r, 28)
    push!(all_metadata_rows, state_r)
    # ----------------------------------------

    # Pre-declare variables that will be created inside the "Identification" group injection
    # (Julia if-blocks create local scope, so we need outer-scope declarations)
    local btn_type_prostate, btn_type_bone, btn_type_organ, btn_type_ln, btn_type_artifact
    local active_lesion_type, menu_base_anat, ba_all_opts, menu_side
    local anat_detail_label_r, btn_add_anat_rel, btn_refresh_anat
    local ANAT_RELATIONS, MAX_ANAT_ROWS
    local anat_row_indices, anat_rel_menus, anat_struct_menus, anat_rm_btns, anat_active_count
    local update_type_buttons
    local no_ct_toggle, lbl_suv_comparison, lbl_suv, lbl_match_analysis
    local menu_presets, btn_add_preset, preset_opts_obs, collect_state, apply_preset_to_active_lesion!

    # --- Presets Row ---
    preset_r = nr!()
    Label(g[preset_r, 1], "Preset:", fontsize = 10, color = LBL_FG, halign = :right)
    presets_dict = load_metadata_presets()
    preset_opts = vcat(["- select preset -"], sort(collect(keys(presets_dict))))
    preset_opts_obs = Observable(preset_opts)
    menu_presets = searchable_menu(g, preset_r, 2:3, options = preset_opts_obs, default = 1, fontsize = 10)
    btn_add_preset = Button(g[preset_r, 4], label = "+ Preset", buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 10)
    rowsize!(g, preset_r, Fixed(28)); register_fixed_row!(preset_r, 28)
    push!(all_metadata_rows, preset_r)
    add_opt_buttons["__PRESET__"] = btn_add_preset

    # Inline expandable row for saving the current lesion's metadata as a new preset
    preset_save_r = nr!()
    push!(all_metadata_rows, preset_save_r)
    preset_subgrid = GridLayout(g[preset_save_r, 2:4], tellwidth = false, tellheight = false)
    tb_new_preset = styled_textbox(preset_subgrid[1, 1]; placeholder = "Preset name (e.g. Left Lacrimal)...", fontsize = 10, tellwidth = false, tellheight = false)
    btn_save_preset = Button(preset_subgrid[1, 2], label = "Save", buttoncolor = RGBf(0.15, 0.45, 0.2), labelcolor = :white, fontsize = 10, width = 45, tellheight = false)
    btn_cancel_preset = Button(preset_subgrid[1, 3], label = "✕", buttoncolor = RGBf(0.4, 0.2, 0.2), labelcolor = :white, fontsize = 10, width = 25, tellheight = false)
    colsize!(preset_subgrid, 2, Fixed(45))
    colsize!(preset_subgrid, 3, Fixed(25))
    rowsize!(g, preset_save_r, Fixed(0)); register_fixed_row!(preset_save_r, 0)
    tb_new_preset.blockscene.visible[] = false
    btn_save_preset.blockscene.visible[] = false
    btn_cancel_preset.blockscene.visible[] = false
    _set_widget_visible!(preset_subgrid, false)
    _row_visibility_state[preset_save_r] = false

    _preset_add_row_open = Ref(false)
    _custom_add_row_open[preset_save_r] = _preset_add_row_open

    function _close_preset_add_row!()
        _preset_add_row_open[] = false
        _row_fixed_heights[preset_save_r] = 0
        delete!(_row_visibility_state, preset_save_r)
        set_row_visible!(preset_save_r, false)
        _set_widget_visible!(preset_subgrid, false)
        tb_new_preset.blockscene.visible[] = false
        btn_save_preset.blockscene.visible[] = false
        btn_cancel_preset.blockscene.visible[] = false
        tb_new_preset.displayed_string[] = ""
        tb_new_preset.stored_string[] = ""
        tb_new_preset.focused[] = false
    end
    _custom_add_row_closers[preset_save_r] = _close_preset_add_row!

    function _commit_new_preset!()
        raw_val = strip(tb_new_preset.displayed_string[])
        isempty(raw_val) && (raw_val = strip(tb_new_preset.stored_string[]))
        if !isempty(raw_val)
            val_str = String(raw_val)
            cur_st = collect_state()
            add_metadata_preset!(val_str, cur_st)
            
            p_dict = load_metadata_presets()
            updated_opts = vcat(["- select preset -"], sort(collect(keys(p_dict))))
            preset_opts_obs[] = updated_opts
            if !(val_str in menu_presets.options[])
                menu_presets.options[] = updated_opts
            end
            _set_menu_selection_string!(menu_presets, val_str)
            
            _close_preset_add_row!()
            g.block_updates = false
            try
                _invalidate_row_cache!()
                try
                    Makie.GridLayoutBase.update!(fig.layout)
                catch
                    Makie.GridLayoutBase.update!(g)
                end
                _cache_widget_bboxes!()
            finally
                g.block_updates = true
                _scroll_offset_px[] = clamp(_scroll_offset_px[], 0.0f0, _max_scroll_px[])
                _apply_scroll!(_scroll_offset_px[])
            end
        end
    end

    on(btn_add_preset.clicks) do _
        if _preset_add_row_open[]
            _close_preset_add_row!()
        else
            _close_all_add_rows!()
            _preset_add_row_open[] = true
            _row_fixed_heights[preset_save_r] = 28
            set_row_visible!(preset_save_r, true)
            _set_widget_visible!(preset_subgrid, true)
            tb_new_preset.blockscene.visible[] = true
            btn_save_preset.blockscene.visible[] = true
            btn_cancel_preset.blockscene.visible[] = true
            tb_new_preset.focused[] = true
        end
        g.block_updates = false
        try
            _invalidate_row_cache!()
            Makie.GridLayoutBase.update!(g)
            _cache_widget_bboxes!()
        finally
            g.block_updates = true
            _apply_scroll!(_scroll_offset_px[])
        end
    end

    on(btn_save_preset.clicks) do _
        _commit_new_preset!()
    end

    on(btn_cancel_preset.clicks) do _
        _close_preset_add_row!()
        g.block_updates = false
        try
            _invalidate_row_cache!()
            Makie.GridLayoutBase.update!(g)
            _cache_widget_bboxes!()
        finally
            g.block_updates = true
            _apply_scroll!(_scroll_offset_px[])
        end
    end

    on(tb_new_preset.stored_string) do _
        _commit_new_preset!()
    end

    # ── Shared tooltip row — shows field description when user opens a dropdown ──
    # Height is always Fixed(18) to avoid layout reflow when showing/hiding.
    # Only the label text changes — no rowsize!, no grid update needed.
    _tooltip_row = nr!()
    push!(all_metadata_rows, _tooltip_row)
    _tooltip_obs = Observable("")
    _tooltip_lbl = Label(g[_tooltip_row, 1:4], _tooltip_obs,
        fontsize = 8, color = RGBf(0.55, 0.65, 0.85),
        halign = :left, tellwidth = false, word_wrap = true)
    rowsize!(g, _tooltip_row, Fixed(18)); register_fixed_row!(_tooltip_row, 18)
    _tooltip_timer = Ref{Any}(nothing)
    _tooltip_field_descs = Dict{String, String}()  # field_short => description

    function _show_field_tooltip!(field_short::String)
        desc = get(_tooltip_field_descs, field_short, "")
        isempty(desc) && return
        _tooltip_obs[] = "ℹ $field_short: $desc"
        # No layout changes needed — tooltip row has a permanent Fixed(18) height.
        # Just updating the Observable text is enough; Makie will re-render the Label.
        # Auto-hide text after 4 seconds
        _tooltip_timer[] = @async begin
            sleep(4.0)
            _tooltip_obs[] = ""
        end
    end

    for (group_title, q_list) in metadata_groups
        # Sub-headers removed for compactness — field names are descriptive enough

        for sq in q_list
            q = get(schema_dict, sq, nothing)
            if q === nothing
                q = QuestionDef(sq, sq, String[], ["General"], "both", "")
            end

            # ── Combined row: SUV mean & PSMA-RADS 2.0 share a row with SUV max ──
            if q.short == "SUV mean" && haskey(field_widgets, "SUV max")
                suv_max_row = first(q_row_indices["SUV max"])
                tb_mean = Textbox(g[suv_max_row, 3],
                    placeholder = "mean: 0.0",
                    fontsize = 10,
                    textcolor = RGBf(0.9, 0.9, 0.9),
                    boxcolor = RGBf(0.15, 0.15, 0.18),
                    boxcolor_focused = RGBf(0.2, 0.2, 0.25),
                    bordercolor = RGBf(0.3, 0.3, 0.35),
                    bordercolor_focused = RGBf(0.4, 0.5, 0.9))
                field_widgets["SUV mean"] = tb_mean
                q_row_indices["SUV mean"] = q_row_indices["SUV max"]  # same rows
                on(tb_mean.focused) do f; f && _show_field_tooltip!("SUV mean"); end
                continue  # skip normal row creation
            end

            if q.short == "PSMA-RADS 2.0" && haskey(field_widgets, "SUV max")
                suv_max_row = first(q_row_indices["SUV max"])
                tb_rads = Textbox(g[suv_max_row, 4],
                    placeholder = "RADS: Pending...",
                    fontsize = 10,
                    textcolor = RGBf(0.9, 0.9, 0.9),
                    boxcolor = RGBf(0.15, 0.15, 0.18),
                    boxcolor_focused = RGBf(0.2, 0.2, 0.25),
                    bordercolor = RGBf(0.3, 0.3, 0.35),
                    bordercolor_focused = RGBf(0.4, 0.5, 0.9))
                field_widgets["PSMA-RADS 2.0"] = tb_rads
                q_row_indices["PSMA-RADS 2.0"] = q_row_indices["SUV max"]  # same rows
                on(tb_rads.focused) do f; f && _show_field_tooltip!("PSMA-RADS 2.0"); end
                continue  # skip normal row creation
            end

            q_r = nr!()
            push!(all_metadata_rows, q_r)
            q_rows = Int[q_r]

            display_lbl = get(DISPLAY_LABEL_OVERRIDES, q.short, q.short)
            # Store description for tooltip display; show "ℹ" suffix if description exists
            has_desc = !isempty(q.full) && q.full != q.short
            if has_desc
                _tooltip_field_descs[q.short] = q.full
            end
            lbl_text = has_desc ? display_lbl * " ℹ:" : display_lbl * ":"
            # SUV max row combines SUV max, SUV mean, and PSMA-RADS 2.0
            if q.short == "SUV max"
                lbl_text = "SUV / RADS ℹ:"
                desc_combined = "SUV max: Maximum SUV value. SUV mean: Mean SUV across voxels. PSMA-RADS: Assessment score (1-5)."
                _tooltip_field_descs["SUV max"] = desc_combined
                _tooltip_field_descs["SUV mean"] = desc_combined
                _tooltip_field_descs["PSMA-RADS 2.0"] = desc_combined
            end
            Label(g[q_r, 1], lbl_text,
                fontsize = 10, color = has_desc ? RGBf(0.55, 0.65, 0.85) : LBL_FG,
                halign = :right, tellwidth = false)

            if isempty(q.options)
                if q.short == "Comment"
                    # Comment field: bigger, with visible text on dark-themed background
                    tb = Textbox(g[q_r, 2:4],
                        placeholder = "Free-text clinical notes...",
                        fontsize = 10,
                        textcolor = RGBf(0.95, 0.95, 0.95),
                        textcolor_placeholder = RGBf(0.5, 0.5, 0.5),
                        boxcolor = RGBf(0.15, 0.15, 0.18),
                        boxcolor_focused = RGBf(0.2, 0.2, 0.25),
                        boxcolor_hover = RGBf(0.18, 0.18, 0.22),
                        bordercolor = RGBf(0.3, 0.3, 0.35),
                        bordercolor_focused = RGBf(0.4, 0.5, 0.9),
                        cursorcolor = RGBf(0.9, 0.9, 0.9))
                    rowsize!(g, q_r, Fixed(80)); register_fixed_row!(q_r, 80)
                else
                    # SUV max takes column 2 (SUV mean is col 3, PSMA-RADS is col 4)
                    tb_cols = (q.short == "SUV max") ? 2 : (2:4)
                    tb_ph = (q.short == "SUV max") ? "max: 0.0" : (isempty(q.default_answer) ? "..." : q.default_answer)
                    tb = Textbox(g[q_r, tb_cols],
                        placeholder = tb_ph,
                        fontsize = 10,
                        textcolor = RGBf(0.9, 0.9, 0.9),
                        boxcolor = RGBf(0.15, 0.15, 0.18),
                        boxcolor_focused = RGBf(0.2, 0.2, 0.25),
                        bordercolor = RGBf(0.3, 0.3, 0.35),
                        bordercolor_focused = RGBf(0.4, 0.5, 0.9))
                    rowsize!(g, q_r, Fixed(28)); register_fixed_row!(q_r, 28)
                end
                field_widgets[q.short] = tb
                if has_desc
                    let _q_short = q.short
                        on(tb.focused) do f
                            f && _show_field_tooltip!(_q_short)
                        end
                    end
                end
            elseif length(q.options) >= 1 && q.options[1] == "slider"
                # Slider widget (e.g., Certainty: 0-10)
                range_min = length(q.options) >= 2 ? parse(Int, q.options[2]) : 0
                range_max = length(q.options) >= 3 ? parse(Int, q.options[3]) : 10
                def_val = isempty(q.default_answer) ? range_max : parse(Int, q.default_answer)
                cert_sl = Slider(g[q_r, 2:3], range = range_min:range_max, startvalue = def_val,
                    color_active = ACCENT, color_inactive = RGBf(0.3, 0.3, 0.35))
                lbl_val = Label(g[q_r, 4], @lift(string($(cert_sl.value))),
                    fontsize = 12, color = TXT, halign = :center)
                rowsize!(g, q_r, Fixed(28)); register_fixed_row!(q_r, 28)
                field_widgets[q.short] = cert_sl
            else
                # Inject saved custom options into dropdown (without duplicating built-ins)
                saved_opts = _canonical_field_options(custom_opts_db, q.short, q.options)
                all_opts = String["- select -"]
                for item in q.options
                    !(item in all_opts) && push!(all_opts, item)
                end
                for item in saved_opts
                    !(item in all_opts) && push!(all_opts, item)
                end
                opts_obs = Observable(all_opts)
                schema_opts_obs[q.short] = opts_obs
                schema_builtin_opts[q.short] = copy(q.options)
                def_idx = 1
                if q.short == "Radioligand Type"
                    ga_idx = findfirst(==("68Ga-PSMA-11"), all_opts)
                    def_idx = ga_idx !== nothing ? ga_idx : 2
                elseif !isempty(q.default_answer)
                    d_idx = findfirst(==(q.default_answer), all_opts)
                    def_idx = d_idx !== nothing ? d_idx : 1
                end
                m = searchable_menu(g, q_r, 2:3, options = opts_obs, default = def_idx, fontsize = 10)
                btn_add_opt = Button(g[q_r, 4], label = "+", buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 10)
                rowsize!(g, q_r, Fixed(28)); register_fixed_row!(q_r, 28)
                field_widgets[q.short] = m
                add_opt_buttons[q.short] = btn_add_opt
                # Show tooltip when this menu opens
                if has_desc
                    let _q_short = q.short
                        on(m.is_open) do is_open
                            is_open && _show_field_tooltip!(_q_short)
                        end
                    end
                end

                # Inline expandable row for entering and persisting new custom options
                # Hidden by default; only shown when the user explicitly clicks the '+' button
                add_r = nr!()
                q_add_rows[q.short] = add_r
                add_subgrid = GridLayout(g[add_r, 2:4], tellwidth = false, tellheight = false)
                disp_name = get(DISPLAY_LABEL_OVERRIDES, q.short, q.short)
                tb_new_opt = styled_textbox(add_subgrid[1, 1]; placeholder = "New option for $(disp_name)...", fontsize = 10, tellwidth = false, tellheight = false)
                btn_save_opt = Button(add_subgrid[1, 2], label = "Save", buttoncolor = RGBf(0.15, 0.45, 0.2), labelcolor = :white, fontsize = 10, width = 45, tellheight = false)
                btn_cancel_opt = Button(add_subgrid[1, 3], label = "✕", buttoncolor = RGBf(0.4, 0.2, 0.2), labelcolor = :white, fontsize = 10, width = 25, tellheight = false)
                colsize!(add_subgrid, 2, Fixed(45))
                colsize!(add_subgrid, 3, Fixed(25))
                rowsize!(g, add_r, Fixed(0)); register_fixed_row!(add_r, 0)
                tb_new_opt.blockscene.visible[] = false
                btn_save_opt.blockscene.visible[] = false
                btn_cancel_opt.blockscene.visible[] = false
                _set_widget_visible!(add_subgrid, false)
                _row_visibility_state[add_r] = false

                let q_name = q.short, menu_w = m, obs = opts_obs, tb = tb_new_opt, b_save = btn_save_opt, b_cancel = btn_cancel_opt, ar = add_r, sub = add_subgrid
                    _add_row_open = Ref(false)
                    _suppress_opt_commit = Ref(false)
                    _custom_add_row_open[ar] = _add_row_open

                    function _close_add_row!()
                        _add_row_open[] = false
                        _row_fixed_heights[ar] = 0
                        delete!(_row_visibility_state, ar)
                        set_row_visible!(ar, false)
                        _set_widget_visible!(sub, false)
                        tb.blockscene.visible[] = false
                        b_save.blockscene.visible[] = false
                        b_cancel.blockscene.visible[] = false
                        _suppress_opt_commit[] = true
                        try
                            try
                                et = getfield(tb, :editor)
                                if et !== nothing && hasproperty(et, :cursors)
                                    et.cursors[] = [Makie.EditCursor(0)]
                                end
                            catch; end
                            tb.displayed_string[] = ""
                            tb.stored_string[] = ""
                        finally
                            _suppress_opt_commit[] = false
                        end
                        tb.focused[] = false
                    end
                    _custom_add_row_closers[ar] = _close_add_row!

                    function _commit_new_opt!()
                        _suppress_opt_commit[] && return
                        !_add_row_open[] && return
                        raw_val = strip(tb.displayed_string[])
                        isempty(raw_val) && (raw_val = strip(tb.stored_string[]))
                        if !isempty(raw_val)
                            val_str = String(raw_val)
                            # Persist custom option globally across runs
                            add_global_custom_option(q_name, val_str)
                            alias_name = get(DISPLAY_LABEL_OVERRIDES, q_name, "")
                            !isempty(alias_name) && add_global_custom_option(alias_name, val_str)
                            
                            # Add to Observable options
                            cur_opts = copy(obs[])
                            if !(val_str in cur_opts)
                                push!(cur_opts, val_str)
                                obs[] = cur_opts
                            end
                            
                            # Add to Menu options and select it
                            if !(val_str in menu_w.options[])
                                menu_w.options[] = vcat(menu_w.options[], [val_str])
                            end
                            idx = findfirst(==(val_str), menu_w.options[])
                            if idx !== nothing
                                menu_w.i_selected[] = idx
                            end
                            _set_menu_selection_string!(menu_w, val_str)
                            trigger_autosave()
                            
                            _close_add_row!()
                            g.block_updates = false
                            try
                                _invalidate_row_cache!()
                                Makie.GridLayoutBase.update!(g)
                                _cache_widget_bboxes!()
                            finally
                                g.block_updates = true
                                _apply_scroll!(_scroll_offset_px[])
                            end
                        end
                    end

                    on(btn_add_opt.clicks) do _
                        typed_prompt = menu_w.prompt[]
                        val_from_filter = startswith(typed_prompt, "Filter: ") ? strip(typed_prompt[9:end]) : ""
                        last_filter = get(_last_menu_filter_text, objectid(menu_w), "")
                        delete!(_last_menu_filter_text, objectid(menu_w))
                        prefill = !isempty(val_from_filter) && val_from_filter != "Select..." ? val_from_filter : last_filter
                        
                        opened_now = false
                        if !_add_row_open[]
                            _close_all_add_rows!()
                            _add_row_open[] = true
                            opened_now = true
                            _row_fixed_heights[ar] = 28
                            delete!(_row_visibility_state, ar)
                            set_row_visible!(ar, true)
                            _set_widget_visible!(sub, true)
                            tb.blockscene.visible[] = true
                            b_save.blockscene.visible[] = true
                            b_cancel.blockscene.visible[] = true
                            _suppress_opt_commit[] = true
                            try
                                try
                                    et = getfield(tb, :editor)
                                    if et !== nothing && hasproperty(et, :cursors)
                                        et.cursors[] = [Makie.EditCursor(0)]
                                    end
                                catch; end
                                # Populate only displayed_string (NEVER stored_string, which would auto-commit & close!)
                                tb.displayed_string[] = isempty(prefill) ? "" : String(prefill)
                            finally
                                _suppress_opt_commit[] = false
                            end
                        else
                            _close_add_row!()
                        end
                        g.block_updates = false
                        try
                            _invalidate_row_cache!()
                            Makie.GridLayoutBase.update!(g)
                            _cache_widget_bboxes!()
                        finally
                            g.block_updates = true
                            _apply_scroll!(_scroll_offset_px[])
                        end
                        if opened_now
                            tb.focused[] = true
                        end
                    end

                    on(b_save.clicks) do _
                        _commit_new_opt!()
                    end
                    on(tb.stored_string) do _
                        (_suppress_opt_commit[] || !_add_row_open[]) && return
                        _commit_new_opt!()
                    end
                    on(b_cancel.clicks) do _
                        _close_add_row!()
                        g.block_updates = false
                        try
                            _invalidate_row_cache!()
                            Makie.GridLayoutBase.update!(g)
                            _cache_widget_bboxes!()
                        finally
                            g.block_updates = true
                            _apply_scroll!(_scroll_offset_px[])
                        end
                    end
                end
            end

            # Descriptions now shown as tooltips (via shared _tooltip_row) — no dedicated rows needed
            q_row_indices[q.short] = q_rows
        end
        
        # ── After "Identification" group: inject Type Buttons + Anatomy ──────
        if group_title == "Identification"
            # Type buttons row
            lt_r = nr!()
            push!(all_metadata_rows, lt_r)
            lt_subgrid = GridLayout(g[lt_r, 1:4], tellwidth = false)
            btn_type_prostate = Button(lt_subgrid[1, 1], label = "Prostate",   buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 10)
            btn_type_bone     = Button(lt_subgrid[1, 2], label = "Bone Meta",  buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 10)
            btn_type_organ    = Button(lt_subgrid[1, 3], label = "Organ Meta", buttoncolor = ACCENT, labelcolor = TXT, fontsize = 10)
            btn_type_ln       = Button(lt_subgrid[1, 4], label = "Lymph Node", buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 10)
            btn_type_artifact = Button(lt_subgrid[1, 5], label = "Artifact",   buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 10)
            rowsize!(g, lt_r, Fixed(28)); register_fixed_row!(lt_r, 28)
            
            active_lesion_type = Observable("Organ Meta")
            _last_bone_state = Ref(false)
            
            function update_type_buttons(t)
                norm_t = (t == "Artifact" || t == "Technical Artifact") ? "Technical Artifact" :
                         (t == "Lymph Node" || t == "Lymph Node Meta") ? "Lymph Node Meta" : t
                _close_all_add_rows!()
                active_lesion_type[] = norm_t
                btn_type_prostate.buttoncolor[] = (norm_t == "Prostate") ? ACCENT : BG_PNL
                btn_type_bone.buttoncolor[]     = (norm_t == "Bone Meta") ? ACCENT : BG_PNL
                btn_type_organ.buttoncolor[]    = (norm_t == "Organ Meta") ? ACCENT : BG_PNL
                btn_type_ln.buttoncolor[]       = (norm_t == "Lymph Node Meta") ? ACCENT : BG_PNL
                btn_type_artifact.buttoncolor[] = (norm_t == "Technical Artifact") ? ACCENT : BG_PNL
                
                is_bone = (norm_t == "Bone Meta")
                # Only send bone mask event if visibility actually changes (avoids ~580ms re-render)
                if is_bone != _last_bone_state[]
                    _last_bone_state[] = is_bone
                    if _MEH.PERF_LOG[]; println("Lesion type '$norm_t' -> ShowBoneMaskEvent($is_bone)"); flush(stdout); end
                    put!(channel, ShowBoneMaskEvent(is_bone))
                end
            end
            
            # Register type buttons and refresh anatomy in add_opt_buttons for click protection
            add_opt_buttons["__TYPE_PROSTATE__"] = btn_type_prostate
            add_opt_buttons["__TYPE_BONE__"]     = btn_type_bone
            add_opt_buttons["__TYPE_ORGAN__"]    = btn_type_organ
            add_opt_buttons["__TYPE_LN__"]       = btn_type_ln
            add_opt_buttons["__TYPE_ARTIFACT__"] = btn_type_artifact
            
            # Refresh Anatomy button — re-runs live atlas lookup, overriding stale cached values
            refresh_anat_r = nr!()
            push!(all_metadata_rows, refresh_anat_r)
            btn_refresh_anat = Button(g[refresh_anat_r, 1:4], label = "Refresh Anatomy",
                buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 10)
            rowsize!(g, refresh_anat_r, Fixed(24)); register_fixed_row!(refresh_anat_r, 24)
            add_opt_buttons["__REFRESH_ANAT__"] = btn_refresh_anat
            
            # Base Anatomy (filterable Menu) + Side
            ba_r = nr!()
            push!(all_metadata_rows, ba_r)
            Label(g[ba_r, 1], "Anatomy:", fontsize = 10, color = LBL_FG, halign = :right)
            ba_all_opts = Observable(String[""; anatomy_ontology])
            menu_base_anat = searchable_menu(g, ba_r, 2:3, options = ba_all_opts, fontsize = 10)
            menu_side = Menu(g[ba_r, 4], options = ["", "Right", "Left", "NA"], default = "", fontsize = 10); _register_menu!(menu_side)
            rowsize!(g, ba_r, Fixed(28)); register_fixed_row!(ba_r, 28)
            
            # Anatomical Details (OntologyBuilder-style rows)
            anat_detail_label_r = nr!()
            push!(all_metadata_rows, anat_detail_label_r)
            Label(g[anat_detail_label_r, 1:3], "Anatomical Details:", fontsize = 10, color = LBL_FG, halign = :left, tellwidth = false)
            btn_add_anat_rel = Button(g[anat_detail_label_r, 4], label = "+ Row",
                buttoncolor = GRN, labelcolor = TXT, fontsize = 10)
            rowsize!(g, anat_detail_label_r, Fixed(24)); register_fixed_row!(anat_detail_label_r, 24)
            add_opt_buttons["__ADD_ANAT_ROW__"] = btn_add_anat_rel
            
            ANAT_RELATIONS = ["", "Inside / Contained In", "Surrounded By", "Adjacent To",
                "Anterior To", "Posterior To", "Superior To", "Inferior To",
                "Deep To", "Superficial To", "Lateral To", "Medial To", "Left To", "Right To",
                "Proximal To", "Distal To", "Between"]
            MAX_ANAT_ROWS = 6
            
            # Pre-allocate rows (all hidden by default)
            anat_row_indices = Int[]
            anat_rel_menus = Menu[]
            anat_struct_menus = Menu[]
            anat_rm_btns = Button[]
            anat_active_count = Observable(0)
            
            for i in 1:MAX_ANAT_ROWS
                ar = nr!()
                push!(anat_row_indices, ar)
                push!(all_metadata_rows, ar)
                register_fixed_row!(ar, 28)
                rel_m = searchable_menu(g, ar, 1, options = ANAT_RELATIONS, fontsize = 10)
                struct_opts_i = Observable(String[""; anatomy_ontology])
                struct_m = searchable_menu(g, ar, 2:3, options = struct_opts_i, fontsize = 10)
                rm_btn = Button(g[ar, 4], label = "-", buttoncolor = RED_BTN, labelcolor = TXT, fontsize = 10, width = 30)
                push!(anat_rel_menus, rel_m)
                push!(anat_struct_menus, struct_m)
                push!(anat_rm_btns, rm_btn)
                add_opt_buttons["__RM_ANAT_$(i)__"] = rm_btn
                # Hide by default — zero height AND zero rowgap to eliminate phantom spacing
                rowsize!(g, ar, Fixed(0))
                try; rowgap!(g, ar, 0); catch; end  # gap may not exist yet if ar is the last row
                rel_m.blockscene.visible[] = false
                struct_m.blockscene.visible[] = false
                rm_btn.blockscene.visible[] = false
                
                # Remove button
                let idx = i
                    on(rm_btn.clicks) do _
                        n = anat_active_count[]
                        n <= 0 && return
                        for j in idx:(n-1)
                            sel_rel = anat_rel_menus[j+1].selection[]
                            sel_struct = anat_struct_menus[j+1].selection[]
                            _set_menu_selection_string!(anat_rel_menus[j], sel_rel === nothing ? "" : string(sel_rel))
                            _set_menu_selection_string!(anat_struct_menus[j], sel_struct === nothing ? "" : string(sel_struct))
                        end
                        _set_menu_selection_string!(anat_rel_menus[n], "")
                        _set_menu_selection_string!(anat_struct_menus[n], "")
                        anat_active_count[] = n - 1
                        trigger_autosave()
                    end
                end
            end
            
            # Show/hide rows based on active count
            on(anat_active_count) do n
                g.block_updates = false
                try
                    for i in 1:MAX_ANAT_ROWS
                        visible = (i <= n) && !cv_active[]
                        ar = anat_row_indices[i]
                        set_row_visible!(ar, visible)
                    end
                    _invalidate_row_cache!()
                    Makie.GridLayoutBase.update!(g)
                    _cache_widget_bboxes!()
                finally
                    g.block_updates = true
                    _apply_scroll!(_scroll_offset_px[])
                end
            end
            
            # Add row button
            on(btn_add_anat_rel.clicks) do _
                n = anat_active_count[]
                if n < MAX_ANAT_ROWS
                    anat_active_count[] = n + 1
                    trigger_autosave()
                end
            end
        end  # end "Identification" injection

        # Inject "No CT Correlate" toggle + SUV comparison after Identification
        if group_title == "Identification"
            ncc_r = nr!()
            push!(all_metadata_rows, ncc_r)
            no_ct_toggle = Toggle(g[ncc_r, 1], active = false, buttoncolor = ACCENT)
            Label(g[ncc_r, 2], "No CT Correlate", fontsize = 10, color = LBL_FG, halign = :left)
            rowsize!(g, ncc_r, Fixed(24)); register_fixed_row!(ncc_r, 24)
            add_opt_buttons["__NO_CT_TOGGLE__"] = no_ct_toggle
            
            suv_comparison_r = nr!()
            push!(all_metadata_rows, suv_comparison_r)
            lbl_suv_comparison = Label(g[suv_comparison_r, 1:4], "", fontsize = 9, color = GRN, halign = :left, tellwidth = false)
            lbl_suv = lbl_suv_comparison
            rowsize!(g, suv_comparison_r, Fixed(18)); register_fixed_row!(suv_comparison_r, 18)
            
            match_analysis_r = nr!()
            push!(all_metadata_rows, match_analysis_r)
            lbl_match_analysis = Label(g[match_analysis_r, 1:4], "", fontsize = 9, color = RGBf(0.6, 0.8, 1.0), halign = :left, tellwidth = false)
            rowsize!(g, match_analysis_r, Fixed(18)); register_fixed_row!(match_analysis_r, 18)
        end
    end
    
    # ── Deferred: zero out rowgaps for hidden anatomical detail rows ──────────
    # (During initial creation, some rows may have been the last row so rowgap! failed.
    # Now all rows exist, so we can safely set the gaps.)
    if @isdefined(anat_row_indices)
        for ar in anat_row_indices
            try; rowgap!(g, ar, 0); catch; end
        end
    end

    # ── RadLex Multi-Value Panel ──────────────────────────────────────────────
    Label(g[nr!(), 1:4], "-- RadLex Ontology Properties --", fontsize = 11, color = ACCENT, halign = :center, tellwidth = false)
    radlex_selected = Observable(String[])

    rl_r = nr!()
    Label(g[rl_r, 1], "Search:", fontsize = 10, color = LBL_FG, halign = :right)
    rl_search = styled_textbox(g[rl_r, 2:3]; placeholder = "type to filter RadLex terms...", fontsize = 10)
    btn_rl_add = Button(g[rl_r, 4], label = "+ Add",
        buttoncolor = GRN, labelcolor = TXT, fontsize = 10)

    radlex_opts = isempty(radlex) ? ["(none)"] : (length(radlex) > 200 ? radlex[1:200] : radlex)
    radlex_filtered = Observable(radlex_opts)
    rl_menu_r = r[1] + 1  # peek at next row number before nr!()
    rl_menu = Menu(g[nr!(), 1:4], options = radlex_filtered, fontsize = 10); _register_menu!(rl_menu)
    rowsize!(g, rl_menu_r, Fixed(28)); register_fixed_row!(rl_menu_r, 28)

    on(rl_search.stored_string) do txt
        t = _safe_strip(txt)
        if isempty(t)
            radlex_filtered[] = isempty(radlex) ? ["(none)"] : (length(radlex) > 200 ? radlex[1:200] : radlex)
        else
            tl = lowercase(t)
            hits = fts_search("radlex_fts", tl; limit=200)
            if isempty(hits)
                # Fallback to linear
                hits = filter(s -> occursin(tl, lowercase(s)), radlex)
            end
            radlex_filtered[] = isempty(hits) ? ["(none)"] : (length(hits) > 200 ? hits[1:200] : hits)
        end
    end
    on(btn_rl_add.clicks) do _
        sel = rl_menu.selection[]
        sel === nothing && return
        s = string(sel)
        cur = copy(radlex_selected[])
        s in cur || push!(cur, s)
        radlex_selected[] = cur
    end

    Label(g[nr!(), 1:4], "Selected RadLex terms:",
        fontsize = 10, color = LBL_FG, halign = :left, tellwidth = false)

    RL_SLOTS = 8
    rl_slot_row_start = r[1] + 1
    rl_labels = [Label(g[rl_slot_row_start + i - 1, 1:3], "",
                    fontsize = 10, color = TXT, halign = :left, tellwidth = false)
                 for i in 1:RL_SLOTS]
    rl_rm_btns = [Button(g[rl_slot_row_start + i - 1, 4], label = "x",
                    buttoncolor = RED_BTN, labelcolor = TXT, fontsize = 10, width = 30)
                  for i in 1:RL_SLOTS]
    # Initialize all slots as hidden (zero height)
    for i in 1:RL_SLOTS
        ar_rl = rl_slot_row_start + i - 1
        register_fixed_row!(ar_rl, 24)
        rowsize!(g, ar_rl, Fixed(0))
        rl_rm_btns[i].blockscene.visible[] = false
        rl_labels[i].blockscene.visible[] = false
        if ar_rl < r[1]
            rowgap!(g, ar_rl, 0)
        end
    end
    r[1] = rl_slot_row_start + RL_SLOTS - 1

    on(radlex_selected) do terms
        g.block_updates = false
        try
            for i in 1:RL_SLOTS
                ar_rl = rl_slot_row_start + i - 1
                vis = i <= length(terms)
                set_row_visible!(ar_rl, vis)
                if vis
                    rl_labels[i].text[] = terms[i]
                else
                    rl_labels[i].text[] = ""
                end
            end
            _invalidate_row_cache!()
            Makie.GridLayoutBase.update!(g)
            _cache_widget_bboxes!()
        finally
            g.block_updates = true
            _apply_scroll!(_scroll_offset_px[])
        end
    end
    for i in 1:RL_SLOTS
        on(rl_rm_btns[i].clicks) do _
            cur = copy(radlex_selected[])
            i <= length(cur) && deleteat!(cur, i)
            radlex_selected[] = cur
        end
    end

    

    # ── Custom Key-Value Fields ───────────────────────────────────────────────
    Label(g[nr!(), 1:4], "-- Custom Key-Value Fields --", fontsize = 11, color = ACCENT, halign = :center, tellwidth = false)
    custom_db = Observable(Dict{String,String}())

    ck_r = nr!()
    Label(g[ck_r, 1], "Key:", fontsize = 10, color = LBL_FG, halign = :right)
    ck_tb = styled_textbox(g[ck_r, 2]; placeholder = "field name", fontsize = 10)
    Label(g[ck_r, 3], "Value:", fontsize = 10, color = LBL_FG, halign = :right)
    cv_tb = styled_textbox(g[ck_r, 4]; placeholder = "value", fontsize = 10)

    btn_add_c = Button(g[nr!(), 4], label = "+ Add Custom Field",
        buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 10)
    on(btn_add_c.clicks) do _
        k = _safe_strip(ck_tb.stored_string[])
        v = _safe_strip(cv_tb.stored_string[])
        isempty(k) && return
        d = copy(custom_db[])
        d[k] = v
        custom_db[] = d
    end

    

    end_section!(sec_meta)

    # ── Radiological Report ──────────────────────────────────────────────────
    sec_report = begin_section!("Radiological Report"; default_open=true)

    current_dict_lang = Observable("EN")

    # ── 1. Original / Old Radiological Report (Input JSON / Vorbefund) ───────
    orig_hdr_r = nr!()
    btn_open_prior_win = Button(g[orig_hdr_r, 1:2], label="[Ctrl+R / F10] View Prior Report", buttoncolor=ACCENT, labelcolor=TXT, fontsize=10)
    lang_btn_en = Button(g[orig_hdr_r, 3], label="[EN] English", buttoncolor=GRN, labelcolor=TXT, fontsize=9)
    lang_btn_de = Button(g[orig_hdr_r, 4], label="[DE] Deutsch", buttoncolor=BG_PNL, labelcolor=TXT, fontsize=9)
    rowsize!(g, orig_hdr_r, Fixed(28)); register_fixed_row!(orig_hdr_r, 28)

    # Aliases for external compatibility
    btn_ai_en = lang_btn_en
    btn_ai_de = lang_btn_de

    orig_info_r = nr!()
    lbl_orig_info = Label(g[orig_info_r, 1:4], "Study: Initializing...", fontsize = 9, color = SUBTXT, halign = :left)
    rowsize!(g, orig_info_r, Fixed(18)); register_fixed_row!(orig_info_r, 18)

    orig_act_r = nr!()
    btn_copy_orig = Button(g[orig_act_r, 1], label="Copy", buttoncolor=BG_PNL, labelcolor=TXT, fontsize=9)
    btn_copy_to_anamnese = Button(g[orig_act_r, 2:3], label = "[->] Copy to Anamnese Notes", buttoncolor = BLU_BTN, labelcolor = TXT, fontsize = 9)
    btn_translate_orig = Button(g[orig_act_r, 4], label = "[T] Translate", buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 9)
    rowsize!(g, orig_act_r, Fixed(26)); register_fixed_row!(orig_act_r, 26)

    sem_flt_r = nr!()
    btn_semantic_filter = Button(g[sem_flt_r, 1:2], label = "[F] Semantic Filter: OFF", buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 9)
    lbl_semantic_filter = Label(g[sem_flt_r, 3:4], "Filter off", fontsize = 8, color = SUBTXT, halign = :left)
    rowsize!(g, sem_flt_r, Fixed(26)); register_fixed_row!(sem_flt_r, 26)

    function _ensure_semantic_filter_loaded!()
        if _MEH !== nothing && isdefined(_MEH, :semantic_mentioned_organs)
            if isempty(_MEH.semantic_mentioned_organs[]) && isempty(_MEH.semantic_allowed_lesion_ids)
                h5p = _get_active_h5_path()
                if !isempty(h5p) && isfile(h5p)
                    try
                        _MEH.load_semantic_filter_from_path!(h5p)
                    catch; end
                end
            end
        end
    end

    function update_semantic_filter_ui!()
        if _MEH === nothing || !isdefined(_MEH, :semantic_filter_active)
            return
        end
        _ensure_semantic_filter_loaded!()
        is_on = _MEH.semantic_filter_active[]
        tp_cur = try _MEH.current_tp_index[] catch; 0 end
        n_orgs = length(_MEH.semantic_mentioned_organs[])
        n_allowed = length(get(_MEH.semantic_allowed_lesion_ids, tp_cur, Set{Int}()))
        btn_semantic_filter.label[] = is_on ? "[F] Semantic Filter: ON" : "[F] Semantic Filter: OFF"
        btn_semantic_filter.buttoncolor[] = is_on ? GRN : BG_PNL
        if is_on
            lbl_semantic_filter.text[] = "$n_allowed kept ($n_orgs report organs)"
            lbl_semantic_filter.color[] = GRN
        else
            lbl_semantic_filter.text[] = n_orgs > 0 ? "Off ($n_orgs report organs)" : "Off (no report mapping)"
            lbl_semantic_filter.color[] = SUBTXT
        end
    end
    update_semantic_filter_ui_ref[] = update_semantic_filter_ui!

    if _MEH !== nothing && isdefined(_MEH, :semantic_filter_active)
        on(_MEH.semantic_filter_active) do _
            try
                update_semantic_filter_ui!()
            catch; end
        end
    end

    on(btn_semantic_filter.clicks) do _
        (_MEH === nothing || !isdefined(_MEH, :semantic_filter_active)) && return
        _ensure_semantic_filter_loaded!()
        new_active = !_MEH.semantic_filter_active[]
        _MEH.semantic_filter_active[] = new_active
        if channel !== nothing
            try
                put!(channel, MakieEvents.ToggleSemanticFilterEvent(new_active))
            catch
                _MEH.apply_semantic_filter!(new_active)
            end
        else
            _MEH.apply_semantic_filter!(new_active)
        end
        empty!(_cached_lesion_ids)
        try
            refresh_lesion_dropdown_for_tp!(_MEH.current_tp_index[])
        catch; end
        update_semantic_filter_ui!()
    end
    try
        update_semantic_filter_ui!()
    catch; end

    # Underlying observable kept for state persistence, autosave, and test compatibility
    dict_text = Observable{String}("Loading original radiological report...")

    # Connect callback for PriorReportWindow to copy into Anamnese notes
    PRW.on_copy_to_anamnese[] = (txt) -> begin
        _set_tb_val!(tb_clinical_notes, txt)
        trigger_autosave()
    end

    update_old_report_display! = function ()
        tp = _MEH.current_tp_index[]
        lang = current_dict_lang[]
        is_en = (lang == "EN")
        lang_btn_en.buttoncolor[] = is_en ? GRN : BG_PNL
        lang_btn_de.buttoncolor[] = !is_en ? GRN : BG_PNL

        lbl = get(_MEH.tp_labels, tp, "TP $tp")
        en_desc = get(_MEH.tp_english_descriptions, tp, "")
        de_desc = get(_MEH.tp_descriptions, tp, "")

        if is_en
            if !isempty(en_desc)
                _set!(dict_text, en_desc)
                lbl_orig_info.text[] = "Study: $lbl | Translated English ($(length(en_desc)) chars)"
                lbl_orig_info.color[] = GRN
            elseif !isempty(de_desc)
                _set!(dict_text, "(English translation unavailable — showing German original):\n\n" * de_desc)
                lbl_orig_info.text[] = "Study: $lbl | German Fallback ($(length(de_desc)) chars)"
                lbl_orig_info.color[] = GOLD
            else
                _set!(dict_text, "(No original report available for this timepoint in metadata.json)")
                lbl_orig_info.text[] = "Study: $lbl | No report found in metadata.json"
                lbl_orig_info.color[] = SUBTXT
            end
        else
            if !isempty(de_desc)
                _set!(dict_text, de_desc)
                lbl_orig_info.text[] = "Study: $lbl | Original German ($(length(de_desc)) chars)"
                lbl_orig_info.color[] = GRN
            elseif !isempty(en_desc)
                _set!(dict_text, "(Original German unavailable — showing English):\n\n" * en_desc)
                lbl_orig_info.text[] = "Study: $lbl | English Fallback ($(length(en_desc)) chars)"
                lbl_orig_info.color[] = GOLD
            else
                _set!(dict_text, "(No original report available for this timepoint in metadata.json)")
                lbl_orig_info.text[] = "Study: $lbl | No report found in metadata.json"
                lbl_orig_info.color[] = SUBTXT
            end
        end

        if PRW.active_prior_screen[] !== nothing
            try
                if isopen(PRW.active_prior_screen[])
                    PRW.update_prior_report_tp!(tp; lang = lang)
                end
            catch; end
        end
    end

    _open_prior_report_ui! = function (; force_english::Bool=false)
        if force_english && current_dict_lang[] != "EN"
            current_dict_lang[] = "EN"
            update_old_report_display!()
        end
        tp = _MEH.current_tp_index[]
        lang = force_english ? "EN" : current_dict_lang[]
        lbl_orig_info.text[] = "Opening Prior Report Window ($lang)..."
        PRW.open_prior_report_window(tp; lang = lang)
        lbl_orig_info.text[] = "Study: $(get(_MEH.tp_labels, tp, "TP $tp")) | Prior Report Window Open ($lang)"
    end

    on(btn_open_prior_win.clicks) do _
        _open_prior_report_ui!(force_english=false)
    end

    on(obs_open_prior_report) do n
        n <= 0 && return
        _open_prior_report_ui!(force_english=true)
    end

    on(btn_translate_orig.clicks) do _
        tp = _MEH.current_tp_index[]
        de_text = get(_MEH.tp_descriptions, tp, "")
        if isempty(strip(de_text))
            lbl_orig_info.text[] = "[!] No German report text found for TP $tp"
            lbl_orig_info.color[] = RGBf(0.85, 0.25, 0.25)
            return
        end
        lbl_orig_info.text[] = "[...] Translating report for TP $tp..."
        lbl_orig_info.color[] = GOLD
        @async begin
            try
                trans = LLMDictation.translate_report_to_english(de_text)
                if !isempty(trans) && !startswith(trans, "Error") && !startswith(trans, "API Error")
                    _MEH.tp_english_descriptions[tp] = trans
                    current_dict_lang[] = "EN"
                    update_old_report_display!()
                    if PRW.active_prior_screen[] !== nothing
                        try PRW.update_prior_report_tp!(tp; lang = "EN") catch; end
                    end
                    lbl_orig_info.text[] = "[OK] Translated report for TP $tp ($(length(trans)) chars)"
                    lbl_orig_info.color[] = GRN
                else
                    lbl_orig_info.text[] = "[ERR] Translation returned empty response"
                    lbl_orig_info.color[] = RGBf(0.85, 0.25, 0.25)
                end
            catch e
                lbl_orig_info.text[] = "[ERR] Translation failed: $e"
                lbl_orig_info.color[] = RGBf(0.85, 0.25, 0.25)
            end
        end
    end

    on(lang_btn_de.clicks) do _
        current_dict_lang[] = "DE"
        update_old_report_display!()
    end

    on(lang_btn_en.clicks) do _
        current_dict_lang[] = "EN"
        update_old_report_display!()
    end

    on(btn_copy_orig.clicks) do _
        txt = dict_text[]
        if !isempty(txt) && !startswith(txt, "(")
            ok = LLMDictation.copy_to_clipboard(txt)
            if ok
                lbl_orig_info.text[] = "[OK] Copied original report to clipboard"
                lbl_orig_info.color[] = GRN
            else
                lbl_orig_info.text[] = "Copied to clipboard (or check stdout)"
                lbl_orig_info.color[] = SUBTXT
            end
        end
    end

    on(btn_copy_to_anamnese.clicks) do _
        txt = dict_text[]
        if !isempty(txt) && !startswith(txt, "(")
            _set_tb_val!(tb_clinical_notes, txt)
            lbl_orig_info.text[] = "[OK] Copied report into Anamnese Notes"
            lbl_orig_info.color[] = GRN
        end
    end

    # ── 2. New Report (E-PSMA Structured Reporting & AI Dictation) ─────────
    ai_hdr_r = nr!()
    Label(g[ai_hdr_r, 1], "New Report:", fontsize = 10, font = :bold, color = ACCENT, halign = :right)
    btn_open_report = Button(g[ai_hdr_r, 2:3], label = "[R] E-PSMA Report", buttoncolor = GRN, labelcolor = TXT, fontsize = 10)
    btn_copy_rpt = Button(g[ai_hdr_r, 4], label = "Copy", buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 10)
    rowsize!(g, ai_hdr_r, Fixed(28)); register_fixed_row!(ai_hdr_r, 28)

    ai_status_r = nr!()
    lbl_dict_status = Label(g[ai_status_r, 1:4], "Status: Ready (Model: Qwen 3.5 397B)", fontsize = 9, color = SUBTXT, halign = :left)
    rowsize!(g, ai_status_r, Fixed(18)); register_fixed_row!(ai_status_r, 18)

    rpt_r = nr!()
    report_text = Observable{String}("(Click '[R] E-PSMA Report' to create/view structured report or generate AI dictation)")
    report_lbl = Label(g[rpt_r, 1:4], report_text, word_wrap = true, tellwidth = false, fontsize = 9,
        color = TXT, halign = :left)
    rpt_tb = Textbox(g[nr!(), 1:4], height = 0)

    on(btn_open_report.clicks) do _
        try
            tp = _MEH.current_tp_index[]
            lang = current_dict_lang[]
            lbl_dict_status.text[] = "Opening E-PSMA Report Window ($lang)..."
            lbl_dict_status.color[] = ACCENT
            @info "[E-PSMA] Getting report data for TP $tp ($lang)..."
            ESR.invalidate_report!(tp)  # Force rebuild with current data
            rep = ESR.get_or_build_report(tp; lang=lang)
            @info "[E-PSMA] Report ready: $(length(rep.synoptic_rows)) lesion rows, opening window..."
            ERW.open_epsma_report_window(rep)
            lbl_dict_status.text[] = "Status: E-PSMA Report Window open ($lang)"
            lbl_dict_status.color[] = GRN
            @info "[E-PSMA] Report window opened successfully"
        catch e
            msg = sprint(showerror, e, catch_backtrace())
            @error "[E-PSMA] Failed to open report window" exception=(e, catch_backtrace())
            lbl_dict_status.text[] = "[ERR] E-PSMA Report: $(sprint(showerror, e))"
            lbl_dict_status.color[] = RGBf(0.9, 0.2, 0.2)
        end
    end

    on(btn_copy_rpt.clicks) do _
        txt = report_text[]
        if !isempty(txt) && !startswith(txt, "(")
            ok = LLMDictation.copy_to_clipboard(txt)
            if ok
                lbl_dict_status.text[] = "[OK] Copied report to clipboard"
                lbl_dict_status.color[] = GRN
            else
                lbl_dict_status.text[] = "Copied to clipboard (or check stdout)"
                lbl_dict_status.color[] = SUBTXT
            end
        end
    end

    # Initialize old report display immediately
    update_old_report_display!()

    end_section!(sec_report)

    # CT-specific fields hidden when "No CT Correlate" is checked
    CT_SPECIFIC_FIELDS = Set([
        "Inner Texture / Density / Attenuation",
        "Border and Margin",
        "Lesion Shape",
        "Lesion Orientation",
        "Relation to Bone Marrow (Surrounding Changes Part A)",
        "Periosteal Reaction (Surrounding Changes Part B)",
        "Other Structural & Soft Tissue Changes (Surrounding Changes Part C)"
    ])

    # ── Dynamic Visibility Engine ─────────────────────────────────────────────
    function update_dynamic_visibility!(active_type::String)
        if cv_active[]
            return # Let Compare Mode keep everything hidden
        end
        
        # Dismiss any open menus so hidden rows do not leave open popups
        for m in _ALL_MENUS
            try; m.is_open[] && (m.is_open[] = false); catch; end
        end
        
        is_p = (active_type == "Prostate")
        is_bm = (active_type == "Bone Meta")
        no_ct = no_ct_toggle.active[]
        
        g.block_updates = false
        try
            for (sq, rows) in q_row_indices
                visible = true
                
                # Hide CT-specific fields when No CT Correlate is checked
                if no_ct && sq in CT_SPECIFIC_FIELDS
                    visible = false
                elseif sq == "PRIMARY score pattern?"
                    visible = is_p
                elseif sq == "Relation to Bone Marrow (Surrounding Changes Part A)" || 
                       sq == "Periosteal Reaction (Surrounding Changes Part B)"
                    visible = is_bm && !no_ct
                elseif sq == "PSMA-RADS 2.0"
                    continue  # shares suv_row which is always visible
                elseif sq == "Alternative Hypothesis (False Positive)"
                    visible = !is_p
                end

                for row_idx in rows
                    set_row_visible!(row_idx, visible)
                end

                if !visible && haskey(q_add_rows, sq)
                    ar = q_add_rows[sq]
                    if haskey(_custom_add_row_closers, ar)
                        _custom_add_row_closers[ar]()
                    end
                end
            end
            
            # Hide Bone Surface and Marrow toggles if not Bone Meta
            btn_vis_surface.blockscene.visible[] = is_bm
            btn_vis_marrow.blockscene.visible[] = is_bm
            
            if !is_bm
                if vis_surface_active[]
                    vis_surface_active[] = false
                    btn_vis_surface.label[] = "Surf: OFF"
                    btn_vis_surface.buttoncolor[] = BG_PNL
                    put!(channel, ShowMaskLayerEvent(2, false))
                end
                if vis_marrow_active[]
                    vis_marrow_active[] = false
                    btn_vis_marrow.label[] = "Marrow: OFF"
                    btn_vis_marrow.buttoncolor[] = BG_PNL
                    put!(channel, ShowMaskLayerEvent(3, false))
                end
            end
            
            _invalidate_row_cache!()
            Makie.GridLayoutBase.update!(g)
            _cache_widget_bboxes!()
        finally
            g.block_updates = true
            _apply_scroll!(_scroll_offset_px[])
        end
    end

    # Wire No CT Correlate toggle to refresh visibility
    on(no_ct_toggle.active) do _
        update_dynamic_visibility!(active_lesion_type[])
        trigger_autosave()
    end

    local _sync_active_lesion_anatomy_name!, _maybe_sync_anatomy_from_location!

    # Auto-defaults and presets on lesion type change
    on(btn_type_prostate.clicks) do _
        update_type_buttons("Prostate")
        if haskey(field_widgets, "Anatomic Location") && field_widgets["Anatomic Location"] isa Menu
            _set_menu_selection_string!(field_widgets["Anatomic Location"], "Prostate Gland")
        end
        if haskey(field_widgets, "Anatomical Sublocation") && field_widgets["Anatomical Sublocation"] isa Menu
            _set_menu_selection_string!(field_widgets["Anatomical Sublocation"], "Prostate Peripheral Zone (PZ)")
        end
        if haskey(field_widgets, "Macroscopic Pattern") && field_widgets["Macroscopic Pattern"] isa Menu
            _set_menu_selection_string!(field_widgets["Macroscopic Pattern"], "Solitary / Isolated Focus")
        end
        update_dynamic_visibility!("Prostate")
        _maybe_sync_anatomy_from_location!(preferred_type="Prostate")
        trigger_autosave()
    end
    
    on(btn_type_bone.clicks) do _
        update_type_buttons("Bone Meta")
        if haskey(field_widgets, "Anatomic Location") && field_widgets["Anatomic Location"] isa Menu
            _set_menu_selection_string!(field_widgets["Anatomic Location"], "Axial Skeleton (Spine, Pelvis, Ribs, Skull, Sternum, Clavicles)")
        end
        if haskey(field_widgets, "Inner Texture / Density / Attenuation") && field_widgets["Inner Texture / Density / Attenuation"] isa Menu
            _set_menu_selection_string!(field_widgets["Inner Texture / Density / Attenuation"], "Sclerotic / Blastic / Ivory (>1000 HU)")
        end
        
        # Trigger GenManualEvent to ensure bone subsegmentation is calculated for manually painted lesions
        active_str = active_lesion_id[]
        if active_str != "" && active_str != "(none)"
            lid = parse_lesion_id(active_str)
            if lid !== nothing
                put!(channel, GenManualEvent(lid))
            end
        end
        update_dynamic_visibility!("Bone Meta")
        _maybe_sync_anatomy_from_location!(preferred_type="Bone Meta")
        trigger_autosave()
    end
    
    on(btn_type_organ.clicks) do _
        update_type_buttons("Organ Meta")
        if haskey(field_widgets, "Anatomic Location") && field_widgets["Anatomic Location"] isa Menu
            _set_menu_selection_string!(field_widgets["Anatomic Location"], "Solid Organ / Viscera")
        end
        update_dynamic_visibility!("Organ Meta")
        _maybe_sync_anatomy_from_location!(preferred_type="Organ Meta")
        trigger_autosave()
    end
    
    on(btn_type_ln.clicks) do _
        update_type_buttons("Lymph Node Meta")
        if haskey(field_widgets, "Anatomic Location") && field_widgets["Anatomic Location"] isa Menu
            _set_menu_selection_string!(field_widgets["Anatomic Location"], "Pelvic Lymph Node")
        end
        update_dynamic_visibility!("Lymph Node Meta")
        _maybe_sync_anatomy_from_location!(preferred_type="Lymph Node Meta")
        trigger_autosave()
    end

    on(btn_type_artifact.clicks) do _
        update_type_buttons("Technical Artifact")
        no_ct_toggle.active[] = true
        if haskey(field_widgets, "Certainty")
            cert_w = field_widgets["Certainty"]
            if cert_w isa Slider
                cert_w.selected_index[] = 1
                try set_close_to!(cert_w, first(cert_w.range[])) catch; end
            elseif cert_w isa Menu
                _set_menu_selection_string!(cert_w, "0")
            end
        end
        if haskey(field_widgets, "Alternative Hypothesis (False Positive)") && field_widgets["Alternative Hypothesis (False Positive)"] isa Menu
            _set_menu_selection_string!(field_widgets["Alternative Hypothesis (False Positive)"], "Technical Artifact")
        end
        update_dynamic_visibility!("Technical Artifact")
        trigger_autosave()
        try
            cur_lid = parse_lesion_id(active_lesion_id[])
            if cur_lid !== nothing && cur_lid > 0
                db_updates = Dict{String, Any}(
                    "LesionType" => "Technical Artifact",
                    "NoCTCorrelate" => "true",
                    "Certainty" => "0",
                    "Alternative Hypothesis (False Positive)" => "Technical Artifact"
                )
                db_prop = copy(lesion_db[])
                propagate_metadata_to_descendants!(cur_lid, _MEH.current_tp_index[], db_updates, db_prop)
                lesion_db[] = db_prop
            end
        catch e
            @warn "Failed to propagate artifact classification: $e"
        end
    end

    # ── Measurements Section ─────────────────────────────────────────────────
    sec_meas = begin_section!("Measurements"; default_open=false)

    # Mode toggle button
    meas_mode_obs = Observable(false)
    meas_btn_r = nr!()
    btn_meas_toggle = Button(g[meas_btn_r, 1:4], label = @lift($meas_mode_obs ? "Measuring ON (Shift+M)" : "Start Measuring (Shift+M)"),
        buttoncolor = @lift($meas_mode_obs ? RGBf(0.15, 0.55, 0.15) : BG_PNL),
        labelcolor = TXT, fontsize = 10)
    rowsize!(g, meas_btn_r, Fixed(24)); register_fixed_row!(meas_btn_r, 24)

    on(btn_meas_toggle.clicks) do _
        meas_mode_obs[] = !meas_mode_obs[]
        _MEH.measurements_mode[] = meas_mode_obs[]
    end
    # Sync from keyboard toggle
    _lmw_observables[:obs_measurement_mode_changed] = Observable(0)
    on(_lmw_observables[:obs_measurement_mode_changed]) do _
        new_mode = _MEH.measurements_mode[]
        new_sub = _MEH.measurement_sub_mode[]
        if meas_mode_obs[] != new_mode
            meas_mode_obs[] = new_mode
        end
        if meas_submode_obs[] != new_sub
            meas_submode_obs[] = new_sub
        end
    end

    # Sub-mode toggle: Sphere vs Line
    meas_submode_obs = Observable(:sphere)
    meas_submode_r = nr!()
    btn_sphere_mode = Button(g[meas_submode_r, 1:2], label = @lift($meas_submode_obs == :sphere ? "[*] Sphere (SUV)" : "[ ] Sphere (SUV)"),
        buttoncolor = @lift($meas_submode_obs == :sphere ? RGBf(0.2, 0.2, 0.6) : BG_PNL),
        labelcolor = TXT, fontsize = 9)
    btn_line_mode = Button(g[meas_submode_r, 3:4], label = @lift($meas_submode_obs == :line ? "[*] Line (cm)" : "[ ] Line (cm)"),
        buttoncolor = @lift($meas_submode_obs == :line ? RGBf(0.2, 0.2, 0.6) : BG_PNL),
        labelcolor = TXT, fontsize = 9)
    rowsize!(g, meas_submode_r, Fixed(22)); register_fixed_row!(meas_submode_r, 22)

    on(btn_sphere_mode.clicks) do _
        if meas_submode_obs[] != :sphere
            meas_submode_obs[] = :sphere
        end
        _MEH.measurement_sub_mode[] = :sphere
        if !meas_mode_obs[]
            meas_mode_obs[] = true
            _MEH.measurements_mode[] = true
        end
    end
    on(btn_line_mode.clicks) do _
        if meas_submode_obs[] != :line
            meas_submode_obs[] = :line
        end
        _MEH.measurement_sub_mode[] = :line
        if !meas_mode_obs[]
            meas_mode_obs[] = true
            _MEH.measurements_mode[] = true
        end
    end
    # Sync from keyboard Shift+L
    on(_MEH.measurement_sub_mode) do v
        if meas_submode_obs[] != v
            meas_submode_obs[] = v
        end
    end

    # Radius slider (only relevant for sphere mode)
    meas_radius_r = nr!()
    Label(g[meas_radius_r, 1], "Radius (mm):", fontsize=9, color=LBL_FG, halign=:left)
    sl_radius = Slider(g[meas_radius_r, 2:3], range=1.0f0:1.0f0:100.0f0, startvalue=10.0f0)
    lbl_radius_val = Label(g[meas_radius_r, 4], @lift(string(round(Int, $(sl_radius.value)), " mm")),
        fontsize=9, color=TXT, halign=:center)
    rowsize!(g, meas_radius_r, Fixed(22)); register_fixed_row!(meas_radius_r, 22)

    on(sl_radius.value) do v
        fv = Float32(v)
        if _MEH.active_measurement_radius_mm[] != fv
            _MEH.active_measurement_radius_mm[] = fv
        end
    end
    # Sync from scroll resize
    on(_MEH.active_measurement_radius_mm) do v
        if sl_radius.value[] != v
            sl_radius.value[] = v
        end
    end

    # Show/Hide all measurements toggle + Clear All
    meas_vis_r = nr!()
    meas_visible_obs = Observable(true)
    btn_vis_toggle = Button(g[meas_vis_r, 1:2], label = @lift($meas_visible_obs ? "[V] Visible" : "[H] Hidden"),
        buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 9)
    btn_clear_all = Button(g[meas_vis_r, 3:4], label = "[X] Clear All",
        buttoncolor = BG_PNL, labelcolor = RGBf(0.9, 0.3, 0.3), fontsize = 9)
    rowsize!(g, meas_vis_r, Fixed(22)); register_fixed_row!(meas_vis_r, 22)

    on(btn_vis_toggle.clicks) do _
        meas_visible_obs[] = !meas_visible_obs[]
    end
    on(btn_clear_all.clicks) do _
        try
            put!(channel, MakieEvents.DeleteMeasurementEvent(-1))
            put!(channel, MakieEvents.DeleteLineMeasurementEvent(-1))
        catch; end
    end

    # Measurements list (dynamic GridLayout)
    meas_list_r = nr!()
    meas_list_grid = GridLayout(g[meas_list_r, 1:4], tellwidth=false)
    rowsize!(g, meas_list_r, Auto())

    # Observable to trigger list refresh — receives the mainForDisplayObjects
    _lmw_observables[:obs_refresh_measurements] = Observable{Any}(nothing)

    # ── WIDGET POOLING FOR MEASUREMENTS ──
    # To prevent massive Makie layout lag and shader compilation stuttering,
    # we pre-allocate a pool of 20 measurement rows and just toggle their visibility and text.
    MAX_POOLED_MEAS = 20
    
    _meas_pool = []
    for i in 1:MAX_POOLED_MEAS
        vis = Observable(false)
        l1_txt = Observable("")
        l1_col = Observable{Any}(RGBf(1,1,1))
        l2_txt = Observable("")
        tid = Observable(0)
        is_l = Observable(false)
        
        lbl1 = Label(meas_list_grid[i, 1], l1_txt, fontsize=9, color=l1_col, halign=:left, visible=vis, tellwidth=false, tellheight=false)
        lbl2 = Label(meas_list_grid[i, 2], l2_txt, fontsize=9, color=TXT, halign=:left, visible=vis, tellwidth=false, tellheight=false)
        
        # Button does NOT support `visible` kwarg — toggle via blockscene.visible instead
        btn_eye = Button(meas_list_grid[i, 3], label="[>]", buttoncolor=BG_PNL, labelcolor=TXT, fontsize=9, tellwidth=false, tellheight=false)
        btn_edit = Button(meas_list_grid[i, 4], label="[✎]", buttoncolor=BG_PNL, labelcolor=RGBf(0.4, 0.8, 1.0), fontsize=9, tellwidth=false, tellheight=false)
        btn_del = Button(meas_list_grid[i, 5], label="[x]", buttoncolor=BG_PNL, labelcolor=RGBf(0.9, 0.3, 0.3), fontsize=9, tellwidth=false, tellheight=false)
        
        # Set initial visibility to hidden
        btn_eye.blockscene.visible[] = false
        btn_edit.blockscene.visible[] = false
        btn_del.blockscene.visible[] = false
        
        # Sync button visibility with the vis Observable
        on(vis) do v
            btn_eye.blockscene.visible[] = v
            btn_edit.blockscene.visible[] = v
            btn_del.blockscene.visible[] = v
        end
        
        on(btn_eye.clicks) do _
            id = tid[]
            if id > 0
                evt = is_l[] ? MakieEvents.JumpToLineMeasurementEvent(id) : MakieEvents.JumpToMeasurementEvent(id)
                try put!(channel, evt) catch; end
            end
        end
        on(btn_edit.clicks) do _
            id = tid[]
            if id > 0
                evt = is_l[] ? MakieEvents.EditLineMeasurementEvent(id) : MakieEvents.EditMeasurementEvent(id)
                try put!(channel, evt) catch; end
            end
        end
        on(btn_del.clicks) do _
            id = tid[]
            if id > 0
                evt = is_l[] ? MakieEvents.DeleteLineMeasurementEvent(id) : MakieEvents.DeleteMeasurementEvent(id)
                try put!(channel, evt) catch; end
            end
        end
        
        push!(_meas_pool, (; visible=vis, l1_txt=l1_txt, l1_col=l1_col, l2_txt=l2_txt, tid=tid, is_l=is_l))
    end
    
    _empty_meas_lbl = Label(meas_list_grid[1, 1:4], "No measurements yet. Enable mode, then click.",
        fontsize=9, color=RGBf(0.5, 0.5, 0.5), halign=:center, visible=false)

    function _rebuild_measurement_list!(grid, obj)
        _t_rebuild = time_ns()
        if obj === nothing
            return
        end
        
        saved_spheres = filter(m -> m.id > 0, obj.measurements)
        saved_lines = filter(m -> m.id > 0, obj.line_measurements)
        total_meas = length(saved_spheres) + length(saved_lines)
        
        if total_meas == 0
            _empty_meas_lbl.visible[] = true
            for p in _meas_pool
                p.visible[] = false
            end
            _ms = (time_ns() - _t_rebuild) / 1e6
            if _MEH.PERF_LOG[] && _ms > 2.0; println("[PERF] _rebuild_measurement_list!(empty): $(round(_ms, digits=1))ms"); flush(stdout); end
            return
        else
            _empty_meas_lbl.visible[] = false
        end
        
        Meas = parentmodule(@__MODULE__).Measurements
        pool_idx = 1
        
        # Spheres
        for m in saved_spheres
            if pool_idx > MAX_POOLED_MEAS; break; end
            p = _meas_pool[pool_idx]
            mc = Meas.MEASUREMENT_COLORS[((m.color_idx - 1) % length(Meas.MEASUREMENT_COLORS)) + 1]
            p.l1_col[] = RGBf(mc[1], mc[2], mc[3])
            p.l1_txt[] = "⬤ S$(m.id) R:$(round(m.radius_mm, digits=1))"
            p.l2_txt[] = "Mean:$(round(m.suv_mean, digits=1)) Max:$(round(m.suv_max, digits=1))"
            p.tid[] = m.id
            p.is_l[] = false
            p.visible[] = true
            pool_idx += 1
        end
        
        # Lines
        for lm in saved_lines
            if pool_idx > MAX_POOLED_MEAS; break; end
            p = _meas_pool[pool_idx]
            mc = Meas.MEASUREMENT_COLORS[((lm.color_idx - 1) % length(Meas.MEASUREMENT_COLORS)) + 1]
            p.l1_col[] = RGBf(mc[1], mc[2], mc[3])
            len_str = lm.length_mm >= 10.0f0 ? "$(round(lm.length_mm / 10.0f0, digits=2))cm" : "$(round(lm.length_mm, digits=1))mm"
            p.l1_txt[] = "━ L$(lm.id) $(len_str)"
            p.l2_txt[] = "Mean:$(round(lm.suv_mean, digits=1)) Max:$(round(lm.suv_max, digits=1))"
            p.tid[] = lm.id
            p.is_l[] = true
            p.visible[] = true
            pool_idx += 1
        end
        
        # Hide the rest
        while pool_idx <= MAX_POOLED_MEAS
            _meas_pool[pool_idx].visible[] = false
            pool_idx += 1
        end
        _ms = (time_ns() - _t_rebuild) / 1e6
        if _MEH.PERF_LOG[] && _ms > 2.0; println("[PERF] _rebuild_measurement_list!($(total_meas) items): $(round(_ms, digits=1))ms"); flush(stdout); end
    end

    on(_lmw_observables[:obs_refresh_measurements]) do obj
        if obj !== nothing
            _rebuild_measurement_list!(meas_list_grid, obj)
        end
    end

    end_section!(sec_meas)

     function apply_compare_mode_ui_impl!(active::Bool)
        println("[COMPARE-UI] apply_compare_mode_ui_impl!(active=$active) — START"); flush(stdout)
        cv_active[] = active
        btn_cv.buttoncolor[] = cv_active[] ? GRN : BLU_BTN
        update_tp_dropdown_visibility!()
        sync_tp_menus_to_current!()
        try
            if cv_active[]
                for sec in (sec_meta, sec_seg, sec_report, sec_meas)
                    hide_section!(sec)
                end
                # Collapse clinical section (keep header visible, hide content)
                if sec_clinical[1][]
                    sec_clinical[1][] = false
                    _, start_row_cl, _, _, end_row_ref_cl = sec_clinical
                    for i in start_row_cl:end_row_ref_cl[]
                        set_row_visible!(i, false)
                    end
                end
                # Ensure Map Lesions section is open and refreshed
                sec_map_lesions[1][] = true
                show_section!(sec_map_lesions)
                notify(anat_active_count)
                try
                    println("[COMPARE-UI] Building match display..."); flush(stdout)
                    _build_match_display!()
                    println("[COMPARE-UI] Match display built"); flush(stdout)
                catch e
                    println("[COMPARE-UI] WARNING: _build_match_display! failed: $e"); flush(stdout)
                end
            else
                for sec in (sec_meta, sec_seg, sec_report, sec_meas)
                    show_section!(sec)
                end
                # Restore clinical section to its default open state
                if !sec_clinical[1][]
                    sec_clinical[1][] = true
                    _, start_row_cl, _, _, end_row_ref_cl = sec_clinical
                    for i in start_row_cl:end_row_ref_cl[]
                        set_row_visible!(i, true)
                    end
                end
                # Keep Map Lesions section permanently open and refreshed
                sec_map_lesions[1][] = true
                show_section!(sec_map_lesions)
                try
                    _build_match_display!()
                catch e
                    @warn "Failed to rebuild match display on compare mode exit" e
                end
                update_dynamic_visibility!(active_lesion_type[])
                notify(anat_active_count)
            end
            # Refresh layout so sections are properly visible/scrollable (Bug A fix)
            _invalidate_row_cache!()
            g.block_updates = false
            Makie.GridLayoutBase.update!(g)
            _cache_widget_bboxes!()
            g.block_updates = true
            _apply_scroll!(0.0f0)  # scroll to top to reveal Map Lesions section
        catch e
            @warn "[COMPARE-UI] Error in apply_compare_mode_ui_impl!: $e"
        end
        println("[COMPARE-UI] Sending CompareTimePointsEvent($(cv_active[])) to channel..."); flush(stdout)
        if cv_active[]
            # Ensure M2 window mode is Compare Curr/Next TP
            _is_syncing_m2_from_backend[] = true
            try
                res.m2_mode[] = "Compare Curr/Next TP"
                m2_idx = findfirst(==("Compare Curr/Next TP"), menu_m2_mode.options[])
                if m2_idx !== nothing && menu_m2_mode.i_selected[] != m2_idx
                    menu_m2_mode.i_selected[] = m2_idx
                end
            finally
                _is_syncing_m2_from_backend[] = false
            end
            notify(obs_m2)
        else
            _is_syncing_m2_from_backend[] = true
            try
                res.m2_mode[] = "Pure PET (Current TP)"
                m2_idx = findfirst(==("Pure PET (Current TP)"), menu_m2_mode.options[])
                if m2_idx !== nothing && menu_m2_mode.i_selected[] != m2_idx
                    menu_m2_mode.i_selected[] = m2_idx
                end
            finally
                _is_syncing_m2_from_backend[] = false
            end
        end
        # Only send CompareTimePointsEvent if GLFW compare_mode is not already in the desired state
        # (avoids redundant event when C key already triggered compare_mode from GLFW side)
        if _MEH.compare_mode[] != cv_active[]
            put!(channel, CompareTimePointsEvent(cv_active[]))
            println("[COMPARE-UI] Event sent to channel"); flush(stdout)
        else
            println("[COMPARE-UI] GLFW compare_mode already $(cv_active[]), skipping event"); flush(stdout)
        end
        println("[COMPARE-UI] apply_compare_mode_ui_impl! DONE"); flush(stdout)
    end
    apply_compare_mode_ui! = apply_compare_mode_ui_impl!

    # ── Settings & Export (merged: Active Data + Preprocessing + Save + Report) ──
    sec_settings = begin_section!("Settings & Export"; default_open=false)
    
    # Save / Load row
    sv_r = nr!()
    btn_save = Button(g[sv_r, 1:2], label = "Save Annotations",
        buttoncolor = GRN, labelcolor = TXT, fontsize = 10)
    btn_load = Button(g[sv_r, 3:4], label = "Load Annotations",
        buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 10)
    status_lbl = Label(g[nr!(), 1:4], "",
        fontsize = 10, color = RGBf(0.4, 0.9, 0.4), halign = :left, tellwidth = false)
        
    btn_history = Button(g[nr!(), 1:4], label = "View Edit History (Active Lesion)", 
        buttoncolor = RGBf(0.3, 0.4, 0.6), labelcolor = :white, fontsize = 10)
        
    on(btn_history.clicks) do _
        lid = active_lesion_id[]
        db = lesion_db[]
        p_lid = parse_lesion_id(lid)
        canonical_key = p_lid !== nothing ? string(p_lid) : string(lid)
        
        history_text = "No edit history for Lesion $lid"
        if haskey(db, canonical_key) && haskey(db[canonical_key], "_edit_history")
            history = db[canonical_key]["_edit_history"]
            if !isempty(history)
                io = IOBuffer()
                println(io, "Edit History for Lesion $lid:\n")
                for entry in history
                    ts = get(entry, "timestamp", "?")
                    usr = get(entry, "user", "(unknown)")
                    usr = isempty(usr) ? "(unknown)" : usr
                    println(io, "[$ts] by $usr:")
                    changes = get(entry, "changes", [])
                    for c in changes
                        k = get(c, "field", "?")
                        old_v = get(c, "old", "")
                        new_v = get(c, "new", "")
                        if isempty(old_v); old_v = "(empty)"; end
                        if isempty(new_v); new_v = "(empty)"; end
                        println(io, "  • $k: $old_v -> $new_v")
                    end
                    println(io, "")
                end
                history_text = String(take!(io))
            end
        end
        
        # Display in a new standalone Makie window
        f_hist = Figure(size=(600, 400))
        Label(f_hist[1, 1], history_text, justification=:left, halign=:left, valign=:top)
        display(GLMakie.Screen(), f_hist)
    end
    
    # Application Logs button
    log_r = nr!()
    btn_open_logs = Button(g[log_r, 1:4], label = "Open Application Logs Folder",
        buttoncolor = BG_PNL, labelcolor = RGBf(0.4, 0.8, 1.0), fontsize = 10)
    rowsize!(g, log_r, Fixed(28)); register_fixed_row!(log_r, 28)
    on(btn_open_logs.clicks) do _
        try
            log_dir = ""
            for cfg_p in [
                joinpath(dirname(Sys.BINDIR), "data", "log_config.json"),
                joinpath(Sys.BINDIR, "log_config.json")
            ]
                if isfile(cfg_p)
                    try
                        cfg = JSON.parse(read(cfg_p, String))
                        log_dir = get(cfg, "log_dir", "")
                        break
                    catch; end
                end
            end
            if isempty(log_dir) || !isdir(log_dir)
                log_dir = joinpath(get(ENV, "APPDATA", ""), "MedEye3D", "logs")
            end
            if !isdir(log_dir)
                log_dir = joinpath(tempdir(), "MedEye3D_logs")
            end
            if Sys.iswindows()
                run(`explorer.exe $(replace(log_dir, '/' => '\\'))`)
            end
        catch e
            @warn "Failed to open logs directory: $e"
        end
    end
    
    # Preprocessing
    pre_r1 = nr!()
    tog_autorun = Toggle(g[pre_r1, 1], active=false)
    Label(g[pre_r1, 2:3], "Auto-preprocess on load", fontsize = 10, color = LBL_FG, halign = :left)
    btn_save_mrb = Button(g[pre_r1, 4], label = "Save MRB", buttoncolor = BG_PNL, labelcolor = TXT, fontsize = 10)
    on(tog_autorun.active) do val; put!(channel, AutoRunPreprocessEvent(val)) end
    on(btn_save_mrb.clicks) do _; put!(channel, SaveMRBEvent()) end
    
    # Active Data Settings
    ads_r1 = nr!()
    Label(g[ads_r1, 1], "PET:", fontsize = 10, color = LBL_FG, halign = :right)
    _register_menu!(Menu(g[ads_r1, 2], options = ["Auto", "SUV_PET_Image_0", "SUV_PET_Image_1"], fontsize = 10))
    Label(g[ads_r1, 3], "CT:", fontsize = 10, color = LBL_FG, halign = :right)
    _register_menu!(Menu(g[ads_r1, 4], options = ["Auto", "Fixed_CT_Volume_0", "Fixed_CT_Volume_1"], fontsize = 10))
    rowsize!(g, ads_r1, Fixed(28)); register_fixed_row!(ads_r1, 28)

    ads_r2 = nr!()
    Label(g[ads_r2, 1], "Mask:", fontsize = 10, color = LBL_FG, halign = :right)
    _register_menu!(Menu(g[ads_r2, 2], options = ["Auto", "Segmentation_0", "Segmentation_1"], fontsize = 10))
    Label(g[ads_r2, 3], "Atlas:", fontsize = 10, color = LBL_FG, halign = :right)
    _register_menu!(Menu(g[ads_r2, 4], options = ["None", "Bone_Mask", "Organ_Mask"], fontsize = 10))
    rowsize!(g, ads_r2, Fixed(28)); register_fixed_row!(ads_r2, 28)

    ads_r3 = nr!()
    Label(g[ads_r3, 1], "Xform Fwd:", fontsize = 10, color = LBL_FG, halign = :right)
    _register_menu!(Menu(g[ads_r3, 2], options = ["None", "Elastic_Transform_0_to_1"], fontsize = 10))
    Label(g[ads_r3, 3], "Xform Bwd:", fontsize = 10, color = LBL_FG, halign = :right)
    _register_menu!(Menu(g[ads_r3, 4], options = ["None", "Elastic_Transform_1_to_0"], fontsize = 10))
    rowsize!(g, ads_r3, Fixed(28)); register_fixed_row!(ads_r3, 28)

    end_section!(sec_settings)

    # ── Collect / apply UI state ──────────────────────────────────────────────
    function collect_state()::Dict{String,Any}
        d = Dict{String,Any}()
        d["LesionType"] = active_lesion_type[]
        d["ObservationState"] = menu_obs_state.selection[] !== nothing ? String(menu_obs_state.selection[]) : "UNREVIEWED"
        d["KeyImage"] = is_starred[] ? "true" : "false"
        d["has_expert_edits"] = current_has_expert_edits[]
        d["SegmentationOrigin"] = current_seg_origin[]
        # Audit trail: who and when
        d["_last_modified_by"] = _get_current_username()
        d["_last_modified_at"] = Dates.format(Dates.now(), "yyyy-mm-ddTHH:MM:SS")
        
        reg_status = menu_reg_qc.selection[]
        if reg_status !== nothing && String(reg_status) != "UNREVIEWED"
            d["RegistrationQC"] = String(reg_status)
        end
        reg_comm_val = _safe_strip(tb_reg_comment.displayed_string[])
        if isempty(reg_comm_val)
            reg_comm_val = _safe_strip(tb_reg_comment.stored_string[])
        end
        if !isempty(reg_comm_val)
            d["RegistrationComment"] = reg_comm_val
        end
        
        ba_sel = menu_base_anat.selection[]
        v_base = ba_sel === nothing ? "" : _safe_strip(string(ba_sel))
        (isempty(v_base) || v_base == "") || (d["BaseAnatomy"] = v_base)
        side_sel = menu_side.selection[]
        if side_sel !== nothing && !isempty(string(side_sel))
            d["BaseAnatomySide"] = string(side_sel)
        end
        if _user_edited_anatomy[]
            d["_user_edited_anatomy"] = true
        end
        
        # Serialize OntologyBuilder anatomical detail rows
        n = anat_active_count[]
        if n > 0
            parts = String[]
            for i in 1:n
                rel_sel = anat_rel_menus[i].selection[]
                rel_str = rel_sel === nothing ? "" : string(rel_sel)
                struct_sel = anat_struct_menus[i].selection[]
                struct_str = struct_sel === nothing ? "" : _safe_strip(string(struct_sel))
                if !isempty(struct_str) || !isempty(rel_str)
                    push!(parts, isempty(rel_str) ? struct_str : (isempty(struct_str) ? rel_str : "$(rel_str):$(struct_str)"))
                end
            end
            if !isempty(parts)
                d["Anatomical Details"] = join(parts, " | ")
                # (removed: synchronous I/O in autosave hot path)
            end
        end
        
        # No CT Correlate toggle
        if no_ct_toggle.active[]
            d["NoCTCorrelate"] = "true"
        end
        
        # (Windowing values are no longer saved per-lesion to prevent unexpected window jumping)

        for q in schema
            w = get(field_widgets, q.short, nothing)
            w === nothing && continue
            if w isa Textbox
                # Prefer displayed_string (live typing) over stored_string (Enter-confirmed)
                # so in-progress edits are captured on autosave
                v = _safe_strip(w.displayed_string[])
                if isempty(v)
                    v = _safe_strip(w.stored_string[])
                end
                isempty(v) || (d[q.short] = v)
            elseif w isa Menu
                sel = w.selection[]
                sel === nothing && continue
                s = string(sel)
                (isempty(s) || s == "- select -") && continue
                d[q.short] = s
            elseif w isa Slider
                d[q.short] = string(w.value[])
            end
        end
        rl = radlex_selected[]
        isempty(rl) || (d["RadLex"] = join(rl, " | "))
        for (k, v) in custom_db[]
            d["Custom:$(k)"] = v
        end
        if current_dict_lang[] == "EN"
            v_dict = _safe_strip(dict_text[])
            isempty(v_dict) || (d["RadiologicalDictationEN"] = v_dict)
        else
            v_dict = _safe_strip(dict_text[])
            isempty(v_dict) || (d["RadiologicalDictation"] = v_dict)
        end
        v_rpt = _safe_strip(report_text[])
        if !isempty(v_rpt) && !startswith(v_rpt, "(")
            d["RadiologicalReportOutput"] = v_rpt
        end
        return d
    end

    _is_applying_state = Ref(false)
    _apply_state_failed = Ref(false)
    _is_dictating_update = Ref(false)
    _last_snapshot = Ref{Any}(nothing)  # holds (id, state, global_state, tp_idx, skip_dict)
    _user_edited_anatomy = Ref(false)   # true when user manually changed BaseAnatomy dropdown

    function _sync_active_lesion_anatomy_name!(lid::Int, base_val::AbstractString, side_val::AbstractString;
                                               user_edited::Bool=true, sync_db::Bool=true, update_organ_map::Bool=true)
        lid <= 0 && return ""
        clean_name, full_name, new_display = _format_lesion_display_name(lid, base_val, side_val)
        isempty(clean_name) && return ""

        tp_idx = try _MEH.current_tp_index[] catch; 0 end
        is_mri_tp_cur = try
            uppercase(get(_MEH.tp_modalities, tp_idx, "")) in ("T2", "MRI", "MR", "T1", "ADC", "DWI", "DCE", "DYNAMIC", "PROSTATE")
        catch
            false
        end
        if update_organ_map
            target_om = get!(_MEH.tp_organ_mapping, tp_idx, Dict{Int, String}())
            target_om[lid] = clean_name
            if !is_mri_tp_cur && (tp_idx == 0 || !haskey(_MEH.global_organ_mapping[], lid))
                _MEH.global_organ_mapping[][lid] = clean_name
            end
        end
        target_sn = get!(_MEH.tp_segment_names, tp_idx, Dict{Int, String}())
        target_sn[lid] = full_name

        curr_opts = copy(lesion_ids[])
        idx = findfirst(opt -> parse_lesion_id(opt) == lid, curr_opts)
        if idx !== nothing && (curr_opts[idx] != new_display || active_lesion_id[] != new_display || string(les_menu.selection[]) != new_display)
            curr_opts[idx] = new_display
            is_syncing_selection[] = true
            try
                lesion_ids[] = curr_opts
                if les_menu.options[] != curr_opts
                    les_menu.options[] = curr_opts
                end
                les_menu.i_selected[] = idx
                les_menu.selection[] = new_display
                if active_lesion_id[] != new_display
                    _skip_apply_state[] = true
                    active_lesion_id[] = new_display
                end
                active_lesion_display[] = new_display
            finally
                is_syncing_selection[] = false
            end
        end

        if sync_db
            db = copy(lesion_db[])
            can_k = string(lid)
            entry = (haskey(db, can_k) && db[can_k] isa AbstractDict) ? copy(db[can_k]) : Dict{String, Any}()
            changed_db = get(entry, "_display_name", "") != new_display ||
                         get(entry, "BaseAnatomy", "") != String(base_val) ||
                         (user_edited && get(entry, "_user_edited_anatomy", false) != true)
            if changed_db
                entry["_display_name"] = new_display
                entry["BaseAnatomy"] = String(base_val)
                s_clean = strip(String(side_val))
                isempty(s_clean) || (entry["BaseAnatomySide"] = String(side_val))
                user_edited && (entry["_user_edited_anatomy"] = true)
                db[can_k] = entry
                _is_autosaving[] = true
                try
                    lesion_db[] = db
                finally
                    _is_autosaving[] = false
                end
            end
        end
        return new_display
    end

    function _maybe_sync_anatomy_from_location!(; preferred_type::String="")
        (_is_applying_state[] || _is_switching_case[]) && return
        cur_id_str = active_lesion_id[]
        lid = parse_lesion_id(cur_id_str)
        (lid === nothing || lid <= 0) && return

        ba_sel = menu_base_anat.selection[]
        cur_ba = ba_sel === nothing ? "" : strip(string(ba_sel))
        side_sel = menu_side.selection[]
        cur_side = side_sel === nothing ? "" : strip(string(side_sel))
        loc_val = (haskey(field_widgets, "Anatomic Location") && field_widgets["Anatomic Location"] isa Menu && field_widgets["Anatomic Location"].selection[] !== nothing) ?
            strip(string(field_widgets["Anatomic Location"].selection[])) : ""
        subloc_val = (haskey(field_widgets, "Anatomical Sublocation") && field_widgets["Anatomical Sublocation"] isa Menu && field_widgets["Anatomical Sublocation"].selection[] !== nothing) ?
            strip(string(field_widgets["Anatomical Sublocation"].selection[])) : ""
        ltype_val = !isempty(preferred_type) ? preferred_type : (active_lesion_type[] === nothing ? "" : string(active_lesion_type[]))
        ltype_val == "Technical Artifact" && return

        detail_struct = ""
        n_det = try anat_active_count[] catch; 0 end
        for i in 1:min(n_det, length(anat_struct_menus))
            r_det = anat_rel_menus[i].selection[]
            r_det_lc = r_det === nothing ? "" : lowercase(strip(string(r_det)))
            (isempty(r_det_lc) || r_det_lc == "inside / contained in") || continue
            s_det = anat_struct_menus[i].selection[]
            s_det_str = s_det === nothing ? "" : strip(string(s_det))
            if !isempty(s_det_str) && !(lowercase(s_det_str) in ("(none)", "- select -"))
                detail_struct = s_det_str
                break
            end
        end

        compatible = _is_anatomy_compatible_with_location(cur_ba, loc_val, ltype_val)
        candidate_ba = _fallback_anatomy_from_location(loc_val, subloc_val, detail_struct)

        if (!compatible || _is_generic_location_anatomy(cur_ba)) && !isempty(candidate_ba) &&
           lowercase(strip(candidate_ba)) != lowercase(strip(cur_ba))
            _set_menu_selection_string!(menu_base_anat, candidate_ba; all_opts = ba_all_opts)
        elseif compatible && !isempty(cur_ba)
            # Heal stale dropdown name (e.g. "20: Prostate Gland") when BaseAnatomy is already Axillary Node
            _, _, expected_disp = _format_lesion_display_name(lid, cur_ba, cur_side)
            cur_clean = replace(cur_id_str, Regex("^$(lid):\\s*") => "")
            if cur_id_str != expected_disp && !_is_anatomy_compatible_with_location(cur_clean, loc_val, ltype_val)
                _sync_active_lesion_anatomy_name!(lid, cur_ba, cur_side; user_edited=true)
            end
        end
    end

    function _flush_lesion!(lid::Int; enqueue_async::Bool=true)
        (lid <= 0 || _is_applying_state[] || _apply_state_failed[]) && return
        canonical_key = string(lid)
        snap_state = collect_state()
        cur_opts = lesion_ids[]
        idx = findfirst(opt -> parse_lesion_id(opt) == lid, cur_opts)
        disp_name = idx !== nothing ? cur_opts[idx] : string(lid)
        snap_state["_display_name"] = disp_name
        
        db = copy(lesion_db[])
        old_st = get(db, canonical_key, Dict{String,Any}())
        if old_st isa AbstractDict && !isempty(old_st)
            try _append_edit_history!(snap_state, old_st) catch; end
        end
        db[canonical_key] = snap_state
        try
            tp_idx = try _MEH.current_tp_index[] catch; 0 end
            propagate_metadata_to_descendants!(lid, tp_idx, snap_state, db)
        catch e
            @debug "Flush propagation error: $e"
        end
        _is_autosaving[] = true
        try
            lesion_db[] = db
        finally
            _is_autosaving[] = false
        end
        _db_dirty[] = true
        enqueue_async || return
        try
            h5_target = DEFAULT_HDF5_PATH
            try
                h5_act = _MEH.h5_path_ref[]
                if !isempty(h5_act) && isfile(h5_act)
                    h5_target = h5_act
                end
            catch; end
            put!(db_channel, SaveDBMessage(db, global_app_state, save_path, h5_target))
            if !isempty(_MEH.dirty_anatomy_tps) || !isempty(_MEH.dirty_mask_tps)
                _MEH.flush_all_dirty_masks!()
            end
        catch; end
    end

    # ── Rocket.jl autosave debounce ──────────────────────────────────────────
    # Pass target lesion ID to ensure debounced saves never overwrite another lesion
    _autosave_subject = Subject(Tuple{Int, Bool})
    _autosave_debounced = _autosave_subject |> debounce_time(300)
    
    function trigger_autosave(; skip_dictation=false)
        (_is_applying_state[] || _is_switching_case[]) && return
        cur_id = active_lesion_id[]
        lid = parse_lesion_id(cur_id)
        (lid === nothing || lid <= 0) && return
        # Push into Rocket Subject — debounce_time handles coalescing
        next!(_autosave_subject, (lid, skip_dictation))
        return
    end
    
    # The debounced handler runs the actual save logic
    subscribe!(_autosave_debounced, lambda(
        on_next = (args) -> @async begin
            target_lid = args[1]
            skip_dictation_val = args[2]
            
            # Isolation guard: only save if user is still on the same lesion and not applying/switching state
            cur_id = active_lesion_id[]
            cur_lid = parse_lesion_id(cur_id)
            if cur_lid != target_lid
                @debug "Autosave skipped: target lesion $target_lid != active lesion $cur_lid"
                return
            end
            if _is_applying_state[] || _is_switching_case[]
                @debug "Autosave skipped: currently applying state or switching case"
                return
            end

            _autosave_pending[] = true
            try
                canonical_key = string(target_lid)
                snap_id = cur_id
                snap_state = collect_state()
                snap_state["_display_name"] = snap_id
                snap_global = Dict{String,String}(
                    "active_lesion_id" => _safe_strip(active_lesion_id[]),
                    "CT_Min"  => _safe_strip(tb_ct_min.stored_string[]),
                    "CT_Max"  => _safe_strip(tb_ct_max.stored_string[]),
                    "CT_SOFT_Min" => _safe_strip(tb_ct_soft_min.stored_string[]),
                    "CT_SOFT_Max" => _safe_strip(tb_ct_soft_max.stored_string[]),
                    "CT_BONE_Min" => _safe_strip(tb_ct_bone_min.stored_string[]),
                    "CT_BONE_Max" => _safe_strip(tb_ct_bone_max.stored_string[]),
                    "CT_LUNG_Min" => _safe_strip(tb_ct_lung_min.stored_string[]),
                    "CT_LUNG_Max" => _safe_strip(tb_ct_lung_max.stored_string[]),
                    "PET_Min" => _safe_strip(tb_pet_min.stored_string[]),
                    "PET_Max" => _safe_strip(tb_pet_max.stored_string[]),
                    "SPECT_Min" => _safe_strip(tb_spect_min.stored_string[]),
                    "SPECT_Max" => _safe_strip(tb_spect_max.stored_string[]),
                    "T2_Min"  => _safe_strip(tb_t2_min.stored_string[]),
                    "T2_Max"  => _safe_strip(tb_t2_max.stored_string[]),
                    "ADC_Min" => _safe_strip(tb_adc_min.stored_string[]),
                    "ADC_Max" => _safe_strip(tb_adc_max.stored_string[]),
                    "DWI_Min" => _safe_strip(tb_dwi_min.stored_string[]),
                    "DWI_Max" => _safe_strip(tb_dwi_max.stored_string[]),
                    "T1_Min"  => _safe_strip(tb_t1_min.stored_string[]),
                    "T1_Max"  => _safe_strip(tb_t1_max.stored_string[]),
                    "DCE_Min" => _safe_strip(tb_dce_min.stored_string[]),
                    "DCE_Max" => _safe_strip(tb_dce_max.stored_string[]),
                    "vis_lesion"  => string(vis_lesion_active[]),
                    "vis_surface" => string(vis_surface_active[]),
                    "vis_marrow"  => string(vis_marrow_active[]),
                    "vis_anatomy" => string(vis_anatomy_active[]),
                    "compare_all_lesions_mode" => string(_MEH.compare_all_lesions_mode[]),
                    "mapping_alpha_linked" => string(_MEH.mapping_alpha_linked[]),
                    "mapping_alpha_unlinked" => string(_MEH.mapping_alpha_unlinked[]),
                    "_current_user" => _get_current_username(),
                    "_last_save_at" => Dates.format(Dates.now(), "yyyy-mm-ddTHH:MM:SS")
                )
                snap_tp = try _MEH.current_tp_index[] catch; 0 end
                snap_skip_dict = skip_dictation_val
                
                _is_autosaving[] = true
                try
                    db = copy(lesion_db[])
                    # ── Edit History: compute diff and append before replacing ──
                    old_state = get(db, canonical_key, Dict{String,Any}())
                    if old_state isa AbstractDict && !isempty(old_state)
                        try
                            _append_edit_history!(snap_state, old_state)
                        catch e
                            @warn "Edit history diff failed" e
                        end
                    end
                    db[canonical_key] = snap_state
                    db["_GLOBAL_APP_STATE"] = snap_global
                    try
                        propagate_metadata_to_descendants!(target_lid, snap_tp, snap_state, db)
                    catch e
                        @debug "Autosave propagation error: $e"
                    end
                    lesion_db[] = db  # Observable — must stay on main thread
                    _db_dirty[] = true
                    try
                        h5_target = DEFAULT_HDF5_PATH
                        try
                            h5_act = _MEH.h5_path_ref[]
                            if !isempty(h5_act) && isfile(h5_act)
                                h5_target = h5_act
                            end
                        catch; end
                        put!(db_channel, SaveDBMessage(db, global_app_state, save_path, h5_target))
                    catch; end
                finally
                    _is_autosaving[] = false
                end
                
                # Report refresh + dictation (stay on main thread — they touch Makie Observables internally)
                try ESR.request_report_refresh!(snap_tp) catch; end
                if !snap_skip_dict && !_is_dictating_update[]
                    try request_auto_dictation!(snap_tp) catch; end
                end
            catch e
                _autosave_pending[] = false
                _is_autosaving[] = false
                @warn "Autosave error" e
            end
        end
    ))
    _global_trigger_autosave[] = trigger_autosave
    _global_flush_lesion[] = (l) -> _flush_lesion!(l === nothing ? (parse_lesion_id(active_lesion_id[]) !== nothing ? parse_lesion_id(active_lesion_id[]) : 0) : (l isa Integer ? Int(l) : (parse_lesion_id(string(l)) !== nothing ? parse_lesion_id(string(l)) : 0)))
    function apply_global_state(gst::AbstractDict)
        _is_applying_state[] = true
        is_syncing_selection[] = true
        try
            # Apply Windowing — installation-wide persistent windowing always takes precedence over per-case HDF5 _GLOBAL_APP_STATE
            function _apply_mod_fallback!(mod_name::String, k_min::String, k_max::String; upgrade_zero_pet::Bool=false)
                has_pers = _MEH !== nothing && isdefined(_MEH, :has_persistent_windowing) && _MEH.has_persistent_windowing(mod_name)
                if has_pers && haskey(_MEH.current_windowing, mod_name)
                    pv = _MEH.current_windowing[mod_name]
                    if length(pv) == 2 && haskey(_win_gui_syncers, mod_name)
                        _win_gui_syncers[mod_name](pv[1], pv[2])
                    end
                    return
                end
                if haskey(gst, k_min) && haskey(gst, k_max)
                    v_min = tryparse(Float32, string(gst[k_min]))
                    v_max = tryparse(Float32, string(gst[k_max]))
                    if upgrade_zero_pet && v_min !== nothing && v_min <= 0.001f0
                        v_min = 0.1f0
                        gst[k_min] = "0.1"
                    end
                    if v_min !== nothing && v_max !== nothing
                        if haskey(_win_gui_syncers, mod_name)
                            _win_gui_syncers[mod_name](v_min, v_max)
                        end
                        put!(channel, WindowingEvent(mod_name, v_min, v_max))
                    end
                end
            end
            _apply_mod_fallback!("CT", "CT_Min", "CT_Max")
            _apply_mod_fallback!("CT_SOFT", "CT_SOFT_Min", "CT_SOFT_Max")
            _apply_mod_fallback!("CT_BONE", "CT_BONE_Min", "CT_BONE_Max")
            _apply_mod_fallback!("CT_LUNG", "CT_LUNG_Min", "CT_LUNG_Max")
            _apply_mod_fallback!("PET", "PET_Min", "PET_Max"; upgrade_zero_pet=true)
            _apply_mod_fallback!("SPECT", "SPECT_Min", "SPECT_Max")
            _apply_mod_fallback!("T2", "T2_Min", "T2_Max")
            _apply_mod_fallback!("ADC", "ADC_Min", "ADC_Max")
            _apply_mod_fallback!("DWI", "DWI_Min", "DWI_Max")
            _apply_mod_fallback!("T1", "T1_Min", "T1_Max")
            _apply_mod_fallback!("DCE", "DCE_Min", "DCE_Max")
            
            # Apply Toggles
            if haskey(gst, "vis_lesion")
                vis_lesion_active[] = (gst["vis_lesion"] == "true")
                btn_vis_lesion.label[] = vis_lesion_active[] ? "Lesion: ON" : "Lesion: OFF"
                btn_vis_lesion.buttoncolor[] = vis_lesion_active[] ? GRN : BG_PNL
                put!(channel, ShowMaskLayerEvent(1, vis_lesion_active[]))
            end
            if haskey(gst, "vis_surface")
                vis_surface_active[] = (gst["vis_surface"] == "true")
                btn_vis_surface.label[] = vis_surface_active[] ? "Surf: ON" : "Surf: OFF"
                btn_vis_surface.buttoncolor[] = vis_surface_active[] ? RGBf(0.0, 0.75, 0.75) : BG_PNL
                put!(channel, ShowMaskLayerEvent(2, vis_surface_active[]))
            end
            if haskey(gst, "vis_marrow")
                vis_marrow_active[] = (gst["vis_marrow"] == "true")
                btn_vis_marrow.label[] = vis_marrow_active[] ? "Marrow: ON" : "Marrow: OFF"
                btn_vis_marrow.buttoncolor[] = vis_marrow_active[] ? RGBf(0.75, 0.75, 0.1) : BG_PNL
                put!(channel, ShowMaskLayerEvent(3, vis_marrow_active[]))
            end
            if haskey(gst, "vis_anatomy")
                vis_anatomy_active[] = (gst["vis_anatomy"] == "true")
                _anatomy_visible_global[] = vis_anatomy_active[]
                btn_vis_anatomy.label[] = vis_anatomy_active[] ? "Anatomy: ON" : "Anatomy: OFF"
                btn_vis_anatomy.buttoncolor[] = vis_anatomy_active[] ? RGBf(0.5, 0.0, 0.8) : BG_PNL
                put!(channel, ShowMaskLayerEvent(4, vis_anatomy_active[]))
            end
            if haskey(gst, "compare_all_lesions_mode")
                m_mode = (gst["compare_all_lesions_mode"] == "true")
                _MEH.compare_all_lesions_mode[] = m_mode
                btn_map_mode_toggle.label[] = m_mode ? "Interactive Map: ON" : "Interactive Map: OFF"
                btn_map_mode_toggle.buttoncolor[] = m_mode ? GRN : BG_PNL
            end
            if haskey(gst, "mapping_alpha_linked")
                val_l = tryparse(Float32, gst["mapping_alpha_linked"])
                if val_l !== nothing
                    _MEH.mapping_alpha_linked[] = val_l
                    set_close_to!(slider_alpha_linked, val_l)
                end
            end
            if haskey(gst, "mapping_alpha_unlinked")
                val_u = tryparse(Float32, gst["mapping_alpha_unlinked"])
                if val_u !== nothing
                    _MEH.mapping_alpha_unlinked[] = val_u
                    set_close_to!(slider_alpha_unlinked, val_u)
                end
            end
            if haskey(gst, "active_lesion_id") && !isempty(gst["active_lesion_id"])
                req_act = gst["active_lesion_id"]
                req_lid = parse_lesion_id(req_act)
                opts = lesion_ids[]
                for opt in opts
                    if opt == req_act || (req_lid !== nothing && parse_lesion_id(opt) == req_lid)
                        active_lesion_id[] = opt
                        break
                    end
                end
            end
        catch e
            @warn "Failed to apply global state: $e"
        finally
            _is_applying_state[] = false
            is_syncing_selection[] = false
        end
    end

    """
        _recompute_and_apply_lesion_metrics!(cur_lid, cur_tp, cur_data, cur_lesion_type, cur_radioligand, cur_cv; force_overwrite=false)

    Asynchronously compute SUVmax/mean/peak, background comparison, PROMISE quantitative category,
    and volume/match metrics for `cur_lid` at `cur_tp`, updating UI widgets (when still active)
    and persisting metrics into `lesion_db[]`.
    """
    function _recompute_and_apply_lesion_metrics!(cur_lid::Int, cur_tp::Int, cur_data::AbstractDict,
                                                cur_lesion_type::AbstractString, cur_radioligand::AbstractString,
                                                cur_cv::Bool; force_overwrite::Bool=false)
        cur_lid <= 0 && return
        Threads.@spawn begin
            try
                if force_overwrite
                    cache_key_f = (cur_tp, cur_lid)
                    delete!(_lesion_suv_metrics_cache, cache_key_f)
                    delete!(_lesion_suv_cache, cache_key_f)
                    delete!(_volume_cache, cache_key_f)
                end

                has_pet_tp = let (pv_chk, _) = _get_tp_pet_and_mask(cur_tp)
                    pv_chk !== nothing
                end

                # 1. Auto-compute SUV metrics (per lesion, across all mask voxels)
                suv_metrics = get_lesion_suv_metrics(cur_lid, cur_tp)
                suv_max_val = suv_metrics.max
                suv_mean_val = suv_metrics.mean
                suv_peak_val = suv_metrics.peak

                suv_str = ""
                try
                    cache_key = (cur_tp, cur_lid)
                    suv_str = get(_lesion_suv_cache, cache_key, "")
                    if isempty(suv_str)
                        suv_str = compute_lesion_suv_string(cur_lid, cur_tp)
                        if !isempty(suv_str)
                            _lesion_suv_cache[cache_key] = suv_str
                        end
                    end
                catch e
                    @warn "Auto-SUV computation failed for lesion $cur_lid: $e"
                end

                # 2. Auto-compute PROMISE score and SUV comparison against background organs
                cmp_str = ""
                try
                    if suv_max_val > 0
                        bg = get_background_suvs(cur_tp)
                        cmp_str = compute_suv_comparison_string(suv_max_val, bg)
                    end
                catch e
                    @warn "PROMISE auto-computation failed: $e"
                end

                # 3. Auto-fill SUV Quantitative Metrics & References
                best_opt = nothing
                try
                    if suv_max_val > 0
                        bg = get_background_suvs(cur_tp)
                        q_blood   = get(bg, "blood", 0.0f0)
                        q_liver   = get(bg, "liver", 0.0f0)
                        q_parotid = get(bg, "parotid", 0.0f0)

                        if suv_peak_val >= q_parotid && q_parotid > 0
                            best_opt = "SUVpeak > Parotid SUVmean (PROMISE = 3)"
                        elseif suv_peak_val >= q_liver && q_liver > 0
                            best_opt = "SUVpeak > Liver SUVmean (PROMISE ≥ 2)"
                        elseif suv_peak_val >= q_blood && q_blood > 0
                            best_opt = "SUVpeak > Blood Pool SUVmean (PSMA Avid)"
                        elseif q_blood > 0 && suv_peak_val < q_blood
                            best_opt = "SUVpeak < Blood Pool SUVmean (PSMA Cold)"
                        end
                        if suv_max_val > 12.0
                            best_opt = "SUVmax > 12 (Definite Primary)"
                        end
                        if q_liver > 0 && suv_max_val / q_liver > 2.5
                            best_opt = something(best_opt, "Lesion-to-Background Ratio (LBR) > 2.5")
                        end
                        if cur_radioligand == "18F-PSMA-1007" && cur_lesion_type == "Bone Meta" && suv_max_val < 10.0
                            best_opt = "18F-PSMA-1007 Bone Lesion with SUV < 10 (FPR 51.4%)"
                        end
                        if cur_lesion_type == "Bone Meta" && q_blood > 0 && suv_max_val < q_blood
                            best_opt = "Unspecified Bone Uptake (UBU)"
                        end
                    end
                catch e
                    @warn "SUV Quantitative autofill failed: $e"
                end

                # 4. Auto-compute Volume
                vol_dict = Dict{String, Float64}()
                try
                    vol_dict = compute_lesion_volume(cur_lid, cur_tp)
                catch e
                    @warn "Volume computation failed for lesion $cur_lid: $e"
                end
                vol_cc = get(vol_dict, "volume_cc", 0.0)
                vol_mm3 = get(vol_dict, "volume_mm3", 0.0)
                diameter = get(vol_dict, "diameter_mm", 0.0)

                # 5. Match analysis
                analysis = nothing
                analysis_str = ""
                if cur_cv
                    try
                        analysis = compute_match_analysis(cur_lid, cur_tp)
                        if analysis !== nothing
                            analysis_str = format_match_analysis(analysis)
                        elseif vol_cc > 0
                            analysis_str = "Vol: $(round(vol_cc, digits=2))cc ($(round(diameter, digits=1))mm⌀)"
                        end
                    catch e
                        @warn "Volume/Match analysis failed for lesion $cur_lid: $e"
                    end
                else
                    if vol_cc > 0
                        analysis_str = "Vol: $(round(vol_cc, digits=2))cc ($(round(diameter, digits=1))mm⌀)"
                    end
                end

                @async begin
                    try
                        is_still_active = parse_lesion_id(active_lesion_id[]) == cur_lid
                        if is_still_active
                            lbl_suv_comparison.text[] = !isempty(cmp_str) ? cmp_str : ""
                            lbl_match_analysis.text[] = analysis_str

                            suv_max_str = suv_max_val > 0.0f0 ? string(round(suv_max_val, digits=1)) : "0.0"
                            suv_mean_str = suv_mean_val > 0.0f0 ? string(round(suv_mean_val, digits=1)) : "0.0"

                            if (suv_max_val > 0.0f0 || !force_overwrite || has_pet_tp)
                                if haskey(field_widgets, "SUV max") && field_widgets["SUV max"] isa Textbox
                                    cur_tb = _safe_strip(field_widgets["SUV max"].displayed_string[])
                                    if force_overwrite || isempty(cur_tb) || cur_tb == "0.0" || cur_tb == "0" || occursin(":", cur_tb) || occursin(";", cur_tb)
                                        _set_tb_val!(field_widgets["SUV max"], suv_max_str)
                                    end
                                end

                                if haskey(field_widgets, "SUV mean") && field_widgets["SUV mean"] isa Textbox
                                    cur_tb = _safe_strip(field_widgets["SUV mean"].displayed_string[])
                                    if force_overwrite || isempty(cur_tb) || cur_tb == "0.0" || cur_tb == "0" || occursin(":", cur_tb) || occursin(";", cur_tb)
                                        _set_tb_val!(field_widgets["SUV mean"], suv_mean_str)
                                    end
                                end
                            end

                            saved_quant = get(cur_data, "SUV Quantitative Metrics & References", "")
                            if (isempty(saved_quant) || saved_quant == "- select -") && best_opt !== nothing
                                if haskey(field_widgets, "SUV Quantitative Metrics & References")
                                    w_quant = field_widgets["SUV Quantitative Metrics & References"]
                                    if w_quant isa Menu
                                        q_opts = w_quant.options[]
                                        q_idx = findfirst(==(best_opt), q_opts)
                                        if q_idx !== nothing && w_quant.i_selected[] != q_idx
                                            w_quant.i_selected[] = q_idx
                                        end
                                    end
                                end
                            end
                        end

                        # Persist computed metrics into DB
                        async_db_updates = Dict{String, Any}()
                        if suv_max_val > 0.0f0
                            suv_max_str = string(round(suv_max_val, digits=1))
                            suv_mean_str = string(round(suv_mean_val, digits=1))
                            async_db_updates["SUV max"] = suv_max_str
                            async_db_updates["SUV mean"] = suv_mean_str
                            async_db_updates["_SUV_peak"] = string(round(suv_peak_val, digits=1))
                            async_db_updates["_SUV_metrics"] = suv_str
                        elseif force_overwrite && has_pet_tp
                            async_db_updates["SUV max"] = "0.0"
                            async_db_updates["SUV mean"] = "0.0"
                            async_db_updates["_SUV_peak"] = "0.0"
                        end
                        saved_quant = get(cur_data, "SUV Quantitative Metrics & References", "")
                        if (isempty(saved_quant) || saved_quant == "- select -") && best_opt !== nothing
                            async_db_updates["SUV Quantitative Metrics & References"] = best_opt
                        end
                        if vol_cc > 0
                            async_db_updates["_Volume_mm3"] = string(round(vol_mm3, digits=1))
                            async_db_updates["_Volume_cc"] = string(round(vol_cc, digits=3))
                            async_db_updates["_Diameter_mm"] = string(round(diameter, digits=1))
                        end
                        if analysis !== nothing
                            async_db_updates["_MatchGroup"] = string(analysis.group_id)
                            async_db_updates["_RECIP"] = analysis.recip_category
                            if analysis.baseline_volume_cc > 0.001
                                async_db_updates["_VolDelta_pct"] = string(round(analysis.volume_delta_pct, digits=1))
                                async_db_updates["_VolDelta_cc"] = string(round(analysis.volume_delta_abs_cc, digits=3))
                            end
                            if analysis.baseline_suv_max > 0.1f0
                                async_db_updates["_SUVDelta"] = string(round(analysis.suv_delta_abs, digits=1))
                                async_db_updates["_SUVDelta_pct"] = string(round(analysis.suv_delta_pct, digits=1))
                            end
                        end

                        if !isempty(async_db_updates)
                            canonical_key = string(cur_lid)
                            db = copy(lesion_db[])
                            cur_ld = copy(get(db, canonical_key, Dict{String,Any}()))
                            for (k, v) in async_db_updates
                                cur_ld[k] = v
                            end
                            db[canonical_key] = cur_ld
                            _is_autosaving[] = true
                            try
                                lesion_db[] = db
                            finally
                                _is_autosaving[] = false
                            end
                            _db_dirty[] = true
                            try ESR.invalidate_report!(cur_tp) catch; end
                            if force_overwrite && is_still_active
                                try trigger_autosave(skip_dictation=true) catch; end
                            end
                        end
                    catch e
                        @warn "Async UI metrics update failed for lesion $cur_lid" e
                    end
                end
            catch e
                @warn "Async metrics background thread error for lesion $cur_lid" e
            end
        end
    end

    function apply_state(data::AbstractDict; target_id::String = active_lesion_id[])
        _t_apply_start = time_ns()
        _is_applying_state[] = true
        _apply_state_failed[] = true
        is_syncing_selection[] = true
        # g.block_updates = true
        try
            cur_id_str = target_id
            db_updates = Dict{String, Any}()
            lid = (p = parse_lesion_id(cur_id_str)) !== nothing ? p : 1

            # Reset preset menu selection
            _set_menu_selection_string!(menu_presets, "- select preset -")

            # Restore ObservationState — must use i_selected[] for Makie to update the visual
            obs_val = get(data, "ObservationState", "UNREVIEWED")
            obs_opts = menu_obs_state.options[]
            obs_idx = findfirst(==(obs_val), obs_opts)
            _set_menu_idx!(menu_obs_state, obs_idx !== nothing ? obs_idx : 1)
            star_val = get(data, "KeyImage", "false") == "true"
            _set!(is_starred, star_val)
            _set!(btn_star.label, star_val ? "★ Key Image" : "☆ Key Image")
            _set!(btn_star.buttoncolor, star_val ? RGBf(0.9, 0.8, 0.2) : BG_PNL)
            
            # Restore RegistrationQC — must use i_selected[] for Makie to update the visual
            reg_val = get(data, "RegistrationQC", "UNREVIEWED")
            reg_opts = menu_reg_qc.options[]
            reg_idx = findfirst(==(reg_val), reg_opts)
            _set_menu_idx!(menu_reg_qc, reg_idx !== nothing ? reg_idx : 1)
            reg_comment = get(data, "RegistrationComment", "")
            _set!(tb_reg_comment.stored_string, reg_comment)
            _set!(tb_reg_comment.displayed_string, reg_comment)

            # Segmentation Origin & Expert Edits tracking
            seg_orig = get(data, "SegmentationOrigin", "AI_PRESEGMENTATION")
            _set!(current_seg_origin, String(seg_orig))
            has_edits = false
            if haskey(data, "has_expert_edits")
                v_edits = data["has_expert_edits"]
                has_edits = (v_edits === true || v_edits == "true" || v_edits == 1 || v_edits == "1")
            elseif seg_orig == "EXPERT_CORRECTION"
                has_edits = true
            end
            _set!(current_has_expert_edits, has_edits)

        t_base = get(data, "BaseAnatomy", "")
        t_side = get(data, "BaseAnatomySide", "")
        # Restore per-lesion user-edited-anatomy flag
        _saved_user_edited = let v = get(data, "_user_edited_anatomy", false)
            v === true || v == "true" || v == 1 || v == "1"
        end
        _user_edited_anatomy[] = _saved_user_edited
        
        # Physical Z-axis sanity check for BaseAnatomy
        cur_tp_san = _MEH.current_tp_index[]
        cent_san = if haskey(_MEH.lesion_centroids_cache, (cur_tp_san, lid))
            _MEH.lesion_centroids_cache[(cur_tp_san, lid)]
        elseif haskey(_MEH.lesion_centroids_cache, lid)
            _MEH.lesion_centroids_cache[lid]
        else
            nothing
        end
        cz_san = cent_san !== nothing ? cent_san[3] : 0
        LA_z = _MEH._get_la()
        if LA_z !== nothing && cz_san > 0 && !_saved_user_edited
            _, t_base = LA_z.sanitize_anatomy_by_z("", t_base, cz_san, _MEH.volume_z_size[])
            if isempty(t_base)
                delete!(data, "BaseAnatomy")
                delete!(data, "BaseAnatomySide")
                t_side = ""
            end
        end
        
        # Check if an original RTOG / clinical name is available from HDF5 or annotations
        orig_rtog_name = get(data, "ClinicalLesionName", get(data, "OriginalName", ""))
        if isempty(orig_rtog_name) && lid > 0
            tp_idx_cur = _MEH.current_tp_index[]
            orig_rtog_name = get(get(_MEH.tp_segment_names, tp_idx_cur, Dict{Int, String}()), lid, "")
        end
        
        # Resolve the raw organ name for this lesion (used for BaseAnatomy + Location auto-fill)
        raw_organ = ""
        if lid > 0 && isdefined(_MEH, :lymph_node_validation_mode) && _MEH.lymph_node_validation_mode[]
            ts_map = get(_MEH.anatomy_labels_cache, _MEH.current_tp_index[], _MEH.global_ts_names[])
            if isempty(ts_map)
                ts_map = _MEH.global_ts_names[]
            end
            raw_organ = get(ts_map, lid, "")
            if isempty(orig_rtog_name) && !isempty(raw_organ)
                orig_rtog_name = raw_organ
            end
        elseif lid > 0
            # Resolve active timepoint (handles MRI quad view / compare mode)
            tp_idx_cur = _MEH.current_tp_index[]
            if _MEH.mri_main_multimodal_mode[]
                p_hov = _MEH.current_hovered_panel[]
                if p_hov in (1, 2, 3, 4) && length(_MEH.mri_compare_tps) >= p_hov
                    tp_idx_cur = _MEH.mri_compare_tps[p_hov]
                elseif !isempty(_MEH.mri_compare_tps)
                    tp_idx_cur = _MEH.mri_compare_tps[1]
                end
            end
            is_mri_cur = uppercase(get(_MEH.tp_modalities, tp_idx_cur, "")) in ("T2", "MRI", "MR", "T1", "ADC", "DWI", "DCE", "DYNAMIC", "PROSTATE") || _MEH.mri_main_multimodal_mode[]

            # Check per-TP organ mapping first (avoids last-writer-wins from global flat map)
            tp_organs = get(_MEH.tp_organ_mapping, tp_idx_cur, Dict{Int,String}())
            raw_organ = get(tp_organs, lid, "")
            if LA_z !== nothing && cz_san > 0
                raw_organ, _ = LA_z.sanitize_anatomy_by_z(raw_organ, "", cz_san, _MEH.volume_z_size[])
            end
            # Fallback to global flat mapping
            if isempty(raw_organ)
                organ_map = _MEH.global_organ_mapping[]
                raw_organ = get(organ_map, lid, "")
                if LA_z !== nothing && cz_san > 0
                    raw_organ, _ = LA_z.sanitize_anatomy_by_z(raw_organ, "", cz_san, _MEH.volume_z_size[])
                end
            end

            # On MRI cases / timepoints, clear any stale lymph node / Inguinal assignment since MRI anatomy has no LNs
            if is_mri_cur && !_saved_user_edited && (
                (LA_z !== nothing && (LA_z.is_lymph_node_structure(raw_organ) || LA_z.is_lymph_node_structure(t_base))) ||
                occursin("Inguinal", t_base) || occursin("Inguinal", raw_organ) || occursin("Inguinal", cur_id_str)
            )
                raw_organ = ""
                t_base = ""
                t_side = ""
                delete!(data, "BaseAnatomy")
                delete!(data, "BaseAnatomySide")
            end

            # Fallback: if organ mapping is empty or "Unknown", or if auto-detected as lymph node (recheck for prostate/bone priority), run volume-based scan
            needs_atlas_scan = (isempty(raw_organ) || raw_organ == "Unknown") ||
                               (!_saved_user_edited && LA_z !== nothing && (LA_z.is_lymph_node_structure(raw_organ) || LA_z.is_lymph_node_structure(t_base))) ||
                               (is_mri_cur && !_saved_user_edited && !LA_z.is_prostate_structure(raw_organ))
            if needs_atlas_scan && (_MEH.global_ts_atlas[] !== nothing || haskey(_MEH.tp_data_cache, tp_idx_cur) || isdefined(_MEH, :get_or_load_tp_data))
                try
                    tp_idx = tp_idx_cur
                    # Load TP data to ensure native anatomy is cached
                    tp_entry = if isdefined(_MEH, :get_or_load_tp_data)
                        _MEH.get_or_load_tp_data(tp_idx)
                    else
                        lock(_MEH._tp_cache_lock) do
                            get(_MEH.tp_data_cache, tp_idx, nothing)
                        end
                    end
                    atlas = if tp_entry !== nothing && tp_entry.anatomy !== nothing
                        tp_entry.anatomy
                    elseif !is_mri_cur
                        _MEH.global_ts_atlas[]   # CT atlas fallback only for non-MRI TPs
                    else
                        nothing  # MRI TPs must NOT use CT atlas
                    end
                    prostate_default_labels = Dict{Int,String}(
                        1 => "Peripheral Zone (PZ)", 2 => "Transition Zone (TZ)", 3 => "Central Zone (CZ)",
                        4 => "Anterior Fibromuscular Stroma (AFS)", 5 => "Urethra (UR)", 6 => "Periurethral Glands (PG)",
                        7 => "Seminal Vesicle Left (SV_L)", 8 => "Seminal Vesicle Right (SV_R)"
                    )
                    ts_nm = if is_mri_cur
                        labels = get(_MEH.anatomy_labels_cache, tp_idx, Dict{Int,String}())
                        !isempty(labels) ? labels : prostate_default_labels
                    else
                        get(_MEH.anatomy_labels_cache, tp_idx, _MEH.global_ts_names[])
                    end
                    
                    # Try volume-based scan from tp_data_cache mask
                    mask_vol = tp_entry !== nothing ? tp_entry.mask : nothing
                    if mask_vol !== nothing && LA_z !== nothing
                        best = LA_z.classify_and_pick_best_organ(mask_vol, atlas, ts_nm, lid)
                        if cz_san > 0
                            best, _ = LA_z.sanitize_anatomy_by_z(best, "", cz_san, _MEH.volume_z_size[])
                        end
                        if !isempty(best)
                            raw_organ = best
                            get!(_MEH.tp_organ_mapping, tp_idx, Dict{Int,String}())[lid] = raw_organ
                            organ_map = _MEH.global_organ_mapping[]
                            organ_map[lid] = raw_organ
                            _MEH.global_organ_mapping[] = organ_map
                            if _MEH.PERF_LOG[]; println("Auto-named lesion $lid via volume scan (prostate/bone priority): '$raw_organ'"); flush(stdout); end
                        end
                    end
                    
                    # If volume scan didn't find anything, try centroid fallback
                    if isempty(raw_organ) || raw_organ == "Unknown"
                        centroid = get(_MEH.lesion_centroids_cache, (tp_idx, lid), nothing)
                        if centroid === nothing
                            centroid = get(_MEH.lesion_centroids_cache, lid, nothing)
                        end
                        if centroid !== nothing && LA_z !== nothing
                            cx, cy, cz = clamp(centroid[1], 1, size(atlas,1)), clamp(centroid[2], 1, size(atlas,2)), clamp(centroid[3], 1, size(atlas,3))
                            sphere_organ = ""
                            for radius in [0, 1, 2, 4, 8, 12, 16, 24, 32]
                                sphere_counts = Dict{Int,Int}()
                                for dx in -radius:radius, dy in -radius:radius, dz in -radius:radius
                                    if dx*dx + dy*dy + dz*dz > radius*radius
                                        continue
                                    end
                                    nx = clamp(cx + dx, 1, size(atlas, 1))
                                    ny = clamp(cy + dy, 1, size(atlas, 2))
                                    nz = clamp(cz + dz, 1, size(atlas, 3))
                                    av = Int(atlas[nx, ny, nz])
                                    if av > 0 && haskey(ts_nm, av)
                                        sphere_counts[av] = get(sphere_counts, av, 0) + 1
                                    end
                                end
                                if !isempty(sphere_counts)
                                    cand = LA_z.pick_best_organ(sphere_counts, ts_nm)
                                    if cz_san > 0
                                        cand, _ = LA_z.sanitize_anatomy_by_z(cand, "", cz_san, _MEH.volume_z_size[])
                                    end
                                    if !isempty(cand)
                                        sphere_organ = cand
                                        break
                                    end
                                end
                            end
                            if !isempty(sphere_organ)
                                raw_organ = sphere_organ
                                get!(_MEH.tp_organ_mapping, tp_idx, Dict{Int,String}())[lid] = raw_organ
                                organ_map = _MEH.global_organ_mapping[]
                                organ_map[lid] = raw_organ
                                _MEH.global_organ_mapping[] = organ_map
                                if _MEH.PERF_LOG[]; println("Auto-named lesion $lid from centroid sphere at [$cx,$cy,$cz]: '$raw_organ'"); flush(stdout); end
                            end
                        end
                    end
                    # If still empty on MRI, safely default to Prostate
                    if is_mri_cur && (isempty(raw_organ) || raw_organ == "Unknown")
                        raw_organ = "Prostate"
                        get!(_MEH.tp_organ_mapping, tp_idx, Dict{Int,String}())[lid] = raw_organ
                        _MEH.global_organ_mapping[][lid] = raw_organ
                    end
                catch e
                    @warn "Anatomy atlas lookup for lesion $lid failed: $e"
                end
            end
        end
        
        # Fallback: if atlas scan didn't find raw_organ, try the HDF5 segment name
        if (isempty(raw_organ) || raw_organ == "Unknown") && !isempty(orig_rtog_name)
            lc = lowercase(orig_rtog_name)
            if !startswith(lc, "segment") && !startswith(lc, "unknown") && !startswith(lc, "artificial_") && !startswith(lc, "lesion") && !occursin("postprocessed", lc)
                cand_sn = orig_rtog_name
                if LA_z !== nothing && cz_san > 0
                    cand_sn, _ = LA_z.sanitize_anatomy_by_z(cand_sn, "", cz_san, _MEH.volume_z_size[])
                end
                raw_organ = cand_sn
            end
        end
        
        # Head / skull fallback when cz_san >= 240 and raw_organ is still empty or unknown
        if (isempty(raw_organ) || raw_organ == "Unknown") && cz_san >= 240
            saved_type = get(data, "LesionType", "")
            if saved_type == "Bone Meta"
                raw_organ = "skull"
            elseif saved_type in ("Lymph Node", "Lymph Node Meta")
                raw_organ = "Neck_Level_IIa_Upper_Jugular_Right"
            elseif cz_san >= 270
                raw_organ = "brain"
            else
                raw_organ = "skull"
            end
            tp_idx_cur = _MEH.current_tp_index[]
            get!(_MEH.tp_organ_mapping, tp_idx_cur, Dict{Int,String}())[lid] = raw_organ
            _MEH.global_organ_mapping[][lid] = raw_organ
        end

        # Lookup the anatomy ontology entry (used for lesion_type, BaseAnatomy, and Location)
        raw_organ_for_type = raw_organ
        json_entry = (!isempty(raw_organ) && raw_organ != "Unknown") ? lookup_anatomy(raw_organ) : nothing
        if json_entry === nothing && !isempty(t_base)
            json_entry = lookup_anatomy(t_base)
        end
        anat_entry = json_entry

        t_type = if haskey(data, "LesionType")
            data["LesionType"]
        elseif json_entry !== nothing
            get(json_entry, "lesion_type", "Organ Meta")
        else
            # Keyword fallback for organs not in JSON mapping
            base_anat = lowercase(get(data, "BaseAnatomy", t_base))
            raw_organ_lc = lowercase(raw_organ)
            seg_name_for_type = ""
            if isdefined(_MEH, :tp_segment_names)
                tp_segs = get(_MEH.tp_segment_names, _MEH.current_tp_index[], Dict{Int,String}())
                seg_name_for_type = lowercase(get(tp_segs, lid, ""))
            end
            combined = base_anat * " " * raw_organ_lc * " " * seg_name_for_type
            
            muscle_kws = ["gluteus", "autochthon", "iliopsoas", "pectoralis", "subscapularis",
                          "supraspinatus", "infraspinatus", "latissimus", "rectus_abdominis",
                          "oblique", "erector", "trapezius", "deltoid", "sartorius", "quadriceps",
                          "scalene", "platysma", "masseter", "temporalis", "pterygoid",
                          "coracobrachial", "serratus", "teres_major", "triceps", "psoas",
                          "quadratus", "sternocleidomastoid", "pharyngeal", "prevertebral",
                          "tongue", "digastric", "thigh_medial", "thigh_posterior",
                          "levator_scapulae", "sterno_thyroid", "thyrohyoid", "transversospinalis", "muscle"]
            is_muscle_kw = any(kw -> occursin(kw, combined), muscle_kws)

            bone_kws = ["femur", "hip", "vertebra", "rib", "sacrum", "clavicula",
                        "clavicle", "humerus", "scapula", "sternum", "skull",
                        "palate", "bone", "spine", "ilium", "ischium", "pubis",
                        "tibia", "radius", "carpal", "tarsal", "costal_cartilage",
                        # German bone keywords from RTOG naming
                        "knochen", "skelett", "wirbel", "rippe", "becken", "kamm"]
            vascular_exclusions = ["vena", "artery", "vein", "vessel", "trunk"]
            
            is_bone_kw = !is_muscle_kw && any(kw -> occursin(kw, combined), bone_kws) &&
                         !any(v -> occursin(v, combined), vascular_exclusions)
            
            # Only consider bone_subsegments_cache if it actually has non-empty data
            has_real_bone_subseg = if haskey(_MEH.bone_subsegments_cache, (_MEH.current_tp_index[], lid))
                cached_data = _MEH.bone_subsegments_cache[(_MEH.current_tp_index[], lid)]
                cached_data isa Tuple && length(cached_data) >= 2 &&
                    (!isempty(cached_data[1]) || !isempty(cached_data[2]))
            else
                false
            end
            
            LA = _MEH._get_la()
            is_ln_struct = LA !== nothing && LA.is_lymph_node_structure(raw_organ)
            if occursin("prostate", combined) || occursin("prostat", combined)
                "Prostate"
            elseif is_ln_struct || occursin("lymph", combined) || occursin("node", combined) || occursin("knoten", combined)
                "Lymph Node Meta"
            elseif is_muscle_kw
                "Technical Artifact"
            elseif is_bone_kw || (has_real_bone_subseg && !is_muscle_kw)
                "Bone Meta"
            else
                "Organ Meta"
            end
        end
        update_type_buttons(t_type)
        _t_type = round((time_ns()-_t_apply_start)/1e6, digits=1)

        # ── Muscular false positive & edge-slice artefact detection ───────
        LA_mod = _MEH._get_la()
        is_ln = (LA_mod !== nothing && !isempty(raw_organ) && LA_mod.is_lymph_node_structure(raw_organ)) ||
                (t_type in ("Lymph Node", "Lymph Node Meta"))
        is_muscle_lesion = !is_ln && ((json_entry !== nothing && (get(json_entry, "is_muscle", false) || get(json_entry, "lesion_type", "") == "Technical Artifact")) ||
                           t_type == "Technical Artifact")
        if is_muscle_lesion && !haskey(data, "Certainty")
            if haskey(field_widgets, "Alternative Hypothesis (False Positive)") && field_widgets["Alternative Hypothesis (False Positive)"] isa Menu
                _set_menu_selection_string!(field_widgets["Alternative Hypothesis (False Positive)"], "Technical Artifact")
            end
            if haskey(field_widgets, "Certainty")
                cert_w = field_widgets["Certainty"]
                if cert_w isa Slider
                    cert_w.selected_index[] = 1  # minimum of slider range
                    try set_close_to!(cert_w, first(cert_w.range[])) catch; end
                elseif cert_w isa Menu
                    _set_menu_selection_string!(cert_w, "0")
                end
            end
            data["Alternative Hypothesis (False Positive)"] = "Technical Artifact"
            data["Certainty"] = "0"
            data["LesionType"] = "Technical Artifact"
            db_updates["Alternative Hypothesis (False Positive)"] = "Technical Artifact"
            db_updates["Certainty"] = "0"
            db_updates["LesionType"] = "Technical Artifact"
            if _MEH.PERF_LOG[]; println("Muscular artefact: lesion $lid → Technical Artifact, Certainty=0"); flush(stdout); end
        end

        centroid = cent_san
        z_slice = centroid !== nothing ? centroid[3] : (cz_san > 0 ? cz_san : 0)
        total_z = _MEH.volume_z_size[] > 0 ? _MEH.volume_z_size[] : 326
        if lid > 0 && z_slice > 0
            if (z_slice <= 2 || z_slice >= total_z - 1) && (!haskey(data, "Certainty") || !haskey(data, "NoCTCorrelate"))
                # Set Alternative Hypothesis to "Technical Artifact"
                if haskey(field_widgets, "Alternative Hypothesis (False Positive)") && field_widgets["Alternative Hypothesis (False Positive)"] isa Menu
                    _set_menu_selection_string!(field_widgets["Alternative Hypothesis (False Positive)"], "Technical Artifact")
                end
                # Set Certainty to 0
                if haskey(field_widgets, "Certainty")
                    cert_w = field_widgets["Certainty"]
                    if cert_w isa Slider
                        cert_w.selected_index[] = 1  # minimum of slider range
                        try set_close_to!(cert_w, first(cert_w.range[])) catch; end
                    elseif cert_w isa Menu
                        _set_menu_selection_string!(cert_w, "0")
                    end
                end
                # Set No CT Correlate
                _set!(no_ct_toggle.active, true)
                data["NoCTCorrelate"] = "true"
                db_updates["NoCTCorrelate"] = "true"

                # Set LesionType to Technical Artifact
                t_type = "Technical Artifact"
                try update_type_buttons("Technical Artifact") catch; end
                data["LesionType"] = "Technical Artifact"
                db_updates["LesionType"] = "Technical Artifact"

                # Set ObservationState to ACCEPTED if unreviewed or missing
                if !haskey(data, "ObservationState") || data["ObservationState"] == "UNREVIEWED"
                    _set_menu_selection_string!(menu_obs_state, "ACCEPTED")
                    data["ObservationState"] = "ACCEPTED"
                    db_updates["ObservationState"] = "ACCEPTED"
                end

                # Persist in data and db_updates
                data["Alternative Hypothesis (False Positive)"] = "Technical Artifact"
                data["Certainty"] = "0"
                db_updates["Alternative Hypothesis (False Positive)"] = "Technical Artifact"
                db_updates["Certainty"] = "0"

                # Propagate to linked descendants
                try
                    db_prop = copy(lesion_db[])
                    propagate_metadata_to_descendants!(lid, cur_tp_san, db_updates, db_prop)
                    lesion_db[] = db_prop
                catch e
                    @debug "Edge slice propagation failed: $e"
                end

                if _MEH.PERF_LOG[]; println("Edge-slice artefact: lesion $lid z=$z_slice/$total_z → Technical Artifact, Certainty=0, NoCTCorrelate=true"); flush(stdout); end
            end
        end

        # If t_base was previously set to a lymph node but raw_organ is actually a prostate structure, override!
        if !_saved_user_edited && LA_z !== nothing && !isempty(raw_organ) && LA_z.is_prostate_structure(raw_organ) && LA_z.is_lymph_node_structure(t_base)
            t_base = ""
            t_side = ""
            delete!(data, "BaseAnatomy")
            delete!(data, "BaseAnatomySide")
        end

        # Auto-detect BaseAnatomy from max_anatomy JSON mapping if not saved
        if isempty(t_base) && anat_entry !== nothing
            t_base = get(anat_entry, "detailed", "")
            auto_side = get(anat_entry, "side", "")
            if isempty(t_side) && !isempty(auto_side)
                t_side = auto_side
            end
            if _MEH.PERF_LOG[]; println("Auto-detected BaseAnatomy for lesion $lid: '$t_base' (side='$t_side') from organ '$raw_organ'"); flush(stdout); end
        elseif isempty(t_base) && !isempty(raw_organ) && raw_organ != "Unknown"
            # Fallback to old map_ts_to_anatomy for unknown organs
            t_base, auto_side = map_ts_to_anatomy(raw_organ)
            if isempty(t_side) && !isempty(auto_side)
                t_side = auto_side
            end
            if _MEH.PERF_LOG[]; println("Auto-detected BaseAnatomy for lesion $lid: '$t_base' (side='$t_side') via keyword fallback from '$raw_organ'"); flush(stdout); end
        end
        
        # ── Override BaseAnatomy with formatted clinical station name for LN / Prostate ──
        # Skip if user manually edited anatomy — respect their choice
        LA_ba = _MEH._get_la()
        if !_saved_user_edited && LA_ba !== nothing && !isempty(raw_organ) && LA_ba.is_prostate_structure(raw_organ)
            t_type = "Prostate"
        elseif !_saved_user_edited && LA_ba !== nothing && !isempty(raw_organ) && LA_ba.is_lymph_node_structure(raw_organ)
            formatted_ba = LA_ba.format_clinical_station_name(raw_organ)
            if !isempty(formatted_ba)
                t_base = formatted_ba
            end
        end
        
        # Persist newly determined anatomy in db_updates (only for auto-detected, not user-edited)
        if !_saved_user_edited && !isempty(t_base)
            db_updates["BaseAnatomy"] = t_base
            if !isempty(t_side)
                db_updates["BaseAnatomySide"] = t_side
            end
            db_updates["LesionType"] = t_type
        end
        
        # ── Auto-fill Anatomic Location & Sublocation (independent of BaseAnatomy) ──
        # These run whenever the fields are empty, even if BaseAnatomy is already saved
        existing_loc = get(data, "Anatomic Location", "")
        existing_subloc = get(data, "Anatomical Sublocation", "")
        
        if anat_entry !== nothing
            anat_loc = get(anat_entry, "anatomic_location", "")
            anat_subloc = get(anat_entry, "anatomical_sublocation", "")
            @debug "[PREFILL] anat_entry for raw_organ: loc, subloc"
            
            # Cross-check: if t_type contradicts anat_loc from JSON (e.g., type=Bone Meta but loc=Muscle),
            # override with the correct location for the detected type
            is_muscle_loc = occursin("Soft Tissue", anat_loc) || occursin("Muscle", anat_loc)
            if is_muscle_loc && t_type == "Bone Meta"
                # Bone lesion wrongly mapped to muscle — determine correct skeleton location from BaseAnatomy
                base_lc = lowercase(t_base)
                if any(kw -> occursin(kw, base_lc), ["femur", "humerus", "tibia", "scapula", "radius", "carpal", "tarsal"])
                    anat_loc = "Appendicular Skeleton (Limbs, Scapulae, Hands, Feet)"
                else
                    anat_loc = "Axial Skeleton (Spine, Pelvis, Ribs, Skull, Sternum, Clavicles)"
                end
                anat_subloc = "Medullary Cavity (Intramedullary/Marrow)"
            elseif is_muscle_loc && t_type == "Organ Meta"
                anat_loc = "Solid Organ / Viscera"
                anat_subloc = ""
            elseif is_muscle_loc && (t_type == "Lymph Node" || t_type == "Lymph Node Meta")
                anat_loc = "Pelvic Lymph Node"
                anat_subloc = ""
            end
            
            # Auto-fill Anatomic Location if empty OR if currently wrong (muscle for bone/organ)
            target_loc = anat_loc
            if isempty(existing_loc) && !isempty(target_loc)
                data["Anatomic Location"] = target_loc
                db_updates["Anatomic Location"] = target_loc
                @debug "[PREFILL] Auto-filled Anatomic Location='$target_loc'"
            elseif !isempty(existing_loc) && (occursin("Soft Tissue", existing_loc) || occursin("Muscle", existing_loc)) && 
                   t_type in ["Bone Meta", "Organ Meta", "Lymph Node", "Lymph Node Meta", "Prostate"] && !isempty(target_loc)
                # Override existing wrong muscle/soft-tissue location for non-muscle types
                data["Anatomic Location"] = target_loc
                db_updates["Anatomic Location"] = target_loc
                @debug "[PREFILL] Overriding wrong Anatomic Location from '$existing_loc' to '$target_loc' (type=$t_type)"
            end
            
            # Auto-fill Anatomical Sublocation if empty
            if isempty(existing_subloc) && !isempty(anat_subloc)
                data["Anatomical Sublocation"] = anat_subloc
                db_updates["Anatomical Sublocation"] = anat_subloc
                @debug "[PREFILL] Auto-filled Anatomical Sublocation='$anat_subloc'"
            elseif !isempty(existing_subloc) && (occursin("Muscular", existing_subloc) || occursin("Fascial", existing_subloc)) &&
                   t_type in ["Bone Meta", "Organ Meta", "Lymph Node", "Lymph Node Meta", "Prostate"] && !isempty(anat_subloc)
                data["Anatomical Sublocation"] = anat_subloc
                db_updates["Anatomical Sublocation"] = anat_subloc
                @debug "[PREFILL] Overriding wrong Anatomical Sublocation to '$anat_subloc' (type=$t_type)"
            end
        else
            # No JSON entry found — use t_type + keywords to determine location/sublocation
            fallback_loc = ""
            fallback_subloc = ""
            raw_lc = lowercase(raw_organ)
            base_lc = lowercase(t_base)
            combined_lc = raw_lc * " " * base_lc
            
            if t_type == "Bone Meta"
                if any(kw -> occursin(kw, combined_lc), ["femur", "humerus", "tibia", "scapula", "radius", "carpal", "tarsal"])
                    fallback_loc = "Appendicular Skeleton (Limbs, Scapulae, Hands, Feet)"
                else
                    fallback_loc = "Axial Skeleton (Spine, Pelvis, Ribs, Skull, Sternum, Clavicles)"
                end
                fallback_subloc = "Medullary Cavity (Intramedullary/Marrow)"
            elseif t_type == "Technical Artifact"
                fallback_loc = "General Soft Tissue (Muscles, Subcutaneous)"
                fallback_subloc = "Muscular / Fascial"
            elseif t_type == "Organ Meta"
                # Try to determine specific organ location
                if any(kw -> occursin(kw, combined_lc), ["liver", "spleen", "pancreas", "kidney", "adrenal", "gallbladder"])
                    fallback_loc = "Solid Organ / Viscera"
                elseif any(kw -> occursin(kw, combined_lc), ["lung", "trachea", "bronch"])
                    fallback_loc = "Solid Organ / Viscera"
                elseif any(kw -> occursin(kw, combined_lc), ["bladder"])
                    fallback_loc = "Urinary Bladder"
                else
                    fallback_loc = "Solid Organ / Viscera"
                end
            elseif t_type == "Lymph Node" || t_type == "Lymph Node Meta"
                LA_mod2 = _MEH._get_la()
                if LA_mod2 !== nothing
                    fallback_loc, fallback_subloc = LA_mod2.classify_lymph_node_location(raw_organ)
                else
                    fallback_loc = "Pelvic Lymph Node"
                end
            elseif t_type == "Prostate"
                fallback_loc = "Prostate Gland"
                fallback_subloc = "Prostate Peripheral Zone (PZ)"
            end
            
            if isempty(existing_loc) && !isempty(fallback_loc)
                data["Anatomic Location"] = fallback_loc
                db_updates["Anatomic Location"] = fallback_loc
                @debug "[PREFILL] Keyword-fallback Anatomic Location='$fallback_loc' (type=$t_type, raw=$raw_organ)"
            end
            if isempty(existing_subloc) && !isempty(fallback_subloc)
                data["Anatomical Sublocation"] = fallback_subloc
                db_updates["Anatomical Sublocation"] = fallback_subloc
                @debug "[PREFILL] Keyword-fallback Anatomical Sublocation='$fallback_subloc'"
            end
        end
        
        # ── Auto-rename generic or stale lesion entries when anatomy is determined ──
        is_generic_name = occursin("New Lesion", cur_id_str) || 
                          occursin("Lesion $lid", cur_id_str) || 
                          occursin("Lesion $(lid):", cur_id_str) || 
                          strip(cur_id_str) == string(lid) || 
                          startswith(lowercase(strip(cur_id_str)), "lesion")
        is_stale_ln_on_mri = (is_mri_cur || (LA_z !== nothing && LA_z.is_prostate_structure(raw_organ))) &&
                             (occursin("Inguinal", cur_id_str) || occursin("Lymph", cur_id_str) || occursin("Node", cur_id_str))
        cur_clean_nm = replace(cur_id_str, Regex("^$(lid):\\s*") => "")
        loc_cur_nm = get(data, "Anatomic Location", "")
        type_cur_nm = get(data, "LesionType", active_lesion_type[])
        has_stale_contradictory_name = !is_mri_cur && !isempty(cur_clean_nm) && !startswith(lowercase(cur_clean_nm), "nnunet") &&
                                       (_saved_user_edited ||
                                        (!_is_anatomy_compatible_with_location(cur_clean_nm, loc_cur_nm, type_cur_nm) &&
                                         _is_anatomy_compatible_with_location(t_base, loc_cur_nm, type_cur_nm)))
        if lid > 0 && (is_generic_name || is_stale_ln_on_mri || has_stale_contradictory_name) && !isempty(t_base)
            _, _, expected_disp = _format_lesion_display_name(lid, t_base, t_side)
            if !isempty(expected_disp) && expected_disp != cur_id_str
                renamed = _sync_active_lesion_anatomy_name!(lid, t_base, t_side; user_edited=_saved_user_edited, sync_db=true, update_organ_map=true)
                if !isempty(renamed)
                    cur_id_str = renamed
                    if _MEH.PERF_LOG[]; println("Auto-renamed lesion to '$renamed'"); flush(stdout); end
                end
            end
        end
        
        # Set Base Anatomy menu selection
        _set_menu_selection_string!(menu_base_anat, t_base; all_opts = ba_all_opts)
        _set_menu_selection_string!(menu_side, t_side)
        
        # ── Restore OntologyBuilder anatomical detail rows ─────────────────
        anat_details_raw = get(data, "Anatomical Details", "")
        if !isempty(anat_details_raw)
            parts = split(anat_details_raw, " | ")
            count = min(length(parts), MAX_ANAT_ROWS)
            for i in 1:count
                p = strip(parts[i])
                colon = findfirst(':', p)
                if colon !== nothing
                    rel_str = strip(p[1:colon-1])
                    struct_str = strip(p[colon+1:end])
                else
                    rel_str = ""
                    struct_str = p
                end
                _set_menu_selection_string!(anat_rel_menus[i], rel_str)
                _set_menu_selection_string!(anat_struct_menus[i], struct_str)
            end
            anat_active_count[] = count
        else
            # ── Auto-generate Anatomical Details for lymph node lesions ──────
            auto_details = ""
            LA_ad = _MEH._get_la()
            if LA_ad !== nothing && !isempty(raw_organ) && LA_ad.is_lymph_node_structure(raw_organ)
                # Try volume-based multi-row generation from atlas overlap
                if _MEH.global_ts_atlas[] !== nothing
                    try
                        atlas_ad = _MEH.global_ts_atlas[]
                        ts_nm_ad = _MEH.global_ts_names[]
                        mask_vol_ad = lock(_MEH._tp_cache_lock) do
                            haskey(_MEH.tp_data_cache, _MEH.current_tp_index[]) ? _MEH.tp_data_cache[_MEH.current_tp_index[]].mask : nothing
                        end
                        if mask_vol_ad !== nothing && lid > 0
                            counts_ad = LA_ad.count_atlas_overlap(mask_vol_ad, atlas_ad, lid, ts_nm_ad)
                            auto_details = LA_ad.generate_detailed_anatomy_rows(counts_ad, ts_nm_ad; max_rows=4)
                        end
                    catch e
                        @debug "[ANAT_DETAILS] Atlas overlap failed: $e"
                    end
                end
                # Fallback: single row from raw_organ name
                if isempty(auto_details)
                    formatted = LA_ad.format_clinical_station_name(raw_organ)
                    if !isempty(formatted)
                        auto_details = "Inside / Contained In:$formatted"
                    end
                end
            end

            if !isempty(auto_details)
                # Parse and set the auto-generated details
                data["Anatomical Details"] = auto_details
                db_updates["Anatomical Details"] = auto_details
                auto_parts = split(auto_details, " | ")
                auto_count = min(length(auto_parts), MAX_ANAT_ROWS)
                for i in 1:auto_count
                    p = strip(auto_parts[i])
                    colon = findfirst(':', p)
                    if colon !== nothing
                        rel_str = strip(p[1:colon-1])
                        struct_str = strip(p[colon+1:end])
                    else
                        rel_str = ""
                        struct_str = p
                    end
                    _set_menu_selection_string!(anat_rel_menus[i], rel_str)
                    _set_menu_selection_string!(anat_struct_menus[i], struct_str)
                end
                anat_active_count[] = auto_count
                @debug "[ANAT_DETAILS] Auto-generated $(auto_count) rows for lymph node lesion $lid"
            else
                # Clear all rows
                for i in 1:MAX_ANAT_ROWS
                    _set_menu_selection_string!(anat_rel_menus[i], "")
                    _set_menu_selection_string!(anat_struct_menus[i], "")
                end
                _set!(anat_active_count, 0)
            end
        end
        
        # ── Auto-fill Lesion tracking name ────────────────────────────────
        tp_idx = _MEH.current_tp_index[]
        modality = get(_MEH.tp_modalities, tp_idx, "PET")
        pat_id = _MEH.patient_id[]
        
        if !haskey(data, "Lesion tracking name?") || isempty(get(data, "Lesion tracking name?", ""))
            tracking_name = generate_tracking_name(lid, t_base, tp_idx, modality, pat_id)
            if haskey(field_widgets, "Lesion tracking name?") && field_widgets["Lesion tracking name?"] isa Textbox
                field_widgets["Lesion tracking name?"].stored_string[] = tracking_name
            end
            # Also store in db_updates so it persists
            db_updates["Lesion tracking name?"] = tracking_name
        end
        
        # ── Async SUV, Volume and Match Analysis ─────────────────────────
        _t_anatomy = round((time_ns()-_t_apply_start)/1e6, digits=1)
        _set!(lbl_suv_comparison.text, "...")
        _set!(lbl_match_analysis.text, "...")

        cur_lid = lid
        cur_tp = tp_idx
        cur_cv = cv_active[]
        cur_data = copy(data)
        cur_lesion_type = try; active_lesion_type[]; catch; ""; end
        cur_radioligand = menu_radioligand.selection[] !== nothing ? String(menu_radioligand.selection[]) : ""

        _recompute_and_apply_lesion_metrics!(cur_lid, cur_tp, cur_data, cur_lesion_type, cur_radioligand, cur_cv; force_overwrite=false)
        _t_suv = round((time_ns()-_t_apply_start)/1e6, digits=1)
        
        # ── Restore No CT Correlate toggle ───────────────────────────────
        _nct = get(data, "NoCTCorrelate", false)
        no_ct_val = _nct === true || _nct == "true" || _nct == "1" || _nct == 1
        _set!(no_ct_toggle.active, no_ct_val)
        
        # (Windowing restoration removed to prevent jumping when navigating lesions)

        for q in schema
            w = get(field_widgets, q.short, nothing)
            w === nothing && continue
            val = get(data, q.short, nothing)
            if w isa Textbox
                target_str = val === nothing ? "" : string(val)
                if (q.short == "SUV max" || q.short == "SUV mean") && (occursin(":", target_str) || occursin(";", target_str))
                    parsed_f = parse_suv_fields(target_str)
                    k = q.short == "SUV max" ? "max" : "mean"
                    num = get(parsed_f, k, 0.0f0)
                    target_str = num > 0 ? string(round(num, digits=1)) : "0.0"
                end
                _set_tb_val!(w, target_str)
            elseif w isa Menu
                if val !== nothing && !isempty(string(val))
                    val_str = string(val)
                    _set_menu_selection_string!(w, val_str; all_opts = get(schema_opts_obs, q.short, nothing))
                else
                    if q.short == "Radioligand Type"
                        opts = w.options[]
                        ga_idx = findfirst(==("68Ga-PSMA-11"), opts)
                        _set_menu_idx!(w, ga_idx !== nothing ? ga_idx : 1)
                    elseif !isempty(q.default_answer)
                        opts = w.options[]
                        d_idx = findfirst(==(q.default_answer), opts)
                        _set_menu_idx!(w, d_idx !== nothing ? d_idx : 1)
                    else
                        _set_menu_idx!(w, 1)
                    end
                end
            elseif w isa Slider
                if val !== nothing
                    parsed = val isa Integer ? Int(val) : tryparse(Int, string(val))
                    if parsed !== nothing
                        r = w.range[]
                        clamped = clamp(parsed, first(r), last(r))
                        new_idx = clamped - first(r) + 1
                        if w.selected_index[] != new_idx
                            w.selected_index[] = new_idx
                        end
                        try set_close_to!(w, clamped) catch; end
                    end
                else
                    # Default: use the default_answer from QuestionDef
                    def = isempty(q.default_answer) ? last(w.range[]) : (tryparse(Int, q.default_answer) !== nothing ? parse(Int, q.default_answer) : last(w.range[]))
                    new_idx = def - first(w.range[]) + 1
                    if w.selected_index[] != new_idx
                        w.selected_index[] = new_idx
                    end
                    try set_close_to!(w, def) catch; end
                end
            end
        end
        rl_raw = get(data, "RadLex", "")
        target_radlex = isempty(rl_raw) ? String[] : String.(split(rl_raw, " | "))
        if radlex_selected[] != target_radlex
            radlex_selected[] = target_radlex
        end
        cdb = Dict{String,String}()
        for (k, v) in data
            startswith(k, "Custom:") && (cdb[k[8:end]] = v)
        end
        custom_db[] = cdb
        
        target_dict = if current_dict_lang[] == "EN"
            en_val = get(data, "RadiologicalDictationEN", get(_MEH.tp_english_descriptions, _MEH.current_tp_index[], ""))
            isempty(en_val) ? get(data, "RadiologicalDictation", get(_MEH.tp_descriptions, _MEH.current_tp_index[], "")) : en_val
        else
            get(data, "RadiologicalDictation", get(_MEH.tp_descriptions, _MEH.current_tp_index[], ""))
        end
        _set!(dict_text, target_dict)
        
        target_rpt = get(data, "RadiologicalReportOutput", "")
        if occursin("Connection Error", target_rpt)
            target_rpt = ""
        end
        if !isempty(target_rpt)
            _set!(report_text, target_rpt)
            _set_tb_val!(rpt_tb, target_rpt)
            _set!(lbl_dict_status.text, "Status: Loaded saved report")
            _set!(lbl_dict_status.color, SUBTXT)
        else
            _set!(report_text, "(Click 'Generate' to create longitudinal radiological dictation for this time point via Qwen 3.5 397B...)")
            _set_tb_val!(rpt_tb, "")
            _set!(lbl_dict_status.text, "Status: Ready (Model: Qwen 3.5 397B)")
            _set!(lbl_dict_status.color, SUBTXT)
        end
        
        # ── Single batch commit for all metadata updates ──────────────────
        _t_fields = round((time_ns()-_t_apply_start)/1e6, digits=1)
        if !isempty(db_updates)
            canonical_key = string(lid)
            db = copy(lesion_db[])
            cur_ld = copy(get(db, canonical_key, Dict{String,Any}()))
            for (k, v) in db_updates
                cur_ld[k] = v
            end
            db[canonical_key] = cur_ld
            lesion_db[] = db
            # Invalidate cached E-PSMA report so next access rebuilds with new metadata
            try ESR.invalidate_report!(_MEH.current_tp_index[]) catch; end
        end
        _t_total = round((time_ns()-_t_apply_start)/1e6, digits=1)
        println("[APPLY] type=$(_t_type)ms anat=$(_t_anatomy)ms suv=$(_t_suv)ms fields=$(_t_fields)ms TOTAL=$(_t_total)ms"); flush(stdout)
        
        # Apply dynamic visibility after state is loaded
        update_dynamic_visibility!(active_lesion_type[])
        
        _apply_state_failed[] = false
        finally
            # Yield to let any pending reactive Observable callbacks fire
            # while the guard is still set (prevents spurious autosave triggers)
            yield()
            _is_applying_state[] = false
            is_syncing_selection[] = false
        end
    end

    # ── Refresh Anatomy button handler ────────────────────────────────────────
    on(btn_refresh_anat.clicks) do _
        cur_id_str = active_lesion_id[]
        lid = parse_lesion_id(cur_id_str)
        (lid === nothing || lid <= 0) && return
        try
            tp_idx = _MEH.current_tp_index[]
            canonical_key = string(lid)
            
            # 1. Clear cached organ mappings across caches
            tp_organs = get(_MEH.tp_organ_mapping, tp_idx, Dict{Int,String}())
            delete!(tp_organs, lid)
            organ_map = _MEH.global_organ_mapping[]
            delete!(organ_map, lid)
            _MEH.global_organ_mapping[] = organ_map
            for seg_dict in values(_MEH.tp_segment_names)
                delete!(seg_dict, lid)
            end
            
            # Reset user-edited flag so fresh atlas detection takes effect
            _user_edited_anatomy[] = false

            # 2. Directly clear anatomy-related fields from lesion_db for all keys of this lesion
            db = copy(lesion_db[])
            for (k, entry) in db
                if parse_lesion_id(k) == lid && entry isa AbstractDict
                    for fld in ["BaseAnatomy", "BaseAnatomySide", "Side", "Anatomic Location", "Anatomical Sublocation", "Anatomical Details", "ClinicalLesionName", "OriginalName", "LesionType", "_user_edited_anatomy"]
                        delete!(entry, fld)
                    end
                end
            end
            lesion_db[] = db

            # 3. Clear fields from local state dictionary
            data = get_lesion_state(db, cur_id_str)
            for fld in ["BaseAnatomy", "BaseAnatomySide", "Side", "Anatomic Location", "Anatomical Sublocation", "Anatomical Details", "ClinicalLesionName", "OriginalName", "LesionType", "_user_edited_anatomy"]
                delete!(data, fld)
            end

            # 4. Re-run apply_state which will re-classify from live atlas with physical Z-constraint
            apply_state(data; target_id = cur_id_str)

            # 5. Collect freshly applied state and persist to database & disk
            refreshed_state = collect_state()
            new_anat = get(refreshed_state, "BaseAnatomy", "")
            new_side = get(refreshed_state, "BaseAnatomySide", "")
            clean_name = ""
            full_name = ""
            if !isempty(new_anat)
                clean_name = replace(new_anat, r"\s*\(UBERON\)" => "")
                clean_name = titlecase(replace(clean_name, "_" => " "))
                side_prefix = (isempty(new_side) || new_side == "None") ? "" : "$new_side "
                full_name = side_prefix * clean_name
                refreshed_state["_display_name"] = "$lid: $full_name"
            else
                refreshed_state["_display_name"] = cur_id_str
            end

            # Update in-memory organ & segment caches
            if !isempty(clean_name)
                target_om = get!(_MEH.tp_organ_mapping, tp_idx, Dict{Int, String}())
                target_om[lid] = clean_name
                _MEH.global_organ_mapping[][lid] = clean_name
                target_sn = get!(_MEH.tp_segment_names, tp_idx, Dict{Int, String}())
                target_sn[lid] = full_name
            end

            db = copy(lesion_db[])
            old_st = get(db, canonical_key, Dict{String,Any}())
            if old_st isa AbstractDict && !isempty(old_st)
                try _append_edit_history!(refreshed_state, old_st) catch; end
            end
            db[canonical_key] = refreshed_state
            lesion_db[] = db
            _db_dirty[] = true

            # Direct active dataset HDF5 persistence
            try
                h5_active = _MEH.h5_path_ref[]
                if !isempty(h5_active) && isfile(h5_active)
                    persist_to_active_dataset_h5!(db, h5_active)
                end
            catch e
                @warn "Active HDF5 persistence on refresh failed" e
            end

            try
                h5_target = DEFAULT_HDF5_PATH
                try
                    h5_act = _MEH.h5_path_ref[]
                    if !isempty(h5_act) && isfile(h5_act)
                        h5_target = h5_act
                    end
                catch; end
                put!(db_channel, SaveDBMessage(db, global_app_state, save_path, h5_target))
            catch; end

            # 6. Update dropdown option display name in lesion_ids & les_menu
            if !isempty(full_name)
                new_display = "$lid: $full_name"
                curr_opts = copy(lesion_ids[])
                idx = findfirst(opt -> parse_lesion_id(opt) == lid, curr_opts)
                if idx !== nothing
                    curr_opts[idx] = new_display
                    is_syncing_selection[] = true
                    try
                        lesion_ids[] = curr_opts
                        les_menu.options[] = curr_opts
                        les_menu.selection[] = new_display
                        les_menu.i_selected[] = idx
                        _skip_apply_state[] = true
                        active_lesion_id[] = new_display
                    finally
                        is_syncing_selection[] = false
                    end
                end
            end

            if _MEH.PERF_LOG[]; println("🔄 Refreshed anatomy for lesion $lid: $(get(refreshed_state, "BaseAnatomy", "unknown"))"); flush(stdout); end
        catch e
            @warn "Refresh anatomy failed for lesion $lid: $e" exception=(e, catch_backtrace())
        end
    end
    _lmw_observables[:btn_refresh_anat] = btn_refresh_anat
    _lmw_observables[:menu_presets] = menu_presets
    _lmw_observables[:btn_add_preset] = btn_add_preset

    function apply_preset_to_active_lesion!(preset_name::String)
        presets = load_metadata_presets()
        haskey(presets, preset_name) || return false
        p_data = presets[preset_name]
        
        cur_id = active_lesion_id[]
        cur_lid = parse_lesion_id(cur_id)
        (cur_lid === nothing || cur_lid <= 0) && return false
        cur_tp = try _MEH.current_tp_index[] catch; 0 end

        _is_applying_state[] = true
        is_syncing_selection[] = true
        try
            # 1. LesionType
            if haskey(p_data, "LesionType")
                t_type = String(p_data["LesionType"])
                active_lesion_type[] = t_type
                try update_type_buttons(t_type) catch; end
            end
            
            # 2. ObservationState
            if haskey(p_data, "ObservationState")
                _set_menu_selection_string!(menu_obs_state, String(p_data["ObservationState"]))
            end
            
            # 3. NoCTCorrelate
            if haskey(p_data, "NoCTCorrelate")
                no_ct_val = p_data["NoCTCorrelate"] in ("true", true, 1, "1")
                _set!(no_ct_toggle.active, no_ct_val)
            end
            
            # 4. BaseAnatomy & Side
            if haskey(p_data, "BaseAnatomy")
                ba = String(p_data["BaseAnatomy"])
                _set_menu_selection_string!(menu_base_anat, ba; all_opts = ba_all_opts)
                _user_edited_anatomy[] = true
            end
            if haskey(p_data, "BaseAnatomySide")
                _set_menu_selection_string!(menu_side, String(p_data["BaseAnatomySide"]))
            end
            
            # 5. Anatomical Details
            if haskey(p_data, "Anatomical Details")
                raw_det = String(p_data["Anatomical Details"])
                parts = split(raw_det, " | ")
                cnt = min(length(parts), MAX_ANAT_ROWS)
                for i in 1:cnt
                    p = strip(parts[i])
                    colon = findfirst(':', p)
                    if colon !== nothing
                        rel_str = strip(p[1:colon-1])
                        struct_str = strip(p[colon+1:end])
                    else
                        rel_str = ""
                        struct_str = p
                    end
                    _set_menu_selection_string!(anat_rel_menus[i], rel_str)
                    _set_menu_selection_string!(anat_struct_menus[i], struct_str)
                end
                anat_active_count[] = cnt
            end
            
            # 6. Schema questions (Certainty, Alternative Hypothesis, Margins, Texture, etc.)
            for q in schema
                haskey(p_data, q.short) || continue
                val_str = String(p_data[q.short])
                w = get(field_widgets, q.short, nothing)
                w === nothing && continue
                if w isa Textbox
                    _set_tb_val!(w, val_str)
                elseif w isa Menu
                    _set_menu_selection_string!(w, val_str)
                elseif w isa Slider
                    pval = tryparse(Int, val_str)
                    if pval !== nothing
                        r = w.range[]
                        clamped = clamp(pval, first(r), last(r))
                        w.selected_index[] = clamped - first(r) + 1
                        try set_close_to!(w, clamped) catch; end
                    end
                end
            end
            
            # 7. Custom fields
            for (k, v) in p_data
                if startswith(string(k), "Custom:")
                    ck = string(k)[8:end]
                    custom_db[][ck] = string(v)
                end
            end
        finally
            _is_applying_state[] = false
            is_syncing_selection[] = false
        end

        # 8. Collect new state, update lesion_db, propagate to descendants, and autosave
        snap_state = collect_state()
        can_k = string(cur_lid)
        db = copy(lesion_db[])
        old_state = get(db, can_k, Dict{String, Any}())
        if old_state isa AbstractDict && !isempty(old_state)
            try _append_edit_history!(snap_state, old_state) catch; end
        end
        db[can_k] = snap_state
        
        # Propagate to descendants down the line
        try
            propagate_metadata_to_descendants!(cur_lid, cur_tp, snap_state, db)
        catch e
            @debug "Preset propagation error: $e"
        end
        _is_autosaving[] = true
        try
            lesion_db[] = db
        finally
            _is_autosaving[] = false
        end
        _db_dirty[] = true
        
        trigger_autosave()
        return true
    end

    on(menu_presets.selection) do sel
        (sel === nothing || _is_applying_state[]) && return
        sel_str = String(sel)
        (sel_str == "- select preset -" || isempty(sel_str)) && return
        apply_preset_to_active_lesion!(sel_str)
    end

    # ── Wire callbacks ────────────────────────────────────────────────────────
    on(active_lesion_id) do id
        t_cb = time_ns()
        _close_all_add_rows!()
        
        if _skip_apply_state[]
            _skip_apply_state[] = false
            lid_val = parse_lesion_id(id)
            if lid_val !== nothing && lid_val > 0
                _current_displayed_lid[] = lid_val
            end
            active_lesion_display[] = id
            return
        end
        
        new_lid = parse_lesion_id(id)
        if new_lid !== nothing && new_lid > 0
            old_lid = _current_displayed_lid[]
            if old_lid > 0 && old_lid != new_lid && !_is_applying_state[]
                tp_leave = try _MEH.current_tp_index[] catch; 0 end
                is_ln_leave = isdefined(_MEH, :lymph_node_validation_mode) && _MEH.lymph_node_validation_mode[]
                mask_leave = !is_ln_leave && isdefined(_MEH, :tp_data_cache) ? lock(_MEH._tp_cache_lock) do
                    haskey(_MEH.tp_data_cache, tp_leave) ? _MEH.tp_data_cache[tp_leave].mask : nothing
                end : nothing
                if mask_leave !== nothing && !any(==(old_lid), mask_leave)
                    # Leaving an empty (unpainted / erased) lesion — prune it instead of keeping a ghost entry
                    db_prune = copy(lesion_db[])
                    if haskey(db_prune, string(old_lid))
                        delete!(db_prune, string(old_lid))
                        _is_autosaving[] = true
                        try
                            lesion_db[] = db_prune
                        finally
                            _is_autosaving[] = false
                        end
                    end
                    if isdefined(_MEH, :tp_segment_names) && haskey(_MEH.tp_segment_names, tp_leave)
                        delete!(_MEH.tp_segment_names[tp_leave], old_lid)
                    end
                    try
                        lock(_MEH._centroids_lock) do
                            delete!(_MEH.lesion_centroids_cache, (tp_leave, old_lid))
                            if tp_leave == 0
                                delete!(_MEH.lesion_centroids_cache, old_lid)
                            end
                        end
                    catch; end
                    delete!(_cached_lesion_ids, tp_leave)
                    delete!(_MASK_IDS_CACHE, tp_leave)
                    pruned_opts = filter(o -> parse_lesion_id(o) != old_lid, lesion_ids[])
                    if isempty(pruned_opts)
                        pruned_opts = ["(none)"]
                    end
                    if length(pruned_opts) != length(lesion_ids[])
                        is_syncing_selection[] = true
                        try
                            lesion_ids[] = pruned_opts
                            les_menu.options[] = pruned_opts
                            n_idx = _find_lesion_opt_index(id, pruned_opts)
                            if n_idx !== nothing
                                les_menu.i_selected[] = n_idx
                                les_menu.selection[] = pruned_opts[n_idx]
                            end
                        finally
                            is_syncing_selection[] = false
                        end
                    end
                else
                    # Synchronously flush leaving lesion's widget state before loading the new lesion
                    _flush_lesion!(old_lid)
                end
            end
            _current_displayed_lid[] = new_lid
            
            # Immediately synchronize lesion with 3D viewer (strict FIFO order, no race conditions)
            if _skip_sync_on_lesion_change[]
                _skip_sync_on_lesion_change[] = false
            else
                try
                    put!(channel, SyncLesionEvent(new_lid))
                catch e
                    @warn "Failed to send SyncLesionEvent: $e"
                end
            end
        end
        
        # Close any open dropdown menus when navigating to another lesion
        for m in _ALL_MENUS
            try; m.is_open[] && (m.is_open[] = false); catch; end
        end
        
        active_lesion_display[] = id
        db = lesion_db[]
        try
            apply_state(get_lesion_state(db, id); target_id = id)
        catch e
            println("💥💥💥 EXCEPTION in apply_state for lesion $id: ", e)
            Base.showerror(stdout, e, catch_backtrace())
            println()
            flush(stdout)
            @warn "Failed to apply state for lesion $id: $e"
        end
        _apply_ms = round((time_ns()-t_cb)/1e6, digits=1)
        
        t_sync = time_ns()
        # Refresh Map Lesions full mapping table on lesion change if section is open
        if sec_map_lesions[1][]
            try
                _build_match_display!()
            catch e
                @warn "Failed to refresh Map Lesions: $e"
            end
        end
        _map_ms = round((time_ns()-t_sync)/1e6, digits=1)
        
        # Trigger auto dictation generation on lesion switch
        t_dict = time_ns()
        try request_auto_dictation!(_MEH.current_tp_index[]) catch; end
        _dict_ms = round((time_ns()-t_dict)/1e6, digits=1)
        
        _total_ms = round((time_ns()-t_cb)/1e6, digits=1)
        println("[LESION-NAV] $id: apply=$(_apply_ms)ms map=$(_map_ms)ms dict=$(_dict_ms)ms TOTAL=$(_total_ms)ms"); flush(stdout)
    end
    if active_lesion_id[] != "" && active_lesion_id[] != "(none)"
        notify(active_lesion_id)
    end

    # ── Scientific Workflow Actions ────────────────────────────────────────────
    on(btn_accept.clicks) do _
        @info "Action: Accept"
        _set_menu_selection_string!(menu_obs_state, "ACCEPTED")
        cur_lid = parse_lesion_id(active_lesion_id[])
        if cur_lid !== nothing && cur_lid > 0
            _flush_lesion!(cur_lid)
        end
        trigger_autosave()
        try _MEH.auto_advance_after_decision!() catch; end
    end

    on(btn_reject.clicks) do _
        @info "Action: Reject"
        _set_menu_selection_string!(menu_obs_state, "REJECTED")
        cur_lid = parse_lesion_id(active_lesion_id[])
        if cur_lid !== nothing && cur_lid > 0
            _flush_lesion!(cur_lid)
        end
        trigger_autosave()
        try _MEH.auto_advance_after_decision!() catch; end
    end

    on(btn_correct.clicks) do _
        @info "Action: Correct"
        _set_menu_selection_string!(menu_obs_state, "CORRECTED")
        cur_lid = parse_lesion_id(active_lesion_id[])
        if cur_lid !== nothing && cur_lid > 0
            _flush_lesion!(cur_lid)
        end
        trigger_autosave()
        try _MEH.auto_advance_after_decision!() catch; end
    end

    function set_ln_validation_mode!(active::Bool)
        was_active = isdefined(_MEH, :lymph_node_validation_mode) && _MEH.lymph_node_validation_mode[]
        cur_lid = parse_lesion_id(active_lesion_id[])
        if cur_lid !== nothing && cur_lid > 0
            try _flush_lesion!(cur_lid) catch; end
        end
        h5_act = _get_active_h5_path()
        if was_active
            ln_validation_db[] = deepcopy(lesion_db[])
            if !isempty(h5_act) && isfile(h5_act)
                save_ln_validations(ln_validation_db[], h5_act)
            end
        else
            _lesion_only_db_backup[] = deepcopy(lesion_db[])
            if !isempty(h5_act) && isfile(h5_act)
                persist_to_active_dataset_h5!(lesion_db[], h5_act)
            end
        end
        try _MEH.flush_all_dirty_masks!() catch; end

        _MEH.lymph_node_validation_mode[] = active
        if active
            loaded_ln = (!isempty(h5_act) && isfile(h5_act)) ? load_ln_validations(h5_act) : Dict{String, Dict{String, Any}}()
            for (k, v) in loaded_ln
                ln_validation_db[][k] = v
            end
            lesion_db[] = deepcopy(ln_validation_db[])
            btn_ln_validation.label[] = "LN Validation Mode: ON"
            btn_ln_validation.buttoncolor[] = RGBf(0.5, 0.0, 0.8)
            vis_anatomy_active[] = true
            btn_vis_anatomy.label[] = "Anatomy: ON"
            btn_vis_anatomy.buttoncolor[] = RGBf(0.5, 0.0, 0.8)
            vis_lesion_active[] = false
            btn_vis_lesion.label[] = "Lesion: OFF"
            btn_vis_lesion.buttoncolor[] = BG_PNL
        else
            if !isempty(_lesion_only_db_backup[])
                lesion_db[] = deepcopy(_lesion_only_db_backup[])
            else
                lesion_db[] = load_annotations(save_path)
            end
            btn_ln_validation.label[] = "LN Validation Mode: OFF"
            btn_ln_validation.buttoncolor[] = BG_PNL
            vis_anatomy_active[] = false
            btn_vis_anatomy.label[] = "Anatomy: OFF"
            btn_vis_anatomy.buttoncolor[] = BG_PNL
            vis_lesion_active[] = true
            btn_vis_lesion.label[] = "Lesion: ON"
            btn_vis_lesion.buttoncolor[] = GRN
        end

        empty!(_cached_lesion_ids)
        empty!(_MASK_IDS_CACHE)
        empty!(_volume_cache)
        empty!(_lesion_suv_metrics_cache)
        empty!(_lesion_suv_cache)
        _current_displayed_lid[] = -1

        try
            put!(channel, SetLNValidationModeEvent(active))
        catch e
            @warn "Failed to send SetLNValidationModeEvent: $e"
        end

        tp_now = try _MEH.current_tp_index[] catch; 0 end
        refresh_lesion_dropdown_for_tp!(tp_now)
        cur_sel = active_lesion_id[]
        if !isempty(cur_sel) && cur_sel != "(none)"
            notify(active_lesion_id)
        end
        return active
    end

    on(btn_ln_validation.clicks) do _
        new_active = !(isdefined(_MEH, :lymph_node_validation_mode) && _MEH.lymph_node_validation_mode[])
        set_ln_validation_mode!(new_active)
    end

    on(btn_validate.clicks) do _
        if main_event_channel[] !== nothing
            put!(main_event_channel[], ValidateReportEvent())
        end
        
        lbl_val_status.text[] = "Validating..."
        lbl_val_status.color[] = SUBTXT
        
        entries = Dict{String,Any}[]
        active_id_str = active_lesion_id[] !== nothing ? string(active_lesion_id[]) : ""
        
        db = copy(lesion_db[])
        active_state = collect_state()
        for (lid, data) in db
            if lid == "_GLOBAL_APP_STATE" || startswith(lid, "_")
                continue
            end
            if lid == active_id_str
                merged = copy(data)
                for (k, v) in active_state
                    merged[k] = v
                end
                push!(entries, merged)
            else
                push!(entries, data)
            end
        end
        
        tp_idx = _MEH.current_tp_index[]
        
        Threads.@spawn begin
            try
                report = ESR.get_or_build_report(tp_idx; lang="EN")
                report_data = ESR.to_dict(report)
                issues = run_conflict_checks(report_data, entries)
                
                @async begin
                    try
                        if isempty(issues)
                            lbl_val_status.text[] = "[OK] No issues found"
                            lbl_val_status.color[] = GRN
                        else
                            blocking = count(i -> i.severity == ConflictChecker.BLOCKING, issues)
                            warns = count(i -> i.severity == ConflictChecker.WARNING, issues)
                            
                            summary = "[!!] $blocking blocking issues, [!] $warns warnings\n"
                            for i in issues
                                prefix = i.severity == ConflictChecker.BLOCKING ? "[BLOCK]" : (i.severity == ConflictChecker.WARNING ? "[WARN]" : "[INFO]")
                                summary *= "$prefix $(i.message)\n"
                            end
                            
                            lbl_val_status.text[] = summary
                            lbl_val_status.color[] = blocking > 0 ? RGBf(0.8, 0.2, 0.2) : RGBf(0.8, 0.8, 0.2)
                        end
                    catch e
                        @warn "Validation UI update failed" e
                    end
                end
            catch e
                @warn "Validation failed" e
                @async begin
                    lbl_val_status.text[] = "Validation error"
                    lbl_val_status.color[] = RGBf(0.8, 0.2, 0.2)
                end
            end
        end
    end
    
    on(btn_qc.clicks) do _
        if main_event_channel[] !== nothing
            put!(main_event_channel[], CaseQCEvent())
        end
        
        lbl_val_status.text[] = "Running QC checks..."
        lbl_val_status.color[] = SUBTXT
        
        active_id_str = active_lesion_id[] !== nothing ? string(active_lesion_id[]) : ""
        db = copy(lesion_db[])
        active_state = collect_state()
        
        Threads.@spawn begin
            try
                issues = String[]
                for (lid, data) in db
                    if lid == "_GLOBAL_APP_STATE" || startswith(lid, "_")
                        continue
                    end
                    
                    # Merge with UI state if it's the active lesion
                    d = data
                    if lid == active_id_str
                        d = copy(data)
                        for (k, v) in active_state
                            d[k] = v
                        end
                    end
                    
                    obs = get(d, "ObservationState", "UNREVIEWED")
                    reg_qc = get(d, "RegistrationQC", "UNREVIEWED")
                    track_name = get(d, "Lesion tracking name?", "")
                    
                    if obs == "UNREVIEWED"
                        push!(issues, "[$lid] UNREVIEWED lesion.")
                    end
                    
                    if obs == "UNCERTAIN" && get(d, "uncertainty_ack", false) != true && isempty(get(d, "Comment", ""))
                        push!(issues, "[$lid] UNCERTAIN without explicit acknowledgement (or Comment).")
                    end
                    
                    if reg_qc == "QUESTIONABLE"
                        push!(issues, "[$lid] Registration flagged as QUESTIONABLE but lacks final QC outcome.")
                    end
                    
                    if obs == "NEW" && isempty(track_name)
                        push!(issues, "[$lid] NEW lesion is not linked into a track.")
                    end
                end
                
                @async begin
                    try
                        if isempty(issues)
                            lbl_val_status.text[] = "[OK] Case QC Passed: Ready to Mark Complete"
                            lbl_val_status.color[] = GRN
                            _MEH.set_workflow_state!(_MEH.ScientificWorkflow.WF_CASE_COMPLETE)
                        else
                            lbl_val_status.text[] = "[X] " * join(issues, "\n[X] ")
                            lbl_val_status.color[] = RGBf(0.9, 0.2, 0.2)
                        end
                    catch e
                        @warn "QC UI update failed" e
                    end
                end
            catch e
                @warn "QC failed" e
                @async begin
                    lbl_val_status.text[] = "QC check error"
                    lbl_val_status.color[] = RGBf(0.9, 0.2, 0.2)
                end
            end
        end
    end

    on(btn_export.clicks) do _
        status_lbl.text[] = "Exporting..."
        
        entries = Dict{String,Any}[]
        for (lid, data) in lesion_db[]
            if lid == "_GLOBAL_APP_STATE" || startswith(lid, "_")
                continue
            end
            
            entry = Dict{String,Any}()
            entry["case_id"] = get(data, "case_id", "")
            entry["timepoint_index"] = get(data, "timepoint_index", "")
            entry["lesion_id"] = lid
            entry["lesion_name"] = get(data, "_display_name", "")
            entry["lesion_type"] = get(data, "LesionType", "")
            entry["base_anatomy"] = get(data, "BaseAnatomy", get(data, "Anatomic Location", ""))
            entry["side"] = get(data, "BaseAnatomySide", "")
            entry["observation_state"] = get(data, "ObservationState", "UNREVIEWED")
            entry["segmentation_origin"] = get(data, "SegmentationOrigin", "")
            entry["has_expert_edits"] = get(data, "has_expert_edits", false)
            entry["suv_max"] = get(data, "SUV max", "")
            entry["suv_mean"] = get(data, "SUV mean", "")
            entry["volume_cc"] = get(data, "Volume (mL)", "")
            entry["diameter_mm"] = get(data, "Diameter (mm)", "")
            entry["registration_qc"] = get(data, "RegistrationQC", "")
            entry["registration_comment"] = get(data, "RegistrationComment", "")
            entry["reviewer_timestamp"] = get(data, "Timestamp", "")
            entry["comment"] = get(data, "Comments", "")
            
            push!(entries, entry)
        end
        
        path = joinpath(homedir(), "research_export.csv")
        
        Threads.@spawn begin
            try
                ResearchExport.export_lesion_data_csv(entries, path)
                @info "Exported research data to $path"
                @async begin
                    status_lbl.text[] = "Exported to research_export.csv"
                end
            catch e
                @warn "Research export failed" e
                @async begin
                    status_lbl.text[] = "Export failed"
                end
            end
        end
    end

    on(btn_star.clicks) do _
        is_starred[] = !is_starred[]
        btn_star.label[] = is_starred[] ? "★ Key Image" : "☆ Key Image"
        btn_star.buttoncolor[] = is_starred[] ? RGBf(0.9, 0.8, 0.2) : BG_PNL
        
        if is_starred[] && _MEH !== nothing
            data = collect_state()
            anatomy = get(data, "BaseAnatomy", get(data, "Anatomic Location", "lesion"))
            if isempty(anatomy) anatomy = "lesion" end
            suv = get(data, "SUV max", "N/A")
            vol = get(data, "Volume (mL)", "N/A")
            
            fig_n = length([k for (k,v) in lesion_db[] if get(v, "KeyImage", "false") == "true"]) + 1
            caption = "Fig $fig_n. PSMA-positive $anatomy, SUVmax $suv, $vol cc"
            
            if haskey(field_widgets, "Caption") && field_widgets["Caption"] isa Textbox
                field_widgets["Caption"].stored_string[] = caption
                field_widgets["Caption"].displayed_string[] = caption
            end
            
            tp = _MEH.current_tp_index[]
            sc_dir = joinpath(dirname(save_path), "key_images")
            lid = parse_lesion_id(active_lesion_id[])
            lid_str = lid !== nothing ? string(lid) : active_lesion_id[]
            sc_path = joinpath(sc_dir, "L$(lid_str)_TP$(tp)_axial.png")
            put!(channel, ScreenshotEvent(sc_path))
            @info "Triggered printscreen on Key Image: $sc_path"
        end
        trigger_autosave()
    end

    on(btn_save.clicks) do _
        display_id = active_lesion_id[]
        lid = parse_lesion_id(display_id)
        canonical_key = lid !== nothing ? string(lid) : display_id
        db = copy(lesion_db[])
        state = collect_state()
        state["_display_name"] = display_id
        # ── Edit History: compute diff before replacing ──
        old_state = get(db, canonical_key, Dict{String,Any}())
        if old_state isa AbstractDict && !isempty(old_state)
            try _append_edit_history!(state, old_state) catch; end
        end
        db[canonical_key] = state
        
        # Persist global windowing
        db["_GLOBAL_APP_STATE"] = Dict{String,String}(
            "active_lesion_id" => _safe_strip(active_lesion_id[]),
            "CT_Min" => _safe_strip(tb_ct_min.stored_string[]),
            "CT_Max" => _safe_strip(tb_ct_max.stored_string[]),
            "CT_SOFT_Min" => _safe_strip(tb_ct_soft_min.stored_string[]),
            "CT_SOFT_Max" => _safe_strip(tb_ct_soft_max.stored_string[]),
            "CT_BONE_Min" => _safe_strip(tb_ct_bone_min.stored_string[]),
            "CT_BONE_Max" => _safe_strip(tb_ct_bone_max.stored_string[]),
            "CT_LUNG_Min" => _safe_strip(tb_ct_lung_min.stored_string[]),
            "CT_LUNG_Max" => _safe_strip(tb_ct_lung_max.stored_string[]),
            "PET_Min" => _safe_strip(tb_pet_min.stored_string[]),
            "PET_Max" => _safe_strip(tb_pet_max.stored_string[]),
            "SPECT_Min" => _safe_strip(tb_spect_min.stored_string[]),
            "SPECT_Max" => _safe_strip(tb_spect_max.stored_string[]),
            "T2_Min"  => _safe_strip(tb_t2_min.stored_string[]),
            "T2_Max"  => _safe_strip(tb_t2_max.stored_string[]),
            "ADC_Min" => _safe_strip(tb_adc_min.stored_string[]),
            "ADC_Max" => _safe_strip(tb_adc_max.stored_string[]),
            "DWI_Min" => _safe_strip(tb_dwi_min.stored_string[]),
            "DWI_Max" => _safe_strip(tb_dwi_max.stored_string[]),
            "T1_Min"  => _safe_strip(tb_t1_min.stored_string[]),
            "T1_Max"  => _safe_strip(tb_t1_max.stored_string[]),
            "DCE_Min" => _safe_strip(tb_dce_min.stored_string[]),
            "DCE_Max" => _safe_strip(tb_dce_max.stored_string[]),
            "vis_lesion" => string(vis_lesion_active[]),
            "vis_surface" => string(vis_surface_active[]),
            "vis_marrow" => string(vis_marrow_active[]),
            "vis_anatomy" => string(vis_anatomy_active[]),
            "compare_all_lesions_mode" => string(_MEH.compare_all_lesions_mode[]),
            "mapping_alpha_linked" => string(_MEH.mapping_alpha_linked[]),
            "mapping_alpha_unlinked" => string(_MEH.mapping_alpha_unlinked[])
        )
        global_st = Dict{String, Any}(
            "windowing" => Dict(
                "CT" => [_safe_strip(tb_ct_min.stored_string[]), _safe_strip(tb_ct_max.stored_string[])],
                "PET" => [_safe_strip(tb_pet_min.stored_string[]), _safe_strip(tb_pet_max.stored_string[])],
                "SPECT" => [_safe_strip(tb_spect_min.stored_string[]), _safe_strip(tb_spect_max.stored_string[])]
            )
        )
        lesion_db[] = db
        _db_dirty[] = false
        h5_target = _get_active_h5_path()
        has_active_h5 = !isempty(h5_target)
        if !has_active_h5
            h5_target = DEFAULT_HDF5_PATH
        end
        put!(db_channel, SaveDBMessage(db, global_st, save_path, h5_target))
        db_snap = deepcopy(db)
        status_lbl.text[] = "Saving..."
        Threads.@spawn begin
            if has_active_h5
                try persist_to_active_dataset_h5!(db_snap, h5_target) catch; end
            end
            try
                _MEH.flush_all_dirty_masks!()
                _MEH.save_measurements_to_h5()
            catch; end
            @async begin
                status_lbl.text[] = "Saved at $(Dates.format(Dates.now(), "HH:MM:SS"))"
            end
        end
    end

    on(btn_load.clicks) do _
        @async begin
            reply = Channel{Dict}(1)
            load_h5 = save_path == DEFAULT_SAVE_PATH ? DEFAULT_HDF5_PATH : replace(save_path, r"\.json$"i => ".h5")
            try
                h5_act = _get_active_h5_path()
                if !isempty(h5_act) && isfile(h5_act)
                    load_h5 = h5_act
                end
            catch; end
            put!(db_channel, LoadDBMessage(save_path, reply, load_h5))
            raw_db = take!(reply)
            db = _migrate_db(raw_db)
            lesion_db[] = db
            try
                _sync_case_custom_options!(load_h5, db)
            catch e
                @warn "Failed syncing custom options on load" e
            end
            
            # Apply global state if found
            if haskey(db, "_GLOBAL_APP_STATE")
                gst = db["_GLOBAL_APP_STATE"]
                apply_global_state(gst)
            end
            
            apply_state(get_lesion_state(db, active_lesion_id[]))
            status_lbl.text[] = "Loaded $(length(db)) lesion(s)"
        end
    end

    _auto_dict_lock = ReentrantLock()
    _auto_dict_counter = Ref{Int}(0)
    _auto_dict_pending_tp = Ref{Int}(-1)
    _dictation_running = Ref{Bool}(false)

    function request_auto_dictation!(tp_idx::Int)
        c = 0
        lock(_auto_dict_lock) do
            _auto_dict_pending_tp[] = tp_idx
            _auto_dict_counter[] += 1
            c = _auto_dict_counter[]
        end
        
        @async begin
            sleep(5.0) # Wait 5 seconds to debounce
            
            do_gen = false
            lock(_auto_dict_lock) do
                # If counter matches and nothing is running right now, start it!
                if _auto_dict_counter[] == c && _auto_dict_pending_tp[] == tp_idx && !_dictation_running[]
                    do_gen = true
                    _dictation_running[] = true
                    _auto_dict_pending_tp[] = -1
                end
            end
            
            if do_gen
                lang = current_dict_lang[]
                lbl_dict_status.text[] = "[...] Background generating dictation via Qwen 3.5 397B ($lang)..."
                lbl_dict_status.color[] = ACCENT
                
                ESR.invalidate_report!(tp_idx)
                rep = ESR.get_or_build_report(tp_idx; lang = lang)
                
                LLMDictation.generate_report_async(
                    tp_idx;
                    lang = lang,
                    model = LLMDictation.DEFAULT_MODEL,
                    on_complete = (report_str, elapsed) -> begin
                        @async begin
                            _is_dictating_update[] = true
                            try
                                report_text[] = report_str
                                _set_tb_val!(rpt_tb, report_str)
                                lbl_dict_status.text[] = "[OK] Generated in $(elapsed)s via Qwen 3.5 397B ($lang)"
                                lbl_dict_status.color[] = GRN
                                
                                if lang == "DE"
                                    rep.conclusion_de = report_str
                                else
                                    rep.conclusion_en = report_str
                                end
                                
                                if ERW.active_report_screen[] !== nothing
                                    try ERW.open_epsma_report_window(rep) catch; end
                                end
                                
                                trigger_autosave(; skip_dictation=true)
                            finally
                                _is_dictating_update[] = false
                                lock(_auto_dict_lock) do
                                    _dictation_running[] = false
                                end
                            end
                        end
                    end,
                    on_error = (err) -> begin
                        @async begin
                            lbl_dict_status.text[] = "[ERR] Generation failed: $err"
                            lbl_dict_status.color[] = RGBf(0.9, 0.2, 0.2)
                            if ERW.active_report_screen[] !== nothing
                                try ERW.open_epsma_report_window(rep) catch; end
                            end
                            lock(_auto_dict_lock) do
                                _dictation_running[] = false
                            end
                        end
                    end
                )
            end
        end
    end

    # Auto-save logic
    global_app_state = Dict{String, Any}("windowing" => (0.0f0, 0.0f0))
    if haskey(ui_hooks, :windowing)
        on(ui_hooks[:windowing]) do val
            global_app_state["windowing"] = val
        end
    end
    
    # ── Wire autosave triggers for all metadata UI elements ──────────
    on(menu_obs_state.selection) do _; trigger_autosave(); end
    on(menu_base_anat.selection) do sel
        if !_is_applying_state[]
            _user_edited_anatomy[] = true
            lid = parse_lesion_id(active_lesion_id[])
            if lid !== nothing && lid > 0
                base_val = sel === nothing ? "" : String(sel)
                side_val = menu_side.selection[] === nothing ? "" : String(menu_side.selection[])
                _sync_active_lesion_anatomy_name!(lid, base_val, side_val; user_edited=true, sync_db=true, update_organ_map=true)
            end
        end
        trigger_autosave()
    end
    # OntologyBuilder anatomical detail rows
    for i in 1:MAX_ANAT_ROWS
        on(anat_struct_menus[i].selection) do _
            _maybe_sync_anatomy_from_location!()
            trigger_autosave()
        end
        on(anat_rel_menus[i].selection) do _
            _maybe_sync_anatomy_from_location!()
            trigger_autosave()
        end
    end
    on(anat_active_count) do _; trigger_autosave(); end
    on(menu_side.selection) do sel
        if !_is_applying_state[]
            lid = parse_lesion_id(active_lesion_id[])
            if lid !== nothing && lid > 0
                base_sel = menu_base_anat.selection[]
                base_val = base_sel === nothing ? "" : String(base_sel)
                side_val = sel === nothing ? "" : String(sel)
                _sync_active_lesion_anatomy_name!(lid, base_val, side_val; user_edited=true, sync_db=true, update_organ_map=false)
            end
        end
        trigger_autosave()
    end
    on(active_lesion_type) do t
        _is_applying_state[] && return  # skip during apply_state (it handles visibility itself)
        update_dynamic_visibility!(t)
        trigger_autosave()
    end
    on(dict_text) do _; trigger_autosave(); end
    on(report_text) do _; trigger_autosave(); end
    on(rpt_tb.stored_string) do _; trigger_autosave(); end
    on(rpt_tb.focused) do is_focused
        if !is_focused
            disp = _safe_strip(rpt_tb.displayed_string[])
            if !isempty(disp) && disp != _safe_strip(rpt_tb.stored_string[])
                rpt_tb.stored_string[] = disp
            end
        end
    end
    on(radlex_selected) do _; trigger_autosave(); end
    
    for q in schema
        w = get(field_widgets, q.short, nothing)
        if w isa Textbox
            on(w.stored_string) do _; trigger_autosave(); end
            # When textbox loses focus, commit displayed_string → stored_string
            # so in-progress typing is saved without requiring Enter
            on(w.focused) do is_focused
                if !is_focused
                    disp = _safe_strip(w.displayed_string[])
                    if !isempty(disp) && disp != _safe_strip(w.stored_string[])
                        w.stored_string[] = disp
                    end
                end
            end
        elseif w isa Menu
            if q.short in ("Anatomic Location", "Anatomical Sublocation")
                on(w.selection) do _
                    _maybe_sync_anatomy_from_location!()
                    trigger_autosave()
                end
            else
                on(w.selection) do _; trigger_autosave(); end
            end
        elseif w isa Slider
            on(w.value) do _; trigger_autosave(); end
        end
    end

    # ── Auto-fill BaseAnatomy, Side, and LesionType when organ mapping updates after painting ──
    try
        on(_MEH.organ_mapping_updated) do (lid, organ_name)
            _safe_ui_update(() -> begin
                try
                        @debug "[PAINT→FILL] Received organ_mapping_updated: lid=$lid, organ='$organ_name'"
                        lid == 0 && return  # skip initial value
                        cur_lesion_str = active_lesion_display[]
                        cur_lesion_s = string(cur_lesion_str)
                        m = match(r"^(\d+)", cur_lesion_s)
                        if m === nothing
                            m2 = match(r"New Lesion\s+(\d+)", cur_lesion_s)
                            if m2 !== nothing
                                m = m2
                            end
                        end
                        m === nothing && return
                        parsed_lid = tryparse(Int, m.match)
                        if parsed_lid === lid
                            @debug "[PAINT→FILL] Updating UI for current lesion $lid"
                            
                            if haskey(field_widgets, "BaseAnatomy")
                                tb_anatomic = field_widgets["BaseAnatomy"]
                                tb_anatomic.stored_string[] = organ_name
                                notify(tb_anatomic.stored_string)
                                val = parse_lesion_id(active_lesion_id[])
                                if val !== nothing && val > 0
                                    save_state_to_db(val)
                                end
                            end
                            
                            entry = lookup_anatomy(organ_name)
                            if entry === nothing
                                LA_paint = _MEH._get_la()
                                if LA_paint !== nothing && LA_paint.is_lymph_node_structure(organ_name)
                                    loc_p, subloc_p = LA_paint.classify_lymph_node_location(organ_name)
                                    side_p = endswith(lowercase(organ_name), "_left") ? "Left" :
                                             endswith(lowercase(organ_name), "_right") ? "Right" : ""
                                    entry = Dict(
                                        "lesion_type" => "Lymph Node Meta",
                                        "anatomic_location" => loc_p,
                                        "anatomical_sublocation" => subloc_p,
                                        "side" => side_p
                                    )
                                end
                            end
                            if entry !== nothing
                                if haskey(entry, "side") && haskey(field_widgets, "Side")
                                    side = entry["side"]
                                    if side in ["Left", "Right", "Bilateral", "Central"]
                                        field_widgets["Side"].selection[] = side
                                    end
                                end
                                
                                if haskey(entry, "lesion_type")
                                    lt = entry["lesion_type"]
                                    if lt == "Lymph Node Meta"
                                        update_type_buttons("Lymph Node Meta")
                                    elseif lt == "Bone Meta"
                                        update_type_buttons("Bone Meta")
                                    elseif lt == "Organ Meta"
                                        update_type_buttons("Organ Meta")
                                    elseif lt == "Prostate"
                                        update_type_buttons("Prostate")
                                    end
                                end
                                if haskey(entry, "anatomic_location")
                                    loc = entry["anatomic_location"]
                                    subloc = get(entry, "anatomical_sublocation", "")
                                    
                                    # Cross-check: if type contradicts location (e.g., Bone type but Muscle location)
                                    cur_type = active_lesion_type[]
                                    is_muscle_loc = occursin("Soft Tissue", loc) || occursin("Muscle", loc)
                                    if is_muscle_loc && cur_type == "Bone Meta"
                                        org_lc = lowercase(organ_name)
                                        if any(kw -> occursin(kw, org_lc), ["femur", "humerus", "tibia", "scapula", "radius", "carpal", "tarsal"])
                                            loc = "Appendicular Skeleton (Limbs, Scapulae, Hands, Feet)"
                                        else
                                            loc = "Axial Skeleton (Spine, Pelvis, Ribs, Skull, Sternum, Clavicles)"
                                        end
                                        subloc = "Medullary Cavity (Intramedullary/Marrow)"
                                    elseif is_muscle_loc && cur_type == "Organ Meta"
                                        loc = "Solid Organ / Viscera"
                                    elseif is_muscle_loc && (cur_type == "Lymph Node" || cur_type == "Lymph Node Meta")
                                        loc = "Pelvic Lymph Node"
                                    end
                                    
                                    if haskey(field_widgets, "Anatomic Location") && field_widgets["Anatomic Location"] isa Menu
                                        opts = field_widgets["Anatomic Location"].options[]
                                        idx = findfirst(==(loc), opts)
                                        if idx === nothing
                                            opts = vcat(opts, [loc])
                                            field_widgets["Anatomic Location"].options[] = opts
                                            idx = length(opts)
                                        end
                                        _set_menu_idx!(field_widgets["Anatomic Location"], idx)
                                        if field_widgets["Anatomic Location"].selection[] != loc
                                            field_widgets["Anatomic Location"].selection[] = loc
                                        end
                                    end
                                    if !isempty(subloc) && haskey(field_widgets, "Anatomical Sublocation") && field_widgets["Anatomical Sublocation"] isa Menu
                                        opts = field_widgets["Anatomical Sublocation"].options[]
                                        idx = findfirst(==(subloc), opts)
                                        if idx === nothing
                                            opts = vcat(opts, [subloc])
                                            field_widgets["Anatomical Sublocation"].options[] = opts
                                            idx = length(opts)
                                        end
                                        _set_menu_idx!(field_widgets["Anatomical Sublocation"], idx)
                                        if field_widgets["Anatomical Sublocation"].selection[] != subloc
                                            field_widgets["Anatomical Sublocation"].selection[] = subloc
                                        end
                                    end
                                end
                            end
                            # ── Auto-fill Anatomical Details for LN after painting ──
                            LA_paint2 = _MEH._get_la()
                            if LA_paint2 !== nothing && LA_paint2.is_lymph_node_structure(organ_name)
                                paint_details = ""
                                if _MEH.global_ts_atlas[] !== nothing
                                    try
                                        atlas_p = _MEH.global_ts_atlas[]
                                        ts_nm_p = _MEH.global_ts_names[]
                                        mask_vol_p = lock(_MEH._tp_cache_lock) do
                                            haskey(_MEH.tp_data_cache, _MEH.current_tp_index[]) ? _MEH.tp_data_cache[_MEH.current_tp_index[]].mask : nothing
                                        end
                                        if mask_vol_p !== nothing && lid > 0
                                            counts_p = LA_paint2.count_atlas_overlap(mask_vol_p, atlas_p, lid, ts_nm_p)
                                            paint_details = LA_paint2.generate_detailed_anatomy_rows(counts_p, ts_nm_p; max_rows=4)
                                        end
                                    catch e
                                        @debug "[PAINT→ANAT_DETAILS] Atlas overlap failed: $e"
                                    end
                                end
                                if isempty(paint_details)
                                    formatted_p = LA_paint2.format_clinical_station_name(organ_name)
                                    if !isempty(formatted_p)
                                        paint_details = "Inside / Contained In:$formatted_p"
                                    end
                                end
                                if !isempty(paint_details)
                                    pd_parts = split(paint_details, " | ")
                                    pd_count = min(length(pd_parts), MAX_ANAT_ROWS)
                                    for i in 1:pd_count
                                        p = strip(pd_parts[i])
                                        colon = findfirst(':', p)
                                        if colon !== nothing
                                            rel_str = strip(p[1:colon-1])
                                            struct_str = strip(p[colon+1:end])
                                        else
                                            rel_str = ""
                                            struct_str = p
                                        end
                                        _set_menu_selection_string!(anat_rel_menus[i], rel_str)
                                        _set_menu_selection_string!(anat_struct_menus[i], struct_str)
                                    end
                                    anat_active_count[] = pd_count
                                    @debug "[PAINT→ANAT_DETAILS] Auto-generated $(pd_count) rows for LN lesion $lid"
                                end
                            end
                            notify(active_lesion_id)
                        end
                    catch e
                        @warn "Failed inside organ_mapping_updated callback: $e"
                    end
            end)
        end
        @debug "[PAINT→FILL] Successfully registered organ_mapping_updated listener"
    catch e
        @debug "[PAINT→FILL] FAILED to register organ_mapping_updated listener: $e"
        @warn "Failed to register organ_mapping_updated listener: $e"
    end

    # ── Auto-recompute SUVmax, SUVmean, SUVpeak, and volume when a lesion mask is newly drawn or modified ──
    try
        on(_MEH.lesion_metrics_updated) do (tp_i, lid_i)
            lid_i <= 0 && return
            cur_tp = tp_i >= 0 ? tp_i : (try _MEH.current_tp_index[] catch; 0 end)
            cur_data = copy(get_lesion_state(lesion_db[], string(lid_i)))
            cur_ltype = try
                parse_lesion_id(active_lesion_id[]) == lid_i ? active_lesion_type[] : get(cur_data, "LesionType", "")
            catch
                get(cur_data, "LesionType", "")
            end
            cur_rad = try (menu_radioligand.selection[] !== nothing ? String(menu_radioligand.selection[]) : "") catch; "" end
            cur_cv = try cv_active[] catch; false end
            _recompute_and_apply_lesion_metrics!(lid_i, cur_tp, cur_data, cur_ltype, cur_rad, cur_cv; force_overwrite=true)
        end
    catch e
        @warn "Failed to register lesion_metrics_updated listener: $e"
    end

    @async begin
        while true
            sleep(5.0)
            try
                if !_is_applying_state[] && !_is_autosaving[]
                    trigger_autosave()
                end
                if _db_dirty[]
                    _db_dirty[] = false
                    db = copy(lesion_db[])
                    h5_target = DEFAULT_HDF5_PATH
                    try
                        _MEH = parentmodule(@__MODULE__).SegmentationDisplay.MakieEventHandlers
                        h5_act = _MEH.h5_path_ref[]
                        if !isempty(h5_act) && isfile(h5_act)
                            h5_target = h5_act
                        end
                    catch; end
                    put!(db_channel, SaveDBMessage(db, global_app_state, save_path, h5_target))
                    @debug "  [AUTOSAVE] Saved (dirty flag was set)"
                end
            catch e
                @warn "Background 5s autosave failed" e
            end
        end
    end

    # Flush-on-close: save any pending dirty state on graceful shutdown
    atexit() do
        try
            cur_lid = parse_lesion_id(active_lesion_id[])
            if cur_lid !== nothing && cur_lid > 0
                _flush_lesion!(cur_lid)
            end
        catch; end
        if _db_dirty[]
            _db_dirty[] = false
            try
                db = lesion_db[]
                save_annotations(db, save_path)
                save_annotations_hdf5(db, DEFAULT_HDF5_PATH)
                try
                    _MEH = parentmodule(@__MODULE__).SegmentationDisplay.MakieEventHandlers
                    h5_active = _MEH.h5_path_ref[]
                    if !isempty(h5_active) && isfile(h5_active)
                        persist_to_active_dataset_h5!(db, h5_active)
                    end
                catch; end
                println("  [AUTOSAVE] Final save on exit"); flush(stdout)
            catch e
                @warn "atexit save failed" e
            end
        end
    end

    # Initial state application
    initial_id = active_lesion_id[]
    db = lesion_db[]
    
    # Apply global state (windowing, toggles) first
    if haskey(db, "_GLOBAL_APP_STATE")
        try
            apply_global_state(db["_GLOBAL_APP_STATE"])
        catch e
            @warn "Failed initial apply_global_state: $e"
        end
    end
    
    if initial_id != "" && initial_id != "(none)"
        try
            apply_state(get_lesion_state(db, initial_id))
        catch e
            @warn "Failed initial apply_state: $e"
        end
    end

    # Re-apply state and sync lesion IDs whenever the database loads / updates
    on(lesion_db) do db_val
        (_is_autosaving[] || _is_applying_state[]) && return
        cur_id = active_lesion_id[]
        cur_lid = parse_lesion_id(cur_id)
        if cur_lid !== nothing && cur_lid > 0 && db_val isa AbstractDict && !isempty(db_val)
            opts = copy(lesion_ids[])
            changed = false
            for (opt_i, opt) in enumerate(opts)
                opt_lid = parse_lesion_id(opt)
                if opt_lid !== nothing
                    entry = get_lesion_state(db_val, string(opt_lid))
                    if !isempty(entry)
                        d_disp = get(entry, "_display_name", "")
                        d_anat = get(entry, "BaseAnatomy", "")
                        d_side = get(entry, "BaseAnatomySide", "")
                        is_ue = get(entry, "_user_edited_anatomy", false) in (true, "true", 1, "1")
                        clean_disp = ""
                        if is_ue && !isempty(d_anat)
                            _, clean_disp, _ = _format_lesion_display_name(opt_lid, d_anat, d_side)
                        elseif !isempty(d_disp) && !startswith(d_disp, "Lesion ")
                            clean_disp = replace(d_disp, Regex("^$(opt_lid):\\s*") => "")
                        elseif !isempty(d_anat)
                            _, clean_disp, _ = _format_lesion_display_name(opt_lid, d_anat, d_side)
                        end
                        if !isempty(clean_disp)
                            new_opt = "$opt_lid: $clean_disp"
                            if opts[opt_i] != new_opt
                                opts[opt_i] = new_opt
                                changed = true
                            end
                        end
                    end
                end
            end
            if changed
                is_syncing_selection[] = true
                try
                    lesion_ids[] = opts
                    les_menu.options[] = opts
                    cur_idx = findfirst(opt -> parse_lesion_id(opt) == cur_lid, opts)
                    new_sel = cur_idx !== nothing ? opts[cur_idx] : (1 <= les_menu.i_selected[] <= length(opts) ? opts[les_menu.i_selected[]] : opts[1])
                    new_idx = cur_idx !== nothing ? cur_idx : (1 <= les_menu.i_selected[] <= length(opts) ? les_menu.i_selected[] : 1)
                    les_menu.i_selected[] = new_idx
                    les_menu.selection[] = new_sel
                    _skip_apply_state[] = true
                    active_lesion_id[] = new_sel
                finally
                    is_syncing_selection[] = false
                end
            end
        end
    end
    # Ensure old report is populated if empty
    if update_old_report_display! !== nothing
        update_old_report_display!()
    end

    res = MetadataWindowResult(fig, channel_ref, lesion_db, channel)
    _lmw_observables[:fig] = fig
    _lmw_observables[:g] = g
    _lmw_observables[:apply_scroll] = _apply_scroll!
    res.trigger_m2 = obs_m2
    res.set_compare_mode = obs_set_compare_mode
    res.on_switch_case = obs_on_switch_case
    _lmw_observables[:is_syncing_m2_from_backend] = _is_syncing_m2_from_backend
    res.m2_mode[] = menu_m2_mode.selection[]
    on(menu_m2_mode.selection) do val
        if _is_syncing_m2_from_backend[]
            return
        end
        if val !== nothing && res.m2_mode[] != val
            _is_syncing_m2_from_backend[] = true
            try
                res.m2_mode[] = val
            finally
                _is_syncing_m2_from_backend[] = false
            end
        end
    end
    on(res.m2_mode) do val
        if _is_syncing_m2_from_backend[]
            return
        end
        val === nothing && return
        idx = findfirst(==(val), menu_m2_mode.options[])
        if idx !== nothing && menu_m2_mode.i_selected[] != idx
            _is_syncing_m2_from_backend[] = true
            try
                menu_m2_mode.i_selected[] = idx
            finally
                _is_syncing_m2_from_backend[] = false
            end
        end
    end

    # Register observables for MakieEventHandlers / keyboard shortcuts
    _lmw_observables[:switch_to_hdf5] = _switch_to_hdf5!
    _lmw_observables[:apply_state] = apply_state
    _lmw_observables[:active_lesion_id] = active_lesion_id
    _lmw_observables[:lesion_ids] = lesion_ids
    _lmw_observables[:les_menu] = les_menu
    _lmw_observables[:menu_base_anat] = menu_base_anat
    _lmw_observables[:menu_side] = menu_side
    _lmw_observables[:anat_struct_menus] = anat_struct_menus
    _lmw_observables[:anat_active_count] = anat_active_count
    _lmw_observables[:active_lesion_type] = active_lesion_type
    _lmw_observables[:no_ct_toggle] = no_ct_toggle
    _lmw_observables[:update_type_buttons] = update_type_buttons
    _lmw_observables[:btn_type_prostate] = btn_type_prostate
    _lmw_observables[:btn_type_bone] = btn_type_bone
    _lmw_observables[:btn_type_organ] = btn_type_organ
    _lmw_observables[:btn_type_ln] = btn_type_ln
    _lmw_observables[:btn_type_artifact] = btn_type_artifact
    _lmw_observables[:field_widgets] = field_widgets
    _lmw_observables[:lesion_db] = lesion_db
    _lmw_observables[:obs_state] = menu_obs_state.selection
    _lmw_observables[:menu_obs_state] = menu_obs_state
    _lmw_observables[:btn_prev] = btn_prev
    _lmw_observables[:btn_next] = btn_next
    _lmw_observables[:btn_next_unreviewed] = btn_next_unreviewed
    _lmw_observables[:btn_ln_validation] = btn_ln_validation
    _lmw_observables[:set_ln_validation_mode!] = set_ln_validation_mode!
    _lmw_observables[:btn_accept] = btn_accept
    _lmw_observables[:btn_reject] = btn_reject
    _lmw_observables[:btn_correct] = btn_correct
    _lmw_observables[:btn_paint] = btn_paint
    _lmw_observables[:btn_erase] = btn_erase
    _lmw_observables[:btn_view_mode] = btn_view_mode
    _lmw_observables[:btn_revert_ai] = btn_revert_ai
    _lmw_observables[:btn_edge_both] = btn_edge_both
    _lmw_observables[:btn_edge_ct] = btn_edge_ct
    _lmw_observables[:btn_edge_pet] = btn_edge_pet
    _lmw_observables[:btn_mode_1click] = btn_mode_1click
    _lmw_observables[:btn_mode_wand] = btn_mode_wand
    _lmw_observables[:slider_heatgdt_posthoc] = slider_heatgdt_posthoc
    _lmw_observables[:slider_dilate] = slider_dilate
    _lmw_observables[:lbl_dilate_val] = lbl_dilate_val
    _lmw_observables[:cb_adaptive] = cb_adaptive
    _lmw_observables[:slider_sens] = slider_sens
    _lmw_observables[:open_sec_seg!] = () -> begin
        if !sec_seg[1][]
            sec_seg[4].clicks[] = sec_seg[4].clicks[] + 1
        end
    end
    _lmw_observables[:scroll_to_top!] = () -> begin
        _apply_scroll!(0.0f0)
    end
    _lmw_observables[:menu_tp_single] = menu_tp_single
    _lmw_observables[:obs_tp] = menu_tp_single.selection
    _lmw_observables[:current_tp] = menu_tp_single.selection
    _lmw_observables[:menu_tp_left] = menu_tp_left
    _lmw_observables[:menu_tp_right] = menu_tp_right
    _lmw_observables[:btn_prev_tp] = btn_pt
    _lmw_observables[:btn_next_tp] = btn_nt
    _lmw_observables[:dict_text] = dict_text
    _lmw_observables[:current_dict_lang] = current_dict_lang
    _lmw_observables[:update_old_report_display] = update_old_report_display!
    _lmw_observables[:custom_add_row_open] = _custom_add_row_open
    _lmw_observables[:custom_add_row_closers] = _custom_add_row_closers
    _lmw_observables[:q_add_rows] = q_add_rows
    _lmw_observables[:q_row_indices] = q_row_indices
    _lmw_observables[:row_visibility_state] = _row_visibility_state
    _lmw_observables[:add_opt_buttons] = add_opt_buttons
    
    action_buttons = Any[
        btn_add_anat_rel,
        btn_type_prostate, btn_type_bone, btn_type_organ, btn_type_ln, btn_type_artifact,
        btn_refresh_anat,
        btn_add_preset, btn_save_preset, btn_cancel_preset,
        no_ct_toggle,
        btn_prev, btn_next, btn_next_unreviewed, btn_ln_validation,
        btn_accept, btn_reject, btn_correct,
        btn_new_lesion, btn_paint, btn_erase, btn_view_mode, btn_revert_ai,
        btn_mode_1click, btn_mode_wand,
        btn_edge_both, btn_edge_ct, btn_edge_pet,
        btn_pt, btn_nt, btn_m2, btn_fit, btn_ax, btn_cor, btn_sag, btn_cv, btn_mri_main, btn_mri_comp, btn_ps, btn_ns,
        btn_xnat_login, btn_xnat_prev, btn_xnat_save, btn_xnat_next, btn_xnat_preproc,
        btn_xnat_prefetch_all, btn_xnat_cancel_prefetch
    ]
    append!(action_buttons, anat_rm_btns)
    append!(action_buttons, all_section_buttons)
    for (_, b) in add_opt_buttons
        !(b in action_buttons) && push!(action_buttons, b)
    end
    _lmw_observables[:action_buttons] = action_buttons
    _lmw_observables[:btn_mri_main] = btn_mri_main
    _lmw_observables[:btn_mri_comp] = btn_mri_comp
    _lmw_observables[:btn_add_anat_rel] = btn_add_anat_rel
    _lmw_observables[:anat_rm_btns] = anat_rm_btns
    _lmw_observables[:anat_rel_menus] = anat_rel_menus
    _lmw_observables[:anat_struct_menus] = anat_struct_menus
    _lmw_observables[:btn_xnat_login] = btn_xnat_login
    _lmw_observables[:xnat_proj_menu] = menu_xnat_proj
    _lmw_observables[:xnat_filter_menu] = menu_xnat_filter
    _lmw_observables[:xnat_filter_opts] = xnat_filter_opts
    _lmw_observables[:xnat_subj_menu] = menu_xnat_subj
    _lmw_observables[:xnat_patient_search] = tb_patient_search
    _lmw_observables[:step_xnat_subject] = _step_xnat_subject!
    _lmw_observables[:tb_patient_search] = tb_patient_search
    _lmw_observables[:rank_best_overlap] = _rank_best_overlap_matches
    _lmw_observables[:raw_subjects_cache] = raw_subjects_cache
    _lmw_observables[:raw_subject_users_cache] = raw_subject_users_cache
    _lmw_observables[:filter_and_set_subjects] = _filter_and_set_subjects!
    _lmw_observables[:refresh_xnat_filter_options] = _refresh_xnat_filter_options!
    _lmw_observables[:build_xnat_filter_options] = build_xnat_filter_options
    _lmw_observables[:matches_xnat_filter] = matches_xnat_filter
    _lmw_observables[:format_xnat_subject_entry] = _format_xnat_subject_entry
    _lmw_observables[:btn_load_patient] = btn_load_patient
    _lmw_observables[:resolve_save_xnat_target] = _resolve_save_xnat_target
    _lmw_observables[:fetch_and_populate_subjects] = _fetch_and_populate_subjects!
    _lmw_observables[:btn_xnat_prefetch_all] = btn_xnat_prefetch_all
    _lmw_observables[:xnat_prefetch_running] = _xnat_prefetch_running
    _lmw_observables[:xnat_status_lbl] = lbl_xnat_status
    _lmw_observables[:update_auth_status] = _update_auth_status!

    # Modality GUI-only sync functions (update slider/textbox/title without re-sending WindowingEvent)
    function _sync_windowing_gui(mod_name::String, min_v::Real, max_v::Real)
        up = uppercase(strip(mod_name))
        haskey(_win_gui_syncers, up) && _win_gui_syncers[up](min_v, max_v)
    end
    _lmw_observables[:sync_windowing_gui] = _sync_windowing_gui
    _lmw_observables[:apply_global_state] = apply_global_state
    _lmw_observables[:sync_custom_options] = _sync_case_custom_options!
    _lmw_observables[:switch_to_hdf5] = _switch_to_hdf5!
    _lmw_observables[:sync_ct_gui] = (min_v, max_v) -> _sync_windowing_gui("CT", min_v, max_v)
    _lmw_observables[:sync_pet_gui] = (min_v, max_v) -> _sync_windowing_gui("PET", min_v, max_v)
    _lmw_observables[:tb_ct_min] = tb_ct_min
    _lmw_observables[:tb_ct_max] = tb_ct_max
    _lmw_observables[:tb_pet_min] = tb_pet_min
    _lmw_observables[:tb_pet_max] = tb_pet_max
    _lmw_observables[:islider_pet] = islider_pet
    _lmw_observables[:tb_ct_soft_min] = tb_ct_soft_min
    _lmw_observables[:tb_ct_soft_max] = tb_ct_soft_max
    _lmw_observables[:tb_ct_bone_min] = tb_ct_bone_min
    _lmw_observables[:tb_ct_bone_max] = tb_ct_bone_max
    _lmw_observables[:tb_ct_lung_min] = tb_ct_lung_min
    _lmw_observables[:tb_ct_lung_max] = tb_ct_lung_max
    _lmw_observables[:islider_ct_soft] = islider_ct_soft
    _lmw_observables[:islider_ct_bone] = islider_ct_bone
    _lmw_observables[:islider_ct_lung] = islider_ct_lung
    _lmw_observables[:tb_t2_min] = tb_t2_min
    _lmw_observables[:tb_t2_max] = tb_t2_max
    _lmw_observables[:tb_adc_min] = tb_adc_min
    _lmw_observables[:tb_adc_max] = tb_adc_max

    _lmw_observables[:slider_brush] = slider_brush
    _lmw_observables[:slider_blend] = slider_blend
    _lmw_observables[:is_syncing_blend] = is_syncing_blend
    _lmw_observables[:slider_label_opacity] = slider_label_opacity
    _lmw_observables[:is_syncing_label_opacity] = is_syncing_label_opacity
    _lmw_observables[:set_label_opacity_cfg] = (v) -> begin
        display_cfg["label_opacity"] = Float32(v)
        next!(_display_cfg_save_subject, true)
    end
    _lmw_observables[:menu_m2_mode] = menu_m2_mode
    _lmw_observables[:btn_semantic_filter] = btn_semantic_filter
    _lmw_observables[:lbl_semantic_filter] = lbl_semantic_filter
    _lmw_observables[:refresh_lesion_dropdown_for_tp] = refresh_lesion_dropdown_for_tp!

    # Safe redraw trigger — incrementing this marks the Makie scene dirty
    # without toggling visibility (unlike notify(fig.scene.visible))
    _redraw_trigger = Observable(0)
    on(_redraw_trigger) do _; end  # no-op listener to keep Observable alive
    _lmw_observables[:redraw_trigger] = _redraw_trigger


    obs_next_lesion = Observable(0)
    obs_prev_lesion = Observable(0)
    _is_stepping_lesion = Ref(false)

    function _heal_lesion_options_if_needed!()
        filter_val = try
            menu_filter.selection[] === nothing ? "All" : String(menu_filter.selection[])
        catch
            "All"
        end
        filter_val == "All" || return lesion_ids[]
        (_MEH !== nothing && isdefined(_MEH, :semantic_filter_active) && _MEH.semantic_filter_active[]) && return lesion_ids[]
        _MEH === nothing && return lesion_ids[]

        tp = try _MEH.current_tp_index[] catch; 0 end
        is_ln_mode = isdefined(_MEH, :lymph_node_validation_mode) && _MEH.lymph_node_validation_mode[]
        mask_ref = !is_ln_mode && isdefined(_MEH, :tp_data_cache) ? lock(_MEH._tp_cache_lock) do
            haskey(_MEH.tp_data_cache, tp) ? _MEH.tp_data_cache[tp].mask : nothing
        end : nothing

        expected_ids = Int[]
        seg_names = isdefined(_MEH, :tp_segment_names) ? get(_MEH.tp_segment_names, tp, Dict{Int, String}()) : Dict{Int, String}()
        if !is_ln_mode && mask_ref !== nothing
            expected_ids = get!(_cached_lesion_ids, tp) do
                Int.(filter(x -> x > 0, sort(unique(mask_ref))))
            end
            if isempty(expected_ids)
                if lesion_ids[] != ["(none)"]
                    is_syncing_selection[] = true
                    try
                        lesion_ids[] = ["(none)"]
                        les_menu.options[] = ["(none)"]
                        les_menu.i_selected[] = 1
                        les_menu.selection[] = "(none)"
                        _skip_apply_state[] = true
                        active_lesion_id[] = "(none)"
                    finally
                        is_syncing_selection[] = false
                    end
                end
                return ["(none)"]
            end
        else
            cached = get(_cached_lesion_ids, tp, Int[])
            if !isempty(cached)
                append!(expected_ids, cached)
            end
            if !is_ln_mode
                for sid in keys(seg_names)
                    sid > 0 && !(sid in expected_ids) && push!(expected_ids, sid)
                end
            end
            isempty(expected_ids) && return lesion_ids[]
        end

        opts = copy(lesion_ids[])
        changed = false
        expected_set = Set{Int}(expected_ids)
        if !is_ln_mode && mask_ref !== nothing
            len_before = length(opts)
            filter!(o -> begin
                olid = parse_lesion_id(o)
                olid !== nothing && (olid in expected_set)
            end, opts)
            if length(opts) != len_before
                changed = true
            end
        end

        existing_lids = Set{Int}()
        for opt in opts
            olid = parse_lesion_id(opt)
            olid !== nothing && olid > 0 && push!(existing_lids, olid)
        end

        if !(length(existing_lids) >= length(expected_ids) && all(in(existing_lids), expected_ids))
            db = lesion_db[]
            for sid in sort(unique(expected_ids))
                sid > 0 || continue
                (sid in existing_lids) && continue
                d_name = ""
                entry = get_lesion_state(db, string(sid))
                if !isempty(entry)
                    d_disp = get(entry, "_display_name", "")
                    if !isempty(d_disp) && !startswith(d_disp, "Lesion ")
                        d_name = replace(d_disp, Regex("^$(sid):\\s*") => "")
                    else
                        d_anat = get(entry, "BaseAnatomy", "")
                        d_side = get(entry, "BaseAnatomySide", "")
                        if !isempty(d_anat)
                            clean_a = titlecase(replace(replace(d_anat, r"\s*\(UBERON\)" => ""), "_" => " "))
                            d_name = (isempty(d_side) || d_side == "None" ? "" : "$d_side ") * clean_a
                        end
                    end
                end
                if isempty(d_name)
                    d_name = get(seg_names, sid, "")
                end
                if isempty(d_name)
                    d_name = "Lesion $sid"
                end
                push!(opts, "$sid: $d_name")
                push!(existing_lids, sid)
                changed = true
            end
        end

        if changed
            filter!(o -> o != "(none)", opts)
            sort_val = try
                menu_sort.selection[] === nothing ? "By Index" : String(menu_sort.selection[])
            catch
                "By Index"
            end
            if sort_val == "By Index"
                sort!(opts; by = o -> something(parse_lesion_id(o), typemax(Int)))
            end
            cur_idx = _find_lesion_opt_index(active_lesion_id[], opts)
            is_syncing_selection[] = true
            try
                lesion_ids[] = opts
                les_menu.options[] = opts
                if cur_idx !== nothing
                    les_menu.i_selected[] = cur_idx
                    les_menu.selection[] = opts[cur_idx]
                end
            finally
                is_syncing_selection[] = false
            end
        end
        return opts
    end

    function _step_lesion_selection!(delta::Int)
        delta == 0 && return
        _is_stepping_lesion[] && return
        _is_stepping_lesion[] = true
        try
            prev_str = active_lesion_id[]
            opts = _heal_lesion_options_if_needed!()
            isempty(opts) && return
            idx = _find_lesion_opt_index(prev_str, opts)
            n_opts = length(opts)
            if idx === nothing
                prev_lid = parse_lesion_id(prev_str)
                new_idx = if prev_lid !== nothing && prev_lid > 0 && n_opts > 1
                    if delta > 0
                        cand = findfirst(o -> (ol = parse_lesion_id(o); ol !== nothing && ol > prev_lid), opts)
                        cand === nothing ? 1 : cand
                    else
                        cand = findlast(o -> (ol = parse_lesion_id(o); ol !== nothing && ol < prev_lid), opts)
                        cand === nothing ? n_opts : cand
                    end
                else
                    1
                end
            else
                new_idx = mod1(idx + delta, n_opts)
            end
            if n_opts > 1 && opts[new_idx] == "(none)" && any(!=("(none)"), opts)
                step_dir = delta >= 0 ? 1 : -1
                new_idx = mod1(new_idx + step_dir, n_opts)
            end
            active_lesion_id[] = opts[new_idx]
        catch e
            @warn "[LESION-NAV] Error in lesion nav: $e"
        finally
            _is_stepping_lesion[] = false
        end
    end

    on(obs_next_lesion) do _
        _step_lesion_selection!(1)
    end
    on(obs_prev_lesion) do _
        _step_lesion_selection!(-1)
    end
    
    _lmw_observables[:obs_next_lesion] = obs_next_lesion
    _lmw_observables[:obs_prev_lesion] = obs_prev_lesion

    obs_select_lesion_id = Observable{Int}(0)
    on(obs_select_lesion_id) do target_lid
        target_lid <= 0 && return
        opts = copy(lesion_ids[])
        idx = findfirst(opt -> parse_lesion_id(opt) == target_lid, opts)
        if idx === nothing
            tp_cur = try _MEH.current_tp_index[] catch; 0 end
            disp_nm = ""
            try
                if isdefined(_MEH, :tp_segment_names) && haskey(_MEH.tp_segment_names, tp_cur)
                    disp_nm = get(_MEH.tp_segment_names[tp_cur], target_lid, "")
                end
                if isempty(disp_nm) && isdefined(_MEH, :global_organ_mapping)
                    disp_nm = get(_MEH.global_organ_mapping[], target_lid, "")
                end
            catch; end
            if isempty(disp_nm) || disp_nm == "Unknown"
                disp_nm = "Lesion $target_lid"
            end
            disp_nm = replace(disp_nm, Regex("^$(target_lid):\\s*") => "")
            new_opt = "$target_lid: $disp_nm"
            filter!(o -> o != "(none)", opts)
            push!(opts, new_opt)
            sort!(opts; by = o -> something(parse_lesion_id(o), typemax(Int)))
            is_syncing_selection[] = true
            try
                lesion_ids[] = opts
                les_menu.options[] = opts
            finally
                is_syncing_selection[] = false
            end
            idx = findfirst(==(new_opt), opts)
        end
        if idx !== nothing
            is_syncing_selection[] = true
            try
                les_menu.selection[] = opts[idx]
                les_menu.i_selected[] = idx
            finally
                is_syncing_selection[] = false
            end
            active_lesion_id[] = opts[idx]
        end
    end
    _lmw_observables[:obs_select_lesion_id] = obs_select_lesion_id

    # ── Keyboard-triggered action observables ──────────────────────────────
    # These are triggered from MakieEventHandlers when keyboard shortcuts fire,
    # executing the same logic as the GUI buttons.

    obs_accept = Observable(0)
    on(obs_accept) do _
        menu_obs_state.selection[] = "ACCEPTED"
        idx = findfirst(==("ACCEPTED"), menu_obs_state.options[])
        idx !== nothing && (menu_obs_state.i_selected[] = idx)
        trigger_autosave()
        try _MEH.auto_advance_after_decision!() catch; end
    end
    _lmw_observables[:obs_accept] = obs_accept

    obs_reject = Observable(0)
    on(obs_reject) do _
        menu_obs_state.selection[] = "REJECTED"
        idx = findfirst(==("REJECTED"), menu_obs_state.options[])
        idx !== nothing && (menu_obs_state.i_selected[] = idx)
        trigger_autosave()
        try _MEH.auto_advance_after_decision!() catch; end
    end
    _lmw_observables[:obs_reject] = obs_reject

    obs_uncertain = Observable(0)
    on(obs_uncertain) do _
        menu_obs_state.selection[] = "UNCERTAIN"
        idx = findfirst(==("UNCERTAIN"), menu_obs_state.options[])
        idx !== nothing && (menu_obs_state.i_selected[] = idx)
        trigger_autosave()
    end
    _lmw_observables[:obs_uncertain] = obs_uncertain

    obs_resolved = Observable(0)
    on(obs_resolved) do _
        menu_obs_state.selection[] = "RESOLVED"
        idx = findfirst(==("RESOLVED"), menu_obs_state.options[])
        idx !== nothing && (menu_obs_state.i_selected[] = idx)
        trigger_autosave()
    end
    _lmw_observables[:obs_resolved] = obs_resolved

    obs_center = Observable(0)
    on(obs_center) do _
        # Center lesion: trigger SyncLesionEvent for current active lesion
        lid = parse_lesion_id(active_lesion_id[])
        if lid !== nothing && lid > 0
            put!(channel, MakieEvents.SyncLesionEvent(lid))
            if _MEH.PERF_LOG[]; println("[KEYBOARD] D/Center → SyncLesion $lid"); flush(stdout); end
        end
    end
    _lmw_observables[:obs_center] = obs_center

    # New Lesion observable (keyboard N)
    obs_new_lesion = Observable(0)
    on(obs_new_lesion) do _
        _safe_ui_update(() -> begin
            # Simulate btn_new_lesion click
            btn_new_lesion.clicks[] = btn_new_lesion.clicks[] + 1
        end)
    end
    _lmw_observables[:obs_new_lesion] = obs_new_lesion

    # Erase mode observable (keyboard Del)
    obs_erase_mode = Observable(0)
    on(obs_erase_mode) do _
        _safe_ui_update(() -> begin
            if current_paint_mode[] != :erase
                # Switch to erase mode (same as btn_erase click)
                btn_erase.clicks[] = btn_erase.clicks[] + 1
            end
        end)
    end
    _lmw_observables[:obs_erase_mode] = obs_erase_mode

    # Toggle anatomy observable (keyboard B)
    obs_toggle_anatomy = Observable(0)
    on(obs_toggle_anatomy) do _
        _safe_ui_update(() -> begin
            btn_vis_anatomy.clicks[] = btn_vis_anatomy.clicks[] + 1
        end)
    end
    _lmw_observables[:obs_toggle_anatomy] = obs_toggle_anatomy

    # Toggle crosshair observable (keyboard H)
    obs_toggle_crosshair = Observable(0)
    on(obs_toggle_crosshair) do _
        _safe_ui_update(() -> begin
            btn_vis_crosshair.clicks[] = btn_vis_crosshair.clicks[] + 1
        end)
    end
    _lmw_observables[:obs_toggle_crosshair] = obs_toggle_crosshair

    # Sync scroll state change — updates the GUI button
    obs_sync_scroll_changed = Observable(0)
    on(obs_sync_scroll_changed) do _
        _safe_ui_update(() -> begin
            try
                # Read current state from the first stateObject — we check via the event handler result
                # For now just toggle the button label
                current_label = btn_sync_scroll.label[]
                if current_label == "Sync: ON"
                    btn_sync_scroll.label[] = "Sync: OFF"
                    btn_sync_scroll.buttoncolor[] = BG_PNL
                else
                    btn_sync_scroll.label[] = "Sync: ON"
                    btn_sync_scroll.buttoncolor[] = RGBf(0.2, 0.6, 0.3)
                end
            catch; end
        end)
    end
    _lmw_observables[:obs_sync_scroll_changed] = obs_sync_scroll_changed

    obs_edit_mode = Observable(0)
    on(obs_edit_mode) do _
        _safe_ui_update(() -> begin
            # Same as btn_paint click — update GUI button colors + paint mode
            current_paint_mode[] = :paint
            btn_paint.buttoncolor[] = GRN
            btn_erase.buttoncolor[] = BG_PNL
            btn_view_mode.buttoncolor[] = BG_PNL
            empty!(_MASK_IDS_CACHE)
            empty!(_cached_lesion_ids)
            empty!(_organ_classification_cache)
            @info "[KEYBOARD] E → Paint mode GUI updated"
        end)
    end
    _lmw_observables[:obs_edit_mode] = obs_edit_mode

    obs_view_mode = Observable(0)
    on(obs_view_mode) do _
        _safe_ui_update(() -> begin
            # Same as btn_view_mode click — update GUI button colors + view mode
            current_paint_mode[] = :view
            btn_paint.buttoncolor[] = BG_PNL
            btn_erase.buttoncolor[] = BG_PNL
            btn_view_mode.buttoncolor[] = BLU_BTN
            move_lesion_active[] = false
            btn_move_lesion.buttoncolor[] = BG_PNL
            @info "[KEYBOARD] Esc → View mode GUI updated"
        end)
    end
    _lmw_observables[:obs_view_mode] = obs_view_mode

    obs_flag_reg = Observable(0)
    on(obs_flag_reg) do _
        _safe_ui_update(() -> begin
            @info "[KEYBOARD] Shift+R → Flag registration"
            menu_reg_qc.selection[] = "QUESTIONABLE"
            try trigger_autosave() catch; end
        end)
    end
    _lmw_observables[:obs_flag_reg] = obs_flag_reg
    _lmw_observables[:algo_combo_selection] = algo_combo.selection

    # Enable row widget cache NOW that all sections are built
    _row_cache_ready[] = true
    
    # ── Coordinated startup preload ──────────────────────────────────────
    # Single async task that coordinates ALL preloading in the right order.
    # The loading overlay in AppMain waits for _gui_preload_done before hiding.
    _gui_preload_done = Ref(false)
    _lmw_observables[:gui_preload_done] = _gui_preload_done
    
    @async begin
        t_preload = time_ns()
        
        # Phase 1: Let layout solver finish computing all widget positions (1s settle time)
        sleep(1.0)
        
        # Phase 2: Build bbox cache for fast scroll
        _cache_widget_bboxes!()
        g.block_updates = true
        println("[PRELOAD] BBox cache built: $(length(_bbox_cache)) widgets"); flush(stdout)
        
        # Phase 3: Enable scroll
        _scroll_ready[] = true
        println("[PRELOAD] Scroll enabled"); flush(stdout)
        
        # Phase 4: Signal readiness
        _gui_preload_done[] = true
        t_ms = (time_ns() - t_preload) / 1e6
        println("[PRELOAD] GUI preload complete in $(round(t_ms, digits=0))ms"); flush(stdout)
    end
    
    return res

end

"""
Display the metadata Figure using the thread-safe synchronized GLMakie render loop.
"""
function display_metadata_window(fig::Figure)
    screen = lock(GLOBAL_OPENGL_LOCK) do
        GLMakie.Screen(fig.scene; renderloop=synchronized_makie_renderloop)
    end
    
    # Fix: Force hasfocus=true so GLMakie's MousePositionUpdater always tracks
    # the mouse position. Without this, the Makie window ignores mouse movement
    # when it doesn't have window focus (e.g., when the GLFW viewer window is
    # focused), which prevents button click detection entirely.
    #
    # Root cause: GLMakie/src/events.jl MousePositionUpdater has:
    #   !p.hasfocus[] && return
    # This skips mouse tracking when the window isn't focused, so
    # mouse_was_inside is never set to true, and button clicks are ignored.
    events(fig.scene).hasfocus[] = true
    on(events(fig.scene).hasfocus) do focused
        # Override any GLFW focus-lost events — always keep tracking
        if !focused
            # Fix 2C: Close any open dropdowns when switching to the 3D viewer window
            for m in _ALL_MENUS
                try; m.is_open[] && (m.is_open[] = false); catch; end
            end
            @async (events(fig.scene).hasfocus[] = true)
        end
    end
    
    # ── Loading Overlay for Makie ──────────────────────────────────────────────
    overlay_grid = GridLayout(fig.layout[1:end, 1:end], tellwidth=false, tellheight=false, )
    loading_bg = Box(overlay_grid[1, 1], color=(:black, 0.85), strokewidth=0)
    loading_txt = Label(overlay_grid[1, 1], "LOADING APPLICATION...\nPlease wait while engines initialize.", color=:white, fontsize=30, font=:bold, halign=:center, valign=:center)
    
    _lmw_observables[:loading_overlay_bg] = loading_bg
    _lmw_observables[:loading_overlay_txt] = loading_txt

    # ── Login State (Managed via separate XnatLoginWindow) ────────────────────
    _login_visible[] = false
    _lmw_observables[:login_authenticated] = _login_authenticated
    _lmw_observables[:login_visible] = _login_visible
    _lmw_observables[:login_user] = (displayed_string = Observable{String}(""), stored_string = Observable{String}(""), placeholder = Observable{String}("user"))
    _lmw_observables[:login_bg] = loading_bg

    # ── Intercept Clicks to Prevent Click-Through & Lock GUI Controls ─────────
    in_rect(p, b) = (p[1] >= b.origin[1] && p[1] <= b.origin[1] + b.widths[1] &&
                     p[2] >= b.origin[2] && p[2] <= b.origin[2] + b.widths[2])

    function _is_on_action_control(pos)::Bool
        act_btns = get(_lmw_observables, :action_buttons, nothing)
        if act_btns !== nothing
            for btn in act_btns
                try
                    if hasproperty(btn, :blockscene) && !btn.blockscene.visible[]
                        continue
                    end
                    bb = btn.layoutobservables.computedbbox[]
                    in_rect(pos, bb) && return true
                catch; end
            end
        end
        add_btns = get(_lmw_observables, :add_opt_buttons, nothing)
        if add_btns !== nothing
            for (_, btn) in add_btns
                try
                    if hasproperty(btn, :blockscene) && !btn.blockscene.visible[]
                        continue
                    end
                    bb = btn.layoutobservables.computedbbox[]
                    in_rect(pos, bb) && return true
                catch; end
            end
        end
        custom_open = get(_lmw_observables, :custom_add_row_open, nothing)
        main_g = get(_lmw_observables, :g, nothing)
        if custom_open !== nothing && main_g !== nothing
            for (ar, is_open_ref) in custom_open
                if is_open_ref[]
                    for c in main_g.content
                        if c.span.rows.start <= ar && c.span.rows.stop >= ar
                            try
                                bb = c.content.layoutobservables.computedbbox[]
                                in_rect(pos, bb) && return true
                            catch; end
                        end
                    end
                end
            end
        end
        return false
    end
    _is_on_custom_option_control = _is_on_action_control

    function _is_inside_menu_options(pos, m::Makie.Menu)::Bool
        try
            if hasproperty(m, :blockscene) && !isempty(m.blockscene.children)
                vp = m.blockscene.children[1].viewport[]
                return (pos[1] >= vp.origin[1] && pos[1] <= vp.origin[1] + vp.widths[1] &&
                        pos[2] >= vp.origin[2] && pos[2] <= vp.origin[2] + vp.widths[2])
            end
        catch; end
        return false
    end

    function _is_inside_menu_button(pos, m::Makie.Menu)::Bool
        try
            bb = m.layoutobservables.computedbbox[]
            return in_rect(pos, bb)
        catch; end
        return false
    end

    function _resolve_clicked_menu_option(m::Makie.Menu, pos)::Tuple{Union{Int, Nothing}, Union{String, Nothing}}
        try
            if hasproperty(m, :blockscene) && !isempty(m.blockscene.children)
                menuscene = m.blockscene.children[1]
                poly_plots = [p for p in menuscene.plots if p isa Makie.Poly]
                if !isempty(poly_plots)
                    rects = poly_plots[1][1][]
                    t = translation(menuscene)[]
                    mp = Makie.screen_relative(menuscene, pos)
                    ytrans = mp[2] - t[2]
                    matched_idx = findfirst(r -> (mp[1] >= r.origin[1] && mp[1] <= r.origin[1] + r.widths[1] &&
                                                   ytrans >= r.origin[2] && ytrans <= r.origin[2] + r.widths[2]), rects)
                    if matched_idx !== nothing && !isempty(m.options[]) && matched_idx <= length(m.options[])
                        opt_val = m.options[][matched_idx]
                        opt_str = string(opt_val isa Pair ? opt_val[1] : opt_val)
                        return (matched_idx, opt_str)
                    end
                end
            end
        catch; end
        return (nothing, nothing)
    end

    function _apply_menu_option_click!(m::Makie.Menu, opt_str::Union{String, Nothing})
        opt_str === nothing && return
        prev_sel = m.selection[]
        _set_menu_selection_string!(m, opt_str)
        if m.selection[] == prev_sel
            notify(m.selection)
        end
        xnat_menus = (
            get(_lmw_observables, :xnat_subj_menu, nothing),
            get(_lmw_observables, :xnat_proj_menu, nothing),
            get(_lmw_observables, :xnat_filter_menu, nothing),
        )
        if !any(xm -> xm !== nothing && m === xm, xnat_menus)
            request_autosave()
        end
    end

    # Priority 100: Top-Level Modal Interceptor (Loading Lock & Dropdown Lock)
    on(events(fig.scene).mousebutton, priority=100) do event
        # 1. Loading Overlay: Block all clicks while application / engines initialize
        is_loading = try loading_bg.visible[] catch; false end
        if is_loading
            return Consume(true)
        end

        # 3. Dropdown Active Modal Handling: When a dropdown is open, handle its selection and lock ONLY controls directly underneath the popup
        open_menu = _get_active_open_menu()
        if open_menu !== nothing
            pos = events(fig.scene).mouseposition[]

            # Case A: Click inside the expanded options list scene
            if _is_inside_menu_options(pos, open_menu)
                if event.action == Mouse.release
                    _, opt_str = _resolve_clicked_menu_option(open_menu, pos)
                    try open_menu.is_open[] = false catch; end
                    _active_open_menu[] = nothing
                    _apply_menu_option_click!(open_menu, opt_str)
                end
                _dropdown_event_active[] = false
                return Consume(true) # Protect whatever was underneath the options dropdown
            end

            # Case B: Click on the open dropdown's own button (toggle/close)
            if _is_inside_menu_button(pos, open_menu)
                if event.action == Mouse.release
                    try open_menu.is_open[] = false catch; end
                    _active_open_menu[] = nothing
                end
                _dropdown_event_active[] = false
                return Consume(true)
            end

            # Case C: Click OUTSIDE the open dropdown on any other area (button, slider, section header, etc.)
            try open_menu.is_open[] = false catch; end
            _active_open_menu[] = nothing
            _dropdown_event_active[] = false
            return Consume(false) # Let the clicked control receive the click cleanly and immediately!
        end

        return Consume(false)
    end

    lock(GLOBAL_OPENGL_LOCK) do
        display(screen, fig)
    end
    _lmw_observables[:metadata_screen] = screen

    return screen
end

"""
    focus_metadata_window!() -> Bool

Restore and focus the GLMakie Lesion Metadata GUI window if open.
"""
function focus_metadata_window!()::Bool
    scr = get(_lmw_observables, :metadata_screen, nothing)
    scr === nothing && return false
    try
        if isdefined(scr, :glscreen) && scr.glscreen !== nothing && isopen(scr)
            lock(GLOBAL_OPENGL_LOCK) do
                GLMakie.GLFW.RestoreWindow(scr.glscreen)
                GLMakie.GLFW.ShowWindow(scr.glscreen)
                GLMakie.GLFW.FocusWindow(scr.glscreen)
            end
            return true
        end
    catch e
        @debug "[LMW] focus_metadata_window! failed: $e"
    end
    return false
end

end # module LesionMetadataWindow
