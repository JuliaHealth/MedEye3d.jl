module UOTLesionTracker

using HDF5
using JSON
using Statistics
using LinearAlgebra
using Dates
using StaticArrays
using NIfTI
using KernelAbstractions
using CUDA

export UOTTrackingConfig, LesionInstance, StudyVolumeData
export DisplacementFieldData, KinematicsTrustData, LineageEdge, PairTrackingResult
export is_physiological_organ_name, get_physiological_exclusion_ids
export is_lung_sliding_organ_name, is_liver_sliding_organ_name, canonical_organ_category
export filter_physiological_lesions, compute_lesion_mass, extract_lesion_instances, load_hdf5_studies
export compute_mind_ssc, estimate_displacement_field
export compute_kinematics_and_sliding_trust, distance_transform_edt
export compute_appearance_similarity_matrix, build_cost_matrix_4a, build_cost_matrix_4b, build_cost_matrix_hybrid
export calibrate_asymmetric_marginals, solve_uot_sinkhorn_log, solve_fugw_plan
export prune_transport_plan_to_lineage, track_pair_uot, build_matches_json_from_lineage, track_hdf5_uot!
export run_diaphragm_phantom_verification

const MRI_MODALITIES = Set(["T2", "ADC", "DWI", "T1", "DCE", "MRI", "FLAIR"])
const FUNCTIONAL_MODALITIES = Set(["PET", "SPECT", "NM"])
const STRUCTURAL_MODALITIES = Set(["CT", "T2", "ADC", "DWI", "T1", "DCE", "MRI", "FLAIR"])

# =============================================================================
# Configuration & Core Data Structures
# =============================================================================

"""
    UOTTrackingConfig(; kwargs...)

Hyperparameters and execution switches for Registration-Aware Unbalanced Optimal
Transport (UOT) and Sliding-Laplacian lesion tracking in MedEye3d.jl.
"""
Base.@kwdef struct UOTTrackingConfig
    instance_level::String = "component" # "component" (26-CC per segment_int) | "label"
    mass_mode::String = "surface"        # "surface" ((vol_cm3)^(2/3)) | "cm3"
    prefer_expert::Bool = false
    filter_physiological::Bool = true
    physio_overlap_threshold::Float64 = 0.15
    min_voxels::Int = 1

    # Registration backend
    reg_backend::String = "auto"         # "auto" | "svf" | "external" | "none"
    disp_field_path::Union{Nothing, String} = nothing
    device::String = "auto"              # "auto" | "cuda" | "cpu"
    svf_coarse_mm::Float64 = 4.5
    svf_fine_mm::Float64 = 2.5
    svf_iters_coarse::Int = 45
    svf_iters_fine::Int = 30
    svf_lr::Float64 = 0.35
    svf_reg_weight::Float64 = 1.25
    svf_steps::Int = 6

    # Sliding-Laplacian & kinematic trust (Steps 2-3)
    l_w_mm::Float64 = 4.0
    beta_L::Float64 = 2.0
    beta_J::Float64 = 1.0
    eps_J::Float64 = 1e-4

    # Ground cost formulation (Step 4)
    cost_mode::String = "hybrid"         # "4a" | "4b" | "hybrid" | "fugw"
    l_0_mm::Float64 = 18.0
    w_R::Float64 = 2.0
    w_S::Float64 = 0.35
    eta::Float64 = 2.0
    organ_mismatch_penalty::Float64 = 2.5

    # Formulation 4B Varadhan anisotropic heat-kernel geodesics
    l_ref_mm::Float64 = 6.0
    gamma_cond::Float64 = 1.2
    sigma_shear_mm::Float64 = 13.0
    varadhan_grid_mm::Float64 = 4.5
    varadhan_pad_mm::Float64 = 36.0
    varadhan_max_nodes::Int = 75000
    hybrid_alpha_4b::Float64 = 0.25

    # FUGW parameters
    alpha_fugw::Float64 = 0.45
    fugw_outer_iters::Int = 25

    # UOT Sinkhorn & asymmetric marginals (Step 5)
    rho_base::Float64 = 2.5
    lam_override::Union{Nothing, Float64} = nothing
    mu_override::Union{Nothing, Float64} = nothing
    eps_sinkhorn::Float64 = 0.1
    max_sinkhorn_iter::Int = 500
    sinkhorn_tol::Float64 = 1e-7

    # Lineage pruning (Step 6)
    tau_row::Float64 = 0.25
    tau_col::Float64 = 0.25
    tau_min::Float64 = 0.04
end

function _clone_config(cfg::UOTTrackingConfig; kwargs...)
    d = Dict{Symbol, Any}()
    for fn in fieldnames(UOTTrackingConfig)
        d[fn] = getfield(cfg, fn)
    end
    for (k, v) in kwargs
        d[k] = v
    end
    return UOTTrackingConfig(; d...)
end

"""Discrete 2D or 3D lesion instance in grid coordinates matching the host volume."""
struct LesionInstance
    instance_id::String
    study_idx::Int
    tp::Int
    modality::String
    lesion_node_name::String
    segment_int::Int
    cc_idx::Int
    display_name::String
    voxel_count::Int
    volume_mm3::Float64
    radius_mm::Float64
    mass::Float64
    centroid_mm::Vector{Float64}
    centroid_vox::Vector{Float64} # 0-based voxel coordinates matching Python centroid_vox
    bbox::Vector{Int}            # [s1, e1, s2, e2, ...] 1-based inclusive bounds
    primary_organ::String
    organ_category::String
    suv_max::Float64
    suv_mean::Float64
    local_mask::Union{Nothing, Array{Bool}}
end

"""Loaded metadata, geometry, and volumes for one HDF5 study group."""
mutable struct StudyVolumeData
    study_idx::Int
    tp::Int
    group_name::String
    family::String   # "PET_CT" | "SPECT_CT" | "MRI"
    modality::String # "CT" | "PET" | "SPECT" | "T2" | "ADC" | ...
    structural_ds_name::Union{Nothing, String}
    functional_ds_name::Union{Nothing, String}
    lesion_ds_name::Union{Nothing, String}
    lesion_node_name::String
    anatomy_ds_name::Union{Nothing, String}
    shape::Tuple{Int, Int, Int}          # (Nx, Ny, Nz) in Julia HDF5 order
    spacing_mm::Tuple{Float64, Float64, Float64}
    origin_mm::Tuple{Float64, Float64, Float64}
    anatomy_labels::Dict{Int, String}
    segment_names::Dict{Int, String}
    excluded_physiological_lids::Vector{Int}
    instances::Vector{LesionInstance}
    structural_vol::Union{Nothing, Array{Float32, 3}}
    functional_vol::Union{Nothing, Array{Float32, 3}}
    lesion_mask::Union{Nothing, Array{Int32, 3}}
    anatomy_mask::Union{Nothing, Array{Int32, 3}}
end

"""Dense forward and inverse physical-mm displacement fields `(D, grid...)`."""
struct DisplacementFieldData
    u_fwd_mm::Array{Float32}
    u_inv_mm::Array{Float32}
    grid_spacing_mm::Vector{Float64}
    grid_origin_mm::Vector{Float64}
    backend_used::String
    elapsed_s::Float64
    valid_overlap_fraction::Float64
end

"""Physical differential invariants and Pace et al. sliding-aware trust field."""
struct KinematicsTrustData
    jacobian_det::Array{Float32}
    abs_log_jacobian::Array{Float32}
    laplacian_iso_norm::Array{Float32}
    laplacian_slide_norm::Array{Float32}
    sliding_distance_mm::Array{Float32}
    sliding_weight::Array{Float32}
    tau_slide::Array{Float32}
    grid_spacing_mm::Vector{Float64}
    grid_origin_mm::Vector{Float64}
    normal_source::String
end

"""Pruned directed lesion evolution edge (`CONT`, `SPLIT`, `MERGE`)."""
struct LineageEdge
    src_idx::Int
    dst_idx::Int
    src_instance_id::String
    dst_instance_id::String
    src_segment_int::Int
    dst_segment_int::Int
    event::String
    transported_mass::Float64
    cost::Float64
    tau_slide::Float64
    d_pull_mm::Float64
    d_varadhan_mm::Union{Nothing, Float64}
    similarity::Float64
    delta_vol_pct::Float64
    delta_suv_max_pct::Union{Nothing, Float64}
end

"""Full tracking result between a source study and destination study."""
struct PairTrackingResult
    pair_id::String
    pair_category::String
    src_study_idx::Int
    dst_study_idx::Int
    src_tp::Int
    dst_tp::Int
    src_modality::String
    dst_modality::String
    src_lesion_node::String
    dst_lesion_node::String
    cost_mode_used::String
    reg_backend_used::String
    reg_elapsed_s::Float64
    lam::Float64
    mu::Float64
    rho_vol::Float64
    mean_jacobian::Float64
    folding_fraction::Float64
    mean_tau_slide::Float64
    cost_matrix::Matrix{Float64}
    gamma_matrix::Matrix{Float64}
    edges::Vector{LineageEdge}
    disappearing_ids::Vector{String}
    appearing_ids::Vector{String}
    src_events::Dict{String, String}
    dst_events::Dict{String, String}
end

# =============================================================================
# Step 1: HDF5 Schema Parsing, Organ Filtering & Instance Extraction
# =============================================================================

function _decode_h5_json(grp, name::String)
    !haskey(grp, name) && return nothing
    raw = read(grp, name)
    txt = raw isa AbstractVector{UInt8} ? String(raw) : string(raw)
    txt = strip(replace(txt, '\0' => ' '))
    isempty(txt) && return nothing
    return JSON.parse(txt)
end

function _write_h5_json(grp, name::String, payload; indent::Int = 2)
    json_str = indent > 0 ? JSON.json(payload, indent) : JSON.json(payload)
    if haskey(grp, name)
        delete_object(grp, name)
    end
    grp[name] = json_str
end

function _extract_tp_suffix(name::AbstractString, default::Int = 0)::Int
    clean = replace(String(name), r"(\.nii\.gz|\.nii|\.tfm|_expert)+$" => "")
    m = match(r"_(\d+)$", clean)
    return m === nothing ? default : parse(Int, m.captures[1])
end

function _strip_lesion_node_name(ds_name::AbstractString)::String
    s = String(ds_name)
    endswith(s, "_expert") && (s = s[1:end-length("_expert")])
    endswith(s, ".nii.gz") && (s = s[1:end-length(".nii.gz")])
    endswith(s, ".nii") && (s = s[1:end-length(".nii")])
    return s
end

"""
    is_physiological_organ_name(name) -> Bool

Identify physiological uptake / excretion organs (parotid, submandibular gland,
lacrimal gland, urinary bladder) while preserving gallbladder, seminal vesicles,
and neck lymph node stations.
"""
function is_physiological_organ_name(name::AbstractString)::Bool
    lname = strip(lowercase(String(name)))
    (isempty(lname) || occursin("_class_", lname)) && return false
    (occursin("level_", lname) || occursin("station", lname) || occursin("lymph", lname)) && return false
    occursin("parotid", lname) && return true
    (occursin("submandibular_gland", lname) || (occursin("mandibul", lname) && occursin("gland", lname))) && return true
    occursin("lacrimal", lname) && return true
    (occursin("urinary_bladder", lname) || lname == "nvseg_bladder") && return true
    (occursin("bladder", lname) && !occursin("gall", lname) && !occursin("seminal", lname)) && return true
    return false
end

function get_physiological_exclusion_ids(anatomy_labels::Dict{Int, String}; is_mri_prostate::Bool = false)::Set{Int}
    is_mri_prostate && return Set{Int}()
    return Set{Int}(k for (k, v) in anatomy_labels if is_physiological_organ_name(v))
end

function is_lung_sliding_organ_name(name::AbstractString)::Bool
    lname = strip(lowercase(String(name)))
    !occursin("lung", lname) && return false
    for bad in ("trache", "bronch", "airway", "vessel", "station", "lymph", "hilum")
        occursin(bad, lname) && return false
    end
    return true
end

function is_liver_sliding_organ_name(name::AbstractString)::Bool
    lname = strip(lowercase(String(name)))
    !occursin("liver", lname) && return false
    for bad in ("vessel", "gall", "portal", "vein", "artery", "ligament", "station", "lymph")
        occursin(bad, lname) && return false
    end
    return true
end

function canonical_organ_category(organ_name::AbstractString)::String
    lname = strip(lowercase(String(organ_name)))
    (isempty(lname) || lname in ("unknown", "?", "background", "none")) && return "unknown"
    prostate_terms = ("prostate", "peripheral_zone", "peripheral zone", "transition_zone",
                      "transition zone", "central_zone", "central zone", "fibromuscular",
                      "periurethral", "seminal_vesicle", "seminal vesicle")
    any(t -> occursin(t, lname), prostate_terms) && return "prostate"

    bone_terms = ("vertebra", "rib_", "nvseg_left_rib", "nvseg_right_rib", "sacrum",
                  "hip_", "pelvis", "innominate", "femur", "humerus", "scapula",
                  "clavicle", "sternum", "skull", "mandible", "disc", "bone")
    any(t -> occursin(t, lname), bone_terms) && return "bone"

    is_lung_sliding_organ_name(lname) && return "lung"
    is_liver_sliding_organ_name(lname) && return "liver"

    ln_terms = ("obturator", "iliac", "inguinal", "axillar", "pararectal", "mesenteric",
                "paraaortic", "jugular", "neck_level", "thoracic_station", "retroperitoneal", "mediastin")
    any(t -> occursin(t, lname), ln_terms) && return "lymph_vascular"
    return "soft_tissue"
end

function filter_physiological_lesions(
    mask::AbstractArray{<:Integer, N},
    anatomy_mask::Union{Nothing, AbstractArray{<:Integer, N}},
    excl_ids::Set{Int};
    overlap_threshold::Float64 = 0.15,
) where {N}
    out = Array{Int32, N}(mask)
    if anatomy_mask === nothing || isempty(excl_ids) || size(out) != size(anatomy_mask)
        return out, Int[]
    end

    excl_totals = Dict{Int, Int}()
    has_any_excl = false
    @inbounds for i in eachindex(anatomy_mask)
        aid = Int(anatomy_mask[i])
        if aid in excl_ids
            has_any_excl = true
            excl_totals[aid] = get(excl_totals, aid, 0) + 1
        end
    end
    !has_any_excl && return out, Int[]

    # Accumulate per-lid stats in a single pass
    lid_vox = Dict{Int, Int}()
    lid_excl = Dict{Int, Int}()
    lid_sum = Dict{Int, MVector{N, Float64}}()
    lid_aid_counts = Dict{Int, Dict{Int, Int}}()
    ci = CartesianIndices(out)
    @inbounds for i in eachindex(out)
        lid = Int(out[i])
        lid <= 0 && continue
        lid_vox[lid] = get(lid_vox, lid, 0) + 1
        svec = get!(lid_sum, lid) do
            zeros(MVector{N, Float64})
        end
        c = ci[i]
        for d in 1:N
            svec[d] += c[d]
        end
        aid = Int(anatomy_mask[i])
        if aid in excl_ids
            lid_excl[lid] = get(lid_excl, lid, 0) + 1
            ad = get!(lid_aid_counts, lid) do
                Dict{Int, Int}()
            end
            ad[aid] = get(ad, aid, 0) + 1
        end
    end

    removed_set = Set{Int}()
    zero_ov_set = Set{Int}()
    dims = size(out)
    for lid in sort!(collect(keys(lid_vox)))
        nv = lid_vox[lid]
        n_ex = get(lid_excl, lid, 0)
        svec = lid_sum[lid]
        # Match Python round(mean(0-based)) + 1
        c_idx = ntuple(d -> clamp(round(Int, (svec[d] / nv) - 1.0) + 1, 1, dims[d]), N)
        centroid_in_excl = Int(anatomy_mask[c_idx...]) in excl_ids
        frac = n_ex / Float64(nv)

        small_gland_engulfed = false
        if n_ex >= 5 && haskey(lid_aid_counts, lid)
            for (aid, ov_cnt) in lid_aid_counts[lid]
                tot = get(excl_totals, aid, 0)
                if 0 < tot < 500 && (ov_cnt / Float64(tot)) >= 0.20
                    small_gland_engulfed = true
                    break
                end
            end
        end

        if centroid_in_excl || frac > overlap_threshold || small_gland_engulfed
            push!(removed_set, lid)
        elseif n_ex > 0
            push!(zero_ov_set, lid)
        end
    end

    if !isempty(removed_set) || !isempty(zero_ov_set)
        @inbounds for i in eachindex(out)
            lid = Int(out[i])
            if lid in removed_set
                out[i] = Int32(0)
            elseif lid in zero_ov_set && (Int(anatomy_mask[i]) in excl_ids)
                out[i] = Int32(0)
            end
        end
    end

    return out, sort!(collect(removed_set))
end

function compute_lesion_mass(volume_mm3::Real; mass_mode::String = "surface")::Float64
    vol_cm3 = max(Float64(volume_mm3) / 1000.0, 1e-6)
    return mass_mode == "cm3" ? vol_cm3 : vol_cm3 ^ (2.0 / 3.0)
end

"""Fast N-dimensional (8-connected in 2D / 26-connected in 3D) connected components on a tight mask."""
function _connected_components_nd(sub::AbstractArray{Bool, N}) where {N}
    dims = size(sub)
    visited = falses(dims)
    components = Tuple{Int, Vector{Int}, Array{Bool, N}}[]

    # Generate all 3^N - 1 non-zero offsets
    offsets = CartesianIndex{N}[]
    for c in CartesianIndices(ntuple(_ -> -1:1, N))
        all(iszero, Tuple(c)) && continue
        push!(offsets, c)
    end

    queue = CartesianIndex{N}[]
    for idx in CartesianIndices(sub)
        if sub[idx] && !visited[idx]
            visited[idx] = true
            empty!(queue)
            push!(queue, idx)
            head = 1
            bmin = MVector{N, Int}(Tuple(idx))
            bmax = MVector{N, Int}(Tuple(idx))
            while head <= length(queue)
                cur = queue[head]
                head += 1
                tcur = Tuple(cur)
                for d in 1:N
                    tcur[d] < bmin[d] && (bmin[d] = tcur[d])
                    tcur[d] > bmax[d] && (bmax[d] = tcur[d])
                end
                for off in offsets
                    nb = cur + off
                    tnb = Tuple(nb)
                    inb = true
                    for d in 1:N
                        if tnb[d] < 1 || tnb[d] > dims[d]
                            inb = false
                            break
                        end
                    end
                    if inb && sub[nb] && !visited[nb]
                        visited[nb] = true
                        push!(queue, nb)
                    end
                end
            end
            nv = length(queue)
            loc_dims = ntuple(d -> bmax[d] - bmin[d] + 1, N)
            loc = falses(loc_dims)
            for p in queue
                tp = Tuple(p)
                loc[ntuple(d -> tp[d] - bmin[d] + 1, N)...] = true
            end
            push!(components, (nv, collect(bmin), loc))
        end
    end
    return components
end

function extract_lesion_instances(
    mask::AbstractArray{<:Integer, N},
    spacing_mm::NTuple{N, Float64};
    origin_mm::NTuple{N, Float64} = ntuple(_ -> 0.0, N),
    study_idx::Int = 0,
    tp::Int = 0,
    modality::String = "PET",
    lesion_node_name::String = "PET_Lesions_0",
    instance_level::String = "component",
    mass_mode::String = "surface",
    min_voxels::Int = 1,
    functional_vol::Union{Nothing, AbstractArray{<:Real, N}} = nothing,
    anatomy_mask::Union{Nothing, AbstractArray{<:Integer, N}} = nothing,
    anatomy_labels::Dict{Int, String} = Dict{Int, String}(),
    segment_names::Dict{Int, String} = Dict{Int, String}(),
    store_local_mask::Bool = true,
)::Vector{LesionInstance} where {N}
    dims = size(mask)
    vox_vol_mm3 = prod(spacing_mm)

    # Single-pass bbox & voxel count accumulation per positive label
    bboxes_min = Dict{Int, MVector{N, Int}}()
    bboxes_max = Dict{Int, MVector{N, Int}}()
    counts = Dict{Int, Int}()

    @inbounds for idx in CartesianIndices(mask)
        lid = Int(mask[idx])
        lid <= 0 && continue
        t = Tuple(idx)
        if !haskey(counts, lid)
            counts[lid] = 1
            bboxes_min[lid] = MVector{N, Int}(t)
            bboxes_max[lid] = MVector{N, Int}(t)
        else
            counts[lid] += 1
            bmn = bboxes_min[lid]
            bmx = bboxes_max[lid]
            for d in 1:N
                t[d] < bmn[d] && (bmn[d] = t[d])
                t[d] > bmx[d] && (bmx[d] = t[d])
            end
        end
    end

    isempty(counts) && return LesionInstance[]
    instances = LesionInstance[]

    for lid in sort!(collect(keys(counts)))
        counts[lid] < min_voxels && continue
        bmn = bboxes_min[lid]
        bmx = bboxes_max[lid]
        ranges = ntuple(d -> bmn[d]:bmx[d], N)
        sub_mask = (mask[ranges...] .== lid)

        comp_specs = Tuple{Int, Vector{Int}, Array{Bool, N}}[]
        if instance_level == "component"
            raw_comps = _connected_components_nd(sub_mask)
            for (nv, loc_off, loc_bin) in raw_comps
                nv < min_voxels && continue
                g_start = [bmn[d] + loc_off[d] - 1 for d in 1:N]
                push!(comp_specs, (nv, g_start, loc_bin))
            end
            # Sort identically to Python: (-nv, (z0, y0, x0)) -> in Julia reverse(g_start) for ZYX
            sort!(comp_specs; by = c -> (-c[1], reverse(Tuple(c[2]))))
        else
            push!(comp_specs, (counts[lid], collect(bmn), Array{Bool, N}(sub_mask)))
        end

        isempty(comp_specs) && continue
        base_disp = get(segment_names, lid, "unknown_$(lid)_$(modality)_$(tp)")

        for (cc_idx, (nv, g_start, loc_bin)) in enumerate(comp_specs)
            loc_dims = size(loc_bin)
            sum_vox0 = zeros(Float64, N)
            anat_cnts = Dict{Int, Int}()
            has_func = functional_vol !== nothing && size(functional_vol) == dims
            has_anat = anatomy_mask !== nothing && size(anatomy_mask) == dims
            suv_max = -Inf
            suv_sum = 0.0

            g_ranges = ntuple(d -> g_start[d]:(g_start[d] + loc_dims[d] - 1), N)
            f_sub = has_func ? @view(functional_vol[g_ranges...]) : nothing
            a_sub = has_anat ? @view(anatomy_mask[g_ranges...]) : nothing

            @inbounds for ci in CartesianIndices(loc_bin)
                !loc_bin[ci] && continue
                t = Tuple(ci)
                for d in 1:N
                    # 0-based global voxel index
                    sum_vox0[d] += Float64(g_start[d] + t[d] - 2)
                end
                if has_func
                    fv = Float64(f_sub[ci])
                    suv_sum += fv
                    fv > suv_max && (suv_max = fv)
                end
                if has_anat
                    aid = Int(a_sub[ci])
                    if aid > 0
                        anat_cnts[aid] = get(anat_cnts, aid, 0) + 1
                    end
                end
            end

            cent_vox0 = sum_vox0 ./ Float64(nv)
            cent_mm = [origin_mm[d] + cent_vox0[d] * spacing_mm[d] for d in 1:N]
            vol_mm3 = Float64(nv) * vox_vol_mm3
            radius_mm = N == 3 ? ((3.0 * vol_mm3) / (4.0 * pi))^(1.0 / 3.0) : sqrt(vol_mm3 / pi)
            mass = compute_lesion_mass(vol_mm3; mass_mode = mass_mode)

            primary_organ = "unknown"
            if !isempty(anat_cnts)
                best_aid = argmax(anat_cnts)
                primary_organ = get(anatomy_labels, best_aid, "unknown")
            end
            organ_cat = canonical_organ_category(primary_organ)
            if organ_cat == "unknown" && !isempty(base_disp)
                organ_cat = canonical_organ_category(base_disp)
            end

            s_max = has_func && isfinite(suv_max) ? suv_max : 0.0
            s_mean = has_func ? (suv_sum / Float64(nv)) : 0.0

            bbox_vec = Int[]
            for d in 1:N
                push!(bbox_vec, g_start[d])
                push!(bbox_vec, g_start[d] + loc_dims[d] - 1)
            end

            inst_id = instance_level == "component" ?
                "s$(study_idx)_tp$(tp)_$(modality)_seg$(lid)_cc$(cc_idx)" :
                "s$(study_idx)_tp$(tp)_$(modality)_seg$(lid)"
            disp = length(comp_specs) == 1 ? base_disp : "$(base_disp) [CC$(cc_idx)]"

            push!(instances, LesionInstance(
                inst_id, study_idx, tp, modality, lesion_node_name,
                lid, cc_idx, disp, nv, vol_mm3, radius_mm, mass,
                cent_mm, cent_vox0, bbox_vec, primary_organ, organ_cat,
                s_max, s_mean, store_local_mask ? loc_bin : nothing,
            ))
        end
    end

    return instances
end

function _read_attr_vec3(attrs_dict, key::String)
    !haskey(attrs_dict, key) && return nothing
    v = attrs_dict[key]
    arr = Float64[Float64(x) for x in v]
    length(arr) >= 3 && return (arr[1], arr[2], arr[3])
    return nothing
end

function _resolve_spacing_and_origin_xyz(grp, primary_ds_names::Vector{Union{Nothing, String}}, fallback_grp)
    sp_xyz = nothing
    orig_xyz = nothing

    cands = Tuple{Any, Union{Nothing, String}}[(grp, dn) for dn in primary_ds_names if dn !== nothing]
    for dn in sort!(collect(keys(grp)))
        push!(cands, (grp, dn))
    end
    push!(cands, (grp, nothing))
    if fallback_grp !== nothing
        for dn in sort!(collect(keys(fallback_grp)))
            push!(cands, (fallback_grp, dn))
        end
        push!(cands, (fallback_grp, nothing))
    end

    for (g, dn) in cands
        obj = (dn !== nothing && haskey(g, dn)) ? g[dn] : g
        at = HDF5.attrs(obj)
        if sp_xyz === nothing && haskey(at, "spacing")
            t = _read_attr_vec3(at, "spacing")
            if t !== nothing && all(x -> x > 0.0, t)
                sp_xyz = t
            end
        end
        if orig_xyz === nothing && haskey(at, "origin")
            t = _read_attr_vec3(at, "origin")
            if t !== nothing && all(isfinite, t)
                orig_xyz = t
            end
        end
        sp_xyz !== nothing && orig_xyz !== nothing && break
    end

    sp_xyz === nothing && (sp_xyz = (1.0, 1.0, 1.0))
    orig_xyz === nothing && (orig_xyz = (0.0, 0.0, 0.0))
    return sp_xyz, orig_xyz
end

function _resolve_dataset_name(grp, candidates::Vector{String}; prefer_expert::Bool = false)::Union{Nothing, String}
    ds_keys = Set(keys(grp))
    for base in candidates
        isempty(base) && continue
        variants = endswith(base, ".nii.gz") ?
            String[base, base[1:end-length(".nii.gz")]] :
            String["$(base).nii.gz", base]
        for v in variants
            if prefer_expert && ("$(v)_expert" in ds_keys)
                return "$(v)_expert"
            end
            (v in ds_keys) && return v
        end
    end
    return nothing
end

function _parse_int_dict(raw)::Dict{Int, String}
    out = Dict{Int, String}()
    !(raw isa AbstractDict) && return out
    for (k, v) in raw
        sk = string(k)
        pk = tryparse(Int, sk)
        pk !== nothing && (out[pk] = string(v))
    end
    return out
end

"""
    load_hdf5_studies(h5_path; config=UOTTrackingConfig(), load_volumes=true) -> Vector{StudyVolumeData}

Parse `_meta_/scene_hierarchy.json`, shifted `anatomy_labels_tp_<study_idx>.json`, MRI
`prostate_anatomy_labels.json`, `segment_names.json`, and study groups (`BASELINE` + `TFM_*`).
Volumes are returned in Julia HDF5 native `(X, Y, Z)` axis order aligned with `spacing_mm=(dx, dy, dz)`.
"""
function load_hdf5_studies(
    h5_path::String;
    config::UOTTrackingConfig = UOTTrackingConfig(),
    load_volumes::Bool = true,
)::Vector{StudyVolumeData}
    !isfile(h5_path) && throw(ArgumentError("HDF5 file not found: $h5_path"))
    studies = StudyVolumeData[]

    HDF5.h5open(h5_path, "r") do f
        meta = haskey(f, "_meta_") ? f["_meta_"] : nothing
        scene_hierarchy = meta !== nothing ? _decode_h5_json(meta, "scene_hierarchy.json") : nothing
        max_anat_raw = meta !== nothing ? _decode_h5_json(meta, "max_anatomy_labels.json") : nothing
        prostate_anat_raw = meta !== nothing ? _decode_h5_json(meta, "prostate_anatomy_labels.json") : nothing
        seg_names_all = something(meta !== nothing ? _decode_h5_json(meta, "segment_names.json") : nothing, Dict{String, Any}())

        max_anat_dict = _parse_int_dict(max_anat_raw)
        prostate_anat_dict = _parse_int_dict(prostate_anat_raw)

        raw_specs = Dict{String, Any}[]
        baseline_children = Any[]
        tfm_nodes = Any[]
        if scene_hierarchy isa AbstractVector
            for node in scene_hierarchy
                !(node isa AbstractDict) && continue
                if get(node, "type", "") == "vtkMRMLLinearTransformNode"
                    push!(tfm_nodes, node)
                else
                    push!(baseline_children, node)
                end
            end
        end

        if haskey(f, "BASELINE")
            push!(raw_specs, Dict{String, Any}(
                "study_idx" => 0,
                "group_name" => "BASELINE",
                "tp" => 0,
                "node_modality" => nothing,
                "children" => baseline_children,
            ))
        end

        seen_groups = Set(["BASELINE"])
        for (idx_offset, tnode) in enumerate(tfm_nodes)
            tname = string(get(tnode, "name", ""))
            g_cand1 = endswith(tname, ".tfm") ? "TFM_$(tname)" : "TFM_$(tname).tfm"
            gname = haskey(f, tname) ? tname : (haskey(f, g_cand1) ? g_cand1 : nothing)
            gname === nothing && continue
            push!(seen_groups, gname)
            push!(raw_specs, Dict{String, Any}(
                "study_idx" => idx_offset,
                "group_name" => gname,
                "tp" => _extract_tp_suffix(tname, idx_offset),
                "node_modality" => get(tnode, "modality", nothing),
                "children" => something(get(tnode, "children", nothing), Any[]),
            ))
        end

        next_idx = isempty(raw_specs) ? 0 : (maximum(s["study_idx"] for s in raw_specs) + 1)
        for k in sort!(collect(keys(f)))
            if startswith(k, "TFM_") && !(k in seen_groups) && (f[k] isa HDF5.Group)
                push!(raw_specs, Dict{String, Any}(
                    "study_idx" => next_idx,
                    "group_name" => k,
                    "tp" => _extract_tp_suffix(k, next_idx),
                    "node_modality" => nothing,
                    "children" => Any[],
                ))
                next_idx += 1
            end
        end

        baseline_grp = haskey(f, "BASELINE") ? f["BASELINE"] : nothing

        for spec in raw_specs
            s_idx = Int(spec["study_idx"])
            gname = string(spec["group_name"])
            tp = Int(spec["tp"])
            grp = f[gname]
            ds_keys = sort!(collect(keys(grp)))
            children = spec["children"]

            sh_lesion_cands = String[]
            sh_segments_list = String[]
            sh_struct_cands = String[]
            sh_func_cands = String[]
            child_mods = String[]

            for ch in children
                !(ch isa AbstractDict) && continue
                cname = string(get(ch, "name", ""))
                ctype = string(get(ch, "type", ""))
                cmod = uppercase(string(something(get(ch, "modality", ""), "")))
                !isempty(cmod) && push!(child_mods, cmod)
                if ctype == "vtkMRMLSegmentationNode"
                    clow = lowercase(cname)
                    if occursin("lesion", clow) && !occursin("anatomy", clow) && !occursin("skelly", clow)
                        push!(sh_lesion_cands, cname)
                        segs = get(ch, "segments", nothing)
                        if segs isa AbstractVector
                            sh_segments_list = [string(x) for x in segs]
                        end
                    end
                elseif ctype == "vtkMRMLScalarVolumeNode"
                    if occursin("Fixed_CT", cname) || occursin("SPECT_CT", cname)
                        push!(sh_struct_cands, cname)
                    elseif occursin("SUV_PET", cname) || occursin("SPECT_NM", cname)
                        push!(sh_func_cands, cname)
                    end
                end
            end

            node_mod = uppercase(string(something(get(spec, "node_modality", ""), "")))
            is_spect = occursin("SPECT", uppercase(gname)) || any(k -> occursin("SPECT", uppercase(k)), ds_keys)
            if is_spect
                family = "SPECT_CT"
                modality = "SPECT"
            elseif (node_mod in MRI_MODALITIES) || (!isempty(child_mods) && (child_mods[1] in MRI_MODALITIES))
                family = "MRI"
                modality = (node_mod in MRI_MODALITIES) ? node_mod : child_mods[1]
            else
                family = "PET_CT"
                has_pet = any(k -> occursin("SUV_PET", k) || occursin("PET", k), ds_keys) || ("PET" in child_mods)
                modality = has_pet ? "PET" : (!isempty(node_mod) ? node_mod : "CT")
            end

            struct_cands = vcat(sh_struct_cands,
                                String["SPECT_CT_Volume_$(tp).nii.gz", "Fixed_CT_Volume_$(tp).nii.gz"],
                                [k for k in ds_keys if startswith(k, "Fixed_CT_Volume_") || startswith(k, "SPECT_CT_Volume_")])
            structural_ds = _resolve_dataset_name(grp, struct_cands)

            func_cands = vcat(sh_func_cands,
                              String["SPECT_NM_Vendor_Volume_$(tp).nii.gz", "SUV_PET_Image_$(tp).nii.gz"],
                              [k for k in ds_keys if startswith(k, "SUV_PET_Image_") || startswith(k, "SPECT_NM_")])
            functional_ds = _resolve_dataset_name(grp, func_cands)

            lesion_cands = vcat(sh_lesion_cands,
                                String[is_spect ? "SPECT_Lesions_$(tp).nii.gz" : "PET_Lesions_$(tp).nii.gz",
                                       "PET_Lesions_$(tp).nii.gz", "SPECT_Lesions_$(tp).nii.gz"],
                                [k for k in ds_keys if occursin("Lesions", k) && !endswith(k, "_expert")])
            lesion_ds = _resolve_dataset_name(grp, lesion_cands; prefer_expert = config.prefer_expert)

            lesion_node = if !isempty(sh_lesion_cands)
                _strip_lesion_node_name(sh_lesion_cands[1])
            elseif lesion_ds !== nothing
                _strip_lesion_node_name(lesion_ds)
            else
                is_spect ? "SPECT_Lesions_$(tp)" : "PET_Lesions_$(tp)"
            end

            anatomy_ds = _resolve_dataset_name(grp, String["max_anatomy.nii.gz", "max_anatomy"]; prefer_expert = config.prefer_expert)

            sp_xyz, orig_xyz = _resolve_spacing_and_origin_xyz(
                grp, Union{Nothing, String}[lesion_ds, structural_ds, functional_ds, anatomy_ds], baseline_grp
            )

            ref_ds = something(structural_ds, something(lesion_ds, something(functional_ds, anatomy_ds, Some(nothing))))
            ref_ds === nothing && continue
            sz = size(grp[ref_ds])
            shape_xyz = (Int(sz[1]), Int(sz[2]), Int(sz[3]))

            # Organ label dictionary: never apply CT max_anatomy_labels to MRI!
            tp_lbl_raw = meta !== nothing ? _decode_h5_json(meta, "anatomy_labels_tp_$(s_idx).json") : nothing
            anat_labels = Dict{Int, String}()
            if family == "MRI"
                if !isempty(prostate_anat_dict)
                    anat_labels = copy(prostate_anat_dict)
                elseif tp_lbl_raw isa AbstractDict && length(tp_lbl_raw) <= 16
                    anat_labels = _parse_int_dict(tp_lbl_raw)
                end
            else
                if tp_lbl_raw isa AbstractDict && !isempty(tp_lbl_raw)
                    anat_labels = _parse_int_dict(tp_lbl_raw)
                elseif !isempty(max_anat_dict)
                    anat_labels = copy(max_anat_dict)
                end
            end

            seg_map = Dict{Int, String}()
            node_tp_key = string(_extract_tp_suffix(lesion_node, tp))
            for sk in (node_tp_key, string(s_idx), string(tp))
                if seg_names_all isa AbstractDict && haskey(seg_names_all, sk) && seg_names_all[sk] isa AbstractDict
                    seg_map = _parse_int_dict(seg_names_all[sk])
                    !isempty(seg_map) && break
                end
            end
            if isempty(seg_map) && !isempty(sh_segments_list)
                for (i1, snm) in enumerate(sh_segments_list)
                    seg_map[i1] = snm
                end
            end

            s_data = StudyVolumeData(
                s_idx, tp, gname, family, modality,
                structural_ds, functional_ds, lesion_ds, lesion_node, anatomy_ds,
                shape_xyz, sp_xyz, orig_xyz,
                anat_labels, seg_map, Int[], LesionInstance[],
                nothing, nothing, nothing, nothing,
            )

            if load_volumes
                if structural_ds !== nothing && haskey(grp, structural_ds)
                    s_data.structural_vol = Array{Float32, 3}(read(grp, structural_ds))
                end
                if functional_ds !== nothing && haskey(grp, functional_ds)
                    s_data.functional_vol = Array{Float32, 3}(read(grp, functional_ds))
                end
                if anatomy_ds !== nothing && haskey(grp, anatomy_ds)
                    s_data.anatomy_mask = Array{Int32, 3}(read(grp, anatomy_ds))
                end
                if lesion_ds !== nothing && haskey(grp, lesion_ds)
                    raw_mask = Array{Int32, 3}(read(grp, lesion_ds))
                    if config.filter_physiological && family != "MRI" && s_data.anatomy_mask !== nothing
                        excl_ids = get_physiological_exclusion_ids(anat_labels; is_mri_prostate = false)
                        clean_mask, rem_lids = filter_physiological_lesions(
                            raw_mask, s_data.anatomy_mask, excl_ids;
                            overlap_threshold = config.physio_overlap_threshold,
                        )
                        s_data.excluded_physiological_lids = rem_lids
                    else
                        clean_mask = copy(raw_mask)
                    end
                    s_data.lesion_mask = clean_mask
                    fvol = family != "MRI" ? s_data.functional_vol : s_data.structural_vol
                    s_data.instances = extract_lesion_instances(
                        clean_mask, sp_xyz;
                        origin_mm = orig_xyz,
                        study_idx = s_idx,
                        tp = tp,
                        modality = modality,
                        lesion_node_name = lesion_node,
                        instance_level = config.instance_level,
                        mass_mode = config.mass_mode,
                        min_voxels = config.min_voxels,
                        functional_vol = fvol,
                        anatomy_mask = s_data.anatomy_mask,
                        anatomy_labels = anat_labels,
                        segment_names = seg_map,
                        store_local_mask = true,
                    )
                end
            end

            push!(studies, s_data)
        end
    end

    return studies
end

# =============================================================================
# Step 2: 3D MIND-SSC & Inverse-Consistent SVF Registration (CUDA/KA + CPU)
# =============================================================================

function _should_use_cuda(device_spec::String)::Bool
    spec = lowercase(strip(device_spec))
    spec == "cpu" && return false
    return CUDA.functional()
end

function _robust_normalize_3d(vol::AbstractArray{<:Real, 3}; is_ct::Bool = false)
    v = Float32.(vol)
    if is_ct && minimum(v) < -500.0f0
        valid = isfinite.(v) .& (v .> -950.0f0)
        normed = clamp.((v .+ 300.0f0) ./ 800.0f0, 0.0f0, 1.0f0)
        return normed, BitArray(valid)
    end
    valid = isfinite.(v) .& (abs.(v) .> 1.0f-6)
    n_val = count(valid)
    if n_val < 64
        vmin, vmax = extrema(v)
        if vmax - vmin < 1.0f-6
            return zeros(Float32, size(v)), trues(size(v))
        end
        return Float32.((v .- vmin) ./ (vmax - vmin)), trues(size(v))
    end
    fg = v[valid]
    p1 = Float32(quantile(fg, 0.01))
    p99 = Float32(quantile(fg, 0.995))
    if p99 - p1 < 1.0f-6
        p1, p99 = extrema(fg)
    end
    denom = max(p99 - p1, 1.0f-6)
    normed = clamp.((v .- p1) ./ denom, 0.0f0, 1.0f0)
    normed[.!valid] .= 0.0f0
    return normed, BitArray(valid)
end

@inline function _get_clamped(arr, ix::Int, iy::Int, iz::Int, sx::Int, sy::Int, sz::Int)
    cx = ix < 1 ? 1 : (ix > sx ? sx : ix)
    cy = iy < 1 ? 1 : (iy > sy ? sy : iy)
    cz = iz < 1 ? 1 : (iz > sz ? sz : iz)
    return @inbounds Float32(arr[cx, cy, cz])
end

@kernel function _mind_pair_sq_kernel!(sq_out, @Const(vol), d::Int32, sx::Int32, sy::Int32, sz::Int32)
    ix, iy, iz, c = @index(Global, NTuple)
    # Pair shifts matching Python (+z/+y/-y/+x/-x pairs symmetric across 6 channels)
    # Channels 1..4: (+1,0,0) vs (0,+-1,0)/(0,0,+-1); Channels 5..6: (0,+1,0) vs (0,0,+-1)
    x1 = Int(ix); y1 = Int(iy); z1 = Int(iz)
    x2 = Int(ix); y2 = Int(iy); z2 = Int(iz)
    dd = Int(d)
    if c == 1
        z1 += dd; y2 += dd
    elseif c == 2
        z1 += dd; y2 -= dd
    elseif c == 3
        z1 += dd; x2 += dd
    elseif c == 4
        z1 += dd; x2 -= dd
    elseif c == 5
        y1 += dd; x2 += dd
    else
        y1 += dd; x2 -= dd
    end
    v1 = _get_clamped(vol, x1, y1, z1, Int(sx), Int(sy), Int(sz))
    v2 = _get_clamped(vol, x2, y2, z2, Int(sx), Int(sy), Int(sz))
    diff = v1 - v2
    @inbounds sq_out[ix, iy, iz, c] = diff * diff
end

@kernel function _box_smooth_4d_kernel!(out, @Const(inp), r::Int32, sx::Int32, sy::Int32, sz::Int32, eps::Float32)
    ix, iy, iz = @index(Global, NTuple)
    rr = Int(r)
    isx = Int(sx); isy = Int(sy); isz = Int(sz)
    inv_n = 1.0f0 / Float32((2 * rr + 1)^3)
    m1 = 0.0f0; m2 = 0.0f0; m3 = 0.0f0; m4 = 0.0f0; m5 = 0.0f0; m6 = 0.0f0
    for kz in -rr:rr, ky in -rr:rr, kx in -rr:rr
        cx = clamp(Int(ix) + kx, 1, isx)
        cy = clamp(Int(iy) + ky, 1, isy)
        cz = clamp(Int(iz) + kz, 1, isz)
        @inbounds begin
            m1 += inp[cx, cy, cz, 1]
            m2 += inp[cx, cy, cz, 2]
            m3 += inp[cx, cy, cz, 3]
            m4 += inp[cx, cy, cz, 4]
            m5 += inp[cx, cy, cz, 5]
            m6 += inp[cx, cy, cz, 6]
        end
    end
    m1 *= inv_n; m2 *= inv_n; m3 *= inv_n; m4 *= inv_n; m5 *= inv_n; m6 *= inv_n
    mn = min(min(m1, m2), min(min(m3, m4), min(m5, m6)))
    var_v = max((m1 + m2 + m3 + m4 + m5 + m6) / 6.0f0, eps)
    inv_v = 1.0f0 / var_v
    e1 = exp(-min((m1 - mn) * inv_v, 20.0f0))
    e2 = exp(-min((m2 - mn) * inv_v, 20.0f0))
    e3 = exp(-min((m3 - mn) * inv_v, 20.0f0))
    e4 = exp(-min((m4 - mn) * inv_v, 20.0f0))
    e5 = exp(-min((m5 - mn) * inv_v, 20.0f0))
    e6 = exp(-min((m6 - mn) * inv_v, 20.0f0))
    nrm = max(sqrt(e1*e1 + e2*e2 + e3*e3 + e4*e4 + e5*e5 + e6*e6), 1.0f-6)
    inv_nrm = 1.0f0 / nrm
    @inbounds begin
        out[ix, iy, iz, 1] = e1 * inv_nrm
        out[ix, iy, iz, 2] = e2 * inv_nrm
        out[ix, iy, iz, 3] = e3 * inv_nrm
        out[ix, iy, iz, 4] = e4 * inv_nrm
        out[ix, iy, iz, 5] = e5 * inv_nrm
        out[ix, iy, iz, 6] = e6 * inv_nrm
    end
end

"""
    compute_mind_ssc(vol::AbstractArray{<:Real, 3}; radius=1, dilation=2, eps=1f-5, use_gpu=CUDA.functional())

Compute 6-channel 3D MIND-SSC descriptors of shape `(nx, ny, nz, 6)` on CPU or CUDA
using `KernelAbstractions`.
"""
function compute_mind_ssc(
    vol::AbstractArray{<:Real, 3};
    radius::Int = 1,
    dilation::Int = 2,
    eps::Float32 = 1.0f-5,
    use_gpu::Bool = CUDA.functional(),
)
    sx, sy, sz = size(vol)
    d = Int32(max(1, dilation))
    r = Int32(max(0, radius))
    dev_vol = (use_gpu && !(vol isa CuArray)) ? CuArray(Float32.(vol)) : Float32.(vol)
    backend = KernelAbstractions.get_backend(dev_vol)
    sq = similar(dev_vol, Float32, sx, sy, sz, 6)
    mind = similar(dev_vol, Float32, sx, sy, sz, 6)

    k1 = _mind_pair_sq_kernel!(backend)
    k1(sq, dev_vol, d, Int32(sx), Int32(sy), Int32(sz); ndrange = (sx, sy, sz, 6))
    k2 = _box_smooth_4d_kernel!(backend)
    k2(mind, sq, r, Int32(sx), Int32(sy), Int32(sz), eps; ndrange = (sx, sy, sz))
    KernelAbstractions.synchronize(backend)
    return (vol isa CuArray) ? mind : Array(mind)
end

@kernel function _resample_trilinear_3d_kernel!(out, @Const(inp), sx_out::Int32, sy_out::Int32, sz_out::Int32, sx_in::Int32, sy_in::Int32, sz_in::Int32)
    ix, iy, iz = @index(Global, NTuple)
    fx = sx_out > 1 ? Float32(ix - 1) * Float32(sx_in - 1) / Float32(sx_out - 1) + 1.0f0 : 1.0f0
    fy = sy_out > 1 ? Float32(iy - 1) * Float32(sy_in - 1) / Float32(sy_out - 1) + 1.0f0 : 1.0f0
    fz = sz_out > 1 ? Float32(iz - 1) * Float32(sz_in - 1) / Float32(sz_out - 1) + 1.0f0 : 1.0f0
    x0 = clamp(floor(Int, fx), 1, Int(sx_in)); x1 = min(x0 + 1, Int(sx_in)); wx = fx - x0
    y0 = clamp(floor(Int, fy), 1, Int(sy_in)); y1 = min(y0 + 1, Int(sy_in)); wy = fy - y0
    z0 = clamp(floor(Int, fz), 1, Int(sz_in)); z1 = min(z0 + 1, Int(sz_in)); wz = fz - z0
    @inbounds begin
        c00 = inp[x0, y0, z0] * (1.0f0 - wx) + inp[x1, y0, z0] * wx
        c10 = inp[x0, y1, z0] * (1.0f0 - wx) + inp[x1, y1, z0] * wx
        c01 = inp[x0, y0, z1] * (1.0f0 - wx) + inp[x1, y0, z1] * wx
        c11 = inp[x0, y1, z1] * (1.0f0 - wx) + inp[x1, y1, z1] * wx
        c0 = c00 * (1.0f0 - wy) + c10 * wy
        c1 = c01 * (1.0f0 - wy) + c11 * wy
        out[ix, iy, iz] = c0 * (1.0f0 - wz) + c1 * wz
    end
end

@kernel function _resample_trilinear_vec3_kernel!(out, @Const(inp), sx_out::Int32, sy_out::Int32, sz_out::Int32, sx_in::Int32, sy_in::Int32, sz_in::Int32)
    c, ix, iy, iz = @index(Global, NTuple)
    fx = sx_out > 1 ? Float32(ix - 1) * Float32(sx_in - 1) / Float32(sx_out - 1) + 1.0f0 : 1.0f0
    fy = sy_out > 1 ? Float32(iy - 1) * Float32(sy_in - 1) / Float32(sy_out - 1) + 1.0f0 : 1.0f0
    fz = sz_out > 1 ? Float32(iz - 1) * Float32(sz_in - 1) / Float32(sz_out - 1) + 1.0f0 : 1.0f0
    x0 = clamp(floor(Int, fx), 1, Int(sx_in)); x1 = min(x0 + 1, Int(sx_in)); wx = fx - x0
    y0 = clamp(floor(Int, fy), 1, Int(sy_in)); y1 = min(y0 + 1, Int(sy_in)); wy = fy - y0
    z0 = clamp(floor(Int, fz), 1, Int(sz_in)); z1 = min(z0 + 1, Int(sz_in)); wz = fz - z0
    @inbounds begin
        c00 = inp[c, x0, y0, z0] * (1.0f0 - wx) + inp[c, x1, y0, z0] * wx
        c10 = inp[c, x0, y1, z0] * (1.0f0 - wx) + inp[c, x1, y1, z0] * wx
        c01 = inp[c, x0, y0, z1] * (1.0f0 - wx) + inp[c, x1, y0, z1] * wx
        c11 = inp[c, x0, y1, z1] * (1.0f0 - wx) + inp[c, x1, y1, z1] * wx
        c0 = c00 * (1.0f0 - wy) + c10 * wy
        c1 = c01 * (1.0f0 - wy) + c11 * wy
        out[c, ix, iy, iz] = c0 * (1.0f0 - wz) + c1 * wz
    end
end

@kernel function _erode_mask_kernel!(out, @Const(inp), sx::Int32, sy::Int32, sz::Int32)
    ix, iy, iz = @index(Global, NTuple)
    mv = 1.0f0
    isx = Int(sx); isy = Int(sy); isz = Int(sz)
    for kz in -1:1, ky in -1:1, kx in -1:1
        cx = clamp(Int(ix) + kx, 1, isx)
        cy = clamp(Int(iy) + ky, 1, isy)
        cz = clamp(Int(iz) + kz, 1, isz)
        @inbounds v = inp[cx, cy, cz]
        v < mv && (mv = v)
    end
    @inbounds out[ix, iy, iz] = mv
end

@kernel function _warp_vec3_kernel!(u_out, @Const(v_in), @Const(u_disp), inv_spx::Float32, inv_spy::Float32, inv_spz::Float32, sx::Int32, sy::Int32, sz::Int32)
    c, ix, iy, iz = @index(Global, NTuple)
    isx = Int(sx); isy = Int(sy); isz = Int(sz)
    @inbounds begin
        fx = Float32(ix) + u_disp[1, ix, iy, iz] * inv_spx
        fy = Float32(iy) + u_disp[2, ix, iy, iz] * inv_spy
        fz = Float32(iz) + u_disp[3, ix, iy, iz] * inv_spz
    end
    x0 = clamp(floor(Int, fx), 1, isx); x1 = min(x0 + 1, isx); wx = clamp(fx - x0, 0.0f0, 1.0f0)
    y0 = clamp(floor(Int, fy), 1, isy); y1 = min(y0 + 1, isy); wy = clamp(fy - y0, 0.0f0, 1.0f0)
    z0 = clamp(floor(Int, fz), 1, isz); z1 = min(z0 + 1, isz); wz = clamp(fz - z0, 0.0f0, 1.0f0)
    @inbounds begin
        c00 = v_in[c, x0, y0, z0] * (1.0f0 - wx) + v_in[c, x1, y0, z0] * wx
        c10 = v_in[c, x0, y1, z0] * (1.0f0 - wx) + v_in[c, x1, y1, z0] * wx
        c01 = v_in[c, x0, y0, z1] * (1.0f0 - wx) + v_in[c, x1, y0, z1] * wx
        c11 = v_in[c, x0, y1, z1] * (1.0f0 - wx) + v_in[c, x1, y1, z1] * wx
        c0 = c00 * (1.0f0 - wy) + c10 * wy
        c1 = c01 * (1.0f0 - wy) + c11 * wy
        u_out[c, ix, iy, iz] = u_disp[c, ix, iy, iz] + (c0 * (1.0f0 - wz) + c1 * wz)
    end
end

@kernel function _mind_svf_update_kernel!(
    v_new, @Const(v_cur), @Const(m0), @Const(m1), @Const(u_fwd), @Const(u_inv), @Const(w_mask),
    inv_spx::Float32, inv_spy::Float32, inv_spz::Float32, lr_step::Float32, reg_alpha::Float32,
    sx::Int32, sy::Int32, sz::Int32
)
    ix, iy, iz = @index(Global, NTuple)
    isx = Int(sx); isy = Int(sy); isz = Int(sz)
    @inbounds wm = w_mask[ix, iy, iz]

    if wm > 1.0f-3
        # Forward force: match m1(x + u_fwd) -> m0(x)
        @inbounds begin
            fx1 = Float32(ix) + u_fwd[1, ix, iy, iz] * inv_spx
            fy1 = Float32(iy) + u_fwd[2, ix, iy, iz] * inv_spy
            fz1 = Float32(iz) + u_fwd[3, ix, iy, iz] * inv_spz
        end
        x0 = clamp(floor(Int, fx1), 1, isx); x1 = min(x0 + 1, isx); wx = clamp(fx1 - x0, 0.0f0, 1.0f0)
        y0 = clamp(floor(Int, fy1), 1, isy); y1 = min(y0 + 1, isy); wy = clamp(fy1 - y0, 0.0f0, 1.0f0)
        z0 = clamp(floor(Int, fz1), 1, isz); z1 = min(z0 + 1, isz); wz = clamp(fz1 - z0, 0.0f0, 1.0f0)

        gx_fwd = 0.0f0; gy_fwd = 0.0f0; gz_fwd = 0.0f0
        xp = min(isx, round(Int, fx1) + 1); xm = max(1, round(Int, fx1) - 1)
        yp = min(isy, round(Int, fy1) + 1); ym = max(1, round(Int, fy1) - 1)
        zp = min(isz, round(Int, fz1) + 1); zm = max(1, round(Int, fz1) - 1)
        xc = clamp(round(Int, fx1), 1, isx); yc = clamp(round(Int, fy1), 1, isy); zc = clamp(round(Int, fz1), 1, isz)

        @inbounds for ch in 1:6
            c00 = m1[x0, y0, z0, ch] * (1.0f0 - wx) + m1[x1, y0, z0, ch] * wx
            c10 = m1[x0, y1, z0, ch] * (1.0f0 - wx) + m1[x1, y1, z0, ch] * wx
            c01 = m1[x0, y0, z1, ch] * (1.0f0 - wx) + m1[x1, y0, z1, ch] * wx
            c11 = m1[x0, y1, z1, ch] * (1.0f0 - wx) + m1[x1, y1, z1, ch] * wx
            val1 = (c00 * (1.0f0 - wy) + c10 * wy) * (1.0f0 - wz) + (c01 * (1.0f0 - wy) + c11 * wy) * wz
            err = m0[ix, iy, iz, ch] - val1
            dm_x = 0.5f0 * inv_spx * (m1[xp, yc, zc, ch] - m1[xm, yc, zc, ch])
            dm_y = 0.5f0 * inv_spy * (m1[xc, yp, zc, ch] - m1[xc, ym, zc, ch])
            dm_z = 0.5f0 * inv_spz * (m1[xc, yc, zp, ch] - m1[xc, yc, zm, ch])
            gx_fwd += err * dm_x
            gy_fwd += err * dm_y
            gz_fwd += err * dm_z
        end

        # Inverse force: match m0(x + u_inv) -> m1(x), negated sign for v
        @inbounds begin
            fx0 = Float32(ix) + u_inv[1, ix, iy, iz] * inv_spx
            fy0 = Float32(iy) + u_inv[2, ix, iy, iz] * inv_spy
            fz0 = Float32(iz) + u_inv[3, ix, iy, iz] * inv_spz
        end
        x0 = clamp(floor(Int, fx0), 1, isx); x1 = min(x0 + 1, isx); wx = clamp(fx0 - x0, 0.0f0, 1.0f0)
        y0 = clamp(floor(Int, fy0), 1, isy); y1 = min(y0 + 1, isy); wy = clamp(fy0 - y0, 0.0f0, 1.0f0)
        z0 = clamp(floor(Int, fz0), 1, isz); z1 = min(z0 + 1, isz); wz = clamp(fz0 - z0, 0.0f0, 1.0f0)

        gx_inv = 0.0f0; gy_inv = 0.0f0; gz_inv = 0.0f0
        xp = min(isx, round(Int, fx0) + 1); xm = max(1, round(Int, fx0) - 1)
        yp = min(isy, round(Int, fy0) + 1); ym = max(1, round(Int, fy0) - 1)
        zp = min(isz, round(Int, fz0) + 1); zm = max(1, round(Int, fz0) - 1)
        xc = clamp(round(Int, fx0), 1, isx); yc = clamp(round(Int, fy0), 1, isy); zc = clamp(round(Int, fz0), 1, isz)

        @inbounds for ch in 1:6
            c00 = m0[x0, y0, z0, ch] * (1.0f0 - wx) + m0[x1, y0, z0, ch] * wx
            c10 = m0[x0, y1, z0, ch] * (1.0f0 - wx) + m0[x1, y1, z0, ch] * wx
            c01 = m0[x0, y0, z1, ch] * (1.0f0 - wx) + m0[x1, y0, z1, ch] * wx
            c11 = m0[x0, y1, z1, ch] * (1.0f0 - wx) + m0[x1, y1, z1, ch] * wx
            val0 = (c00 * (1.0f0 - wy) + c10 * wy) * (1.0f0 - wz) + (c01 * (1.0f0 - wy) + c11 * wy) * wz
            err = m1[ix, iy, iz, ch] - val0
            dm_x = 0.5f0 * inv_spx * (m0[xp, yc, zc, ch] - m0[xm, yc, zc, ch])
            dm_y = 0.5f0 * inv_spy * (m0[xc, yp, zc, ch] - m0[xc, ym, zc, ch])
            dm_z = 0.5f0 * inv_spz * (m0[xc, yc, zp, ch] - m0[xc, yc, zm, ch])
            gx_inv += err * dm_x
            gy_inv += err * dm_y
            gz_inv += err * dm_z
        end

        fx = 0.5f0 * (gx_fwd - gx_inv)
        fy = 0.5f0 * (gy_fwd - gy_inv)
        fz = 0.5f0 * (gz_fwd - gz_inv)
        fnrm2 = fx * fx + fy * fy + fz * fz
        denom = max(fnrm2 + 0.08f0, 1.0f-4)
        ux = fx / denom
        uy = fy / denom
        uz = fz / denom

        # 6-neighbor diffusion average of v_cur
        ixp = min(Int(ix) + 1, isx); ixm = max(Int(ix) - 1, 1)
        iyp = min(Int(iy) + 1, isy); iym = max(Int(iy) - 1, 1)
        izp = min(Int(iz) + 1, isz); izm = max(Int(iz) - 1, 1)
        @inbounds begin
            vx_avg = (v_cur[1, ixp, iy, iz] + v_cur[1, ixm, iy, iz] + v_cur[1, ix, iyp, iz] + v_cur[1, ix, iym, iz] + v_cur[1, ix, iy, izp] + v_cur[1, ix, iy, izm]) / 6.0f0
            vy_avg = (v_cur[2, ixp, iy, iz] + v_cur[2, ixm, iy, iz] + v_cur[2, ix, iyp, iz] + v_cur[2, ix, iym, iz] + v_cur[2, ix, iy, izp] + v_cur[2, ix, iy, izm]) / 6.0f0
            vz_avg = (v_cur[3, ixp, iy, iz] + v_cur[3, ixm, iy, iz] + v_cur[3, ix, iyp, iz] + v_cur[3, ix, iym, iz] + v_cur[3, ix, iy, izp] + v_cur[3, ix, iy, izm]) / 6.0f0

            vx_next = (1.0f0 - reg_alpha) * v_cur[1, ix, iy, iz] + reg_alpha * vx_avg + lr_step * wm * ux
            vy_next = (1.0f0 - reg_alpha) * v_cur[2, ix, iy, iz] + reg_alpha * vy_avg + lr_step * wm * uy
            vz_next = (1.0f0 - reg_alpha) * v_cur[3, ix, iy, iz] + reg_alpha * vz_avg + lr_step * wm * uz

            # Clamp single-step update to prevent catastrophic folding
            v_new[1, ix, iy, iz] = clamp(vx_next, -45.0f0, 45.0f0)
            v_new[2, ix, iy, iz] = clamp(vy_next, -45.0f0, 45.0f0)
            v_new[3, ix, iy, iz] = clamp(vz_next, -45.0f0, 45.0f0)
        end
    else
        @inbounds begin
            v_new[1, ix, iy, iz] = 0.0f0
            v_new[2, ix, iy, iz] = 0.0f0
            v_new[3, ix, iy, iz] = 0.0f0
        end
    end
end

@kernel function _smooth_vec3_3x3_kernel!(v_out, @Const(v_in), @Const(w_mask), sx::Int32, sy::Int32, sz::Int32)
    c, ix, iy, iz = @index(Global, NTuple)
    isx = Int(sx); isy = Int(sy); isz = Int(sz)
    acc = 0.0f0
    for kz in -1:1, ky in -1:1, kx in -1:1
        cx = clamp(Int(ix) + kx, 1, isx)
        cy = clamp(Int(iy) + ky, 1, isy)
        cz = clamp(Int(iz) + kz, 1, isz)
        @inbounds acc += v_in[c, cx, cy, cz]
    end
    @inbounds v_out[c, ix, iy, iz] = (acc / 27.0f0) * w_mask[ix, iy, iz]
end

function _integrate_svf_3d(v_dev, sp_mm::NTuple{3, Float64}, n_steps::Int)
    _, sx, sy, sz = size(v_dev)
    backend = KernelAbstractions.get_backend(v_dev)
    u = v_dev ./ Float32(2^n_steps)
    u_next = similar(u)
    inv_spx = Float32(1.0 / max(sp_mm[1], 1e-6))
    inv_spy = Float32(1.0 / max(sp_mm[2], 1e-6))
    inv_spz = Float32(1.0 / max(sp_mm[3], 1e-6))
    k_warp = _warp_vec3_kernel!(backend)
    for _ in 1:n_steps
        k_warp(u_next, u, u, inv_spx, inv_spy, inv_spz, Int32(sx), Int32(sy), Int32(sz);
               ndrange = (3, sx, sy, sz))
        u, u_next = u_next, u
    end
    KernelAbstractions.synchronize(backend)
    return u
end

function _resample_3d_host(vol::AbstractArray{Float32, 3}, out_shape::NTuple{3, Int})::Array{Float32, 3}
    sx_in, sy_in, sz_in = size(vol)
    sx_out, sy_out, sz_out = out_shape
    (sx_in, sy_in, sz_in) == out_shape && return Array{Float32, 3}(vol)
    out = Array{Float32, 3}(undef, sx_out, sy_out, sz_out)
    fx = [sx_out > 1 ? Float64(i - 1) * (sx_in - 1) / (sx_out - 1) + 1.0 : 1.0 for i in 1:sx_out]
    fy = [sy_out > 1 ? Float64(i - 1) * (sy_in - 1) / (sy_out - 1) + 1.0 : 1.0 for i in 1:sy_out]
    fz = [sz_out > 1 ? Float64(i - 1) * (sz_in - 1) / (sz_out - 1) + 1.0 : 1.0 for i in 1:sz_out]
    @inbounds for iz in 1:sz_out
        z0 = clamp(floor(Int, fz[iz]), 1, sz_in); z1 = min(z0 + 1, sz_in); wz = Float32(fz[iz] - z0)
        for iy in 1:sy_out
            y0 = clamp(floor(Int, fy[iy]), 1, sy_in); y1 = min(y0 + 1, sy_in); wy = Float32(fy[iy] - y0)
            for ix in 1:sx_out
                x0 = clamp(floor(Int, fx[ix]), 1, sx_in); x1 = min(x0 + 1, sx_in); wx = Float32(fx[ix] - x0)
                c00 = vol[x0, y0, z0] * (1.0f0 - wx) + vol[x1, y0, z0] * wx
                c10 = vol[x0, y1, z0] * (1.0f0 - wx) + vol[x1, y1, z0] * wx
                c01 = vol[x0, y0, z1] * (1.0f0 - wx) + vol[x1, y0, z1] * wx
                c11 = vol[x0, y1, z1] * (1.0f0 - wx) + vol[x1, y1, z1] * wx
                out[ix, iy, iz] = (c00 * (1.0f0 - wy) + c10 * wy) * (1.0f0 - wz) + (c01 * (1.0f0 - wy) + c11 * wy) * wz
            end
        end
    end
    return out
end

function _estimate_svf_ka(
    vol0_norm::Array{Float32, 3},
    vol1_norm::Array{Float32, 3},
    valid_overlap::BitArray{3},
    spacing_mm::NTuple{3, Float64},
    origin_mm::NTuple{3, Float64},
    config::UOTTrackingConfig,
)::DisplacementFieldData
    t0 = time()
    use_gpu = _should_use_cuda(config.device)
    nx, ny, nz = size(vol0_norm)
    dx, dy, dz = spacing_mm
    ox, oy, oz = origin_mm

    ov_count = count(valid_overlap)
    ov_frac = ov_count / Float64(max(1, nx * ny * nz))

    x0, x1, y0, y1, z0, z1 = 1, nx, 1, ny, 1, nz
    if ov_count >= 125
        any_x = vec(any(valid_overlap; dims = (2, 3)))
        any_y = vec(any(valid_overlap; dims = (1, 3)))
        any_z = vec(any(valid_overlap; dims = (1, 2)))
        ix_nz = findall(any_x); iy_nz = findall(any_y); iz_nz = findall(any_z)
        if !isempty(ix_nz) && !isempty(iy_nz) && !isempty(iz_nz)
            px = max(2, round(Int, 12.0 / dx))
            py = max(2, round(Int, 12.0 / dy))
            pz = max(2, round(Int, 12.0 / dz))
            x0 = max(1, first(ix_nz) - px); x1 = min(nx, last(ix_nz) + px)
            y0 = max(1, first(iy_nz) - py); y1 = min(ny, last(iy_nz) + py)
            z0 = max(1, first(iz_nz) - pz); z1 = min(nz, last(iz_nz) + pz)
        end
    end

    sub0 = Float32.(vol0_norm[x0:x1, y0:y1, z0:z1])
    sub1 = Float32.(vol1_norm[x0:x1, y0:y1, z0:z1])
    sub_val = Float32.(valid_overlap[x0:x1, y0:y1, z0:z1])
    sub_orig = (ox + (x0 - 1) * dx, oy + (y0 - 1) * dy, oz + (z0 - 1) * dz)
    nat_dims = size(sub0)
    phys_ext = ((nat_dims[1] - 1) * dx, (nat_dims[2] - 1) * dy, (nat_dims[3] - 1) * dz)

    function _grid_for_target(tmm::Float64, max_dim::Int)
        dims = ntuple(3) do d
            nat_dims[d] <= 8 || phys_ext[d] <= 0.0 ? nat_dims[d] :
                clamp(round(Int, phys_ext[d] / max(tmm, spacing_mm[d])) + 1, 8, max_dim)
        end
        sp = ntuple(d -> dims[d] > 1 ? phys_ext[d] / Float64(dims[d] - 1) : spacing_mm[d], 3)
        return dims, sp
    end

    coarse_shape, coarse_sp = _grid_for_target(config.svf_coarse_mm, 112)
    fine_shape, fine_sp = _grid_for_target(config.svf_fine_mm, 168)

    to_dev(a) = use_gpu ? CuArray(a) : a
    t_sub0 = to_dev(sub0)
    t_sub1 = to_dev(sub1)
    t_val = to_dev(sub_val)
    backend = KernelAbstractions.get_backend(t_sub0)
    k_res3 = _resample_trilinear_3d_kernel!(backend)
    k_resv = _resample_trilinear_vec3_kernel!(backend)
    k_erode = _erode_mask_kernel!(backend)
    k_upd = _mind_svf_update_kernel!(backend)
    k_smv = _smooth_vec3_3x3_kernel!(backend)

    v_curr = nothing
    levels = [
        (coarse_shape, coarse_sp, config.svf_iters_coarse, Float32(config.svf_lr * 2.5), 1),
        (fine_shape, fine_sp, config.svf_iters_fine, Float32(config.svf_lr * 1.6), 2),
    ]

    for (lshape, lsp, niters, lr_step, dil) in levels
        lsx, lsy, lsz = lshape
        i0 = similar(t_sub0, Float32, lsx, lsy, lsz)
        i1 = similar(t_sub0, Float32, lsx, lsy, lsz)
        w_tmp = similar(t_sub0, Float32, lsx, lsy, lsz)
        w_mask = similar(t_sub0, Float32, lsx, lsy, lsz)
        k_res3(i0, t_sub0, Int32(lsx), Int32(lsy), Int32(lsz), Int32(nat_dims[1]), Int32(nat_dims[2]), Int32(nat_dims[3]); ndrange = lshape)
        k_res3(i1, t_sub1, Int32(lsx), Int32(lsy), Int32(lsz), Int32(nat_dims[1]), Int32(nat_dims[2]), Int32(nat_dims[3]); ndrange = lshape)
        k_res3(w_tmp, t_val, Int32(lsx), Int32(lsy), Int32(lsz), Int32(nat_dims[1]), Int32(nat_dims[2]), Int32(nat_dims[3]); ndrange = lshape)
        if minimum(lshape) >= 7
            k_erode(w_mask, w_tmp, Int32(lsx), Int32(lsy), Int32(lsz); ndrange = lshape)
        else
            copyto!(w_mask, w_tmp)
        end

        m0 = compute_mind_ssc(i0; radius = 1, dilation = dil, use_gpu = use_gpu)
        m1 = compute_mind_ssc(i1; radius = 1, dilation = dil, use_gpu = use_gpu)

        if v_curr === nothing
            v_dev = to_dev(zeros(Float32, 3, lsx, lsy, lsz))
        else
            psx, psy, psz = size(v_curr)[2:4]
            v_dev = similar(t_sub0, Float32, 3, lsx, lsy, lsz)
            k_resv(v_dev, v_curr, Int32(lsx), Int32(lsy), Int32(lsz), Int32(psx), Int32(psy), Int32(psz); ndrange = (3, lsx, lsy, lsz))
        end
        v_buf = similar(v_dev)

        inv_spx = Float32(1.0 / max(lsp[1], 1e-6))
        inv_spy = Float32(1.0 / max(lsp[2], 1e-6))
        inv_spz = Float32(1.0 / max(lsp[3], 1e-6))
        reg_alpha = Float32(clamp(0.18 * config.svf_reg_weight, 0.05, 0.45))

        for _ in 1:niters
            u_fwd = _integrate_svf_3d(v_dev, lsp, config.svf_steps)
            u_inv = _integrate_svf_3d(-v_dev, lsp, config.svf_steps)
            k_upd(v_buf, v_dev, m0, m1, u_fwd, u_inv, w_mask,
                  inv_spx, inv_spy, inv_spz, lr_step, reg_alpha,
                  Int32(lsx), Int32(lsy), Int32(lsz); ndrange = lshape)
            k_smv(v_dev, v_buf, w_mask, Int32(lsx), Int32(lsy), Int32(lsz); ndrange = (3, lsx, lsy, lsz))
        end
        KernelAbstractions.synchronize(backend)
        v_curr = v_dev
    end

    u_fwd_sub = Array(_integrate_svf_3d(v_curr, fine_sp, config.svf_steps))
    u_inv_sub = Array(_integrate_svf_3d(-v_curr, fine_sp, config.svf_steps))

    full_phys_ext = ((nx - 1) * dx, (ny - 1) * dy, (nz - 1) * dz)
    if (x0, x1, y0, y1, z0, z1) == (1, nx, 1, ny, 1, nz)
        u_fwd_out = u_fwd_sub
        u_inv_out = u_inv_sub
        out_sp = collect(fine_sp)
        out_orig = collect(sub_orig)
    else
        full_shape = ntuple(3) do d
            (nx, ny, nz)[d] > 8 ? clamp(round(Int, full_phys_ext[d] / max(config.svf_fine_mm, spacing_mm[d])) + 1, 8, 168) : (nx, ny, nz)[d]
        end
        out_sp = [full_shape[d] > 1 ? full_phys_ext[d] / Float64(full_shape[d] - 1) : spacing_mm[d] for d in 1:3]
        out_orig = collect(origin_mm)
        u_fwd_out = zeros(Float32, 3, full_shape...)
        u_inv_out = zeros(Float32, 3, full_shape...)
        coords_mm = [Float64[out_orig[d] + (i - 1) * out_sp[d] for i in 1:full_shape[d]] for d in 1:3]
        mask_d = [findall(p -> (p >= sub_orig[d]) && (p <= sub_orig[d] + phys_ext[d] + 1e-4), coords_mm[d]) for d in 1:3]
        if all(!isempty, mask_d)
            for iz in mask_d[3]
                fz = (coords_mm[3][iz] - sub_orig[3]) / max(fine_sp[3], 1e-6) + 1.0
                z_lo = clamp(floor(Int, fz), 1, fine_shape[3]); z_hi = min(z_lo + 1, fine_shape[3]); wz = Float32(fz - z_lo)
                for iy in mask_d[2]
                    fy = (coords_mm[2][iy] - sub_orig[2]) / max(fine_sp[2], 1e-6) + 1.0
                    y_lo = clamp(floor(Int, fy), 1, fine_shape[2]); y_hi = min(y_lo + 1, fine_shape[2]); wy = Float32(fy - y_lo)
                    for ix in mask_d[1]
                        fx = (coords_mm[1][ix] - sub_orig[1]) / max(fine_sp[1], 1e-6) + 1.0
                        x_lo = clamp(floor(Int, fx), 1, fine_shape[1]); x_hi = min(x_lo + 1, fine_shape[1]); wx = Float32(fx - x_lo)
                        @inbounds for c in 1:3
                            f00 = u_fwd_sub[c, x_lo, y_lo, z_lo] * (1.0f0 - wx) + u_fwd_sub[c, x_hi, y_lo, z_lo] * wx
                            f10 = u_fwd_sub[c, x_lo, y_hi, z_lo] * (1.0f0 - wx) + u_fwd_sub[c, x_hi, y_hi, z_lo] * wx
                            f01 = u_fwd_sub[c, x_lo, y_lo, z_hi] * (1.0f0 - wx) + u_fwd_sub[c, x_hi, y_lo, z_hi] * wx
                            f11 = u_fwd_sub[c, x_lo, y_hi, z_hi] * (1.0f0 - wx) + u_fwd_sub[c, x_hi, y_hi, z_hi] * wx
                            u_fwd_out[c, ix, iy, iz] = (f00 * (1.0f0 - wy) + f10 * wy) * (1.0f0 - wz) + (f01 * (1.0f0 - wy) + f11 * wy) * wz

                            i00 = u_inv_sub[c, x_lo, y_lo, z_lo] * (1.0f0 - wx) + u_inv_sub[c, x_hi, y_lo, z_lo] * wx
                            i10 = u_inv_sub[c, x_lo, y_hi, z_lo] * (1.0f0 - wx) + u_inv_sub[c, x_hi, y_hi, z_lo] * wx
                            i01 = u_inv_sub[c, x_lo, y_lo, z_hi] * (1.0f0 - wx) + u_inv_sub[c, x_hi, y_lo, z_hi] * wx
                            i11 = u_inv_sub[c, x_lo, y_hi, z_hi] * (1.0f0 - wx) + u_inv_sub[c, x_hi, y_hi, z_hi] * wx
                            u_inv_out[c, ix, iy, iz] = (i00 * (1.0f0 - wy) + i10 * wy) * (1.0f0 - wz) + (i01 * (1.0f0 - wy) + i11 * wy) * wz
                        end
                    end
                end
            end
        end
    end

    backend_lbl = use_gpu ? "svf(cuda)" : "svf(cpu)"
    return DisplacementFieldData(u_fwd_out, u_inv_out, out_sp, out_orig, backend_lbl, time() - t0, ov_frac)
end

function _load_external_displacement(
    disp_path::String,
    fallback_sp::NTuple{3, Float64},
    fallback_orig::NTuple{3, Float64},
)::DisplacementFieldData
    t0 = time()
    !isfile(disp_path) && throw(ArgumentError("External displacement field not found: $disp_path"))
    if endswith(disp_path, ".h5") || endswith(disp_path, ".hdf5")
        HDF5.h5open(disp_path, "r") do f
            u_fwd_raw = Array{Float32}(read(f, "u_fwd_mm"))
            u_inv_raw = haskey(f, "u_inv_mm") ? Array{Float32}(read(f, "u_inv_mm")) : -u_fwd_raw
            # HDF5 saved by Python has shape (3, Z, Y, X) -> Julia reads (X, Y, Z, 3)
            u_fwd = ndims(u_fwd_raw) == 4 && size(u_fwd_raw, 4) == 3 ? permutedims(u_fwd_raw, (4, 1, 2, 3)) : u_fwd_raw
            u_inv = ndims(u_inv_raw) == 4 && size(u_inv_raw, 4) == 3 ? permutedims(u_inv_raw, (4, 1, 2, 3)) : u_inv_raw
            # Swap vector components if stored in ZYX order
            at = HDF5.attrs(f)
            sp = haskey(at, "grid_spacing_mm") ? reverse(Float64.(at["grid_spacing_mm"])[1:3]) : collect(fallback_sp)
            orig = haskey(at, "grid_origin_mm") ? reverse(Float64.(at["grid_origin_mm"])[1:3]) : collect(fallback_orig)
            return DisplacementFieldData(u_fwd, u_inv, sp, orig, "external", time() - t0, 1.0)
        end
    else
        ni = NIfTI.niread(disp_path)
        arr = Float32.(ni.raw)
        sp_nii = Float64.(ni.header.pixdim[2:4])
        if ndims(arr) == 5 && size(arr, 4) == 1
            arr = dropdims(arr; dims = 4)
        end
        if ndims(arr) == 4 && size(arr, 4) == 3
            u_fwd = permutedims(arr, (4, 1, 2, 3))
        elseif ndims(arr) == 4 && size(arr, 1) == 3
            u_fwd = arr
        else
            throw(ArgumentError("Unsupported NIfTI displacement shape: $(size(arr))"))
        end
        return DisplacementFieldData(u_fwd, -u_fwd, collect(sp_nii), collect(fallback_orig), "external", time() - t0, 1.0)
    end
end

function estimate_displacement_field(
    vol0::Union{Nothing, Array{Float32, 3}},
    vol1::Union{Nothing, Array{Float32, 3}},
    spacing_mm::NTuple{3, Float64};
    origin_mm::NTuple{3, Float64} = (0.0, 0.0, 0.0),
    src_modality::String = "CT",
    dst_modality::String = "CT",
    config::UOTTrackingConfig = UOTTrackingConfig(),
)::DisplacementFieldData
    backend = lowercase(strip(config.reg_backend))
    if backend == "external"
        config.disp_field_path === nothing && throw(ArgumentError("reg_backend='external' requires disp_field_path"))
        return _load_external_displacement(config.disp_field_path, spacing_mm, origin_mm)
    end

    if backend == "none" || vol0 === nothing || vol1 === nothing
        sh_ref = vol0 !== nothing ? size(vol0) : (vol1 !== nothing ? size(vol1) : (16, 16, 16))
        phys_ext = ntuple(d -> (sh_ref[d] - 1) * spacing_mm[d], 3)
        w_shape = ntuple(3) do d
            sh_ref[d] > 64 ? clamp(round(Int, phys_ext[d] / max(config.svf_fine_mm, spacing_mm[d])) + 1, 8, 128) : sh_ref[d]
        end
        w_sp = [w_shape[d] > 1 ? phys_ext[d] / Float64(w_shape[d] - 1) : spacing_mm[d] for d in 1:3]
        zeros_u = zeros(Float32, 3, w_shape...)
        return DisplacementFieldData(zeros_u, copy(zeros_u), w_sp, collect(origin_mm), "none", 0.0, 1.0)
    end

    vol1_al = size(vol1) == size(vol0) ? vol1 : _resample_3d_host(vol1, size(vol0))
    v0_norm, val0 = _robust_normalize_3d(vol0; is_ct = (src_modality in ("CT", "PET", "SPECT")))
    v1_norm, val1 = _robust_normalize_3d(vol1_al; is_ct = (dst_modality in ("CT", "PET", "SPECT")))
    valid_ov = val0 .& val1

    if backend in ("auto", "svf", "torch_svf")
        return _estimate_svf_ka(v0_norm, v1_norm, valid_ov, spacing_mm, origin_mm, config)
    end
    throw(ArgumentError("Unknown reg_backend: $(config.reg_backend)"))
end

# =============================================================================
# Step 3: Exact Anisotropic EDT, Physical Kinematics & Sliding-Aware Laplacian
# =============================================================================

"""Exact 1D Felzenszwalb-Huttenlocher squared Euclidean distance transform scaled by `w = sp^2`."""
function _edt_1d!(f::Vector{Float64}, d_out::Vector{Float64}, v::Vector{Int}, z::Vector{Float64}, n::Int, w::Float64)
    k = 0
    @inbounds for q in 1:n
        fq = f[q]
        !isfinite(fq) && continue
        if k == 0
            k = 1
            v[1] = q
            z[1] = -Inf
            z[2] = Inf
        else
            local s::Float64
            while true
                r = v[k]
                s = ((fq + w * q * q) - (f[r] + w * r * r)) / (2.0 * w * (q - r))
                if s <= z[k]
                    k -= 1
                    k == 0 && break
                else
                    break
                end
            end
            k += 1
            v[k] = q
            z[k] = s
            z[k + 1] = Inf
        end
    end
    if k == 0
        @inbounds for q in 1:n
            d_out[q] = Inf
        end
        return
    end
    idx = 1
    @inbounds for q in 1:n
        while z[idx + 1] < q
            idx += 1
        end
        r = v[idx]
        dq = Float64(q - r)
        d_out[q] = w * dq * dq + f[r]
    end
end

"""
    distance_transform_edt(binary_input::AbstractArray{Bool, N}, spacing) -> Array{Float64, N}

Exact anisotropic Euclidean distance transform (matching `scipy.ndimage.distance_transform_edt`),
measuring physical distance from each `true` voxel to the nearest `false` voxel.
"""
function distance_transform_edt(binary_input::AbstractArray{Bool, N}, spacing)::Array{Float64, N} where {N}
    dims = size(binary_input)
    dt = Array{Float64, N}(undef, dims)
    @inbounds for i in eachindex(dt)
        dt[i] = binary_input[i] ? Inf : 0.0
    end
    max_n = maximum(dims)
    f_buf = Vector{Float64}(undef, max_n)
    o_buf = Vector{Float64}(undef, max_n)
    v_buf = Vector{Int}(undef, max_n + 2)
    z_buf = Vector{Float64}(undef, max_n + 2)

    for ax in 1:N
        n = dims[ax]
        n <= 1 && continue
        w = Float64(spacing[ax])^2
        pre = ntuple(d -> d < ax ? dims[d] : 1, N)
        # Iterate slices perpendicular to `ax`
        strides_other = CartesianIndices(ntuple(d -> d == ax ? (1:1) : (1:dims[d]), N))
        @inbounds for c in strides_other
            tc = Tuple(c)
            for i in 1:n
                idx = Base.setindex(tc, i, ax)
                f_buf[i] = dt[idx...]
            end
            _edt_1d!(f_buf, o_buf, v_buf, z_buf, n, w)
            for i in 1:n
                idx = Base.setindex(tc, i, ax)
                dt[idx...] = o_buf[i]
            end
        end
    end

    @inbounds for i in eachindex(dt)
        dt[i] = sqrt(dt[i])
    end
    return dt
end

"""Exact `numpy.gradient` finite difference along dimension `ax` with physical step `h`."""
function _gradient_axis(A::AbstractArray{Float64, N}, h::Float64, ax::Int)::Array{Float64, N} where {N}
    dims = size(A)
    n = dims[ax]
    out = zeros(Float64, dims)
    n <= 1 && return out
    inv_h = 1.0 / h
    inv_2h = 0.5 / h

    other = CartesianIndices(ntuple(d -> d == ax ? (1:1) : (1:dims[d]), N))
    @inbounds for c in other
        tc = Tuple(c)
        i1 = Base.setindex(tc, 1, ax)
        i2 = Base.setindex(tc, 2, ax)
        out[i1...] = (A[i2...] - A[i1...]) * inv_h
        for i in 2:(n - 1)
            ip = Base.setindex(tc, i + 1, ax)
            im = Base.setindex(tc, i - 1, ax)
            ic = Base.setindex(tc, i, ax)
            out[ic...] = (A[ip...] - A[im...]) * inv_2h
        end
        in_ = Base.setindex(tc, n, ax)
        inm = Base.setindex(tc, n - 1, ax)
        out[in_...] = (A[in_...] - A[inm...]) * inv_h
    end
    return out
end

function _erode_binary_6(m::AbstractArray{Bool, N})::Array{Bool, N} where {N}
    dims = size(m)
    out = trues(dims)
    @inbounds for c in CartesianIndices(m)
        if !m[c]
            out[c] = false
            continue
        end
        tc = Tuple(c)
        for ax in 1:N
            v_prev = tc[ax] > 1 ? m[Base.setindex(tc, tc[ax] - 1, ax)...] : m[c]
            v_next = tc[ax] < dims[ax] ? m[Base.setindex(tc, tc[ax] + 1, ax)...] : m[c]
            if !v_prev || !v_next
                out[c] = false
                break
            end
        end
    end
    return out
end

function _sliding_distance_and_normals_from_organs(organ_masks::Vector{<:AbstractArray{Bool, N}}, spacing) where {N}
    dims = size(organ_masks[1])
    d_best = fill(Inf, dims)
    n_best = zeros(Float64, N, dims...)
    for m_raw in organ_masks
        m = Bool.(m_raw)
        (!any(m) || all(m)) && continue
        shell = m .& .!_erode_binary_6(m)
        !any(shell) && continue
        d_c = distance_transform_edt(.!shell, spacing)
        phi_c = distance_transform_edt(m, spacing) .- distance_transform_edt(.!m, spacing)
        grads = [_gradient_axis(phi_c, Float64(spacing[ax]), ax) for ax in 1:N]
        @inbounds for idx in CartesianIndices(dims)
            if d_c[idx] < d_best[idx]
                d_best[idx] = d_c[idx]
                gn2 = 0.0
                for ax in 1:N
                    gv = grads[ax][idx]
                    gn2 += gv * gv
                end
                inv_g = 1.0 / max(sqrt(gn2), 1e-8)
                for ax in 1:N
                    n_best[ax, idx] = grads[ax][idx] * inv_g
                end
            end
        end
    end
    return d_best, n_best
end

function _gaussian_smooth_axis(A::Array{Float64, N}, sigma::Float64, ax::Int)::Array{Float64, N} where {N}
    sigma <= 0.0 && return copy(A)
    dims = size(A)
    n = dims[ax]
    n <= 1 && return copy(A)
    rad = max(1, round(Int, 3.0 * sigma))
    kern = [exp(-0.5 * (k / sigma)^2) for k in -rad:rad]
    kern ./= sum(kern)
    out = similar(A)
    other = CartesianIndices(ntuple(d -> d == ax ? (1:1) : (1:dims[d]), N))
    @inbounds for c in other
        tc = Tuple(c)
        for i in 1:n
            acc = 0.0
            for (ki, k) in enumerate(-rad:rad)
                ii = clamp(i + k, 1, n)
                acc += kern[ki] * A[Base.setindex(tc, ii, ax)...]
            end
            out[Base.setindex(tc, i, ax)...] = acc
        end
    end
    return out
end

function _gaussian_smooth_nd(A::Array{Float64, N}, sigmas)::Array{Float64, N} where {N}
    cur = A
    for ax in 1:N
        cur = _gaussian_smooth_axis(cur, Float64(sigmas[ax]), ax)
    end
    return cur
end

function _sliding_distance_and_normals_from_structure_tensor(
    fixed_vol::AbstractArray{<:Real, N},
    spacing;
    l_w_mm::Float64 = 4.0,
) where {N}
    v = Float64.(fixed_vol)
    dims = size(v)
    vmin, vmax = extrema(v)
    if vmax - vmin < 1e-6
        return fill(1e6, dims), zeros(Float64, N, dims...)
    end
    v = (v .- vmin) ./ (vmax - vmin)
    grads = [_gradient_axis(v, Float64(spacing[ax]), ax) for ax in 1:N]
    g_mag = zeros(Float64, dims)
    pos_vals = Float64[]
    @inbounds for idx in CartesianIndices(dims)
        s = 0.0
        for ax in 1:N
            gv = grads[ax][idx]
            s += gv * gv
        end
        gm = sqrt(s)
        g_mag[idx] = gm
        gm > 1e-5 && push!(pos_vals, gm)
    end
    if length(pos_vals) < 16
        return fill(1e6, dims), zeros(Float64, N, dims...)
    end
    thresh = max(quantile(pos_vals, 0.90), 1e-4)
    iface = g_mag .>= thresh
    if !any(iface) || all(iface)
        return fill(1e6, dims), zeros(Float64, N, dims...)
    end
    d_mm = distance_transform_edt(.!iface, spacing)
    sigmas = ntuple(d -> max(0.8, 2.5 / max(Float64(spacing[d]), 0.5)), N)

    S_comps = Dict{Tuple{Int, Int}, Array{Float64, N}}()
    for a in 1:N, b in a:N
        S_comps[(a, b)] = _gaussian_smooth_nd(grads[a] .* grads[b], sigmas)
    end

    n_field = zeros(Float64, N, dims...)
    cutoff = 5.0 * l_w_mm
    @inbounds for idx in CartesianIndices(dims)
        if d_mm[idx] <= cutoff
            if N == 2
                s11 = S_comps[(1, 1)][idx]; s12 = S_comps[(1, 2)][idx]; s22 = S_comps[(2, 2)][idx]
                M = Symmetric(SMatrix{2, 2, Float64}(s11, s12, s12, s22))
                ev = eigen(M).vectors
                n_field[1, idx] = ev[1, 2]; n_field[2, idx] = ev[2, 2]
            else
                s11 = S_comps[(1, 1)][idx]; s12 = S_comps[(1, 2)][idx]; s13 = S_comps[(1, 3)][idx]
                s22 = S_comps[(2, 2)][idx]; s23 = S_comps[(2, 3)][idx]; s33 = S_comps[(3, 3)][idx]
                M = Symmetric(SMatrix{3, 3, Float64}(s11, s12, s13, s12, s22, s23, s13, s23, s33))
                ev = eigen(M).vectors
                n_field[1, idx] = ev[1, 3]; n_field[2, idx] = ev[2, 3]; n_field[3, idx] = ev[3, 3]
            end
        end
    end
    return d_mm, n_field
end

function _resample_mask_nearest_to_grid(
    mask::AbstractArray{<:Integer, N},
    mask_sp,
    mask_orig,
    target_shape::NTuple{N, Int},
    target_sp,
    target_orig,
)::Array{Int32, N} where {N}
    if size(mask) == target_shape && all(isapprox.(mask_sp, target_sp; rtol = 1e-5)) && all(isapprox.(mask_orig, target_orig; atol = 1e-4))
        return Array{Int32, N}(mask)
    end
    msize = size(mask)
    idxs = ntuple(N) do d
        Int[clamp(round(Int, (target_orig[d] + (i - 1) * target_sp[d] - mask_orig[d]) / max(Float64(mask_sp[d]), 1e-6)) + 1, 1, msize[d]) for i in 1:target_shape[d]]
    end
    return Array{Int32, N}(@view mask[idxs...])
end

"""
    compute_kinematics_and_sliding_trust(u_mm, spacing_mm; ...) -> KinematicsTrustData

Evaluate physical-mm Jacobian `J(x)`, `|log J_tilde(x)|`, isotropic vector Laplacian
`||Delta u||`, Pace et al. sliding-aware Laplacian `||L_slide(u)||`, and bounded kinematic
trust `tau_slide(x)` in 2D `(2, N1, N2)` or 3D `(3, N1, N2, N3)`.
"""
function compute_kinematics_and_sliding_trust(
    u_mm::AbstractArray{<:Real},
    spacing_mm;
    origin_mm = nothing,
    anatomy_mask::Union{Nothing, AbstractArray{<:Integer}} = nothing,
    anatomy_labels::Union{Nothing, Dict{Int, String}} = nothing,
    anatomy_spacing_mm = nothing,
    anatomy_origin_mm = nothing,
    sliding_cavity_masks = nothing,
    fixed_image::Union{Nothing, AbstractArray{<:Real}} = nothing,
    fixed_spacing_mm = nothing,
    fixed_origin_mm = nothing,
    l_w_mm::Float64 = 4.0,
    beta_L::Float64 = 2.0,
    beta_J::Float64 = 1.0,
    eps_J::Float64 = 1e-4,
    use_isotropic_laplacian_in_trust::Bool = false,
)::KinematicsTrustData
    u = Float64.(u_mm)
    D = size(u, 1)
    spatial_shape = size(u)[2:end]
    N = length(spatial_shape)
    (D in (2, 3) && N == D) || throw(ArgumentError("Expected (D, spatial...) array with D in (2,3), got $(size(u))"))

    sp = Float64[Float64(spacing_mm[d]) for d in 1:N]
    orig = origin_mm === nothing ? zeros(Float64, N) : Float64[Float64(origin_mm[d]) for d in 1:N]

    grad_u = [[_gradient_axis(selectdim(u, 1, a), sp[b], b) for b in 1:N] for a in 1:N]

    if N == 2
        det_J = (1.0 .+ grad_u[1][1]) .* (1.0 .+ grad_u[2][2]) .- grad_u[1][2] .* grad_u[2][1]
    else
        j11 = 1.0 .+ grad_u[1][1]; j12 = grad_u[1][2]; j13 = grad_u[1][3]
        j21 = grad_u[2][1]; j22 = 1.0 .+ grad_u[2][2]; j23 = grad_u[2][3]
        j31 = grad_u[3][1]; j32 = grad_u[3][2]; j33 = 1.0 .+ grad_u[3][3]
        det_J = j11 .* (j22 .* j33 .- j23 .* j32) .-
                j12 .* (j21 .* j33 .- j23 .* j31) .+
                j13 .* (j21 .* j32 .- j22 .* j31)
    end
    abs_log_J = abs.(log.(max.(det_J, eps_J)))

    lap_iso_sq = zeros(Float64, spatial_shape)
    for l in 1:N
        acc = zeros(Float64, spatial_shape)
        for d in 1:N
            acc .+= _gradient_axis(grad_u[l][d], sp[d], d)
        end
        lap_iso_sq .+= acc .* acc
    end
    lap_iso_norm = sqrt.(lap_iso_sq)

    cavities = Array{Bool, N}[]
    normal_source = "none"
    if sliding_cavity_masks !== nothing && !isempty(sliding_cavity_masks)
        for cm in sliding_cavity_masks
            push!(cavities, Bool.(cm))
        end
        normal_source = "explicit_cavity_mask"
    elseif anatomy_mask !== nothing && anatomy_labels !== nothing && !isempty(anatomy_labels)
        anat_sp = anatomy_spacing_mm === nothing ? sp : anatomy_spacing_mm
        anat_orig = anatomy_origin_mm === nothing ? orig : anatomy_origin_mm
        anat_grid = _resample_mask_nearest_to_grid(anatomy_mask, anat_sp, anat_orig, spatial_shape, sp, orig)
        lung_ids = Set(k for (k, v) in anatomy_labels if is_lung_sliding_organ_name(v))
        liver_ids = Set(k for (k, v) in anatomy_labels if is_liver_sliding_organ_name(v))
        if !isempty(lung_ids)
            m_lung = [Int(x) in lung_ids for x in anat_grid]
            any(m_lung) && push!(cavities, m_lung)
        end
        if !isempty(liver_ids)
            m_liver = [Int(x) in liver_ids for x in anat_grid]
            any(m_liver) && push!(cavities, m_liver)
        end
        !isempty(cavities) && (normal_source = "organ_mask")
    end

    local d_mm::Array{Float64, N}
    local n_vec::Array{Float64, N + 1}
    if !isempty(cavities)
        d_mm, n_vec = _sliding_distance_and_normals_from_organs(cavities, sp)
    elseif fixed_image !== nothing && N == 3
        f_res = size(fixed_image) == spatial_shape ? Float32.(fixed_image) : _resample_3d_host(Float32.(fixed_image), spatial_shape)
        d_mm, n_vec = _sliding_distance_and_normals_from_structure_tensor(f_res, sp; l_w_mm = l_w_mm)
        normal_source = "structure_tensor"
    else
        d_mm = fill(1e6, spatial_shape)
        n_vec = zeros(Float64, N, spatial_shape...)
    end

    if !any(isfinite, d_mm) || minimum(d_mm) > 1e5
        w = zeros(Float64, spatial_shape)
        lap_slide_norm = copy(lap_iso_norm)
    else
        w = exp.(.-clamp.(d_mm ./ max(l_w_mm, 1e-6), 0.0, 50.0))
        n_dot_u = zeros(Float64, spatial_shape)
        for ax in 1:N
            n_dot_u .+= selectdim(n_vec, 1, ax) .* selectdim(u, 1, ax)
        end
        u_perp = zeros(Float64, N, spatial_shape...)
        for ax in 1:N
            copyto!(selectdim(u_perp, 1, ax), selectdim(n_vec, 1, ax) .* n_dot_u)
        end

        lap_slide_sq = zeros(Float64, spatial_shape)
        for l in 1:N
            gu_l = grad_u[l]
            n_dot_gu = zeros(Float64, spatial_shape)
            for d in 1:N
                n_dot_gu .+= selectdim(n_vec, 1, d) .* gu_l[d]
            end
            div_tan = zeros(Float64, spatial_shape)
            for d in 1:N
                q_d = gu_l[d] .- w .* n_dot_gu .* selectdim(n_vec, 1, d)
                div_tan .+= _gradient_axis(q_d, sp[d], d)
            end

            gp_l = [_gradient_axis(selectdim(u_perp, 1, l), sp[d], d) for d in 1:N]
            n_dot_gp = zeros(Float64, spatial_shape)
            for d in 1:N
                n_dot_gp .+= selectdim(n_vec, 1, d) .* gp_l[d]
            end
            div_norm = zeros(Float64, spatial_shape)
            for d in 1:N
                f_d = w .* n_dot_gp .* selectdim(n_vec, 1, d)
                div_norm .+= _gradient_axis(f_d, sp[d], d)
            end
            lap_l = div_tan .+ selectdim(n_vec, 1, l) .* div_norm
            lap_slide_sq .+= lap_l .* lap_l
        end
        lap_slide_norm = sqrt.(lap_slide_sq)
    end

    eff_lap = use_isotropic_laplacian_in_trust ? lap_iso_norm : lap_slide_norm
    tau_slide = exp.(.-clamp.(beta_L .* eff_lap .+ beta_J .* abs_log_J, 0.0, 50.0))

    return KinematicsTrustData(
        Float32.(det_J),
        Float32.(abs_log_J),
        Float32.(lap_iso_norm),
        Float32.(lap_slide_norm),
        Float32.(d_mm),
        Float32.(w),
        Float32.(tau_slide),
        sp,
        orig,
        normal_source,
    )
end

# =============================================================================
# Step 4: Ground Cost Builders (Formulations 4A, 4B Matrix-Free PCG, Hybrid, FUGW)
# =============================================================================

"""Multilinear interpolation of scalar `(spatial...)` or vector `(C, spatial...)` at physical `points_mm::Matrix{Float64}` `(K, D)`."""
function _sample_field_at_points_mm(
    field_arr::AbstractArray,
    points_mm::Matrix{Float64},
    grid_sp,
    grid_orig,
)::Matrix{Float64}
    K, D = size(points_mm)
    is_scalar = (ndims(field_arr) == D)
    C = is_scalar ? 1 : size(field_arr, 1)
    K == 0 && return zeros(Float64, 0, C)

    dims = is_scalar ? size(field_arr) : size(field_arr)[2:end]
    out = zeros(Float64, K, C)

    @inbounds for k in 1:K
        vox1 = ntuple(d -> clamp((points_mm[k, d] - grid_orig[d]) / max(Float64(grid_sp[d]), 1e-6) + 1.0, 1.0, Float64(dims[d])), D)
        if D == 2
            x0 = clamp(floor(Int, vox1[1]), 1, dims[1]); x1 = min(x0 + 1, dims[1]); wx = vox1[1] - x0
            y0 = clamp(floor(Int, vox1[2]), 1, dims[2]); y1 = min(y0 + 1, dims[2]); wy = vox1[2] - y0
            for c in 1:C
                v00 = is_scalar ? Float64(field_arr[x0, y0]) : Float64(field_arr[c, x0, y0])
                v10 = is_scalar ? Float64(field_arr[x1, y0]) : Float64(field_arr[c, x1, y0])
                v01 = is_scalar ? Float64(field_arr[x0, y1]) : Float64(field_arr[c, x0, y1])
                v11 = is_scalar ? Float64(field_arr[x1, y1]) : Float64(field_arr[c, x1, y1])
                out[k, c] = (v00 * (1.0 - wx) + v10 * wx) * (1.0 - wy) + (v01 * (1.0 - wx) + v11 * wx) * wy
            end
        else
            x0 = clamp(floor(Int, vox1[1]), 1, dims[1]); x1 = min(x0 + 1, dims[1]); wx = vox1[1] - x0
            y0 = clamp(floor(Int, vox1[2]), 1, dims[2]); y1 = min(y0 + 1, dims[2]); wy = vox1[2] - y0
            z0 = clamp(floor(Int, vox1[3]), 1, dims[3]); z1 = min(z0 + 1, dims[3]); wz = vox1[3] - z0
            for c in 1:C
                v000 = is_scalar ? Float64(field_arr[x0, y0, z0]) : Float64(field_arr[c, x0, y0, z0])
                v100 = is_scalar ? Float64(field_arr[x1, y0, z0]) : Float64(field_arr[c, x1, y0, z0])
                v010 = is_scalar ? Float64(field_arr[x0, y1, z0]) : Float64(field_arr[c, x0, y1, z0])
                v110 = is_scalar ? Float64(field_arr[x1, y1, z0]) : Float64(field_arr[c, x1, y1, z0])
                v001 = is_scalar ? Float64(field_arr[x0, y0, z1]) : Float64(field_arr[c, x0, y0, z1])
                v101 = is_scalar ? Float64(field_arr[x1, y0, z1]) : Float64(field_arr[c, x1, y0, z1])
                v011 = is_scalar ? Float64(field_arr[x0, y1, z1]) : Float64(field_arr[c, x0, y1, z1])
                v111 = is_scalar ? Float64(field_arr[x1, y1, z1]) : Float64(field_arr[c, x1, y1, z1])
                c00 = v000 * (1.0 - wx) + v100 * wx
                c10 = v010 * (1.0 - wx) + v110 * wx
                c01 = v001 * (1.0 - wx) + v101 * wx
                c11 = v011 * (1.0 - wx) + v111 * wx
                out[k, c] = (c00 * (1.0 - wy) + c10 * wy) * (1.0 - wz) + (c01 * (1.0 - wy) + c11 * wy) * wz
            end
        end
    end
    return out
end

function _advected_mask_overlap(
    inst0::LesionInstance,
    inst1::LesionInstance,
    disp_mm::AbstractVector{Float64},
    src_sp, src_orig, dst_sp, dst_orig,
)::Tuple{Float64, Float64}
    (inst0.local_mask === nothing || inst1.local_mask === nothing) && return 0.0, 0.0
    D = ndims(inst0.local_mask)
    ndims(inst1.local_mask) != D && return 0.0, 0.0
    !all(d -> isapprox(src_sp[d], dst_sp[d]; rtol = 0.05), 1:D) && return 0.0, 0.0

    shift_vox = [round(Int, (src_orig[d] + disp_mm[d] - dst_orig[d]) / max(Float64(dst_sp[d]), 1e-6)) for d in 1:D]
    b0_start = [inst0.bbox[2d - 1] + shift_vox[d] for d in 1:D]
    b0_stop  = [inst0.bbox[2d]     + shift_vox[d] for d in 1:D]
    b1_start = [inst1.bbox[2d - 1] for d in 1:D]
    b1_stop  = [inst1.bbox[2d]     for d in 1:D]

    inter_start = [max(b0_start[d], b1_start[d]) for d in 1:D]
    inter_stop  = [min(b0_stop[d], b1_stop[d])   for d in 1:D]
    any(d -> inter_stop[d] < inter_start[d], 1:D) && return 0.0, 0.0

    r0 = ntuple(d -> (inter_start[d] - b0_start[d] + 1):(inter_stop[d] - b0_start[d] + 1), D)
    r1 = ntuple(d -> (inter_start[d] - b1_start[d] + 1):(inter_stop[d] - b1_start[d] + 1), D)
    ov = count(inst0.local_mask[r0...] .& inst1.local_mask[r1...])
    ov == 0 && return 0.0, 0.0
    min_v = Float64(max(1, min(inst0.voxel_count, inst1.voxel_count)))
    sum_v = Float64(max(1, inst0.voxel_count + inst1.voxel_count))
    return ov / min_v, 2.0 * ov / sum_v
end

function compute_appearance_similarity_matrix(
    src_instances::Vector{LesionInstance},
    dst_instances::Vector{LesionInstance},
    u_fwd_at_src_mm::Matrix{Float64};
    src_study::Union{Nothing, StudyVolumeData} = nothing,
    dst_study::Union{Nothing, StudyVolumeData} = nothing,
    device::String = "auto",
)::Tuple{Matrix{Float64}, Matrix{Float64}}
    M, N = length(src_instances), length(dst_instances)
    s_bar = zeros(Float64, M, N)
    containment = zeros(Float64, M, N)
    (M == 0 || N == 0 || src_study === nothing || dst_study === nothing) && return s_bar, containment

    same_family = src_study.family == dst_study.family
    v0 = src_study.structural_vol
    v1 = dst_study.structural_vol
    pts0 = reduce(vcat, [reshape(inst.centroid_mm, 1, :) for inst in src_instances])
    pts1 = reduce(vcat, [reshape(inst.centroid_mm, 1, :) for inst in dst_instances])

    f0_mind = nothing
    f1_mind = nothing
    if !same_family && v0 !== nothing && v1 !== nothing
        use_gpu = _should_use_cuda(device)
        n0, _ = _robust_normalize_3d(v0; is_ct = (src_study.family != "MRI"))
        n1, _ = _robust_normalize_3d(v1; is_ct = (dst_study.family != "MRI"))
        function _prep_mind(arr::Array{Float32, 3}, sp::NTuple{3, Float64})
            dims = size(arr)
            ext = ntuple(d -> (dims[d] - 1) * sp[d], 3)
            sh = ntuple(d -> clamp(round(Int, ext[d] / 3.0) + 1, 8, 144), 3)
            sp_out = ntuple(d -> ext[d] / Float64(max(sh[d] - 1, 1)), 3)
            res = _resample_3d_host(arr, sh)
            m4 = compute_mind_ssc(res; radius = 1, dilation = 2, use_gpu = use_gpu) # (X, Y, Z, 6)
            return permutedims(m4, (4, 1, 2, 3)), sp_out
        end
        m0_4, msp0 = _prep_mind(n0, src_study.spacing_mm)
        m1_4, msp1 = _prep_mind(n1, dst_study.spacing_mm)
        f0_mind = _sample_field_at_points_mm(m0_4, pts0, msp0, src_study.origin_mm)
        f1_mind = _sample_field_at_points_mm(m1_4, pts1, msp1, dst_study.origin_mm)
    end

    zncc_mat = nothing
    if same_family && v0 !== nothing && v1 !== nothing
        hw = 4
        patch_len = (2 * hw + 1)^3
        function _extract_norm_patches(vol::Array{Float32, 3}, pts::Matrix{Float64}, sp, orig)
            K = size(pts, 1)
            P = zeros(Float64, K, patch_len)
            val = falses(K)
            sh = size(vol)
            for k in 1:K
                ck = ntuple(d -> round(Int, (pts[k, d] - orig[d]) / max(sp[d], 1e-6)) + 1, 3)
                any(d -> ck[d] - hw < 1 || ck[d] + hw > sh[d], 1:3) && continue
                patch = Float64.(vec(vol[(ck[1]-hw):(ck[1]+hw), (ck[2]-hw):(ck[2]+hw), (ck[3]-hw):(ck[3]+hw)]))
                patch .-= mean(patch)
                nrm = norm(patch)
                if nrm >= 1e-6
                    P[k, :] = patch ./ nrm
                    val[k] = true
                end
            end
            return P, val
        end
        P0, val0 = _extract_norm_patches(v0, pts0, src_study.spacing_mm, src_study.origin_mm)
        P1, val1 = _extract_norm_patches(v1, pts1, dst_study.spacing_mm, dst_study.origin_mm)
        raw_z = clamp.(0.5 .* (P0 * P1' .+ 1.0), 0.0, 1.0)
        zncc_mat = [val0[i] && val1[j] ? raw_z[i, j] : 0.5 for i in 1:M, j in 1:N]
    end

    for (i, inst0) in enumerate(src_instances)
        disp_i = @view u_fwd_at_src_mm[i, :]
        for (j, inst1) in enumerate(dst_instances)
            cont_ij, dice_ij = _advected_mask_overlap(
                inst0, inst1, disp_i,
                src_study.spacing_mm, src_study.origin_mm,
                dst_study.spacing_mm, dst_study.origin_mm,
            )
            containment[i, j] = cont_ij
            ov_score = 0.65 * cont_ij + 0.35 * dice_ij
            if same_family
                zncc_ij = zncc_mat !== nothing ? zncc_mat[i, j] : 0.5
                if inst0.suv_max > 0.0 && inst1.suv_max > 0.0
                    suv_sim = exp(-abs(log((inst0.suv_max + 1.0) / (inst1.suv_max + 1.0))) / 1.5)
                    s_bar[i, j] = clamp(0.45 * zncc_ij + 0.25 * suv_sim + 0.30 * ov_score, 0.0, 1.0)
                else
                    s_bar[i, j] = clamp(0.65 * zncc_ij + 0.35 * ov_score, 0.0, 1.0)
                end
            else
                mind_cos = 0.5
                if f0_mind !== nothing && f1_mind !== nothing
                    v_a = @view f0_mind[i, :]; v_b = @view f1_mind[j, :]
                    na = norm(v_a); nb = norm(v_b)
                    if na > 1e-6 && nb > 1e-6
                        mind_cos = clamp(dot(v_a, v_b) / (na * nb), 0.0, 1.0)
                    end
                end
                s_bar[i, j] = clamp(0.40 * mind_cos + 0.60 * ov_score, 0.0, 1.0)
            end
        end
    end
    return s_bar, containment
end

function build_cost_matrix_4a(
    src_instances::Vector{LesionInstance},
    dst_instances::Vector{LesionInstance},
    u_fwd_mm::AbstractArray{<:Real},
    grid_spacing_mm;
    grid_origin_mm = nothing,
    tau_fwd::Union{Nothing, AbstractArray{<:Real}} = nothing,
    tau_inv::Union{Nothing, AbstractArray{<:Real}} = nothing,
    s_bar_matrix::Union{Nothing, Matrix{Float64}} = nothing,
    containment_matrix::Union{Nothing, Matrix{Float64}} = nothing,
    config::UOTTrackingConfig = UOTTrackingConfig(),
)
    M, N = length(src_instances), length(dst_instances)
    D = size(u_fwd_mm, 1)
    orig = grid_origin_mm === nothing ? zeros(Float64, D) : Float64[Float64(grid_origin_mm[d]) for d in 1:D]
    if M == 0 || N == 0
        empty = zeros(Float64, M, N)
        return empty, Dict{String, Any}("d_pull_mm" => empty, "tau_ij" => empty, "s_bar" => empty, "u_at_src_mm" => zeros(Float64, M, D))
    end

    pts0 = reduce(vcat, [reshape(inst.centroid_mm[1:D], 1, D) for inst in src_instances])
    pts1 = reduce(vcat, [reshape(inst.centroid_mm[1:D], 1, D) for inst in dst_instances])
    u_at_src = _sample_field_at_points_mm(u_fwd_mm, pts0, grid_spacing_mm, orig)
    x_hat = pts0 .+ u_at_src

    t0 = tau_fwd !== nothing ? clamp.(vec(_sample_field_at_points_mm(tau_fwd, pts0, grid_spacing_mm, orig)), 0.0, 1.0) : ones(Float64, M)
    tau_ij = if tau_inv !== nothing
        t1 = clamp.(vec(_sample_field_at_points_mm(tau_inv, pts1, grid_spacing_mm, orig)), 0.0, 1.0)
        0.5 .* (t0 .+ t1')
    elseif tau_fwd !== nothing
        repeat(t0, 1, N)
    else
        ones(Float64, M, N)
    end

    s_bar = s_bar_matrix === nothing ? zeros(Float64, M, N) : clamp.(s_bar_matrix, 0.0, 1.0)
    cont  = containment_matrix === nothing ? zeros(Float64, M, N) : clamp.(containment_matrix, 0.0, 1.0)

    d_eff_mm = zeros(Float64, M, N)
    cost = zeros(Float64, M, N)
    inv_l0 = 1.0 / max(config.l_0_mm, 1e-6)
    @inbounds for i in 1:M, j in 1:N
        d2 = 0.0
        for d in 1:D
            df = x_hat[i, d] - pts1[j, d]
            d2 += df * df
        end
        deff = sqrt(d2) * (1.0 - 0.85 * cont[i, j])
        d_eff_mm[i, j] = deff
        d_pull = (deff * inv_l0)^2
        denom_sim = max(1e-3, 1.0 - config.w_S * s_bar[i, j])
        c_val = d_pull * (1.0 + config.w_R * (1.0 - tau_ij[i, j])) / denom_sim + config.eta * (1.0 - tau_ij[i, j])
        if config.organ_mismatch_penalty > 0.0
            c0 = src_instances[i].organ_category
            c1 = dst_instances[j].organ_category
            if c0 != "unknown" && c1 != "unknown" && c0 != c1 && cont[i, j] == 0.0
                c_val += config.organ_mismatch_penalty
            end
        end
        cost[i, j] = c_val
    end

    return cost, Dict{String, Any}("d_pull_mm" => d_eff_mm, "tau_ij" => tau_ij, "s_bar" => s_bar, "u_at_src_mm" => u_at_src)
end

# --- Matrix-free Formulation 4B Varadhan anisotropic heat-kernel geodesics ---

struct MatrixFreeVaradhanOperator{N}
    dims::NTuple{N, Int}
    weights::NTuple{N, Array{Float64, N}} # face weights along axis d (dims[d]-1 faces)
    diag_A::Array{Float64, N}            # I + t * sum incident weights
    t_diff::Float64
end

function _build_matrix_free_varadhan_op(
    u_mm::Array{Float64},
    tau_slide::Array{Float64, N},
    sp::Vector{Float64},
    t_diff::Float64;
    l_ref_mm::Float64 = 6.0,
    gamma_cond::Float64 = 1.2,
    sigma_shear_mm::Float64 = 13.0,
)::MatrixFreeVaradhanOperator{N} where {N}
    dims = size(tau_slide)
    inv_lref2 = 1.0 / max(l_ref_mm * l_ref_mm, 1e-8)
    use_barrier = sigma_shear_mm < 1e6
    inv_shear2 = use_barrier ? (1.0 / max(sigma_shear_mm * sigma_shear_mm, 1e-8)) : 0.0

    diag_A = ones(Float64, dims)
    w_tuple = ntuple(N) do ax
        w_dims = ntuple(d -> d == ax ? max(0, dims[ax] - 1) : dims[d], N)
        w_arr = zeros(Float64, w_dims)
        dims[ax] <= 1 && return w_arr
        inv_sp2 = 1.0 / max(sp[ax] * sp[ax], 1e-8)
        u_ax = selectdim(u_mm, 1, ax)
        k_dd = 1.0 .+ gamma_cond .* tau_slide .* (u_ax .* u_ax) .* inv_lref2

        @inbounds for idx in CartesianIndices(w_dims)
            p_tup = Tuple(idx)
            q_tup = Base.setindex(p_tup, p_tup[ax] + 1, ax)
            b_pq = 1.0
            if use_barrier
                du2 = 0.0
                for c in 1:N
                    df = u_mm[c, p_tup...] - u_mm[c, q_tup...]
                    du2 += df * df
                end
                b_pq = exp(-min(du2 * inv_shear2, 50.0))
            end
            w_pq = b_pq * 0.5 * (k_dd[p_tup...] + k_dd[q_tup...]) * inv_sp2
            w_arr[idx] = w_pq
            inc = t_diff * w_pq
            diag_A[p_tup...] += inc
            diag_A[q_tup...] += inc
        end
        return w_arr
    end
    return MatrixFreeVaradhanOperator{N}(dims, w_tuple, diag_A, t_diff)
end

function _apply_A!(y::Array{Float64, N}, op::MatrixFreeVaradhanOperator{N}, x::Array{Float64, N}) where {N}
    dims = op.dims
    t = op.t_diff
    @inbounds for i in eachindex(x)
        y[i] = op.diag_A[i] * x[i]
    end
    for ax in 1:N
        dims[ax] <= 1 && continue
        w_arr = op.weights[ax]
        @inbounds for idx in CartesianIndices(w_arr)
            p_tup = Tuple(idx)
            q_tup = Base.setindex(p_tup, p_tup[ax] + 1, ax)
            tw = t * w_arr[idx]
            y[p_tup...] -= tw * x[q_tup...]
            y[q_tup...] -= tw * x[p_tup...]
        end
    end
    return y
end

"""Solve matrix-free SPD system `(I + t L_K) h = e_{src_cart}` via Jacobi-PCG."""
function _solve_varadhan_pcg(
    op::MatrixFreeVaradhanOperator{N},
    src_cart::CartesianIndex{N};
    rtol::Float64 = 1e-11,
    max_iter::Int = 300,
)::Array{Float64, N} where {N}
    dims = op.dims
    x = zeros(Float64, dims)
    r = zeros(Float64, dims)
    r[src_cart] = 1.0
    inv_diag = 1.0 ./ max.(op.diag_A, 1e-12)
    z = inv_diag .* r
    p = copy(z)
    Ap = zeros(Float64, dims)
    rz_old = dot(r, z)

    for _ in 1:max_iter
        _apply_A!(Ap, op, p)
        denom = max(dot(p, Ap), 1e-300)
        alpha = rz_old / denom
        @inbounds for i in eachindex(x)
            x[i] += alpha * p[i]
            r[i] -= alpha * Ap[i]
        end
        norm(r) <= rtol && break
        @inbounds for i in eachindex(z)
            z[i] = inv_diag[i] * r[i]
        end
        rz_new = dot(r, z)
        beta = rz_new / max(rz_old, 1e-300)
        @inbounds for i in eachindex(p)
            p[i] = z[i] + beta * p[i]
        end
        rz_old = rz_new
    end
    @inbounds for i in eachindex(x)
        x[i] = max(x[i], 1e-300)
    end
    return x
end

function build_cost_matrix_4b(
    src_points_mm::Matrix{Float64},
    dst_points_mm::Matrix{Float64},
    u_fwd_mm::AbstractArray{<:Real},
    tau_slide::AbstractArray{<:Real},
    grid_spacing_mm;
    grid_origin_mm = nothing,
    config::UOTTrackingConfig = UOTTrackingConfig(),
    diffusion_time_mm2::Union{Nothing, Float64} = nothing,
    exact_grid::Bool = false,
)::Tuple{Matrix{Float64}, Matrix{Float64}}
    M, N_pts = size(src_points_mm, 1), size(dst_points_mm, 1)
    if M == 0 || N_pts == 0
        empty = zeros(Float64, M, N_pts)
        return empty, empty
    end
    D = size(u_fwd_mm, 1)
    in_shape = size(u_fwd_mm)[2:end]
    sp_in = Float64[Float64(grid_spacing_mm[d]) for d in 1:D]
    orig_in = grid_origin_mm === nothing ? zeros(Float64, D) : Float64[Float64(grid_origin_mm[d]) for d in 1:D]

    local u_work::Array{Float64}
    local tau_work::Array{Float64, D}
    local sp_work::Vector{Float64}
    local orig_work::Vector{Float64}

    if exact_grid || prod(in_shape) <= config.varadhan_max_nodes
        u_work = Float64.(u_fwd_mm)
        tau_work = Float64.(tau_slide)
        sp_work = copy(sp_in)
        orig_work = copy(orig_in)
    else
        all_pts = vcat(src_points_mm[:, 1:D], dst_points_mm[:, 1:D])
        p_min = [max(orig_in[d], minimum(@view all_pts[:, d]) - config.varadhan_pad_mm) for d in 1:D]
        grid_max = [orig_in[d] + (in_shape[d] - 1) * sp_in[d] for d in 1:D]
        p_max = [min(grid_max[d], maximum(@view all_pts[:, d]) + config.varadhan_pad_mm) for d in 1:D]
        ext = [max(p_max[d] - p_min[d], sp_in[d] * 4.0) for d in 1:D]

        target_sp = max(config.varadhan_grid_mm, minimum(sp_in))
        est_nodes = prod(max(4.0, ext[d] / target_sp + 1.0) for d in 1:D)
        if est_nodes > config.varadhan_max_nodes
            target_sp *= (est_nodes / Float64(config.varadhan_max_nodes))^(1.0 / Float64(D))
        end
        w_shape = ntuple(d -> max(6, round(Int, ext[d] / target_sp) + 1), D)
        sp_work = [ext[d] / Float64(max(w_shape[d] - 1, 1)) for d in 1:D]
        orig_work = p_min

        n_w = prod(w_shape)
        query_pts = Matrix{Float64}(undef, n_w, D)
        k = 1
        for ci in CartesianIndices(w_shape)
            t = Tuple(ci)
            for d in 1:D
                query_pts[k, d] = orig_work[d] + (t[d] - 1) * sp_work[d]
            end
            k += 1
        end
        u_samp = _sample_field_at_points_mm(u_fwd_mm, query_pts, sp_in, orig_in)
        tau_samp = _sample_field_at_points_mm(tau_slide, query_pts, sp_in, orig_in)
        u_work = permutedims(reshape(u_samp, w_shape..., D), (D + 1, (1:D)...))
        tau_work = clamp.(reshape(tau_samp[:, 1], w_shape...), 0.0, 1.0)
    end

    w_shape = size(tau_work)
    t_diff = diffusion_time_mm2 !== nothing ? Float64(diffusion_time_mm2) : (2.5 * maximum(sp_work))^2
    op = _build_matrix_free_varadhan_op(
        u_work, tau_work, sp_work, t_diff;
        l_ref_mm = config.l_ref_mm,
        gamma_cond = config.gamma_cond,
        sigma_shear_mm = config.sigma_shear_mm,
    )

    function _pts_to_carts(pts::Matrix{Float64})
        K = size(pts, 1)
        out = Vector{CartesianIndex{D}}(undef, K)
        for k in 1:K
            tup = ntuple(d -> clamp(round(Int, (pts[k, d] - orig_work[d]) / max(sp_work[d], 1e-6)) + 1, 1, w_shape[d]), D)
            out[k] = CartesianIndex(tup)
        end
        return out
    end

    src_carts = _pts_to_carts(src_points_mm)
    dst_carts = _pts_to_carts(dst_points_mm)

    h_cache = Dict{CartesianIndex{D}, Array{Float64, D}}()
    for sc in unique(src_carts)
        h_cache[sc] = _solve_varadhan_pcg(op, sc)
    end

    d_varadhan = zeros(Float64, M, N_pts)
    for i in 1:M
        sc = src_carts[i]
        h_vec = h_cache[sc]
        h_self = max(h_vec[sc], 1e-300)
        for j in 1:N_pts
            ratio = clamp(h_vec[dst_carts[j]] / h_self, 1e-300, 1.0)
            d_varadhan[i, j] = sqrt(max(0.0, -4.0 * t_diff * log(ratio)))
        end
    end

    cost_4b = (d_varadhan ./ max(config.l_0_mm, 1e-6)).^2
    return cost_4b, d_varadhan
end

function build_cost_matrix_hybrid(cost_4a::Matrix{Float64}, cost_4b::Matrix{Float64}; alpha_4b::Float64 = 0.25)::Matrix{Float64}
    a = clamp(alpha_4b, 0.0, 1.0)
    return (1.0 - a) .* cost_4a .+ a .* cost_4b
end

# =============================================================================
# Step 5: Asymmetric Marginal Calibration, Log-Sinkhorn & FUGW Solvers
# =============================================================================

function calibrate_asymmetric_marginals(
    src_instances::Vector{LesionInstance},
    dst_instances::Vector{LesionInstance};
    src_modality::String = "PET",
    dst_modality::String = "PET",
    config::UOTTrackingConfig = UOTTrackingConfig(),
)::Tuple{Float64, Float64, Float64}
    v0 = sum(inst.volume_mm3 for inst in src_instances; init = 0.0)
    v1 = sum(inst.volume_mm3 for inst in dst_instances; init = 0.0)
    rho_vol = (v0 > 0.0 && v1 > 0.0) ? (v1 / max(v0, 1e-3)) : 1.0

    if config.lam_override !== nothing && config.mu_override !== nothing
        return Float64(config.lam_override), Float64(config.mu_override), rho_vol
    end

    lam = config.rho_base
    mu = config.rho_base
    if !isempty(src_instances) && !isempty(dst_instances)
        burden_scale = clamp(rho_vol, 0.25, 4.0)^0.20
        lam *= burden_scale
        mu /= burden_scale
    end

    s_mod = uppercase(src_modality)
    d_mod = uppercase(dst_modality)
    if s_mod == "CT" && (d_mod in FUNCTIONAL_MODALITIES)
        lam *= 0.70; mu *= 1.30
    elseif (s_mod in FUNCTIONAL_MODALITIES) && d_mod == "CT"
        lam *= 1.30; mu *= 0.70
    elseif (s_mod in ("PET", "CT", "SPECT")) && (d_mod in MRI_MODALITIES)
        lam *= 0.80; mu *= 1.30
    elseif (s_mod in MRI_MODALITIES) && (d_mod in ("PET", "CT", "SPECT"))
        lam *= 1.30; mu *= 0.80
    end

    config.lam_override !== nothing && (lam = Float64(config.lam_override))
    config.mu_override  !== nothing && (mu  = Float64(config.mu_override))
    return lam, mu, rho_vol
end

@inline function _logsumexp_row(K::Matrix{Float64}, log_v::Vector{Float64}, i::Int)::Float64
    N = size(K, 2)
    m = -Inf
    @inbounds for j in 1:N
        val = K[i, j] + log_v[j]
        val > m && (m = val)
    end
    !isfinite(m) && return -Inf
    s = 0.0
    @inbounds for j in 1:N
        s += exp((K[i, j] + log_v[j]) - m)
    end
    return m + log(s)
end

@inline function _logsumexp_col(K::Matrix{Float64}, log_u::Vector{Float64}, j::Int)::Float64
    M = size(K, 1)
    m = -Inf
    @inbounds for i in 1:M
        val = K[i, j] + log_u[i]
        val > m && (m = val)
    end
    !isfinite(m) && return -Inf
    s = 0.0
    @inbounds for i in 1:M
        s += exp((K[i, j] + log_u[i]) - m)
    end
    return m + log(s)
end

"""
    solve_uot_sinkhorn_log(a, b, cost_matrix; lam=2.0, mu=2.0, eps=0.1, max_iter=500, tol=1e-7) -> Matrix{Float64}

Exact log-domain stabilized generalized Sinkhorn solver for entropic KL-UOT matching Python.
"""
function solve_uot_sinkhorn_log(
    a::AbstractVector{<:Real},
    b::AbstractVector{<:Real},
    cost_matrix::AbstractMatrix{<:Real};
    lam::Float64 = 2.0,
    mu::Float64 = 2.0,
    eps::Float64 = 0.1,
    max_iter::Int = 500,
    tol::Float64 = 1e-7,
)::Matrix{Float64}
    M, N = length(a), length(b)
    (M == 0 || N == 0) && return zeros(Float64, M, N)
    size(cost_matrix) == (M, N) || throw(ArgumentError("Cost shape $(size(cost_matrix)) != ($M, $N)"))

    eps_safe = max(eps, 1e-6)
    f1 = lam / (lam + eps_safe)
    f2 = mu  / (mu  + eps_safe)

    log_a = log.(max.(Float64.(a), 1e-30))
    log_b = log.(max.(Float64.(b), 1e-30))
    log_K = .-clamp.(Float64.(cost_matrix), -1e6, 1e6) ./ eps_safe

    log_u = zeros(Float64, M)
    log_v = zeros(Float64, N)
    prev_u = zeros(Float64, M)

    for _ in 1:max_iter
        copyto!(prev_u, log_u)
        @inbounds for i in 1:M
            log_u[i] = f1 * (log_a[i] - _logsumexp_row(log_K, log_v, i))
        end
        @inbounds for j in 1:N
            log_v[j] = f2 * (log_b[j] - _logsumexp_col(log_K, log_u, j))
        end
        max_diff = 0.0
        @inbounds for i in 1:M
            df = abs(log_u[i] - prev_u[i])
            df > max_diff && (max_diff = df)
        end
        max_diff < tol && break
    end

    gamma = Matrix{Float64}(undef, M, N)
    @inbounds for j in 1:N, i in 1:M
        g = exp(clamp(log_u[i] + log_K[i, j] + log_v[j], -700.0, 70.0))
        gamma[i, j] = isfinite(g) ? g : 0.0
    end
    return gamma
end

function solve_fugw_plan(
    src_instances::Vector{LesionInstance},
    dst_instances::Vector{LesionInstance};
    lam::Float64 = 2.0,
    mu::Float64 = 2.0,
    eps::Float64 = 0.1,
    alpha_fugw::Float64 = 0.45,
    s_bar_matrix::Union{Nothing, Matrix{Float64}} = nothing,
    config::UOTTrackingConfig = UOTTrackingConfig(),
)::Tuple{Matrix{Float64}, Matrix{Float64}}
    M, N = length(src_instances), length(dst_instances)
    if M == 0 || N == 0
        empty = zeros(Float64, M, N)
        return empty, empty
    end

    D = length(src_instances[1].centroid_mm)
    a = Float64[inst.mass for inst in src_instances]
    b = Float64[inst.mass for inst in dst_instances]
    pts0 = reduce(vcat, [reshape(inst.centroid_mm, 1, D) for inst in src_instances])
    pts1 = reduce(vcat, [reshape(inst.centroid_mm, 1, D) for inst in dst_instances])

    D0_raw = [norm(@view(pts0[i, :]) .- @view(pts0[k, :])) for i in 1:M, k in 1:M]
    D1_raw = [norm(@view(pts1[j, :]) .- @view(pts1[l, :])) for j in 1:N, l in 1:N]
    nz_dists = vcat(D0_raw[D0_raw .> 0.0], D1_raw[D1_raw .> 0.0])
    d_scale = max(isempty(nz_dists) ? config.l_0_mm : median(nz_dists), config.l_0_mm, 10.0)
    D0 = D0_raw ./ d_scale
    D1 = D1_raw ./ d_scale

    # Cranio-caudal Z index: dim 3 in 3D Julia (x,y,z), dim 1 in 2D phantom (z,x)
    z_idx = D == 3 ? 3 : 1
    z0 = pts0[:, z_idx]
    z1 = pts1[:, z_idx]
    z_span = max(maximum(z0) - minimum(z0), maximum(z1) - minimum(z1), 50.0)
    z0_rel = M > 1 ? (z0 .- mean(z0)) ./ z_span : zeros(Float64, M)
    z1_rel = N > 1 ? (z1 .- mean(z1)) ./ z_span : zeros(Float64, N)

    F_mat = zeros(Float64, M, N)
    for (i, inst0) in enumerate(src_instances), (j, inst1) in enumerate(dst_instances)
        rad_diff = abs(inst0.radius_mm - inst1.radius_mm) / max(inst0.radius_mm + inst1.radius_mm, 1e-3)
        vol_diff = 0.25 * abs(log((inst0.volume_mm3 + 1.0) / (inst1.volume_mm3 + 1.0)))
        z_diff = (M > 1 && N > 1) ? abs(z0_rel[i] - z1_rel[j]) : 0.0
        org_pen = (inst0.organ_category != "unknown" && inst1.organ_category != "unknown" && inst0.organ_category != inst1.organ_category) ? 1.5 : 0.0
        sim_term = s_bar_matrix !== nothing ? (1.0 - s_bar_matrix[i, j]) : 0.5
        F_mat[i, j] = 1.2 * rad_diff + vol_diff + 0.8 * z_diff + 0.8 * sim_term + org_pen
    end

    gamma = solve_uot_sinkhorn_log(a, b, F_mat; lam = lam, mu = mu, eps = eps, max_iter = config.max_sinkhorn_iter, tol = config.sinkhorn_tol)
    alpha = (M > 1 && N > 1) ? clamp(alpha_fugw, 0.0, 1.0) : 0.0
    C_eff = copy(F_mat)

    D0_sq = D0 .* D0
    D1_sq = D1 .* D1
    for _ in 1:config.fugw_outer_iters
        m_pi = sum(gamma)
        (m_pi < 1e-10 || alpha == 0.0) && break
        row_marg = vec(sum(gamma; dims = 2))
        col_marg = vec(sum(gamma; dims = 1))
        L_gw = ((D0_sq * row_marg) .+ (D1_sq * col_marg)' .- 2.0 .* (D0 * gamma * D1'))
        L_gw .= max.(0.0, L_gw) ./ m_pi
        C_eff = (1.0 - alpha) .* F_mat .+ alpha .* L_gw
        gamma_next = solve_uot_sinkhorn_log(a, b, C_eff; lam = lam, mu = mu, eps = eps, max_iter = config.max_sinkhorn_iter, tol = config.sinkhorn_tol)
        diff_inf = maximum(abs.(gamma_next .- gamma))
        gamma = 0.5 .* gamma .+ 0.5 .* gamma_next
        diff_inf < 1e-6 && break
    end

    return gamma, C_eff
end

# =============================================================================
# Step 6: Lineage Pruning, Longitudinal/Cross-Modality Chaining & JSON Export
# =============================================================================

function prune_transport_plan_to_lineage(
    gamma::Matrix{Float64},
    cost_matrix::Matrix{Float64},
    src_instances::Vector{LesionInstance},
    dst_instances::Vector{LesionInstance};
    tau_row::Float64 = 0.25,
    tau_col::Float64 = 0.25,
    tau_min::Float64 = 0.04,
    tau_ij_matrix::Union{Nothing, Matrix{Float64}} = nothing,
    d_pull_mm_matrix::Union{Nothing, Matrix{Float64}} = nothing,
    d_varadhan_mm_matrix::Union{Nothing, Matrix{Float64}} = nothing,
    s_bar_matrix::Union{Nothing, Matrix{Float64}} = nothing,
)::Tuple{Vector{LineageEdge}, Dict{String, String}, Dict{String, String}}
    M, N = length(src_instances), length(dst_instances)
    src_events = Dict{String, String}()
    dst_events = Dict{String, String}()

    if M == 0 || N == 0
        for inst0 in src_instances
            src_events[inst0.instance_id] = "DIS"
        end
        for inst1 in dst_instances
            dst_events[inst1.instance_id] = "APP"
        end
        return LineageEdge[], src_events, dst_events
    end

    row_max = maximum(gamma; dims = 2)
    col_max = maximum(gamma; dims = 1)
    a_masses = [inst.mass for inst in src_instances]
    b_masses = [inst.mass for inst in dst_instances]

    adj = falses(M, N)
    @inbounds for i in 1:M, j in 1:N
        min_pm = min(a_masses[i], b_masses[j])
        base_fl = min(tau_min, 0.35 * min_pm)
        eff_fl = max(base_fl, 0.22 * min_pm, 1e-8)
        if gamma[i, j] >= tau_row * row_max[i, 1] &&
           gamma[i, j] >= tau_col * col_max[1, j] &&
           gamma[i, j] >= eff_fl
            adj[i, j] = true
        end
    end

    out_deg = vec(sum(adj; dims = 2))
    in_deg = vec(sum(adj; dims = 1))

    for (i, inst0) in enumerate(src_instances)
        if out_deg[i] == 0
            src_events[inst0.instance_id] = "DIS"
        elseif out_deg[i] >= 2
            src_events[inst0.instance_id] = "SPLIT"
        else
            j_only = argmax(adj[i, :])
            src_events[inst0.instance_id] = in_deg[j_only] >= 2 ? "MERGE" : "CONT"
        end
    end

    for (j, inst1) in enumerate(dst_instances)
        if in_deg[j] == 0
            dst_events[inst1.instance_id] = "APP"
        elseif in_deg[j] >= 2
            dst_events[inst1.instance_id] = "MERGE"
        else
            i_only = argmax(adj[:, j])
            dst_events[inst1.instance_id] = out_deg[i_only] >= 2 ? "SPLIT" : "CONT"
        end
    end

    edges = LineageEdge[]
    for (i, inst0) in enumerate(src_instances), (j, inst1) in enumerate(dst_instances)
        !adj[i, j] && continue
        ev = out_deg[i] >= 2 ? "SPLIT" : (in_deg[j] >= 2 ? "MERGE" : "CONT")
        d_vol_pct = 100.0 * (inst1.volume_mm3 - inst0.volume_mm3) / max(inst0.volume_mm3, 1e-6)
        d_suv_pct = (inst0.suv_max > 0.0 && inst1.suv_max > 0.0) ?
            100.0 * (inst1.suv_max - inst0.suv_max) / max(inst0.suv_max, 1e-6) : nothing
        push!(edges, LineageEdge(
            i, j, inst0.instance_id, inst1.instance_id,
            inst0.segment_int, inst1.segment_int, ev,
            gamma[i, j], cost_matrix[i, j],
            tau_ij_matrix !== nothing ? tau_ij_matrix[i, j] : 1.0,
            d_pull_mm_matrix !== nothing ? d_pull_mm_matrix[i, j] : 0.0,
            d_varadhan_mm_matrix !== nothing ? d_varadhan_mm_matrix[i, j] : nothing,
            s_bar_matrix !== nothing ? s_bar_matrix[i, j] : 0.0,
            d_vol_pct, d_suv_pct,
        ))
    end

    return edges, src_events, dst_events
end

function track_pair_uot(
    src_study::StudyVolumeData,
    dst_study::StudyVolumeData;
    config::UOTTrackingConfig = UOTTrackingConfig(),
    pair_category::String = "longitudinal",
    fallback_anatomy_study::Union{Nothing, StudyVolumeData} = nothing,
)::PairTrackingResult
    src_insts = src_study.instances
    dst_insts = dst_study.instances
    M, N = length(src_insts), length(dst_insts)

    pair_id = "s$(src_study.study_idx)($(src_study.modality)_tp$(src_study.tp))->s$(dst_study.study_idx)($(dst_study.modality)_tp$(dst_study.tp))"
    lam, mu, rho_vol = calibrate_asymmetric_marginals(
        src_insts, dst_insts;
        src_modality = src_study.modality,
        dst_modality = dst_study.modality,
        config = config,
    )

    if M == 0 || N == 0
        empty = zeros(Float64, M, N)
        edges, src_ev, dst_ev = prune_transport_plan_to_lineage(
            empty, empty, src_insts, dst_insts;
            tau_row = config.tau_row, tau_col = config.tau_col, tau_min = config.tau_min,
        )
        return PairTrackingResult(
            pair_id, pair_category, src_study.study_idx, dst_study.study_idx,
            src_study.tp, dst_study.tp, src_study.modality, dst_study.modality,
            src_study.lesion_node_name, dst_study.lesion_node_name,
            config.cost_mode, "skipped_empty", 0.0, lam, mu, rho_vol, 1.0, 0.0, 1.0,
            empty, empty, edges,
            [inst.instance_id for inst in src_insts if get(src_ev, inst.instance_id, "") == "DIS"],
            [inst.instance_id for inst in dst_insts if get(dst_ev, inst.instance_id, "") == "APP"],
            src_ev, dst_ev,
        )
    end

    cost_mode = lowercase(strip(config.cost_mode))
    if cost_mode == "fugw"
        zeros_u = zeros(Float64, M, 3)
        s_bar, _ = compute_appearance_similarity_matrix(src_insts, dst_insts, zeros_u; src_study = src_study, dst_study = dst_study, device = config.device)
        gamma, cost_mat = solve_fugw_plan(src_insts, dst_insts; lam = lam, mu = mu, eps = config.eps_sinkhorn, alpha_fugw = config.alpha_fugw, s_bar_matrix = s_bar, config = config)
        edges, src_ev, dst_ev = prune_transport_plan_to_lineage(gamma, cost_mat, src_insts, dst_insts; tau_row = config.tau_row, tau_col = config.tau_col, tau_min = config.tau_min, s_bar_matrix = s_bar)
        return PairTrackingResult(
            pair_id, pair_category, src_study.study_idx, dst_study.study_idx,
            src_study.tp, dst_study.tp, src_study.modality, dst_study.modality,
            src_study.lesion_node_name, dst_study.lesion_node_name,
            "fugw", "none(fugw)", 0.0, lam, mu, rho_vol, 1.0, 0.0, 1.0,
            cost_mat, gamma, edges,
            [inst.instance_id for inst in src_insts if get(src_ev, inst.instance_id, "") == "DIS"],
            [inst.instance_id for inst in dst_insts if get(dst_ev, inst.instance_id, "") == "APP"],
            src_ev, dst_ev,
        )
    end

    disp_data = estimate_displacement_field(
        src_study.structural_vol, dst_study.structural_vol, src_study.spacing_mm;
        origin_mm = src_study.origin_mm, src_modality = src_study.modality, dst_modality = dst_study.modality, config = config,
    )

    src_anat = (src_study.anatomy_mask !== nothing && src_study.family != "MRI") ? src_study : fallback_anatomy_study
    dst_anat = (dst_study.anatomy_mask !== nothing && dst_study.family != "MRI") ? dst_study : src_anat

    kin_fwd = compute_kinematics_and_sliding_trust(
        disp_data.u_fwd_mm, disp_data.grid_spacing_mm;
        origin_mm = disp_data.grid_origin_mm,
        anatomy_mask = src_anat !== nothing ? src_anat.anatomy_mask : nothing,
        anatomy_labels = src_anat !== nothing ? src_anat.anatomy_labels : nothing,
        anatomy_spacing_mm = src_anat !== nothing ? src_anat.spacing_mm : nothing,
        anatomy_origin_mm = src_anat !== nothing ? src_anat.origin_mm : nothing,
        fixed_image = src_study.structural_vol,
        fixed_spacing_mm = src_study.spacing_mm,
        fixed_origin_mm = src_study.origin_mm,
        l_w_mm = config.l_w_mm, beta_L = config.beta_L, beta_J = config.beta_J, eps_J = config.eps_J,
    )
    kin_inv = compute_kinematics_and_sliding_trust(
        disp_data.u_inv_mm, disp_data.grid_spacing_mm;
        origin_mm = disp_data.grid_origin_mm,
        anatomy_mask = dst_anat !== nothing ? dst_anat.anatomy_mask : nothing,
        anatomy_labels = dst_anat !== nothing ? dst_anat.anatomy_labels : nothing,
        anatomy_spacing_mm = dst_anat !== nothing ? dst_anat.spacing_mm : nothing,
        anatomy_origin_mm = dst_anat !== nothing ? dst_anat.origin_mm : nothing,
        fixed_image = dst_study.structural_vol,
        fixed_spacing_mm = dst_study.spacing_mm,
        fixed_origin_mm = dst_study.origin_mm,
        l_w_mm = config.l_w_mm, beta_L = config.beta_L, beta_J = config.beta_J, eps_J = config.eps_J,
    )

    folding_frac = Float64(mean(kin_fwd.jacobian_det .<= 0.0f0))
    mean_jac = Float64(mean(kin_fwd.jacobian_det))
    mean_tau = Float64(mean(kin_fwd.tau_slide))

    if folding_frac > 0.25 || !all(isfinite, disp_data.u_fwd_mm)
        zeros_u = zeros(Float64, M, 3)
        s_bar, _ = compute_appearance_similarity_matrix(src_insts, dst_insts, zeros_u; src_study = src_study, dst_study = dst_study, device = config.device)
        gamma, cost_mat = solve_fugw_plan(src_insts, dst_insts; lam = lam, mu = mu, eps = config.eps_sinkhorn, alpha_fugw = config.alpha_fugw, s_bar_matrix = s_bar, config = config)
        edges, src_ev, dst_ev = prune_transport_plan_to_lineage(gamma, cost_mat, src_insts, dst_insts; tau_row = config.tau_row, tau_col = config.tau_col, tau_min = config.tau_min, s_bar_matrix = s_bar)
        return PairTrackingResult(
            pair_id, pair_category, src_study.study_idx, dst_study.study_idx,
            src_study.tp, dst_study.tp, src_study.modality, dst_study.modality,
            src_study.lesion_node_name, dst_study.lesion_node_name,
            "fugw_fallback", disp_data.backend_used, disp_data.elapsed_s, lam, mu, rho_vol,
            mean_jac, folding_frac, mean_tau, cost_mat, gamma, edges,
            [inst.instance_id for inst in src_insts if get(src_ev, inst.instance_id, "") == "DIS"],
            [inst.instance_id for inst in dst_insts if get(dst_ev, inst.instance_id, "") == "APP"],
            src_ev, dst_ev,
        )
    end

    pts0 = reduce(vcat, [reshape(inst.centroid_mm, 1, :) for inst in src_insts])
    pts1 = reduce(vcat, [reshape(inst.centroid_mm, 1, :) for inst in dst_insts])
    u_at_src = _sample_field_at_points_mm(disp_data.u_fwd_mm, pts0, disp_data.grid_spacing_mm, disp_data.grid_origin_mm)

    s_bar, containment = compute_appearance_similarity_matrix(src_insts, dst_insts, u_at_src; src_study = src_study, dst_study = dst_study, device = config.device)
    cost_4a, diag_4a = build_cost_matrix_4a(
        src_insts, dst_insts, disp_data.u_fwd_mm, disp_data.grid_spacing_mm;
        grid_origin_mm = disp_data.grid_origin_mm, tau_fwd = kin_fwd.tau_slide, tau_inv = kin_inv.tau_slide,
        s_bar_matrix = s_bar, containment_matrix = containment, config = config,
    )

    d_varadhan = nothing
    local cost_mat::Matrix{Float64}
    if cost_mode in ("4b", "hybrid")
        cost_4b, d_varadhan = build_cost_matrix_4b(
            pts0, pts1, disp_data.u_fwd_mm, kin_fwd.tau_slide, disp_data.grid_spacing_mm;
            grid_origin_mm = disp_data.grid_origin_mm, config = config,
        )
        cost_4b_adj = cost_4b .* ((1.0 .- 0.85 .* containment).^2)
        if cost_mode == "4b"
            denom_sim = max.(1e-3, 1.0 .- config.w_S .* s_bar)
            tau_ij = diag_4a["tau_ij"]
            cost_mat = cost_4b_adj .* (1.0 .+ config.w_R .* (1.0 .- tau_ij)) ./ denom_sim .+ config.eta .* (1.0 .- tau_ij)
        else
            cost_mat = build_cost_matrix_hybrid(cost_4a, cost_4b_adj; alpha_4b = config.hybrid_alpha_4b)
        end
    else
        cost_mat = cost_4a
    end

    a_masses = Float64[inst.mass for inst in src_insts]
    b_masses = Float64[inst.mass for inst in dst_insts]
    gamma = solve_uot_sinkhorn_log(a_masses, b_masses, cost_mat; lam = lam, mu = mu, eps = config.eps_sinkhorn, max_iter = config.max_sinkhorn_iter, tol = config.sinkhorn_tol)

    edges, src_ev, dst_ev = prune_transport_plan_to_lineage(
        gamma, cost_mat, src_insts, dst_insts;
        tau_row = config.tau_row, tau_col = config.tau_col, tau_min = config.tau_min,
        tau_ij_matrix = diag_4a["tau_ij"], d_pull_mm_matrix = diag_4a["d_pull_mm"],
        d_varadhan_mm_matrix = d_varadhan, s_bar_matrix = s_bar,
    )

    return PairTrackingResult(
        pair_id, pair_category, src_study.study_idx, dst_study.study_idx,
        src_study.tp, dst_study.tp, src_study.modality, dst_study.modality,
        src_study.lesion_node_name, dst_study.lesion_node_name,
        cost_mode, disp_data.backend_used, disp_data.elapsed_s, lam, mu, rho_vol,
        mean_jac, folding_frac, mean_tau, cost_mat, gamma, edges,
        [inst.instance_id for inst in src_insts if get(src_ev, inst.instance_id, "") == "DIS"],
        [inst.instance_id for inst in dst_insts if get(dst_ev, inst.instance_id, "") == "APP"],
        src_ev, dst_ev,
    )
end

function _mirror_mri_companion_result(ref_res::PairTrackingResult, src_study::StudyVolumeData, comp_study::StudyVolumeData)::PairTrackingResult
    pair_id = "s$(src_study.study_idx)($(src_study.modality)_tp$(src_study.tp))->s$(comp_study.study_idx)($(comp_study.modality)_tp$(comp_study.tp))"
    comp_by_seg_cc = Dict((inst.segment_int, inst.cc_idx) => (idx, inst) for (idx, inst) in enumerate(comp_study.instances))
    mirrored = LineageEdge[]
    dst_ev = Dict{String, String}()

    for e in ref_res.edges
        ref_target = nothing
        for (idx_c, inst_c) in enumerate(comp_study.instances)
            if inst_c.segment_int == e.dst_segment_int && idx_c == e.dst_idx
                ref_target = (idx_c, inst_c)
                break
            end
        end
        if ref_target === nothing
            ref_target = get(comp_by_seg_cc, (e.dst_segment_int, 1), nothing)
        end
        ref_target === nothing && continue
        dst_idx_new, dst_inst_new = ref_target
        push!(mirrored, LineageEdge(
            e.src_idx, dst_idx_new, e.src_instance_id, dst_inst_new.instance_id,
            e.src_segment_int, dst_inst_new.segment_int, e.event,
            e.transported_mass, e.cost, e.tau_slide, e.d_pull_mm, e.d_varadhan_mm,
            e.similarity, e.delta_vol_pct, e.delta_suv_max_pct,
        ))
        dst_ev[dst_inst_new.instance_id] = e.event
    end

    for inst_c in comp_study.instances
        !haskey(dst_ev, inst_c.instance_id) && (dst_ev[inst_c.instance_id] = "APP")
    end

    return PairTrackingResult(
        pair_id, "mri_companion_mirror", src_study.study_idx, comp_study.study_idx,
        src_study.tp, comp_study.tp, src_study.modality, comp_study.modality,
        src_study.lesion_node_name, comp_study.lesion_node_name,
        ref_res.cost_mode_used, "mirrored_from_T2", 0.0,
        ref_res.lam, ref_res.mu, ref_res.rho_vol,
        ref_res.mean_jacobian, ref_res.folding_fraction, ref_res.mean_tau_slide,
        copy(ref_res.cost_matrix), copy(ref_res.gamma_matrix), mirrored,
        copy(ref_res.disappearing_ids),
        [inst.instance_id for inst in comp_study.instances if get(dst_ev, inst.instance_id, "") == "APP"],
        copy(ref_res.src_events), dst_ev,
    )
end

function build_matches_json_from_lineage(studies::Vector{StudyVolumeData}, pair_results::Vector{PairTrackingResult})::Vector{Dict{String, Any}}
    seg_meta = Dict{Tuple{String, Int}, Dict{String, Any}}()

    for st in sort(studies; by = s -> (s.tp, s.study_idx))
        vol_by_seg = Dict{Int, Float64}()
        name_by_seg = Dict{Int, String}()
        for inst in st.instances
            vol_by_seg[inst.segment_int] = get(vol_by_seg, inst.segment_int, 0.0) + inst.volume_mm3
            if !haskey(name_by_seg, inst.segment_int)
                name_by_seg[inst.segment_int] = replace(inst.display_name, r"\s*\[CC\d+\]$" => "")
            end
        end
        fam_rank = st.family == "PET_CT" ? 0 : (st.family == "SPECT_CT" ? 1 : 2)
        for seg_int in sort!(collect(keys(vol_by_seg)))
            key = (st.lesion_node_name, seg_int)
            if !haskey(seg_meta, key)
                seg_meta[key] = Dict{String, Any}(
                    "name" => st.lesion_node_name,
                    "segment_int" => seg_int,
                    "lesion" => name_by_seg[seg_int],
                    "volume_mm3" => round(vol_by_seg[seg_int]; digits = 2),
                    "order" => (st.tp, fam_rank, st.study_idx, seg_int),
                )
            end
        end
    end

    parent_uf = Dict{Tuple{String, Int}, Tuple{String, Int}}(k => k for k in keys(seg_meta))
    function _find(x::Tuple{String, Int})::Tuple{String, Int}
        while parent_uf[x] != x
            parent_uf[x] = parent_uf[parent_uf[x]]
            x = parent_uf[x]
        end
        return x
    end
    function _union(a::Tuple{String, Int}, b::Tuple{String, Int})
        ra, rb = _find(a), _find(b)
        ra == rb && return
        if seg_meta[ra]["order"] <= seg_meta[rb]["order"]
            parent_uf[rb] = ra
        else
            parent_uf[ra] = rb
        end
    end

    edge_info_by_dst = Dict{Tuple{String, Int}, Dict{String, Any}}()
    for pres in pair_results, e in pres.edges
        k_src = (pres.src_lesion_node, e.src_segment_int)
        k_dst = (pres.dst_lesion_node, e.dst_segment_int)
        (k_src == k_dst || !haskey(seg_meta, k_src) || !haskey(seg_meta, k_dst)) && continue
        _union(k_src, k_dst)
        mtype = "UOT_$(e.event)"
        prev = get(edge_info_by_dst, k_dst, nothing)
        if prev === nothing || e.transported_mass > prev["transported_mass"]
            edge_info_by_dst[k_dst] = Dict{String, Any}(
                "match_type" => mtype,
                "transported_mass" => round(e.transported_mass; digits = 4),
                "tau_slide" => round(e.tau_slide; digits = 4),
            )
        end
    end

    clusters = Dict{Tuple{String, Int}, Vector{Tuple{String, Int}}}()
    for k in keys(seg_meta)
        rk = _find(k)
        push!(get!(clusters, rk, Tuple{String, Int}[]), k)
    end

    ordered_roots = sort!(collect(keys(clusters)); by = rk -> seg_meta[rk]["order"])
    matches_out = Dict{String, Any}[]
    for (gid, rk) in enumerate(ordered_roots)
        members = sort(clusters[rk]; by = mk -> seg_meta[mk]["order"])
        p_info = seg_meta[members[1]]
        children_out = Dict{String, Any}[]
        for c_key in members[2:end]
            c_info = seg_meta[c_key]
            e_meta = get(edge_info_by_dst, c_key, Dict{String, Any}("match_type" => "UOT_CONT", "transported_mass" => 0.0, "tau_slide" => 1.0))
            push!(children_out, Dict{String, Any}(
                "name" => c_info["name"],
                "raw_lesion" => "Segment_$(c_info["segment_int"])",
                "node" => "child",
                "lesion" => c_info["lesion"],
                "volume_mm3" => c_info["volume_mm3"],
                "match_type" => e_meta["match_type"],
                "transported_mass" => e_meta["transported_mass"],
                "tau_slide" => e_meta["tau_slide"],
                "group_id" => gid,
            ))
        end
        push!(matches_out, Dict{String, Any}(
            "name" => p_info["name"],
            "raw_lesion" => "Segment_$(p_info["segment_int"])",
            "node" => "parent",
            "lesion" => p_info["lesion"],
            "volume_mm3" => p_info["volume_mm3"],
            "group_id" => gid,
            "children" => children_out,
        ))
    end
    return matches_out
end

function _config_to_dict(cfg::UOTTrackingConfig)::Dict{String, Any}
    return Dict{String, Any}(string(fn) => getfield(cfg, fn) for fn in fieldnames(UOTTrackingConfig))
end

function _serialize_tracking_report(
    h5_path::String,
    cfg::UOTTrackingConfig,
    studies::Vector{StudyVolumeData},
    pair_results::Vector{PairTrackingResult},
    matches_preview::Vector{Dict{String, Any}},
)::Dict{String, Any}
    event_totals = Dict("CONT" => 0, "SPLIT" => 0, "MERGE" => 0, "DIS" => 0, "APP" => 0)
    for pr in pair_results
        pr.pair_category == "mri_companion_mirror" && continue
        for ev in values(pr.src_events)
            ev == "DIS" && (event_totals["DIS"] += 1)
        end
        for ev in values(pr.dst_events)
            ev == "APP" && (event_totals["APP"] += 1)
        end
        for e in pr.edges
            event_totals[e.event] = get(event_totals, e.event, 0) + 1
        end
    end

    studies_json = [
        Dict{String, Any}(
            "study_idx" => st.study_idx,
            "tp" => st.tp,
            "group_name" => st.group_name,
            "family" => st.family,
            "modality" => st.modality,
            "lesion_ds_name" => st.lesion_ds_name,
            "lesion_node_name" => st.lesion_node_name,
            "shape_zyx" => collect(reverse(st.shape)),
            "spacing_zyx_mm" => collect(reverse(st.spacing_mm)),
            "origin_zyx_mm" => collect(reverse(st.origin_mm)),
            "excluded_physiological_lids" => st.excluded_physiological_lids,
            "instance_count" => length(st.instances),
            "instances" => [
                Dict{String, Any}(
                    "instance_id" => inst.instance_id,
                    "segment_int" => inst.segment_int,
                    "cc_idx" => inst.cc_idx,
                    "display_name" => inst.display_name,
                    "voxel_count" => inst.voxel_count,
                    "volume_mm3" => round(inst.volume_mm3; digits = 3),
                    "radius_mm" => round(inst.radius_mm; digits = 3),
                    "mass" => round(inst.mass; digits = 5),
                    "centroid_zyx_mm" => [round(c; digits = 3) for c in reverse(inst.centroid_mm)],
                    "primary_organ" => inst.primary_organ,
                    "organ_category" => inst.organ_category,
                    "suv_max" => round(inst.suv_max; digits = 3),
                    "suv_mean" => round(inst.suv_mean; digits = 3),
                ) for inst in st.instances
            ],
        ) for st in studies
    ]

    pairs_json = [
        Dict{String, Any}(
            "pair_id" => pr.pair_id,
            "pair_category" => pr.pair_category,
            "src_study_idx" => pr.src_study_idx,
            "dst_study_idx" => pr.dst_study_idx,
            "src_tp" => pr.src_tp,
            "dst_tp" => pr.dst_tp,
            "src_modality" => pr.src_modality,
            "dst_modality" => pr.dst_modality,
            "src_lesion_node" => pr.src_lesion_node,
            "dst_lesion_node" => pr.dst_lesion_node,
            "cost_mode_used" => pr.cost_mode_used,
            "reg_backend_used" => pr.reg_backend_used,
            "reg_elapsed_s" => round(pr.reg_elapsed_s; digits = 4),
            "lam" => round(pr.lam; digits = 4),
            "mu" => round(pr.mu; digits = 4),
            "rho_vol" => round(pr.rho_vol; digits = 4),
            "mean_jacobian" => round(pr.mean_jacobian; digits = 4),
            "folding_fraction" => round(pr.folding_fraction; digits = 6),
            "mean_tau_slide" => round(pr.mean_tau_slide; digits = 4),
            "disappearing_ids" => pr.disappearing_ids,
            "appearing_ids" => pr.appearing_ids,
            "src_events" => pr.src_events,
            "dst_events" => pr.dst_events,
            "edges" => [
                Dict{String, Any}(
                    "src_idx" => e.src_idx - 1,
                    "dst_idx" => e.dst_idx - 1,
                    "src_instance_id" => e.src_instance_id,
                    "dst_instance_id" => e.dst_instance_id,
                    "src_segment_int" => e.src_segment_int,
                    "dst_segment_int" => e.dst_segment_int,
                    "event" => e.event,
                    "transported_mass" => e.transported_mass,
                    "cost" => e.cost,
                    "tau_slide" => e.tau_slide,
                    "d_pull_mm" => e.d_pull_mm,
                    "d_varadhan_mm" => e.d_varadhan_mm,
                    "similarity" => e.similarity,
                    "delta_vol_pct" => e.delta_vol_pct,
                    "delta_suv_max_pct" => e.delta_suv_max_pct,
                ) for e in pr.edges
            ],
            "gamma_matrix" => [[round(pr.gamma_matrix[i, j]; digits = 6) for j in 1:size(pr.gamma_matrix, 2)] for i in 1:size(pr.gamma_matrix, 1)],
            "cost_matrix" => [[round(pr.cost_matrix[i, j]; digits = 5) for j in 1:size(pr.cost_matrix, 2)] for i in 1:size(pr.cost_matrix, 1)],
        ) for pr in pair_results
    ]

    return Dict{String, Any}(
        "schema_version" => "1.0",
        "tracker" => "MedEye3d.UOTLesionTracker.Julia",
        "timestamp_utc" => Dates.format(Dates.now(Dates.UTC), dateformat"yyyy-mm-ddTHH:MM:SS") * "Z",
        "h5_path" => abspath(h5_path),
        "config" => _config_to_dict(cfg),
        "summary_event_counts" => event_totals,
        "match_groups_count" => length(matches_preview),
        "studies" => studies_json,
        "pairs" => pairs_json,
    )
end

"""
    track_hdf5_uot!(h5_path; config=UOTTrackingConfig(), dry_run=false, write_matches=false, output_json=nothing, verbose=false)

Run end-to-end longitudinal and cross-modality UOT lesion tracking on an HDF5 archive.
Writes `_meta_/uot_lesion_tracking.json` (unless `dry_run=true`) and optionally updates
`_meta_/matches.json` (backing up prior `matches.json` to `_meta_/matches_pre_uot_backup.json`).
"""
function track_hdf5_uot!(
    h5_path::String;
    config::UOTTrackingConfig = UOTTrackingConfig(),
    dry_run::Bool = false,
    write_matches::Bool = false,
    output_json::Union{Nothing, String} = nothing,
    verbose::Bool = false,
)::Dict{String, Any}
    studies = load_hdf5_studies(h5_path; config = config, load_volumes = true)
    idx0 = findfirst(s -> s.study_idx == 0, studies)
    baseline_study = idx0 !== nothing ? studies[idx0] : (isempty(studies) ? nothing : studies[1])

    if verbose
        println("[UOT.jl] Loaded $(length(studies)) studies from $h5_path")
        for st in studies
            excl_note = isempty(st.excluded_physiological_lids) ? "" : " (filtered physio lids=$(st.excluded_physiological_lids))"
            sp_zyx = reverse(round.(st.spacing_mm; digits = 3))
            println("  [Study $(st.study_idx)] grp=$(st.group_name) tp=$(st.tp) family=$(st.family) mod=$(st.modality) node=$(st.lesion_node_name) sp_zyx=$(sp_zyx) instances=$(length(st.instances))$excl_note")
        end
    end

    pet_studies   = sort([s for s in studies if s.family == "PET_CT"];   by = s -> (s.tp, s.study_idx))
    spect_studies = sort([s for s in studies if s.family == "SPECT_CT"]; by = s -> (s.tp, s.study_idx))
    mri_studies   = sort([s for s in studies if s.family == "MRI"];      by = s -> (s.tp, s.study_idx))

    pair_results = PairTrackingResult[]

    # 1. Longitudinal PET_CT chain
    last_nonempty_pet = nothing
    for idx in 1:length(pet_studies)
        cur_s = pet_studies[idx]
        if idx > 1
            prev_s = pet_studies[idx - 1]
            res = track_pair_uot(prev_s, cur_s; config = config, pair_category = "longitudinal", fallback_anatomy_study = baseline_study)
            push!(pair_results, res)
            if isempty(prev_s.instances) && !isempty(cur_s.instances) && last_nonempty_pet !== nothing
                bridge = track_pair_uot(last_nonempty_pet, cur_s; config = config, pair_category = "longitudinal_bridge", fallback_anatomy_study = baseline_study)
                push!(pair_results, bridge)
            end
        end
        !isempty(cur_s.instances) && (last_nonempty_pet = cur_s)
    end

    # 2. Longitudinal SPECT_CT chain
    for idx in 2:length(spect_studies)
        res = track_pair_uot(spect_studies[idx - 1], spect_studies[idx]; config = config, pair_category = "longitudinal_spect", fallback_anatomy_study = baseline_study)
        push!(pair_results, res)
    end

    # 3. Cross-modality PET_CT -> SPECT_CT
    if !isempty(pet_studies) && !isempty(spect_studies)
        for sp_s in spect_studies
            exact = filter(p -> p.tp == sp_s.tp, pet_studies)
            pet_ref = if !isempty(exact)
                exact[1]
            else
                prec = filter(p -> p.tp <= sp_s.tp, pet_studies)
                isempty(prec) ? pet_studies[1] : prec[end]
            end
            push!(pair_results, track_pair_uot(pet_ref, sp_s; config = config, pair_category = "cross_modality_spect", fallback_anatomy_study = baseline_study))
        end
    end

    # 4. Cross-modality PET_CT -> MRI (primary T2 + companions)
    if !isempty(pet_studies) && !isempty(mri_studies)
        nonempty_pet = filter(p -> !isempty(p.instances), pet_studies)
        pet_for_mri = isempty(nonempty_pet) ? pet_studies[1] : nonempty_pet[end]
        t2_cands = filter(m -> m.modality == "T2", mri_studies)
        primary_mri = isempty(t2_cands) ? mri_studies[1] : t2_cands[1]

        mri_res = track_pair_uot(pet_for_mri, primary_mri; config = config, pair_category = "cross_modality_mri", fallback_anatomy_study = baseline_study)
        push!(pair_results, mri_res)
        for comp_mri in mri_studies
            comp_mri.study_idx == primary_mri.study_idx && continue
            push!(pair_results, _mirror_mri_companion_result(mri_res, pet_for_mri, comp_mri))
        end
    end

    matches_json = build_matches_json_from_lineage(studies, pair_results)
    report = _serialize_tracking_report(h5_path, config, studies, pair_results, matches_json)
    report["matches_preview"] = matches_json

    if verbose
        for pr in pair_results
            println("  [Pair $(pr.pair_id)] cat=$(pr.pair_category) reg=$(pr.reg_backend_used) ($(round(pr.reg_elapsed_s; digits=2))s) cost=$(pr.cost_mode_used) lam=$(round(pr.lam; digits=2)) mu=$(round(pr.mu; digits=2)) J_mean=$(round(pr.mean_jacobian; digits=3)) tau_mean=$(round(pr.mean_tau_slide; digits=3)) edges=$(length(pr.edges)) DIS=$(length(pr.disappearing_ids)) APP=$(length(pr.appearing_ids))")
            for e in pr.edges
                println("    $(e.event): seg $(e.src_segment_int) -> seg $(e.dst_segment_int) (gamma=$(round(e.transported_mass; digits=3)), C=$(round(e.cost; digits=3)), d_pull=$(round(e.d_pull_mm; digits=1))mm, tau=$(round(e.tau_slide; digits=3)), sim=$(round(e.similarity; digits=3)))")
            end
        end
    end

    if output_json !== nothing
        mkpath(dirname(abspath(output_json)))
        open(output_json, "w") do io
            write(io, JSON.json(report, 2))
        end
        verbose && println("[UOT.jl] Wrote external JSON report: $output_json")
    end

    if !dry_run
        HDF5.h5open(h5_path, "r+") do f
            !haskey(f, "_meta_") && create_group(f, "_meta_")
            meta = f["_meta_"]
            report_store = Dict{String, Any}(k => v for (k, v) in report if k != "matches_preview")
            _write_h5_json(meta, "uot_lesion_tracking.json", report_store; indent = 2)
            verbose && println("[UOT.jl] Saved _meta_/uot_lesion_tracking.json in $h5_path")

            if write_matches
                if haskey(meta, "matches.json")
                    prior_matches = _decode_h5_json(meta, "matches.json")
                    if prior_matches !== nothing
                        _write_h5_json(meta, "matches_pre_uot_backup.json", prior_matches; indent = 2)
                        verbose && println("[UOT.jl] Backed up existing _meta_/matches.json -> _meta_/matches_pre_uot_backup.json")
                    end
                end
                _write_h5_json(meta, "matches.json", matches_json; indent = 2)
                verbose && println("[UOT.jl] Wrote $(length(matches_json)) match groups to _meta_/matches.json")
            end
        end
    end

    return report
end

# =============================================================================
# Step 7: Worked 2D Diaphragm Excursion Phantom Verification
# =============================================================================

function run_diaphragm_phantom_verification(; verbose::Bool = false)::Dict{String, Any}
    Nz, Nx = 51, 41
    dz, dx = 2.0, 2.0
    z_grid = collect(range(0.0, 100.0; length = Nz))
    x_grid = collect(range(0.0, 80.0; length = Nx))'
    x_slide = 24.0

    u_2d = zeros(Float64, 2, Nz, Nx)
    organ_mask = falses(Nz, Nx)
    for iz in 1:Nz, ix in 1:Nx
        zg = z_grid[iz]; xg = x_grid[ix]
        if xg < x_slide
            u_2d[1, iz, ix] = 0.5
            u_2d[2, iz, ix] = 0.0
            organ_mask[iz, ix] = false
        else
            u_2d[1, iz, ix] = 26.0 - 0.04 * (zg - 50.0)
            u_2d[2, iz, ix] = 1.5 * sin(pi * zg / 100.0)
            organ_mask[iz, ix] = true
        end
    end

    kin_slide = compute_kinematics_and_sliding_trust(
        u_2d, (dz, dx); origin_mm = (0.0, 0.0),
        sliding_cavity_masks = [organ_mask],
        l_w_mm = 4.0, beta_L = 2.0, beta_J = 1.0,
        use_isotropic_laplacian_in_trust = false,
    )
    kin_iso = compute_kinematics_and_sliding_trust(
        u_2d, (dz, dx); origin_mm = (0.0, 0.0),
        sliding_cavity_masks = [organ_mask],
        l_w_mm = 4.0, beta_L = 2.0, beta_J = 1.0,
        use_isotropic_laplacian_in_trust = true,
    )

    # Grid indices: (50, 50) -> [26, 26], (50, 24) -> [26, 13], (50, 26) -> [26, 14]
    j_interior       = Float64(kin_slide.jacobian_det[26, 26])
    lap_interior     = Float64(kin_slide.laplacian_iso_norm[26, 26])
    lap_pleura_iso   = Float64(kin_slide.laplacian_iso_norm[26, 13])
    lap_pleura_slide = Float64(kin_slide.laplacian_slide_norm[26, 13])
    lap_sub_iso      = Float64(kin_slide.laplacian_iso_norm[26, 14])
    lap_sub_slide    = Float64(kin_slide.laplacian_slide_norm[26, 14])

    src_specs = [("L0_0", 1, [40.0, 50.0], 1.00), ("L0_1", 2, [50.0, 26.0], 0.80), ("L0_2", 3, [45.0, 14.0], 0.60)]
    dst_specs = [("T1_0", 1, [66.4, 51.4], 1.35), ("T1_1", 2, [74.0, 27.0], 0.45), ("T1_2", 3, [78.0, 28.0], 0.40), ("T1_3", 4, [70.0, 14.0], 0.50)]

    function _mk_insts(specs, tp_i)
        out = LesionInstance[]
        for (nm, sid, c_zx, m_val) in specs
            vol_mm3 = (m_val^1.5) * 1000.0
            comp_cat = c_zx[2] >= x_slide ? "liver" : "soft_tissue"
            push!(out, LesionInstance(
                nm, tp_i, tp_i, "CT", "Phantom_$(tp_i)",
                sid, 1, nm, 10, vol_mm3, sqrt(vol_mm3 / pi), m_val,
                c_zx, [c_zx[1] / dz, c_zx[2] / dx], [1, 1, 1, 1],
                comp_cat, comp_cat, 0.0, 0.0, nothing,
            ))
        end
        return out
    end

    src_insts = _mk_insts(src_specs, 0)
    dst_insts = _mk_insts(dst_specs, 1)
    a = Float64[i.mass for i in src_insts]
    b = Float64[i.mass for i in dst_insts]

    phantom_cfg = UOTTrackingConfig(
        l_0_mm = 10.0, w_R = 2.0, w_S = 0.0, eta = 2.0, organ_mismatch_penalty = 2.5,
        rho_base = 2.0, lam_override = 2.0, mu_override = 2.0, eps_sinkhorn = 0.1,
        tau_row = 0.25, tau_col = 0.25, tau_min = 0.15,
        l_ref_mm = 6.0, gamma_cond = 1.2, sigma_shear_mm = 13.0,
    )

    naive_cfg = _clone_config(phantom_cfg; organ_mismatch_penalty = 0.0)
    C_naive, _ = build_cost_matrix_4a(src_insts, dst_insts, zeros(Float64, 2, Nz, Nx), (dz, dx); tau_fwd = ones(Float64, Nz, Nx), config = naive_cfg)
    G_naive = solve_uot_sinkhorn_log(a, b, C_naive; lam = 2.0, mu = 2.0, eps = 0.1)
    _, naive_src_ev, naive_dst_ev = prune_transport_plan_to_lineage(G_naive, C_naive, src_insts, dst_insts; tau_row = 0.25, tau_col = 0.25, tau_min = 0.15)

    C_iso, _ = build_cost_matrix_4a(src_insts, dst_insts, u_2d, (dz, dx); tau_fwd = kin_iso.tau_slide, config = phantom_cfg)
    G_iso = solve_uot_sinkhorn_log(a, b, C_iso; lam = 2.0, mu = 2.0, eps = 0.1)

    C_slide, diag_slide = build_cost_matrix_4a(src_insts, dst_insts, u_2d, (dz, dx); tau_fwd = kin_slide.tau_slide, config = phantom_cfg)
    G_slide = solve_uot_sinkhorn_log(a, b, C_slide; lam = 2.0, mu = 2.0, eps = 0.1)
    edges_slide, slide_src_ev, slide_dst_ev = prune_transport_plan_to_lineage(
        G_slide, C_slide, src_insts, dst_insts;
        tau_row = 0.25, tau_col = 0.25, tau_min = 0.15,
        tau_ij_matrix = diag_slide["tau_ij"], d_pull_mm_matrix = diag_slide["d_pull_mm"],
    )

    probe_src = [40.0 50.0; 45.0 14.0; 50.0 16.0]
    probe_dst = [66.0 52.0; 70.0 14.0; 50.0 32.0]
    iso_cfg = _clone_config(phantom_cfg; gamma_cond = 0.0, sigma_shear_mm = 1e9)

    _, d_var_iso = build_cost_matrix_4b(probe_src, probe_dst, zeros(Float64, 2, Nz, Nx), ones(Float64, Nz, Nx), (dz, dx);
                                        config = iso_cfg, diffusion_time_mm2 = 16.0, exact_grid = true)
    _, d_var_aniso = build_cost_matrix_4b(probe_src, probe_dst, u_2d, kin_slide.tau_slide, (dz, dx);
                                          config = phantom_cfg, diffusion_time_mm2 = 16.0, exact_grid = true)

    d_liver_iso = d_var_iso[1, 1]
    d_liver_aniso = d_var_aniso[1, 1]
    d_chest_aniso = d_var_aniso[2, 2]
    d_pleura_iso = d_var_iso[3, 3]
    d_pleura_aniso = d_var_aniso[3, 3]

    edge_pairs = Dict((e.src_instance_id, e.dst_instance_id) => e.event for e in edges_slide)
    checks = Dict{String, Bool}(
        "interior_laplacian_near_zero" => lap_interior < 0.01,
        "pleura_isotropic_spike" => lap_pleura_iso > 1.0,
        "sliding_suppresses_pleura_spike" => lap_pleura_slide < 0.5 * lap_pleura_iso,
        "sliding_suppresses_subpleura_cost" => C_slide[2, 2] < 0.35 * C_iso[2, 2],
        "naive_loses_liver_dome" => G_naive[1, 1] < 0.35,
        "sliding_recovers_liver_cont" => get(edge_pairs, ("L0_0", "T1_0"), "") == "CONT" && slide_src_ev["L0_0"] == "CONT",
        "sliding_recovers_subpleural_split" => get(edge_pairs, ("L0_1", "T1_1"), "") == "SPLIT" && get(edge_pairs, ("L0_1", "T1_2"), "") == "SPLIT" && slide_src_ev["L0_1"] == "SPLIT",
        "sliding_zero_cross_pleura_leakage" => G_slide[2, 4] < 1e-3 && !haskey(edge_pairs, ("L0_1", "T1_3")),
        "sliding_recovers_chest_dis_and_app" => slide_src_ev["L0_2"] == "DIS" && slide_dst_ev["T1_3"] == "APP",
        "varadhan_pulls_diaphragm_cheaper" => d_liver_aniso < 0.65 * d_liver_iso && d_liver_aniso < d_chest_aniso - 6.0,
        "varadhan_penalizes_cross_pleura" => d_pleura_aniso > d_pleura_iso + 3.0,
    )
    passed_all = all(values(checks))

    diagnostics = Dict{String, Float64}(
        "J_interior_50_50" => round(j_interior; digits = 6),
        "lap_interior_50_50_mm_inv" => round(lap_interior; digits = 6),
        "lap_pleura_iso_50_24_mm_inv" => round(lap_pleura_iso; digits = 6),
        "lap_pleura_slide_50_24_mm_inv" => round(lap_pleura_slide; digits = 6),
        "lap_subpleura_iso_50_26_mm_inv" => round(lap_sub_iso; digits = 6),
        "lap_subpleura_slide_50_26_mm_inv" => round(lap_sub_slide; digits = 6),
        "C_naive_0_0" => round(C_naive[1, 1]; digits = 4),
        "Gamma_naive_0_0" => round(G_naive[1, 1]; digits = 4),
        "Gamma_naive_1_3_leak" => round(G_naive[2, 4]; digits = 4),
        "C_iso_1_1" => round(C_iso[2, 2]; digits = 4),
        "C_slide_1_1" => round(C_slide[2, 2]; digits = 4),
        "C_slide_2_3" => round(C_slide[3, 4]; digits = 4),
        "Gamma_slide_0_0" => round(G_slide[1, 1]; digits = 4),
        "Gamma_slide_1_1" => round(G_slide[2, 2]; digits = 4),
        "Gamma_slide_1_2" => round(G_slide[2, 3]; digits = 4),
        "Gamma_slide_1_3_leak" => round(G_slide[2, 4]; digits = 6),
        "Gamma_slide_2_3" => round(G_slide[3, 4]; digits = 4),
        "varadhan_liver_iso_mm" => round(d_liver_iso; digits = 4),
        "varadhan_liver_aniso_mm" => round(d_liver_aniso; digits = 4),
        "varadhan_chest_aniso_mm" => round(d_chest_aniso; digits = 4),
        "varadhan_pleura_iso_mm" => round(d_pleura_iso; digits = 4),
        "varadhan_pleura_aniso_mm" => round(d_pleura_aniso; digits = 4),
    )

    if verbose
        println("=== Step 7 (Julia): 2D Diaphragm Excursion Phantom Verification ===")
        for k in sort!(collect(keys(diagnostics)))
            println("  $k: $(diagnostics[k])")
        end
        println("  Sliding src events: ", slide_src_ev)
        println("  Sliding dst events: ", slide_dst_ev)
        println("  All checks passed: ", passed_all)
        !passed_all && println("  FAILED checks: ", [k for (k, ok) in checks if !ok])
    end

    return Dict{String, Any}(
        "passed" => passed_all,
        "checks" => checks,
        "diagnostics" => diagnostics,
        "naive_events" => Dict("src" => naive_src_ev, "dst" => naive_dst_ev),
        "sliding_events" => Dict("src" => slide_src_ev, "dst" => slide_dst_ev),
        "G_slide" => G_slide,
        "C_slide" => C_slide,
    )
end

end # module UOTLesionTracker
