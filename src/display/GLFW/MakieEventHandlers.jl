module MakieEventHandlers
using ...MakieEvents
using ...StructsManag
using ...ForDisplayStructs
using ...DataStructs
using ...ChangePlane
using ...ReactToScroll
using ...DisplayWords
using DataTypesBasic
using Setfield
using ColorTypes
using Statistics: mean
using Dates
using HDF5
using JSON

export reactToChangePlane, reactToCompareTimePoints, reactToShowSingleLesion
export reactToWindowing, reactToPaintVal, reactToSyncLesion, reactToChangeBrushSize, reactToPetBlend, reactToLabelOpacity
export reactToChangeTimePoint, reactToSetTimePoint, reactToToggleLesion, reactToRefreshList
export reactToAddAutoPet, reactToAIInferenceResult, reactToSyncMissing, reactToGenManual, reactToHeatGDTHold
export reactToHeatGDTStart, reactToHeatGDTTick, reactToHeatGDTStop, reactToHeatGDTPosthocSize
export reactToHeatGDTDilationChange, reactToHeatGDTSmoothingChange, reactToHeatGDTSliderScroll
export heatgdt_posthoc_size_offset, is_heatgdt_mode_active
export UndoStack
export reactToMapLink, reactToAutoRunPreprocess, reactToRunPreprocess, reactToShowBoneMask, reactToShowMaskLayer, reactToSaveMRB, _anatomy_active
export register_h5_mask_saver!, mark_tp_mask_dirty!, save_tp_mask_to_h5, flush_all_dirty_masks!, dirty_mask_tps
export _clinical_phase, get_clinical_phase, set_clinical_phase!, _phase_display_name
export reactToEditMode, reactToViewMode, reactToSetTPFirst, reactToSetTPLast, reactToToggleMaskVisibility, reactToShowOnlyPET, reactToShowOnlyCT, reactToToggleSyncScroll, reactToToggleHeatGDTMode, reactToOneShotHeatGDT, reactToSwitchHeatGDTEdgeMode, reactToCycleHeatGDTEdgeMode, reactToZoomToFit
export heatgdt_one_click_mode, toggle_heatgdt_one_click_mode!, execute_one_click_heatgdt!
export mri_compare_mode, mri_compare_tps, mri_compare_plane, get_mri_comparison_tps
export mri_main_multimodal_mode, reactToToggleMRIMultimodal, sync_mri_mask_across_modalities!
export reactToDeleteLesion, reactToUndo
export semantic_filter_active, semantic_mentioned_organs, semantic_allowed_lesion_ids, semantic_reasoning, unfiltered_lesion_masks
export organ_matches_semantic_mentions, is_semantic_lesion_allowed, load_semantic_filter_from_h5!, load_semantic_filter_from_path!
export apply_semantic_filter!, reactToToggleSemanticFilter, get_unfiltered_mask_for_save
using ...InferenceClient
using ...LesionAssociation
using ...TextureManag
using ...VulkanBackend: VulkanHeatDiffusion
include("UndoStack.jl")
using .UndoStack
# ModernGL removed — Vulkan UBO updates happen in consumer loop via update_ubo!
# Uniforms module no longer needed — TextureSpec fields are read directly by UBO packer
using Observables

# Debug flag: set to true to enable verbose bench/bone logging in hot paths
const DEBUG_VERBOSE = Ref(false)
# Performance logging flag: set MEDEYE_PERF_LOG=1 env var to enable [PERF] println output
const PERF_LOG = Ref(get(ENV, "MEDEYE_PERF_LOG", "0") == "1")

# Pre-allocated zero arrays for hidden panel quad vertices (Fix ❼: avoid allocations per toggle)
const _HIDDEN_QUAD_VERTS = zeros(Float32, 32)
const _HIDDEN_QUAD_VERTS_W = zeros(Float32, 32)

# AI status Observable — LesionMetadataWindow reads this for the GUI label
const ai_status_text = Observable{String}("Ready")

# Cursor info Observables — updated from on_next!(MouseStruct) via reactToMouseDrag
const cursor_info_text = Observable{String}("")      # "HU: 45 | SUV: 3.2 | femur (L5) | [Ax] Sl:163"
const cursor_study_text = Observable{String}("")     # "PET TP0" or "L: PET TP0 | R: PET TP3"
# 3D voxel position under cursor (axial orientation: x, y, z=slice) — used for new lesion anatomy lookup
const cursor_voxel_pos = Observable{Tuple{Int,Int,Int}}((0,0,0))
# Measurement info — dedicated Observable for live measurement values during drag
const measurement_info_text = Observable{String}("")  # "⬤ Sphere: SUVmean=0.42 SUVmax=1.23 R=10.0mm"

# 4-Corner layout info Observable (for displaying quadrant modalities in GUI and Window Title)
const quad_corner_info = Observable{NamedTuple{(:header, :tl, :tr, :bl, :br), NTuple{5, String}}}((
    header = "⊞ Quad View: Multi-Planar + PET",
    tl = "↖ TL: Axial (CT / Overlay)",
    tr = "↗ TR: Pure PET / SPECT",
    bl = "↙ BL: Sagittal (CT / Overlay)",
    br = "↘ BR: Coronal (CT / Overlay)"
))

function get_quad_corner_labels()
    if mri_main_multimodal_mode[]
        tps = !isempty(mri_compare_tps) ? mri_compare_tps : get_mri_comparison_tps(current_tp_index[])
        function format_slot(slot)
            if slot <= length(tps)
                tp = tps[slot]
                mod = uppercase(get(tp_modalities, tp, "MRI"))
                if mod == "T2"
                    return "T2 (Anatomy)"
                elseif mod == "ADC"
                    return "ADC Map (Diffusion Metric)"
                elseif mod == "DWI"
                    return "DWI (Diffusion Weighted)"
                elseif mod in ("T1", "DCE", "DYNAMIC")
                    return "$mod (Contrast / Marrow)"
                else
                    return "$mod"
                end
            end
            return "(empty)"
        end
        return (
            header = "⊞ Quad View: 4 Distinct MRI Modalities",
            tl = "↖ TL: " * format_slot(1),
            tr = "↗ TR: " * format_slot(2),
            bl = "↙ BL: " * format_slot(3),
            br = "↘ BR: " * format_slot(4)
        )
    elseif mri_compare_mode[]
        return (
            header = "⊞ Quad View: MRI Comparison (M2)",
            tl = "↖ TL: T2 MRI (Anatomy)",
            tr = "↗ TR: ADC Map (Diffusion)",
            bl = "↙ BL: DWI (High-B)",
            br = "↘ BR: T1 / DCE (Contrast)"
        )
    else
        return (
            header = "⊞ Quad View: Multi-Planar + PET",
            tl = "↖ TL: Axial (CT / Overlay)",
            tr = "↗ TR: Pure PET / SPECT",
            bl = "↙ BL: Sagittal (CT / Overlay)",
            br = "↘ BR: Coronal (CT / Overlay)"
        )
    end
end

function update_quad_corner_info!()
    quad_corner_info[] = get_quad_corner_labels()
end

"""Safe Makie redraw trigger — uses a dedicated no-op Observable instead of
notify(fig.scene.visible) which can cause blinking by toggling scene visibility."""
function _safe_redraw(obs_dict::Dict{Symbol,Any})
    if haskey(obs_dict, :redraw_trigger)
        obs_dict[:redraw_trigger][] = obs_dict[:redraw_trigger][] + 1
    elseif haskey(obs_dict, :fig)
        # Fallback: notify px_area (always-present, no side effects)
        try notify(obs_dict[:fig].scene.px_area) catch; end
    end
end

using ...ScientificWorkflow
# --- Application State Objects ---
const _clinical_phase = Ref{ScientificWorkflow.ClinicalPhase}(ScientificWorkflow.PHASE_READ)
const _case_profile = Ref{ScientificWorkflow.CaseProfile}(ScientificWorkflow.PROFILE_GENERAL)
const _workflow_state = Ref{ScientificWorkflow.AnnotationWorkflowState}(ScientificWorkflow.WF_LESION_REVIEW)
const global_dicom_metadata = Ref{Dict{String,Any}}(Dict{String,Any}())

function get_workflow_state()
    return _workflow_state[]
end

function set_workflow_state!(state::ScientificWorkflow.AnnotationWorkflowState)
    old = _workflow_state[]
    if old != state
        _workflow_state[] = state
        @debug "[WORKFLOW] State changed: $old → $state"
    end
end

function get_clinical_phase()
    return _clinical_phase[]
end

function set_clinical_phase!(phase::ScientificWorkflow.ClinicalPhase)
    old = _clinical_phase[]
    if old != phase
        # Just update the ref for now, we'll avoid audit event since record_audit_event! might not be accessible here
        # or we could call it if it exists
        _clinical_phase[] = phase
        @debug "Clinical phase: $old -> $phase"
        # Update LMW display
        lmw = _get_lmw()
        if lmw !== nothing && haskey(lmw, :clinical_phase_obs)
            lmw[:clinical_phase_obs][] = _phase_display_name(phase)
        end
    end
end

function _phase_display_name(phase)
    phase == ScientificWorkflow.PHASE_CASE_SETUP && return "SETUP"
    phase == ScientificWorkflow.PHASE_READ && return "READ"
    phase == ScientificWorkflow.PHASE_ASSESS && return "ASSESS"
    phase == ScientificWorkflow.PHASE_REPORT_DRAFT && return "REPORT"
    phase == ScientificWorkflow.PHASE_VALIDATION && return "VALIDATE"
    phase == ScientificWorkflow.PHASE_SIGNED && return "SIGNED"
    return string(phase)
end

export reactToNextPhase, reactToPrevPhase, reactToSetPhase

function reactToNextPhase(data::NextPhaseEvent, stateObjects)
    current = get_clinical_phase()
    phases = [ScientificWorkflow.PHASE_CASE_SETUP, ScientificWorkflow.PHASE_READ, ScientificWorkflow.PHASE_ASSESS, ScientificWorkflow.PHASE_REPORT_DRAFT, ScientificWorkflow.PHASE_VALIDATION, ScientificWorkflow.PHASE_SIGNED]
    idx = findfirst(==(current), phases)
    if idx !== nothing && idx < length(phases)
        next_ph = phases[idx + 1]
        _run_phase_transition(current, next_ph, stateObjects)
    end
end

function reactToPrevPhase(data::PrevPhaseEvent, stateObjects)
    current = get_clinical_phase()
    phases = [ScientificWorkflow.PHASE_CASE_SETUP, ScientificWorkflow.PHASE_READ, ScientificWorkflow.PHASE_ASSESS, ScientificWorkflow.PHASE_REPORT_DRAFT, ScientificWorkflow.PHASE_VALIDATION, ScientificWorkflow.PHASE_SIGNED]
    idx = findfirst(==(current), phases)
    if idx !== nothing && idx > 1
        prev_ph = phases[idx - 1]
        _run_phase_transition(current, prev_ph, stateObjects)
    end
end

function reactToSetPhase(data::SetPhaseEvent, stateObjects)
    # mapping string to enum
    phases = [ScientificWorkflow.PHASE_CASE_SETUP, ScientificWorkflow.PHASE_READ, ScientificWorkflow.PHASE_ASSESS, ScientificWorkflow.PHASE_REPORT_DRAFT, ScientificWorkflow.PHASE_VALIDATION, ScientificWorkflow.PHASE_SIGNED]
    idx = findfirst(x -> _phase_display_name(x) == data.phase, phases)
    if idx !== nothing
        _run_phase_transition(get_clinical_phase(), phases[idx], stateObjects)
    end
end

function _run_phase_transition(old, new, stateObjects)
    if old == ScientificWorkflow.PHASE_READ && new == ScientificWorkflow.PHASE_ASSESS
        @info "Running basic validation (any critical unreviewed?)"
    elseif old == ScientificWorkflow.PHASE_ASSESS && new == ScientificWorkflow.PHASE_REPORT_DRAFT
        @info "Opening/refreshing E-PSMA report"
    elseif old == ScientificWorkflow.PHASE_REPORT_DRAFT && new == ScientificWorkflow.PHASE_VALIDATION
        @info "Running conflict checker"
    elseif old == ScientificWorkflow.PHASE_VALIDATION && new == ScientificWorkflow.PHASE_SIGNED
        @info "Locking case (no blocking issues)"
    end
    set_clinical_phase!(new)
end

const current_viewer_position = Ref((0, 0, 0))
const app_is_loading = Ref(true)
const current_hovered_panel = Ref{Int}(0)
export cursor_info_text, cursor_study_text, set_ai_status!, current_viewer_position, current_hovered_panel, measurement_info_text, quad_corner_info, get_quad_corner_labels, update_quad_corner_info!

# Sanitize AI status text for Makie Label rendering (ASCII-only, truncated)
function safe_status_text(msg::String)
    s = replace(msg, "\u2014" => "-", "\u2026" => "...")
    s = String(filter(c -> isascii(c), collect(s)))
    return length(s) > 80 ? first(s, 80) * "..." : s
end

# Thread-safe AI status updater (ensures Observable mutation doesn't race GLMakie renderloop)
function set_ai_status!(msg::String)
    s = safe_status_text(msg)
    @async begin
        try
            ai_status_text[] = s
        catch; end
    end
end

# Heat-GDT slider parameter refs (written by LesionMetadataWindow, read by inference worker)
const heatgdt_K = Ref{Int}(40)
const heatgdt_theta = Ref{Float32}(0.001f0)
const heatgdt_edge_modality = Observable{Symbol}(:ct_only)  # :ct_only (default), :combined, :pet_only
const heatgdt_adaptive_contrast = Ref{Bool}(true)
const heatgdt_directional_normalization = Ref{Bool}(true)
const heatgdt_sensitivity = Ref{Float32}(1.0f0)
const heatgdt_current_loaded_modality = Ref{Symbol}(:combined)
const heatgdt_one_click_mode = Observable{Bool}(true)  # Default: One-Click mode enabled (single click to segment)
const heatgdt_dilation = Observable{Int}(0)
const heatgdt_auto_dilation_active = Ref{Bool}(false)
const heatgdt_smoothing_sigma = Observable{Float32}(0.0f0)
const HEAT_GDT_LAST_SPACING = Ref{Tuple{Float64, Float64, Float64}}((1.0, 1.0, 1.0))
const HEAT_GDT_LAST_THETA = Ref{Float32}(0.001f0)
const HEAT_GDT_LAST_K = Ref{Int}(40)

"""
    toggle_heatgdt_one_click_mode!(enabled::Union{Bool, Nothing}=nothing)

Toggle or set Heat-GDT One-Click mode. When enabled, a single click on a lesion
seeds and runs complete segmentation (K steps) on the GPU and commits immediately,
without requiring mouse hold.
"""
function toggle_heatgdt_one_click_mode!(enabled::Union{Bool, Nothing}=nothing)
    new_val = enabled !== nothing ? enabled : !heatgdt_one_click_mode[]
    heatgdt_one_click_mode[] = new_val
    msg = new_val ? "[Heat-GDT] One-Click Mode ENABLED — single click to segment" : "[Heat-GDT] Wand Mode ENABLED — click & hold to grow"
    try
        set_ai_status!(msg)
    catch; end
    @info msg
    return new_val
end

# ── Vulkan GPU Heat-GDT interactive state ──────────────────────────────────
const _vk_heat_state = Ref{Any}(nothing)            # VulkanHeatDiffusion.HeatDiffusionState or nothing
const _vk_heat_ctx = Ref{Any}(nothing)               # VulkanContext (cached from consumer thread)
const _vk_heat_active = Ref{Bool}(false)              # True while left-click is held AND GPU heat-GDT mode is active
const _vk_heat_total_steps = Ref{Int}(0)              # Accumulated diffusion steps during current hold
const _vk_heat_display_steps = Ref{Int}(0)            # Visual catch-up steps displayed to UI
const _vk_heat_seed = Ref{Tuple{Int,Int,Int}}((0,0,0))  # 3D seed voxel for current interaction
const _vk_heat_last_dispatch = Ref{Float64}(0.0)      # Timestamp of last GPU dispatch (for debouncing)
const _vk_heat_start_time = Ref{Float64}(0.0)         # Wall-clock timestamp of Heat-GDT start (for display theta ramp)
const HEAT_TICK_MIN_INTERVAL_S = 0.05                  # Baseline 50ms interval at speed=12.0
# Display theta ramp: theta_display = max(real_theta, RAMP_START * exp(-RAMP_RATE * elapsed_seconds))
# This makes the lesion appear to grow smoothly from a small dot to the full segmentation
const HEAT_DISPLAY_RAMP_START = 0.5f0                  # Start display threshold (only show very hot center)
const HEAT_DISPLAY_RAMP_RATE  = Ref{Float32}(12.0f0)   # Speed slider value (0.2 .. 25.0)
const heatgdt_steps_per_frame = Ref{Int}(5)            # Diffusion steps per frame refresh (1 .. 20)
const _present_frame_callback = Ref{Union{Nothing, Function}}(nothing)
const _posthoc_cache_gen = Ref{Int}(0)
const _wand_stroke_box_min = Ref{NTuple{3, Int}}((typemax(Int), typemax(Int), typemax(Int)))
const _wand_stroke_box_max = Ref{NTuple{3, Int}}((0, 0, 0))

"""Compute minimum interval (seconds) between Wand ticks from `HEAT_DISPLAY_RAMP_RATE[]` (strictly monotonic, always >= ~12.5Hz)."""
@inline function _current_heat_tick_interval()::Float64
    spd = clamp(Float64(HEAT_DISPLAY_RAMP_RATE[]), 0.2, 25.0)
    return clamp(0.08 / (1.0 + 0.1 * spd), 0.018, 0.08)
end

@inline function _wand_initial_steps(K_target::Int)::Int
    base = clamp(heatgdt_steps_per_frame[], 1, 20)
    return min(max(1, K_target), max(base, 12))
end

@inline function _wand_steps_per_tick(total_steps::Int, max_wand_steps::Int)::Int
    remaining = max(0, max_wand_steps - total_steps)
    remaining <= 0 && return 0
    base = clamp(heatgdt_steps_per_frame[], 1, 20)
    spd = clamp(Float64(HEAT_DISPLAY_RAMP_RATE[]), 0.2, 25.0)
    spd_scale = clamp(sqrt(spd / 12.0), 0.45, 1.8)
    accel = total_steps < 30 ? 1.5 : 1.0
    return min(remaining, max(1, round(Int, base * spd_scale * accel)))
end

function prewarm_heatgdt!(heat_state, vk_ctx, diff_vol; dummy_tex=nothing)
    try
        if diff_vol !== nothing
            w, h, d = size(diff_vol)
            cx = clamp(div(w, 2), 1, w)
            cy = clamp(div(h, 2), 1, h)
            cz = clamp(div(d, 2), 1, d)
            sp = (1.0, 1.0, 1.0)
            _compute_heat_edge_controls(diff_vol, cx, cy, cz, 40, sp)
            _compute_heat_edge_controls(diff_vol, cx, cy, cz, 40, sp; keep_K=true)
        end
        HDS = VulkanHeatDiffusion.HeatDiffusionState
        SP = Tuple{Float64, Float64, Float64}
        EP12 = NTuple{12, Float32}
        EP4 = NTuple{4, Float32}
        VSD = Vector{StateDataFields}
        SRT = Vector{VulkanHeatDiffusion.SliceRenderTarget}
        precompile(reactToHeatGDTStart, (MakieEvents.HeatGDTStartEvent, VSD))
        precompile(reactToHeatGDTTick, (MakieEvents.HeatGDTTickEvent, VSD))
        precompile(reactToHeatGDTStop, (MakieEvents.HeatGDTStopEvent, VSD))
        precompile(reactToHeatGDTPosthocSize, (MakieEvents.HeatGDTPosthocSizeEvent, VSD))
        precompile(execute_one_click_heatgdt!, (VSD, Int, Int, Int))
        precompile(_collect_heatgdt_slice_targets, (VSD, NTuple{3, Int}, NTuple{3, Int}))
        precompile(_sync_heatgdt_display_slices_mem!, (VSD, Vector{Int}, Array{Int16, 3}, String))
        precompile(_sync_heatgdt_mask_state!, (VSD, Array{Int16, 3}, Int, HDS))
        precompile(_compute_heat_edge_controls, (Array{Float32, 3}, Int, Int, Int, Int, SP))
        precompile(_maybe_auto_set_pet_dilation!, (HDS, Array{Float32, 3}, Array{Float32, 3}, Int, Int, Int, EP12))
        precompile(_maybe_auto_set_pet_dilation!, (HDS, Array{Float32, 3}, Nothing, Int, Int, Int, EP12))
        precompile(_maybe_auto_set_pet_dilation!, (HDS, Array{Float32, 3}, Nothing, Int, Int, Int, EP4))
        precompile(_capture_heatgdt_undo_state, (HDS, typeof(vk_ctx)))
        precompile(_push_mask_box_undo!, (String, Int, Int, Bool, Array{Int16, 3}, CartesianIndex{3}, CartesianIndex{3}, Array{Int16, 3}, VSD))
        precompile(_kick_posthoc_rank_cache_async!, (Array{Float32, 3}, Array{Int16, 3}, NTuple{3, Int}, NTuple{3, Int}, Int16, NTuple{3, Int}, SP))
        precompile(_build_posthoc_rank_cache, (Array{Float32, 3}, BitArray{3}, CartesianIndex{3}, CartesianIndex{3}, NTuple{3, Int}, SP))
        precompile(flush_posthoc_finalize!, ())
        precompile(mark_tp_mask_dirty!, (Int,))
        precompile(mark_expert_edit!, (Int,))
        precompile(invalidate_and_recompute_lesion_metrics_async!, (Int, Int, Array{Int16, 3}))
        precompile(VulkanHeatDiffusion.apply_box_mask_to_segvol!, (HDS, Array{Int16, 3}, Int16))
        precompile(VulkanHeatDiffusion.apply_box_mask_to_segvol!, (HDS, Array{Int8, 3}, Int8))
        precompile(VulkanHeatDiffusion.seed_and_step_and_render!, (HDS, typeof(vk_ctx), Int, Int, Int, Int, SRT, UInt32))
        precompile(VulkanHeatDiffusion.step_and_render!, (HDS, typeof(vk_ctx), Int, SRT, UInt32))
        precompile(VulkanHeatDiffusion.render_slices_to_textures!, (HDS, typeof(vk_ctx), SRT, UInt32))
        try
            LER = parentmodule(parentmodule(@__MODULE__)).LesionEditsRecorder
            precompile(LER.get_pending_event_count, (Int, Int))
            precompile(LER.record_heatgdt_event!, (Int, Int, NTuple{3, Int}, Array{Int16, 3}))
            precompile(LER.record_posthoc_event!, (Int, Int, String, Array{Int16, 3}))
        catch; end
        _build_posthoc_rank_cache(
            fill(0.5f0, 3, 3, 3), trues(3, 3, 3),
            CartesianIndex(1, 1, 1), CartesianIndex(3, 3, 3),
            (2, 2, 2), (1.0, 1.0, 1.0)
        )

        # Live lightweight end-to-end handler dry run so dynamic dispatches inside handlers compile on startup
        if dummy_tex !== nothing && heat_state !== nothing && vk_ctx !== nothing && diff_vol !== nothing
            w, h, d = size(diff_vol)
            romcad = parentmodule(@__MODULE__).ReactOnMouseClickAndDrag
            old_tp = current_tp_index[]
            old_id = current_active_lesion_id[]
            old_K = heatgdt_K[]
            old_theta = heatgdt_theta[]
            old_1c = heatgdt_one_click_mode[]
            old_pos = current_viewer_position[]
            old_dil = heatgdt_dilation[]
            old_auto_dil = heatgdt_auto_dilation_active[]
            old_active = _vk_heat_active[]
            old_seed = _vk_heat_seed[]
            old_steps = _vk_heat_total_steps[]
            old_last_sv = HEAT_GDT_LAST_SEG_VOL[]
            old_last_id = HEAT_GDT_LAST_TARGET_ID[]
            old_ph_off = heatgdt_posthoc_size_offset[]
            old_rc = _heatgdt_posthoc_rank_cache[]
            old_btn = romcad.is_left_button_down[]
            old_cb = _present_frame_callback[]
            old_ch = main_event_channel[]
            old_hs = _vk_heat_state[]
            old_hc = _vk_heat_ctx[]
            old_undo_n = lock(UndoStack._undo_lock) do; length(UndoStack._undo_stack); end
            old_bmin = isassigned(HEAT_GDT_UNDO_BOX_MIN) ? HEAT_GDT_UNDO_BOX_MIN[] : nothing
            old_bmax = isassigned(HEAT_GDT_UNDO_BOX_MAX) ? HEAT_GDT_UNDO_BOX_MAX[] : nothing
            old_ulbl = isassigned(HEAT_GDT_UNDO_LABELS) ? HEAT_GDT_UNDO_LABELS[] : nothing
            try
                _vk_heat_state[] = heat_state
                _vk_heat_ctx[] = vk_ctx
                main_event_channel[] = nothing
                _present_frame_callback[] = () -> nothing
                current_tp_index[] = -9999
                current_active_lesion_id[] = 1
                heatgdt_K[] = 1
                heatgdt_theta[] = 0.001f0
                heatgdt_dilation[] = 0
                heatgdt_auto_dilation_active[] = false

                # Allocate uninitialized Array{Int16,3} (calloc/mmap lazy pages) and zero only tiny corner box
                seg_w = Array{Int16, 3}(undef, w, h, d)
                bx, by, bz = min(w, 20), min(h, 20), min(d, 20)
                @views seg_w[1:bx, 1:by, 1:bz] .= 0
                dat_m = DispUtils.StructsManag.ThreeDimRawDat{Int16}(type=Int16, name="Mask", dat=seg_w)
                dims_w = DispUtils.StructsManag.DataToScrollDims(voxelSize=(1.0, 1.0, 1.0))
                sdat_w = DispUtils.StructsManag.FullScrollableDat(dataToScroll=[dat_m], dataToScrollDims=dims_w)
                disp_w = DispUtils.StructsManag.forDisplayObjects()
                disp_w.vulkanTextures = [dummy_tex]
                calc_w = DispUtils.StructsManag.CalcDimsStruct()
                calc_w.mainQuadVertSize = 6
                calc_w.mainImageQuadVert = Float32[1.0f0; zeros(Float32, 31)]
                st_w = StateDataFields(
                    onScrollData=sdat_w,
                    mainForDisplayObjects=disp_w,
                    currentlyDispDat=DispUtils.StructsManag.SingleSliceDat(sliceNumber=1),
                    currentDisplayedSlice=1,
                    calcDimsStruct=calc_w,
                    valueForMasToSet=DispUtils.StructsManag.valueForMasToSetStruct(is_painting_active=true)
                )
                states_w = [st_w]
                sx, sy, sz = min(2, w), min(2, h), min(2, d)
                current_viewer_position[] = CartesianIndex(sx, sy, sz)

                # 1-Click handler dry run
                heatgdt_one_click_mode[] = true
                reactToHeatGDTStart(MakieEvents.HeatGDTStartEvent(0, 0, 256, 256, 1), states_w)

                # Wand Start -> debounced Tick -> Hold Tick -> Drag Tick -> Stop -> Post-Hoc dry run
                heatgdt_one_click_mode[] = false
                romcad.is_left_button_down[] = true
                reactToHeatGDTStart(MakieEvents.HeatGDTStartEvent(0, 0, 256, 256, 1), states_w)
                reactToHeatGDTTick(MakieEvents.HeatGDTTickEvent(), states_w)
                _vk_heat_last_dispatch[] = 0.0
                reactToHeatGDTTick(MakieEvents.HeatGDTTickEvent(), states_w)
                current_viewer_position[] = CartesianIndex(min(w, sx + 3), sy, sz)
                _vk_heat_last_dispatch[] = 0.0
                reactToHeatGDTTick(MakieEvents.HeatGDTTickEvent(), states_w)
                reactToHeatGDTStop(MakieEvents.HeatGDTStopEvent(1), states_w)
                reactToHeatGDTPosthocSize(MakieEvents.HeatGDTPosthocSizeEvent(-0.5), states_w)
            finally
                _vk_heat_active[] = false
                _posthoc_cache_gen[] += 1
                lock(_POSTHOC_FINALIZE_LOCK) do
                    t = _POSTHOC_FINALIZE_TIMER[]
                    if t !== nothing
                        try; close(t); catch; end
                        _POSTHOC_FINALIZE_TIMER[] = nothing
                    end
                    _POSTHOC_FINALIZE_PENDING[] = nothing
                end
                lock(UndoStack._undo_lock) do
                    while length(UndoStack._undo_stack) > old_undo_n
                        pop!(UndoStack._undo_stack)
                    end
                end
                current_tp_index[] = old_tp
                current_active_lesion_id[] = old_id
                heatgdt_K[] = old_K
                heatgdt_theta[] = old_theta
                heatgdt_one_click_mode[] = old_1c
                current_viewer_position[] = old_pos
                heatgdt_dilation[] = old_dil
                heatgdt_auto_dilation_active[] = old_auto_dil
                _vk_heat_active[] = old_active
                _vk_heat_seed[] = old_seed
                _vk_heat_total_steps[] = old_steps
                HEAT_GDT_LAST_SEG_VOL[] = old_last_sv
                HEAT_GDT_LAST_TARGET_ID[] = old_last_id
                heatgdt_posthoc_size_offset[] = old_ph_off
                _heatgdt_posthoc_rank_cache[] = old_rc
                romcad.is_left_button_down[] = old_btn
                _present_frame_callback[] = old_cb
                main_event_channel[] = old_ch
                _vk_heat_state[] = old_hs
                _vk_heat_ctx[] = old_hc
                if old_bmin !== nothing; HEAT_GDT_UNDO_BOX_MIN[] = old_bmin; end
                if old_bmax !== nothing; HEAT_GDT_UNDO_BOX_MAX[] = old_bmax; end
                if old_ulbl !== nothing; HEAT_GDT_UNDO_LABELS[] = old_ulbl; end
            end
        end
    catch e
        @debug "[Heat-GDT] prewarm_heatgdt! non-fatal error: $e"
    end
    return nothing
end

"""Compute post-hoc commit threshold from `base_theta` and inverted `Size ±` slider (`-` = smaller, `+` = larger)."""
@inline function _compute_posthoc_theta(base_theta::Real, slider_val::Real)::Float32
    return clamp(Float32(Float64(base_theta) * (10.0 ^ (-Float64(slider_val) / 3.0))), 1.0f-6, 0.98f0)
end
const heatgdt_posthoc_size_offset = Observable{Float64}(0.0)

function is_heatgdt_mode_active()::Bool
    try
        romcad = parentmodule(@__MODULE__).ReactOnMouseClickAndDrag
        return romcad._heatgdt_mode_active[]
    catch
        try
            romcad = parentmodule(parentmodule(@__MODULE__)).ReactOnMouseClickAndDrag
            return romcad._heatgdt_mode_active[]
        catch; end
    end
    return false
end
# ── Final Commit Threshold ──
# When the user releases the mouse, the GPU heat tensor is thresholded at this value
# to produce discrete integer labels in seg_vol.  Refreshed at each mouse-release
# and each W-toggle-off so downstream code always sees the latest threshold.
const HEAT_GDT_COMMIT_THETA = Ref{Float32}(0.001f0)    # Threshold for GPU→CPU discrete mask conversion
const HEAT_GDT_LAST_DISPLAY_THETA = Ref{Float32}(0.5f0) # Display theta at the moment of last mouse-release
# Post-hoc Size Adjustment State
const HEAT_GDT_UNDO_LABELS = Ref{Array{UInt16, 3}}()
const HEAT_GDT_UNDO_BOX_MIN = Ref{CartesianIndex{3}}()
const HEAT_GDT_UNDO_BOX_MAX = Ref{CartesianIndex{3}}()
const HEAT_GDT_LAST_SEG_VOL = Ref{Any}(nothing)
const HEAT_GDT_LAST_TARGET_ID = Ref{UInt16}(0)

struct HeatGDTPosthocRankCache
    box_min::CartesianIndex{3}
    box_max::CartesianIndex{3}
    bw::Int
    bh::Int
    bd::Int
    n0::Int
    inner_order::Vector{Int32}   # Length N0: ordered from seed (1) outward to full committed mask (N0)
    outer_order::Vector{Int32}   # Remaining box voxels ordered by descending heat / nearest seed
    u_box::Array{Float32, 3}
    seed_xyz::NTuple{3, Int}
    spacing::NTuple{3, Float64}
end

const _heatgdt_posthoc_rank_cache = Ref{Union{Nothing, HeatGDTPosthocRankCache}}(nothing)
const _pending_brush_finalizer = Ref{Union{Nothing, Function}}(nothing)

struct _HeatGDTUndoState
    seg_vol::Any
    target_id::UInt16
    box_min::CartesianIndex{3}
    box_max::CartesianIndex{3}
    undo_labels::Array{UInt16, 3}
    rank_cache::Union{Nothing, HeatGDTPosthocRankCache}
    last_theta::Float32
    commit_theta::Float32
    last_display_theta::Float32
    last_K::Int
    last_spacing::NTuple{3, Float64}
    posthoc_offset::Float64
    dilation::Int
    smoothing::Float32
    u_box::Union{Nothing, Array{Float32, 3}}
    seed_xyz::NTuple{3, Int}
    s_boost::Float32
    edge_params::NTuple{12, Float32}
    accumulated_steps::Int
    gpu_undo_matches::Bool
end

const _wand_pre_snapshot = Ref{Union{Nothing, _HeatGDTUndoState}}(nothing)
const _wand_pre_voxels = Dict{CartesianIndex{3}, Int16}()
const _wand_gpu_backed = Ref{Bool}(false)
const _wand_tp_idx = Ref{Int}(0)
const _wand_active_id = Ref{Int}(0)

function _active_tp_for_mask_edit(stateObjects::Vector{StateDataFields})::Int
    if mri_main_multimodal_mode[] && !isempty(stateObjects)
        p_act = current_hovered_panel[]
        if p_act in (1, 2, 3, 4) && p_act <= length(stateObjects) && stateObjects[p_act].onScrollData.currentTpIndex >= 0
            return stateObjects[p_act].onScrollData.currentTpIndex
        end
    end
    return current_tp_index[] > 0 ? current_tp_index[] : current_tp_index[]
end

function _wand_record_box_pre_voxels!(seg_vol, box_min, box_max)
    seg_vol === nothing && return
    w, h, d = size(seg_vol)
    x0 = clamp(box_min[1], 1, w); x1 = clamp(box_max[1], x0, w)
    y0 = clamp(box_min[2], 1, h); y1 = clamp(box_max[2], y0, h)
    z0 = clamp(box_min[3], 1, d); z1 = clamp(box_max[3], z0, d)
    @inbounds for z in z0:z1, y in y0:y1, x in x0:x1
        c = CartesianIndex(x, y, z)
        if !haskey(_wand_pre_voxels, c)
            _wand_pre_voxels[c] = Int16(round(Int, seg_vol[c]))
        end
    end
end

function _capture_heatgdt_undo_state(heat_state, vk_ctx; gpu_backed_for_next::Bool=false)::Union{Nothing, _HeatGDTUndoState}
    if HEAT_GDT_LAST_SEG_VOL[] === nothing || !isassigned(HEAT_GDT_UNDO_LABELS) ||
       !isassigned(HEAT_GDT_UNDO_BOX_MIN) || !isassigned(HEAT_GDT_UNDO_BOX_MAX)
        return nothing
    end
    rc = _heatgdt_posthoc_rank_cache[]
    u_box_snap = if rc !== nothing
        copy(rc.u_box)
    elseif heat_state !== nothing && vk_ctx !== nothing && heat_state.is_initialized && heat_state.accumulated_steps > 0
        try
            VulkanHeatDiffusion.read_heat_box_to_cpu(heat_state, vk_ctx)
        catch
            nothing
        end
    else
        nothing
    end
    seed_xyz = if rc !== nothing
        rc.seed_xyz
    elseif heat_state !== nothing
        (heat_state.seed_x, heat_state.seed_y, heat_state.seed_z)
    else
        (0, 0, 0)
    end
    s_boost = heat_state !== nothing ? heat_state.current_s_boost : 1.0f0
    ep = heat_state !== nothing ? heat_state.current_edge_params : (0.20f0, 0.20f0, 0.20f0, 0.20f0, 0.20f0, 0.20f0, 0.05f0, 0.85f0, 12.0f0, 1.0f0, 0.0f0, 0.0f0)
    steps = heat_state !== nothing ? heat_state.accumulated_steps : max(1, HEAT_GDT_LAST_K[])
    return _HeatGDTUndoState(
        HEAT_GDT_LAST_SEG_VOL[],
        HEAT_GDT_LAST_TARGET_ID[],
        HEAT_GDT_UNDO_BOX_MIN[],
        HEAT_GDT_UNDO_BOX_MAX[],
        copy(HEAT_GDT_UNDO_LABELS[]),
        rc,
        HEAT_GDT_LAST_THETA[],
        HEAT_GDT_COMMIT_THETA[],
        HEAT_GDT_LAST_DISPLAY_THETA[],
        HEAT_GDT_LAST_K[],
        HEAT_GDT_LAST_SPACING[],
        Float64(heatgdt_posthoc_size_offset[]),
        Int(heatgdt_dilation[]),
        Float32(heatgdt_smoothing_sigma[]),
        u_box_snap,
        seed_xyz,
        s_boost,
        ep,
        steps,
        gpu_backed_for_next
    )
end

function _restore_heatgdt_undo_state!(prev::Union{Nothing, _HeatGDTUndoState}, stateObjects::Vector{StateDataFields})
    heat_state = _vk_heat_state[]
    vk_ctx = _vk_heat_ctx[]
    if prev === nothing
        _heatgdt_posthoc_rank_cache[] = nothing
        HEAT_GDT_LAST_SEG_VOL[] = nothing
        HEAT_GDT_LAST_TARGET_ID[] = UInt16(0)
        HEAT_GDT_COMMIT_THETA[] = heatgdt_theta[]
        HEAT_GDT_LAST_THETA[] = heatgdt_theta[]
        HEAT_GDT_LAST_DISPLAY_THETA[] = HEAT_DISPLAY_RAMP_START
        if abs(Float64(heatgdt_posthoc_size_offset[])) > 1.0e-6
            heatgdt_posthoc_size_offset[] = 0.0
        end
        if heat_state !== nothing
            heat_state.has_gpu_undo_snapshot = false
            heat_state.accumulated_steps = 0
        end
        return
    end

    HEAT_GDT_LAST_SEG_VOL[] = prev.seg_vol
    HEAT_GDT_LAST_TARGET_ID[] = prev.target_id
    HEAT_GDT_UNDO_BOX_MIN[] = prev.box_min
    HEAT_GDT_UNDO_BOX_MAX[] = prev.box_max
    HEAT_GDT_UNDO_LABELS[] = copy(prev.undo_labels)
    _heatgdt_posthoc_rank_cache[] = prev.rank_cache
    HEAT_GDT_LAST_THETA[] = prev.last_theta
    HEAT_GDT_COMMIT_THETA[] = prev.commit_theta
    HEAT_GDT_LAST_DISPLAY_THETA[] = prev.last_display_theta
    HEAT_GDT_LAST_K[] = prev.last_K
    HEAT_GDT_LAST_SPACING[] = prev.last_spacing

    if abs(Float64(heatgdt_posthoc_size_offset[]) - prev.posthoc_offset) > 1.0e-6
        heatgdt_posthoc_size_offset[] = prev.posthoc_offset
    end
    if Int(heatgdt_dilation[]) != prev.dilation
        heatgdt_dilation[] = prev.dilation
    end
    if abs(Float32(heatgdt_smoothing_sigma[]) - prev.smoothing) > 1.0f-4
        heatgdt_smoothing_sigma[] = prev.smoothing
    end

    if heat_state !== nothing && vk_ctx !== nothing && heat_state.is_initialized
        bmin_t = (prev.box_min[1], prev.box_min[2], prev.box_min[3])
        bmax_t = (prev.box_max[1], prev.box_max[2], prev.box_max[3])
        restored_gpu = false
        if prev.gpu_undo_matches && heat_state.has_gpu_undo_snapshot
            restored_gpu = VulkanHeatDiffusion.restore_heat_state_gpu!(heat_state, vk_ctx; theta=prev.commit_theta)
        end
        if !restored_gpu && prev.u_box !== nothing && prev.seed_xyz[1] > 0
            VulkanHeatDiffusion.upload_heat_box_to_gpu!(
                heat_state, vk_ctx, prev.u_box, bmin_t, bmax_t;
                seed_xyz=prev.seed_xyz, spacing=prev.last_spacing,
                s_boost=prev.s_boost, edge_params=prev.edge_params,
                dilation_radius=prev.dilation,
                accumulated_steps=max(1, prev.accumulated_steps),
                theta=prev.commit_theta
            )
        end
        if abs(heat_state.current_smoothing_sigma - prev.smoothing) > 0.01f0 && heat_state.diffusivity_uploaded
            VulkanHeatDiffusion.apply_gaussian_smoothing!(heat_state, vk_ctx, prev.smoothing)
        end
    end
end

function _write_mask_val!(arr::AbstractArray{T, 3}, idx::CartesianIndex{3}, val::Int16) where {T}
    @inbounds if T == Int8
        arr[idx] = Int8(clamp(val, Int16(-128), Int16(127)))
    elseif T <: Unsigned
        arr[idx] = T(max(Int16(0), val))
    elseif T <: AbstractFloat
        arr[idx] = T(val)
    else
        arr[idx] = T(val)
    end
end

function _sync_mask_box_or_coords!(vol3d::AbstractArray{T, 3}, box_min::Union{Nothing, CartesianIndex{3}},
                                  box_max::Union{Nothing, CartesianIndex{3}},
                                  pre_vals_box::Union{Nothing, Array{Int16, 3}},
                                  sparse_changes::Union{Nothing, Vector{Tuple{CartesianIndex{3}, Int16}}}) where {T}
    if sparse_changes !== nothing
        @inbounds for (c, v) in sparse_changes
            checkbounds(Bool, vol3d, c) && _write_mask_val!(vol3d, c, v)
        end
    elseif box_min !== nothing && box_max !== nothing && pre_vals_box !== nothing
        x0, y0, z0 = box_min[1], box_min[2], box_min[3]
        x1, y1, z1 = box_max[1], box_max[2], box_max[3]
        @inbounds for kz in 1:(z1 - z0 + 1), ky in 1:(y1 - y0 + 1), kx in 1:(x1 - x0 + 1)
            c = CartesianIndex(x0 + kx - 1, y0 + ky - 1, z0 + kz - 1)
            checkbounds(Bool, vol3d, c) && _write_mask_val!(vol3d, c, pre_vals_box[kx, ky, kz])
        end
    end
end

function _apply_mask_undo_patch!(
    tp_idx::Int,
    target_id::Int,
    is_anatomy::Bool,
    seg_vol_fallback,
    stateObjects::Vector{StateDataFields};
    box_min::Union{Nothing, CartesianIndex{3}}=nothing,
    box_max::Union{Nothing, CartesianIndex{3}}=nothing,
    pre_vals_box::Union{Nothing, Array{Int16, 3}}=nothing,
    sparse_changes::Union{Nothing, Vector{Tuple{CartesianIndex{3}, Int16}}}=nothing,
    heat_prev::Union{Nothing, _HeatGDTUndoState}=nothing,
    restore_heat::Bool=false,
    revert_recorder::Bool=true,
    recorder_target_events::Int=-1,
    description::String=""
)
    entry = lock(_tp_cache_lock) do
        haskey(tp_data_cache, tp_idx) ? tp_data_cache[tp_idx] : nothing
    end

    canonical_vol = seg_vol_fallback
    if entry !== nothing
        if is_anatomy
            if entry.anat_i16 !== nothing
                _sync_mask_box_or_coords!(entry.anat_i16, box_min, box_max, pre_vals_box, sparse_changes)
                canonical_vol = entry.anat_i16
            end
            if entry.anatomy !== nothing && entry.anatomy !== entry.anat_i16
                _sync_mask_box_or_coords!(entry.anatomy, box_min, box_max, pre_vals_box, sparse_changes)
                canonical_vol === nothing && (canonical_vol = entry.anatomy)
            end
            mark_tp_anatomy_dirty!(tp_idx)
        else
            if entry.mask_i16 !== nothing
                _sync_mask_box_or_coords!(entry.mask_i16, box_min, box_max, pre_vals_box, sparse_changes)
                canonical_vol = entry.mask_i16
            end
            if entry.mask !== nothing && entry.mask !== entry.mask_i16
                _sync_mask_box_or_coords!(entry.mask, box_min, box_max, pre_vals_box, sparse_changes)
                canonical_vol === nothing && (canonical_vol = entry.mask)
            end
            mark_tp_mask_dirty!(tp_idx)
        end
    end

    # Also patch seg_vol_fallback if distinct, plus any panel dataToScroll array for this TP
    touched_ids = UInt[]
    if canonical_vol !== nothing
        push!(touched_ids, objectid(canonical_vol))
    end
    if seg_vol_fallback !== nothing && !(objectid(seg_vol_fallback) in touched_ids)
        _sync_mask_box_or_coords!(seg_vol_fallback, box_min, box_max, pre_vals_box, sparse_changes)
        push!(touched_ids, objectid(seg_vol_fallback))
        canonical_vol === nothing && (canonical_vol = seg_vol_fallback)
    end
    target_names = is_anatomy ? ("Anatomy",) : ("Mask", "segmentation", "manualModif")
    for (pi, st) in enumerate(stateObjects)
        p_tp = (compare_mode[] && pi in (5, 6, 7, 8, 9)) ? compare_right_tp[] : current_tp_index[]
        if mri_main_multimodal_mode[] && pi in (1, 2, 3, 4) && st.onScrollData.currentTpIndex >= 0
            p_tp = st.onScrollData.currentTpIndex
        end
        p_tp == tp_idx || continue
        for dat in st.onScrollData.dataToScroll
            if dat.name in target_names && !(objectid(dat.dat) in touched_ids)
                _sync_mask_box_or_coords!(dat.dat, box_min, box_max, pre_vals_box, sparse_changes)
                push!(touched_ids, objectid(dat.dat))
                canonical_vol === nothing && (canonical_vol = dat.dat)
            end
        end
    end

    if restore_heat
        _restore_heatgdt_undo_state!(heat_prev, stateObjects)
    end

    if !is_anatomy && revert_recorder && canonical_vol !== nothing && target_id > 0
        try
            LER = parentmodule(parentmodule(@__MODULE__)).LesionEditsRecorder
            if recorder_target_events >= 0
                LER.rollback_events_to!(tp_idx, target_id, recorder_target_events, canonical_vol)
            else
                LER.undo_last_event!(tp_idx, target_id, canonical_vol)
            end
        catch; end
    end

    if !is_anatomy && (tp_idx in mri_compare_tps || mri_main_multimodal_mode[] || mri_compare_mode[])
        bbox_sync = if box_min !== nothing && box_max !== nothing
            (box_min[1]:box_max[1], box_min[2]:box_max[2], box_min[3]:box_max[3])
        elseif sparse_changes !== nothing && !isempty(sparse_changes)
            xs = [c[1][1] for c in sparse_changes]
            ys = [c[1][2] for c in sparse_changes]
            zs = [c[1][3] for c in sparse_changes]
            (minimum(xs):maximum(xs), minimum(ys):maximum(ys), minimum(zs):maximum(zs))
        else
            nothing
        end
        if bbox_sync !== nothing
            try; sync_mri_mask_across_modalities!(tp_idx, bbox_sync); catch; end
        end
    end

    for (pi, st) in enumerate(stateObjects)
        try
            _force_texture_upload!(stateObjects, pi)
            if st.mainForDisplayObjects.vulkanPipelineState !== nothing
                st.mainForDisplayObjects.vulkanPipelineState.ubo_dirty = true
            end
        catch
            st.isSliceChanged = true
        end
    end

    if target_id > 0 && canonical_vol !== nothing
        _invalidate_lesion_caches(target_id)
        try
            invalidate_and_recompute_lesion_metrics_async!(target_id, tp_idx, canonical_vol)
        catch; end
    end

    try
        LMW = _get_lmw()
        if LMW !== nothing
            LMW.request_autosave(skip_dictation=true)
        end
    catch; end

    if !isempty(description)
        try
            set_ai_status!("[Undo] Reverted: $description")
        catch; end
    end
end

function _push_mask_box_undo!(desc::String, tp_idx::Int, target_id::Int, is_anatomy::Bool,
                              seg_vol, box_min::CartesianIndex{3}, box_max::CartesianIndex{3},
                              pre_vals_box::Array{Int16, 3}, stateObjects::Vector{StateDataFields};
                              heat_prev::Union{Nothing, _HeatGDTUndoState}=nothing,
                              restore_heat::Bool=false, revert_recorder::Bool=true,
                              group_key::Any=nothing, coalesce_window_s::Float64=1.0,
                              recorder_target_events::Int=-1)
    undo_fn = function()
        _apply_mask_undo_patch!(
            tp_idx, target_id, is_anatomy, seg_vol, stateObjects;
            box_min=box_min, box_max=box_max, pre_vals_box=pre_vals_box,
            heat_prev=heat_prev, restore_heat=restore_heat,
            revert_recorder=revert_recorder,
            recorder_target_events=recorder_target_events,
            description=desc
        )
    end
    rec = UndoStack.UndoRecord(desc, undo_fn, time(), group_key)
    if group_key !== nothing
        UndoStack.push_or_coalesce_undo!(rec; coalesce_window_s=coalesce_window_s)
    else
        UndoStack.push_undo!(rec)
    end
end

function push_mask_sparse_undo!(desc::String, tp_idx::Int, target_id::Int, is_anatomy::Bool,
                                seg_vol, sparse_changes::Vector{Tuple{CartesianIndex{3}, Int16}},
                                stateObjects::Vector{StateDataFields};
                                revert_recorder::Bool=true)
    isempty(sparse_changes) && return
    undo_fn = function()
        _apply_mask_undo_patch!(
            tp_idx, target_id, is_anatomy, seg_vol, stateObjects;
            sparse_changes=sparse_changes,
            revert_recorder=revert_recorder, description=desc
        )
    end
    UndoStack.push_undo!(UndoStack.UndoRecord(desc, undo_fn, time()))
end

function _build_posthoc_rank_cache(
    u_box::Array{Float32, 3},
    mask_box::AbstractArray{Bool, 3},
    box_min::CartesianIndex{3},
    box_max::CartesianIndex{3},
    seed_xyz::NTuple{3, Int},
    spacing::NTuple{3, Float64}
)::HeatGDTPosthocRankCache
    bw, bh, bd = size(u_box)
    scx = clamp(seed_xyz[1] - box_min[1] + 1, 1, bw)
    scy = clamp(seed_xyz[2] - box_min[2] + 1, 1, bh)
    scz = clamp(seed_xyz[3] - box_min[3] + 1, 1, bd)
    sx, sy, sz = spacing[1] > 0 ? spacing[1] : 1.0, spacing[2] > 0 ? spacing[2] : 1.0, spacing[3] > 0 ? spacing[3] : 1.0
    seed_lin = Int32(scx + (scy - 1) * bw + (scz - 1) * bw * bh)

    inner_keys = Tuple{Bool, Float32, Float64, Int32}[]
    outer_keys = Tuple{Float32, Float64, Int32}[]
    n_tot = bw * bh * bd
    sizehint!(outer_keys, n_tot)

    @inbounds for kz in 1:bd
        dz2 = ((kz - scz) * sz)^2
        for ky in 1:bh
            dy2 = ((ky - scy) * sy)^2
            for kx in 1:bw
                lin = Int32(kx + (ky - 1) * bw + (kz - 1) * bw * bh)
                d2 = ((kx - scx) * sx)^2 + dy2 + dz2
                uval = u_box[lin]
                if mask_box[lin]
                    is_seed = (lin == seed_lin)
                    push!(inner_keys, (is_seed, uval, -d2, lin))
                else
                    push!(outer_keys, (uval, -d2, lin))
                end
            end
        end
    end

    # Exact seed first, then highest heat u, then closest to seed
    sort!(inner_keys, by = x -> (x[1], x[2], x[3]), rev = true)
    sort!(outer_keys, by = x -> (x[1], x[2]), rev = true)

    inner_order = Int32[x[4] for x in inner_keys]
    outer_order = Int32[x[3] for x in outer_keys]
    return HeatGDTPosthocRankCache(
        box_min, box_max, bw, bh, bd,
        length(inner_order), inner_order, outer_order,
        u_box, seed_xyz, spacing
    )
end

@inline function _compute_posthoc_target_count(N0::Int, Nmax::Int, slider_val::Real)::Int
    N0 <= 0 && return 0
    s = Float64(slider_val)
    R0 = cbrt(Float64(N0))
    if s <= 0.0
        t = clamp((10.0 + s) / 10.0, 0.0, 1.0)
        R = 1.0 + (R0 - 1.0) * t
        return clamp(round(Int, R^3), 1, N0)
    else
        t = clamp(s / 6.0, 0.0, 1.0)
        Rmax = max(R0 * 2.0, R0 + 4.0)
        R = R0 + (Rmax - R0) * t
        return clamp(round(Int, R^3), N0, max(N0, Nmax))
    end
end

function _apply_posthoc_rank_mask!(
    seg_vol::AbstractArray{T, 3},
    undo_labels::AbstractArray{<:Integer, 3},
    rc::HeatGDTPosthocRankCache,
    target_n::Int,
    label_val::T
)::Int where {T}
    bx0, by0, bz0 = rc.box_min[1], rc.box_min[2], rc.box_min[3]
    bx1, by1, bz1 = rc.box_max[1], rc.box_max[2], rc.box_max[3]
    @inbounds seg_vol[bx0:bx1, by0:by1, bz0:bz1] .= T.(undo_labels)

    n_inner = min(max(0, target_n), rc.n0)
    n_outer = min(max(0, target_n - rc.n0), length(rc.outer_order))
    bw, bh = rc.bw, rc.bh
    stride_z = bw * bh

    @inbounds for i in 1:n_inner
        lin = Int(rc.inner_order[i]) - 1
        kz = div(lin, stride_z)
        rem_z = lin - kz * stride_z
        ky = div(rem_z, bw)
        kx = rem_z - ky * bw
        seg_vol[bx0 + kx, by0 + ky, bz0 + kz] = label_val
    end
    @inbounds for i in 1:n_outer
        lin = Int(rc.outer_order[i]) - 1
        kz = div(lin, stride_z)
        rem_z = lin - kz * stride_z
        ky = div(rem_z, bw)
        kx = rem_z - ky * bw
        seg_vol[bx0 + kx, by0 + ky, bz0 + kz] = label_val
    end
    return n_inner + n_outer
end

function _refresh_posthoc_rank_cache_from_gpu!(heat_state, vk_ctx, seg_vol, label_val, seed_xyz, spacing)
    box_min = heat_state.current_box_min
    box_max = heat_state.current_box_max
    cmin = CartesianIndex(box_min[1], box_min[2], box_min[3])
    cmax = CartesianIndex(box_max[1], box_max[2], box_max[3])
    mask_box = VulkanHeatDiffusion.read_mask_box_from_staging(heat_state)
    if mask_box === nothing
        mask_box = BitArray(seg_vol[box_min[1]:box_max[1], box_min[2]:box_max[2], box_min[3]:box_max[3]] .== label_val)
    end
    u_box = VulkanHeatDiffusion.read_heat_box_to_cpu(heat_state, vk_ctx)
    if u_box !== nothing && size(u_box) == size(mask_box)
        _heatgdt_posthoc_rank_cache[] = _build_posthoc_rank_cache(u_box, mask_box, cmin, cmax, seed_xyz, spacing)
    else
        _heatgdt_posthoc_rank_cache[] = nothing
    end
end

"""
    reload_heatgdt_diffusivity_for_tp!(new_tp::Int; force::Bool=false)

Load the per-timepoint diffusivity field from the HDF5 file's TP group
(e.g. `BASELINE/diffusivity` for tp=0, `TFM_.../diffusivity` for followups).
Supports modality selection (`:combined`, `:ct_only`, `:pet_only`) via
`heatgdt_edge_modality[]`. If the selected modality dataset is missing,
falls back gracefully to `diffusivity`.
"""
const _tp_diffusivity_cache = Dict{Any, Array{Float32, 3}}()

function reload_heatgdt_diffusivity_for_tp!(new_tp::Int; force::Bool=false)
    mod = heatgdt_edge_modality[]
    if !force && InferenceClient._heatgdt_diffusivity_tp[] == new_tp && heatgdt_current_loaded_modality[] == mod
        return
    end
    
    cache_key = (new_tp, mod)
    local diff_vol::Union{Nothing, Array{Float32, 3}} = nothing
    if haskey(_tp_diffusivity_cache, cache_key)
        diff_vol = _tp_diffusivity_cache[cache_key]
    elseif mod === :combined && haskey(_tp_diffusivity_cache, new_tp)
        diff_vol = _tp_diffusivity_cache[new_tp]
    else
        h5_path = !isempty(h5_save_path_ref[]) && isfile(h5_save_path_ref[]) ? h5_save_path_ref[] : h5_path_ref[]
        if !isempty(h5_path) && isfile(h5_path)
            try
                HDF5.h5open(h5_path, "r") do h5
                    group_name = if new_tp == 0
                        "BASELINE"
                    elseif haskey(h5, "TFM_Transform_FollowUp_to_Baseline_$(new_tp).tfm")
                        "TFM_Transform_FollowUp_to_Baseline_$(new_tp).tfm"
                    else
                        all_keys = keys(h5)
                        study_keys = filter(k -> !(k in ("_meta_", "ATLAS", "CENTROIDS", "BONE_SUBSEG")), all_keys)
                        sort!(study_keys, by = x -> startswith(x, "BASELINE") ? -1 : (m = match(r"_(\d+)\.", x); m !== nothing ? parse(Int, m.captures[1]) : 999))
                        tp_idx_1 = new_tp + 1
                        tp_idx_1 <= length(study_keys) ? study_keys[tp_idx_1] : ""
                    end
                    
                    target_dataset = if mod === :ct_only
                        "diffusivity_ct"
                    elseif mod === :pet_only
                        "diffusivity_pet"
                    else
                        "diffusivity"
                    end
                    
                    if !isempty(group_name) && haskey(h5, group_name)
                        grp = h5[group_name]
                        use_baseline_ct = false
                        ds_to_read = if haskey(grp, target_dataset)
                            target_dataset
                        elseif mod === :ct_only && haskey(h5, "BASELINE") && haskey(h5["BASELINE"], "diffusivity_ct")
                            @info "[HeatDiffusion] '$target_dataset' not found in $group_name, using 'BASELINE/diffusivity_ct'"
                            use_baseline_ct = true
                            "diffusivity_ct"
                        elseif haskey(grp, "diffusivity")
                            @info "[HeatDiffusion] '$target_dataset' not found in $group_name, falling back to 'diffusivity'"
                            "diffusivity"
                        else
                            ""
                        end
                        
                        if !isempty(ds_to_read)
                            src_grp = use_baseline_ct ? h5["BASELINE"] : grp
                            src_name = use_baseline_ct ? "BASELINE" : group_name
                            @info "[HeatDiffusion] Loading $ds_to_read for TP=$new_tp (modality=$mod) from HDF5 group: $src_name"
                            diff_vol = Float32.(read(src_grp[ds_to_read]))
                            
                            is_preflipped = haskey(h5, "_meta_/preflipped") && read(h5["_meta_/preflipped"]) == 1
                            if !is_preflipped
                                diff_vol = reverse(diff_vol, dims=2)
                            end
                            if ds_to_read == target_dataset || use_baseline_ct
                                _tp_diffusivity_cache[cache_key] = diff_vol
                            end
                            if ds_to_read == "diffusivity" && !use_baseline_ct
                                _tp_diffusivity_cache[(new_tp, :combined)] = diff_vol
                                _tp_diffusivity_cache[new_tp] = diff_vol
                            end
                        else
                            @warn "[HeatDiffusion] Neither '$target_dataset' nor 'diffusivity' found in HDF5 group '$group_name' for TP=$new_tp."
                        end
                    end
                end
            catch e
                @warn "[HeatDiffusion] Failed to load diffusivity from HDF5 for TP=$new_tp: $e"
            end
        end
    end
    
    if diff_vol !== nothing
        heatgdt_current_loaded_modality[] = mod
        InferenceClient.precompute_heatgdt_diffusivity(diff_vol; tp_index=new_tp)
        # Re-upload or re-initialize GPU pipeline for new timepoint / modality
        vk_ctx = _vk_heat_ctx[]
        if vk_ctx !== nothing
            parentmodule(@__MODULE__).ensure_heatgdt_gpu!(vk_ctx; force_reload=true)
        end
    else
        # No TP-specific diffusivity found
        # Clear current diffusivity so the GPU doesn't use a stale tensor
        InferenceClient._heatgdt_diffusivity[] = nothing
        InferenceClient._heatgdt_diffusivity_tp[] = -1
        parentmodule(@__MODULE__)._vk_heat_uploaded[] = false
    end
end

"""
    switch_heatgdt_edge_modality!(new_mod::Symbol, vk_ctx=nothing)

Switch the edge guidance modality (:combined, :ct_only, or :pet_only)
and immediately reload the appropriate diffusivity field onto GPU.
"""
function switch_heatgdt_edge_modality!(new_mod::Symbol, vk_ctx=nothing)
    if !(new_mod in (:combined, :ct_only, :pet_only))
        @warn "[HeatDiffusion] Invalid edge modality: $new_mod (must be :combined, :ct_only, or :pet_only)"
        return
    end
    @info "[HeatDiffusion] Switching edge modality from $(heatgdt_edge_modality[]) to $new_mod"
    heatgdt_edge_modality[] = new_mod
    if vk_ctx !== nothing
        _vk_heat_ctx[] = vk_ctx
    end
    cur_tp = max(0, current_tp_index[])
    reload_heatgdt_diffusivity_for_tp!(cur_tp; force=true)

    mod_lbl = new_mod === :ct_only ? "CT Only" : (new_mod === :pet_only ? "PET Only" : "Combined")
    is_uploaded = isdefined(parentmodule(@__MODULE__), :_vk_heat_uploaded) && parentmodule(@__MODULE__)._vk_heat_uploaded[]
    status_msg = is_uploaded ? "[Heat-GDT] Edge modality: $mod_lbl (GPU ready)" : "[Heat-GDT] Edge modality: $mod_lbl (loaded)"
    try
        set_ai_status!(status_msg)
    catch; end
end

# Internal inference queue — serializes all Docker communication through a single worker thread
struct InferenceJob
    algorithm::String
    ct_vol::Array{Float32, 3}
    pet_vol::Array{Float32, 3}
    points_vol::Array{Float32, 3}
    cx::Int
    cy::Int
    cz::Int
    active_id::Int
    seg_vol::Any  # Reference to the live mask volume (Array{Int16,3})
    main_channel::Any  # Channel{Any} or ChannelProxy (parallel startup)
    scribble_coords::Vector{Vector{Int}}  # Pre-extracted 0-indexed [x,y,z] coords for nnInteractive fast path
    negative_coords::Vector{Vector{Int}}  # Negative points for nnInteractive
    spacing::Tuple{Float64,Float64,Float64}  # Real CT voxel spacing for correct AI model behavior
end

const inference_queue = Channel{InferenceJob}(8)

# Persistent worker thread — started once, processes jobs sequentially (no race conditions)
function start_inference_worker()
    Threads.@spawn begin
        @debug "[AI Worker] Inference worker thread started."
        while true
            try
                job = take!(inference_queue)
                if !InferenceClient.is_ai_enabled()
                    set_ai_status!("[AI Disabled] Restart app with AI enabled or run worker on port 5005")
                    continue
                end
                
                set_ai_status!("[Sending] to Docker ($(job.algorithm))...")
                @debug "[AI Worker] Processing $(job.algorithm) at ($(job.cx),$(job.cy),$(job.cz)) for lesion $(job.active_id)..."
                
                mask = nothing
                if job.algorithm == "NNInteractive"
                    # Fast path: use pre-extracted scribble coordinates (skip findall)
                    if !isempty(job.scribble_coords)
                        mask = InferenceClient.run_nninteractive(
                            job.ct_vol, job.pet_vol, job.scribble_coords, job.negative_coords,
                            job.cx, job.cy, job.cz; spacing=job.spacing)
                    else
                        mask = InferenceClient.run_nninteractive(
                            job.ct_vol, job.pet_vol, job.points_vol,
                            job.cx, job.cy, job.cz; spacing=job.spacing)
                    end
                elseif job.algorithm == "HELPNet (AI)"
                    mask = InferenceClient.run_helpnet_inference(
                        job.ct_vol, job.pet_vol, job.points_vol,
                        job.cx, job.cy, job.cz)
                elseif job.algorithm == "Heat-GDT"
                    # Heat-GDT runs natively in Julia — no Docker/TCP needed
                    # Uses precomputed diffusivity field + self-normalizing adaptive edge PDE solver
                    K_val = heatgdt_K[]
                    theta_val = heatgdt_theta[]
                    s_boost, edge_params, K_val = _compute_heat_edge_controls(
                        InferenceClient._heatgdt_diffusivity[], job.cx, job.cy, job.cz, K_val, job.spacing
                    )
                    if !heatgdt_adaptive_contrast[] || InferenceClient._heatgdt_diffusivity[] === nothing
                        edge_params = nothing
                    end
                    set_ai_status!("[Processing] Heat-GDT PDE solver (K=$K_val, θ=$theta_val, s_boost=$(round(s_boost, digits=2)))...")
                    mask = InferenceClient.run_heatgdt(
                        job.ct_vol, job.pet_vol, job.points_vol,
                        job.cx, job.cy, job.cz;
                        K=K_val, theta=theta_val, spacing=job.spacing, s_boost=s_boost, edge_params=edge_params)
                else
                    @debug "[AI Worker] WARNING: Unknown algorithm: $(job.algorithm)"
                    set_ai_status!("[Warning] Unknown algorithm: $(job.algorithm)")
                    continue
                end
                
                if mask !== nothing
                    voxel_count = count(mask .> 0)
                    set_ai_status!("[Applying] result ($voxel_count voxels)...")
                    @debug "[AI Worker] Docker returned mask with $voxel_count voxels. Posting to channel."
                else
                    if !InferenceClient.is_worker_reachable()
                        err = InferenceClient.get_last_ai_error()
                        msg = isempty(err) ? "[Error] AI worker unreachable on port $(InferenceClient.get_ai_port()). Is Docker running?" : "[Error] AI offline: $err"
                        set_ai_status!(msg)
                        println("[AI Worker] $msg"); flush(stdout)
                    else
                        err = InferenceClient.get_last_ai_error()
                        msg = isempty(err) ? "[Warning] AI model returned no mask (inference returned empty)." : "[Warning] $err"
                        set_ai_status!(msg)
                        println("[AI Worker] $msg"); flush(stdout)
                    end
                end
                
                # Post result back to main event channel via on_next! multiple dispatch
                put!(job.main_channel, AIInferenceResultEvent(
                    job.algorithm, job.active_id,
                    job.cx, job.cy, job.cz,
                    mask, job.seg_vol))
                    
            catch e
                if e isa InvalidStateException  # channel closed
                    @debug "[AI Worker] Queue closed, shutting down."
                    break
                end
                err_msg = sprint(showerror, e)
                @debug "[AI Worker] ERROR: $err_msg"
                @debug "Error trace" exception=(e, catch_backtrace())
                set_ai_status!("[Error] AI Worker Error: $err_msg")
                try
                    open("/tmp/medeye3d_errors.log", "a") do f
                        println(f, "$(Dates.now()) AI Worker ERROR: $err_msg")
                        println(f, sprint(showerror, e, catch_backtrace()))
                        println(f, "---")
                    end
                catch; end
            end
        end
    end
end

function find_lesion_center(dat::AbstractArray{T, 3}, lesion_id::Float32) where T
    target = round(T, lesion_id)
    sx, sy, sz = size(dat)
    sum_x = 0; sum_y = 0; sum_z = 0; n = 0
    @inbounds for z in 1:sz, y in 1:sy, x in 1:sx
        v = dat[x, y, z]
        if v == target || abs(Float32(v) - lesion_id) < 0.1f0
            sum_x += x
            sum_y += y
            sum_z += z
            n += 1
        end
    end
    if n == 0
        return nothing
    end
    cx = clamp(round(Int, sum_x / n), 1, sx)
    cy = clamp(round(Int, sum_y / n), 1, sy)
    cz = clamp(round(Int, sum_z / n), 1, sz)
    v_cent = @inbounds dat[cx, cy, cz]
    if v_cent == target || abs(Float32(v_cent) - lesion_id) < 0.1f0
        return [cx, cy, cz]
    end

    # Arithmetic mean landed on background (hollow, curved, or multi-component lesion):
    # snap to the voxel on the dominant axial slice closest to its 2D centroid.
    best_z = cz
    best_cnt = 0
    best_sum_x = 0
    best_sum_y = 0
    @inbounds for z in 1:sz
        cnt_z = 0; sx_z = 0; sy_z = 0
        for y in 1:sy, x in 1:sx
            v = dat[x, y, z]
            if v == target || abs(Float32(v) - lesion_id) < 0.1f0
                cnt_z += 1
                sx_z += x
                sy_z += y
            end
        end
        if cnt_z > best_cnt
            best_cnt = cnt_z
            best_z = z
            best_sum_x = sx_z
            best_sum_y = sy_z
        end
    end
    best_cnt == 0 && return nothing
    mx = best_sum_x / best_cnt
    my = best_sum_y / best_cnt
    v_2d = @inbounds dat[clamp(round(Int, mx), 1, sx), clamp(round(Int, my), 1, sy), best_z]
    if v_2d == target || abs(Float32(v_2d) - lesion_id) < 0.1f0
        return [clamp(round(Int, mx), 1, sx), clamp(round(Int, my), 1, sy), best_z]
    end
    bx = cx; by = cy
    best_d2 = Inf
    @inbounds for y in 1:sy, x in 1:sx
        v = dat[x, y, best_z]
        if v == target || abs(Float32(v) - lesion_id) < 0.1f0
            d2 = (x - mx)^2 + (y - my)^2
            if d2 < best_d2
                best_d2 = d2
                bx = x; by = y
            end
        end
    end
    return [bx, by, best_z]
end

"""
Fast single-pass accumulator to precompute centroids for ALL unique lesion IDs in a mask volume.
Populates lesion_centroids_cache with (tp_idx, lid), (node_name, lid), and lid keys.
Guarantees every centroid lands on an actual voxel of that lesion ID.
"""
function precompute_mask_centroids!(mask_vol::AbstractArray{T, 3}, tp_idx::Int, node_name::String="") where T
    sx, sy, sz = size(mask_vol)
    sums_x = Dict{Int, Int}()
    sums_y = Dict{Int, Int}()
    sums_z = Dict{Int, Int}()
    counts = Dict{Int, Int}()
    
    @inbounds for z in 1:sz, y in 1:sy, x in 1:sx
        v = Int(round(mask_vol[x, y, z]))
        if v > 0
            sums_x[v] = get(sums_x, v, 0) + x
            sums_y[v] = get(sums_y, v, 0) + y
            sums_z[v] = get(sums_z, v, 0) + z
            counts[v] = get(counts, v, 0) + 1
        end
    end
    
    # Snap any off-lesion mean centroids outside the cache lock
    snapped = Dict{Int, Vector{Int}}()
    for (lid, n) in counts
        cx = clamp(round(Int, sums_x[lid] / n), 1, sx)
        cy = clamp(round(Int, sums_y[lid] / n), 1, sy)
        cz = clamp(round(Int, sums_z[lid] / n), 1, sz)
        if Int(round(@inbounds mask_vol[cx, cy, cz])) == lid
            snapped[lid] = [cx, cy, cz]
        else
            c_true = find_lesion_center(mask_vol, Float32(lid))
            snapped[lid] = c_true !== nothing ? c_true : [cx, cy, cz]
        end
    end

    # Thread-safe write to shared cache (parallel TP loading writes concurrently)
    lock(_centroids_lock) do
        for (lid, c) in snapped
            lesion_centroids_cache[(tp_idx, lid)] = c
            if !isempty(node_name)
                lesion_centroids_cache[(node_name, lid)] = c
            end
            if tp_idx == current_tp_index[]
                lesion_centroids_cache[lid] = c
            end
        end
    end
end

"""
    get_lymph_node_label_ids(tp_idx::Int = current_tp_index[])::Set{Int}
Return the set of anatomical label IDs that correspond to lymph node areas.
"""
function get_lymph_node_label_ids(tp_idx::Int = current_tp_index[])::Set{Int}
    ts_map = get(anatomy_labels_cache, tp_idx, global_ts_names[])
    if isempty(ts_map)
        ts_map = global_ts_names[]
    end
    LA = _get_la()
    res = Set{Int}()
    if !isempty(ts_map) && LA !== nothing
        for (aid, name) in ts_map
            if LA.is_lymph_node_structure(name)
                push!(res, aid)
            end
        end
    end
    if isempty(res)
        # Fallback: standard max_anatomy_labels 1..63 are lymph node areas
        for aid in 1:63
            push!(res, aid)
        end
    end
    return res
end

"""
    precompute_anatomy_ln_centroids!(anat_vol::AbstractArray{T, 3}, tp_idx::Int, node_name::String="")
Single-pass O(V) centroid calculation for all lymph node IDs in `anat_vol`.
Populates `ln_centroids_cache` with `(tp_idx, aid)`, `(node_name, aid)`, and `aid` keys.
"""
function precompute_anatomy_ln_centroids!(anat_vol::AbstractArray{T, 3}, tp_idx::Int, node_name::String="") where T
    ln_ids = get_lymph_node_label_ids(tp_idx)
    sx, sy, sz = size(anat_vol)
    sums_x = Dict{Int, Int}()
    sums_y = Dict{Int, Int}()
    sums_z = Dict{Int, Int}()
    counts = Dict{Int, Int}()

    @inbounds for z in 1:sz, y in 1:sy, x in 1:sx
        v = Int(round(anat_vol[x, y, z]))
        if v > 0 && v in ln_ids
            sums_x[v] = get(sums_x, v, 0) + x
            sums_y[v] = get(sums_y, v, 0) + y
            sums_z[v] = get(sums_z, v, 0) + z
            counts[v] = get(counts, v, 0) + 1
        end
    end

    lock(_centroids_lock) do
        for (aid, n) in counts
            c = [round(Int, sums_x[aid] / n), round(Int, sums_y[aid] / n), round(Int, sums_z[aid] / n)]
            ln_centroids_cache[(tp_idx, aid)] = c
            if !isempty(node_name)
                ln_centroids_cache[(node_name, aid)] = c
            end
            if tp_idx == current_tp_index[]
                ln_centroids_cache[aid] = c
            end
        end
    end
end
export get_lymph_node_label_ids, precompute_anatomy_ln_centroids!

function reactToChangePlane(data::ChangePlaneEvent, stateObjects::Vector{StateDataFields})
    dim = 3
    if data.plane == :Sagittal
        dim = 1
    elseif data.plane == :Coronal
        dim = 2
    elseif data.plane == :Axial
        dim = 3
    end
    mri_compare_plane[] = dim
    
    dummy_kb = KeyboardStruct()
    panel_indices = Int[]
    vpos = current_viewer_position[]
    for (idx, stateObject) in enumerate(stateObjects)
        # Panels 3 (Sagittal) and 4 (Coronal) have pre-permuted data that
        # must always slice along dimension 3. Skip plane changes for them unless mri_main_multimodal_mode is active.
        # In standard quad modes (not mri_compare_mode), panels 8 and 9 are also pre-permuted.
        if (!mri_main_multimodal_mode[] && idx in (3, 4)) || (!mri_compare_mode[] && idx in (8, 9))
            push!(panel_indices, idx)
            continue
        end
        
        old_scroll = stateObject.onScrollData.dataToScrollDims
        img_sz = old_scroll.imageSize
        if (isempty(img_sz) || img_sz == (0, 0, 0)) && !isempty(stateObject.onScrollData.dataToScroll)
            img_sz = size(stateObject.onScrollData.dataToScroll[1].dat)
        end
        vox_sz = old_scroll.voxelSize
        if (isempty(vox_sz) || vox_sz == (0.0, 0.0, 0.0)) && !isempty(stateObjects[1].onScrollData.dataToScrollDims.voxelSize)
            vox_sz = stateObjects[1].onScrollData.dataToScrollDims.voxelSize
        end
        new_scroll = DataToScrollDims(imageSize=img_sz, voxelSize=vox_sz, dimensionToScroll=dim)
        
        if vpos[1] > 0 && vpos[2] > 0 && vpos[3] > 0
            stateObject.lastRecordedMousePosition = CartesianIndex(
                clamp(vpos[1], 1, max(1, img_sz[1])),
                clamp(vpos[2], 1, max(1, img_sz[2])),
                clamp(vpos[3], 1, max(1, img_sz[3]))
            )
        else
            stateObject.lastRecordedMousePosition = CartesianIndex(
                max(1, round(Int, img_sz[1] / 2)),
                max(1, round(Int, img_sz[2] / 2)),
                max(1, round(Int, img_sz[3] / 2))
            )
        end
        
        ChangePlane.processKeysInfo(Identity(new_scroll), stateObject, dummy_kb, false)
        
        if mri_main_multimodal_mode[] && idx in (1, 2, 3, 4)
            layout_sym = idx == 1 ? :TopLeft : (idx == 2 ? :TopRight : (idx == 3 ? :BottomLeft : :BottomRight))
            updateQuadVertices!(stateObject, layout_sym)
        elseif mri_compare_mode[] && idx in (6, 7, 8, 9)
            layout_sym = idx == 6 ? :TopLeft : (idx == 7 ? :TopRight : (idx == 8 ? :BottomLeft : :BottomRight))
            updateQuadVertices!(stateObject, layout_sym)
        elseif compare_mode[]
            if idx == 5
                updateQuadVertices!(stateObject, :Hidden)
            end
        else
            if idx == 5
                updateQuadVertices!(stateObject, :Hidden)
            end
        end
        push!(panel_indices, idx)
    end
    # Batch texture upload for all panels at once
    ReactToScroll.reactToScrollMultiPanel!(panel_indices, stateObjects)
    
    # Force slice re-upload: processKeysInfo already set currentDisplayedSlice,
    # so reactToScrollMultiPanel may see slice_changed=false (same slice number,
    # different plane). Force the consumer to upload the new plane's data.
    for idx in panel_indices
        stateObjects[idx].isSliceChanged = true
    end
end

function updateQuadVertices!(stateObject::StateDataFields, layout::Symbol)
    calcDimStruct = stateObject.calcDimsStruct
    
    if layout == :Hidden
        stateObject.calcDimsStruct = Setfield.setproperties(calcDimStruct, (
            mainImageQuadVert = _HIDDEN_QUAD_VERTS, 
            mainQuadVertSize = sizeof(_HIDDEN_QUAD_VERTS),
            wordsImageQuadVert = _HIDDEN_QUAD_VERTS_W,
            wordsQuadVertSize = sizeof(_HIDDEN_QUAD_VERTS_W),
            imagePos = -1
        ))
    else
        pos = if layout == :TopLeft || layout == :LeftHalf || layout == :SingleImage || layout == :WholeWindow
            1
        elseif layout == :TopRight || layout == :RightHalf
            2
        elseif layout == :BottomLeft
            3
        elseif layout == :BottomRight
            4
        else
            1
        end
        mode = (layout == :SingleImage || layout == :WholeWindow) ? SingleImage : ((layout == :LeftHalf || layout == :RightHalf) ? MultiImage : QuadImage)
        stateObject.displayMode = mode
        stateObject.calcDimsStruct = StructsManag.getMainVerticies(calcDimStruct, mode, pos)
    end
end

const compare_mode = Ref(false)
const compare_right_tp = Ref(-1)  # TP index shown in right panel (panel 5)
const mri_compare_mode = Ref(false)
const mri_compare_tps = Int[]     # Up to 4 TP indices displayed in M2 panels 6, 7, 8, 9
const mri_compare_plane = Ref{Int}(3) # 3 = Axial, 2 = Coronal, 1 = Sagittal
const mri_main_multimodal_mode = Ref(false)
const tp_switched = Observable{Int}(0)
const _m2_reference_tp = Ref{Int}(-1)
const _m2_crosshair_sync = Ref(true)

"""
    get_mri_comparison_tps(current_tp::Int)::Vector{Int}

Select up to 4 timepoints for MRI Comparison Quad View in priority order:
1. T2 / MRI / MR (anatomical reference)
2. ADC
3. DWI
4. Any 4th MRI modality (e.g., T1, second T2/DWI) or `current_tp` (e.g., PET/CT) as 4th reference panel.
"""
function get_mri_comparison_tps(current_tp::Int = current_tp_index[])::Vector{Int}
    tp_indices = sort(collect(keys(tp_labels)))
    isempty(tp_indices) && return Int[current_tp, current_tp, current_tp, current_tp]

    t2_tps = Int[]
    adc_tps = Int[]
    dwi_tps = Int[]
    other_mri_tps = Int[]

    for tp in tp_indices
        mod = uppercase(get(tp_modalities, tp, ""))
        lbl = uppercase(get(tp_labels, tp, ""))
        if mod == "ADC" || occursin("ADC", lbl)
            push!(adc_tps, tp)
        elseif mod == "DWI" || occursin("DWI", lbl)
            push!(dwi_tps, tp)
        elseif mod in ("T2", "MRI", "MR") || occursin("T2", lbl)
            push!(t2_tps, tp)
        elseif mod in ("T1", "DCE", "DYNAMIC") || occursin("T1", lbl) || occursin("DCE", lbl) || occursin("DYN", lbl) || occursin("MR", lbl)
            push!(other_mri_tps, tp)
        end
    end

    selected = Int[]
    # Round 1: Select one representative TP from each distinct modality category
    # Priority order: T2 (anatomy), ADC (diffusion metric), DWI (diffusion weighted), Other MRI (T1, DCE, etc.)
    for group in (t2_tps, adc_tps, dwi_tps, other_mri_tps)
        for tp in group
            if !(tp in selected)
                push!(selected, tp)
                break
            end
        end
        length(selected) >= 4 && break
    end

    # Round 2: If we still have slots (< 4), pick remaining distinct MRI modalities from other_mri_tps (e.g. DCE if T1 was picked)
    if length(selected) < 4
        for tp in other_mri_tps
            if !(tp in selected)
                push!(selected, tp)
                length(selected) >= 4 && break
            end
        end
    end

    # Round 3: If still < 4, pick any remaining MRI sequences (e.g., additional T2 planes like coronal/sagittal)
    if length(selected) < 4
        for tp in vcat(t2_tps, adc_tps, dwi_tps)
            if !(tp in selected)
                push!(selected, tp)
                length(selected) >= 4 && break
            end
        end
    end

    # Round 4: If still < 4, include current_tp (e.g. PET/CT reference) in remaining slot
    if length(selected) < 4 && !(current_tp in selected) && (current_tp in tp_indices)
        push!(selected, current_tp)
    end
    # Round 5: Fill any remaining slots up to 4 with other available TPs or repeat first selected
    for tp in tp_indices
        length(selected) >= 4 && break
        if !(tp in selected)
            push!(selected, tp)
        end
    end
    while length(selected) < 4
        push!(selected, isempty(selected) ? current_tp : selected[1])
    end
    return selected[1:4]
end

"""
    sync_mri_mask_across_modalities!(source_tp::Int, modified_bbox_3d=nothing)

Automatically copies the updated lesion mask from `source_tp` into ALL other MRI modalities
for the current patient (`mri_compare_tps`), marks them dirty for HDF5 autosave, and refreshes
all visible panels (Window 1 and Window 2) displaying any MRI modality.
"""
function sync_mri_mask_across_modalities!(source_tp::Int, modified_bbox_3d=nothing)
    mri_tps = mri_compare_tps
    if isempty(mri_tps)
        mri_tps = get_mri_comparison_tps(source_tp)
    end
    if !(source_tp in mri_tps)
        return
    end
    
    src_entry = lock(_tp_cache_lock) do
        haskey(tp_data_cache, source_tp) ? tp_data_cache[source_tp] : nothing
    end
    if src_entry === nothing || src_entry.mask_i16 === nothing
        return
    end
    
    src_mask = src_entry.mask_i16
    
    for other_tp in mri_tps
        other_tp == source_tp && continue
        
        target_entry = lock(_tp_cache_lock) do
            haskey(tp_data_cache, other_tp) ? tp_data_cache[other_tp] : nothing
        end
        if target_entry === nothing
            target_entry = get_or_load_tp_data(other_tp)
        end
        if target_entry !== nothing && target_entry.mask_i16 !== nothing
            if modified_bbox_3d !== nothing
                bx, by, bz = modified_bbox_3d
                sz_t = size(target_entry.mask_i16)
                bx_c = clamp(first(bx), 1, sz_t[1]):clamp(last(bx), 1, sz_t[1])
                by_c = clamp(first(by), 1, sz_t[2]):clamp(last(by), 1, sz_t[2])
                bz_c = clamp(first(bz), 1, sz_t[3]):clamp(last(bz), 1, sz_t[3])
                
                target_entry.mask_i16[bx_c, by_c, bz_c] .= src_mask[bx_c, by_c, bz_c]
                if target_entry.mask !== target_entry.mask_i16 && target_entry.mask !== nothing
                    target_entry.mask[bx_c, by_c, bz_c] .= src_mask[bx_c, by_c, bz_c]
                end
            else
                target_entry.mask_i16 .= src_mask
                if target_entry.mask !== target_entry.mask_i16 && target_entry.mask !== nothing
                    target_entry.mask .= src_mask
                end
            end
            mark_tp_mask_dirty!(other_tp)
        end
    end
end

"""
    _find_valid_mri_slice(mri_vol::AbstractArray, plane_dim::Int, candidate_sl::Int, mri_tp::Int, cur_lid::Int)::Int

Returns `candidate_sl` if `mri_vol` has non-zero signal (> 0) on that slice along `plane_dim`.
Otherwise checks active lesion/prostate centroids and overlapping anatomy/mask slices, and finally
falls back to the midpoint of all non-zero slices in `mri_vol` so MRI views never open on empty slices.
"""
function _find_valid_mri_slice(mri_vol::AbstractArray, plane_dim::Int, candidate_sl::Int, mri_tp::Int, cur_lid::Int)::Int
    max_sl = size(mri_vol, plane_dim)
    max_sl < 1 && return 1
    _slice_has_signal(s::Integer) = (1 <= s <= max_sl) && any(x -> x > 0.0f0, selectdim(mri_vol, plane_dim, Int(s)))

    if _slice_has_signal(candidate_sl)
        return Int(candidate_sl)
    end

    cent_keys = Any[(mri_tp, cur_lid), (mri_tp, 1), (0, cur_lid), cur_lid]
    for ck in cent_keys
        cent = lock(_centroids_lock) do
            get(lesion_centroids_cache, ck, nothing)
        end
        if cent !== nothing && length(cent) >= plane_dim && _slice_has_signal(cent[plane_dim])
            return Int(cent[plane_dim])
        end
    end

    cached_entry = lock(_tp_cache_lock) do
        haskey(tp_data_cache, mri_tp) ? tp_data_cache[mri_tp] : nothing
    end
    if cached_entry !== nothing
        for ref_arr in (cached_entry.anat_i16, cached_entry.mask_i16)
            if ref_arr !== nothing && size(ref_arr, plane_dim) == max_sl
                overlap_slices = Int[]
                for s in 1:max_sl
                    if any(x -> x > 0, selectdim(ref_arr, plane_dim, s)) && _slice_has_signal(s)
                        push!(overlap_slices, s)
                    end
                end
                if !isempty(overlap_slices)
                    return overlap_slices[(length(overlap_slices) + 1) ÷ 2]
                end
            end
        end
    end

    nz_slices = Int[s for s in 1:max_sl if _slice_has_signal(s)]
    if !isempty(nz_slices)
        return nz_slices[(length(nz_slices) + 1) ÷ 2]
    end

    return clamp(Int(candidate_sl), 1, max_sl)
end

"""
    reactToToggleMRIMultimodal(data::MakieEvents.ToggleMRIMultimodalEvent, stateObjects::Vector{StateDataFields})

Toggles MRI Multimodal mode. Target routing:
- :auto → M2 (panels 6–9) if second window is open, else Main (panels 1–4)
- :main → always Main (panels 1–4)
- :m2   → always M2 (panels 6–9), only if M2 is open
"""
function reactToToggleMRIMultimodal(data::MakieEvents.ToggleMRIMultimodalEvent, stateObjects::Vector{StateDataFields})
    # Determine target panels based on routing
    target = data.target
    m2_open = _is_m2_window_active()
    use_m2 = if target == :m2
        m2_open
    elseif target == :main
        false
    else  # :auto
        m2_open
    end
    panel_offset = use_m2 ? 5 : 0  # panels 6-9 for M2, 1-4 for main

    if use_m2 && length(stateObjects) < 9
        @warn "[MRI-MULTIMODAL] M2 panels 6-9 not available (only $(length(stateObjects)) panels)"
        return
    elseif !use_m2 && length(stateObjects) < 4
        return
    end

    is_mode_active = false
    if use_m2
        mri_compare_mode[] = !mri_compare_mode[]
        is_mode_active = mri_compare_mode[]
    else
        mri_main_multimodal_mode[] = !mri_main_multimodal_mode[]
        is_mode_active = mri_main_multimodal_mode[]
    end

    orig_ref_sl = stateObjects[1].currentDisplayedSlice
    tp_cur = current_tp_index[]
    if is_mode_active
        mri_tps = get_mri_comparison_tps(tp_cur)
        empty!(mri_compare_tps)
        append!(mri_compare_tps, mri_tps)

        plane_dim = mri_compare_plane[] > 0 ? mri_compare_plane[] : 3
        for slot_idx in 1:min(4, length(mri_tps))
            p_idx = slot_idx + panel_offset
            tp_for_panel = mri_tps[slot_idx]
            entry_mri = get_or_load_tp_data(tp_for_panel)
            if entry_mri !== nothing
                _load_tp_from_entry!(
                    stateObjects, entry_mri, p_idx;
                    force_unpermuted=true, tp_override=tp_for_panel
                )
            end
        end

        base_vox_sz = stateObjects[1 + panel_offset].onScrollData.dataToScrollDims.voxelSize
        for i in 1:4
            p = i + panel_offset
            vol_sz = size(stateObjects[p].onScrollData.dataToScroll[1].dat)
            new_scroll_dims = DataToScrollDims(imageSize=vol_sz, voxelSize=base_vox_sz, dimensionToScroll=plane_dim)
            stateObjects[p].onScrollData.dataToScrollDims = new_scroll_dims
            stateObjects[p].onScrollData.dimensionToScroll = plane_dim
            stateObjects[p].onScrollData.slicesNumber = Int32(vol_sz[plane_dim])
            stateObjects[p].calcDimsStruct = StructsManag.getHeightToWidthRatio(stateObjects[p].calcDimsStruct, new_scroll_dims)
            stateObjects[p].displayMode = QuadImage

            tp_for_panel_ts = (i <= length(mri_tps)) ? mri_tps[i] : tp_cur
            pmod_ts = uppercase(get(tp_modalities, tp_for_panel_ts, ""))
            is_mri_ts = pmod_ts in ("T2", "MRI", "MR", "ADC", "DWI", "T1", "DCE", "DYNAMIC")
            for ts in stateObjects[p].mainForDisplayObjects.listOfTextSpecifications
                if ts.name == "CT"
                    ts.isVisible = (i == 2 ? is_mode_active : true)
                    ts.maskContribution = 0.0f0
                elseif ts.name == "PET" || ts.name == "SPECT"
                    if i == 2 || is_mri_ts || is_mode_active
                        ts.isVisible = false
                    end
                    ts.maskContribution = 0.0f0
                elseif ts.name == "Mask"
                    ts.isVisible = _lesion_active[]
                elseif ts.name == "Anatomy"
                    ts.isVisible = _anatomy_active[]
                end
            end
            if stateObjects[p].mainForDisplayObjects.vulkanPipelineState !== nothing
                stateObjects[p].mainForDisplayObjects.vulkanPipelineState.ubo_dirty = true
            end
        end
        updateQuadVertices!(stateObjects[1 + panel_offset], :TopLeft)
        updateQuadVertices!(stateObjects[2 + panel_offset], :TopRight)
        updateQuadVertices!(stateObjects[3 + panel_offset], :BottomLeft)
        updateQuadVertices!(stateObjects[4 + panel_offset], :BottomRight)

        # Explicitly apply each modality's validated default windowing to its respective quadrant
        for slot_idx in 1:min(4, length(mri_tps))
            p_idx = slot_idx + panel_offset
            tp_panel = mri_tps[slot_idx]
            pmod = uppercase(get(tp_modalities, tp_panel, ""))
            win = if pmod in ("T2", "MRI", "MR")
                get(current_windowing, "T2", Float32[0.0, 1000.0])
            elseif pmod == "ADC"
                get(current_windowing, "ADC", Float32[0.0, 2200.0])
            elseif pmod == "DWI"
                get(current_windowing, "DWI", Float32[0.0, 600.0])
            elseif pmod == "T1"
                get(current_windowing, "T1", Float32[0.0, 700.0])
            elseif pmod in ("DCE", "DYNAMIC")
                get(current_windowing, "DCE", Float32[0.0, 500.0])
            elseif pmod in ("PET", "CT", "SPECT")
                get(current_windowing, "CT", Float32[-160.0, 240.0])
            else
                Float32[0.0, 1000.0]
            end
            for tex in stateObjects[p_idx].mainForDisplayObjects.listOfTextSpecifications
                if tex.name == "CT" || (tex.isMainImage && tex.name != "PET" && tex.name != "SPECT")
                    tex.minAndMaxValue = Float32.([win[1], win[2]])
                end
            end
            if stateObjects[p_idx].mainForDisplayObjects.vulkanPipelineState !== nothing
                stateObjects[p_idx].mainForDisplayObjects.vulkanPipelineState.ubo_dirty = true
            end
        end

        cur_lid = (current_active_lesion_id[] > 0) ? current_active_lesion_id[] : round(Int, stateObjects[1 + panel_offset].valueForMasToSet.value)
        mri_vol = stateObjects[1 + panel_offset].onScrollData.dataToScroll[1].dat
        mri_tp1 = !isempty(mri_tps) ? mri_tps[1] : tp_cur
        ref_sl = _find_valid_mri_slice(mri_vol, plane_dim, orig_ref_sl, mri_tp1, cur_lid)
        for i in 1:4
            p = i + panel_offset
            max_sl = max(1, Int(stateObjects[p].onScrollData.slicesNumber))
            stateObjects[p].currentDisplayedSlice = clamp(ref_sl, 1, max_sl)
            stateObjects[p].calcDimsStruct.zoom = stateObjects[1 + panel_offset].calcDimsStruct.zoom
            stateObjects[p].calcDimsStruct.panX = stateObjects[1 + panel_offset].calcDimsStruct.panX
            stateObjects[p].calcDimsStruct.panY = stateObjects[1 + panel_offset].calcDimsStruct.panY
            stateObjects[p].isSliceChanged = true
            _force_texture_upload!(stateObjects, p)
        end
        target_str = use_m2 ? "M2 (panels 6-9)" : "Main (panels 1-4)"
        println(">> [MRI-MULTIMODAL] $target_str switched to 4 distinct MRI modalities: $(mri_tps)"); flush(stdout)
        if !use_m2 && !isempty(mri_tps)
            try
                reload_heatgdt_diffusivity_for_tp!(mri_tps[1])
            catch e
                @warn "[HeatDiffusion] Failed to reload diffusivity for MRI quad view: $e"
            end
        end
    else
        restore_tp = (use_m2 && compare_mode[] && compare_right_tp[] >= 0) ? compare_right_tp[] : tp_cur
        entry = get_or_load_tp_data(restore_tp)
        if entry !== nothing
            for i in 1:min(4, length(stateObjects) - panel_offset)
                p = i + panel_offset
                _load_tp_from_entry!(stateObjects, entry, p; force_unpermuted=false, tp_override=restore_tp)
                stateObjects[p].displayMode = QuadImage
            end
            updateQuadVertices!(stateObjects[1 + panel_offset], :TopLeft)
            updateQuadVertices!(stateObjects[2 + panel_offset], :TopRight)
            updateQuadVertices!(stateObjects[3 + panel_offset], :BottomLeft)
            updateQuadVertices!(stateObjects[4 + panel_offset], :BottomRight)
            if !use_m2
                _update_quad_layout_for_modality!(stateObjects, restore_tp)
            end

            restore_mod = uppercase(get(tp_modalities, restore_tp, "PET"))
            is_restore_mri = restore_mod in ("T2", "MRI", "MR", "T1", "ADC", "DWI", "DCE", "DYNAMIC", "PROSTATE")
            axial_sl = is_restore_mri ?
                _find_valid_mri_slice(entry.ct, 3, orig_ref_sl, restore_tp, current_active_lesion_id[]) :
                clamp(orig_ref_sl, 1, size(entry.ct, 3))

            for i in 1:min(4, length(stateObjects) - panel_offset)
                p = i + panel_offset
                max_sl = max(1, Int(stateObjects[p].onScrollData.slicesNumber))
                if i == 1 || i == 2
                    stateObjects[p].currentDisplayedSlice = clamp(axial_sl, 1, max_sl)
                elseif i == 3
                    stateObjects[p].currentDisplayedSlice = clamp(stateObjects[3].currentDisplayedSlice, 1, max_sl)
                elseif i == 4
                    stateObjects[p].currentDisplayedSlice = clamp(stateObjects[4].currentDisplayedSlice, 1, max_sl)
                end

                for tex in stateObjects[p].mainForDisplayObjects.listOfTextSpecifications
                    if tex.name == "CT"
                        tex.isVisible = is_restore_mri ? true : (i != 2)
                        tex.maskContribution = 0.0f0
                    elseif tex.name == "PET" || tex.name == "SPECT" || tex.isNuclearMask
                        if is_restore_mri
                            tex.isVisible = (i != 2)
                            tex.maskContribution = 0.0f0
                        else
                            tex.isVisible = true
                            tex.maskContribution = (i == 2 ? 1.0f0 : 0.5f0)
                        end
                    end
                end

                stateObjects[p].isSliceChanged = true
                _force_texture_upload!(stateObjects, p)
                if stateObjects[p].mainForDisplayObjects.vulkanPipelineState !== nothing
                    stateObjects[p].mainForDisplayObjects.vulkanPipelineState.ubo_dirty = true
                end
            end
        end
        target_str = use_m2 ? "M2 (panels 6-9)" : "Main (panels 1-4)"
        println(">> [MRI-MULTIMODAL] $target_str reverted to standard view."); flush(stdout)
        if !use_m2
            try
                reload_heatgdt_diffusivity_for_tp!(restore_tp)
            catch e
                @warn "[HeatDiffusion] Failed to reload diffusivity on MRI quad exit: $e"
            end
        end
    end
    update_quad_corner_info!()
    if use_m2
        try
            p_mod = parentmodule(@__MODULE__)
            target_m2_str = is_mode_active ? "MRI Comparison" : (compare_mode[] ? "Compare Curr/Next TP" : "Pure PET (Current TP)")
            if isdefined(p_mod, :_current_m2_mode)
                p_mod._current_m2_mode[] = target_m2_str
            end
        catch; end
    end
    try
        if !use_m2 && !isempty(stateObjects) && stateObjects[1].mainForDisplayObjects !== nothing && stateObjects[1].mainForDisplayObjects.window !== nothing
            title = mri_main_multimodal_mode[] ?
                "MedEye3d [Quad MRI] - TL: T2 | TR: ADC | BL: DWI | BR: T1" :
                "MedEye3d [Standard] - TL: Axial CT | TR: Pure PET | BL: Sagittal CT | BR: Coronal CT"
            GLFW.SetWindowTitle(stateObjects[1].mainForDisplayObjects.window, title)
        end
    catch; end
    try
        LMW = _get_lmw()
        if LMW !== nothing
            obs_dict = getfield(LMW, :_lmw_observables)
            if haskey(obs_dict, :btn_mri_main)
                btn = obs_dict[:btn_mri_main]
                btn.buttoncolor = mri_main_multimodal_mode[] ? RGBf(0.15, 0.45, 0.8) : RGBf(0.18, 0.20, 0.25)
            end
            if haskey(obs_dict, :btn_mri_comp)
                btn_c = obs_dict[:btn_mri_comp]
                btn_c.buttoncolor = mri_compare_mode[] ? RGBf(0.15, 0.45, 0.8) : RGBf(0.18, 0.20, 0.25)
            end
            if use_m2 && haskey(obs_dict, :menu_m2_mode)
                target_m2_str = is_mode_active ? "MRI Comparison" : (compare_mode[] ? "Compare Curr/Next TP" : "Pure PET (Current TP)")
                menu = obs_dict[:menu_m2_mode]
                idx = findfirst(==(target_m2_str), menu.options[])
                if idx !== nothing && menu.i_selected[] != idx
                    sync_ref = get(obs_dict, :is_syncing_m2_from_backend, nothing)
                    if sync_ref !== nothing; sync_ref[] = true; end
                    try
                        menu.i_selected[] = idx
                    finally
                        if sync_ref !== nothing; sync_ref[] = false; end
                    end
                end
            end
        end
    catch; end
end

const _flicker_active = Ref(false)
const _flicker_show_current = Ref(true)
const _flicker_timer = Ref{Union{Nothing,Timer}}(nothing)

# Measurement mode state
const measurements_mode = Observable{Bool}(false)
const active_measurement_radius_mm = Observable{Float32}(10.0f0)
const measurement_sub_mode = Observable{Symbol}(:sphere)  # :sphere or :line
export measurements_mode, active_measurement_radius_mm, measurement_sub_mode

# Interactive Lesion Mapping across time points
const compare_all_lesions_mode = Ref(false)
const mapping_alpha_linked = Ref(0.25f0)
const mapping_alpha_unlinked = Ref(0.80f0)
export compare_all_lesions_mode, mapping_alpha_linked, mapping_alpha_unlinked

"""Force direct texture upload for a panel — bypasses scroll pipeline entirely."""
function _force_texture_upload!(stateObjects::Vector{StateDataFields}, panel_idx::Int)
    panelState = stateObjects[panel_idx]
    dimToScroll = panelState.onScrollData.dimensionToScroll
    lastSlice = panelState.onScrollData.slicesNumber
    if lastSlice < 1
        println("  [FORCE-TEX] panel $panel_idx: slicesNumber=$lastSlice, SKIPPING upload"); flush(stdout)
        return
    end
    current = clamp(panelState.currentDisplayedSlice, 1, lastSlice)
    
    singleSlDat = panelState.onScrollData.dataToScroll |>
        (scrDat) -> map(threeDimDat -> begin
            td = threeToTwoDimm(threeDimDat.type, Int64(current), dimToScroll, threeDimDat)
            # Materialize SubArray/PermutedDimsArray views to contiguous arrays.
            # unsafe_copyto! in VulkanStaging requires contiguous memory;
            # selectdim() on PermutedDimsArray creates views with complex strides.
            materialized = td.dat isa Array ? td.dat : collect(td.dat)
            TwoDimRawDat{threeDimDat.type}(td.type, td.name, materialized)
        end, scrDat) |>
        (twoDimList) -> SingleSliceDat(listOfDataAndImageNames=twoDimList, sliceNumber=current, textToDisp=getTextForCurrentSlice(panelState.onScrollData, Int32(current)))
    
    # Safety: verify data dimensions fit within allocated texture
    n_textures = length(singleSlDat.listOfDataAndImageNames)
    for updateDat in singleSlDat.listOfDataAndImageNames
        actual_w = size(updateDat.dat, 1)
        actual_h = size(updateDat.dat, 2)
        tex_w = Int(panelState.calcDimsStruct.imageTextureWidth)
        tex_h = Int(panelState.calcDimsStruct.imageTextureHeight)
        if actual_w > tex_w || actual_h > tex_h
            println("  [FORCE-TEX] WARN: '$(updateDat.name)' on panel $panel_idx: data=$(actual_w)x$(actual_h) > texture=$(tex_w)x$(tex_h)"); flush(stdout)
        end
    end
    
    panelState.currentlyDispDat = singleSlDat
    panelState.currentDisplayedSlice = current
    panelState.isSliceChanged = true
    println("  [FORCE-TEX] panel $panel_idx: prepared $n_textures textures at slice $current (dimToScroll=$dimToScroll, slicesNumber=$lastSlice)"); flush(stdout)
end

function reactToToggleFlicker(data::MakieEvents.ToggleFlickerEvent, stateObjects::Vector{StateDataFields})
    _flicker_active[] = !_flicker_active[]
    if _flicker_active[]
        @info "Flicker mode ACTIVATED"
        # Ensure compare_right_tp is set
        if compare_right_tp[] < 0
            tp_indices = sort(collect(keys(tp_labels)))
            if !isempty(tp_indices)
                cur_pos = findfirst(==(current_tp_index[]), tp_indices)
                cur_pos = cur_pos === nothing ? 1 : cur_pos
if _m2_reference_tp[] == -1
    next_pos = cur_pos < length(tp_indices) ? cur_pos + 1 : 1
    right_tp = tp_indices[next_pos]
elseif _m2_reference_tp[] == 0
    right_tp = tp_indices[1]
else
    right_tp = _m2_reference_tp[]
end
                compare_right_tp[] = right_tp
            end
        end
        _flicker_show_current[] = true
        _flicker_timer[] = Timer(0.0, interval=0.5) do t
            _flicker_show_current[] = !_flicker_show_current[]
            tp_to_show = _flicker_show_current[] ? current_tp_index[] : compare_right_tp[]
            if tp_to_show >= 0
                entry = get_or_load_tp_data(tp_to_show)
                if entry !== nothing
                    for i in 6:9
                        _load_tp_from_entry!(stateObjects, entry, i)
                        _force_texture_upload!(stateObjects, i)
                    end
                end
            end
        end
    else
        @info "Flicker mode DEACTIVATED"
        if _flicker_timer[] !== nothing
            close(_flicker_timer[])
            _flicker_timer[] = nothing
        end
        entry = get_or_load_tp_data(current_tp_index[])
        if entry !== nothing
            for i in 6:9
                _load_tp_from_entry!(stateObjects, entry, i)
                _force_texture_upload!(stateObjects, i)
            end
        end
    end
end

function reactToToggleOverlay(data::MakieEvents.ToggleOverlayEvent, stateObjects::Vector{StateDataFields})
    @info "Overlay mode TOGGLED"
    # Same as apply_m2_layout! mode="Overlay"
    # But since it's an event, we'll just set the M2 layout string and apply it.
    # We can't access apply_m2_layout! directly from MakieEventHandlers unless we pass it or it's visible.
    # apply_m2_layout! is in SegmentationDisplay.jl which imports MakieEventHandlers.
end
function _is_m2_window_active()::Bool
    try
        p = parentmodule(@__MODULE__)
        if isdefined(p, :_m2_vk_ref) && p._m2_vk_ref[] !== nothing
            return true
        end
    catch; end
    return false
end

function reactToCompareTimePoints(data::CompareTimePointsEvent, stateObjects::Vector{StateDataFields})
    if length(stateObjects) >= 5
        compare_mode[] = data.compare
        if data.compare
            println("[COMPARE] ON: preloading next TP data..."); flush(stdout)
            # Load the NEXT TP into panel 5
            tp_indices = sort(collect(keys(tp_labels)))
            if !isempty(tp_indices)
                cur_pos = findfirst(==(current_tp_index[]), tp_indices)
                cur_pos = cur_pos === nothing ? 1 : cur_pos
if _m2_reference_tp[] == -1
    next_pos = cur_pos < length(tp_indices) ? cur_pos + 1 : 1
    right_tp = tp_indices[next_pos]
elseif _m2_reference_tp[] == 0
    right_tp = tp_indices[1]
else
    right_tp = _m2_reference_tp[]
end
                # right_tp assigned above
                compare_right_tp[] = right_tp
                println("[COMPARE] Loading right TP=$right_tp (current=$(current_tp_index[]))"); flush(stdout)
                
                # Load right TP data into panel 5
                entry = get_or_load_tp_data(right_tp)
                if entry === nothing
                    println("[COMPARE] WARNING: get_or_load_tp_data returned nothing for TP=$right_tp, searching for fallback TP..."); flush(stdout)
                    for alt_tp in tp_indices
                        if alt_tp != current_tp_index[] && alt_tp != right_tp
                            alt_entry = get_or_load_tp_data(alt_tp)
                            if alt_entry !== nothing
                                println("[COMPARE] Fallback to TP=$alt_tp successful"); flush(stdout)
                                right_tp = alt_tp
                                compare_right_tp[] = right_tp
                                entry = alt_entry
                                break
                            end
                        end
                    end
                end
                if entry !== nothing
                    println("[COMPARE] Got entry for TP=$right_tp, loading into panel 5..."); flush(stdout)
                    _load_tp_from_entry!(stateObjects, entry, 5)
                    println("[COMPARE] Panel 5 data loaded"); flush(stdout)
                else
                    println("[COMPARE] ERROR: No valid timepoint could be loaded for comparison"); flush(stdout)
                    compare_mode[] = false
                    return
                end
            end

            # Sync panel 5 scroll/zoom with panel 1
            stateObjects[5].onScrollData.dimensionToScroll = stateObjects[1].onScrollData.dimensionToScroll
            stateObjects[5].currentDisplayedSlice = stateObjects[1].currentDisplayedSlice
            stateObjects[5].onScrollData.slicesNumber = stateObjects[1].onScrollData.slicesNumber
            stateObjects[5].calcDimsStruct.zoom = stateObjects[1].calcDimsStruct.zoom
            stateObjects[5].calcDimsStruct.panX = stateObjects[1].calcDimsStruct.panX
            stateObjects[5].calcDimsStruct.panY = stateObjects[1].calcDimsStruct.panY
            stateObjects[5].calcDimsStruct.imageTextureWidth = stateObjects[1].calcDimsStruct.imageTextureWidth
            stateObjects[5].calcDimsStruct.imageTextureHeight = stateObjects[1].calcDimsStruct.imageTextureHeight
            stateObjects[5].calcDimsStruct.heightToWithRatio = stateObjects[1].calcDimsStruct.heightToWithRatio

            if !_is_m2_window_active()
                # Single window mode: 2-pane side-by-side comparison on Window 1
                updateQuadVertices!(stateObjects[1], :LeftHalf)
                updateQuadVertices!(stateObjects[5], :RightHalf)
                updateQuadVertices!(stateObjects[2], :Hidden)
                updateQuadVertices!(stateObjects[3], :Hidden)
                updateQuadVertices!(stateObjects[4], :Hidden)
                stateObjects[1].isSliceChanged = true
                stateObjects[5].isSliceChanged = true
                _force_texture_upload!(stateObjects, 1)
                _force_texture_upload!(stateObjects, 5)
                if stateObjects[5].mainForDisplayObjects.vulkanPipelineState !== nothing
                    stateObjects[5].mainForDisplayObjects.vulkanPipelineState.ubo_dirty = true
                end
                println("[COMPARE] Quad vertices updated (2-pane layout on Window 1)"); flush(stdout)
            else
                # Multi-window mode: Window 1 shows Left TP in quad view, M2 shows Right TP in quad view
                updateQuadVertices!(stateObjects[5], :Hidden)
                _force_texture_upload!(stateObjects, 5)
            end

            left_label = get(tp_labels, current_tp_index[], "TP $(current_tp_index[])")
            right_label = get(tp_labels, compare_right_tp[], "TP $(compare_right_tp[])")
            println("[COMPARE] Current=$left_label, Compare=$right_label (data preloaded in panel 5)"); flush(stdout)
            
            # Sync active lesion visibility
            if current_active_lesion_id[] > 0
                try
                    reactToSyncLesion(SyncLesionEvent(current_active_lesion_id[]), stateObjects)
                catch e
                    println("[COMPARE] WARNING: reactToSyncLesion failed: $e"); flush(stdout)
                end
            end
            println("[COMPARE] ON: setup complete"); flush(stdout)
        else
            println("[COMPARE] OFF: clearing compare state"); flush(stdout)
            compare_right_tp[] = -1
            # Hide panel 5 (compare data no longer needed)
            updateQuadVertices!(stateObjects[5], :Hidden)
            
            # Restore 4-quadrant layout on Window 1
            updateQuadVertices!(stateObjects[1], :TopLeft)
            _update_quad_layout_for_modality!(stateObjects, current_tp_index[])
            updateQuadVertices!(stateObjects[3], :BottomLeft)
            updateQuadVertices!(stateObjects[4], :BottomRight)
            for i in 1:4
                stateObjects[i].isSliceChanged = true
                _force_texture_upload!(stateObjects, i)
            end
            
            if current_active_lesion_id[] > 0
                try
                    lid_off = _clamp_lid_for_tp(current_active_lesion_id[], current_tp_index[])
                    reactToSyncLesion(SyncLesionEvent(lid_off), stateObjects)
                catch e
                    @debug "WARNING: reactToSyncLesion failed during compare-OFF: $e"
                end
            end
            println("[COMPARE] OFF: done"); flush(stdout)
        end
        tp_switched[] = tp_switched[] + 1
    end
end

function reactToToggleSingleMultiLesion(data::MakieEvents.ToggleSingleMultiLesionEvent, stateObjects::Vector{StateDataFields})
    is_single_lesion_mode[] = !is_single_lesion_mode[]
    
    # We use reactToShowSingleLesion logic with the current active ID
    lesion_id = is_single_lesion_mode[] ? current_active_lesion_id[] : 0
    changed = reactToShowSingleLesion(ShowSingleLesionEvent(lesion_id), stateObjects)
    
    # Tell LesionMetadataWindow about the change if it exists
    try
        LMW = _get_lmw()
        if LMW !== nothing && hasproperty(LMW, :_lmw_observables)
            obs_dict = getfield(LMW, :_lmw_observables)
            if haskey(obs_dict, :obs_single_multi_mode)
                obs_dict[:obs_single_multi_mode][] = is_single_lesion_mode[]
            end
        end
    catch e
        @warn "Failed to update LesionMetadataWindow UI on M key: $e"
    end
    
    if lymph_node_validation_mode[]
        mode_str = is_single_lesion_mode[] ? "Single Lymph Node (LN $(current_active_lesion_id[]))" : "All Lymph Node Areas"
        set_ai_status!("[LN Mode] $mode_str")
    end
    
    # And trigger render
    if changed
        ReactToScroll.reactToScrollMultiPanel!(collect(1:length(stateObjects)), stateObjects)
    end
end
export reactToToggleSingleMultiLesion

function reactToToggleMapMode(::MakieEvents.ToggleMapModeEvent, stateObjects::Vector{StateDataFields})
    compare_all_lesions_mode[] = !compare_all_lesions_mode[]
    println("[INTERACTIVE-MAP] compare_all_lesions_mode toggled to: $(compare_all_lesions_mode[])")
    cur_lid = current_active_lesion_id[] > 0 ? current_active_lesion_id[] : 1
    reactToSyncLesion(SyncLesionEvent(cur_lid), stateObjects)
    for idx in (5, 6, 7, 8, 9)
        if idx <= length(stateObjects)
            stateObjects[idx].isSliceChanged = true
            if stateObjects[idx].mainForDisplayObjects.vulkanPipelineState !== nothing
                stateObjects[idx].mainForDisplayObjects.vulkanPipelineState.ubo_dirty = true
            end
        end
    end
    try
        LMW = _get_lmw()
        if LMW !== nothing && hasproperty(LMW, :_lmw_observables)
            obs_dict = getfield(LMW, :_lmw_observables)
            if haskey(obs_dict, :btn_map_mode_toggle)
                btn = obs_dict[:btn_map_mode_toggle]
                btn.label[] = compare_all_lesions_mode[] ? "Interactive Map Mode: ON" : "Interactive Map Mode: OFF"
                btn.buttoncolor[] = compare_all_lesions_mode[] ? LMW.GRN : LMW.BG_PNL
            end
        end
    catch e
        @debug "Failed to update LMW on toggle map mode: $e"
    end
end
export reactToToggleMapMode

# Flag controlling single vs all lesions display mode (default: true = display SINGLE lesion on start)
const is_single_lesion_mode = Ref(true)
export is_single_lesion_mode

function reactToShowSingleLesion(data::ShowSingleLesionEvent, stateObjects::Vector{StateDataFields})
    if data.lesion_id > 0
        is_single_lesion_mode[] = true
        current_active_lesion_id[] = data.lesion_id
        return reactToSyncLesion(SyncLesionEvent(data.lesion_id, true), stateObjects)
    else
        is_single_lesion_mode[] = false
        cur_lid = current_active_lesion_id[] > 0 ? current_active_lesion_id[] : 1
        return reactToSyncLesion(SyncLesionEvent(cur_lid, false), stateObjects)
    end
end

const DEFAULT_WINDOWING = Dict{String, Vector{Float32}}(
    "CT"      => Float32[-160.0, 240.0],
    "CT_SOFT" => Float32[-160.0, 240.0],
    "CT_BONE" => Float32[-450.0, 1050.0],
    "CT_LUNG" => Float32[-1350.0, 150.0],
    "PET"     => Float32[0.0, 10.0],
    "SPECT"   => Float32[0.0, 10.0],
    "T2"      => Float32[0.0, 1000.0],
    "MRI"     => Float32[0.0, 1000.0],
    "MR"      => Float32[0.0, 1000.0],
    "T1"      => Float32[0.0, 700.0],
    "ADC"     => Float32[0.0, 2200.0],
    "DWI"     => Float32[0.0, 600.0],
    "DCE"     => Float32[0.0, 500.0],
    "DYNAMIC" => Float32[0.0, 500.0]
)

const _CT_PRESET_MODALITIES = ("CT_SOFT", "CT_BONE", "CT_LUNG")

function get_ct_preset_windowing(preset_mod::AbstractString)::Tuple{Float32, Float32}
    key = uppercase(strip(String(preset_mod)))
    v = get(current_windowing, key, get(DEFAULT_WINDOWING, key, Float32[-160.0, 240.0]))
    return length(v) == 2 ? (Float32(v[1]), Float32(v[2])) : (-160.0f0, 240.0f0)
end

const current_windowing = Dict{String, Vector{Float32}}(
    k => copy(v) for (k, v) in DEFAULT_WINDOWING
)
const _windowing_config_lock = ReentrantLock()
const _user_windowing_modalities = Set{String}()
export current_windowing

function get_global_display_config_path()::String
    env_p = strip(get(ENV, "MEDEYE3D_DISPLAY_CONFIG_PATH", ""))
    return !isempty(env_p) ? String(env_p) : joinpath(homedir(), ".medeye3d_display_config.json")
end

function _normalize_windowing_mod(mod::AbstractString)::String
    m = uppercase(strip(String(mod)))
    if m in ("MRI", "MR")
        return "T2"
    elseif m == "DYNAMIC"
        return "DCE"
    end
    return m
end

function _set_windowing_dict!(target_mod::String, min_v::Float32, max_v::Float32; mark_user::Bool=true)
    up = uppercase(strip(target_mod))
    vals = Float32[min_v, max_v]
    current_windowing[up] = vals
    if up in ("T2", "MRI", "MR")
        current_windowing["T2"] = copy(vals)
        current_windowing["MRI"] = copy(vals)
        current_windowing["MR"] = copy(vals)
    elseif up in ("DCE", "DYNAMIC")
        current_windowing["DCE"] = copy(vals)
        current_windowing["DYNAMIC"] = copy(vals)
    end
    if mark_user
        push!(_user_windowing_modalities, _normalize_windowing_mod(up))
    end
end

has_persistent_windowing(mod::AbstractString)::Bool = _normalize_windowing_mod(mod) in _user_windowing_modalities

function _read_global_display_config_dict(config_path::String)::Dict{String, Any}
    if isfile(config_path)
        try
            parsed = JSON.parse(read(config_path, String))
            if parsed isa AbstractDict
                return Dict{String, Any}(string(k) => v for (k, v) in parsed)
            end
        catch e
            @warn "Failed reading display config from $config_path: $e"
        end
    end
    return Dict{String, Any}()
end

function _write_global_display_config_atomic(config_path::String, cfg::AbstractDict)
    dir = dirname(config_path)
    !isempty(dir) && mkpath(dir)
    tmp_path = config_path * ".tmp." * string(getpid())
    write(tmp_path, JSON.json(cfg, 4))
    mv(tmp_path, config_path; force=true)
end

function load_persistent_windowing!(; config_path::String = get_global_display_config_path())
    lock(_windowing_config_lock) do
        cfg = _read_global_display_config_dict(config_path)
        win_raw = get(cfg, "windowing", nothing)
        win_raw isa AbstractDict || return false
        loaded_any = false
        for (mod_k, bounds) in win_raw
            if bounds isa AbstractVector && length(bounds) == 2
                v1 = tryparse(Float32, string(bounds[1]))
                v2 = tryparse(Float32, string(bounds[2]))
                if v1 === nothing && bounds[1] isa Real
                    v1 = Float32(bounds[1])
                end
                if v2 === nothing && bounds[2] isa Real
                    v2 = Float32(bounds[2])
                end
                if v1 !== nothing && v2 !== nothing && isfinite(v1) && isfinite(v2) && v1 < v2
                    _set_windowing_dict!(string(mod_k), v1, v2; mark_user=true)
                    loaded_any = true
                end
            end
        end
        return loaded_any
    end
end

function save_persistent_windowing!(; config_path::String = get_global_display_config_path())
    lock(_windowing_config_lock) do
        try
            cfg = _read_global_display_config_dict(config_path)
            win_out = Dict{String, Vector{Float64}}()
            for mod_k in ("CT", "CT_SOFT", "CT_BONE", "CT_LUNG", "PET", "SPECT", "T2", "ADC", "DWI", "T1", "DCE")
                if haskey(current_windowing, mod_k) && length(current_windowing[mod_k]) == 2
                    v = current_windowing[mod_k]
                    win_out[mod_k] = Float64[v[1], v[2]]
                end
            end
            cfg["windowing"] = win_out
            _write_global_display_config_atomic(config_path, cfg)
            return true
        catch e
            @warn "Failed saving persistent windowing to $config_path: $e"
            return false
        end
    end
end

function _apply_windowing_to_panel_list!(target_mod::String, min_val::Float32, max_val::Float32, stateObjects::Vector{StateDataFields})
    for (panel_idx, state) in enumerate(stateObjects)
        panel_tp = if mri_main_multimodal_mode[] && panel_idx in (1, 2, 3, 4)
            mri_tps = !isempty(mri_compare_tps) ? mri_compare_tps : get_mri_comparison_tps(current_tp_index[])
            slot = min(panel_idx, length(mri_tps))
            mri_tps[slot]
        elseif mri_compare_mode[] && panel_idx in (6, 7, 8, 9)
            mri_tps = !isempty(mri_compare_tps) ? mri_compare_tps : get_mri_comparison_tps(current_tp_index[])
            slot = min(panel_idx - 5, length(mri_tps))
            mri_tps[slot]
        elseif compare_mode[] && panel_idx in (5, 6, 7, 8, 9)
            compare_right_tp[]
        else
            state.onScrollData.currentTpIndex >= 0 ? state.onScrollData.currentTpIndex : current_tp_index[]
        end
        panel_mod = uppercase(get(tp_modalities, panel_tp, "PET"))
        is_panel_mri = (mri_main_multimodal_mode[] && panel_idx in (1, 2, 3, 4)) ||
                       (mri_compare_mode[] && panel_idx in (6, 7, 8, 9)) ||
                       (panel_mod in ("T2", "MRI", "MR", "T1", "ADC", "DWI", "DCE", "DYNAMIC", "PROSTATE")) ||
                       occursin("MR", panel_mod) || occursin("T2", panel_mod) || occursin("T1", panel_mod) ||
                       occursin("ADC", panel_mod) || occursin("DWI", panel_mod) || occursin("DCE", panel_mod)

        is_main_match = false
        is_nuc_match = false

        if target_mod == "CT"
            is_main_match = !is_panel_mri && (panel_mod == "CT" || panel_mod == "PET" || panel_mod == "SPECT")
        elseif target_mod in ("T2", "MRI", "MR")
            is_main_match = (panel_mod in ("T2", "MRI", "MR"))
            is_nuc_match = (panel_mod in ("T2", "MRI", "MR"))
        elseif target_mod == "T1"
            is_main_match = (panel_mod == "T1")
            is_nuc_match = (panel_mod == "T1")
        elseif target_mod == "ADC"
            is_main_match = (panel_mod == "ADC")
            is_nuc_match = (panel_mod == "ADC")
        elseif target_mod == "DWI"
            is_main_match = (panel_mod == "DWI")
            is_nuc_match = (panel_mod == "DWI")
        elseif target_mod in ("DCE", "DYNAMIC")
            is_main_match = (panel_mod in ("DCE", "DYNAMIC"))
            is_nuc_match = (panel_mod in ("DCE", "DYNAMIC"))
        elseif target_mod == "PET"
            is_nuc_match = (panel_mod == "PET" || panel_mod == "CT")
        elseif target_mod == "SPECT"
            is_nuc_match = (panel_mod == "SPECT")
        end

        for tex in state.mainForDisplayObjects.listOfTextSpecifications
            tex_name_up = uppercase(strip(tex.name))
            tex_study_up = uppercase(strip(tex.studyType))
            is_nuc_tex = tex_study_up in ("PET", "SPECT") || tex_name_up in ("PET", "SPECT") || tex.isNuclearMask
            # CT textures only: never match PET/SPECT textures (even if isMainImage=true on Panel 2/7 pure PET)
            is_ct_tex = !is_nuc_tex && (tex_study_up == "CT" || tex_name_up == "CT" || (isempty(tex_study_up) && tex.isMainImage))
            if is_main_match && (target_mod == "CT" ? is_ct_tex : (is_ct_tex || (tex.isMainImage && !tex.isNuclearMask)))
                tex.minAndMaxValue = Float32[min_val, max_val]
                state.isSliceChanged = true
                if state.mainForDisplayObjects.vulkanPipelineState !== nothing
                    state.mainForDisplayObjects.vulkanPipelineState.ubo_dirty = true
                end
                println("[WINDOWING-DISPATCH] Matched Panel $(panel_idx) ($(panel_mod)) Main/CT texture $(tex.name): [$(min_val), $(max_val)]"); flush(stdout)
            elseif is_nuc_match && is_nuc_tex
                tex.minAndMaxValue = Float32[min_val, max_val]
                state.isSliceChanged = true
                if state.mainForDisplayObjects.vulkanPipelineState !== nothing
                    state.mainForDisplayObjects.vulkanPipelineState.ubo_dirty = true
                end
                println("[WINDOWING-DISPATCH] Matched Panel $(panel_idx) ($(panel_mod)) Nuc/PET texture $(tex.name): [$(min_val), $(max_val)]"); flush(stdout)
            end
        end
    end
end

function apply_current_windowing_to_states!(stateObjects::Vector{StateDataFields})
    for mod_k in ("CT", "PET", "SPECT", "T2", "ADC", "DWI", "T1", "DCE")
        haskey(current_windowing, mod_k) || continue
        v = current_windowing[mod_k]
        length(v) == 2 || continue
        _apply_windowing_to_panel_list!(mod_k, Float32(v[1]), Float32(v[2]), stateObjects)
    end
end

function reactToWindowing(data::WindowingEvent, stateObjects::Vector{StateDataFields}; persist::Bool=true)
    target_mod = uppercase(strip(data.modality))
    min_v = Float32(data.min_val)
    max_v = Float32(data.max_val)
    _set_windowing_dict!(target_mod, min_v, max_v; mark_user=true)
    apply_mod = target_mod in _CT_PRESET_MODALITIES ? "CT" : target_mod
    if target_mod in _CT_PRESET_MODALITIES
        _set_windowing_dict!("CT", min_v, max_v; mark_user=true)
        try
            LMW = _get_lmw()
            if LMW !== nothing
                obs_dict = getfield(LMW, :_lmw_observables)
                haskey(obs_dict, :sync_windowing_gui) && obs_dict[:sync_windowing_gui]("CT", min_v, max_v)
            end
        catch; end
    end
    println("[WINDOWING-DISPATCH] Received $(target_mod) -> [$(min_v), $(max_v)] on $(length(stateObjects)) panels (MRI quad: $(mri_main_multimodal_mode[]))"); flush(stdout)
    _apply_windowing_to_panel_list!(apply_mod, min_v, max_v, stateObjects)
    if persist
        save_persistent_windowing!()
    end
end

function reactToPetBlend(data::PetBlendEvent, stateObjects::Vector{StateDataFields})
    range_to_update = data.window_id == 0 ? (1:length(stateObjects)) : (data.window_id == 2 ? (6:10) : (1:5))
    for idx in range_to_update
        if idx > length(stateObjects)
            continue
        end
        state = stateObjects[idx]
        for tex in state.mainForDisplayObjects.listOfTextSpecifications
            if tex.isNuclearMask && !tex.isMainImage
                tex.maskContribution = clamp(data.weight, 0.0f0, 1.0f0)
            end
        end
        if state.mainForDisplayObjects.vulkanPipelineState !== nothing
            state.mainForDisplayObjects.vulkanPipelineState.ubo_dirty = true
        end
    end
    @debug "PET/CT blend updated" weight=data.weight window_id=data.window_id
    # Sync GUI blend slider (with guard to prevent circular event loop)
    try
        LMW = _get_lmw()
        if LMW !== nothing
            obs_dict = getfield(LMW, :_lmw_observables)
            if haskey(obs_dict, :slider_blend)
                if haskey(obs_dict, :is_syncing_blend)
                    obs_dict[:is_syncing_blend][] = true
                end
                try
                    obs_dict[:slider_blend].value[] = data.weight
                finally
                    if haskey(obs_dict, :is_syncing_blend)
                        obs_dict[:is_syncing_blend][] = false
                    end
                end
            end
            _safe_redraw(obs_dict)
        end
    catch; end
end

function reactToLabelOpacity(data::LabelOpacityEvent, stateObjects::Vector{StateDataFields})
    opac = clamp(Float32(data.opacity), 0.0f0, 1.0f0)
    for state in stateObjects
        obj = state.mainForDisplayObjects
        for tex in obj.listOfTextSpecifications
            # Update opacity for discrete segmentation masks and label overlays
            if tex.isMultiDiscreteMask || (!tex.isMainImage && !tex.isNuclearMask)
                tex.maskContribution = opac
            end
        end
        if obj.vulkanPipelineState !== nothing
            obj.vulkanPipelineState.ubo_dirty = true
        end
    end
    @debug "Label opacity updated" opacity=opac
    try; set_ai_status!("[Display] Label opacity: $(round(Int, opac * 100))%"); catch; end
    try
        LMW = _get_lmw()
        if LMW !== nothing
            obs_dict = getfield(LMW, :_lmw_observables)
            if haskey(obs_dict, :set_label_opacity_cfg)
                obs_dict[:set_label_opacity_cfg](opac)
            end
            if haskey(obs_dict, :slider_label_opacity)
                if haskey(obs_dict, :is_syncing_label_opacity)
                    obs_dict[:is_syncing_label_opacity][] = true
                end
                try
                    obs_dict[:slider_label_opacity].value[] = opac
                finally
                    if haskey(obs_dict, :is_syncing_label_opacity)
                        obs_dict[:is_syncing_label_opacity][] = false
                    end
                end
            end
            _safe_redraw(obs_dict)
        end
    catch; end
    return opac
end

function reactToPaintVal(data::PaintValEvent, stateObjects::Vector{StateDataFields})
    if data.val > 0
        current_active_lesion_id[] = data.val
    end
    for state in stateObjects
        state.valueForMasToSet = valueForMasToSetStruct(value=data.val, is_painting_active=data.active)
        if data.active
            target_ts = nothing
            for textSpec in state.mainForDisplayObjects.listOfTextSpecifications
                if lymph_node_validation_mode[]
                    if textSpec.name == "Anatomy"
                        target_ts = textSpec
                        break
                    end
                elseif textSpec.name == "Mask" || (textSpec.isMultiDiscreteMask && textSpec.name != "Anatomy")
                    target_ts = textSpec
                    break
                elseif textSpec.name == "manualModif" && target_ts === nothing
                    target_ts = textSpec
                end
            end
            if target_ts !== nothing
                target_ts.isVisible = true
                target_ts.isEditable = true
                state.textureToModifyVec = [target_ts]
            end
        end
    end
    @debug "Paint state updated: val=$(data.val), active=$(data.active)"
end

function reactToChangeBrushSize(data::ChangeBrushSizeEvent, stateObjects::Vector{StateDataFields})
    sz = Int32(max(1, data.size))
    for state in stateObjects
        for ts in state.textureToModifyVec
            ts.strokeWidth = sz
        end
        for ts in state.mainForDisplayObjects.listOfTextSpecifications
            if ts.isEditable || ts.name == "Mask" || ts.name == "manualModif" || ts.isMultiDiscreteMask
                ts.strokeWidth = sz
            end
        end
    end
    if DEBUG_VERBOSE[]; println("Brush size updated to $(data.size)"); flush(stdout); end
end

const tp_node_names = Dict{Int, String}()

# ── EditModeEvent (E key) ──────────────────────────────────────────────────
# Same as clicking the "Paint" button in the Makie metadata window.
# Activates paint mode with the current lesion ID, updates GUI button colors.
function reactToEditMode(data::MakieEvents.EditModeEvent, stateObjects::Vector{StateDataFields})
    lid = current_active_lesion_id[] > 0 ? current_active_lesion_id[] : 1
    for st in stateObjects
        st.fieldKeyboardStruct.isCtrlPressed = false
    end
    # Activate painting in render state (same as PaintValEvent)
    reactToPaintVal(PaintValEvent(lid, true), stateObjects)
    # Update GUI: paint button highlighted, workflow state
    try
        LMW = _get_lmw()
        if LMW !== nothing
            obs_dict = getfield(LMW, :_lmw_observables)
            if haskey(obs_dict, :obs_edit_mode)
                obs_dict[:obs_edit_mode][] = obs_dict[:obs_edit_mode][] + 1
            end
        end
    catch; end
    set_workflow_state!(ScientificWorkflow.WF_EDIT_MASK)
    if PERF_LOG[]; println("[KEYBOARD] E → Edit/Paint mode activated (lesion $lid)"); flush(stdout); end
end

# ── ViewModeEvent (Esc key) ────────────────────────────────────────────────
# Same as clicking the "View" button in the Makie metadata window.
# Deactivates all editing tools (paint, erase, Heat-GDT, move lesion), returns to view mode, updates GUI button colors.
function reactToViewMode(data::MakieEvents.ViewModeEvent, stateObjects::Vector{StateDataFields})
    # Flush any pending stroke undo transaction or post-hoc Heat-GDT commit before leaving edit mode
    try; flush_posthoc_finalize!(); catch; end
    romcad = nothing
    try
        romcad = parentmodule(@__MODULE__).ReactOnMouseClickAndDrag
    catch
        try
            romcad = parentmodule(parentmodule(@__MODULE__)).ReactOnMouseClickAndDrag
        catch; end
    end
    was_heatgdt = false
    if romcad !== nothing
        try; romcad.finalize_active_brush_tx!(stateObjects); catch; end
        was_heatgdt = romcad._heatgdt_mode_active[]
        romcad._heatgdt_mode_active[] = false
        romcad._heatgdt_press_start[] = 0.0
    end
    _vk_heat_active[] = false
    HEAT_GDT_COMMIT_THETA[] = heatgdt_theta[]
    HEAT_GDT_LAST_DISPLAY_THETA[] = HEAT_DISPLAY_RAMP_START

    # Deactivate painting/erasing & move mode across all panels, clear any stale Ctrl latch
    for st in stateObjects
        st.moveLesionMode = false
        st.fieldKeyboardStruct.isCtrlPressed = false
    end
    reactToPaintVal(PaintValEvent(-1, false), stateObjects)
    if was_heatgdt
        set_ai_status!("[View] Exited Heat-GDT / edit mode (Esc)")
    end
    # Update GUI: view button highlighted, workflow state
    try
        LMW = _get_lmw()
        if LMW !== nothing
            obs_dict = getfield(LMW, :_lmw_observables)
            if haskey(obs_dict, :obs_view_mode)
                obs_dict[:obs_view_mode][] = obs_dict[:obs_view_mode][] + 1
            end
        end
    catch; end
    set_workflow_state!(ScientificWorkflow.WF_LESION_REVIEW)
    if PERF_LOG[]; println("[KEYBOARD] Esc → View mode activated"); flush(stdout); end
end

# ── SetTPFirstEvent (Home key) ─────────────────────────────────────────────
# Jump to first TP (baseline). Same as selecting first option in TP dropdown.
function reactToSetTPFirst(data::MakieEvents.SetTPFirstEvent, stateObjects::Vector{StateDataFields})
    if isempty(tp_labels)
        @debug "No TP labels loaded. Home key ignored."
        return
    end
    tp_indices = sort(collect(keys(tp_labels)))
    first_tp = tp_indices[1]
    if current_tp_index[] != first_tp
        reactToSetTimePoint(SetTimePointEvent(first_tp), stateObjects)
        @info "[KEYBOARD] Home → Jump to first TP (index=$first_tp)"
    end
end

# ── SetTPLastEvent (End key) ───────────────────────────────────────────────
# Jump to last TP. Same as selecting last option in TP dropdown.
function reactToSetTPLast(data::MakieEvents.SetTPLastEvent, stateObjects::Vector{StateDataFields})
    if isempty(tp_labels)
        @debug "No TP labels loaded. End key ignored."
        return
    end
    tp_indices = sort(collect(keys(tp_labels)))
    last_tp = tp_indices[end]
    if current_tp_index[] != last_tp
        reactToSetTimePoint(SetTimePointEvent(last_tp), stateObjects)
        @info "[KEYBOARD] End → Jump to last TP (index=$last_tp)"
    end
end

const _shortcut_visibility_cache = Dict{UInt64, Bool}()
const _shortcut_contrib_cache = Dict{UInt64, Float32}()

# ── ToggleMaskVisibilityEvent (Q hold/release) ────────────────────────────
# Q press: hide all masks, bone overlays, and anatomy. Q release: restore.
function reactToToggleMaskVisibility(data::MakieEvents.ToggleMaskVisibilityEvent, stateObjects::Vector{StateDataFields})
    is_press = !data.visible  # true = show (release), false = hide (press)
    for state in stateObjects
        for textSpec in state.mainForDisplayObjects.listOfTextSpecifications
            if is_press
                if !haskey(_shortcut_visibility_cache, objectid(textSpec))
                    _shortcut_visibility_cache[objectid(textSpec)] = textSpec.isVisible
                end
                # Hide: lesion mask, bone overlay, organ mask, anatomy, any multi-discrete mask
                if textSpec.name == "Mask" || textSpec.name == "Bone_Overlay" || textSpec.name == "Bone_Mask" ||
                   textSpec.name == "bone_mask" || textSpec.name == "bone" ||
                   textSpec.name == "Organ_Mask" || textSpec.name == "organ_mask" ||
                   textSpec.name == "Anatomy" ||
                   (textSpec.isMultiDiscreteMask && textSpec.name != "CT" && !textSpec.isMainImage && !textSpec.isNuclearMask)
                    textSpec.isVisible = false
                end
            else
                if haskey(_shortcut_visibility_cache, objectid(textSpec))
                    textSpec.isVisible = _shortcut_visibility_cache[objectid(textSpec)]
                end
            end
        end
        state.isSliceChanged = true
        if state.mainForDisplayObjects.vulkanPipelineState !== nothing
            state.mainForDisplayObjects.vulkanPipelineState.ubo_dirty = true
        end
    end
    if !is_press
        empty!(_shortcut_visibility_cache)
    end
    @debug "[KEYBOARD] Q → Mask visibility: $(data.visible ? "restored" : "hidden")"
end

# ── ShowOnlyPETEvent (P hold) ──────────────────────────────────────────────
# P hold: show only PET/SPECT (hide CT and all lesion/anatomy/bone masks/overlays)
function reactToShowOnlyPET(data::MakieEvents.ShowOnlyPETEvent, stateObjects::Vector{StateDataFields})
    for state in stateObjects
        for textSpec in state.mainForDisplayObjects.listOfTextSpecifications
            tid = objectid(textSpec)
            if data.active  # press: show only PET/SPECT, hide CT and all masks/overlays
                if !haskey(_shortcut_visibility_cache, tid)
                    _shortcut_visibility_cache[tid] = textSpec.isVisible
                end
                is_pet_spect = uppercase(strip(textSpec.studyType)) in ("PET", "SPECT") ||
                               uppercase(strip(textSpec.name)) in ("PET", "SPECT") ||
                               textSpec.isNuclearMask

                if is_pet_spect
                    textSpec.isVisible = true
                    if !textSpec.isMainImage
                        if !haskey(_shortcut_contrib_cache, tid)
                            _shortcut_contrib_cache[tid] = textSpec.maskContribution
                        end
                        # Ensure PET renders at full intensity even when CT is hidden or PET/CT blend was low
                        textSpec.maskContribution = 1.0f0
                    end
                else
                    textSpec.isVisible = false
                end
            else  # release: restore all prior visibility & blend contributions
                if haskey(_shortcut_visibility_cache, tid)
                    textSpec.isVisible = _shortcut_visibility_cache[tid]
                end
                if haskey(_shortcut_contrib_cache, tid)
                    textSpec.maskContribution = _shortcut_contrib_cache[tid]
                end
            end
        end
        state.isSliceChanged = true
        if state.mainForDisplayObjects.vulkanPipelineState !== nothing
            state.mainForDisplayObjects.vulkanPipelineState.ubo_dirty = true
        end
    end
    if !data.active
        empty!(_shortcut_visibility_cache)
        empty!(_shortcut_contrib_cache)
    end
    @debug "[KEYBOARD] P → Show only PET/SPECT: $(data.active ? "active" : "restored")"
end

# ── ShowOnlyCTEvent (T hold) ───────────────────────────────────────────────
# T hold: show only CT textures  
function reactToShowOnlyCT(data::MakieEvents.ShowOnlyCTEvent, stateObjects::Vector{StateDataFields})
    for state in stateObjects
        for textSpec in state.mainForDisplayObjects.listOfTextSpecifications
            if data.active  # press: hide everything except CT
                if !haskey(_shortcut_visibility_cache, objectid(textSpec))
                    _shortcut_visibility_cache[objectid(textSpec)] = textSpec.isVisible
                end
                is_ct_tex = textSpec.studyType == "CT" || (isempty(textSpec.studyType) && textSpec.isMainImage && !textSpec.isNuclearMask && !(uppercase(textSpec.name) in ("PET", "SPECT")))
                
                if is_ct_tex
                    textSpec.isVisible = true
                else
                    textSpec.isVisible = false
                end
            else  # release: restore all
                if haskey(_shortcut_visibility_cache, objectid(textSpec))
                    textSpec.isVisible = _shortcut_visibility_cache[objectid(textSpec)]
                end
            end
        end
        state.isSliceChanged = true
    end
    if !data.active
        empty!(_shortcut_visibility_cache)
    end
end

# ── ToggleSyncScrollEvent (S key) ──────────────────────────────────────────
# S key: toggle synchronized scrolling across panels + sync GUI button
function reactToToggleSyncScroll(data::MakieEvents.ToggleSyncScrollEvent, stateObjects::Vector{StateDataFields})
    for state in stateObjects
        state.mainForDisplayObjects.isSyncScrollOn = !state.mainForDisplayObjects.isSyncScrollOn
    end
    # Sync GUI button
    try
        LMW = _get_lmw()
        if LMW !== nothing
            obs_dict = getfield(LMW, :_lmw_observables)
            if haskey(obs_dict, :obs_sync_scroll_changed)
                obs_dict[:obs_sync_scroll_changed][] = obs_dict[:obs_sync_scroll_changed][] + 1
            end
        end
    catch; end
end

"""
    reactToZoomToFit(data::MakieEvents.ZoomToFitEvent, stateObjects::Vector{StateDataFields})

Fits the image to the panel window by computing the optimal `zoom`, `panX`, and `panY`
for the non-background anatomy bounding box on the current slice (e.g., cropping black padding around
small-FOV pelvic MRI resampled to a whole-body CT grid), or toggles back to full-window fit
(`zoom = 1.0f0, panX = 0.0f0, panY = 0.0f0`) if already fitted. Also exits single-panel double-click zoom if active.
"""
function reactToZoomToFit(data::MakieEvents.ZoomToFitEvent, stateObjects::Vector{StateDataFields})
    # Exit single-panel double-click zoom if active
    wins_to_check = data.window_id == 1 ? (1:1) : (data.window_id == 2 ? (2:2) : (1:2))
    for w_idx in wins_to_check
        if w_idx <= length(quadZoomStates) && quadZoomStates[w_idx].isZoomed
            zs = quadZoomStates[w_idx]
            p_range = (w_idx == 2 && length(stateObjects) >= 10) ? (6:10) : (1:min(5, length(stateObjects)))
            for (offset, p_i) in enumerate(p_range)
                if offset <= length(zs.savedVerts)
                    stateObjects[p_i].calcDimsStruct = Setfield.setproperties(
                        stateObjects[p_i].calcDimsStruct,
                        (mainImageQuadVert = zs.savedVerts[offset],
                         mainQuadVertSize  = zs.savedVertSizes[offset])
                    )
                end
            end
            zs.isZoomed = false
        end
    end

    panel_range = if data.window_id == 1
        1:min(5, length(stateObjects))
    elseif data.window_id == 2
        6:length(stateObjects)
    else
        1:length(stateObjects)
    end

    # Helper: compute non-background bounding box fit (zoom, panX, panY) for a panel's current slice
    function _compute_panel_fit(state::StateDataFields, panel_idx::Int)
        w = max(1, Int(state.calcDimsStruct.imageTextureWidth))
        h = max(1, Int(state.calcDimsStruct.imageTextureHeight))
        if isempty(state.onScrollData.dataToScroll)
            return (1.0f0, 0.0f0, 0.0f0)
        end
        # Pick primary image volume ("CT" first, otherwise first volume)
        vol = nothing
        for scr in state.onScrollData.dataToScroll
            if scr.name == "CT"
                vol = scr.dat
                break
            end
        end
        if vol === nothing
            vol = state.onScrollData.dataToScroll[1].dat
        end
        dim = clamp(Int(state.onScrollData.dimensionToScroll), 1, 3)
        sl = clamp(Int(state.currentDisplayedSlice), 1, max(1, size(vol, dim)))
        slice_2d = selectdim(vol, dim, sl)
        sw, sh = size(slice_2d, 1), size(slice_2d, 2)
        if sw <= 1 || sh <= 1
            return (1.0f0, 0.0f0, 0.0f0)
        end

        panel_tp = if mri_compare_mode[] && panel_idx in (6, 7, 8, 9)
            state.onScrollData.currentTpIndex >= 0 ? state.onScrollData.currentTpIndex : current_tp_index[]
        elseif compare_mode[] && panel_idx in (5, 6, 7, 8, 9)
            compare_right_tp[]
        else
            state.onScrollData.currentTpIndex >= 0 ? state.onScrollData.currentTpIndex : current_tp_index[]
        end
        panel_mod = uppercase(get(tp_modalities, panel_tp, "PET"))
        is_mri_mod = panel_mod in ("T2", "MRI", "MR", "T1", "ADC", "DWI", "DCE", "DYNAMIC")

        min_v = Inf32
        max_v = -Inf32
        @inbounds for j in 1:sh, i in 1:sw
            v = Float32(slice_2d[i, j])
            if isfinite(v)
                v < min_v && (min_v = v)
                v > max_v && (max_v = v)
            end
        end
        if !isfinite(min_v) || max_v <= min_v
            return (1.0f0, 0.0f0, 0.0f0)
        end

        thresh = if is_mri_mod
            max(0.001f0, min_v + 0.01f0 * (max_v - min_v))
        elseif min_v < -500.0f0
            # CT in HU: tissue/body > -500 HU
            -500.0f0
        else
            min_v + 0.02f0 * (max_v - min_v)
        end

        min_x = sw + 1; max_x = 0
        min_y = sh + 1; max_y = 0
        @inbounds for j in 1:sh, i in 1:sw
            v = Float32(slice_2d[i, j])
            if isfinite(v) && v > thresh
                i < min_x && (min_x = i)
                i > max_x && (max_x = i)
                j < min_y && (min_y = j)
                j > max_y && (max_y = j)
            end
        end

        if max_x <= min_x || max_y <= min_y
            return (1.0f0, 0.0f0, 0.0f0)
        end

        span_x = Float32(max_x - min_x + 1) / Float32(w)
        span_y = Float32(max_y - min_y + 1) / Float32(h)
        max_span = max(span_x, span_y)
        # If non-zero content already fills >= 90% of the frame, fit is 1.0x centered
        if max_span >= 0.90f0
            return (1.0f0, 0.0f0, 0.0f0)
        end

        # Fit with 6% margin around the non-zero anatomy bounding box
        fit_zoom = clamp(1.0f0 / (max_span * 1.06f0), 1.0f0, 12.0f0)
        cx_norm = (Float32(min_x + max_x) * 0.5f0) / Float32(w)
        cy_norm = (Float32(min_y + max_y) * 0.5f0) / Float32(h)
        # Note: in MedEye3d shader, offsetX = panY (horizontal UV shift) and offsetY = panX (vertical UV shift)
        fit_panY = clamp(cx_norm - 0.5f0, -0.5f0, 0.5f0)
        fit_panX = clamp(cy_norm - 0.5f0, -0.5f0, 0.5f0)
        return (fit_zoom, fit_panX, fit_panY)
    end

    # In MRI Comparison mode (panels 6-9) and Main Window MRI Multimodal mode (panels 1-4),
    # compute a unified bounding box fit from the T2 reference panel so all 4 synchronized
    # MRI modalities (including wider-FOV T1) share the exact same zoom and pan.
    function _compute_shared_mri_fit(ref_panel::Int)
        f_z, f_px, f_py = _compute_panel_fit(stateObjects[ref_panel], ref_panel)
        cur_z = stateObjects[ref_panel].calcDimsStruct.zoom
        cur_px = stateObjects[ref_panel].calcDimsStruct.panX
        cur_py = stateObjects[ref_panel].calcDimsStruct.panY
        # Toggle: if already at fit_zoom (or if fit_zoom == 1.0), reset to 1.0; otherwise apply fit_zoom
        if abs(cur_z - f_z) < 0.08f0 && abs(cur_px - f_px) < 0.03f0 && abs(cur_py - f_py) < 0.03f0
            return (1.0f0, 0.0f0, 0.0f0)
        else
            return (f_z, f_px, f_py)
        end
    end
    mri_main_shared_fit = (mri_main_multimodal_mode[] && length(stateObjects) >= 4 && (1 in panel_range)) ?
        _compute_shared_mri_fit(1) : nothing
    mri_shared_fit = (mri_compare_mode[] && length(stateObjects) >= 9 && (6 in panel_range)) ?
        _compute_shared_mri_fit(6) : nothing

    for idx in panel_range
        state = stateObjects[idx]
        if state.calcDimsStruct.mainQuadVertSize <= 0 || all(iszero, state.calcDimsStruct.mainImageQuadVert)
            state.calcDimsStruct.zoom = 1.0f0
            state.calcDimsStruct.panX = 0.0f0
            state.calcDimsStruct.panY = 0.0f0
            continue
        end
        shared_fit = if mri_main_multimodal_mode[] && idx in (1, 2, 3, 4)
            mri_main_shared_fit
        elseif mri_compare_mode[] && idx in (6, 7, 8, 9)
            mri_shared_fit
        else
            nothing
        end
        if shared_fit !== nothing
            state.calcDimsStruct.zoom = shared_fit[1]
            state.calcDimsStruct.panX = shared_fit[2]
            state.calcDimsStruct.panY = shared_fit[3]
        else
            f_z, f_px, f_py = _compute_panel_fit(state, idx)
            cur_z = state.calcDimsStruct.zoom
            cur_px = state.calcDimsStruct.panX
            cur_py = state.calcDimsStruct.panY
            if abs(cur_z - f_z) < 0.08f0 && abs(cur_px - f_px) < 0.03f0 && abs(cur_py - f_py) < 0.03f0
                state.calcDimsStruct.zoom = 1.0f0
                state.calcDimsStruct.panX = 0.0f0
                state.calcDimsStruct.panY = 0.0f0
            else
                state.calcDimsStruct.zoom = f_z
                state.calcDimsStruct.panX = f_px
                state.calcDimsStruct.panY = f_py
            end
        end
    end
    @info "[VIEWPORT] Zoom to Fit applied (window=$(data.window_id))"
end

# ──────────────────────────────────────────────────────────────────────────────
# Lesion Deletion + Undo
# ──────────────────────────────────────────────────────────────────────────────

"""
Resolve `(panel_tp, force_unpermuted)` for display panel `p` respecting MRI multimodal, MRI compare, and TP compare modes.
"""
function _panel_tp_and_unpermuted(stateObjects::Vector{StateDataFields}, p::Int)::Tuple{Int, Bool}
    is_mri_main = mri_main_multimodal_mode[] && p in (1, 2, 3, 4)
    is_mri_cmp = mri_compare_mode[] && p in (6, 7, 8, 9)
    if is_mri_main || is_mri_cmp
        st_tp = stateObjects[p].onScrollData.currentTpIndex
        if st_tp >= 0
            return (st_tp, true)
        end
        mri_tps = !isempty(mri_compare_tps) ? mri_compare_tps : get_mri_comparison_tps(current_tp_index[])
        if !isempty(mri_tps)
            slot = clamp(is_mri_main ? p : (p - 5), 1, length(mri_tps))
            return (mri_tps[slot], true)
        end
        return (current_tp_index[], true)
    elseif compare_mode[] && p in (5, 6, 7, 8, 9) && compare_right_tp[] >= 0
        return (compare_right_tp[], false)
    end
    return (current_tp_index[], false)
end

"""
    reactToDeleteLesion(data::MakieEvents.DeleteLesionEvent, stateObjects::Vector{StateDataFields})

Deletes a lesion on the active timepoint: snapshots & zeros its mask voxels, removes metadata
from lesion_db, clears active-TP caches, and pushes an UndoRecord so Ctrl+Z restores it cleanly.
"""
function reactToDeleteLesion(data::MakieEvents.DeleteLesionEvent, stateObjects::Vector{StateDataFields})
    println("[DELETE] reactToDeleteLesion ENTERED, lesion_id=$(data.lesion_id)"); flush(stdout)
    lid = data.lesion_id
    if lid <= 0
        @warn "[DELETE] Invalid lesion ID: $lid"
        return
    end
    lid_str = string(lid)
    active_tp = current_tp_index[]
    is_ln_mode = lymph_node_validation_mode[]

    # Access LMW for lesion_db and autosave
    LMW = _get_lmw()
    local db_ref = nothing
    if LMW !== nothing
        try
            db_ref = getfield(LMW, :_active_lesion_db)[]
        catch; end
    end

    has_meta = (db_ref !== nothing && isa(db_ref, Observable) && haskey(db_ref[], lid_str))
    db_dict = has_meta ? db_ref[] : Dict{String, Any}()
    meta_backup = has_meta ? deepcopy(db_dict[lid_str]) : Dict{String, Any}("_display_name" => "Lesion $lid")
    display_name = get(meta_backup, "_display_name", "Lesion $lid")

    println("[DELETE] Deleting lesion $lid ($display_name) on TP $active_tp..."); flush(stdout)
    t_start = time()

    # 1. Snapshot mask / anatomy voxels strictly from active_tp for undo
    # (prevents colliding per-modality IDs across CT vs MRI TPs from being wiped together)
    mask_backups = Dict{Int, Vector{Tuple{CartesianIndex{3}, Int16}}}()
    anat_backups = Dict{Int, Vector{Tuple{CartesianIndex{3}, Int16}}}()
    lock(_tp_cache_lock) do
        if haskey(tp_data_cache, active_tp)
            entry = tp_data_cache[active_tp]
            if is_ln_mode
                src_anat = entry.anat_i16 !== nothing ? entry.anat_i16 : entry.anatomy
                if src_anat !== nothing
                    coords = findall(==(lid), src_anat)
                    if !isempty(coords)
                        anat_backups[active_tp] = [(c, Int16(lid)) for c in coords]
                    end
                end
            else
                coords = findall(==(Int16(lid)), entry.mask_i16)
                if !isempty(coords)
                    mask_backups[active_tp] = [(c, Int16(lid)) for c in coords]
                end
            end
        end
    end

    # 2. Snapshot organ/segment mappings & cross-TP match groups for active_tp
    organ_backup = Dict{Int, String}()
    seg_backup = Dict{Int, String}()
    if haskey(tp_organ_mapping, active_tp) && haskey(tp_organ_mapping[active_tp], lid)
        organ_backup[active_tp] = tp_organ_mapping[active_tp][lid]
    end
    if haskey(tp_segment_names, active_tp) && haskey(tp_segment_names[active_tp], lid)
        seg_backup[active_tp] = tp_segment_names[active_tp][lid]
    end
    global_organ_bak = (active_tp == 0 && haskey(global_organ_mapping[], lid)) ? global_organ_mapping[][lid] : nothing

    node_name_del = get_node_name_for_tp(active_tp)
    match_backup = Dict{Int, Vector{Tuple{String, Int, String}}}()
    try
        LA_pre = _get_la()
        if LA_pre !== nothing && isdefined(LA_pre, :snapshot_match_groups_for_lesion)
            match_backup = LA_pre.snapshot_match_groups_for_lesion(node_name_del, lid)
        end
    catch; end

    # 3. Build undo closure
    undo_fn = function()
        _restore_deleted_lesion(
            lid, meta_backup, mask_backups, organ_backup, seg_backup, global_organ_bak, stateObjects;
            anat_backups=anat_backups, match_backup=match_backup, deleted_tp=active_tp
        )
    end
    UndoStack.push_undo!(UndoStack.UndoRecord(
        "Delete $display_name", undo_fn, time()))

    # 4. Zero mask / anatomy voxels strictly for active_tp in tp_data_cache
    lock(_tp_cache_lock) do
        if haskey(tp_data_cache, active_tp)
            entry = tp_data_cache[active_tp]
            changed = false
            if is_ln_mode
                if entry.anat_i16 !== nothing
                    for idx in findall(==(Int16(lid)), entry.anat_i16)
                        entry.anat_i16[idx] = Int16(0)
                        changed = true
                    end
                end
                if entry.anatomy !== nothing && entry.anatomy !== entry.anat_i16
                    for idx in findall(==(UInt16(lid)), entry.anatomy)
                        entry.anatomy[idx] = UInt16(0)
                        changed = true
                    end
                end
                if changed
                    mark_tp_anatomy_dirty!(active_tp)
                end
            else
                for idx in findall(==(Int16(lid)), entry.mask_i16)
                    entry.mask_i16[idx] = Int16(0)
                    if eltype(entry.mask) == Int8
                        entry.mask[idx] = Int8(0)
                    else
                        entry.mask[idx] = zero(eltype(entry.mask))
                    end
                    changed = true
                end
                if changed
                    mark_tp_mask_dirty!(active_tp)
                end
            end
        end
    end

    # 4b. Zero matching mask voxels ONLY in panels displaying active_tp
    target_scr_names = is_ln_mode ? ("Anatomy",) : ("Mask", "manualModif", "segmentation", "mask")
    for p in 1:length(stateObjects)
        p_tp, _ = _panel_tp_and_unpermuted(stateObjects, p)
        p_tp == active_tp || continue
        for scrDat in stateObjects[p].onScrollData.dataToScroll
            if scrDat.name in target_scr_names
                try
                    for idx in findall(x -> x == lid, scrDat.dat)
                        scrDat.dat[idx] = zero(eltype(scrDat.dat))
                    end
                catch; end
            end
        end
    end

    # 5. Remove from lesion_db if present
    if has_meta && db_ref !== nothing
        new_db = copy(db_dict)
        delete!(new_db, lid_str)
        db_ref[] = new_db  # triggers Observable listeners
    end

    # 6. Invalidate caches referencing this lesion on active_tp
    _invalidate_lesion_caches(lid; active_tp=active_tp)

    # 7. Remove from UI dropdown list (selecting previous lesion in queue)
    ui_next_lid::Union{Nothing, Int} = nothing
    if LMW !== nothing
        try
            if isdefined(LMW, :remove_lesion_from_ui!)
                ui_next_lid = LMW.remove_lesion_from_ui!(lid)
            end
        catch e
            @warn "[DELETE] remove_lesion_from_ui failed: $e"
        end
    end

    # 8. Remove from match groups
    try
        LA = _get_la()
        if LA !== nothing
            node_name = get_node_name_for_tp(current_tp_index[])
            LA.remove_from_match_group!(node_name, lid)
        end
    catch e
        @warn "[DELETE] Failed to remove from match groups: $e"
    end

    # 9. Invalidate E-PSMA report
    try
        p = parentmodule(parentmodule(@__MODULE__))
        if isdefined(p, :EPSMAStructuredReport)
            ESR = getfield(p, :EPSMAStructuredReport)
            ESR.invalidate_report!(current_tp_index[])
        end
    catch; end

    # 10. Trigger autosave via LMW
    if LMW !== nothing
        try
            LMW.request_autosave(skip_dictation=true)
        catch; end
    end

    # 11. Determine next active lesion (previous in UI queue, or previous ID) and sync
    remaining = Int[]
    if db_ref !== nothing && isa(db_ref, Observable)
        for k in keys(db_ref[])
            p = tryparse(Int, k)
            p !== nothing && p != lid && push!(remaining, p)
        end
    end
    sort!(remaining)

    next_lid::Union{Nothing, Int} = if ui_next_lid !== nothing && ui_next_lid != lid
        ui_next_lid
    elseif !isempty(remaining)
        prev_candidates = filter(<(lid), remaining)
        !isempty(prev_candidates) ? last(prev_candidates) : first(remaining)
    else
        nothing
    end

    if next_lid !== nothing
        current_active_lesion_id[] = next_lid
        try
            reactToSyncLesion(SyncLesionEvent(next_lid, is_single_lesion_mode[]), stateObjects)
        catch; end
        if LMW !== nothing
            try
                lmw_lid_obs = getfield(LMW, :active_lesion_id)
                if LMW.parse_lesion_id(lmw_lid_obs[]) != next_lid
                    lmw_lid_obs[] = string(next_lid)
                end
            catch; end
        end
    else
        current_active_lesion_id[] = 0
        try
            reactToSyncLesion(SyncLesionEvent(0, is_single_lesion_mode[]), stateObjects)
        catch; end
        if LMW !== nothing
            try
                lmw_lid_obs = getfield(LMW, :active_lesion_id)
                lmw_lid_obs[] = "(none)"
            catch; end
        end
    end

    # 12. Re-upload mask textures for visible panels & mark UBO dirty
    for p in 1:min(length(stateObjects), 10)
        try
            stateObjects[p].isSliceChanged = true
            _force_texture_upload!(stateObjects, p)
            if stateObjects[p].mainForDisplayObjects.vulkanPipelineState !== nothing
                stateObjects[p].mainForDisplayObjects.vulkanPipelineState.ubo_dirty = true
            end
        catch; end
    end

    elapsed = round((time() - t_start) * 1000, digits=1)
    println("[DELETE] ✅ Lesion $lid ($display_name) deleted in $(elapsed)ms. Ctrl+Z to undo."); flush(stdout)
end

"""
    _invalidate_lesion_caches(lid::Int)

Clears all caches that might reference the given lesion ID.
"""
function _invalidate_lesion_caches(lid::Int; active_tp::Union{Int, Nothing}=nothing)
    # Clear mask ID & per-lesion metric caches (scoped to active_tp when provided)
    try
        LMW = _get_lmw()
        if LMW !== nothing
            try
                m_cache = getfield(LMW, :_MASK_IDS_CACHE)
                if active_tp === nothing
                    empty!(m_cache)
                else
                    delete!(m_cache, active_tp)
                end
            catch; end
            try
                vc = getfield(LMW, :_volume_cache)
                for key in collect(keys(vc))
                    tp_k, l = key
                    (l == lid && (active_tp === nothing || tp_k == active_tp)) && delete!(vc, key)
                end
            catch; end
            try
                oc = getfield(LMW, :_organ_classification_cache)
                for key in collect(keys(oc))
                    tp_k, l = key
                    (l == lid && (active_tp === nothing || tp_k == active_tp)) && delete!(oc, key)
                end
            catch; end
            try
                cid_cache = getfield(LMW, :_cached_lesion_ids)
                if active_tp === nothing
                    empty!(cid_cache)
                else
                    delete!(cid_cache, active_tp)
                end
            catch; end
            try
                sc = getfield(LMW, :_lesion_suv_cache)
                for key in collect(keys(sc))
                    tp_k, l = key
                    (l == lid && (active_tp === nothing || tp_k == active_tp)) && delete!(sc, key)
                end
            catch; end
        end
    catch; end

    # Clear centroids cache
    for key in collect(keys(lesion_centroids_cache))
        if key isa Tuple && length(key) >= 2 && last(key) == lid
            if active_tp === nothing || first(key) == active_tp || first(key) == get_node_name_for_tp(active_tp)
                delete!(lesion_centroids_cache, key)
            end
        elseif key == lid && (active_tp === nothing || active_tp == current_tp_index[])
            delete!(lesion_centroids_cache, key)
        end
    end
    # Clear bone subsegments cache
    for key in collect(keys(bone_subsegments_cache))
        if key isa Tuple && any(x -> x isa Int && x == lid, key)
            if active_tp === nothing || first(key) == active_tp || first(key) == get_node_name_for_tp(active_tp)
                delete!(bone_subsegments_cache, key)
            end
        end
    end
    # Remove from organ/segment mappings (only active_tp when scoped)
    if active_tp === nothing
        for (_, mapping) in tp_organ_mapping
            delete!(mapping, lid)
        end
        for (_, mapping) in tp_segment_names
            delete!(mapping, lid)
        end
        haskey(global_organ_mapping[], lid) && delete!(global_organ_mapping[], lid)
    else
        haskey(tp_organ_mapping, active_tp) && delete!(tp_organ_mapping[active_tp], lid)
        haskey(tp_segment_names, active_tp) && delete!(tp_segment_names[active_tp], lid)
        if active_tp == 0 && haskey(global_organ_mapping[], lid)
            delete!(global_organ_mapping[], lid)
        end
    end
    # Clear AI backups
    for key in collect(keys(_ai_mask_backups))
        tp_k, l = key
        (l == lid && (active_tp === nothing || tp_k == active_tp)) && delete!(_ai_mask_backups, key)
    end
    for key in collect(keys(_ai_anatomy_backups))
        tp_k, l = key
        (l == lid && (active_tp === nothing || tp_k == active_tp)) && delete!(_ai_anatomy_backups, key)
    end
end

"""
    _restore_deleted_lesion(...)

Undo function: restores a previously deleted lesion's metadata, mask/anatomy voxels, match groups, and panel overlays.
"""
function _restore_deleted_lesion(lid::Int, meta_backup::Dict, mask_backups::Dict,
                                  organ_backup::Dict, seg_backup::Dict,
                                  global_organ_bak, stateObjects::Vector{StateDataFields};
                                  anat_backups::Dict=Dict{Int, Vector{Tuple{CartesianIndex{3}, Int16}}}(),
                                  match_backup::Dict=Dict{Int, Vector{Tuple{String, Int, String}}}(),
                                  deleted_tp::Union{Int, Nothing}=nothing)
    lid_str = string(lid)
    println("[UNDO] Restoring lesion $lid..."); flush(stdout)

    LMW = _get_lmw()
    if LMW === nothing
        @error "[UNDO] LesionMetadataWindow not available — cannot restore"
        return
    end

    local db_ref
    try
        db_ref = getfield(LMW, :_active_lesion_db)[]
    catch
        @error "[UNDO] Cannot access _active_lesion_db"
        return
    end

    # 1. Restore metadata
    new_db = copy(db_ref[])
    new_db[lid_str] = meta_backup
    db_ref[] = new_db

    # 2. Restore mask & anatomy voxels
    restored_tps = Set{Int}()
    lock(_tp_cache_lock) do
        for (tp_i, coords_vals) in mask_backups
            if haskey(tp_data_cache, tp_i)
                entry = tp_data_cache[tp_i]
                for (c, v) in coords_vals
                    entry.mask_i16[c] = v
                    if eltype(entry.mask) == Int8
                        entry.mask[c] = Int8(clamp(v, typemin(Int8), typemax(Int8)))
                    else
                        entry.mask[c] = eltype(entry.mask)(v)
                    end
                end
                mark_tp_mask_dirty!(tp_i)
                push!(restored_tps, tp_i)
            end
        end
        for (tp_i, coords_vals) in anat_backups
            if haskey(tp_data_cache, tp_i)
                entry = tp_data_cache[tp_i]
                for (c, v) in coords_vals
                    if entry.anat_i16 !== nothing
                        entry.anat_i16[c] = v
                    end
                    if entry.anatomy !== nothing && entry.anatomy !== entry.anat_i16
                        entry.anatomy[c] = eltype(entry.anatomy)(v)
                    end
                end
                mark_tp_anatomy_dirty!(tp_i)
                push!(restored_tps, tp_i)
            end
        end
    end

    # 3. Restore organ/segment mappings & match groups
    for (tp_i, name) in organ_backup
        haskey(tp_organ_mapping, tp_i) || (tp_organ_mapping[tp_i] = Dict{Int,String}())
        tp_organ_mapping[tp_i][lid] = name
    end
    for (tp_i, name) in seg_backup
        haskey(tp_segment_names, tp_i) || (tp_segment_names[tp_i] = Dict{Int,String}())
        tp_segment_names[tp_i][lid] = name
    end
    if global_organ_bak !== nothing
        global_organ_mapping[][lid] = global_organ_bak
    end
    if !isempty(match_backup)
        try
            LA = _get_la()
            if LA !== nothing && isdefined(LA, :restore_match_groups!)
                LA.restore_match_groups!(match_backup)
            end
        catch e
            @warn "[UNDO] Failed to restore match groups: $e"
        end
    end

    # 4. Invalidate caches (will repopulate on access)
    _invalidate_lesion_caches(lid; active_tp=deleted_tp)

    # 5. Trigger autosave
    try
        LMW.request_autosave(skip_dictation=true)
    catch; end

    # 5b. Restore to UI dropdown list
    display_name = get(meta_backup, "_display_name", "Lesion $lid")
    try
        if isdefined(LMW, :add_or_restore_lesion_in_ui!)
            LMW.add_or_restore_lesion_in_ui!(lid, display_name)
        end
    catch e
        @warn "[UNDO] add_or_restore_lesion_in_ui failed: $e"
    end

    # 5c. Reload ONLY panels showing a restored TP (preserving each panel's TP, layout, and slice!)
    for p in 1:min(length(stateObjects), 10)
        panel_tp, force_unperm = _panel_tp_and_unpermuted(stateObjects, p)
        (panel_tp in restored_tps) || continue
        if haskey(tp_data_cache, panel_tp)
            try
                prev_slice = stateObjects[p].currentDisplayedSlice
                _load_tp_from_entry!(stateObjects, tp_data_cache[panel_tp], p; force_unpermuted=force_unperm, tp_override=panel_tp)
                max_sl = max(1, Int(stateObjects[p].onScrollData.slicesNumber))
                stateObjects[p].currentDisplayedSlice = clamp(prev_slice, 1, max_sl)
            catch; end
        end
    end

    # 6. Re-upload mask textures & mark UBO dirty
    for p in 1:min(length(stateObjects), 10)
        try
            stateObjects[p].isSliceChanged = true
            _force_texture_upload!(stateObjects, p)
            if stateObjects[p].mainForDisplayObjects.vulkanPipelineState !== nothing
                stateObjects[p].mainForDisplayObjects.vulkanPipelineState.ubo_dirty = true
            end
        catch; end
    end

    # 7. Navigate to restored lesion
    current_active_lesion_id[] = lid
    try
        reactToSyncLesion(SyncLesionEvent(lid, is_single_lesion_mode[]), stateObjects)
    catch; end
    try
        lmw_lid_obs = getfield(LMW, :active_lesion_id)
        lmw_lid_obs[] = string(lid)
    catch; end

    # 8. Invalidate E-PSMA report
    try
        p_mod = parentmodule(parentmodule(@__MODULE__))
        if isdefined(p_mod, :EPSMAStructuredReport)
            ESR = getfield(p_mod, :EPSMAStructuredReport)
            ESR.invalidate_report!(current_tp_index[])
        end
    catch; end

    println("[UNDO] ✅ Lesion $lid restored."); flush(stdout)
end

"""
    reactToUndo(data::MakieEvents.UndoEvent, stateObjects::Vector{StateDataFields})

Pops the most recent undoable action from the UndoStack and executes it.
"""
function reactToUndo(data::MakieEvents.UndoEvent, stateObjects::Vector{StateDataFields})
    try; flush_posthoc_finalize!(); catch; end
    if _pending_brush_finalizer[] !== nothing
        try
            _pending_brush_finalizer[](stateObjects)
        catch e
            @debug "[UNDO] Pending brush finalizer skipped: $e"
        end
    end
    desc = UndoStack.pop_undo!()
    if desc === nothing
        println("[UNDO] Nothing to undo."); flush(stdout)
        try; set_ai_status!("[Undo] Nothing to undo"); catch; end
    else
        println("[UNDO] Reverted: $desc"); flush(stdout)
    end
end

function _get_lmw()
    p = parentmodule(parentmodule(@__MODULE__))
    if isdefined(p, :LesionMetadataWindow)
        return getfield(p, :LesionMetadataWindow)
    elseif isdefined(Main, :MedEye3d) && isdefined(Main.MedEye3d, :LesionMetadataWindow)
        return Main.MedEye3d.LesionMetadataWindow
    end
    return nothing
end

function _get_la()
    if isdefined(@__MODULE__, :LesionAssociation)
        return getfield(@__MODULE__, :LesionAssociation)
    end
    p = parentmodule(parentmodule(@__MODULE__))
    if isdefined(p, :LesionAssociation)
        return getfield(p, :LesionAssociation)
    elseif isdefined(Main, :MedEye3d) && isdefined(Main.MedEye3d, :LesionAssociation)
        return Main.MedEye3d.LesionAssociation
    end
    return nothing
end

function get_node_name_for_tp(tp_idx::Int)::String
    if haskey(tp_node_names, tp_idx)
        return tp_node_names[tp_idx]
    end
    @warn "No node name for TP $tp_idx — tp_node_names not populated from HDF5"
    return "Unknown_TP_$tp_idx"
end

"""
    get_companion_nodes_for_tp(tp_idx::Int) -> Vector{String}

Return all node names corresponding to the same multi-parametric exam / time point as `tp_idx`.
For MRI (T2, ADC, DWI, T1, DCE, etc.), all co-registered MRI time points share the same lesion mask
and match group. For CT/PET, returns the baseline/PET node.
"""
function get_companion_nodes_for_tp(tp_idx::Int)::Vector{String}
    is_mri(t::Int) = begin
        mod = uppercase(strip(get(tp_modalities, t, "")))
        if mod in ("T2", "MRI", "MR", "T1", "ADC", "DWI", "DCE", "DYNAMIC", "PROSTATE")
            return true
        end
        lbl = uppercase(strip(get(tp_labels, t, "")))
        if occursin("T2", lbl) || occursin("ADC", lbl) || occursin("DWI", lbl) || occursin("T1", lbl) || occursin("DCE", lbl) || occursin("DYNAMIC", lbl) || occursin("PROSTATE", lbl) || occursin("MR", lbl)
            return true
        end
        return false
    end

    all_known_tps = sort(unique(vcat(collect(keys(tp_labels)), collect(keys(tp_node_names)), mri_compare_tps)))

    if is_mri(tp_idx)
        mri_tps = filter(is_mri, all_known_tps)
        if !isempty(mri_compare_tps)
            mri_tps = sort(unique(vcat(mri_tps, mri_compare_tps)))
        end
        nodes = String[get_node_name_for_tp(t) for t in mri_tps if haskey(tp_node_names, t) && !isempty(tp_node_names[t])]
        if isempty(nodes)
            cur = get_node_name_for_tp(tp_idx)
            !isempty(cur) && push!(nodes, cur)
        end
        return unique(nodes)
    end

    node = get_node_name_for_tp(tp_idx)
    return isempty(node) ? String[] : String[node]
end
export get_companion_nodes_for_tp

const current_active_lesion_id = Ref(0)

const DEFAULT_BONE_LABEL_IDS = Set{Int}([
    # TotalSegmentator vertebrae, ribs, pelvic bones, extremities
    27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50,
    51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74,
    75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98,
    99, 100, 101, 102, 103, 104, 136, 145, 153, 164, 182
])
const bone_label_ids = Ref{Set{Int}}(copy(DEFAULT_BONE_LABEL_IDS))

"""
    is_bone_lesion(panel_tp::Int, lid::Int)::Bool

Determines whether a lesion is classified as a bone lesion type ("Bone Meta").
Checks in order:
1. Active Lesion DB in LesionMetadataWindow (for user-selected or auto-assigned "LesionType" == "Bone Meta")
2. Per-TP organ mapping (tp_organ_mapping[panel_tp][lid]) via classify_organ_to_lesion_type or keyword match
3. Global organ mapping (global_organ_mapping[][lid]) via classify_organ_to_lesion_type or keyword match
4. Conservative fallback: returns false for non-bone or unknown lesions.
"""
function is_bone_lesion(panel_tp::Int, lid::Int)::Bool
    if lid <= 0
        return false
    end
    # 1. Check Lesion DB in LMW
    try
        LMW = _get_lmw()
        if LMW !== nothing && isdefined(LMW, :get_active_lesion_db)
            db = LMW.get_active_lesion_db()
            lid_str = string(lid)
            if haskey(db, lid_str)
                ltype = get(db[lid_str], "LesionType", "")
                if !isempty(ltype)
                    return ltype == "Bone Meta"
                end
            end
        end
    catch; end

    # 2. Check per-TP organ mapping
    organ = ""
    if haskey(tp_organ_mapping, panel_tp) && haskey(tp_organ_mapping[panel_tp], lid)
        organ = tp_organ_mapping[panel_tp][lid]
    elseif haskey(global_organ_mapping[], lid)
        organ = global_organ_mapping[][lid]
    end

    if !isempty(organ) && organ != "Unknown"
        LA = _get_la()
        if LA !== nothing && isdefined(LA, :classify_organ_to_lesion_type)
            try
                return LA.classify_organ_to_lesion_type(organ) == "Bone Meta"
            catch; end
        end
        # Regex keyword match fallback
        return occursin(r"(bone|vertebra|rib|femur|pelvis|sacrum|skull|sternum|ilium|ischium|pubis|clavicle|scapula|humerus|tibia|fibula|spine|c[1-7]|t[1-9]|t1[0-2]|l[1-5]|s[1-5])"i, organ)
    end

    return false
end
export is_bone_lesion, bone_label_ids

"""
Fast on-the-fly computation of bone surface (cortex) and bone marrow (trabecula) subsegments around a bone lesion.
"""
function compute_bone_subsegments_fast(mask_vol::AbstractArray{<:Integer, 3}, skelly_vol::AbstractArray{<:Real, 3}, target_id::Int; spacing=(1.0, 1.0, 2.0), offset=(1, 1, 1))
    lesion_vox = findall(mask_vol .== target_id)
    if isempty(lesion_vox) || isempty(skelly_vol)
        return (CartesianIndex{3}[], CartesianIndex{3}[])
    end
    
    sz = size(mask_vol)
    xs = [I[1] for I in lesion_vox]
    ys = [I[2] for I in lesion_vox]
    zs = [I[3] for I in lesion_vox]
    
    margin_x = ceil(Int, 20.0 / spacing[1])
    margin_y = ceil(Int, 20.0 / spacing[2])
    margin_z = ceil(Int, 20.0 / spacing[3])
    
    x_min, x_max, y_min, y_max, z_min, z_max = if offset == (1, 1, 1)
        (max(1, minimum(xs) - margin_x), min(sz[1], maximum(xs) + margin_x),
         max(1, minimum(ys) - margin_y), min(sz[2], maximum(ys) + margin_y),
         max(1, minimum(zs) - margin_z), min(sz[3], maximum(zs) + margin_z))
    else
        (1, sz[1], 1, sz[2], 1, sz[3])
    end
    
    crop_mask = offset == (1, 1, 1) ? view(mask_vol, x_min:x_max, y_min:y_max, z_min:z_max) : mask_vol
    crop_skelly = offset == (1, 1, 1) ? view(skelly_vol, x_min:x_max, y_min:y_max, z_min:z_max) : skelly_vol
    
    crop_lesion = findall(crop_mask .== target_id)
    crop_bone_vox = findall(crop_skelly .> 0)
    if isempty(crop_lesion) || isempty(crop_bone_vox)
        return (CartesianIndex{3}[], CartesianIndex{3}[])
    end
    
    # === Erosion-based bone surface extraction ===
    # Compute 6-connected erosion: a bone voxel is "interior" only if ALL 6 face-adjacent
    # neighbors are also bone. Surface = bone & ~interior (1-voxel-thick shell).
    cx, cy, cz = size(crop_skelly)
    crop_bone_bool = Array{Bool}(undef, cx, cy, cz)
    @inbounds for i in eachindex(crop_skelly)
        crop_bone_bool[i] = crop_skelly[i] > 0
    end
    
    is_interior = falses(cx, cy, cz)
    @inbounds for k in 2:cz-1, j in 2:cy-1, i in 2:cx-1
        if crop_bone_bool[i,j,k] &&
           crop_bone_bool[i-1,j,k] && crop_bone_bool[i+1,j,k] &&
           crop_bone_bool[i,j-1,k] && crop_bone_bool[i,j+1,k] &&
           crop_bone_bool[i,j,k-1] && crop_bone_bool[i,j,k+1]
            is_interior[i,j,k] = true
        end
    end
    # Bone surface = bone voxels that have at least one non-bone neighbor
    # (boundary voxels at crop edges are always surface by definition)
    
    lx = Float32[I[1] for I in crop_lesion]
    ly = Float32[I[2] for I in crop_lesion]
    lz = Float32[I[3] for I in crop_lesion]
    
    sp1 = Float32(spacing[1])
    sp2 = Float32(spacing[2])
    sp3 = Float32(spacing[3])
    
    n_vox = length(crop_lesion)
    vox_vol = sp1 * sp2 * sp3
    lesion_vol_mm3 = n_vox * vox_vol
    R_L = max(4.0f0, Float32((3.0 * lesion_vol_mm3 / (4.0 * π))^(1/3)))
    
    max_surf_dist_mm2 = 14.0f0^2
    max_marr_dist_mm2 = (R_L + 8.0f0)^2
    
    surf_pts = CartesianIndex{3}[]
    marr_pts = CartesianIndex{3}[]
    
    base_x = offset == (1, 1, 1) ? x_min : offset[1]
    base_y = offset == (1, 1, 1) ? y_min : offset[2]
    base_z = offset == (1, 1, 1) ? z_min : offset[3]

    for b_idx in crop_bone_vox
        bx = Float32(b_idx[1])
        by = Float32(b_idx[2])
        bz = Float32(b_idx[3])
        
        min_d2 = Inf32
        @inbounds for i in 1:length(crop_lesion)
            dx = (bx - lx[i]) * sp1
            dy = (by - ly[i]) * sp2
            dz = (bz - lz[i]) * sp3
            d2 = dx*dx + dy*dy + dz*dz
            if d2 < min_d2
                min_d2 = d2
                if min_d2 <= 4.0f0
                    break
                end
            end
        end
        
        global_idx = CartesianIndex(base_x + b_idx[1] - 1, base_y + b_idx[2] - 1, base_z + b_idx[3] - 1)
        
        # Surface: only bone voxels on the outer shell (NOT interior) within distance
        if !is_interior[b_idx] && min_d2 <= max_surf_dist_mm2
            push!(surf_pts, global_idx)
        end
        
        # Marrow: interior bone voxels within distance, excluding the lesion itself
        if is_interior[b_idx] && min_d2 <= max_marr_dist_mm2 && crop_mask[b_idx] != target_id
            push!(marr_pts, global_idx)
        end
    end
    
    return (surf_pts, marr_pts)
end

"""
Retrieve bone subsegments from cache or compute on-the-fly using per-TP anatomy or global bone atlas / Skellytour.
Returns (surf_pts::Vector{CartesianIndex{3}}, marr_pts::Vector{CartesianIndex{3}})
"""
function _get_or_compute_bone_subseg(stateObject, target_id::Int, panel_tp::Int)
    if target_id <= 0 || !is_bone_lesion(panel_tp, target_id)
        return (CartesianIndex{3}[], CartesianIndex{3}[])
    end
    
    node_name = get_node_name_for_tp(panel_tp)
    
    # Check precomputed cache
    cached = if haskey(bone_subsegments_cache, (panel_tp, target_id))
        if DEBUG_VERBOSE[]; println("  [BONE] Cache HIT by (tp=$panel_tp, lid=$target_id)"); flush(stdout); end
        bone_subsegments_cache[(panel_tp, target_id)]
    elseif haskey(bone_subsegments_cache, (node_name, target_id))
        if DEBUG_VERBOSE[]; println("  [BONE] Cache HIT by (node=$node_name, lid=$target_id)"); flush(stdout); end
        bone_subsegments_cache[(node_name, target_id)]
    else
        if DEBUG_VERBOSE[]; println("  [BONE] Cache MISS for lid=$target_id tp=$panel_tp node=$node_name"); flush(stdout); end
        nothing
    end
    
    if cached !== nothing
        if cached === :computing
            return (CartesianIndex{3}[], CartesianIndex{3}[])
        end
        raw_surf, raw_marr = cached
        surf_res = raw_surf isa AbstractArray{<:CartesianIndex} ? raw_surf : findall(raw_surf .> 0)
        marr_res = raw_marr isa AbstractArray{<:CartesianIndex} ? raw_marr : findall(raw_marr .> 0)
        if DEBUG_VERBOSE[]; println("  [BONE] Result: $(length(surf_res)) surf, $(length(marr_res)) marr"); flush(stdout); end
        return (surf_res, marr_res)
    end
    
    # Fetch mask volume for this TP
    mask_vol = lock(_tp_cache_lock) do
        haskey(tp_data_cache, panel_tp) ? tp_data_cache[panel_tp].mask_i16 : nothing
    end
    if mask_vol === nothing
        if stateObject !== nothing && isdefined(stateObject, :onScrollData)
            for scr in stateObject.onScrollData.dataToScroll
                if scr.name == "Mask"
                    mask_vol = scr.dat isa PermutedDimsArray ? parent(scr.dat) : scr.dat
                    break
                end
            end
        end
    end
    
    if mask_vol === nothing
        bone_subsegments_cache[(panel_tp, target_id)] = (CartesianIndex{3}[], CartesianIndex{3}[])
        return (CartesianIndex{3}[], CartesianIndex{3}[])
    end

    # Crop to bounding box for transfer efficiency
    sz = size(mask_vol)
    lesion_vox = findall(mask_vol .== target_id)
    if isempty(lesion_vox)
        bone_subsegments_cache[(panel_tp, target_id)] = (CartesianIndex{3}[], CartesianIndex{3}[])
        return (CartesianIndex{3}[], CartesianIndex{3}[])
    end
    xs = [I[1] for I in lesion_vox]; ys = [I[2] for I in lesion_vox]; zs = [I[3] for I in lesion_vox]
    margin = 30
    x_min = max(1, minimum(xs) - margin); x_max = min(sz[1], maximum(xs) + margin)
    y_min = max(1, minimum(ys) - margin); y_max = min(sz[2], maximum(ys) + margin)
    z_min = max(1, minimum(zs) - margin); z_max = min(sz[3], maximum(zs) + margin)
    
    crop_mask = view(mask_vol, x_min:x_max, y_min:y_max, z_min:z_max)
    les_arr = convert(Array{UInt8,3}, crop_mask .== target_id)

    # Fast on-the-fly bone extraction: use per-TP anatomy first, fallback to global bone atlas
    anat_vol = lock(_tp_cache_lock) do
        haskey(tp_data_cache, panel_tp) ? (tp_data_cache[panel_tp].anat_i16 !== nothing ? tp_data_cache[panel_tp].anat_i16 : tp_data_cache[panel_tp].anatomy) : nothing
    end
    skelly_vol = global_bone_atlas[]

    bone_arr = if anat_vol !== nothing
        crop_anat = view(anat_vol, x_min:x_max, y_min:y_max, z_min:z_max)
        b_ids = bone_label_ids[]
        b_arr = convert(Array{UInt8,3}, in.(crop_anat, Ref(b_ids)))
        if count(b_arr .> 0) > 0
            b_arr
        elseif skelly_vol !== nothing
            crop_skelly = view(skelly_vol, x_min:x_max, y_min:y_max, z_min:z_max)
            convert(Array{UInt8,3}, crop_skelly .> 0)
        else
            b_arr
        end
    elseif skelly_vol !== nothing
        crop_skelly = view(skelly_vol, x_min:x_max, y_min:y_max, z_min:z_max)
        convert(Array{UInt8,3}, crop_skelly .> 0)
    else
        zeros(UInt8, size(crop_mask))
    end

    if count(bone_arr .> 0) == 0
        bone_subsegments_cache[(panel_tp, target_id)] = (CartesianIndex{3}[], CartesianIndex{3}[])
        return (CartesianIndex{3}[], CartesianIndex{3}[])
    end

    # Get spacing from stateObject or use default
    sp = try
        sv = stateObject.spacingsValue
        isa(sv, Tuple) ? sv : sv[1]
    catch
        (1.0, 1.0, 2.0)
    end

    # Mark as computing (sentinel prevents re-dispatch)
    bone_subsegments_cache[(panel_tp, target_id)] = :computing
    if !isempty(node_name)
        bone_subsegments_cache[(node_name, target_id)] = :computing
    end
    
    # Async: spawn background task for the remote call so consumer is NOT blocked
    let les_arr=les_arr, bone_arr=bone_arr, sp=sp,
        x_min=x_min, y_min=y_min, z_min=z_min,
        panel_tp=panel_tp, target_id=target_id, node_name=node_name,
        crop_mask=crop_mask
        Threads.@spawn begin
            try
                if PERF_LOG[]; println("  [BONE-ASYNC] Starting remote bone subseg for lid=$target_id tp=$panel_tp"); flush(stdout); end
                surf_crop, marr_crop = Main.MedEye3d.InferenceClient.run_bone_subsegmentation_remote(les_arr, bone_arr, sp)
                
                s_pts = CartesianIndex{3}[]
                m_pts = CartesianIndex{3}[]
                if surf_crop !== nothing && marr_crop !== nothing
                    for I in findall(surf_crop)
                        push!(s_pts, CartesianIndex(I[1] + x_min - 1, I[2] + y_min - 1, I[3] + z_min - 1))
                    end
                    for I in findall(marr_crop)
                        push!(m_pts, CartesianIndex(I[1] + x_min - 1, I[2] + y_min - 1, I[3] + z_min - 1))
                    end
                end
                
                if PERF_LOG[]; println("  [BONE-ASYNC] Remote done: $(length(s_pts)) surf, $(length(m_pts)) marrow"); flush(stdout); end
                
                # Feed result back to consumer via existing BoneSubsegResultEvent
                ch = main_event_channel[]
                if ch !== nothing
                    put!(ch, BoneSubsegResultEvent(panel_tp, target_id, s_pts, m_pts))
                end
            catch e
                if PERF_LOG[]; println("  [BONE-ASYNC] Remote failed: $e — trying fast fallback"); flush(stdout); end
                try
                    res = compute_bone_subsegments_fast(crop_mask, bone_arr, target_id; spacing=sp, offset=(x_min, y_min, z_min))
                    ch = main_event_channel[]
                    if ch !== nothing
                        put!(ch, BoneSubsegResultEvent(panel_tp, target_id, res[1], res[2]))
                    end
                catch e2
                    if PERF_LOG[]; println("  [BONE-ASYNC] Fast fallback also failed: $e2"); flush(stdout); end
                    bone_subsegments_cache[(panel_tp, target_id)] = (CartesianIndex{3}[], CartesianIndex{3}[])
                    if !isempty(node_name)
                        bone_subsegments_cache[(node_name, target_id)] = (CartesianIndex{3}[], CartesianIndex{3}[])
                    end
                end
            end
        end
    end
    
    # Return empty immediately — overlay will be populated when BoneSubsegResultEvent arrives
    return (CartesianIndex{3}[], CartesianIndex{3}[])
end

function reactToSyncLesion(data::SyncLesionEvent, stateObjects::Vector{StateDataFields})
    if PERF_LOG[]; println("[SYNC-LESION] START lid=$(data.lesion_id)"); flush(stdout); end
    t_total = time_ns()
    changed = false
    if data.lesion_id > 0
        current_active_lesion_id[] = data.lesion_id
    end

    # 1. Update OpenGL visibility constants for masks
    panel5_lesion_id = 0
    panel5_all_ids = Int[]
    if compare_mode[] && length(stateObjects) >= 5 && data.lesion_id > 0
        try
            left_node = get_node_name_for_tp(current_tp_index[])
            right_node = get_node_name_for_tp(compare_right_tp[])
            match_mod = _get_la()
            if match_mod !== nothing
                matched_ids = match_mod.find_cross_tp_lesion(left_node, data.lesion_id, right_node)
                if !isempty(matched_ids)
                    panel5_all_ids = matched_ids
                    panel5_lesion_id = matched_ids[1]
                end
            end
        catch e
            @debug "WARNING: Error finding cross-TP lesion: $e"
        end
    end

    for (idx, stateObject) in enumerate(stateObjects)
        is_mri_main_panel = mri_main_multimodal_mode[] && idx in (1, 2, 3, 4)
        is_mri_cmp_panel = mri_compare_mode[] && idx in (6, 7, 8, 9)
        is_mri_panel = is_mri_main_panel || is_mri_cmp_panel
        is_right = (compare_mode[] && idx in (5, 6, 7, 8, 9)) || is_mri_cmp_panel
        panel_tp = if is_mri_panel
            stateObject.onScrollData.currentTpIndex >= 0 ? stateObject.onScrollData.currentTpIndex : current_tp_index[]
        elseif is_right
            compare_right_tp[]
        else
            current_tp_index[]
        end
        panel_all_ids = if is_mri_panel && data.lesion_id > 0 && panel_tp != current_tp_index[]
            try
                left_node = get_node_name_for_tp(current_tp_index[])
                p_node = get_node_name_for_tp(panel_tp)
                match_mod = _get_la()
                if match_mod !== nothing && !isempty(match_mod.get_match_groups())
                    match_mod.find_cross_tp_lesion(left_node, data.lesion_id, p_node)
                else
                    Int[data.lesion_id]
                end
            catch
                Int[]
            end
        elseif is_mri_panel && panel_tp == current_tp_index[]
            data.lesion_id > 0 ? Int[data.lesion_id] : Int[]
        else
            panel5_all_ids
        end
        panel_matched_lid = isempty(panel_all_ids) ? 0 : panel_all_ids[1]
        target_id = lymph_node_validation_mode[] ? data.lesion_id : ((is_right || is_mri_main_panel) ? panel_matched_lid : data.lesion_id)
        for textSpec in stateObject.mainForDisplayObjects.listOfTextSpecifications
            if lymph_node_validation_mode[]
                if textSpec.name == "Anatomy"
                    T_mm = eltype(textSpec.minAndMaxValue)
                    textSpec.allowedIDs = Float32[]
                    textSpec.colorMask = RGBA(0.0f0, 0.0f0, 0.0f0, 1.0f0)
                    if is_single_lesion_mode[] && target_id > 0
                        textSpec.minAndMaxValue = T_mm.([target_id, target_id])
                    else
                        ln_ids = get_lymph_node_label_ids(panel_tp)
                        min_ln = isempty(ln_ids) ? 1 : minimum(ln_ids)
                        max_ln = isempty(ln_ids) ? 63 : maximum(ln_ids)
                        textSpec.minAndMaxValue = T_mm.([min_ln, max_ln])
                    end
                    textSpec.isVisible = true
                    textSpec.isEditable = true
                    if textSpec.maskContribution <= 0.05f0
                        textSpec.maskContribution = 0.5f0
                    end
                    if stateObject.mainForDisplayObjects.vulkanPipelineState !== nothing
                        stateObject.mainForDisplayObjects.vulkanPipelineState.ubo_dirty = true
                    end
                elseif textSpec.name == "Mask" || textSpec.name == "segmentation" || textSpec.name == "Bone_Overlay"
                    textSpec.isVisible = false
                    if stateObject.mainForDisplayObjects.vulkanPipelineState !== nothing
                        stateObject.mainForDisplayObjects.vulkanPipelineState.ubo_dirty = true
                    end
                end
            elseif textSpec.name == "Mask" || textSpec.name == "segmentation" || (textSpec.isMultiDiscreteMask && textSpec.name != "Anatomy" && textSpec.name != "Bone_Overlay")
                T_mm = eltype(textSpec.minAndMaxValue)
                is_in_compare = compare_mode[] || mri_compare_mode[]
                if is_right && is_in_compare
                    # RIGHT panels in compare mode: ALWAYS show ALL lesions with
                    # differential opacity — linked lesions get lower alpha,
                    # unlinked lesions get higher alpha for visual distinction.
                    textSpec.minAndMaxValue = T_mm.([1, 10000])
                    textSpec.allowedIDs = Float32.(panel_all_ids)
                    textSpec.colorMask = RGBA(mapping_alpha_linked[], mapping_alpha_unlinked[], 1.0f0, 1.0f0)
                elseif is_right
                    # Right panel but NOT in compare mode (e.g. quad view)
                    textSpec.colorMask = RGBA(0.0f0, 0.0f0, 0.0f0, 1.0f0)
                    textSpec.minAndMaxValue = T_mm.([1, 10000])
                    textSpec.allowedIDs = Float32[]
                elseif is_in_compare
                    # LEFT panels in compare mode: show ONLY the active lesion
                    textSpec.colorMask = RGBA(0.0f0, 0.0f0, 0.0f0, 1.0f0)
                    if target_id > 0
                        textSpec.minAndMaxValue = T_mm.([target_id, target_id])
                        textSpec.allowedIDs = Float32[Float32(target_id)]
                    else
                        textSpec.minAndMaxValue = T_mm.([0, 0])
                        textSpec.allowedIDs = Float32[-1.0f0]
                    end
                else
                    # Normal (non-compare) mode
                    textSpec.colorMask = RGBA(0.0f0, 0.0f0, 0.0f0, 1.0f0)
                    if is_single_lesion_mode[]
                        if target_id > 0
                            textSpec.minAndMaxValue = T_mm.([target_id, target_id])
                            textSpec.allowedIDs = Float32[Float32(target_id)]
                        else
                            textSpec.minAndMaxValue = T_mm.([0, 0])
                            textSpec.allowedIDs = Float32[-1.0f0]
                        end
                    else
                        textSpec.minAndMaxValue = T_mm.([1, 10000])
                        textSpec.allowedIDs = Float32[]
                    end
                end
                textSpec.isVisible = _lesion_active[]
                if textSpec.maskContribution <= 0.05f0
                    textSpec.maskContribution = 0.5f0
                end
                if stateObject.mainForDisplayObjects.vulkanPipelineState !== nothing
                    stateObject.mainForDisplayObjects.vulkanPipelineState.ubo_dirty = true
                end
            elseif textSpec.name == "manualModif"
                textSpec.minAndMaxValue = Float32.([0.0, 10000.0])
                textSpec.allowedIDs = Float32[]
                textSpec.isVisible = _lesion_active[]
                if stateObject.mainForDisplayObjects.vulkanPipelineState !== nothing
                    stateObject.mainForDisplayObjects.vulkanPipelineState.ubo_dirty = true
                end
            elseif textSpec.name == "Anatomy"
                T_mm = eltype(textSpec.minAndMaxValue)
                textSpec.minAndMaxValue = T_mm.([1, ANATOMY_MAX_LABEL_ID])
                textSpec.allowedIDs = Float32[]
                textSpec.isVisible = _anatomy_active[]
                if textSpec.maskContribution <= 0.05f0
                    textSpec.maskContribution = 0.35f0
                end
                if stateObject.mainForDisplayObjects.vulkanPipelineState !== nothing
                    stateObject.mainForDisplayObjects.vulkanPipelineState.ubo_dirty = true
                end
            end
        end
    end
    _t_vis = round((time_ns()-t_total)/1e6, digits=1)

    if PERF_LOG[]; println("[SYNC-LESION] Visibility updated, bone subseg..."); flush(stdout); end
    # 1b. Update bone subseg 3D arrays for visible panels only
    has_any_bone_data = false
    if data.lesion_id > 0 && !lymph_node_validation_mode[]
        for (panel_idx, stateObject) in enumerate(stateObjects)
            # Skip hidden panels (Fix ❸: avoid bone overlay work for invisible panels)
            if stateObject.calcDimsStruct.mainQuadVertSize <= 0 || all(iszero, stateObject.calcDimsStruct.mainImageQuadVert)
                continue
            end
            is_mri_main_p = mri_main_multimodal_mode[] && panel_idx in (1, 2, 3, 4)
            is_mri_cmp_p = mri_compare_mode[] && panel_idx in (6, 7, 8, 9)
            is_mri_p = is_mri_main_p || is_mri_cmp_p
            is_right_tp = (compare_mode[] && panel_idx in (5, 6, 7, 8, 9)) || is_mri_cmp_p
            panel_tp = if is_mri_p
                stateObject.onScrollData.currentTpIndex >= 0 ? stateObject.onScrollData.currentTpIndex : current_tp_index[]
            elseif is_right_tp
                compare_right_tp[]
            else
                current_tp_index[]
            end
            panel_lid = if is_mri_p && data.lesion_id > 0 && panel_tp != current_tp_index[]
                try
                    left_node = get_node_name_for_tp(current_tp_index[])
                    p_node = get_node_name_for_tp(panel_tp)
                    match_mod = _get_la()
                    m_ids = match_mod !== nothing ? match_mod.find_cross_tp_lesion(left_node, data.lesion_id, p_node) : Int[]
                    isempty(m_ids) ? 0 : m_ids[1]
                catch
                    0
                end
            elseif is_mri_p
                data.lesion_id
            elseif is_right_tp
                panel5_lesion_id
            else
                data.lesion_id
            end

            panel_has_bone = false
            surf_indices = CartesianIndex{3}[]
            marr_indices = CartesianIndex{3}[]

            if panel_lid > 0 && is_bone_lesion(panel_tp, panel_lid)
                panel_surf_pts, panel_marr_pts = try
                    _get_or_compute_bone_subseg(stateObject, panel_lid, panel_tp)
                catch e
                    (CartesianIndex{3}[], CartesianIndex{3}[])
                end
                panel_idx_mapped = is_mri_p ? 1 : (panel_idx > 5 ? panel_idx - 5 : panel_idx)
                surf_indices = if panel_idx_mapped == 3  # Sagittal (Y, Z, X)
                    [CartesianIndex(I[2], I[3], I[1]) for I in panel_surf_pts]
                elseif panel_idx_mapped == 4  # Coronal (X, Z, Y)
                    [CartesianIndex(I[1], I[3], I[2]) for I in panel_surf_pts]
                else  # Axial (panels 1, 2, 5, 6, 7)
                    panel_surf_pts
                end
                marr_indices = if panel_idx_mapped == 3
                    [CartesianIndex(I[2], I[3], I[1]) for I in panel_marr_pts]
                elseif panel_idx_mapped == 4
                    [CartesianIndex(I[1], I[3], I[2]) for I in panel_marr_pts]
                else
                    panel_marr_pts
                end

                if !isempty(surf_indices) || !isempty(marr_indices)
                    panel_has_bone = true
                    has_any_bone_data = true
                end
            end

            for scrDat in stateObject.onScrollData.dataToScroll
                if scrDat.name == "Bone_Overlay"
                    # Clear previous overlay (with bounds filtering)
                    if haskey(last_bone_overlay_indices, panel_idx) && !isempty(last_bone_overlay_indices[panel_idx])
                        valid_old = filter(idx -> checkbounds(Bool, scrDat.dat, idx), last_bone_overlay_indices[panel_idx])
                        if !isempty(valid_old)
                            scrDat.dat[valid_old] .= Int8(0)
                        end
                    end
                    # Write combined mask: surface=1, marrow=2, both=3
                    all_indices = CartesianIndex{3}[]
                    if !isempty(surf_indices) && _bone_surf_active[]
                        valid_surf = filter(idx -> checkbounds(Bool, scrDat.dat, idx), surf_indices)
                        if !isempty(valid_surf)
                            scrDat.dat[valid_surf] .= Int8(1)
                        end
                        append!(all_indices, valid_surf)
                    end
                    if !isempty(marr_indices) && _bone_marr_active[]
                        # For overlapping voxels, add (1+2=3), for marrow-only set to 2
                        for idx in marr_indices
                            if checkbounds(Bool, scrDat.dat, idx)
                                old_val = scrDat.dat[idx]
                                scrDat.dat[idx] = old_val == Int8(1) ? Int8(3) : Int8(2)
                            end
                        end
                        append!(all_indices, filter(idx -> checkbounds(Bool, scrDat.dat, idx), marr_indices))
                    end
                    last_bone_overlay_indices[panel_idx] = unique(all_indices)
                end
            end

            # Ensure bone overlay texture is visible in shader only when bone data exists for this panel
            for textSpec in stateObject.mainForDisplayObjects.listOfTextSpecifications
                if textSpec.name == "Bone_Overlay"
                    textSpec.isVisible = panel_has_bone && (_bone_surf_active[] || _bone_marr_active[])
                end
            end
        end
    end

    if PERF_LOG[]; println("[SYNC-LESION] Bone subseg dispatched, centroid..."); flush(stdout); end
    _t_bone = round((time_ns()-t_total)/1e6, digits=1)
    # 2. Get canonical center (verified against current TP volume so stale/empty centroids are never used)
    panel_tp_cur = current_tp_index[]
    active_centroids_cache = lymph_node_validation_mode[] ? ln_centroids_cache : lesion_centroids_cache
    target_tex_names = lymph_node_validation_mode[] ? ("Anatomy",) : ("Mask", "segmentation", "manualModif", "mask")
    vol_search_cur = lock(_tp_cache_lock) do
        if haskey(tp_data_cache, panel_tp_cur)
            tp_ent = tp_data_cache[panel_tp_cur]
            lymph_node_validation_mode[] ? (tp_ent.anat_i16 !== nothing ? tp_ent.anat_i16 : tp_ent.anatomy) : (tp_ent.mask_i16 !== nothing ? tp_ent.mask_i16 : tp_ent.mask)
        else
            nothing
        end
    end
    canonical_center = if data.jump_to_center && data.lesion_id > 0
        cc = if haskey(active_centroids_cache, (panel_tp_cur, data.lesion_id))
            active_centroids_cache[(panel_tp_cur, data.lesion_id)]
        elseif haskey(active_centroids_cache, (get_node_name_for_tp(panel_tp_cur), data.lesion_id))
            active_centroids_cache[(get_node_name_for_tp(panel_tp_cur), data.lesion_id)]
        elseif haskey(active_centroids_cache, (0, data.lesion_id))
            active_centroids_cache[(0, data.lesion_id)]
        elseif haskey(active_centroids_cache, data.lesion_id)
            active_centroids_cache[data.lesion_id]
        else
            nothing
        end

        if cc === nothing
            # 1. Check active lesion database / LMW cache (O(1) in-memory lookup)
            try
                _LMW = parentmodule(@__MODULE__).LesionMetadataWindow
                db = _LMW.get_active_lesion_db()
                if !isempty(db)
                    st = _LMW.get_lesion_state(db, string(data.lesion_id))
                    for ck in ("_Centroid", "Centroid")
                        if haskey(st, ck)
                            c_raw = st[ck]
                            if (c_raw isa AbstractVector || c_raw isa Tuple) && length(c_raw) >= 3
                                cc = [round(Int, c_raw[1]), round(Int, c_raw[2]), round(Int, c_raw[3])]
                                break
                            end
                        end
                    end
                end
            catch; end
        end

        if vol_search_cur !== nothing && !(vol_search_cur isa PermutedDimsArray)
            sx_v, sy_v, sz_v = size(vol_search_cur)
            target_v = round(eltype(vol_search_cur), data.lesion_id)
            need_recompute = if cc === nothing
                true
            else
                cx_v = clamp(cc[1], 1, sx_v)
                cy_v = clamp(cc[2], 1, sy_v)
                cz_v = clamp(cc[3], 1, sz_v)
                v_at_cc = @inbounds vol_search_cur[cx_v, cy_v, cz_v]
                !(v_at_cc == target_v || abs(Float32(v_at_cc) - Float32(data.lesion_id)) < 0.1f0)
            end
            if need_recompute
                cc_true = find_lesion_center(vol_search_cur, Float32(data.lesion_id))
                lock(_centroids_lock) do
                    if cc_true !== nothing
                        active_centroids_cache[(panel_tp_cur, data.lesion_id)] = cc_true
                        node_nm = get_node_name_for_tp(panel_tp_cur)
                        !isempty(node_nm) && (active_centroids_cache[(node_nm, data.lesion_id)] = cc_true)
                        active_centroids_cache[data.lesion_id] = cc_true
                    else
                        delete!(active_centroids_cache, (panel_tp_cur, data.lesion_id))
                        node_nm = get_node_name_for_tp(panel_tp_cur)
                        !isempty(node_nm) && delete!(active_centroids_cache, (node_nm, data.lesion_id))
                        delete!(active_centroids_cache, data.lesion_id)
                    end
                end
                cc = cc_true
            else
                lock(_centroids_lock) do
                    active_centroids_cache[(panel_tp_cur, data.lesion_id)] = cc
                    active_centroids_cache[data.lesion_id] = cc
                end
            end
        elseif cc === nothing && panel_tp_cur != 0 && haskey(tp_data_cache, 0)
            tp_ent0 = tp_data_cache[0]
            vol_search0 = lymph_node_validation_mode[] ? (tp_ent0.anat_i16 !== nothing ? tp_ent0.anat_i16 : tp_ent0.anatomy) : (tp_ent0.mask_i16 !== nothing ? tp_ent0.mask_i16 : tp_ent0.mask)
            if vol_search0 !== nothing && !(vol_search0 isa PermutedDimsArray)
                cc = find_lesion_center(vol_search0, Float32(data.lesion_id))
                if cc !== nothing
                    lock(_centroids_lock) do
                        active_centroids_cache[(panel_tp_cur, data.lesion_id)] = cc
                        active_centroids_cache[data.lesion_id] = cc
                    end
                end
            end
        end
        cc
    else
        nothing
    end

    # 3. Emulate Right Click behavior to jump panels exactly as right click does
    if data.jump_to_center && canonical_center !== nothing
        origX, origY, origZ = canonical_center[1], canonical_center[2], canonical_center[3]
        current_viewer_position[] = (origX, origY, origZ)

        is_mri_main_multimodal = mri_main_multimodal_mode[]
        for i in 1:length(stateObjects)
            if is_mri_main_multimodal && i in 1:4
                stateObjects[i].lastRecordedMousePosition = CartesianIndex(origX, origY, origZ)
            elseif mri_compare_mode[] && i in (6, 7, 8, 9)
                stateObjects[i].lastRecordedMousePosition = CartesianIndex(origX, origY, origZ)
            elseif i in (1, 2, 5, 6, 7)  # Axial panels (main + M2)
                stateObjects[i].lastRecordedMousePosition = CartesianIndex(origX, origY, origZ)
            elseif i in (3, 8)  # Sagittal panels (main + M2)
                stateObjects[i].lastRecordedMousePosition = CartesianIndex(origY, origZ, origX)
            elseif i in (4, 9)  # Coronal panels (main + M2)
                stateObjects[i].lastRecordedMousePosition = CartesianIndex(origX, origZ, origY)
            end
        end

        targets = if is_mri_main_multimodal
            dim_mri = mri_compare_plane[] > 0 ? mri_compare_plane[] : 3
            sl_mri = dim_mri == 1 ? origX : (dim_mri == 2 ? origY : origZ)
            [(1, sl_mri), (2, sl_mri), (3, sl_mri), (4, sl_mri)]
        else
            [(1, origZ), (2, origZ), (3, origX), (4, origY)]
        end
        if length(stateObjects) >= 5
            push!(targets, (5, origZ))
        end
        # M2 Quad View panels mirror main window layout (or follow active mri_compare_plane in MRI Comparison mode)
        if length(stateObjects) >= 9
            if mri_compare_mode[]
                for p_mri in 6:9
                    dim_mri = stateObjects[p_mri].onScrollData.dimensionToScroll
                    sl_mri = dim_mri == 1 ? origX : (dim_mri == 2 ? origY : origZ)
                    push!(targets, (p_mri, sl_mri))
                end
            else
                push!(targets, (6, origZ))  # M2 Axial (like panel 1)
                push!(targets, (7, origZ))  # M2 PET (like panel 2)
                push!(targets, (8, origX))  # M2 Sagittal (like panel 3)
                push!(targets, (9, origY))  # M2 Coronal (like panel 4)
            end
        end

        target_panel_set = Set{Int}()
        for (p_idx, targetSlice) in targets
            if p_idx <= length(stateObjects)
                push!(target_panel_set, p_idx)
                otherState = stateObjects[p_idx]
                # Skip hidden panels (Fix ❸: no work for invisible panels)
                if otherState.calcDimsStruct.mainQuadVertSize <= 0 || all(iszero, otherState.calcDimsStruct.mainImageQuadVert)
                    continue
                end
                lastSlice = max(1, otherState.onScrollData.slicesNumber)
                newSlice = clamp(targetSlice, 1, lastSlice)
                
                # Create slice dat (forces evaluation — selectdim returns a view, zero-copy)
                singleSlDat = otherState.onScrollData.dataToScroll |>
                    (scrDat) -> map(threeDimDat -> threeToTwoDimm(threeDimDat.type, Int64(newSlice), otherState.onScrollData.dimensionToScroll, threeDimDat), scrDat) |>
                    (twoDimList) -> SingleSliceDat(listOfDataAndImageNames=twoDimList, sliceNumber=newSlice, textToDisp=getTextForCurrentSlice(otherState.onScrollData, Int32(newSlice)))
                
                # Fix ❹: Removed dead TextureManag.updateTexture calls (no-op in Vulkan backend).
                # Actual GPU upload happens in consumer loop when isSliceChanged is set.
                
                otherState.currentlyDispDat = singleSlDat
                otherState.currentDisplayedSlice = newSlice
                otherState.isSliceChanged = true
            end
        end
        # Also ensure any other visible panels (not in targets) re-slice at their current slice
        for p_idx in 1:length(stateObjects)
            if !(p_idx in target_panel_set)
                otherState = stateObjects[p_idx]
                if otherState.calcDimsStruct.mainQuadVertSize > 0 && !all(iszero, otherState.calcDimsStruct.mainImageQuadVert)
                    curSlice = clamp(otherState.currentDisplayedSlice, 1, max(1, otherState.onScrollData.slicesNumber))
                    otherState.currentlyDispDat = otherState.onScrollData.dataToScroll |>
                        (scrDat) -> map(threeDimDat -> threeToTwoDimm(threeDimDat.type, Int64(curSlice), otherState.onScrollData.dimensionToScroll, threeDimDat), scrDat) |>
                        (twoDimList) -> SingleSliceDat(listOfDataAndImageNames=twoDimList, sliceNumber=curSlice, textToDisp=getTextForCurrentSlice(otherState.onScrollData, Int32(curSlice)))
                    otherState.isSliceChanged = true
                end
            end
        end
        changed = true
    else
        # If jump_to_center is false or canonical_center is not found,
        # STILL force slice evaluation & isSliceChanged for ALL visible panels
        # so updated bone overlay and mask visibility flags render immediately!
        for p_idx in 1:length(stateObjects)
            otherState = stateObjects[p_idx]
            if otherState.calcDimsStruct.mainQuadVertSize > 0 && !all(iszero, otherState.calcDimsStruct.mainImageQuadVert)
                curSlice = clamp(otherState.currentDisplayedSlice, 1, max(1, otherState.onScrollData.slicesNumber))
                otherState.currentlyDispDat = otherState.onScrollData.dataToScroll |>
                    (scrDat) -> map(threeDimDat -> threeToTwoDimm(threeDimDat.type, Int64(curSlice), otherState.onScrollData.dimensionToScroll, threeDimDat), scrDat) |>
                    (twoDimList) -> SingleSliceDat(listOfDataAndImageNames=twoDimList, sliceNumber=curSlice, textToDisp=getTextForCurrentSlice(otherState.onScrollData, Int32(curSlice)))
                otherState.isSliceChanged = true
                changed = true
            end
        end
    end

    t_total_ms = (time_ns() - t_total) / 1e6
    println("[SYNC-LESION] lid=$(data.lesion_id) vis=$(_t_vis)ms bone=$(_t_bone)ms TOTAL=$(round(t_total_ms, digits=1))ms"); flush(stdout)
    return changed
end

# TP navigation state: compact cache holding only base axial volumes
const _bone_atlas_has_data = Ref{Union{Nothing, Bool}}(nothing)
"""Compact cache entry storing only base (axial) volumes at minimal precision."""
mutable struct TpCacheEntry
    ct::Array{Float32,3}
    pet::Array{Float32,3}
    mask::Union{Array{Int8,3}, Array{Int16,3}}
    bone_mask::Array{Int8,3}      # Combined bone overlay: surface=1, marrow=2, both=3
    anatomy::Union{Nothing, Array{UInt16,3}}  # max_anatomy atlas per-TP (UInt16, 163MB)
    mask_i16::Array{Int16,3}                  # pre-converted Int16 mask for R16_SINT texture
    anat_i16::Union{Nothing, Array{Int16,3}}  # pre-converted Int16 anatomy for R16_SINT texture
end

const tp_data_cache = Dict{Int, TpCacheEntry}()
const _tp_cache_lock = ReentrantLock()   # Protects tp_data_cache Dict operations (short-lived)
const _hdf5_io_lock = ReentrantLock()    # Serializes ALL HDF5 file access (libhdf5 is NOT thread-safe)
const bone_subsegments_cache = Dict{Any, Any}()
const lesion_centroids_cache = Dict{Any, Vector{Int}}()
const ln_centroids_cache = Dict{Any, Vector{Int}}()
const lymph_node_validation_mode = Ref{Bool}(false)
const ANATOMY_MAX_LABEL_ID = 10000
const _centroids_lock = ReentrantLock()
const last_bone_overlay_indices = Dict{Int, Vector{CartesianIndex{3}}}()
export lymph_node_validation_mode, ln_centroids_cache
function reactToBoneSubsegResult(data::BoneSubsegResultEvent, stateObjects::Vector{StateDataFields})
    println("[BONE-RESULT] Received: lid=$(data.target_id) tp=$(data.panel_tp) surf=$(length(data.pts_surf)) marr=$(length(data.pts_marr))"); flush(stdout)
    bone_subsegments_cache[(data.panel_tp, data.target_id)] = (data.pts_surf, data.pts_marr)
    node_name = get_node_name_for_tp(data.panel_tp)
    if !isempty(node_name)
        bone_subsegments_cache[(node_name, data.target_id)] = (data.pts_surf, data.pts_marr)
    end
    mark_bone_subseg_dirty!(data.panel_tp, data.target_id)
    
    # Re-render if this lesion is still the active one
    if current_active_lesion_id[] == data.target_id && data.target_id > 0
        reactToSyncLesion(SyncLesionEvent(data.target_id, false), stateObjects)
        # Force a re-render now that the data is ready!
        for state in stateObjects
            state.isSliceChanged = true
        end
    end
end

"""Clamp lesion_id to the range of segments available on the given TP.
Falls back to 1 if the current ID doesn't exist on the target TP."""
function _clamp_lid_for_tp(lid::Int, tp::Int)::Int
    if lid <= 0; return 1; end
    # Check tp_segment_names (populated from scene_hierarchy / segment_names.json)
    if haskey(tp_segment_names, tp)
        seg_ids = collect(keys(tp_segment_names[tp]))
        if !isempty(seg_ids) && !(lid in seg_ids)
            return minimum(seg_ids)
        end
    end
    # Fallback: check mask data cache for max segment ID
    max_id = lock(_tp_cache_lock) do
        haskey(tp_data_cache, tp) ? Int(maximum(tp_data_cache[tp].mask)) : 0
    end
    if max_id > 0 && lid > max_id
        return 1
    end
    return lid
end

"""Sync MRI modalities using unified lesion and anatomy rules."""
function _force_mri_show_all!(stateObjects::Vector{StateDataFields})
    lid = current_active_lesion_id[] > 0 ? current_active_lesion_id[] : 1
    reactToSyncLesion(SyncLesionEvent(lid, is_single_lesion_mode[]), stateObjects)
end

"""Check if timepoint modality has PET/SPECT data (not MRI-only)."""
function _has_nuclear_modality(tp::Int)::Bool
    panel_mod = uppercase(get(tp_modalities, tp, "PET"))
    return !(panel_mod in ("T2", "MRI", "MR", "T1", "ADC", "DWI", "DCE", "DYNAMIC"))
end

"""Clamp mask minAndMaxValue on MRI TPs to hide gland (label 4+).
On MRI, mask is always clamped to [1,3] — anatomy toggle controls the separate Anatomy texture.
Safe to call on any modality — no-ops on non-MRI TPs."""
function _mri_clamp_mask_range!(stateObjects::Vector{StateDataFields})
    # No-op: clamping max to 3 hides lesions > 3 on MRI.
end

"""Update quad layout: hide Panel 2 (PET-only) when modality is MRI (unless in MRI Multimodal mode)."""
function _update_quad_layout_for_modality!(stateObjects::Vector{StateDataFields}, tp::Int)
    if mri_main_multimodal_mode[]
        updateQuadVertices!(stateObjects[2], :TopRight)
        return
    end
    if _has_nuclear_modality(tp)
        updateQuadVertices!(stateObjects[2], :TopRight)
    else
        updateQuadVertices!(stateObjects[2], :Hidden)
        @debug "[LAYOUT] Panel 2 (PET-only) hidden — MRI modality for TP $tp"
    end
end

const tp_loader_ref = Ref{Any}(nothing)
const io_channel = Ref{Any}(nothing)
const main_event_channel = Ref{Any}(nothing)
export register_tp_loader!, register_main_channel!, get_or_load_tp_data, last_bone_overlay_indices
export TpCacheEntry, invalidate_suv_for_lesion, invalidate_and_recompute_lesion_metrics_async!

# ── HDF5 Mask & Bone Subsegmentation Auto-Save & Persistence ──────────────────
const dirty_mask_tps = Set{Int}()
const dirty_anatomy_tps = Set{Int}()
const dirty_bone_subsegs = Set{Tuple{Int, Int}}()
const _mask_save_lock = ReentrantLock()
const h5_save_path_ref = Ref{String}("")
const studies_ref = Ref{Vector}([])
export dirty_bone_subsegs, mark_bone_subseg_dirty!, save_bone_subseg_to_h5, flush_all_dirty_bone_subsegs!
export dirty_anatomy_tps, mark_tp_anatomy_dirty!, save_tp_anatomy_to_h5, flush_all_dirty_anatomy!

function register_h5_mask_saver!(h5_path::String, studies_list::Vector)
    h5_save_path_ref[] = h5_path
    studies_ref[] = studies_list
    println("  [AUTOSAVE-MASK] Registered HDF5 mask persistence: $h5_path ($(length(studies_list)) studies)"); flush(stdout)
    _ensure_mask_autosave_task!()
    # Load measurements now that HDF5 path is available
    try
        if _main_obj_ref[] !== nothing
            println("  [MEAS-INIT] Deferred load: tp=$(current_tp_index[]), h5=$h5_path"); flush(stdout)
            load_measurements_from_h5!(current_tp_index[], _main_obj_ref[])
        else
            # _main_obj_ref not yet set — schedule a deferred load
            @async begin
                for _wait_i in 1:50  # Wait up to 5 seconds
                    sleep(0.1)
                    if _main_obj_ref[] !== nothing
                        println("  [MEAS-INIT] Deferred load (async, after $(_wait_i*100)ms): tp=$(current_tp_index[])"); flush(stdout)
                        load_measurements_from_h5!(current_tp_index[], _main_obj_ref[])
                        break
                    end
                end
            end
        end
    catch e
        println("  [MEAS-INIT] Deferred load error: $e"); flush(stdout)
    end
end

const _last_paint_event_time = Ref{Float64}(0.0)

function mark_tp_mask_dirty!(tp_idx::Int)
    _last_paint_event_time[] = time()
    (tp_idx in dirty_mask_tps) && return
    lock(_mask_save_lock) do
        push!(dirty_mask_tps, tp_idx)
    end
    try
        LMW = _get_lmw()
        if LMW !== nothing && isdefined(LMW, :_cached_lesion_ids)
            delete!(LMW._cached_lesion_ids, tp_idx)
        end
    catch; end
end

function mark_tp_anatomy_dirty!(tp_idx::Int)
    (tp_idx < 0) && return
    _last_paint_event_time[] = time()
    _ensure_mask_autosave_task!()
    lock(_mask_save_lock) do
        push!(dirty_anatomy_tps, tp_idx)
    end
    try
        LMW = _get_lmw()
        if LMW !== nothing && isdefined(LMW, :_cached_lesion_ids)
            delete!(LMW._cached_lesion_ids, tp_idx)
        end
    catch; end
end

function save_tp_anatomy_to_h5(tp_i::Int)::Bool
    h5_path = h5_save_path_ref[]
    if isempty(h5_path) || !isfile(h5_path)
        h5_path = h5_path_ref[]
    end
    studies_list = studies_ref[]
    if isempty(h5_path) || !isfile(h5_path) || isempty(studies_list)
        return false
    end
    if tp_i < 0 || tp_i >= length(studies_list)
        return false
    end
    entry = lock(_tp_cache_lock) do
        haskey(tp_data_cache, tp_i) ? tp_data_cache[tp_i] : nothing
    end
    entry === nothing && return false
    anat_vol = entry.anat_i16 !== nothing ? entry.anat_i16 : entry.anatomy
    anat_vol === nothing && return false

    study = studies_list[tp_i + 1]
    tfm_fname = study[8]
    group = tfm_fname == "" ? "BASELINE" : "TFM_" * tfm_fname

    try
        lock(_hdf5_io_lock) do
            HDF5.h5open(h5_path, "r+") do h5_file
                is_pf = haskey(h5_file, "_meta_/preflipped") && read(h5_file["_meta_/preflipped"]) == 1
                anat_to_save = !is_pf ? reverse(anat_vol, dims=2) : copy(anat_vol)
                if !haskey(h5_file, group)
                    HDF5.create_group(h5_file, group)
                end
                ds_path_expert = "$group/max_anatomy.nii.gz_expert"
                if haskey(h5_file, ds_path_expert)
                    try
                        h5_file[ds_path_expert][:, :, :] = UInt16.(max.(0, anat_to_save))
                    catch
                        HDF5.delete_object(h5_file, ds_path_expert)
                        h5_file[ds_path_expert] = UInt16.(max.(0, anat_to_save))
                    end
                else
                    h5_file[ds_path_expert] = UInt16.(max.(0, anat_to_save))
                end
                if tp_i == 0
                    if !haskey(h5_file, "ATLAS")
                        HDF5.create_group(h5_file, "ATLAS")
                    end
                    if haskey(h5_file, "ATLAS/max_anatomy_expert")
                        try
                            h5_file["ATLAS/max_anatomy_expert"][:, :, :] = UInt16.(max.(0, anat_to_save))
                        catch
                            HDF5.delete_object(h5_file, "ATLAS/max_anatomy_expert")
                            h5_file["ATLAS/max_anatomy_expert"] = UInt16.(max.(0, anat_to_save))
                        end
                    else
                        h5_file["ATLAS/max_anatomy_expert"] = UInt16.(max.(0, anat_to_save))
                    end
                end
                # Also recompute & persist updated LN centroids in CENTROIDS group
                try
                    node_name = length(study) >= 7 ? String(study[7]) : ""
                    precompute_anatomy_ln_centroids!(anat_vol, tp_i, node_name)
                    if !haskey(h5_file, "CENTROIDS")
                        HDF5.create_group(h5_file, "CENTROIDS")
                    end
                    c_grp = h5_file["CENTROIDS"]
                    lock(_centroids_lock) do
                        for (k, coords) in ln_centroids_cache
                            if k isa Tuple{Int, Int} && k[1] == tp_i
                                aid = k[2]
                                ckey = "tp$(tp_i)_ln$(aid)"
                                if haskey(c_grp, ckey)
                                    try
                                        c_grp[ckey][:] = Int32.(coords)
                                    catch
                                        HDF5.delete_object(c_grp, ckey)
                                        c_grp[ckey] = Int32.(coords)
                                    end
                                else
                                    c_grp[ckey] = Int32.(coords)
                                end
                            end
                        end
                    end
                catch; end
                println("  [AUTOSAVE-ANATOMY] Saved edited anatomy for TP $tp_i to $ds_path_expert"); flush(stdout)
            end
        end
        lock(_mask_save_lock) do
            delete!(dirty_anatomy_tps, tp_i)
        end
        return true
    catch e
        @error "Failed to save edited anatomy for TP $tp_i to $h5_path" exception=(e, catch_backtrace())
        return false
    end
end

function flush_all_dirty_anatomy!()
    tps = lock(_mask_save_lock) do
        collect(dirty_anatomy_tps)
    end
    for tp in tps
        save_tp_anatomy_to_h5(tp)
    end
end

function mark_bone_subseg_dirty!(tp_idx::Int, lid::Int)
    (tp_idx < 0 || lid <= 0) && return
    lock(_mask_save_lock) do
        push!(dirty_bone_subsegs, (tp_idx, lid))
    end
end

function save_bone_subseg_to_h5(tp_i::Int, lid::Int)::Bool
    h5_path = h5_save_path_ref[]
    if isempty(h5_path) || !isfile(h5_path)
        h5_path = h5_path_ref[]
    end
    if isempty(h5_path) || !isfile(h5_path) || lid <= 0 || tp_i < 0
        return false
    end
    node_name = ""
    studies_list = studies_ref[]
    if tp_i >= 0 && tp_i < length(studies_list) && length(studies_list[tp_i + 1]) >= 7
        node_name = String(studies_list[tp_i + 1][7])
    elseif haskey(tp_node_names, tp_i)
        node_name = tp_node_names[tp_i]
    end

    cached = if haskey(bone_subsegments_cache, (tp_i, lid))
        bone_subsegments_cache[(tp_i, lid)]
    elseif !isempty(node_name) && haskey(bone_subsegments_cache, (node_name, lid))
        bone_subsegments_cache[(node_name, lid)]
    else
        nothing
    end
    if cached === nothing || cached === :computing
        return false
    end
    raw_surf, raw_marr = cached
    surf_pts = raw_surf isa AbstractArray{<:CartesianIndex} ? raw_surf : findall(raw_surf .> 0)
    marr_pts = raw_marr isa AbstractArray{<:CartesianIndex} ? raw_marr : findall(raw_marr .> 0)

    vol_size = lock(_tp_cache_lock) do
        if haskey(tp_data_cache, tp_i) && tp_data_cache[tp_i].mask_i16 !== nothing
            size(tp_data_cache[tp_i].mask_i16)
        elseif global_ts_atlas[] !== nothing
            size(global_ts_atlas[])
        else
            (512, 512, 326)
        end
    end
    cis = CartesianIndices(vol_size)
    lin_idx = LinearIndices(cis)
    lin_surf = Int64[lin_idx[idx] for idx in surf_pts if checkbounds(Bool, cis, idx)]
    lin_marr = Int64[lin_idx[idx] for idx in marr_pts if checkbounds(Bool, cis, idx)]

    lock(_mask_save_lock) do
        try
            lock(_hdf5_io_lock) do
                HDF5.h5open(h5_path, "r+") do h5_file
                    if !haskey(h5_file, "BONE_SUBSEG")
                        HDF5.create_group(h5_file, "BONE_SUBSEG")
                    end
                    bone_grp = h5_file["BONE_SUBSEG"]
                    keys_to_write = Tuple{String, String}[
                        ("tp_$(tp_i)_lesion_$(lid)_surf", "tp_$(tp_i)_lesion_$(lid)_marr")
                    ]
                    if !isempty(node_name) && !startswith(node_name, "Unknown_TP_")
                        push!(keys_to_write, ("$(node_name)_lesion_$(lid)_surf", "$(node_name)_lesion_$(lid)_marr"))
                    end
                    if tp_i == 0
                        push!(keys_to_write, ("lesion_$(lid)_surf", "lesion_$(lid)_marr"))
                    end
                    for (sk, mk) in unique(keys_to_write)
                        if haskey(bone_grp, sk)
                            HDF5.delete_object(bone_grp, sk)
                        end
                        bone_grp[sk] = lin_surf
                        if haskey(bone_grp, mk)
                            HDF5.delete_object(bone_grp, mk)
                        end
                        bone_grp[mk] = lin_marr
                    end
                end
            end
            delete!(dirty_bone_subsegs, (tp_i, lid))
            println("  [AUTOSAVE-BONE] Saved bone subseg for TP $tp_i lesion $lid ($(length(lin_surf)) surf, $(length(lin_marr)) marr)"); flush(stdout)
            return true
        catch e
            @error "Failed to save bone subseg for TP $tp_i lesion $lid to $h5_path" exception=(e, catch_backtrace())
            return false
        end
    end
end

function flush_all_dirty_bone_subsegs!()
    items = lock(_mask_save_lock) do
        collect(dirty_bone_subsegs)
    end
    for (tp_i, lid) in items
        save_bone_subseg_to_h5(tp_i, lid)
    end
end

function save_tp_mask_to_h5(tp_i::Int)::Bool
    h5_path = h5_save_path_ref[]
    studies_list = studies_ref[]
    if isempty(h5_path) || !isfile(h5_path) || isempty(studies_list)
        return false
    end
    if tp_i < 0 || tp_i >= length(studies_list)
        return false
    end
    
    entry = lock(_tp_cache_lock) do
        haskey(tp_data_cache, tp_i) ? tp_data_cache[tp_i] : nothing
    end
    if entry === nothing
        return false
    end
    mask_to_save = get_unfiltered_mask_for_save(tp_i, entry)
    if mask_to_save === nothing
        return false
    end
    if !semantic_filter_active[] && entry.mask !== nothing && entry.mask !== mask_to_save
        try entry.mask .= mask_to_save catch; end
    end
    
    study = studies_list[tp_i + 1]
    modality, orig_tp, date_str, ct_fname, pet_fname, mask_fname, node_name, tfm_fname = study[1:8]
    group = tfm_fname == "" ? "BASELINE" : "TFM_" * tfm_fname
    
    try
        lock(_hdf5_io_lock) do
            HDF5.h5open(h5_path, "r+") do h5_file
                is_pf = haskey(h5_file, "_meta_/preflipped") && read(h5_file["_meta_/preflipped"]) == 1
                needs_reverse = !is_pf
                
                raw_to_write = needs_reverse ? reverse(mask_to_save, dims=2) : mask_to_save
                ds_path_expert = "$group/$(mask_fname)_expert"
                if haskey(h5_file, ds_path_expert)
                    try
                        h5_file[ds_path_expert][:, :, :] = Int16.(raw_to_write)
                    catch
                        HDF5.delete_object(h5_file, ds_path_expert)
                        HDF5.create_dataset(h5_file, ds_path_expert, Int16, HDF5.dataspace(size(raw_to_write)...); chunk=(64, 64, 64), compress=1)
                        h5_file[ds_path_expert][:, :, :] = Int16.(raw_to_write)
                    end
                else
                    HDF5.create_dataset(h5_file, ds_path_expert, Int16, HDF5.dataspace(size(raw_to_write)...); chunk=(64, 64, 64), compress=1)
                    h5_file[ds_path_expert][:, :, :] = Int16.(raw_to_write)
                end
                # Also persist updated centroids for this TP into CENTROIDS group and prune stale entries
                try
                    present_lids = Set{Int}(Int(x) for x in unique(mask_to_save) if x > 0)
                    cent_grp = if !haskey(h5_file, "CENTROIDS")
                        HDF5.create_group(h5_file, "CENTROIDS")
                    else
                        h5_file["CENTROIDS"]
                    end
                    prefix = "tp$(tp_i)_lid"
                    for ckey in collect(keys(cent_grp))
                        if startswith(ckey, prefix)
                            lid_c = tryparse(Int, ckey[length(prefix)+1:end])
                            if lid_c !== nothing && !(lid_c in present_lids)
                                try HDF5.delete_object(cent_grp, ckey) catch; end
                            end
                        end
                    end
                    lock(_centroids_lock) do
                        for k in collect(keys(lesion_centroids_cache))
                            if k isa Tuple{Int, Int} && k[1] == tp_i && !(k[2] in present_lids)
                                delete!(lesion_centroids_cache, k)
                            end
                        end
                        for (k, coords) in lesion_centroids_cache
                            if k isa Tuple{Int, Int} && k[1] == tp_i && (k[2] in present_lids)
                                lid_c = k[2]
                                ckey = "tp$(tp_i)_lid$(lid_c)"
                                if haskey(cent_grp, ckey)
                                    try
                                        cent_grp[ckey][:] = Int32.(coords)
                                    catch
                                        HDF5.delete_object(cent_grp, ckey)
                                        cent_grp[ckey] = Int32.(coords)
                                    end
                                else
                                    cent_grp[ckey] = Int32.(coords)
                                end
                            end
                        end
                    end
                catch; end
                println("  [AUTOSAVE-MASK] Saved mask for TP $tp_i to $ds_path_expert"); flush(stdout)
            end
        end
        lock(_mask_save_lock) do
            delete!(dirty_mask_tps, tp_i)
        end
        return true
    catch e
        @error "Failed to save mask for TP $tp_i to $h5_path" exception=(e, catch_backtrace())
        return false
    end
end

function flush_all_dirty_masks!()
    try; flush_posthoc_finalize!(); catch; end
    tps = lock(_mask_save_lock) do
        collect(dirty_mask_tps)
    end
    for tp in tps
        save_tp_mask_to_h5(tp)
    end
    flush_all_dirty_anatomy!()
    flush_all_dirty_bone_subsegs!()
    try
        LER = parentmodule(parentmodule(@__MODULE__)).LesionEditsRecorder
        if LER.has_pending_edits()
            ct_vol, pet_vol = lock(_tp_cache_lock) do
                e0 = haskey(tp_data_cache, 0) ? tp_data_cache[0] : (isempty(tp_data_cache) ? nothing : first(values(tp_data_cache)))
                e0 === nothing ? (nothing, nothing) : (e0.ct, e0.pet)
            end
            LER.flush_all_edits!(ct_vol=ct_vol, pet_vol=pet_vol)
        end
    catch e
        @warn "LesionEditsRecorder flush failed: $e"
    end
end

"""Asynchronously flush all dirty masks, anatomy, bone subsegments, measurements, and lesion edits to HDF5."""
function flush_all_dirty_masks_async!()::Task
    return Threads.@spawn begin
        try
            flush_all_dirty_masks!()
            save_measurements_to_h5()
        catch e
            @warn "Async HDF5 flush failed" exception=(e, catch_backtrace())
        end
    end
end

const _mask_autosave_task_started = Ref(false)
const _autosave_stop = Ref(false)
const _measurement_dirty = Ref(false)

function _ensure_mask_autosave_task!()
    _mask_autosave_task_started[] && return
    _autosave_stop[] = false
    _mask_autosave_task_started[] = true
    Threads.@spawn begin
        while !_autosave_stop[]
            sleep(2.0)
            _autosave_stop[] && break
            # Defer heavy HDF5 disk writes while user is actively painting/erasing
            if time() - _last_paint_event_time[] < 3.0
                continue
            end
            has_ler_edits = try
                parentmodule(parentmodule(@__MODULE__)).LesionEditsRecorder.has_pending_edits()
            catch
                false
            end
            if (!isempty(dirty_mask_tps) || !isempty(dirty_anatomy_tps) || !isempty(dirty_bone_subsegs) || has_ler_edits) && !isempty(h5_save_path_ref[])
                flush_all_dirty_masks!()
            end
            # Also autosave measurements if dirty
            if _measurement_dirty[] && !isempty(h5_save_path_ref[])
                try
                    save_measurements_to_h5()
                    _measurement_dirty[] = false
                catch e
                    @warn "Measurement autosave failed" exception=e
                end
            end
        end
        _mask_autosave_task_started[] = false
    end
end

export shutdown_h5_persistence!
"""Stop background HDF5 autosave tasks and flush any dirty state under `_hdf5_io_lock`."""
function shutdown_h5_persistence!()
    _autosave_stop[] = true
    try
        flush_all_dirty_masks!()
    catch e
        @warn "Shutdown mask flush failed: $e"
    end
    try
        if _measurement_dirty[] && _main_obj_ref[] !== nothing && !isempty(h5_save_path_ref[])
            save_measurements_to_h5()
            _measurement_dirty[] = false
        end
    catch e
        @warn "Shutdown measurement flush failed: $e"
    end
    # Briefly acquire HDF5 I/O lock to wait for any concurrent background write handle to close cleanly
    try
        lock(_hdf5_io_lock) do; end
    catch; end
    return nothing
end

export mark_measurements_dirty!, save_measurements_to_h5, load_measurements_from_h5!

"""Mark measurements as needing autosave. Called after any measurement change."""
function mark_measurements_dirty!()
    _measurement_dirty[] = true
end

"""Save current measurements to HDF5 as a string attribute on the time point group."""
function save_measurements_to_h5(tp_i::Int = current_tp_index[]; obj = nothing)
    h5_path = h5_save_path_ref[]
    studies_list = studies_ref[]
    if isempty(h5_path) || !isfile(h5_path) || isempty(studies_list)
        println("  [AUTOSAVE-MEAS] Skip: h5_path='$(h5_path)' isfile=$(isfile(h5_path)) nstudies=$(length(studies_list))"); flush(stdout)
        return false
    end
    if tp_i < 0 || tp_i >= length(studies_list)
        println("  [AUTOSAVE-MEAS] Skip: tp_i=$tp_i out of range (nstudies=$(length(studies_list)))"); flush(stdout)
        return false
    end
    
    # Get measurements from the display objects (stored on panel 1)
    Meas = parentmodule(parentmodule(@__MODULE__)).Measurements
    if obj === nothing
        try
            obj = _get_main_display_objects()
        catch; end
    end
    if obj === nothing
        println("  [AUTOSAVE-MEAS] Skip: _main_obj_ref is nothing"); flush(stdout)
        return false
    end
    
    serialized = Meas.serialize_measurements(obj.measurements, obj.line_measurements)
    
    study = studies_list[tp_i + 1]
    modality, orig_tp, date_str, ct_fname, pet_fname, mask_fname, node_name, tfm_fname = study[1:8]
    group = tfm_fname == "" ? "BASELINE" : "TFM_" * tfm_fname
    
    lock(_hdf5_io_lock) do
        HDF5.h5open(h5_path, "r+") do h5_file
            if haskey(h5_file, group)
                g = h5_file[group]
                # Write as an attribute on the group
                attr_name = "measurements"
                if haskey(HDF5.attributes(g), attr_name)
                    HDF5.delete_attribute(g, attr_name)
                end
                HDF5.attributes(g)[attr_name] = serialized
                n_spheres = count(m -> !m.is_active, obj.measurements)
                n_lines = count(m -> !m.is_active, obj.line_measurements)
                println("  [AUTOSAVE-MEAS] Saved $(n_spheres) spheres + $(n_lines) lines to $group"); flush(stdout)
            end
        end
    end
    return true
end

"""Load measurements from HDF5 for the given time point and populate the display objects."""
function load_measurements_from_h5!(tp_i::Int, obj)
    h5_path = h5_save_path_ref[]
    studies_list = studies_ref[]
    if isempty(h5_path) || !isfile(h5_path) || isempty(studies_list)
        return
    end
    if tp_i < 0 || tp_i >= length(studies_list)
        return
    end
    
    Meas = parentmodule(parentmodule(@__MODULE__)).Measurements
    study = studies_list[tp_i + 1]
    modality, orig_tp, date_str, ct_fname, pet_fname, mask_fname, node_name, tfm_fname = study[1:8]
    group = tfm_fname == "" ? "BASELINE" : "TFM_" * tfm_fname
    
    serialized = ""
    try
        lock(_hdf5_io_lock) do
            HDF5.h5open(h5_path, "r") do h5_file
                if haskey(h5_file, group)
                    g = h5_file[group]
                    if haskey(HDF5.attributes(g), "measurements")
                        serialized = read(HDF5.attributes(g)["measurements"])
                    end
                end
            end
        end
    catch e
        @warn "Failed to load measurements from HDF5" exception=e
    end
    
    meas_target = if obj isa AbstractVector && !isempty(obj) && hasproperty(obj[1], :mainForDisplayObjects)
        obj[1].mainForDisplayObjects
    elseif obj !== nothing && hasproperty(obj, :measurements)
        obj
    elseif obj !== nothing && hasproperty(obj, :mainForDisplayObjects)
        obj.mainForDisplayObjects
    else
        nothing
    end

    if meas_target !== nothing && !isempty(serialized)
        spheres, lines = Meas.deserialize_measurements(serialized)
        empty!(meas_target.measurements)
        append!(meas_target.measurements, spheres)
        empty!(meas_target.line_measurements)
        append!(meas_target.line_measurements, lines)
        println("  [AUTOSAVE-MEAS] Loaded $(length(spheres)) spheres + $(length(lines)) lines from $group"); flush(stdout)
        # Trigger GUI refresh so measurement rows appear
        try
            LMW = _get_lmw()
            if LMW !== nothing
                obs = getfield(LMW, :_lmw_observables)
                if haskey(obs, :obs_refresh_measurements)
                    obs[:obs_refresh_measurements][] = obj
                end
            end
        catch; end
        # Also schedule a delayed refresh in case the GUI wasn't ready
        @async begin
            sleep(2.0)
            try
                LMW2 = _get_lmw()
                if LMW2 !== nothing
                    obs2 = getfield(LMW2, :_lmw_observables)
                    if haskey(obs2, :obs_refresh_measurements)
                        obs2[:obs_refresh_measurements][] = obj
                    end
                end
            catch; end
        end
    end
end

"""Get the panel 1 mainForDisplayObjects. Returns nothing if not available."""
function _get_main_display_objects()
    ch = main_event_channel[]
    # We can't get state objects from here directly — store a ref
    _main_obj_ref[]
end
const _main_obj_ref = Ref{Any}(nothing)
const _state_instances_ref = Ref{Any}(nothing)
export _main_obj_ref, _state_instances_ref

function register_main_channel!(ch::Channel)
    main_event_channel[] = ch
    # ── File-based event injection for automated testing ──
    # Write commands to /tmp/test_inject.txt to inject events:
    #   W              → toggle HeatGDT wand mode
    #   CLICK x y z    → simulate HeatGDTStartEvent at voxel (x,y,z)
    #   STOP           → simulate HeatGDTStopEvent
    #   HOLD_MS N      → CLICK + sleep N ms + STOP
    @async begin
        inject_path = "/tmp/test_inject.txt"
        while true
            sleep(0.2)
            if isfile(inject_path)
                try
                    cmd = strip(read(inject_path, String))
                    rm(inject_path; force=true)
                    if !isempty(cmd)
                        println("[TEST-INJECT] Processing: '$cmd'"); flush(stdout)
                        _ch = main_event_channel[]
                        if _ch === nothing || !isopen(_ch)
                            println("[TEST-INJECT] Channel not ready"); flush(stdout)
                            continue
                        end
                        if cmd == "W"
                            put!(_ch, MakieEvents.OneShotHeatGDTEvent())
                            println("[TEST-INJECT] Sent OneShotHeatGDTEvent"); flush(stdout)
                        elseif startswith(cmd, "CLICK")
                            parts = split(cmd)
                            if length(parts) >= 4
                                x, y, z = parse(Int, parts[2]), parse(Int, parts[3]), parse(Int, parts[4])
                                current_viewer_position[] = (x, y, z)
                                parentmodule(@__MODULE__).ReactOnMouseClickAndDrag.is_left_button_down[] = true
                                put!(_ch, MakieEvents.HeatGDTStartEvent(0, 0, 1024, 1024, 1))
                                println("[TEST-INJECT] Sent HeatGDTStartEvent at ($x,$y,$z)"); flush(stdout)
                            end
                                                elseif cmd == "M"
                            put!(_ch, MakieEvents.ToggleSingleMultiLesionEvent())
                            println("[TEST-INJECT] Sent ToggleSingleMultiLesionEvent"); flush(stdout)
                        elseif cmd == "STOP"
                            parentmodule(@__MODULE__).ReactOnMouseClickAndDrag.is_left_button_down[] = false
                            put!(_ch, MakieEvents.HeatGDTStopEvent(1))
                            println("[TEST-INJECT] Sent HeatGDTStopEvent"); flush(stdout)
                        elseif startswith(cmd, "HOLD_MS")
                            parts = split(cmd)
                            ms = length(parts) >= 2 ? parse(Int, parts[2]) : 3000
                            # Compute seed from current viewer position (center of the visible axial slice)
                            # This ensures the grown region is visible on the currently displayed slice.
                            vpos = current_viewer_position[]
                            seed_x = vpos[1] > 0 ? vpos[1] : 256
                            seed_y = vpos[2] > 0 ? vpos[2] : 256
                            seed_z = vpos[3] > 0 ? vpos[3] : 180
                            current_viewer_position[] = (seed_x, seed_y, seed_z)
                            parentmodule(@__MODULE__).ReactOnMouseClickAndDrag.is_left_button_down[] = true
                            put!(_ch, MakieEvents.HeatGDTStartEvent(0, 0, 1024, 1024, 1))
                            println("[TEST-INJECT] HOLD: Started at ($seed_x,$seed_y,$seed_z), will stop in $(ms)ms"); flush(stdout)
                            @async begin
                                sleep(ms / 1000.0)
                                parentmodule(@__MODULE__).ReactOnMouseClickAndDrag.is_left_button_down[] = false
                                _ch2 = main_event_channel[]
                                if _ch2 !== nothing && isopen(_ch2)
                                    put!(_ch2, MakieEvents.HeatGDTStopEvent(1))
                                    println("[TEST-INJECT] HOLD: Stopped after $(ms)ms"); flush(stdout)
                                end
                            end
                        elseif startswith(cmd, "SCROLL")
                            # SCROLL N — scroll by N slices (positive = forward, negative = back)
                            parts = split(cmd)
                            if length(parts) >= 2
                                delta = parse(Int, parts[2])
                                for _ in 1:abs(delta)
                                    put!(_ch, MakieEvents.ScrollEvent(sign(delta)))
                                end
                                println("[TEST-INJECT] Scrolled by $delta slices"); flush(stdout)
                            end
                        elseif cmd == "SCREENSHOT"
                            try
                                run(`scrot /tmp/test_screenshot.png`)
                                println("[TEST-INJECT] Screenshot saved to /tmp/test_screenshot.png"); flush(stdout)
                            catch; end
                        else
                            println("[TEST-INJECT] Unknown command: $cmd"); flush(stdout)
                        end
                    end
                catch e
                    println("[TEST-INJECT] Error: $(sprint(showerror, e))"); flush(stdout)
                end
            end
        end
    end
end

# IO channel message types for background TP loading/eviction
struct PreloadTPMessage
    tp_idx::Int
end

struct EvictAndPreloadMessage
    evict_tps::Vector{Int}
    preload_tps::Vector{Int}
end

const _io_task_started = Ref(false)
export io_channel, PreloadTPMessage, EvictAndPreloadMessage

"""Start the IO consumer task if not already running. Must be called at runtime, not precompile time."""
function _ensure_io_task!()
    _io_task_started[] && return
    _io_task_started[] = true
    io_channel[] = Channel{Any}(16)
    Threads.@spawn begin
        # Delay IO thread startup to avoid Julia 1.11 multi-threaded JIT SIGSEGV.
        # When JULIA_NUM_THREADS > 1, this thread triggers JIT compilation concurrently
        # with the main thread's Makie layout compilation, causing a race in jl_mutex_wait.
        sleep(5.0)
        for msg in io_channel[]
            try
                if msg isa PreloadTPMessage
                    tp = msg.tp_idx
                    already_cached = lock(_tp_cache_lock) do
                        haskey(tp_data_cache, tp)
                    end
                    if !already_cached && tp_loader_ref[] !== nothing
                        t = @elapsed begin
                            entry = lock(_hdf5_io_lock) do
                                # Re-check under IO lock (another load may have raced)
                                cached2 = lock(_tp_cache_lock) do
                                    haskey(tp_data_cache, tp) ? tp_data_cache[tp] : nothing
                                end
                                cached2 !== nothing && return cached2
                                tp_loader_ref[](tp)
                            end
                            if entry !== nothing
                                lock(_tp_cache_lock) do
                                    _store_tp_cache_entry!(tp, entry)
                                end
                            end
                        end
                        println("  [IO] Preloaded TP $tp in $(round(t, digits=1))s"); flush(stdout)
                    else
                        println("  [IO] TP $tp already cached, skipping"); flush(stdout)
                    end
                elseif msg isa EvictAndPreloadMessage
                    # Evict first to free memory before loading new data
                    lock(_tp_cache_lock) do
                        for tp in msg.evict_tps
                            delete!(tp_data_cache, tp)
                            delete!(unfiltered_lesion_masks, tp)
                        end
                    end
                    if !isempty(msg.evict_tps)
                        GC.gc(false)
                        println("  [IO] Evicted TPs $(msg.evict_tps)"); flush(stdout)
                    end
                    # Then preload neighbors
                    for tp in msg.preload_tps
                        already_cached = lock(_tp_cache_lock) do
                            haskey(tp_data_cache, tp)
                        end
                        if !already_cached && tp_loader_ref[] !== nothing
                            t = @elapsed begin
                                entry = lock(_hdf5_io_lock) do
                                    cached2 = lock(_tp_cache_lock) do
                                        haskey(tp_data_cache, tp) ? tp_data_cache[tp] : nothing
                                    end
                                    cached2 !== nothing && return cached2
                                    tp_loader_ref[](tp)
                                end
                                if entry !== nothing
                                    lock(_tp_cache_lock) do
                                        _store_tp_cache_entry!(tp, entry)
                                    end
                                end
                            end
                            println("  [IO] Preloaded TP $tp in $(round(t, digits=1))s"); flush(stdout)
                        end
                    end
                end
            catch e
                println("  [IO] Error processing message: $e"); flush(stdout)
            end
        end
    end
    println("  [IO] Background IO task started"); flush(stdout)
end

function register_tp_loader!(fn)
    tp_loader_ref[] = fn
    _ensure_io_task!()  # Start IO consumer task on first registration
    
    # Sliding window preload: only preload TP 1 (adjacent to startup TP 0)
    # Further TPs are loaded lazily on demand via EvictAndPreloadMessage
    Threads.@spawn begin
        # Wait long enough for Makie JIT compilation to complete on the main thread.
        # Julia 1.11 has a known race condition where concurrent JIT compilation from
        # different threads can SIGSEGV in _jl_mutex_wait → jl_generate_fptr_impl.
        # Makie layout compilation takes ~30-60s on first run, so we wait 15s to let
        # the critical JIT compilation pass finish before triggering new compilations.
        sleep(15.0)
        tp_indices = sort(collect(keys(tp_labels)))
        # Only preload TP index 1 if not already cached
        for tp_idx in tp_indices
            if tp_idx == 1 && !lock(_tp_cache_lock) do; haskey(tp_data_cache, tp_idx); end && io_channel[] !== nothing
                try
                    put!(io_channel[], PreloadTPMessage(tp_idx))
                    println("  [STARTUP] Dispatched background preload for TP $tp_idx"); flush(stdout)
                catch; end
            end
        end
    end
end

function get_or_load_tp_data(idx::Int)
    # Fast path: check cache under short lock
    cached = lock(_tp_cache_lock) do
        haskey(tp_data_cache, idx) ? tp_data_cache[idx] : nothing
    end
    cached !== nothing && return cached

    # Slow path: load from HDF5 under IO lock (serializes with save and preload)
    if tp_loader_ref[] !== nothing
        entry = lock(_hdf5_io_lock) do
            # Re-check cache — another thread may have loaded while we waited for the IO lock
            cached2 = lock(_tp_cache_lock) do
                haskey(tp_data_cache, idx) ? tp_data_cache[idx] : nothing
            end
            cached2 !== nothing && return cached2
            tp_loader_ref[](idx)
        end
        if entry !== nothing
            lock(_tp_cache_lock) do
                _store_tp_cache_entry!(idx, entry)
            end
            return entry
        end
    end
    return nothing
end
# Helper to extract existing bone array reference (WITHOUT zeroing — caller decides)
function get_existing_bone_array(stateObject, name)
    for scrDat in stateObject.onScrollData.dataToScroll
        if scrDat.name == name
            arr = scrDat.dat isa PermutedDimsArray ? parent(scrDat.dat) : scrDat.dat
            return arr
        end
    end
    # Fallback — no bone array found in this panel's dataToScroll
    return nothing
end

"""Load a TpCacheEntry into a specific panel.
Integer textures (mask, anatomy, bone) use native Int16/Int8 types — no Float32 conversion.
Bone_Surface + Bone_Marrow are merged into a single Bone_Overlay (surface=1, marrow=2, both=3)."""
function _load_tp_from_entry!(stateObjects, entry::TpCacheEntry, panel_idx; force_unpermuted::Bool=false, tp_override::Int=-1)
    if panel_idx > length(stateObjects)
        return
    end
    
    # New data arrays → old bone overlay indices are stale
    delete!(last_bone_overlay_indices, panel_idx)
    
    # Use pre-computed Int16 arrays from TpCacheEntry
    mask_i16 = entry.mask_i16
    anat_i16 = entry.anat_i16
    bone_i8 = entry.bone_mask
    
    # Bone overlay needs independent per-panel arrays because reactToSyncLesion writes
    # bone subseg indices per-panel in panel-specific coordinate systems
    function get_or_create_bone_i8(panel_idx, req_size)
        # Try to reuse existing bone array from this panel
        for dat in stateObjects[panel_idx].onScrollData.dataToScroll
            if dat.name == "Bone_Overlay" && size(dat.dat) == req_size
                fill!(dat.dat, Int8(0))
                return dat.dat
            end
        end
        return zeros(Int8, req_size)
    end

    use_unpermuted = force_unpermuted || (mri_compare_mode[] && panel_idx in (6, 7, 8, 9)) || (mri_main_multimodal_mode[] && panel_idx in (1, 2, 3, 4))
    panel_idx_mapped = use_unpermuted ? 1 : (panel_idx > 5 ? panel_idx - 5 : panel_idx)
    
    # Track which TP and modality this panel holds
    panel_tp = if tp_override >= 0
        tp_override
    elseif mri_main_multimodal_mode[] && panel_idx in (1, 2, 3, 4)
        mri_tps = !isempty(mri_compare_tps) ? mri_compare_tps : get_mri_comparison_tps(current_tp_index[])
        slot = min(panel_idx, length(mri_tps))
        mri_tps[slot]
    elseif mri_compare_mode[] && panel_idx in (6, 7, 8, 9)
        mri_tps = !isempty(mri_compare_tps) ? mri_compare_tps : get_mri_comparison_tps(current_tp_index[])
        slot = min(panel_idx - 5, length(mri_tps))
        mri_tps[slot]
    elseif compare_mode[] && panel_idx in (5, 6, 7, 8, 9)
        compare_right_tp[]
    else
        current_tp_index[]
    end
    panel_mod = uppercase(get(tp_modalities, panel_tp, "PET"))
    has_ct_spec = any(ts -> ts.name == "CT", stateObjects[panel_idx].mainForDisplayObjects.listOfTextSpecifications)
    
    panel_voxels = if use_unpermuted
        sz = size(entry.ct)
        Any[("CT", entry.ct), ("PET", entry.pet), ("Mask", mask_i16),
            ("Bone_Overlay", get_or_create_bone_i8(panel_idx, sz)),
            ("Anatomy", anat_i16 !== nothing ? anat_i16 : zeros(Int16, sz))]
    elseif panel_idx_mapped == 3  # Sagittal (Y,Z,X)
        sz = (size(entry.ct, 2), size(entry.ct, 3), size(entry.ct, 1))
        Any[("CT", PermutedDimsArray(entry.ct, (2,3,1))),
            ("PET", PermutedDimsArray(entry.pet, (2,3,1))),
            ("Mask", PermutedDimsArray(mask_i16, (2,3,1))),
            ("Bone_Overlay", get_or_create_bone_i8(panel_idx, sz)),
            ("Anatomy", anat_i16 !== nothing ? PermutedDimsArray(anat_i16, (2,3,1)) : zeros(Int16, sz))]
    elseif panel_idx_mapped == 4  # Coronal (X,Z,Y)
        sz = (size(entry.ct, 1), size(entry.ct, 3), size(entry.ct, 2))
        Any[("CT", PermutedDimsArray(entry.ct, (1,3,2))),
            ("PET", PermutedDimsArray(entry.pet, (1,3,2))),
            ("Mask", PermutedDimsArray(mask_i16, (1,3,2))),
            ("Bone_Overlay", get_or_create_bone_i8(panel_idx, sz)),
            ("Anatomy", anat_i16 !== nothing ? PermutedDimsArray(anat_i16, (1,3,2)) : zeros(Int16, sz))]
    elseif panel_idx_mapped == 2 && !has_ct_spec  # PET-only (Panel 2 in Main Window)
        if panel_mod in ("T2", "MRI", "MR", "T1", "ADC", "DWI", "DCE", "DYNAMIC")
            Any[("PET", entry.ct)]
        else
            Any[("PET", entry.pet)]
        end
    else  # Axial / Unpermuted (panels 1, 5)
        sz = size(entry.ct)
        Any[("CT", entry.ct), ("PET", entry.pet), ("Mask", mask_i16),
            ("Bone_Overlay", get_or_create_bone_i8(panel_idx, sz)),
            ("Anatomy", anat_i16 !== nothing ? anat_i16 : zeros(Int16, sz))]
    end
    
    # Insert manualModif at index 2 — reuse existing buffer from stateObject when possible
    existing_manual = nothing
    if !isempty(stateObjects[panel_idx].onScrollData.dataToScroll)
        for scrDat in stateObjects[panel_idx].onScrollData.dataToScroll
            if scrDat.name == "manualModif"
                if size(scrDat.dat) == size(panel_voxels[1][2])
                    existing_manual = scrDat.dat
                    fill!(existing_manual, 0.0f0)
                end
                break
            end
        end
    end
    has_manual_spec = any(ts -> ts.name == "manualModif", stateObjects[panel_idx].mainForDisplayObjects.listOfTextSpecifications)
    if has_manual_spec
        manual_buf = existing_manual !== nothing ? existing_manual : zeros(Float32, size(panel_voxels[1][2]))
        if panel_idx != 2 && (length(panel_voxels) < 2 || panel_voxels[2][1] != "manualModif")
            insert!(panel_voxels, 2, ("manualModif", manual_buf))
        elseif panel_idx == 2
            insert!(panel_voxels, 1, ("manualModif", manual_buf))
        end
    end
    
    newDataToScroll = StructsManag.getThreeDims(panel_voxels)
    stateObjects[panel_idx].onScrollData.dataToScroll = newDataToScroll
    stateObjects[panel_idx].onScrollData.nameIndexes = DataStructs.getLocationDict(newDataToScroll)
    
    # Ensure dataToScrollDims reflects the loaded volume orientation (unpermuted vs permuted)
    base_vox_sz = !isempty(stateObjects) ? stateObjects[1].onScrollData.dataToScrollDims.voxelSize : (1.0, 1.0, 2.0)
    vol_sz = size(newDataToScroll[1].dat)
    target_dim = use_unpermuted ? ((mri_compare_mode[] || mri_main_multimodal_mode[]) ? mri_compare_plane[] : stateObjects[1].onScrollData.dimensionToScroll) : 3
    panel_vox_sz = if !use_unpermuted && panel_idx_mapped == 3
        (base_vox_sz[2], base_vox_sz[3], base_vox_sz[1])
    elseif !use_unpermuted && panel_idx_mapped == 4
        (base_vox_sz[1], base_vox_sz[3], base_vox_sz[2])
    else
        base_vox_sz
    end
    new_scroll_dims = DataToScrollDims(imageSize=vol_sz, voxelSize=panel_vox_sz, dimensionToScroll=target_dim)
    stateObjects[panel_idx].onScrollData.dataToScrollDims = new_scroll_dims
    stateObjects[panel_idx].onScrollData.dimensionToScroll = target_dim
    stateObjects[panel_idx].calcDimsStruct = getHeightToWidthRatio(stateObjects[panel_idx].calcDimsStruct, new_scroll_dims)
    pos_mapped = panel_idx > 5 ? panel_idx - 5 : panel_idx
    pos_quad = pos_mapped in (1, 2, 3, 4) ? pos_mapped : 1
    if stateObjects[panel_idx].calcDimsStruct.mainQuadVertSize > 0 && !all(iszero, stateObjects[panel_idx].calcDimsStruct.mainImageQuadVert)
        stateObjects[panel_idx].calcDimsStruct = StructsManag.getMainVerticies(stateObjects[panel_idx].calcDimsStruct, stateObjects[panel_idx].displayMode, pos_quad)
    end

    # Track which TP this panel holds
    stateObjects[panel_idx].onScrollData.currentTpIndex = panel_tp
    stateObjects[panel_idx].onScrollData.totalTpCount = length(tp_labels)
    stateObjects[panel_idx].onScrollData.tpIndices = sort(collect(keys(tp_labels)))

    # Re-apply appropriate modality windowing for this panel
    panel_mod = uppercase(get(tp_modalities, panel_tp, "PET"))
    
    main_win = if panel_mod in ("T2", "MRI", "MR")
        get(current_windowing, "T2", Float32[0.0, 1000.0])
    elseif panel_mod == "T1"
        get(current_windowing, "T1", Float32[0.0, 700.0])
    elseif panel_mod == "ADC"
        get(current_windowing, "ADC", Float32[0.0, 2200.0])
    elseif panel_mod == "DWI"
        get(current_windowing, "DWI", Float32[0.0, 600.0])
    elseif panel_mod in ("DCE", "DYNAMIC")
        get(current_windowing, "DCE", Float32[0.0, 500.0])
    else
        get(current_windowing, "CT", Float32[-160.0, 240.0])
    end
    
    nuc_win = if panel_mod in ("T2", "MRI", "MR")
        get(current_windowing, "T2", Float32[0.0, 1000.0])
    elseif panel_mod == "SPECT"
        get(current_windowing, "SPECT", Float32[0.0, 10.0])
    elseif panel_mod in ("ADC", "DWI", "T1", "DCE", "DYNAMIC")
        main_win
    else
        get(current_windowing, "PET", Float32[0.0, 10.0])
    end
    
    is_mri_active_mode = mri_main_multimodal_mode[] || (mri_compare_mode[] && panel_idx in (6, 7, 8, 9)) || (panel_mod in ("T2", "MRI", "MR", "T1", "ADC", "DWI", "DCE", "DYNAMIC"))

    for tex in stateObjects[panel_idx].mainForDisplayObjects.listOfTextSpecifications
        if tex.name == "CT" || (tex.isMainImage && tex.name != "PET" && tex.name != "SPECT")
            tex.minAndMaxValue = Float32.([main_win[1], main_win[2]])
            tex.isVisible = (panel_idx == 2 ? mri_main_multimodal_mode[] : true)
            if panel_idx == 2
                tex.maskContribution = 0.0f0
            end
        elseif tex.name == "PET" || tex.name == "SPECT" || tex.isNuclearMask
            tex.minAndMaxValue = Float32.([nuc_win[1], nuc_win[2]])
            if panel_idx == 2
                tex.isVisible = !mri_main_multimodal_mode[]
                tex.maskContribution = mri_main_multimodal_mode[] ? 0.0f0 : 1.0f0
            elseif is_mri_active_mode && !tex.isMainImage
                tex.isVisible = (panel_idx != 7)
                tex.maskContribution = 0.0f0
            else
                tex.isVisible = true
            end
        elseif tex.name == "Mask" || tex.name == "segmentation" || (tex.isMultiDiscreteMask && tex.name != "Anatomy" && tex.name != "Bone_Overlay")
            tex.isVisible = _lesion_active[]
            if panel_idx != 1 && !isempty(stateObjects) && stateObjects[1].mainForDisplayObjects !== nothing
                for t1 in stateObjects[1].mainForDisplayObjects.listOfTextSpecifications
                    if t1.name == "Mask" || t1.name == "segmentation" || (t1.isMultiDiscreteMask && t1.name != "Anatomy" && t1.name != "Bone_Overlay")
                        tex.maskContribution = Float32(t1.maskContribution)
                        break
                    end
                end
            elseif tex.maskContribution <= 0.0f0
                tex.maskContribution = 0.5f0
            end
        elseif tex.name == "Anatomy"
            T_mm = eltype(tex.minAndMaxValue)
            tex.minAndMaxValue = T_mm.([1, ANATOMY_MAX_LABEL_ID])
            tex.allowedIDs = Float32[]
            tex.isVisible = _anatomy_active[]
            if panel_idx != 1 && !isempty(stateObjects) && stateObjects[1].mainForDisplayObjects !== nothing
                for t1 in stateObjects[1].mainForDisplayObjects.listOfTextSpecifications
                    if t1.name == "Anatomy"
                        tex.maskContribution = Float32(t1.maskContribution)
                        break
                    end
                end
            elseif tex.maskContribution <= 0.0f0
                tex.maskContribution = 0.35f0
            end
        end
    end
    
    dimToScroll = stateObjects[panel_idx].onScrollData.dimensionToScroll
    if !isempty(newDataToScroll)
        stateObjects[panel_idx].onScrollData.slicesNumber = Int32(size(newDataToScroll[1].dat, dimToScroll))
    end
    stateObjects[panel_idx].currentDisplayedSlice = max(1, stateObjects[panel_idx].onScrollData.slicesNumber ÷ 2)
    stateObjects[panel_idx].currentlyDispDat = SingleSliceDat(sliceNumber=0)

    # Immediately mark UBO dirty so updated windowing/visibility propagates to GPU
    if stateObjects[panel_idx].mainForDisplayObjects.vulkanPipelineState !== nothing
        stateObjects[panel_idx].mainForDisplayObjects.vulkanPipelineState.ubo_dirty = true
    end
end


"""Invalidate cached SUV, volume, and centroid data for a lesion after mask modification."""
function invalidate_suv_for_lesion(lesion_id::Int, tp_idx::Int)
    try
        LMW = _get_lmw()
        if LMW !== nothing
            if isdefined(LMW, :_lesion_suv_cache)
                delete!(LMW._lesion_suv_cache, (tp_idx, lesion_id))
            end
            if isdefined(LMW, :_lesion_suv_metrics_cache)
                delete!(LMW._lesion_suv_metrics_cache, (tp_idx, lesion_id))
            end
            if isdefined(LMW, :_volume_cache)
                delete!(LMW._volume_cache, (tp_idx, lesion_id))
            end
            if isdefined(LMW, :_cached_lesion_ids)
                delete!(LMW._cached_lesion_ids, tp_idx)
            end
            if isdefined(LMW, :_db_dirty)
                LMW._db_dirty[] = true
            end
        end
    catch; end
    delete!(lesion_centroids_cache, (tp_idx, lesion_id))
    delete!(lesion_centroids_cache, lesion_id)
    if lymph_node_validation_mode[]
        delete!(ln_centroids_cache, (tp_idx, lesion_id))
        delete!(ln_centroids_cache, lesion_id)
    end
    @debug "  [SUV] Invalidated cache for lesion $lesion_id @ TP $tp_idx"
end

const _async_suv_debounce = Dict{Tuple{Int, Int}, Float64}()
const _async_suv_pending = Dict{Tuple{Int, Int}, Tuple{Bool, Any}}()
const _async_suv_worker_running = Ref(false)

function _compute_lesion_centroid_fast!(target_cache, m::AbstractArray{T, 3}, tp_idx::Int, lesion_id::Int) where {T}
    target_val = round(T, lesion_id)
    sum_x = 0
    sum_y = 0
    sum_z = 0
    cnt = 0
    nx, ny, nz = size(m)
    @inbounds for z in 1:nz
        for y in 1:ny
            for x in 1:nx
                if m[x, y, z] == target_val
                    sum_x += x
                    sum_y += y
                    sum_z += z
                    cnt += 1
                end
            end
        end
        # Yield periodically so single-threaded UI loop never stalls
        if (z & 31) == 0
            yield()
        end
    end
    if cnt > 0
        cx = round(Int, sum_x / cnt)
        cy = round(Int, sum_y / cnt)
        cz = round(Int, sum_z / cnt)
        target_cache[(tp_idx, lesion_id)] = [cx, cy, cz]
        if tp_idx == current_tp_index[]
            target_cache[lesion_id] = [cx, cy, cz]
        end
        return true
    end
    return false
end

"""
    invalidate_and_recompute_lesion_metrics_async!(lesion_id, tp_idx, mask_vol)

Called when a lesion is painted or modified.
1. Synchronously invalidates caches.
2. Schedules a single debounced background worker to recompute metrics after painting stops.
"""
function invalidate_and_recompute_lesion_metrics_async!(lesion_id::Int, tp_idx::Int, mask_vol::Union{AbstractArray, Nothing}=nothing)
    now_t = time()
    _last_paint_event_time[] = now_t
    prev_t = get(_async_suv_debounce, (tp_idx, lesion_id), 0.0)
    _async_suv_debounce[(tp_idx, lesion_id)] = now_t
    is_ln_mode = lymph_node_validation_mode[]
    _async_suv_pending[(tp_idx, lesion_id)] = (is_ln_mode, mask_vol)

    # Only run synchronous Dict invalidations at the start of a stroke (or >0.25s since last invalidation)
    if now_t - prev_t > 0.25
        invalidate_suv_for_lesion(lesion_id, tp_idx)
    end

    if ccall(:jl_generating_output, Cint, ()) != 0
        return
    end

    if !_async_suv_worker_running[]
        _async_suv_worker_running[] = true
        Threads.@spawn begin
            try
                while !isempty(_async_suv_pending)
                    sleep(0.5)
                    # Wait until user has stopped painting/erasing for at least 1.5s
                    if time() - _last_paint_event_time[] < 1.5
                        continue
                    end
                    # Pop one ready item
                    ready_key = nothing
                    for (k, _) in _async_suv_pending
                        if time() - get(_async_suv_debounce, k, 0.0) >= 1.2
                            ready_key = k
                            break
                        end
                    end
                    if ready_key === nothing
                        continue
                    end
                    tp_i, lid_i = ready_key
                    ln_mode_i, mvol_i = pop!(_async_suv_pending, ready_key)
                    # Guarantee cached SUV/volume metrics are fresh for the final settled mask
                    try invalidate_suv_for_lesion(lid_i, tp_i) catch; end
                    t_cache = ln_mode_i ? ln_centroids_cache : lesion_centroids_cache

                    centroid_found = false
                    if mvol_i isa AbstractArray{<:Any, 3}
                        try
                            centroid_found = _compute_lesion_centroid_fast!(t_cache, mvol_i, tp_i, lid_i)
                        catch; end
                    end
                    if !centroid_found
                        entry = lock(_tp_cache_lock) do
                            haskey(tp_data_cache, tp_i) ? tp_data_cache[tp_i] : nothing
                        end
                        if entry !== nothing
                            try
                                m = ln_mode_i ? (entry.anat_i16 !== nothing ? entry.anat_i16 : entry.anatomy) : entry.mask_i16
                                if m !== nothing
                                    centroid_found = _compute_lesion_centroid_fast!(t_cache, m, tp_i, lid_i)
                                end
                            catch; end
                        end
                    end

                    # Fast O(1) centroid-based organ mapping lookup from atlas (avoids another 85M-voxel scan)
                    if !ln_mode_i && centroid_found
                        try
                            # Use per-TP anatomy atlas and label map for MRI TPs (prostate zones)
                            tp_entry_anat = lock(_tp_cache_lock) do
                                get(tp_data_cache, tp_i, nothing)
                            end
                            is_mri_tp_i = uppercase(get(tp_modalities, tp_i, "")) in ("T2", "MRI", "MR", "T1", "ADC", "DWI", "DCE", "DYNAMIC", "PROSTATE")
                            atlas = if tp_entry_anat !== nothing && tp_entry_anat.anatomy !== nothing
                                tp_entry_anat.anatomy
                            elseif !is_mri_tp_i
                                global_ts_atlas[]   # CT atlas fallback only for non-MRI TPs
                            else
                                nothing  # MRI TPs must NOT use CT atlas
                            end
                            ts_nm = get(anatomy_labels_cache, tp_i, global_ts_names[])
                            if atlas !== nothing && ts_nm !== nothing && haskey(lesion_centroids_cache, (tp_i, lid_i))
                                centroid = lesion_centroids_cache[(tp_i, lid_i)]
                                sx = clamp(centroid[1], 1, size(atlas, 1))
                                sy = clamp(centroid[2], 1, size(atlas, 2))
                                sz = clamp(centroid[3], 1, size(atlas, 3))
                                anat_val = Int(atlas[sx, sy, sz])
                                if anat_val > 0 && haskey(ts_nm, anat_val)
                                    organ_name = ts_nm[anat_val]
                                    existing = get(global_organ_mapping[], lid_i, "")
                                    if isempty(existing) || existing == "Unknown"
                                        global_organ_mapping[][lid_i] = organ_name
                                        try organ_mapping_updated[] = (lid_i, organ_name) catch; end
                                    end
                                end
                            end
                        catch; end
                    end

                    # Auto-propagate newly created/painted lesion across subsequent TPs via OrganHeatLesionTracker
                    if !ln_mode_i && centroid_found && !isempty(h5_path_ref[]) && isfile(h5_path_ref[])
                        try
                            entry = lock(_tp_cache_lock) do
                                haskey(tp_data_cache, tp_i) ? tp_data_cache[tp_i] : nothing
                            end
                            if entry !== nothing && entry.mask_i16 !== nothing
                                MedEye3d.OrganHeatLesionTracker.async_propagate_new_lesion!(
                                    h5_path_ref[], tp_i, lid_i, entry.mask_i16;
                                    on_complete=(msg) -> begin
                                        println("[OrganHeatTracker] $msg")
                                    end
                                )
                            end
                        catch err
                            @debug "Async organ heat propagation: $err"
                        end
                    end
                    # Notify metadata window to recompute and apply SUV / volume metrics for the modified lesion
                    try
                        lesion_metrics_updated[] = (tp_i, lid_i)
                    catch; end
                end
            finally
                _async_suv_worker_running[] = false
            end
        end
    end
end
const global_bone_atlas = Ref{Any}(nothing)
const global_organ_mapping = Ref{Dict{Int,String}}(Dict{Int,String}())  # lesion_id -> TS organ name (from map_lesions_to_organs)
const organ_mapping_updated = Observable(Tuple{Int,String}((0, "")))  # fires (lesion_id, organ_name) after paint-based mapping
const lesion_metrics_updated = Observable(Tuple{Int,Int}((0, -1)))  # fires (tp_idx, lesion_id) after mask modification debounces
const current_tp_index = Ref(0)
const tp_labels = Dict{Int, String}()  # tp_index -> display label (e.g. "PET TP0")
const tp_descriptions = Dict{Int, String}() # tp_index -> radiological description (German)
const tp_english_descriptions = Dict{Int, String}() # tp_index -> English radiological description

# PET volume per TP for SUV computation: tp_index -> 3D Float32 array (axial orientation, Y-reversed)
const pet_volumes_cache = Dict{Int, Array{Float32, 3}}()
# TotalSegmentator atlas + names for background SUV reference organs
const global_ts_atlas = Ref{Any}(nothing)          # 3D UInt8/Int array (axial, Y-reversed)
const global_ts_names = Ref{Dict{Int,String}}(Dict{Int,String}())  # TS label -> organ name
# Patient identification
const patient_id = Ref{String}("")
# Path to preprocessed HDF5 file (single source of truth for JSON metadata)
const h5_path_ref = Ref{String}("")
# Study modalities per TP: tp_index -> "PET" or "SPECT"
const tp_modalities = Dict{Int, String}()
# Current PET/CT blend weight (0.0=CT only, 1.0=full PET overlay)
const current_pet_blend = Ref(1.0f0)
# Total axial slices for edge-slice artefact detection
const volume_z_size = Ref(0)
# Per-TP anatomy labels: tp_index → Dict{Int,String} for cursor readout
const anatomy_labels_cache = Dict{Int, Dict{Int,String}}()
# Per-TP segment / lesion names from HDF5 scene hierarchy: tp_index -> Dict{Int, String}(lesion_id -> original_name)
const tp_segment_names = Dict{Int, Dict{Int, String}}()
# Per-TP organ mapping: tp_index -> Dict{Int, String}(lesion_id -> organ_name)
const tp_organ_mapping = Dict{Int, Dict{Int, String}}()

export tp_data_cache, _tp_cache_lock, _hdf5_io_lock, bone_subsegments_cache, lesion_centroids_cache, global_bone_atlas, global_organ_mapping, current_tp_index, tp_labels, tp_descriptions, tp_english_descriptions
export _m2_crosshair_sync, compare_mode, compare_right_tp, tp_switched, get_node_name_for_tp, tp_node_names, _m2_reference_tp
export pet_volumes_cache, global_ts_atlas, global_ts_names, patient_id, h5_path_ref, tp_modalities, volume_z_size, anatomy_labels_cache, tp_segment_names, tp_organ_mapping
export organ_mapping_updated, lesion_metrics_updated

const _ai_mask_backups = Dict{Tuple{Int, Int}, Any}()  # (tp_idx, lesion_id) -> original mask voxels
const _ai_anatomy_backups = Dict{Tuple{Int, Int}, Any}()  # (tp_idx, anat_id) -> original anatomy voxels
const _ai_slice_backups = Dict{Tuple{Int, Bool, Int, Int}, Matrix{Int16}}()  # (tp_idx, is_ln, eff_dim, cur_slice) -> original 2D slice

function ensure_ai_slice_backup!(tp_idx::Int, is_ln::Bool, eff_dim::Int, cur_slice::Int)
    key = (tp_idx, is_ln, eff_dim, cur_slice)
    haskey(_ai_slice_backups, key) && return nothing
    entry = lock(_tp_cache_lock) do
        haskey(tp_data_cache, tp_idx) ? tp_data_cache[tp_idx] : nothing
    end
    entry === nothing && return nothing
    vol = is_ln ? (entry.anat_i16 !== nothing ? entry.anat_i16 : entry.anatomy) : entry.mask_i16
    vol === nothing && return nothing
    if cur_slice >= 1 && cur_slice <= size(vol, eff_dim)
        sl_view = selectdim(vol, eff_dim, cur_slice)
        bak = Matrix{Int16}(undef, size(sl_view))
        @inbounds for j in axes(sl_view, 2), i in axes(sl_view, 1)
            bak[i, j] = round(Int16, sl_view[i, j])
        end
        _ai_slice_backups[key] = bak
    end
    return nothing
end

function _infer_panel_eff_dim(stateObject)::Int
    try
        for scrDat in stateObject.onScrollData.dataToScroll
            if scrDat.dat isa PermutedDimsArray
                # Sagittal wraps (2,3,1) or (3,2,1) -> scrolls X (dim 1); Coronal wraps (1,3,2) -> scrolls Y (dim 2)
                s1 = size(scrDat.dat, 1)
                s3 = size(scrDat.dat, 3)
                p_vol = parent(scrDat.dat)
                if s3 == size(p_vol, 1) && s3 != size(p_vol, 2)
                    return 1
                elseif s3 == size(p_vol, 2) && s3 != size(p_vol, 1)
                    return 2
                elseif s1 != size(p_vol, 1)
                    return 1
                else
                    return 2
                end
            end
        end
        return Int(stateObject.onScrollData.dimensionToScroll)
    catch
        return 3
    end
end

function ensure_ai_mask_backup!(lesion_id::Int, tp_idx::Int, stateObject=nothing, eff_dim::Int=0)
    if stateObject !== nothing
        edim = eff_dim > 0 ? eff_dim : _infer_panel_eff_dim(stateObject)
        ensure_ai_slice_backup!(tp_idx, false, edim, stateObject.currentDisplayedSlice)
        return nothing
    end
    lesion_id <= 0 && return nothing
    if !haskey(_ai_mask_backups, (tp_idx, lesion_id))
        entry = lock(_tp_cache_lock) do
            haskey(tp_data_cache, tp_idx) ? tp_data_cache[tp_idx] : nothing
        end
        if entry !== nothing && entry.mask_i16 !== nothing
            vox = findall(==(Int16(lesion_id)), entry.mask_i16)
            _ai_mask_backups[(tp_idx, lesion_id)] = vox
        end
    end
    return nothing
end

function ensure_ai_anatomy_backup!(anat_id::Int, tp_idx::Int, stateObject=nothing, eff_dim::Int=0)
    if stateObject !== nothing
        edim = eff_dim > 0 ? eff_dim : _infer_panel_eff_dim(stateObject)
        ensure_ai_slice_backup!(tp_idx, true, edim, stateObject.currentDisplayedSlice)
        return nothing
    end
    anat_id <= 0 && return nothing
    if !haskey(_ai_anatomy_backups, (tp_idx, anat_id))
        entry = lock(_tp_cache_lock) do
            haskey(tp_data_cache, tp_idx) ? tp_data_cache[tp_idx] : nothing
        end
        if entry !== nothing
            anat_vol = entry.anat_i16 !== nothing ? entry.anat_i16 : entry.anatomy
            if anat_vol !== nothing
                vox = findall(x -> Int(x) == anat_id, anat_vol)
                _ai_anatomy_backups[(tp_idx, anat_id)] = vox
            end
        end
    end
    return nothing
end

function mark_expert_edit!(lesion_id::Int)
    lesion_id <= 0 && return nothing
    try
        LMW = _get_lmw()
        if LMW !== nothing
            db = LMW.get_active_lesion_db()
            k = string(lesion_id)
            if haskey(db, k)
                db[k]["SegmentationOrigin"] = "EXPERT_CORRECTION"
                db[k]["has_expert_edits"] = true
            end
        end
    catch; end
    return nothing
end

function _restore_from_slice_backups!(vol_i16::AbstractArray{Int16, 3}, tp_idx::Int, is_ln::Bool, lid::Int)::Bool
    restored_any = false
    lid_i16 = Int16(lid)
    for ((t, ln_flag, edim, sl), orig_sl) in _ai_slice_backups
        if t == tp_idx && ln_flag == is_ln && sl >= 1 && sl <= size(vol_i16, edim)
            sl_view = selectdim(vol_i16, edim, sl)
            if size(sl_view) == size(orig_sl)
                @inbounds for j in axes(sl_view, 2), i in axes(sl_view, 1)
                    if orig_sl[i, j] == lid_i16
                        sl_view[i, j] = lid_i16
                    elseif sl_view[i, j] == lid_i16
                        sl_view[i, j] = orig_sl[i, j]
                    end
                end
                restored_any = true
            end
        end
    end
    return restored_any
end

function reactToRevertToAI(data::MakieEvents.RevertToAIEvent, stateObjects::Vector{StateDataFields})
    lid = data.lesion_id
    tp_idx = data.tp_index
    lid <= 0 && return nothing
    entry = lock(_tp_cache_lock) do
        haskey(tp_data_cache, tp_idx) ? tp_data_cache[tp_idx] : nothing
    end
    entry === nothing && return nothing

    if lymph_node_validation_mode[]
        anat_i16 = entry.anat_i16
        anat_i16 === nothing && return nothing
        orig_vox = get(_ai_anatomy_backups, (tp_idx, lid), nothing)
        slice_restored = false
        if orig_vox === nothing
            slice_restored = _restore_from_slice_backups!(anat_i16, tp_idx, true, lid)
        end
        if orig_vox === nothing && !slice_restored
            h5_path = !isempty(h5_save_path_ref[]) ? h5_save_path_ref[] : h5_path_ref[]
            studies_list = studies_ref[]
            if !isempty(h5_path) && isfile(h5_path) && tp_idx >= 0 && tp_idx < length(studies_list)
                study = studies_list[tp_idx + 1]
                tfm_fname = study[8]
                group = tfm_fname == "" ? "BASELINE" : "TFM_" * tfm_fname
                try
                    lock(_hdf5_io_lock) do
                        HDF5.h5open(h5_path, "r") do h5_file
                            for cand in ["$group/max_anatomy.nii.gz", "ATLAS/max_anatomy", "BASELINE/max_anatomy.nii.gz"]
                                if haskey(h5_file, cand)
                                    raw_a = read(h5_file[cand])
                                    is_pf = haskey(h5_file, "_meta_/preflipped") && read(h5_file["_meta_/preflipped"]) == 1
                                    base_a = !is_pf ? reverse(raw_a, dims=2) : raw_a
                                    orig_vox = findall(x -> round(Int, x) == lid, base_a)
                                    _ai_anatomy_backups[(tp_idx, lid)] = orig_vox
                                    break
                                end
                            end
                        end
                    end
                catch e
                    @warn "Failed to read original AI anatomy from HDF5 for RevertToAI: $e"
                end
            end
        end
        if orig_vox !== nothing || slice_restored
            if orig_vox !== nothing
                cur_coords = findall(==(Int16(lid)), anat_i16)
                all_c = union(Set(cur_coords), Set([c for c in orig_vox if checkbounds(Bool, anat_i16, c)]))
                pre_changes = Tuple{CartesianIndex{3}, Int16}[(c, Int16(anat_i16[c])) for c in all_c]
                if !isempty(pre_changes)
                    push_mask_sparse_undo!("Revert to AI Anatomy (lesion $lid)", tp_idx, lid, true, anat_i16, pre_changes, stateObjects; revert_recorder=false)
                end
                anat_i16[anat_i16 .== Int16(lid)] .= Int16(0)
                for idx in orig_vox
                    if checkbounds(Bool, anat_i16, idx)
                        anat_i16[idx] = Int16(lid)
                    end
                end
            end
            if entry.anatomy !== nothing && entry.anatomy !== anat_i16
                entry.anatomy .= UInt16.(max.(0, anat_i16))
            end
            mark_tp_anatomy_dirty!(tp_idx)
            invalidate_and_recompute_lesion_metrics_async!(lid, tp_idx, anat_i16)
            for (pi, st) in enumerate(stateObjects)
                try
                    _force_texture_upload!(stateObjects, pi)
                catch
                    st.isSliceChanged = true
                end
            end
        end
        return nothing
    end

    mask_i16 = entry.mask_i16
    mask_i16 === nothing && return nothing

    orig_vox = get(_ai_mask_backups, (tp_idx, lid), nothing)
    slice_restored = false
    if orig_vox === nothing
        slice_restored = _restore_from_slice_backups!(mask_i16, tp_idx, false, lid)
    end
    if orig_vox === nothing && !slice_restored
        # Fallback: load original unedited mask from HDF5 (non-_expert dataset)
        h5_path = !isempty(h5_save_path_ref[]) ? h5_save_path_ref[] : h5_path_ref[]
        studies_list = studies_ref[]
        if !isempty(h5_path) && isfile(h5_path) && tp_idx >= 0 && tp_idx < length(studies_list)
            study = studies_list[tp_idx + 1]
            mask_fname = study[6]
            tfm_fname = study[8]
            group = tfm_fname == "" ? "BASELINE" : "TFM_" * tfm_fname
            try
                lock(_hdf5_io_lock) do
                    HDF5.h5open(h5_path, "r") do h5_file
                        if haskey(h5_file, "$group/$mask_fname")
                            raw_m = read(h5_file["$group/$mask_fname"])
                            is_pf = haskey(h5_file, "_meta_/preflipped") && read(h5_file["_meta_/preflipped"]) == 1
                            base_m = !is_pf ? reverse(raw_m, dims=2) : raw_m
                            orig_vox = findall(x -> round(Int, x) == lid, base_m)
                            _ai_mask_backups[(tp_idx, lid)] = orig_vox
                        end
                    end
                end
            catch e
                @warn "Failed to read original AI mask from HDF5 for RevertToAI: $e"
            end
        end
    end

    if orig_vox !== nothing || slice_restored
        if orig_vox !== nothing
            cur_coords = findall(==(Int16(lid)), mask_i16)
            all_c = union(Set(cur_coords), Set([c for c in orig_vox if checkbounds(Bool, mask_i16, c)]))
            pre_changes = Tuple{CartesianIndex{3}, Int16}[(c, Int16(mask_i16[c])) for c in all_c]
            if !isempty(pre_changes)
                push_mask_sparse_undo!("Revert to AI (lesion $lid)", tp_idx, lid, false, mask_i16, pre_changes, stateObjects; revert_recorder=false)
            end
            mask_i16[mask_i16 .== Int16(lid)] .= Int16(0)
            for idx in orig_vox
                if checkbounds(Bool, mask_i16, idx)
                    mask_i16[idx] = Int16(lid)
                end
            end
        end
        if entry.mask !== nothing && entry.mask !== mask_i16
            if entry.mask isa Array{Int8, 3}
                entry.mask .= clamp.(mask_i16, Int8(-128), Int8(127))
            else
                entry.mask .= mask_i16
            end
        end
        mark_tp_mask_dirty!(tp_idx)
        invalidate_and_recompute_lesion_metrics_async!(lid, tp_idx, mask_i16)
        for (pi, st) in enumerate(stateObjects)
            try
                _force_texture_upload!(stateObjects, pi)
            catch
                st.isSliceChanged = true
            end
        end
    end
    return nothing
end

function reactToSetLNValidationMode(data::MakieEvents.SetLNValidationModeEvent, stateObjects::Vector{StateDataFields})
    lymph_node_validation_mode[] = data.active
    _anatomy_active[] = data.active
    _lesion_active[] = !data.active
    is_single_lesion_mode[] = true
    for (idx, stateObject) in enumerate(stateObjects)
        is_right = compare_mode[] && idx in (5, 6, 7, 8, 9)
        panel_tp = is_right ? compare_right_tp[] : current_tp_index[]
        for textSpec in stateObject.mainForDisplayObjects.listOfTextSpecifications
            if data.active
                if textSpec.name == "Anatomy"
                    textSpec.isVisible = true
                    textSpec.isEditable = true
                    if textSpec.maskContribution <= 0.05f0
                        textSpec.maskContribution = 0.5f0
                    end
                elseif textSpec.name == "Mask" || textSpec.name == "segmentation" || textSpec.name == "Bone_Overlay"
                    textSpec.isVisible = false
                end
            else
                if textSpec.name == "Anatomy"
                    textSpec.isVisible = false
                    T_mm = eltype(textSpec.minAndMaxValue)
                    textSpec.minAndMaxValue = T_mm.([1, ANATOMY_MAX_LABEL_ID])
                elseif textSpec.name == "Mask" || textSpec.name == "segmentation"
                    textSpec.isVisible = true
                end
            end
            if stateObject.mainForDisplayObjects.vulkanPipelineState !== nothing
                stateObject.mainForDisplayObjects.vulkanPipelineState.ubo_dirty = true
            end
        end
        for textSpec in stateObject.mainForDisplayObjects.listOfTextSpecifications
            if data.active && textSpec.name == "Anatomy"
                stateObject.textureToModifyVec = [textSpec]
                break
            elseif !data.active && (textSpec.name == "Mask" || textSpec.name == "segmentation")
                stateObject.textureToModifyVec = [textSpec]
                break
            end
        end
        stateObject.isSliceChanged = true
    end
    if current_active_lesion_id[] > 0
        reactToSyncLesion(SyncLesionEvent(current_active_lesion_id[], true), stateObjects)
    end
    return nothing
end

function auto_advance_after_decision!()
    try
        LMW = _get_lmw()
        if LMW !== nothing && isdefined(LMW, :_lmw_observables)
            obs = LMW._lmw_observables
            if haskey(obs, :btn_next_unreviewed)
                btn = obs[:btn_next_unreviewed]
                btn.clicks[] = btn.clicks[] + 1
            end
        end
    catch; end
    return nothing
end

export ensure_ai_mask_backup!, ensure_ai_anatomy_backup!, mark_expert_edit!, reactToRevertToAI, reactToSetLNValidationMode, auto_advance_after_decision!


function reactToChangeTimePoint(data::ChangeTimePointEvent, stateObjects::Vector{StateDataFields})
    t_total = time_ns()
    # Flush any modified masks before changing timepoint or evicting
    if !isempty(dirty_mask_tps) || !isempty(dirty_anatomy_tps); Threads.@spawn flush_all_dirty_masks!(); end
    if isempty(tp_labels)
        @debug "No TP labels loaded. TP navigation disabled."
        return
    end
    
    # Get sorted TP indices
    tp_indices = sort(collect(keys(tp_labels)))
    num_tps = length(tp_indices)
    
    # Save current TP measurements before switching
    try
        if _measurement_dirty[] && _main_obj_ref[] !== nothing
            save_measurements_to_h5()
            _measurement_dirty[] = false
        end
    catch; end
    
    # Find current position in the sorted list
    cur_pos = findfirst(==(current_tp_index[]), tp_indices)
    if cur_pos === nothing
        cur_pos = 1  # default to first TP if current index not found
    end
    
    # Calculate new position with wrapping
    new_pos = mod1(cur_pos + data.change, num_tps)
    new_tp = tp_indices[new_pos]
    current_tp_index[] = new_tp
    
    # Load measurements for the new time point
    try
        if _main_obj_ref[] !== nothing
            load_measurements_from_h5!(new_tp, _main_obj_ref[])
        end
    catch; end
    
    # Reload diffusivity tensor for new TP (GPU re-upload if heat state exists)
    try
        reload_heatgdt_diffusivity_for_tp!(new_tp)
    catch e
        @warn "[HeatDiffusion] Diffusivity reload on TP switch failed" exception=(e, catch_backtrace())
    end
    
    label = get(tp_labels, new_tp, "TP $new_tp")
    @debug "TP Navigation: switching to $label (index=$new_tp)"
    
    if compare_mode[]
        # Compare mode: load current TP into left panel (1), next TP into right panel (5)
        t_load = @elapsed begin
            entry_left = get_or_load_tp_data(new_tp)
        end
        if DEBUG_VERBOSE[]; println("  [BENCH] get_or_load_tp_data(left): $(round(t_load, digits=3))s"); flush(stdout); end
        
        t_panel_left = @elapsed begin
            if entry_left !== nothing
                for i in 1:min(4, length(stateObjects))
                    _load_tp_from_entry!(stateObjects, entry_left, i)
                end
            end
        end
        if DEBUG_VERBOSE[]; println("  [BENCH] _load_tp_from_entry!(left): $(round(t_panel_left*1000, digits=1))ms"); flush(stdout); end
        
        if mri_compare_mode[]
            if current_active_lesion_id[] > 0
                lid_cmp = _clamp_lid_for_tp(current_active_lesion_id[], new_tp)
                reactToSyncLesion(SyncLesionEvent(lid_cmp), stateObjects)
            end
            _update_quad_layout_for_modality!(stateObjects, new_tp)
        else
            # Right panel: next TP chronologically
if _m2_reference_tp[] == -1
    next_pos = new_pos < num_tps ? new_pos + 1 : 1
    right_tp = tp_indices[next_pos]
elseif _m2_reference_tp[] == 0
    right_tp = tp_indices[1]
else
    right_tp = _m2_reference_tp[]
end
                    # right_tp assigned above
            compare_right_tp[] = right_tp
            
            t_load_r = @elapsed begin
                entry_right = get_or_load_tp_data(right_tp)
            end
            if DEBUG_VERBOSE[]; println("  [BENCH] get_or_load_tp_data(right): $(round(t_load_r, digits=3))s"); flush(stdout); end
            
            t_panel_right = @elapsed begin
                if entry_right !== nothing
                    _load_tp_from_entry!(stateObjects, entry_right, 5)
                    if length(stateObjects) >= 9
                        for p in 6:9
                            _load_tp_from_entry!(stateObjects, entry_right, p)
                        end
                        stateObjects[6].currentDisplayedSlice = max(1, stateObjects[1].currentDisplayedSlice)
                        stateObjects[7].currentDisplayedSlice = max(1, stateObjects[2].currentDisplayedSlice)
                        stateObjects[8].currentDisplayedSlice = max(1, stateObjects[3].currentDisplayedSlice)
                        stateObjects[9].currentDisplayedSlice = max(1, stateObjects[4].currentDisplayedSlice)
                        for p in 6:9
                            stateObjects[p].isSliceChanged = true
                            _force_texture_upload!(stateObjects, p)
                        end
                    end
                end
            end
            if DEBUG_VERBOSE[]; println("  [BENCH] _load_tp_from_entry!(right): $(round(t_panel_right*1000, digits=1))ms"); flush(stdout); end
            
            # Skip initial per-panel reactToScroll — reactToSyncLesion below covers [1, 5]
            if DEBUG_VERBOSE[]; println("  [BENCH] skipping redundant initial scroll in compare mode"); flush(stdout); end
            
            # Re-apply bone overlay for active lesion after TP data replacement
            if current_active_lesion_id[] > 0
                lid_cmp = _clamp_lid_for_tp(current_active_lesion_id[], new_tp)
                reactToSyncLesion(SyncLesionEvent(lid_cmp), stateObjects)
            end
            
            right_label = get(tp_labels, right_tp, "TP $right_tp")
            @debug "Compare: Left=$label, Right=$right_label"
        end
    else
        # Normal mode: load current TP into all panels
        t_load = @elapsed begin
        entry = get_or_load_tp_data(new_tp)
        end
        if DEBUG_VERBOSE[]; println("  [BENCH] get_or_load_tp_data: $(round(t_load*1000, digits=1))ms (cached=$(haskey(tp_data_cache, new_tp)))"); flush(stdout); end
        
        if entry !== nothing
            t_panels = @elapsed begin
                for i in [1, 2, 3, 4]
                    if i <= length(stateObjects)
                        _load_tp_from_entry!(stateObjects, entry, i)
                    end
                end
                if length(stateObjects) >= 5
                    _load_tp_from_entry!(stateObjects, entry, 5)
                end
            end
            if DEBUG_VERBOSE[]; println("  [BENCH] _load_tp_from_entry! completed, skipping redundant initial scroll"); flush(stdout); end
            
            # Re-apply bone overlay + navigate to active lesion (or lesion 1 if none)
            empty!(last_bone_overlay_indices)
            t_bone_overlay = @elapsed begin
                lid = current_active_lesion_id[] > 0 ? current_active_lesion_id[] : 1
                lid = _clamp_lid_for_tp(lid, new_tp)
                try
                    reactToSyncLesion(SyncLesionEvent(lid), stateObjects)
                    @debug "Synced to Lesion $lid for $label"
                catch e
                    @debug "WARNING: Failed to sync Lesion $lid on TP change: $e"
                end
            end
            if DEBUG_VERBOSE[]; println("  [BENCH] bone overlay (reactToSyncLesion): $(round(t_bone_overlay*1000, digits=1))ms"); flush(stdout); end
            # Hide/show Panel 2 (PET-only) based on modality
            if !compare_mode[]
                _update_quad_layout_for_modality!(stateObjects, new_tp)
            end
        end
    end
    # Sliding window: preload adjacent TPs (current ± 1), evict distant ones
    if io_channel[] !== nothing
        try
            neighbors = Int[]
            prev_pos = mod1(new_pos - 1, num_tps)
            next_pos_n = mod1(new_pos + 1, num_tps)
            push!(neighbors, tp_indices[prev_pos])
            push!(neighbors, tp_indices[next_pos_n])
            filter!(tp -> !lock(_tp_cache_lock) do; haskey(tp_data_cache, tp); end, neighbors)
            
            # Evict TPs that are far from current (keep current ± 1 only)
            keep_set = Set{Int}([new_tp, tp_indices[prev_pos], tp_indices[next_pos_n]])
            if compare_mode[] && compare_right_tp[] >= 0
                push!(keep_set, compare_right_tp[])
            end
            if mri_compare_mode[]
                for mtp in mri_compare_tps
                    push!(keep_set, mtp)
                end
            end
            evict_tps = filter(tp -> !in(tp, keep_set), lock(_tp_cache_lock) do; collect(keys(tp_data_cache)); end)
            
            if !isempty(neighbors) || !isempty(evict_tps)
                put!(io_channel[], EvictAndPreloadMessage(evict_tps, neighbors))
            end
        catch; end
    end
    
    # SUV precompute + CT Docker preload: fire-and-forget in background (non-blocking)
    let tp_for_bg = new_tp, label_for_bg = label
        Threads.@spawn begin
            try
                LMW = _get_lmw()
                cached_entry = lock(_tp_cache_lock) do
                    haskey(tp_data_cache, tp_for_bg) ? tp_data_cache[tp_for_bg] : nothing
                end
                if LMW !== nothing && cached_entry !== nothing
                    unique_ids = Set{Int}()
                    for v in cached_entry.mask
                        iv = Int(v)
                        iv > 0 && push!(unique_ids, iv)
                    end
                    if isdefined(LMW, :precompute_all_suv_metrics!) && cached_entry.pet !== nothing
                        try LMW.precompute_all_suv_metrics!(cached_entry.pet, cached_entry.mask, tp_for_bg) catch; end
                    end
                    for lid in unique_ids
                        key = (tp_for_bg, lid)
                        !haskey(LMW._lesion_suv_cache, key) && 
                            try LMW._lesion_suv_cache[key] = LMW.compute_lesion_suv_string(lid, tp_for_bg) catch; end
                    end
                    @debug "  [BG] SUV precomputed for $(length(unique_ids)) lesions"
                end
            catch; end
            
            try
                ct_vol = lock(_tp_cache_lock) do
                    haskey(tp_data_cache, tp_for_bg) ? tp_data_cache[tp_for_bg].ct : nothing
                end
                if ct_vol !== nothing
                    InferenceClient.preload_ct_for_nninteractive(Array{Float32,3}(ct_vol))
                    @debug "[BG] CT preload initiated for $label_for_bg"
                end
            catch; end
        end
    end
    
    t_total_ms = (time_ns() - t_total) / 1e6
    @info "[BENCH] Next/Prev TP Total: $(round(t_total_ms, digits=1))ms"
    tp_switched[] = tp_switched[] + 1
end

function reactToSetTimePoint(data::SetTimePointEvent, stateObjects::Vector{StateDataFields})
    t_total = time_ns()
    if !isempty(dirty_mask_tps) || !isempty(dirty_anatomy_tps) || !isempty(dirty_bone_subsegs); Threads.@spawn flush_all_dirty_masks!(); end
    # Save measurements before TP switch
    try
        if _measurement_dirty[] && _main_obj_ref[] !== nothing
            save_measurements_to_h5()
            _measurement_dirty[] = false
        end
    catch; end
    if isempty(tp_labels)
        @debug "No TP labels loaded. TP navigation disabled."
        return
    end

    tp_indices = sort(collect(keys(tp_labels)))
    num_tps = length(tp_indices)
    target_tp = data.tp_index
    if !haskey(tp_labels, target_tp)
        @debug "Target TP $target_tp not found in loaded labels. Skipping."
        return
    end

    target_pos = findfirst(==(target_tp), tp_indices)
    target_pos = target_pos === nothing ? 1 : target_pos

    if !compare_mode[] && data.panel == 5
        reactToCompareTimePoints(CompareTimePointsEvent(true), stateObjects)
    end

    if compare_mode[]
        if data.panel == 5
            # Set Right panel (panel 5)
            right_tp = target_tp
            compare_right_tp[] = right_tp
            right_label = get(tp_labels, right_tp, "TP $right_tp")
            @debug "Compare: setting Right to $right_label (index=$right_tp)"
            
            entry_right = get_or_load_tp_data(right_tp)
            if entry_right !== nothing && length(stateObjects) >= 5
                _load_tp_from_entry!(stateObjects, entry_right, 5)
                # Keep panel 5 aligned with panel 1
                stateObjects[5].onScrollData.dimensionToScroll = stateObjects[1].onScrollData.dimensionToScroll
                stateObjects[5].currentDisplayedSlice = stateObjects[1].currentDisplayedSlice
                stateObjects[5].calcDimsStruct.zoom = stateObjects[1].calcDimsStruct.zoom
                stateObjects[5].calcDimsStruct.panX = stateObjects[1].calcDimsStruct.panX
                stateObjects[5].calcDimsStruct.panY = stateObjects[1].calcDimsStruct.panY
                if !_is_m2_window_active()
                    updateQuadVertices!(stateObjects[5], :RightHalf)
                end
                stateObjects[5].isSliceChanged = true
                _force_texture_upload!(stateObjects, 5)
                if stateObjects[5].mainForDisplayObjects.vulkanPipelineState !== nothing
                    stateObjects[5].mainForDisplayObjects.vulkanPipelineState.ubo_dirty = true
                end
                if length(stateObjects) >= 9 && !mri_compare_mode[]
                    for p in 6:9
                        _load_tp_from_entry!(stateObjects, entry_right, p)
                        stateObjects[p].isSliceChanged = true
                        _force_texture_upload!(stateObjects, p)
                        if stateObjects[p].mainForDisplayObjects.vulkanPipelineState !== nothing
                            stateObjects[p].mainForDisplayObjects.vulkanPipelineState.ubo_dirty = true
                        end
                    end
                end
            end
            
            if current_active_lesion_id[] > 0
                lid_cmp = _clamp_lid_for_tp(current_active_lesion_id[], target_tp)
                try reactToSyncLesion(SyncLesionEvent(lid_cmp), stateObjects) catch; end
            end
        else
            # Set Left panel (panels 1..4)
            left_tp = target_tp
            current_tp_index[] = left_tp
            left_label = get(tp_labels, left_tp, "TP $left_tp")
            @debug "Compare: setting Left to $left_label (index=$left_tp)"
            
            entry_left = get_or_load_tp_data(left_tp)
            if entry_left !== nothing && length(stateObjects) >= 1
                for p in 1:min(4, length(stateObjects))
                    _load_tp_from_entry!(stateObjects, entry_left, p)
                    stateObjects[p].isSliceChanged = true
                    _force_texture_upload!(stateObjects, p)
                    if stateObjects[p].mainForDisplayObjects.vulkanPipelineState !== nothing
                        stateObjects[p].mainForDisplayObjects.vulkanPipelineState.ubo_dirty = true
                    end
                end
                if !_is_m2_window_active()
                    updateQuadVertices!(stateObjects[1], :LeftHalf)
                    updateQuadVertices!(stateObjects[2], :Hidden)
                    updateQuadVertices!(stateObjects[3], :Hidden)
                    updateQuadVertices!(stateObjects[4], :Hidden)
                else
                    _update_quad_layout_for_modality!(stateObjects, left_tp)
                end
            end
            
            if current_active_lesion_id[] > 0
                lid_cmp = _clamp_lid_for_tp(current_active_lesion_id[], left_tp)
                try reactToSyncLesion(SyncLesionEvent(lid_cmp), stateObjects) catch; end
            end
        end
    else
        # Single mode: load target_tp into all panels
        current_tp_index[] = target_tp
        # Load measurements for the new time point
        try
            if _main_obj_ref[] !== nothing
                load_measurements_from_h5!(target_tp, _main_obj_ref[])
            end
        catch; end
        label = get(tp_labels, target_tp, "TP $target_tp")
        @debug "TP Navigation: switching to $label (index=$target_tp)"
        
        entry = get_or_load_tp_data(target_tp)
        if entry !== nothing
            for i in 1:min(4, length(stateObjects))
                _load_tp_from_entry!(stateObjects, entry, i)
            end
            if length(stateObjects) >= 5
                _load_tp_from_entry!(stateObjects, entry, 5)
            end
            
            empty!(last_bone_overlay_indices)
            lid = current_active_lesion_id[] > 0 ? current_active_lesion_id[] : 1
            lid = _clamp_lid_for_tp(lid, target_tp)
            try
                reactToSyncLesion(SyncLesionEvent(lid), stateObjects)
                @debug "Synced to Lesion $lid for $label"
            catch e
                @debug "WARNING: Failed to sync Lesion $lid on TP set: $e"
            end
            # Hide/show Panel 2 (PET-only) based on modality
            if !compare_mode[]
                _update_quad_layout_for_modality!(stateObjects, target_tp)
            end
            
            # Immediately upload textures to GPU for active panels
            for p in 1:min(5, length(stateObjects))
                if stateObjects[p].calcDimsStruct.mainQuadVertSize > 0 && !all(iszero, stateObjects[p].calcDimsStruct.mainImageQuadVert)
                    stateObjects[p].isSliceChanged = true
                    _force_texture_upload!(stateObjects, p)
                    if stateObjects[p].mainForDisplayObjects.vulkanPipelineState !== nothing
                        stateObjects[p].mainForDisplayObjects.vulkanPipelineState.ubo_dirty = true
                    end
                end
            end
        end
    end

    # Sliding window: preload adjacent TPs (current ± 1), evict distant ones
    if io_channel[] !== nothing
        try
            neighbors = Int[]
            prev_pos = mod1(target_pos - 1, num_tps)
            next_pos_n = mod1(target_pos + 1, num_tps)
            push!(neighbors, tp_indices[prev_pos])
            push!(neighbors, tp_indices[next_pos_n])
            filter!(tp -> !lock(_tp_cache_lock) do; haskey(tp_data_cache, tp); end, neighbors)
            
            keep_set = Set{Int}([target_tp, tp_indices[prev_pos], tp_indices[next_pos_n]])
            if compare_mode[] && compare_right_tp[] >= 0
                push!(keep_set, compare_right_tp[])
            end
            if mri_compare_mode[]
                for mtp in mri_compare_tps
                    push!(keep_set, mtp)
                end
            end
            evict_tps = filter(tp -> !in(tp, keep_set), lock(_tp_cache_lock) do; collect(keys(tp_data_cache)); end)
            
            if !isempty(neighbors) || !isempty(evict_tps)
                put!(io_channel[], EvictAndPreloadMessage(evict_tps, neighbors))
            end
        catch; end
    end

    # Background SUV precompute & CT Docker preload
    let tp_for_bg = target_tp, label_for_bg = get(tp_labels, target_tp, "TP $target_tp")
        Threads.@spawn begin
            try
                LMW = _get_lmw()
                cached_entry = lock(_tp_cache_lock) do
                    haskey(tp_data_cache, tp_for_bg) ? tp_data_cache[tp_for_bg] : nothing
                end
                if LMW !== nothing && cached_entry !== nothing
                    unique_ids = Set{Int}()
                    for v in cached_entry.mask
                        iv = Int(v)
                        iv > 0 && push!(unique_ids, iv)
                    end
                    if isdefined(LMW, :precompute_all_suv_metrics!) && cached_entry.pet !== nothing
                        try LMW.precompute_all_suv_metrics!(cached_entry.pet, cached_entry.mask, tp_for_bg) catch; end
                    end
                    for lid in unique_ids
                        key = (tp_for_bg, lid)
                        !haskey(LMW._lesion_suv_cache, key) && 
                            try LMW._lesion_suv_cache[key] = LMW.compute_lesion_suv_string(lid, tp_for_bg) catch; end
                    end
                    @debug "  [BG] SUV precomputed for $(length(unique_ids)) lesions"
                end
            catch; end
            
            try
                ct_vol = lock(_tp_cache_lock) do
                    haskey(tp_data_cache, tp_for_bg) ? tp_data_cache[tp_for_bg].ct : nothing
                end
                if ct_vol !== nothing
                    InferenceClient.preload_ct_for_nninteractive(Array{Float32,3}(ct_vol))
                    @debug "[BG] CT preload initiated for $label_for_bg"
                end
            catch; end
        end
    end

    t_total_ms = (time_ns() - t_total) / 1e6
    @info "[BENCH] Set TP Total: $(round(t_total_ms, digits=1))ms"
    tp_switched[] = tp_switched[] + 1
end

function reactToToggleLesion(data::ToggleLesionEvent, stateObjects::Vector{StateDataFields})
    for stateObject in stateObjects
        for textSpec in stateObject.mainForDisplayObjects.listOfTextSpecifications
            if (textSpec.isMultiDiscreteMask || textSpec.name == "Mask" || textSpec.name == "segmentation") && textSpec.name != "Anatomy"
                textSpec.isVisible = !textSpec.isVisible
                
                # UBO update happens in consumer loop
            end
        end
    end
end



function reactToRefreshList(data::RefreshListEvent, stateObjects::Vector{StateDataFields})
    @debug "Refreshing lesion list..."
end

function reactToAddAutoPet(data::AddAutoPetEvent, stateObjects::Vector{StateDataFields})
    if !InferenceClient.is_ai_enabled()
        set_ai_status!("[AI Disabled] Restart app with AI enabled or run worker on port 5005")
        @debug "[AI] Automatic segmentation requested but AI models are disabled."
        return
    end
    set_ai_status!("[Processing] AI request ($(data.algorithm))...")
    try
        @debug "Add New Lesion (Auto-PET) triggered with algorithm: $(data.algorithm)"
        
        tp1_state = stateObjects[1]
        
        # Look up volumes by NAME, not index
        ct_vol = nothing
        pet_vol = nothing
        seg_vol = nothing
        for dat in tp1_state.onScrollData.dataToScroll
            if dat.name == "CT" && ct_vol === nothing
                ct_vol = dat.dat
            elseif dat.name == "PET" && pet_vol === nothing
                pet_vol = dat.dat
            elseif (dat.name == "Mask" || dat.name == "segmentation") && seg_vol === nothing
                seg_vol = dat.dat
            end
        end
        if ct_vol === nothing
            error("CT volume not found by name in panel 1. No fallbacks allowed.")
        end
        if pet_vol === nothing
            error("PET volume not found by name in panel 1. No fallbacks allowed.")
        end
        
        # Active lesion ID to assign to predicted voxels: prioritize current_active_lesion_id[]
        active_id = current_active_lesion_id[] > 0 ? current_active_lesion_id[] : tp1_state.valueForMasToSet.value
        if active_id <= 0
            for ts in tp1_state.mainForDisplayObjects.listOfTextSpecifications
                if (ts.isMultiDiscreteMask || ts.name == "Mask" || ts.name == "manualModif") && ts.minAndMaxValue[1] > 0
                    active_id = Int(round(ts.minAndMaxValue[1]))
                    break
                end
            end
        end
        if active_id <= 0
            active_id = 1
        end
        
        algo = data.algorithm
        channel = data.channel
        
        # Execute heavy voxel scanning & job queuing asynchronously so consumer / GUI NEVER block
        Threads.@spawn begin
            try
                # Extract scribbles directly from panel 1's mask (seg_vol) —
                # the one 3D array with integer lesion IDs.
                # Only voxels matching active_id are user-painted scribbles.
                if seg_vol === nothing
                    set_ai_status!("[Error] No segmentation mask found for scribble extraction.")
                    return
                end
                
                T_elem = eltype(seg_vol)
                v_act = round(T_elem, active_id)
                v_neg = round(T_elem, -active_id)
                
                painted_pts = findall(seg_vol .== v_act)
                negative_pts = findall(seg_vol .== v_neg)
                
                println("[AI-SCRIBBLE] seg_vol active_id=$active_id: $(length(painted_pts)) pos, $(length(negative_pts)) neg voxels"); flush(stdout)
                
                if isempty(painted_pts)
                    msg = "No painted scribbles found for AI inference. Paint scribbles on the lesion first."
                    @debug "ERROR: $msg"
                    set_ai_status!("[Error] $msg")
                    return
                end
                
                points_vol = zeros(Float32, size(ct_vol))
                for idx in painted_pts
                    if checkbounds(Bool, points_vol, idx)
                        points_vol[idx] = 1.0f0
                    end
                end
                for idx in negative_pts
                    if checkbounds(Bool, points_vol, idx)
                        points_vol[idx] = -1.0f0
                    end
                end
                cx = round(Int, mean([p[1] for p in painted_pts]))
                cy = round(Int, mean([p[2] for p in painted_pts]))
                cz = round(Int, mean([p[3] for p in painted_pts]))
                
                scribble_coords_0idx = [[idx[1]-1, idx[2]-1, idx[3]-1] for idx in painted_pts if checkbounds(Bool, ct_vol, idx)]
                negative_coords_0idx = [[idx[1]-1, idx[2]-1, idx[3]-1] for idx in negative_pts if checkbounds(Bool, ct_vol, idx)]
                
                set_ai_status!("[Preparing] inference ($(algo))...")
                @debug "Queuing $(algo) inference job (seed=$cx,$cy,$cz, lesion=$active_id, $(length(painted_pts)) painted points, $(length(negative_pts)) negative points)..."
                
                # Extract real voxel spacing from scroll dims (critical for nnInteractive autozoom)
                ct_spacing = try
                    tp1_state.onScrollData.dataToScrollDims.voxelSize
                catch
                    (1.0, 1.0, 1.0)
                end
                @debug "[reactToAddAutoPet] Using CT spacing: $ct_spacing"
                
                # Use immutable views / direct references without 680MB deep copies
                put!(inference_queue, InferenceJob(
                    algo, ct_vol, pet_vol, points_vol,
                    cx, cy, cz, active_id, seg_vol, channel, scribble_coords_0idx, negative_coords_0idx, ct_spacing))
            catch e
                err_msg = sprint(showerror, e)
                @debug "ERROR in async reactToAddAutoPet: $err_msg"
                @debug "Error trace" exception=(e, catch_backtrace())
                set_ai_status!("[Error] AI Error: $err_msg")
            end
        end
    catch e
        err_msg = sprint(showerror, e)
        @debug "ERROR in reactToAddAutoPet: $err_msg"
        @debug "Error trace" exception=(e, catch_backtrace())
        set_ai_status!("[Error] AI Error: $err_msg")
        try
            open("/tmp/medeye3d_errors.log", "a") do f
                println(f, "$(Dates.now()) reactToAddAutoPet ERROR: $err_msg")
                println(f, sprint(showerror, e, catch_backtrace()))
                println(f, "---")
            end
        catch; end
    end
end

function reactToAIInferenceResult(data::AIInferenceResultEvent, stateObjects::Vector{StateDataFields})
    @debug "AIInferenceResultEvent received: algorithm=$(data.algorithm), active_id=$(data.active_id), seed=($(data.cx),$(data.cy),$(data.cz))"

    if data.mask === nothing
        println("WARNING: AI inference failed or returned nothing."); flush(stdout)
        if !InferenceClient.is_worker_reachable()
            err = InferenceClient.get_last_ai_error()
            msg = isempty(err) ? "[Error] AI worker unreachable on port $(InferenceClient.get_ai_port()). Is Docker running?" : "[Error] AI offline: $err"
            set_ai_status!(msg)
        else
            err = InferenceClient.get_last_ai_error()
            msg = isempty(err) ? "[Warning] Inference failed (no mask returned)" : "[Warning] $err"
            set_ai_status!(msg)
        end
        return
    end

    seg_vol = data.seg_vol
    if seg_vol === nothing
        @debug "ERROR: No segmentation volume reference available. Cannot apply AI results. No fallbacks allowed."
        set_ai_status!("[Error] No segmentation volume (Mask) found - cannot apply AI results")
        return
    end

    tp_idx_undo = _active_tp_for_mask_edit(stateObjects)
    target_id = data.active_id
    is_anat_ai = lymph_node_validation_mode[]
    ai_pre_changes = Tuple{CartesianIndex{3}, Int16}[]

    label_val = eltype(seg_vol)(data.active_id)
    if size(data.mask) == size(seg_vol)
        nz = findall(>(0), data.mask)
        sizehint!(ai_pre_changes, length(nz))
        @inbounds for c in nz
            old_v = Int16(round(Int, seg_vol[c]))
            if old_v != Int16(label_val)
                push!(ai_pre_changes, (c, old_v))
            end
        end
        seg_vol[data.mask .> 0] .= label_val
    else
        w, h, d = size(seg_vol)
        pw, ph, pd = size(data.mask)
        rx = max(1, data.cx - pw):min(w, data.cx + pw)
        ry = max(1, data.cy - ph):min(h, data.cy + ph)
        rz = max(1, data.cz - pd):min(d, data.cz + pd)
        pre_snap = copy(seg_vol[rx, ry, rz])
        InferenceClient.insert_patch!(seg_vol, data.mask, data.cx, data.cy, data.cz; label_val=label_val)
        @inbounds for kz in eachindex(rz), ky in eachindex(ry), kx in eachindex(rx)
            gx, gy, gz = rx[kx], ry[ky], rz[kz]
            old_v = Int16(round(Int, pre_snap[kx, ky, kz]))
            new_v = Int16(round(Int, seg_vol[gx, gy, gz]))
            if new_v != old_v
                push!(ai_pre_changes, (CartesianIndex(gx, gy, gz), old_v))
            end
        end
    end
    if !isempty(ai_pre_changes)
        push_mask_sparse_undo!(
            "$(data.algorithm) (lesion $(data.active_id))",
            tp_idx_undo, Int(target_id), is_anat_ai, seg_vol, ai_pre_changes, stateObjects;
            revert_recorder=(data.algorithm == "Heat-GDT")
        )
    end
    @debug "$(data.algorithm) segmented $(count(data.mask .> 0)) patch voxels for lesion $(data.active_id) at ($(data.cx), $(data.cy), $(data.cz))."
    
    # Compute bone subsegments on the fly for this lesion (only if in bone)
    # (Removed synchronous computation - it is now delegated to the async _get_or_compute_bone_subseg below)

    # Invalidate cache for the active lesion on all visible TPs so it recomputes after AI paints it
    target_lid = data.active_id
    delete!(bone_subsegments_cache, (current_tp_index[], target_lid))
    delete!(bone_subsegments_cache, (get_node_name_for_tp(current_tp_index[]), target_lid))
    
    panel5_lesion_id = target_lid
    if compare_mode[] && length(stateObjects) >= 5 && target_lid > 0
        try
            left_node = get_node_name_for_tp(current_tp_index[])
            right_node = get_node_name_for_tp(compare_right_tp[])
            match_mod = _get_la()
            if match_mod !== nothing
                matched_ids = match_mod.find_cross_tp_lesion(left_node, target_lid, right_node)
                if !isempty(matched_ids)
                    panel5_lesion_id = matched_ids[1]
                end
            end
        catch e
        end
        delete!(bone_subsegments_cache, (compare_right_tp[], panel5_lesion_id))
        delete!(bone_subsegments_cache, (get_node_name_for_tp(compare_right_tp[]), panel5_lesion_id))
    end

    # Update bone surface & marrow textures in all panels
    for (panel_idx, stateObject) in enumerate(stateObjects)
        panel_tp = (panel_idx in (5, 6, 7, 8, 9) && compare_mode[]) ? compare_right_tp[] : current_tp_index[]
        panel_lid = (panel_idx in (5, 6, 7, 8, 9) && compare_mode[]) ? panel5_lesion_id : target_lid
        
        panel_surf_pts, panel_marr_pts = try
            _get_or_compute_bone_subseg(stateObject, panel_lid, panel_tp)
        catch e
            println("Failed to recalc bone for panel $panel_idx in reactToAIInferenceResult: $e")
            (CartesianIndex{3}[], CartesianIndex{3}[])
        end
        surf_indices = if panel_idx == 3
            [CartesianIndex(I[2], I[3], I[1]) for I in panel_surf_pts]
        elseif panel_idx == 4
            [CartesianIndex(I[1], I[3], I[2]) for I in panel_surf_pts]
        else
            panel_surf_pts
        end
        marr_indices = if panel_idx == 3
            [CartesianIndex(I[2], I[3], I[1]) for I in panel_marr_pts]
        elseif panel_idx == 4
            [CartesianIndex(I[1], I[3], I[2]) for I in panel_marr_pts]
        else
            panel_marr_pts
        end
        
        for scrDat in stateObject.onScrollData.dataToScroll
            if scrDat.name == "Bone_Overlay"
                # Clear previous overlay
                if haskey(last_bone_overlay_indices, panel_idx) && !isempty(last_bone_overlay_indices[panel_idx])
                    scrDat.dat[last_bone_overlay_indices[panel_idx]] .= Int8(0)
                end
                # Write combined mask: surface=1, marrow=2, both=3
                all_indices = CartesianIndex{3}[]
                if !isempty(surf_indices)
                    scrDat.dat[surf_indices] .= Int8(1)
                    append!(all_indices, surf_indices)
                end
                if !isempty(marr_indices)
                    for idx in marr_indices
                        if checkbounds(Bool, scrDat.dat, idx)
                            old_val = scrDat.dat[idx]
                            scrDat.dat[idx] = old_val == Int8(1) ? Int8(3) : Int8(2)
                        end
                    end
                    append!(all_indices, marr_indices)
                end
                last_bone_overlay_indices[panel_idx] = unique(all_indices)
            end
        end
    end
    
    # Clear manualModif across all panels (scribbles consumed by AI)
    # Note: seg_vol IS the canonical mask volume shared across all panels via PermutedDimsArray views.
    # Modifying seg_vol directly propagates automatically to all panels without manual copying.
    for (p_idx, st) in enumerate(stateObjects)
        for scrDat in st.onScrollData.dataToScroll
            if scrDat.name == "manualModif"
                fill!(scrDat.dat, zero(eltype(scrDat.dat)))
            end
        end
    end

    # Synchronize tp_data_cache (both compact mask and Int16 texture mask)
    tp_idx = current_tp_index[]
    entry = lock(_tp_cache_lock) do
        haskey(tp_data_cache, tp_idx) ? tp_data_cache[tp_idx] : nothing
    end
    if entry !== nothing
        if entry.mask isa Array{Int8, 3}
            entry.mask .= clamp.(seg_vol, Int8(-128), Int8(127))
        elseif entry.mask !== seg_vol
            entry.mask .= seg_vol
        end
        if entry.mask_i16 !== seg_vol
            entry.mask_i16 .= seg_vol
        end
        mark_tp_mask_dirty!(tp_idx)
    end

    # Ensure mask uniform displays the active lesion
    for stateObject in stateObjects
        for textSpec in stateObject.mainForDisplayObjects.listOfTextSpecifications
            if textSpec.name == "Mask" || textSpec.name == "segmentation"
                T = eltype(textSpec.minAndMaxValue)
                textSpec.minAndMaxValue = T.([data.active_id, data.active_id])
            elseif textSpec.name == "manualModif"
                textSpec.minAndMaxValue = Float32.([0.0, 10000.0])
            end
        end
    end

    # Compute center of the actual segmentation result (not the seed point)
    seg_indices = findall(seg_vol .== eltype(seg_vol)(data.active_id))
    if !isempty(seg_indices)
        center_x = round(Int, mean(i[1] for i in seg_indices))
        center_y = round(Int, mean(i[2] for i in seg_indices))
        center_z = round(Int, mean(i[3] for i in seg_indices))
        @debug "[AI Result] Centering on segmentation centroid: ($center_x, $center_y, $center_z) from $(length(seg_indices)) voxels"
    else
        center_x, center_y, center_z = data.cx, data.cy, data.cz
        @debug "[AI Result] No segmented voxels found, using seed: ($center_x, $center_y, $center_z)"
    end
    # Jump panels to segmentation center
    targets = [(1, center_z), (2, center_z), (3, center_x), (4, center_y)]
    if length(stateObjects) >= 5
        push!(targets, (5, center_z))
    end
    for (p_idx, target_sl) in targets
        if p_idx <= length(stateObjects)
            st = stateObjects[p_idx]
            max_sl = st.onScrollData.slicesNumber
            st.currentDisplayedSlice = clamp(target_sl, 1, max_sl)
        end
    end

    # Update all panel textures (scroll with 0 = re-render current slice)
    old_sw = stateObjects[1].switchIndex
    stateObjects[1].switchIndex = 1
    ReactToScroll.reactToScroll(ScrollEvent(0, 1), stateObjects)
    stateObjects[1].switchIndex = old_sw

    # Update status label
    voxel_count = count(data.mask .> 0)
    set_ai_status!("[Success] Done ($(voxel_count) voxels, lesion $(data.active_id))")

    # Invalidate caches and async-recompute SUV/volume/PROMISE for the modified lesion
    invalidate_and_recompute_lesion_metrics_async!(data.active_id, current_tp_index[], seg_vol)
end
function reactToSyncMissing(data::SyncMissingEvent, stateObjects::Vector{StateDataFields})
    @debug "Sync Missing Lesions across TPs triggered."
    if length(stateObjects) < 2
        @debug "WARNING: Need at least 2 time points to sync missing lesions."
        return
    end
    
    tp1_state = stateObjects[1]
    tp2_state = stateObjects[2]
    
    # For now, just sync the current position. A full sync would iterate over all unique values in tp1_seg.
    pos = tp1_state.lastRecordedMousePosition
    
    tp2_ct = tp2_state.mainForDisplayObjects.listOfTextSpecifications[1].imageTexture
    tp2_pet = tp2_state.mainForDisplayObjects.listOfTextSpecifications[2].imageTexture
    tp2_seg = tp2_state.mainForDisplayObjects.listOfTextSpecifications[3].imageTexture
    
    @debug "Running HelpNet on TP2 for missing lesion at $pos..."
    mask = InferenceClient.run_helpnet_inference(tp2_ct, tp2_pet, pos[1], pos[2], pos[3])
    if mask !== nothing
        InferenceClient.insert_patch!(tp2_seg, mask, pos[1], pos[2], pos[3])
        LesionAssociation.map_link("TP1", "TP2", "SyncedLesion")
        @debug "Successfully synced and mapped lesion to TP2."
    end
end

function reactToGenManual(data::GenManualEvent, stateObjects::Vector{StateDataFields})
    @debug "Bone subsegmentation (manual) triggered for lesion $(data.lesion_id)"
    
    tp_idx = current_tp_index[]
    
    # Invalidate bone subsegment cache for this lesion
    delete!(bone_subsegments_cache, (tp_idx, data.lesion_id))
    delete!(bone_subsegments_cache, (get_node_name_for_tp(tp_idx), data.lesion_id))
    delete!(bone_subsegments_cache, data.lesion_id)
    if compare_mode[]
        panel5_lesion_id = data.lesion_id
        if length(stateObjects) >= 5 && data.lesion_id > 0
            try
                left_node = get_node_name_for_tp(tp_idx)
                right_node = get_node_name_for_tp(compare_right_tp[])
                match_mod = _get_la()
                if match_mod !== nothing
                    matched_ids = match_mod.find_cross_tp_lesion(left_node, data.lesion_id, right_node)
                    if !isempty(matched_ids)
                        panel5_lesion_id = matched_ids[1]
                    end
                end
            catch e
            end
        end
        delete!(bone_subsegments_cache, (compare_right_tp[], panel5_lesion_id))
        delete!(bone_subsegments_cache, (get_node_name_for_tp(compare_right_tp[]), panel5_lesion_id))
    end
    
    
    # Invalidate caches and async-recompute SUV/volume/centroid for the modified lesion
    invalidate_and_recompute_lesion_metrics_async!(data.lesion_id, tp_idx)
    
    # Trigger an async recomputation by forcing a sync lesion update
    reactToSyncLesion(SyncLesionEvent(data.lesion_id), stateObjects)
end

function reactToMapLink(data::MapLinkEvent, stateObjects::Vector{StateDataFields})
    @debug "Map Link triggered. Linking lesions: src=$(data.src_ids) to dst=$(data.dst_ids)"
    if length(stateObjects) > 1
        # LesionAssociation.map_link("TP1", "TP2", data.src_ids, data.dst_ids)
        @debug "Successfully mapped between TP1 and TP2"
    end
end

"""
    toggle_lesion_mapping!(left_tp::Int, left_lid::Int, right_tp::Int, right_lid::Int, stateObjects::Vector{StateDataFields})

Interactively toggle lesion correspondence between the left (earlier) time point lesion `left_lid`
and the right (comparison) time point lesion `right_lid`:
- If already linked: unlinks `right_lid` from `left_lid` (reverts to normal opacity).
- If unlinked: links `right_lid` to `left_lid` (drops to smaller opacity).
Persists changes to HDF5 matches dataset and live-updates UBOs and GUI.
"""
function toggle_lesion_mapping!(left_tp::Int, left_lid::Int, right_tp::Int, right_lid::Int, stateObjects::Vector{StateDataFields} = StateDataFields[])
    if left_lid <= 0 || right_lid <= 0
        return false
    end
    left_node = get_node_name_for_tp(left_tp)
    right_node = get_node_name_for_tp(right_tp)
    LA = _get_la()
    if LA === nothing
        @warn "[INTERACTIVE-MAP] LesionAssociation module not found"
        return false
    end
    
    h5_path = h5_save_path_ref[]
    if isempty(h5_path) || !isfile(h5_path)
        h5_path = h5_path_ref[]
    end
    
    current_matches = LA.find_cross_tp_lesion(left_node, left_lid, right_node)
    is_already_mapped = right_lid in current_matches
    
    left_companions = get_companion_nodes_for_tp(left_tp)
    right_companions = get_companion_nodes_for_tp(right_tp)
    
    if is_already_mapped
        println("[INTERACTIVE-MAP] Unlinking: $left_node ID $left_lid <-> $right_node ID $right_lid (and companion modalities)")
        for (gid, members) in LA.get_match_groups()
            for r_node in right_companions
                idx_r = findfirst(m -> m[1] == r_node && m[2] == right_lid, members)
                has_l = any(m -> m[1] in left_companions && m[2] == left_lid, members)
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
    else
        println("[INTERACTIVE-MAP] Linking: $left_node ID $left_lid <-> $right_node ID $right_lid (and companion modalities)")
        for l_node in left_companions
            for r_node in right_companions
                LA.update_match_group!(l_node, left_lid, r_node, right_lid, !isempty(h5_path) && isfile(h5_path) ? h5_path : "")
            end
        end
    end
    
    # Re-sync lesion visibility & UBOs across all panels (no centroid jump!)
    reactToSyncLesion(SyncLesionEvent(left_lid, false), stateObjects)
    
    # Force texture / slice updates on compare panels so screen updates immediately
    for idx in (5, 6, 7, 8, 9)
        if idx <= length(stateObjects)
            stateObjects[idx].isSliceChanged = true
            if stateObjects[idx].mainForDisplayObjects.vulkanPipelineState !== nothing
                stateObjects[idx].mainForDisplayObjects.vulkanPipelineState.ubo_dirty = true
            end
        end
    end
    
    # Live refresh GUI in LesionMetadataWindow
    try
        LMW = _get_lmw()
        if LMW !== nothing
            obs_dict = getfield(LMW, :_lmw_observables)
            if haskey(obs_dict, :map_selected_right)
                new_matches = LA.find_cross_tp_lesion(left_node, left_lid, right_node)
                obs_dict[:map_selected_right][] = new_matches
            end
            if haskey(obs_dict, :build_match_display)
                obs_dict[:build_match_display]()
            elseif isdefined(LMW, :_build_match_display!)
                LMW._build_match_display!()
            end
        end
    catch e
        @debug "[INTERACTIVE-MAP] LMW sync warning: $e"
    end
    
    return true
end
export toggle_lesion_mapping!

function reactToAutoRunPreprocess(data::AutoRunPreprocessEvent, stateObjects::Vector{StateDataFields})
    @debug "Auto-run preprocessing toggled to $(data.active)"
end

function reactToRunPreprocess(data::RunPreprocessEvent, stateObjects::Vector{StateDataFields})
    @debug "Full Preprocessing triggered."
end

function reactToShowBoneMask(data::ShowBoneMaskEvent, stateObjects::Vector{StateDataFields})
    @debug "Show Bone Mask toggled to $(data.active)"
    for stateObject in stateObjects
        for textSpec in stateObject.mainForDisplayObjects.listOfTextSpecifications
            if textSpec.name == "Bone_Overlay" || textSpec.name == "Bone_Mask" || textSpec.name == "bone_mask" || textSpec.name == "bone" || textSpec.name == "Organ_Mask" || textSpec.name == "organ_mask"
                textSpec.isVisible = data.active
            end
        end
    end
    old_sw = stateObjects[1].switchIndex
    for p in 1:length(stateObjects)
        if sum(abs.(stateObjects[p].calcDimsStruct.mainImageQuadVert)) > 0.01f0
            stateObjects[1].switchIndex = p
            ReactToScroll.reactToScroll(ScrollEvent(0, p > 5 ? 2 : 1), stateObjects, false)
        end
    end
    stateObjects[1].switchIndex = old_sw
end

const MASK_BACKUP = Dict{UInt64, Array{Float32, 3}}()

const _lesion_active = Ref(true)
const _bone_surf_active = Ref(true)
const _bone_marr_active = Ref(true)
const _anatomy_active = Ref(false)
export _lesion_active, _bone_surf_active, _bone_marr_active, _anatomy_active

function reactToShowMaskLayer(data::ShowMaskLayerEvent, stateObjects::Vector{StateDataFields})
    @debug "reactToShowMaskLayer: layer=$(data.layer) active=$(data.active)"
    
    if data.layer == 1
        _lesion_active[] = data.active
    elseif data.layer == 2
        _bone_surf_active[] = data.active
    elseif data.layer == 3
        _bone_marr_active[] = data.active
    elseif data.layer == 4
        _anatomy_active[] = data.active
    end
    
    tex_target = if data.layer == 1
        "Mask"
    elseif data.layer == 2 || data.layer == 3
        "Bone_Overlay"
    elseif data.layer == 4
        "Anatomy"
    else
        ""
    end
    
    toggled_count = 0
    for (si, state) in enumerate(stateObjects)
        for textSpec in state.mainForDisplayObjects.listOfTextSpecifications
            if (tex_target == "Mask" && (textSpec.name == "Mask" || textSpec.name == "manualModif" || textSpec.name == "segmentation"))
                textSpec.isVisible = data.active
                toggled_count += 1
            elseif textSpec.name == "Bone_Overlay" && tex_target == "Bone_Overlay"
                textSpec.isVisible = _bone_surf_active[] || _bone_marr_active[]
                toggled_count += 1
            elseif textSpec.name == tex_target
                textSpec.isVisible = data.active
                toggled_count += 1
            end
        end
        if state.mainForDisplayObjects.vulkanPipelineState !== nothing
            state.mainForDisplayObjects.vulkanPipelineState.ubo_dirty = true
        end
    end
    @debug "  Toggled $toggled_count textures for layer=$(data.layer)"
    
    # If bone surface or marrow is toggled, re-sync to apply the new state flags
    if data.layer == 2 || data.layer == 3
        cur_lid = (current_active_lesion_id[] > 0) ? current_active_lesion_id[] : round(Int, stateObjects[1].valueForMasToSet.value)
        @debug "  Bone data sync: cur_lid=$cur_lid"
        if cur_lid > 0
            reactToSyncLesion(SyncLesionEvent(cur_lid), stateObjects)
        else
            for (panel_idx, stateObject) in enumerate(stateObjects)
                for scrDat in stateObject.onScrollData.dataToScroll
                    if scrDat.name == "Bone_Overlay"
                        if haskey(last_bone_overlay_indices, panel_idx) && !isempty(last_bone_overlay_indices[panel_idx])
                            scrDat.dat[last_bone_overlay_indices[panel_idx]] .= Int8(0)
                            delete!(last_bone_overlay_indices, panel_idx)
                        else
                            fill!(scrDat.dat, Int8(0))
                        end
                    end
                end
            end
        end
    end
    
    
    # Re-render all visible panels in one batch
    visible_panels = Int[]
    for idx in 1:length(stateObjects)
        if sum(abs.(stateObjects[idx].calcDimsStruct.mainImageQuadVert)) > 0.01f0
            push!(visible_panels, idx)
        end
    end
    if !isempty(visible_panels)
        try
            ReactToScroll.reactToScrollMultiPanel!(visible_panels, stateObjects)
        catch e
            println("reactToScrollMultiPanel! ERROR during visibility toggle: $e")
            println(sprint(showerror, e, catch_backtrace()))
            flush(stdout)
        end
    end
    
    # Force re-upload of texture data and update parameters after visibility toggle
    if data.layer == 4
        for idx in 1:length(stateObjects)
            stateObjects[idx].isSliceChanged = true
            for ts in stateObjects[idx].mainForDisplayObjects.listOfTextSpecifications
                if ts.name == "Anatomy"
                    ts.isVisible = data.active
                    if data.active
                        T_mm = eltype(ts.minAndMaxValue)
                        ts.minAndMaxValue = T_mm.([1, ANATOMY_MAX_LABEL_ID])
                        ts.allowedIDs = Float32[]
                        if ts.maskContribution <= 0.05f0
                            ts.maskContribution = 0.35f0
                        end
                    end
                end
            end
            if stateObjects[idx].mainForDisplayObjects.vulkanPipelineState !== nothing
                stateObjects[idx].mainForDisplayObjects.vulkanPipelineState.ubo_dirty = true
            end
            if data.active && ((mri_main_multimodal_mode[] && idx in (1, 2, 3, 4)) || (mri_compare_mode[] && idx in (6, 7, 8, 9)))
                _force_texture_upload!(stateObjects, idx)
            end
        end
    end
end

function reactToSaveMRB(data::SaveMRBEvent, stateObjects::Vector{StateDataFields})
    @debug "Save MRB triggered: saving all dirty masks to HDF5..."
    flush_all_dirty_masks!()
end

export reactToToggleMoveLesionMode
function reactToToggleMoveLesionMode(data::ToggleMoveLesionModeEvent, stateObjects::Vector{StateDataFields})
    @debug "Move Lesion Mode toggled to $(data.active)"
    for state in stateObjects
        state.moveLesionMode = data.active
    end
end

atexit() do
    shutdown_h5_persistence!()
end

function reactToSetM2Reference(data::SetM2ReferenceEvent, stateObjects::Vector{StateDataFields})
    _m2_reference_tp[] = data.tp_index
    @info "Set M2 reference TP to $(data.tp_index)"
    
    if compare_mode[] || _flicker_active[]
        # Update current compare_right_tp to reflect new reference choice
        tp_indices = sort(collect(keys(tp_labels)))
        if !isempty(tp_indices)
            cur_pos = findfirst(==(current_tp_index[]), tp_indices)
            cur_pos = cur_pos === nothing ? 1 : cur_pos
            if _m2_reference_tp[] == -1
                prev_pos = cur_pos > 1 ? cur_pos - 1 : length(tp_indices)
                right_tp = tp_indices[prev_pos]
            elseif _m2_reference_tp[] == 0
                right_tp = tp_indices[1]
            else
                right_tp = _m2_reference_tp[]
            end
            
            if right_tp != compare_right_tp[]
                compare_right_tp[] = right_tp
                entry_right = get_or_load_tp_data(right_tp)
                if entry_right !== nothing && length(stateObjects) >= 5
                    _load_tp_from_entry!(stateObjects, entry_right, 5)
                end
            end
            # Sync GUI right TP dropdown
            try
                LMW = _get_lmw()
                if LMW !== nothing
                    obs_dict = getfield(LMW, :_lmw_observables)
                    if haskey(obs_dict, :menu_tp_right)
                        menu = obs_dict[:menu_tp_right]
                        tp_label = get(tp_labels, right_tp, "TP $(right_tp)")
                        idx = findfirst(==(tp_label), menu.options[])
                        if idx !== nothing
                            menu.i_selected[] = idx
                            menu.selection[] = menu.options[][idx]
                        end
                    end
                    # Force Makie redraw (safe — no visibility toggling)
                    _safe_redraw(obs_dict)
                end
            catch; end
        end
    end
end
export reactToSetM2Reference

# ─── Measurement Mode Handlers ──────────────────────────────────────────

export reactToToggleMeasurementMode, reactToJumpToMeasurement, reactToDeleteMeasurement

function reactToToggleMeasurementMode(data::MakieEvents.ToggleMeasurementModeEvent, stateObjects::Vector{StateDataFields})
    measurements_mode[] = !measurements_mode[]
    if !measurements_mode[]
        editing_measurement_id[] = 0
        editing_measurement_type[] = :none
    end
    @info "Measurement mode: $(measurements_mode[] ? "ON" : "OFF")"
    
    # Notify LMW GUI if available
    try
        LMW = _get_lmw()
        if LMW !== nothing
            obs_dict = getfield(LMW, :_lmw_observables)
            if haskey(obs_dict, :obs_measurement_mode_changed)
                obs_dict[:obs_measurement_mode_changed][] = obs_dict[:obs_measurement_mode_changed][] + 1
            end
        end
    catch; end
end

function reactToJumpToMeasurement(data::MakieEvents.JumpToMeasurementEvent, stateObjects::Vector{StateDataFields})
    if isempty(stateObjects) || length(stateObjects) < 4
        return
    end
    
    Meas = parentmodule(parentmodule(@__MODULE__)).Measurements
    obj = stateObjects[1].mainForDisplayObjects
    
    idx = findfirst(m -> m.id == data.id, obj.measurements)
    if idx !== nothing
        m = obj.measurements[idx]
        cx, cy, cz = round(Int, m.center_idx[1]), round(Int, m.center_idx[2]), round(Int, m.center_idx[3])
    else
        idx_line = findfirst(m -> m.id == data.id, obj.line_measurements)
        if idx_line !== nothing
            m = obj.line_measurements[idx_line]
            cx, cy, cz = round(Int, (m.start_idx[1] + m.end_idx[1])/2), round(Int, (m.start_idx[2] + m.end_idx[2])/2), round(Int, (m.start_idx[3] + m.end_idx[3])/2)
        else
            @warn "Measurement #$(data.id) not found"
            return
        end
    end
    
    @info "Jumping to measurement #$(data.id) at voxel ($cx, $cy, $cz)"
    
    # Jump all panels to the measurement center
    # Panel 1/2/5: Axial, scroll Z
    # Panel 3: Sagittal, scroll X
    # Panel 4: Coronal, scroll Y
    targets = Dict{Int,Int}(1 => cz, 2 => cz, 3 => cx, 4 => cy)
    if length(stateObjects) >= 5
        targets[5] = cz
    end
    
    ReactToScroll = parentmodule(parentmodule(@__MODULE__)).ReactToScroll
    ReactToScroll.reactToScrollMultiPanel!(collect(keys(targets)), stateObjects, targets)
    current_viewer_position[] = (cx, cy, cz)

end

function reactToDeleteMeasurement(data::MakieEvents.DeleteMeasurementEvent, stateObjects::Vector{StateDataFields})
    if isempty(stateObjects)
        return
    end
    
    obj = stateObjects[1].mainForDisplayObjects
    if data.id == -1
        # Clear all measurements
        for so in stateObjects
            empty!(so.mainForDisplayObjects.measurements)
        end
        @info "Cleared all measurements"
    else
        idx = findfirst(m -> m.id == data.id, obj.measurements)
        if idx !== nothing
            deleteat!(obj.measurements, idx)
            @info "Deleted measurement #$(data.id)"
        end
    end
    if data.id == -1 || editing_measurement_id[] == data.id
        editing_measurement_id[] = 0
        editing_measurement_type[] = :none
    end
    mark_measurements_dirty!()
    
    try
        LMW = _get_lmw()
        if LMW !== nothing
            obs = getfield(LMW, :_lmw_observables)
            if haskey(obs, :obs_refresh_measurements)
                obs[:obs_refresh_measurements][] = obj
            end
        end
    catch; end
end

# ─── Line Measurement Handlers ──────────────────────────────────────────

export reactToCycleMeasurementSubMode, reactToDeleteLineMeasurement, reactToJumpToLineMeasurement

function reactToCycleMeasurementSubMode(data::MakieEvents.CycleMeasurementSubModeEvent, stateObjects::Vector{StateDataFields})
    measurement_sub_mode[] = measurement_sub_mode[] == :sphere ? :line : :sphere
    @info "Measurement sub-mode: $(measurement_sub_mode[])"
    
    # Notify GUI
    try
        LMW = _get_lmw()
        if LMW !== nothing
            obs_dict = getfield(LMW, :_lmw_observables)
            if haskey(obs_dict, :obs_measurement_mode_changed)
                obs_dict[:obs_measurement_mode_changed][] = obs_dict[:obs_measurement_mode_changed][] + 1
            end
        end
    catch; end
end

function reactToDeleteLineMeasurement(data::MakieEvents.DeleteLineMeasurementEvent, stateObjects::Vector{StateDataFields})
    if isempty(stateObjects)
        return
    end
    obj = stateObjects[1].mainForDisplayObjects
    if data.id == -1
        for so in stateObjects
            empty!(so.mainForDisplayObjects.line_measurements)
        end
        @info "Cleared all line measurements"
    else
        idx = findfirst(m -> m.id == data.id, obj.line_measurements)
        if idx !== nothing
            deleteat!(obj.line_measurements, idx)
            @info "Deleted line measurement #$(data.id)"
        end
    end
    if data.id == -1 || editing_measurement_id[] == data.id
        editing_measurement_id[] = 0
        editing_measurement_type[] = :none
    end
    mark_measurements_dirty!()
    
    try
        LMW = _get_lmw()
        if LMW !== nothing
            obs = getfield(LMW, :_lmw_observables)
            if haskey(obs, :obs_refresh_measurements)
                obs[:obs_refresh_measurements][] = obj
            end
        end
    catch; end
end

function reactToJumpToLineMeasurement(data::MakieEvents.JumpToLineMeasurementEvent, stateObjects::Vector{StateDataFields})
    if isempty(stateObjects) || length(stateObjects) < 4
        return
    end
    
    obj = stateObjects[1].mainForDisplayObjects
    idx = findfirst(m -> m.id == data.id, obj.line_measurements)
    if idx === nothing
        @warn "Line measurement #$(data.id) not found"
        return
    end
    
    lm = obj.line_measurements[idx]
    # Jump to midpoint of the line
    mx = round(Int, (lm.start_idx[1] + lm.end_idx[1]) / 2)
    my = round(Int, (lm.start_idx[2] + lm.end_idx[2]) / 2)
    mz = round(Int, (lm.start_idx[3] + lm.end_idx[3]) / 2)
    
    @info "Jumping to line measurement #$(data.id) midpoint ($mx, $my, $mz)"
    
    targets = Dict{Int,Int}(1 => mz, 2 => mz, 3 => mx, 4 => my)
    if length(stateObjects) >= 5
        targets[5] = mz
    end
    
    ReactToScroll = parentmodule(parentmodule(@__MODULE__)).ReactToScroll
    ReactToScroll.reactToScrollMultiPanel!(collect(keys(targets)), stateObjects, targets)
    current_viewer_position[] = (mx, my, mz)

end

# ─── Edit Measurement Handlers ──────────────────────────────────────────────
# Observable to track which measurement is in "edit" mode (ready for edge/endpoint drag)
const editing_measurement_id = Observable{Int}(0)   # 0 = none
const editing_measurement_type = Observable{Symbol}(:none)  # :sphere or :line
export editing_measurement_id, editing_measurement_type
export reactToEditMeasurement, reactToEditLineMeasurement

function reactToEditMeasurement(data::MakieEvents.EditMeasurementEvent, stateObjects::Vector{StateDataFields})
    if isempty(stateObjects); return; end
    obj = stateObjects[1].mainForDisplayObjects
    idx = findfirst(m -> m.id == data.id, obj.measurements)
    if idx === nothing; return; end
    
    m = obj.measurements[idx]
    # Enable measurement mode + sphere sub-mode
    measurements_mode[] = true
    measurement_sub_mode[] = :sphere
    # Initialize per-axis radii from base radius
    if m.radius_x_mm <= 0; m.radius_x_mm = m.radius_mm; end
    if m.radius_y_mm <= 0; m.radius_y_mm = m.radius_mm; end
    if m.radius_z_mm <= 0; m.radius_z_mm = m.radius_mm; end
    # Mark as editing — next click near edge will start drag
    editing_measurement_id[] = data.id
    editing_measurement_type[] = :sphere
    println("  [MEAS-EDIT] Sphere #$(data.id) ready for editing"); flush(stdout)
    
    # Jump to the sphere center
    cx, cy, cz = round(Int, m.center_idx[1]), round(Int, m.center_idx[2]), round(Int, m.center_idx[3])
    targets = Dict{Int,Int}()
    for i in 1:min(2, length(stateObjects)); targets[i] = cz; end
    if length(stateObjects) >= 3; targets[3] = cx; end
    if length(stateObjects) >= 4; targets[4] = cy; end
    if length(stateObjects) >= 5; targets[5] = cz; end
    ReactToScroll = parentmodule(parentmodule(@__MODULE__)).ReactToScroll
    ReactToScroll.reactToScrollMultiPanel!(collect(keys(targets)), stateObjects, targets)
end

function reactToEditLineMeasurement(data::MakieEvents.EditLineMeasurementEvent, stateObjects::Vector{StateDataFields})
    if isempty(stateObjects); return; end
    obj = stateObjects[1].mainForDisplayObjects
    idx = findfirst(m -> m.id == data.id, obj.line_measurements)
    if idx === nothing; return; end
    
    lm = obj.line_measurements[idx]
    # Enable measurement mode + line sub-mode
    measurements_mode[] = true
    measurement_sub_mode[] = :line
    # Mark as editing
    editing_measurement_id[] = data.id
    editing_measurement_type[] = :line
    println("  [MEAS-EDIT] Line #$(data.id) ready for editing"); flush(stdout)
    
    # Jump to the line midpoint
    mx = round(Int, (lm.start_idx[1] + lm.end_idx[1]) / 2)
    my = round(Int, (lm.start_idx[2] + lm.end_idx[2]) / 2)
    mz = round(Int, (lm.start_idx[3] + lm.end_idx[3]) / 2)
    targets = Dict{Int,Int}()
    for i in 1:min(2, length(stateObjects)); targets[i] = mz; end
    if length(stateObjects) >= 3; targets[3] = mx; end
    if length(stateObjects) >= 4; targets[4] = my; end
    if length(stateObjects) >= 5; targets[5] = mz; end
    ReactToScroll = parentmodule(parentmodule(@__MODULE__)).ReactToScroll
    ReactToScroll.reactToScrollMultiPanel!(collect(keys(targets)), stateObjects, targets)
end

"""
Handle Shift+B / Shift+T / Shift+P: switch Heat-GDT edge guidance modality directly
(:combined, :ct_only, or :pet_only).
"""
function reactToSwitchHeatGDTEdgeMode(data::MakieEvents.SwitchHeatGDTEdgeModeEvent, stateObjects::Vector{StateDataFields})
    switch_heatgdt_edge_modality!(data.modality)
end

"""
Handle Shift+G: cycle Heat-GDT edge guidance modality (:combined -> :ct_only -> :pet_only -> :combined).
"""
function reactToCycleHeatGDTEdgeMode(data::MakieEvents.CycleHeatGDTEdgeModeEvent, stateObjects::Vector{StateDataFields})
    order = (:combined, :ct_only, :pet_only)
    cur = heatgdt_edge_modality[]
    idx = findfirst(==(cur), order)
    next_mod = idx === nothing ? :combined : order[mod1(idx + 1, length(order))]
    switch_heatgdt_edge_modality!(next_mod)
    return next_mod
end

"""
Handle G key: toggle Heat-GDT segmentation mode on/off.
When active, mouse hold-and-release triggers heat diffusion.
Only allowed when in annotation/edit mode (is_painting_active).
"""
function reactToToggleHeatGDTMode(data::MakieEvents.ToggleHeatGDTModeEvent, stateObjects::Vector{StateDataFields})
    # Access the ReactOnMouseClickAndDrag module's toggle ref
    romcad = nothing
    try
        romcad = parentmodule(@__MODULE__).ReactOnMouseClickAndDrag
    catch
        try
            romcad = parentmodule(parentmodule(@__MODULE__)).ReactOnMouseClickAndDrag
        catch; end
    end
    
    if romcad === nothing
        @warn "[Heat-GDT] Cannot find ReactOnMouseClickAndDrag module"
        return
    end
    
    new_state = !romcad._heatgdt_mode_active[]
    romcad._heatgdt_mode_active[] = new_state
    
    status_msg = new_state ? "[Heat-GDT] Mode ENABLED (G key) — hold left click to grow" : "[Heat-GDT] Mode DISABLED (G key)"
    set_ai_status!(status_msg)
    if PERF_LOG[]; println(status_msg); flush(stdout); end
    
    # Also sync the GUI dropdown and open segmentation section if available
    try
        LMW = _get_lmw()
        if LMW !== nothing
            obs_dict = getfield(LMW, :_lmw_observables)
            if new_state
                if haskey(obs_dict, :open_sec_seg!)
                    obs_dict[:open_sec_seg!]()
                end
                if haskey(obs_dict, :scroll_to_top!)
                    obs_dict[:scroll_to_top!]()
                end
                if haskey(obs_dict, :algo_combo_selection)
                    obs_dict[:algo_combo_selection][] = "Heat-GDT"
                end
            end
        end
    catch; end
end

"""
Handle Heat-GDT mouse hold release: the hold duration determines the number of
diffusion steps K. Longer holds = more steps = larger segmentation area.
K_total = K_base + hold_duration_s * K_rate, capped at 200.
"""
function reactToHeatGDTHold(event::HeatGDTHoldEvent, stateObjects::Vector{StateDataFields})
    # Scale K based on hold duration: K_base + hold_duration * K_rate
    K_base = heatgdt_K[]
    K_rate = 30  # Additional diffusion steps per second of holding
    K_total = min(K_base + round(Int, event.hold_duration_s * K_rate), 200)
    theta_val = heatgdt_theta[]
    
    @debug "[Heat-GDT Hold] duration=$(round(event.hold_duration_s, digits=2))s, K=$K_total, θ=$theta_val"
    set_ai_status!("[Heat-GDT Hold] $(round(event.hold_duration_s, digits=1))s → K=$K_total")
    
    # Temporarily override K for this inference job
    old_K = heatgdt_K[]
    heatgdt_K[] = K_total
    
    try
        tp1_state = stateObjects[1]
        
        # Guard: only run Heat-GDT in annotation/edit mode (press E to enable painting)
        if !tp1_state.valueForMasToSet.is_painting_active
            set_ai_status!("[Heat-GDT] Hold ignored — enter Edit mode first (press E)")
            return
        end
        seg_vol = nothing
        ct_vol = nothing
        pet_vol = nothing
        for dat in tp1_state.onScrollData.dataToScroll
            if dat.name == "CT" && ct_vol === nothing
                ct_vol = dat.dat
            elseif dat.name == "PET" && pet_vol === nothing
                pet_vol = dat.dat
            elseif (dat.name == "Mask" || dat.name == "segmentation") && seg_vol === nothing
                seg_vol = dat.dat
            end
        end
        
        if ct_vol === nothing || seg_vol === nothing
            set_ai_status!("[Error] CT/Mask not found for Heat-GDT hold")
            return
        end
        
        # Find scribble center from painted voxels
        active_id = current_active_lesion_id[] > 0 ? current_active_lesion_id[] : 1
        T_elem = eltype(seg_vol)
        v_act = round(T_elem, active_id)
        painted_pts = findall(seg_vol .== v_act)
        
        if isempty(painted_pts)
            vpos = current_viewer_position[]
            if vpos[1] > 0 && vpos[2] > 0 && vpos[3] > 0
                cx, cy, cz = vpos[1], vpos[2], vpos[3]
                painted_pts = [CartesianIndex(cx, cy, cz)]
                if checkbounds(Bool, seg_vol, cx, cy, cz)
                    seg_vol[cx, cy, cz] = v_act
                end
            else
                set_ai_status!("[Error] No scribbles for Heat-GDT hold — paint on lesion first")
                return
            end
        else
            vpos = current_viewer_position[]
            if vpos[1] > 0 && vpos[2] > 0 && vpos[3] > 0
                cx, cy, cz = vpos[1], vpos[2], vpos[3]
            else
                cx = round(Int, mean([p[1] for p in painted_pts]))
                cy = round(Int, mean([p[2] for p in painted_pts]))
                cz = round(Int, mean([p[3] for p in painted_pts]))
            end
        end
        
        points_vol = zeros(Float32, size(ct_vol))
        for idx in painted_pts
            if checkbounds(Bool, points_vol, idx)
                points_vol[idx] = 1.0f0
            end
        end
        
        ct_spacing = try
            tp1_state.onScrollData.dataToScrollDims.voxelSize
        catch
            (1.0, 1.0, 1.0)
        end
        
        pet_vol_safe = pet_vol !== nothing ? pet_vol : zeros(Float32, size(ct_vol))
        channel = tp1_state.mainForDisplayObjects.mainChannel
        put!(inference_queue, InferenceJob(
            "Heat-GDT", ct_vol, pet_vol_safe, points_vol,
            cx, cy, cz, active_id, seg_vol, channel,
            Vector{Int}[], Vector{Int}[], ct_spacing))
    catch e
        err_msg = sprint(showerror, e)
        @debug "[Heat-GDT Hold] ERROR: $err_msg"
        set_ai_status!("[Error] Heat-GDT Hold: $err_msg")
    finally
        heatgdt_K[] = old_K  # Restore original K
    end
end

const _heatgdt_oneshot = Ref{Bool}(false)

function reactToOneShotHeatGDT(data::MakieEvents.OneShotHeatGDTEvent, stateObjects::Vector{StateDataFields})
    println("[Heat-GDT WAND] W key pressed — reactToOneShotHeatGDT entered"); flush(stdout)
    romcad = nothing
    try
        romcad = parentmodule(@__MODULE__).ReactOnMouseClickAndDrag
    catch
        try
            romcad = parentmodule(parentmodule(@__MODULE__)).ReactOnMouseClickAndDrag
        catch; end
    end
    
    if romcad !== nothing
        is_active = romcad._heatgdt_mode_active[]
        
        if is_active
            # Toggle OFF — refresh commit theta constants
            romcad._heatgdt_mode_active[] = false
            HEAT_GDT_COMMIT_THETA[] = heatgdt_theta[]           # Refresh to current default
            HEAT_GDT_LAST_DISPLAY_THETA[] = HEAT_DISPLAY_RAMP_START  # Reset ramp
            set_ai_status!("[Heat-GDT Wand] Disabled.")
            
            # Reset algorithm to Manual Brush
            @async try
                LMW = _get_lmw()
                if LMW !== nothing
                    obs_dict = getfield(LMW, :_lmw_observables)
                    if haskey(obs_dict, :algo_combo_selection)
                        obs_dict[:algo_combo_selection][] = "HELPNet (AI)"
                    end
                end
            catch; end
            
            # Exit editing mode
            reactToViewMode(MakieEvents.ViewModeEvent(), stateObjects)
        else
            # Toggle ON
            # 1. Create a new lesion
            try
                LMW = _get_lmw()
                if LMW !== nothing
                    obs_dict = getfield(LMW, :_lmw_observables)
                    if haskey(obs_dict, :obs_new_lesion)
                        println("[Heat-GDT WAND] Triggering obs_new_lesion"); flush(stdout)
                        obs_dict[:obs_new_lesion][] = obs_dict[:obs_new_lesion][] + 1
                    else
                        println("[Heat-GDT WAND] obs_new_lesion NOT FOUND in _lmw_observables"); flush(stdout)
                    end
                else
                    println("[Heat-GDT WAND] LMW is nothing"); flush(stdout)
                end
            catch e
                println("[Heat-GDT WAND] Error triggering obs_new_lesion: $e"); flush(stdout)
            end
            
            # 2. Enter Edit/Paint mode
            reactToEditMode(MakieEvents.EditModeEvent(), stateObjects)
            
            romcad._heatgdt_mode_active[] = true
            heatgdt_adaptive_contrast[] = true  # Activate self-normalizing adaptive local edges
            mode_desc = heatgdt_one_click_mode[] ? "One-Click Mode (Click to Segment)" : "Wand Mode (Click & Hold to Grow)"
            set_ai_status!("[Heat-GDT] Enabled: $mode_desc (Self-Normalizing Adaptive Edges)")
            
            # Eagerly warm up GPU Heat-GDT pipeline
            vk_ctx = _vk_heat_ctx[]
            if vk_ctx !== nothing
                parentmodule(@__MODULE__).ensure_heatgdt_gpu!(vk_ctx)
            end
            
            println("[Heat-GDT WAND] Mode ON. heat_state=$(_vk_heat_state[] !== nothing), vk_ctx=$(_vk_heat_ctx[] !== nothing), uploaded=$(parentmodule(@__MODULE__)._vk_heat_uploaded[]), diffusivity=$(InferenceClient._heatgdt_diffusivity[] !== nothing), modality=$(heatgdt_edge_modality[]), adaptive_edges=$(heatgdt_adaptive_contrast[])"); flush(stdout)
            
            # Sync GUI dropdown, open segmentation section, and scroll to top
            @async try
                LMW = _get_lmw()
                if LMW !== nothing
                    obs_dict = getfield(LMW, :_lmw_observables)
                    if haskey(obs_dict, :open_sec_seg!)
                        obs_dict[:open_sec_seg!]()
                    end
                    if haskey(obs_dict, :scroll_to_top!)
                        obs_dict[:scroll_to_top!]()
                    end
                    if haskey(obs_dict, :algo_combo_selection)
                        obs_dict[:algo_combo_selection][] = "Heat-GDT"
                    end
                    if haskey(obs_dict, :cb_adaptive)
                        obs_dict[:cb_adaptive].active[] = true
                    end
                end
            catch e
                println("[Heat-GDT WAND] Error syncing GUI: $e"); flush(stdout)
            end
        end
    end
end

# ── Vulkan GPU Heat-GDT Interactive Handlers ─────────────────────────────────

"""
Apply GPU mask to the shared 3D seg_vol array. Since all panels slice from this
same array, marking all panels dirty causes axial+sagittal+coronal to refresh.
"""
function _apply_gpu_mask_to_segvol!(mask_3d::Array{Float32,3}, stateObjects::Vector{StateDataFields})
    tp1 = stateObjects[1]
    seg_vol = nothing
    for dat in tp1.onScrollData.dataToScroll
        if dat.name == "Mask" || dat.name == "segmentation"
            seg_vol = dat.dat
            break
        end
    end
    seg_vol === nothing && return
    
    # Ensure dimensions match
    if size(mask_3d) != size(seg_vol)
        @warn "[Heat-GDT GPU] Mask size $(size(mask_3d)) != seg_vol size $(size(seg_vol))"
        return
    end
    
    active_id = current_active_lesion_id[] > 0 ? current_active_lesion_id[] : 1
    label_val = eltype(seg_vol)(active_id)
    theta = heatgdt_theta[]
    
    # Write all voxels above threshold into the 3D seg_vol
    @inbounds for k in axes(mask_3d, 3), j in axes(mask_3d, 2), i in axes(mask_3d, 1)
        if mask_3d[i, j, k] >= theta
            seg_vol[i, j, k] = label_val
        end
    end
end

function _find_pet_vol(stateObjects::Vector{StateDataFields})
    isempty(stateObjects) && return nothing
    for dat in stateObjects[1].onScrollData.dataToScroll
        if dat.name == "PET"
            return dat.dat
        end
    end
    return nothing
end

function _get_pet_diffusivity_for_detect(fallback_diff)
    cur_tp = InferenceClient._heatgdt_diffusivity_tp[]
    key = (cur_tp, :pet_only)
    if haskey(_tp_diffusivity_cache, key)
        return _tp_diffusivity_cache[key]
    end
    return fallback_diff
end

function _ensure_gpu_smoothing_synced!(heat_state, vk_ctx)
    if heat_state !== nothing && vk_ctx !== nothing && heat_state.diffusivity_uploaded
        target_sigma = Float32(heatgdt_smoothing_sigma[])
        if abs(heat_state.current_smoothing_sigma - target_sigma) > 0.01f0
            VulkanHeatDiffusion.apply_gaussian_smoothing!(heat_state, vk_ctx, target_sigma)
        end
    end
end

function _compute_heat_edge_controls(diff_vol, cx::Int, cy::Int, cz::Int, K_val::Int, spacing; keep_K::Bool=false)
    s_boost = 1.0f0
    edge_params = (0.0f0, 0.0f0, 12.0f0, 0.85f0)
    K_out = K_val
    if heatgdt_edge_modality[] === :ct_only
        sens = clamp(Float32(heatgdt_sensitivity[]), 0.5f0, 2.0f0)
        if heatgdt_adaptive_contrast[]
            # Preserve calibrated TotalSeg CT barriers directly (no E_bg subtraction or tubular erasure)
            return sens, (0.0f0, 0.0f0, clamp(12.0f0 * sens, 6.0f0, 24.0f0), 0.85f0), K_out
        end
        return s_boost, edge_params, K_out
    end
    if heatgdt_adaptive_contrast[] && diff_vol !== nothing
        mean_sp = (spacing[1] + spacing[2] + spacing[3]) / 3.0
        R_phys = max(10.0, 3.0 + 2.0 * sqrt(K_val * 0.16) * mean_sp)
        sigma = heatgdt_smoothing_sigma[]
        s_boost = VulkanHeatDiffusion.compute_frontier_edge_scale(
            diff_vol, cx, cy, cz, R_phys, spacing;
            sensitivity=heatgdt_sensitivity[], smoothing_sigma=sigma
        )
        if heatgdt_directional_normalization[]
            edge_params = VulkanHeatDiffusion.compute_directional_relative_edge_params(
                diff_vol, cx, cy, cz, R_phys, spacing;
                sensitivity=heatgdt_sensitivity[], smoothing_sigma=sigma
            )
            if length(edge_params) >= 12 && edge_params[12] > 0.5f0
                if !keep_K
                    K_out = max(K_out, 140)
                end
                s_boost = min(s_boost, 1.25f0)
            end
        else
            edge_params = VulkanHeatDiffusion.compute_local_relative_edge_params(
                diff_vol, cx, cy, cz, R_phys, spacing;
                sensitivity=heatgdt_sensitivity[], smoothing_sigma=sigma
            )
        end
    end
    return s_boost, edge_params, K_out
end

function _maybe_auto_set_pet_dilation!(heat_state, diff_vol, pet_vol, cx::Int, cy::Int, cz::Int, edge_params)::Int
    pet_diff = _get_pet_diffusivity_for_detect(diff_vol)
    strong_pet = VulkanHeatDiffusion.detect_strong_pet_lesion_edges(heat_state, pet_diff, pet_vol, cx, cy, cz, edge_params)
    if strong_pet
        heatgdt_auto_dilation_active[] = true
        if heatgdt_dilation[] != 2
            heatgdt_dilation[] = 2
        end
        heat_state.current_dilation_radius = 2
        @info "[Heat-GDT] Strong PET edges detected near ($cx,$cy,$cz) — auto-setting dilation to 2 voxels"
    elseif heatgdt_auto_dilation_active[]
        heatgdt_auto_dilation_active[] = false
        if heatgdt_dilation[] != 0
            heatgdt_dilation[] = 0
        end
        heat_state.current_dilation_radius = 0
    else
        heat_state.current_dilation_radius = heatgdt_dilation[]
    end
    return heatgdt_dilation[]
end

function _sync_heatgdt_mask_state!(
    stateObjects::Vector{StateDataFields},
    seg_vol,
    target_id::Int,
    heat_state;
    bbox::Union{Nothing, Tuple{NTuple{3, Int}, NTuple{3, Int}}}=nothing,
    skip_texture_upload::Bool=false,
    defer_heavy::Bool=false
)
    if !skip_texture_upload
        for (pi, state) in enumerate(stateObjects)
            try
                _force_texture_upload!(stateObjects, pi)
            catch
                state.isSliceChanged = true
            end
        end
    end
    seg_vol === nothing && return

    tp_idx = if mri_main_multimodal_mode[]
        p_act = current_hovered_panel[]
        (p_act in (1, 2, 3, 4) && stateObjects[p_act].onScrollData.currentTpIndex >= 0) ? stateObjects[p_act].onScrollData.currentTpIndex : (current_tp_index[] > 0 ? current_tp_index[] : 1)
    else
        current_tp_index[]
    end
    entry = lock(_tp_cache_lock) do
        haskey(tp_data_cache, tp_idx) ? tp_data_cache[tp_idx] : nothing
    end
    if entry !== nothing
        rx = bbox !== nothing ? (bbox[1][1]:bbox[2][1]) : (1:size(seg_vol, 1))
        ry = bbox !== nothing ? (bbox[1][2]:bbox[2][2]) : (1:size(seg_vol, 2))
        rz = bbox !== nothing ? (bbox[1][3]:bbox[2][3]) : (1:size(seg_vol, 3))

        if lymph_node_validation_mode[]
            if entry.anat_i16 !== seg_vol && entry.anat_i16 !== nothing
                @views entry.anat_i16[rx, ry, rz] .= seg_vol[rx, ry, rz]
            end
            if entry.anatomy !== seg_vol && entry.anatomy !== nothing
                @views entry.anatomy[rx, ry, rz] .= UInt16.(max.(0, seg_vol[rx, ry, rz]))
            end
            mark_tp_anatomy_dirty!(tp_idx)
            if target_id > 0
                mark_expert_edit!(target_id)
                if !defer_heavy
                    invalidate_and_recompute_lesion_metrics_async!(target_id, tp_idx, entry.anat_i16 !== nothing ? entry.anat_i16 : seg_vol)
                end
            end
        else
            if entry.mask isa Array{Int8, 3}
                @views entry.mask[rx, ry, rz] .= clamp.(seg_vol[rx, ry, rz], Int8(-128), Int8(127))
            elseif entry.mask !== seg_vol
                @views entry.mask[rx, ry, rz] .= seg_vol[rx, ry, rz]
            end
            if entry.mask_i16 !== seg_vol
                @views entry.mask_i16[rx, ry, rz] .= seg_vol[rx, ry, rz]
            end
            mark_tp_mask_dirty!(tp_idx)
            if target_id > 0
                mark_expert_edit!(target_id)
                if !defer_heavy
                    invalidate_and_recompute_lesion_metrics_async!(target_id, tp_idx, seg_vol)
                end
            end
        end

        if !defer_heavy && heat_state !== nothing && (tp_idx in mri_compare_tps || mri_main_multimodal_mode[] || mri_compare_mode[])
            b_min = heat_state.current_box_min
            b_max = heat_state.current_box_max
            bbox_heat = (b_min[1]:b_max[1], b_min[2]:b_max[2], b_min[3]:b_max[3])
            sync_mri_mask_across_modalities!(tp_idx, bbox_heat)
            for pi in 1:length(stateObjects)
                try
                    _force_texture_upload!(stateObjects, pi)
                catch; end
            end
        end
    end
end

function _panel_slice_dim_for_heatgdt(panel_idx::Int, state::StateDataFields)::Int
    if (mri_main_multimodal_mode[] && panel_idx in (1, 2, 3, 4)) || (mri_compare_mode[] && panel_idx in (6, 7, 8, 9))
        return Int(state.onScrollData.dimensionToScroll)
    elseif panel_idx in (3, 8)
        return 1
    elseif panel_idx in (4, 9)
        return 2
    else
        return 3
    end
end

function _collect_heatgdt_slice_targets(
    stateObjects::Vector{StateDataFields},
    box_min::NTuple{3, Int},
    box_max::NTuple{3, Int};
    check_box::Bool=true,
    require_visible::Bool=true
)
    target_tex_name = lymph_node_validation_mode[] ? "Anatomy" : "Mask"
    targets = VulkanHeatDiffusion.SliceRenderTarget[]
    panel_indices = Int[]
    n_panels = min(length(stateObjects), 10)
    sizehint!(targets, n_panels)
    sizehint!(panel_indices, n_panels)
    for panel_idx in 1:n_panels
        if (compare_mode[] || mri_compare_mode[]) && !mri_main_multimodal_mode[] && panel_idx >= 5
            continue
        end
        state = stateObjects[panel_idx]
        if state.calcDimsStruct.mainQuadVertSize <= 0 || all(iszero, state.calcDimsStruct.mainImageQuadVert)
            continue
        end
        obj = state.mainForDisplayObjects
        if obj === nothing || obj.vulkanTextures === nothing || isempty(obj.vulkanTextures) || state.currentlyDispDat === nothing
            continue
        end
        if require_visible && obj.listOfTextSpecifications !== nothing
            ts = nothing
            for cand in obj.listOfTextSpecifications
                if cand.name == target_tex_name || (!lymph_node_validation_mode[] && cand.name == "segmentation")
                    ts = cand
                    break
                end
            end
            if ts !== nothing && !ts.isVisible
                continue
            end
        end
        tex_idx = findfirst(d -> d.name == target_tex_name || (!lymph_node_validation_mode[] && d.name == "segmentation"), state.onScrollData.dataToScroll)
        if tex_idx === nothing || tex_idx > length(obj.vulkanTextures)
            continue
        end
        vk_tex = obj.vulkanTextures[tex_idx]
        sdim = _panel_slice_dim_for_heatgdt(panel_idx, state)
        snum = Int(state.currentlyDispDat.sliceNumber)
        snum <= 0 && continue
        if check_box && box_min[1] <= box_max[1] && (snum < box_min[sdim] || snum > box_max[sdim])
            continue
        end
        push!(targets, VulkanHeatDiffusion.SliceRenderTarget(vk_tex, sdim, snum - 1))
        push!(panel_indices, panel_idx)
    end
    return targets, panel_indices, target_tex_name
end

function _sync_heatgdt_display_slices_mem!(
    stateObjects::Vector{StateDataFields},
    panel_indices::Vector{Int},
    seg_vol,
    target_tex_name::String
)
    seg_vol === nothing && return
    for panel_idx in panel_indices
        state = stateObjects[panel_idx]
        obj = state.mainForDisplayObjects
        state.currentlyDispDat === nothing && continue
        sdim = _panel_slice_dim_for_heatgdt(panel_idx, state)
        snum = Int(state.currentlyDispDat.sliceNumber)
        (snum < 1 || snum > size(seg_vol, sdim)) && continue
        for td in state.currentlyDispDat.listOfDataAndImageNames
            if td.name == target_tex_name || (!lymph_node_validation_mode[] && td.name == "segmentation")
                sl = if sdim == 1
                    @view seg_vol[snum, :, :]
                elseif sdim == 2
                    @view seg_vol[:, snum, :]
                else
                    @view seg_vol[:, :, snum]
                end
                if size(td.dat) == size(sl)
                    @views td.dat .= eltype(td.dat).(sl)
                end
                break
            end
        end
        if obj !== nothing && obj.vulkanPipelineState !== nothing
            obj.vulkanPipelineState.ubo_dirty = true
        end
    end
end

function _kick_posthoc_rank_cache_async!(
    u_box, seg_vol,
    box_min::NTuple{3, Int}, box_max::NTuple{3, Int},
    label_val, seed_xyz::NTuple{3, Int}, spacing
)
    u_box === nothing && return nothing
    _posthoc_cache_gen[] += 1
    gen = _posthoc_cache_gen[]
    cmin = CartesianIndex(box_min[1], box_min[2], box_min[3])
    cmax = CartesianIndex(box_max[1], box_max[2], box_max[3])
    mask_box = BitArray(@view(seg_vol[box_min[1]:box_max[1], box_min[2]:box_max[2], box_min[3]:box_max[3]]) .== label_val)
    size(u_box) == size(mask_box) || return nothing
    u_copy = copy(u_box)
    _heatgdt_posthoc_rank_cache[] = nothing
    @async begin
        try
            sleep(0.08)
            _posthoc_cache_gen[] == gen || return
            rc = _build_posthoc_rank_cache(u_copy, mask_box, cmin, cmax, seed_xyz, spacing)
            if _posthoc_cache_gen[] == gen
                _heatgdt_posthoc_rank_cache[] = rc
            end
        catch e
            @debug "[Heat-GDT Post-Hoc] Async rank cache build failed: $e"
        end
    end
    return nothing
end

function _update_heatgdt_posthoc_vulkan_preview!(
    stateObjects::Vector{StateDataFields},
    heat_state, vk_ctx,
    seg_vol, label_val,
    box_min, box_max;
    upload_mask::Bool=true
)::Bool
    (heat_state === nothing || vk_ctx === nothing || !heat_state.is_initialized) && return false
    bmin = (Int(box_min[1]), Int(box_min[2]), Int(box_min[3]))
    bmax = (Int(box_max[1]), Int(box_max[2]), Int(box_max[3]))
    if upload_mask
        ok = VulkanHeatDiffusion.upload_mask_box_to_gpu!(heat_state, vk_ctx, seg_vol, label_val, bmin, bmax)
        !ok && return false
    end

    targets, panel_indices, target_tex_name = _collect_heatgdt_slice_targets(
        stateObjects, bmin, bmax; check_box=true, require_visible=false
    )
    _sync_heatgdt_display_slices_mem!(stateObjects, panel_indices, seg_vol, target_tex_name)

    isempty(targets) && return true
    return VulkanHeatDiffusion.render_slices_to_textures!(
        heat_state, vk_ctx, targets, UInt32(label_val);
        source=:mask, theta=0.5f0, dilation_radius=0,
        use_box=true, box_min=bmin, box_max=bmax
    )
end

const _POSTHOC_FINALIZE_LOCK = ReentrantLock()
const _POSTHOC_FINALIZE_TIMER = Ref{Union{Nothing, Timer}}(nothing)
const _POSTHOC_FINALIZE_PENDING = Ref{Any}(nothing)

function flush_posthoc_finalize!(; skip_action::Union{Nothing, String}=nothing, skip_rank_cache::Bool=false)
    pending = lock(_POSTHOC_FINALIZE_LOCK) do
        t = _POSTHOC_FINALIZE_TIMER[]
        if t !== nothing
            try; close(t); catch; end
            _POSTHOC_FINALIZE_TIMER[] = nothing
        end
        p = _POSTHOC_FINALIZE_PENDING[]
        if p !== nothing && skip_action !== nothing && p.action == skip_action
            return nothing
        end
        _POSTHOC_FINALIZE_PENDING[] = nothing
        return p
    end
    pending === nothing && return false
    try
        if pending.apply_mask && pending.heat_state !== nothing && pending.vk_ctx !== nothing && pending.seg_vol !== nothing
            if pending.undo_labels !== nothing
                @views pending.seg_vol[pending.bmin[1]:pending.bmax[1], pending.bmin[2]:pending.bmax[2], pending.bmin[3]:pending.bmax[3]] .= pending.undo_labels
            end
            VulkanHeatDiffusion.redilate_current_mask!(pending.heat_state, pending.vk_ctx, pending.dilation;
                theta=pending.theta, copy_box_to_cpu=true)
            VulkanHeatDiffusion.apply_box_mask_to_segvol!(
                pending.heat_state, pending.seg_vol, eltype(pending.seg_vol)(pending.target_id);
                theta=pending.theta
            )
            _, p_indices, t_name = _collect_heatgdt_slice_targets(
                pending.stateObjects, pending.bmin, pending.bmax; check_box=true
            )
            _sync_heatgdt_display_slices_mem!(pending.stateObjects, p_indices, pending.seg_vol, t_name)
            _sync_heatgdt_mask_state!(
                pending.stateObjects, pending.seg_vol, pending.target_id, pending.heat_state;
                bbox=(pending.bmin, pending.bmax), skip_texture_upload=true, defer_heavy=true
            )
        end
        if !skip_rank_cache && pending.refresh_rank_cache && pending.heat_state !== nothing && pending.vk_ctx !== nothing
            _refresh_posthoc_rank_cache_from_gpu!(
                pending.heat_state, pending.vk_ctx, pending.seg_vol,
                eltype(pending.seg_vol)(pending.target_id),
                (pending.heat_state.seed_x, pending.heat_state.seed_y, pending.heat_state.seed_z),
                HEAT_GDT_LAST_SPACING[]
            )
        end
        if pending.target_id > 0
            invalidate_and_recompute_lesion_metrics_async!(pending.target_id, pending.tp_idx, pending.seg_vol)
        end
        if pending.heat_state !== nothing && (pending.tp_idx in mri_compare_tps || mri_main_multimodal_mode[] || mri_compare_mode[])
            bbox_heat = (pending.bmin[1]:pending.bmax[1], pending.bmin[2]:pending.bmax[2], pending.bmin[3]:pending.bmax[3])
            sync_mri_mask_across_modalities!(pending.tp_idx, bbox_heat)
            for pi in 1:length(pending.stateObjects)
                try; _force_texture_upload!(pending.stateObjects, pi); catch; end
            end
        end
        LER = parentmodule(parentmodule(@__MODULE__)).LesionEditsRecorder
        rc_now = _heatgdt_posthoc_rank_cache[]
        LER.record_posthoc_event!(pending.tp_idx, pending.target_id, pending.action, pending.seg_vol;
            theta=pending.theta, dilation=pending.dilation,
            auto_dilation=pending.auto_dilation,
            smoothing=pending.smoothing,
            edge_modality=pending.edge_modality,
            posthoc_offset=pending.posthoc_offset,
            raw_heat_box=(rc_now !== nothing ? rc_now.u_box : pending.raw_u),
            raw_box_origin=(rc_now !== nothing ? (rc_now.box_min[1], rc_now.box_min[2], rc_now.box_min[3]) : pending.raw_origin))
    catch e
        @debug "[Heat-GDT Post-Hoc] Deferred finalize failed: $e"
    end
    return true
end

function _schedule_posthoc_finalize!(
    stateObjects, seg_vol, target_id::Int, tp_idx::Int, action::String,
    theta::Float32, dilation::Int, auto_dilation::Bool, smoothing::Float32,
    edge_modality::String, posthoc_offset::Float64,
    raw_u, raw_origin, bmin::NTuple{3, Int}, bmax::NTuple{3, Int},
    heat_state, vk_ctx;
    refresh_rank_cache::Bool=false,
    apply_mask::Bool=false,
    undo_labels=nothing,
    delay_s::Float64=0.25
)
    lock(_POSTHOC_FINALIZE_LOCK) do
        old_t = _POSTHOC_FINALIZE_TIMER[]
        if old_t !== nothing
            try; close(old_t); catch; end
        end
        _POSTHOC_FINALIZE_PENDING[] = (
            stateObjects=stateObjects, seg_vol=seg_vol, target_id=target_id, tp_idx=tp_idx,
            action=action, theta=theta, dilation=dilation, auto_dilation=auto_dilation,
            smoothing=smoothing, edge_modality=edge_modality, posthoc_offset=posthoc_offset,
            raw_u=raw_u, raw_origin=raw_origin, bmin=bmin, bmax=bmax,
            heat_state=heat_state, vk_ctx=vk_ctx, refresh_rank_cache=refresh_rank_cache,
            apply_mask=apply_mask, undo_labels=undo_labels
        )
        _POSTHOC_FINALIZE_TIMER[] = Timer(delay_s) do _
            try; flush_posthoc_finalize!(); catch; end
        end
    end
end

"""
    execute_one_click_heatgdt!(stateObjects::Vector{StateDataFields}, cx::Int, cy::Int, cz::Int;
                               K::Union{Int, Nothing}=nothing,
                               theta::Union{Float32, Nothing}=nothing,
                               active_id::Union{Int, Nothing}=nothing)

Executes a complete single-click Heat-GDT segmentation on the active lesion seeded at (cx, cy, cz).
Runs K diffusion steps on the GPU (or CPU fallback), commits the discrete segmentation to seg_vol,
updates all 2D slice textures, and synchronizes with the timepoint cache.
"""
const _oneclick_already_presented = Ref{Bool}(false)

function execute_one_click_heatgdt!(stateObjects::Vector{StateDataFields}, cx::Int, cy::Int, cz::Int;
                                   K::Union{Int, Nothing}=nothing,
                                   theta::Union{Float32, Nothing}=nothing,
                                   active_id::Union{Int, Nothing}=nothing)
    try; flush_posthoc_finalize!(; skip_rank_cache=true); catch; end
    _oneclick_already_presented[] = false
    _posthoc_cache_gen[] += 1
    t_start = time()
    if isempty(stateObjects)
        @warn "[Heat-GDT 1-Click] stateObjects is empty"
        return false
    end
    tp1 = stateObjects[1]
    
    # 1. Resolve volumes
    seg_vol = nothing
    ct_vol = nothing
    pet_vol = nothing
    for dat in tp1.onScrollData.dataToScroll
        if (dat.name == "Mask" || dat.name == "segmentation") && seg_vol === nothing
            seg_vol = dat.dat
        elseif dat.name == "CT" && ct_vol === nothing
            ct_vol = dat.dat
        elseif dat.name == "PET" && pet_vol === nothing
            pet_vol = dat.dat
        end
    end
    if seg_vol === nothing
        set_ai_status!("[Heat-GDT 1-Click] No segmentation mask found")
        println("[Heat-GDT 1-Click] FAILED: seg_vol is nothing"); flush(stdout)
        return false
    end
    if !checkbounds(Bool, seg_vol, cx, cy, cz)
        set_ai_status!("[Heat-GDT 1-Click] Seed ($cx,$cy,$cz) out of bounds")
        println("[Heat-GDT 1-Click] FAILED: seed ($cx,$cy,$cz) out of bounds for seg_vol $(size(seg_vol))"); flush(stdout)
        return false
    end

    # 2. Parameters
    K_val = K !== nothing ? K : heatgdt_K[]
    theta_val = theta !== nothing ? Float32(theta) : Float32(heatgdt_theta[])
    target_id = active_id !== nothing ? active_id : (current_active_lesion_id[] > 0 ? current_active_lesion_id[] : 1)
    label_val = eltype(seg_vol)(target_id)

    # 3. Spacing
    ct_spacing = try
        tp1.onScrollData.dataToScrollDims.voxelSize
    catch
        (1.0, 1.0, 1.0)
    end
    if any(s <= 0 for s in ct_spacing)
        ct_spacing = (1.0, 1.0, 1.0)
    end

    # 4. In Multimodal Quad or timepoint view, ensure correct timepoint diffusivity is loaded
    if mri_main_multimodal_mode[]
        p_act = current_hovered_panel[]
        if !(p_act in (1, 2, 3, 4)); p_act = 1; end
        target_tp = stateObjects[p_act].onScrollData.currentTpIndex
        if target_tp >= 0 && InferenceClient._heatgdt_diffusivity_tp[] != target_tp
            reload_heatgdt_diffusivity_for_tp!(target_tp)
        end
    else
        cur_tp = current_tp_index[]
        if cur_tp >= 0 && InferenceClient._heatgdt_diffusivity_tp[] != cur_tp
            reload_heatgdt_diffusivity_for_tp!(cur_tp)
        end
    end

    # 5. Adaptive frontier contrast boost and local relative edge normalization
    diff_vol = InferenceClient._heatgdt_diffusivity[]
    s_boost, edge_params, K_val = _compute_heat_edge_controls(diff_vol, cx, cy, cz, K_val, ct_spacing)

    # 6. Check GPU readiness
    heat_state = _vk_heat_state[]
    vk_ctx = _vk_heat_ctx[]
    gpu_ready = heat_state !== nothing && vk_ctx !== nothing && heat_state.diffusivity_uploaded && parentmodule(@__MODULE__)._vk_heat_uploaded[]
    if !gpu_ready && vk_ctx !== nothing
        parentmodule(@__MODULE__).ensure_heatgdt_gpu!(vk_ctx)
        heat_state = _vk_heat_state[]
        gpu_ready = heat_state !== nothing && heat_state.diffusivity_uploaded && parentmodule(@__MODULE__)._vk_heat_uploaded[]
    end

    vox_count = 0
    is_anat_hg = lymph_node_validation_mode[]
    tp_idx = _active_tp_for_mask_edit(stateObjects)
    undo_bmin = nothing
    undo_bmax = nothing
    undo_pre_box = nothing
    prev_heat_snap = nothing
    rec_ev_before_oneclick = 0
    try
        rec_ev_before_oneclick = parentmodule(parentmodule(@__MODULE__)).LesionEditsRecorder.get_pending_event_count(tp_idx, Int(target_id))
    catch; end

    local rec_raw_heat_box = nothing
    local rec_raw_box_origin = nothing
    local rec_auto_dil = false
    local used_gpu_targets = false
    local gpu_panel_indices = Int[]
    local target_tex_name = is_anat_hg ? "Anatomy" : "Mask"
    if gpu_ready
        # Snapshot previous Heat-GDT state on GPU & CPU BEFORE overwriting buffers
        gpu_backed = VulkanHeatDiffusion.backup_heat_state_gpu!(heat_state, vk_ctx)
        prev_heat_snap = _capture_heatgdt_undo_state(heat_state, vk_ctx; gpu_backed_for_next=gpu_backed)

        # Update UBO minAndMaxValue for active ID
        u_active = UInt32(target_id)
        for state in stateObjects
            obj = state.mainForDisplayObjects
            if obj !== nothing && obj.listOfTextSpecifications !== nothing
                for ts in obj.listOfTextSpecifications
                    if (ts.name == "Mask" || ts.name == "segmentation") && !isempty(ts.minAndMaxValue)
                        if ts.minAndMaxValue[1] > u_active || ts.minAndMaxValue[2] < u_active
                            ts.minAndMaxValue[1] = min(ts.minAndMaxValue[1], Float32(u_active))
                            ts.minAndMaxValue[2] = max(ts.minAndMaxValue[2], Float32(u_active))
                            if obj.vulkanPipelineState !== nothing
                                obj.vulkanPipelineState.ubo_dirty = true
                            end
                        end
                    end
                end
            end
        end

        HEAT_GDT_LAST_SPACING[] = ct_spacing
        HEAT_GDT_LAST_K[] = K_val
        HEAT_GDT_LAST_THETA[] = theta_val
        _ensure_gpu_smoothing_synced!(heat_state, vk_ctx)

        gpu_targets, gpu_panel_indices, target_tex_name = _collect_heatgdt_slice_targets(
            stateObjects, (1, 1, 1), (0, 0, 0); check_box=false
        )
        # Clear stale auto-PET dilation carried over from a previous lesion before previewing on GPU
        if heatgdt_auto_dilation_active[]
            heatgdt_auto_dilation_active[] = false
            if heatgdt_dilation[] != 0
                heatgdt_dilation[] = 0
            end
        end
        initial_dil_vox = clamp(heatgdt_dilation[], 0, 3)

        if !isempty(gpu_targets)
            # Zero-copy fused GPU path: clear dirty bbox + seed + K steps + render visible panels
            VulkanHeatDiffusion.seed_and_step_and_render!(
                heat_state, vk_ctx, cx, cy, cz, K_val, gpu_targets, u_active;
                seed_radius=1, theta=theta_val, dilation_radius=initial_dil_vox,
                spacing=ct_spacing, s_boost=s_boost, edge_params=edge_params
            )
            for pidx in gpu_panel_indices
                p_obj = stateObjects[pidx].mainForDisplayObjects
                if p_obj !== nothing && p_obj.vulkanPipelineState !== nothing
                    p_obj.vulkanPipelineState.ubo_dirty = true
                end
            end
            if _present_frame_callback[] !== nothing
                _present_frame_callback[]()
                _oneclick_already_presented[] = true
            end
            used_gpu_targets = true
            # End-of-operation single extraction + PET auto-dilation check
            VulkanHeatDiffusion.run_incremental_steps!(heat_state, vk_ctx, 0;
                theta=theta_val, copy_box_to_cpu=true, spacing=ct_spacing, s_boost=s_boost, edge_params=edge_params, dilation_radius=0)
            dil_vox = _maybe_auto_set_pet_dilation!(heat_state, diff_vol, pet_vol, cx, cy, cz, edge_params)
            rec_auto_dil = heatgdt_auto_dilation_active[]
            if dil_vox > 0
                VulkanHeatDiffusion.redilate_current_mask!(heat_state, vk_ctx, dil_vox; theta=theta_val, copy_box_to_cpu=true)
                if dil_vox != initial_dil_vox
                    VulkanHeatDiffusion.render_slices_to_textures!(
                        heat_state, vk_ctx, gpu_targets, u_active;
                        source=:mask, theta=0.5f0, dilation_radius=0,
                        use_box=true, box_min=heat_state.current_box_min, box_max=heat_state.current_box_max
                    )
                    _oneclick_already_presented[] = false
                end
            end
        else
            # Headless / no-VkTexture GPU path
            VulkanHeatDiffusion.seed_only!(heat_state, vk_ctx, cx, cy, cz; seed_radius=1, spacing=ct_spacing, s_boost=s_boost, edge_params=edge_params)
            VulkanHeatDiffusion.run_incremental_steps!(heat_state, vk_ctx, K_val;
                theta=theta_val, copy_box_to_cpu=true, spacing=ct_spacing, s_boost=s_boost, edge_params=edge_params, dilation_radius=0)
            dil_vox = _maybe_auto_set_pet_dilation!(heat_state, diff_vol, pet_vol, cx, cy, cz, edge_params)
            rec_auto_dil = heatgdt_auto_dilation_active[]
            if dil_vox > 0
                VulkanHeatDiffusion.redilate_current_mask!(heat_state, vk_ctx, dil_vox; theta=theta_val, copy_box_to_cpu=true)
            end
        end

        # Populate undo state for post-hoc size / dilation / smoothing adjustment
        box_min = heat_state.current_box_min
        box_max = heat_state.current_box_max
        undo_bmin = CartesianIndex(box_min[1], box_min[2], box_min[3])
        undo_bmax = CartesianIndex(box_max[1], box_max[2], box_max[3])
        undo_pre_box = Int16.(seg_vol[box_min[1]:box_max[1], box_min[2]:box_max[2], box_min[3]:box_max[3]])
        HEAT_GDT_UNDO_BOX_MIN[] = undo_bmin
        HEAT_GDT_UNDO_BOX_MAX[] = undo_bmax
        HEAT_GDT_UNDO_LABELS[] = UInt16.(max.(0, undo_pre_box))
        HEAT_GDT_LAST_SEG_VOL[] = seg_vol
        HEAT_GDT_LAST_TARGET_ID[] = UInt16(target_id)

        # Commit discrete mask & capture raw heat box for recorder without blocking on rank-cache sort
        vox_count = VulkanHeatDiffusion.apply_box_mask_to_segvol!(heat_state, seg_vol, label_val; theta=theta_val)
        rec_raw_heat_box = VulkanHeatDiffusion.read_heat_box_to_cpu(heat_state, vk_ctx)
        if rec_raw_heat_box !== nothing
            rec_raw_box_origin = (box_min[1], box_min[2], box_min[3])
        end
        _kick_posthoc_rank_cache_async!(rec_raw_heat_box, seg_vol, box_min, box_max, label_val, (cx, cy, cz), ct_spacing)
        heatgdt_posthoc_size_offset[] = 0.0
    else
        # CPU Fallback
        used_gpu_targets = false
        gpu_panel_indices = Int[]
        target_tex_name = lymph_node_validation_mode[] ? "Anatomy" : "Mask"
        prev_heat_snap = _capture_heatgdt_undo_state(heat_state, vk_ctx; gpu_backed_for_next=false)
        if ct_vol !== nothing
            pts = zeros(Float32, size(ct_vol))
            pts[cx, cy, cz] = 1.0f0
            pet_safe = pet_vol !== nothing ? pet_vol : zeros(Float32, size(ct_vol))
            raw_heat_ref = Ref{Any}(nothing)
            mask_cpu = InferenceClient.run_heatgdt(ct_vol, pet_safe, pts, cx, cy, cz;
                K=K_val, theta=theta_val, spacing=ct_spacing, s_boost=s_boost, edge_params=edge_params,
                raw_heat_out=raw_heat_ref)
            if raw_heat_ref[] !== nothing
                rec_raw_heat_box = raw_heat_ref[]
                rec_raw_box_origin = (cx - 32, cy - 32, cz - 32)
            end
            if mask_cpu !== nothing
                if size(mask_cpu) == size(seg_vol)
                    nz = findall(>(0), mask_cpu)
                    vox_count = length(nz)
                    if !isempty(nz)
                        xs = [c[1] for c in nz]; ys = [c[2] for c in nz]; zs = [c[3] for c in nz]
                        undo_bmin = CartesianIndex(minimum(xs), minimum(ys), minimum(zs))
                        undo_bmax = CartesianIndex(maximum(xs), maximum(ys), maximum(zs))
                        undo_pre_box = Int16.(seg_vol[undo_bmin:undo_bmax])
                        seg_vol[mask_cpu .> 0] .= label_val
                    end
                else
                    w, h, d = size(seg_vol)
                    rx = max(1, cx - 32):min(w, cx + 31)
                    ry = max(1, cy - 32):min(h, cy + 31)
                    rz = max(1, cz - 32):min(d, cz + 31)
                    undo_bmin = CartesianIndex(first(rx), first(ry), first(rz))
                    undo_bmax = CartesianIndex(last(rx), last(ry), last(rz))
                    undo_pre_box = Int16.(seg_vol[rx, ry, rz])
                    InferenceClient.insert_patch!(seg_vol, mask_cpu, cx, cy, cz; label_val=label_val)
                    vox_count = count(==(label_val), @view seg_vol[rx, ry, rz])
                end
            end
        end
    end

    if undo_bmin !== nothing && undo_bmax !== nothing && undo_pre_box !== nothing
        _push_mask_box_undo!(
            "Heat-GDT 1-Click (lesion $target_id)",
            tp_idx, Int(target_id), is_anat_hg, seg_vol,
            undo_bmin, undo_bmax, undo_pre_box, stateObjects;
            heat_prev=prev_heat_snap, restore_heat=true, revert_recorder=true,
            recorder_target_events=rec_ev_before_oneclick
        )
    end

    # 7. Keep in-memory 2D slices synchronized without forcing full CT/PET texture re-uploads when GPU rendered directly
    if used_gpu_targets
        _sync_heatgdt_display_slices_mem!(stateObjects, gpu_panel_indices, seg_vol, target_tex_name)
    else
        for pi in 1:length(stateObjects)
            try
                _force_texture_upload!(stateObjects, pi)
            catch
                stateObjects[pi].isSliceChanged = true
            end
        end
    end

    # 8. Synchronize discrete mask bbox to TP cache
    tp_idx = if mri_main_multimodal_mode[]
        p_act = current_hovered_panel[]
        (p_act in (1, 2, 3, 4) && stateObjects[p_act].onScrollData.currentTpIndex >= 0) ? stateObjects[p_act].onScrollData.currentTpIndex : (current_tp_index[] > 0 ? current_tp_index[] : 1)
    else
        current_tp_index[]
    end
    entry = lock(_tp_cache_lock) do
        haskey(tp_data_cache, tp_idx) ? tp_data_cache[tp_idx] : nothing
    end
    if entry !== nothing
        if undo_bmin !== nothing && undo_bmax !== nothing
            rx_c = undo_bmin[1]:undo_bmax[1]
            ry_c = undo_bmin[2]:undo_bmax[2]
            rz_c = undo_bmin[3]:undo_bmax[3]
            if entry.mask isa Array{Int8, 3}
                @views entry.mask[rx_c, ry_c, rz_c] .= clamp.(seg_vol[rx_c, ry_c, rz_c], Int8(-128), Int8(127))
            elseif entry.mask !== seg_vol
                @views entry.mask[rx_c, ry_c, rz_c] .= seg_vol[rx_c, ry_c, rz_c]
            end
            if entry.mask_i16 !== seg_vol
                @views entry.mask_i16[rx_c, ry_c, rz_c] .= seg_vol[rx_c, ry_c, rz_c]
            end
        else
            if entry.mask isa Array{Int8, 3}
                entry.mask .= clamp.(seg_vol, Int8(-128), Int8(127))
            elseif entry.mask !== seg_vol
                entry.mask .= seg_vol
            end
            if entry.mask_i16 !== seg_vol
                entry.mask_i16 .= seg_vol
            end
        end
        mark_tp_mask_dirty!(tp_idx)
        mark_expert_edit!(target_id)
        invalidate_and_recompute_lesion_metrics_async!(target_id, tp_idx, seg_vol)
        try
            LER = parentmodule(parentmodule(@__MODULE__)).LesionEditsRecorder
            LER.record_heatgdt_event!(tp_idx, Int(target_id), (cx, cy, cz), seg_vol;
                theta=theta_val, K=K_val, dilation=heatgdt_dilation[],
                auto_dilation=rec_auto_dil,
                smoothing=heatgdt_smoothing_sigma[], edge_modality=string(heatgdt_edge_modality[]),
                posthoc_offset=0.0,
                adaptive_contrast=heatgdt_adaptive_contrast[],
                directional_normalization=heatgdt_directional_normalization[],
                sensitivity=heatgdt_sensitivity[],
                s_boost=Float32(s_boost),
                mode="1-click",
                raw_heat_box=rec_raw_heat_box,
                raw_box_origin=rec_raw_box_origin)
        catch e
            @warn "LesionEditsRecorder record_heatgdt_event! failed (one-shot): $e"
        end
    end

    # 9. Cross-modality sync for MRI if active
    if (tp_idx in mri_compare_tps || mri_main_multimodal_mode[] || mri_compare_mode[]) && heat_state !== nothing
        b_min = heat_state.current_box_min
        b_max = heat_state.current_box_max
        bbox_heat = (b_min[1]:b_max[1], b_min[2]:b_max[2], b_min[3]:b_max[3])
        sync_mri_mask_across_modalities!(tp_idx, bbox_heat)
        for pi in 1:length(stateObjects)
            try; _force_texture_upload!(stateObjects, pi); catch; end
        end
        _oneclick_already_presented[] = false
    end

    dt_ms = (time() - t_start) * 1000.0
    backend_str = gpu_ready ? "GPU" : "CPU"
    set_ai_status!("[Heat-GDT 1-Click ($backend_str)] $(vox_count) voxels (K=$K_val, θ=$theta_val, s_boost=$(round(s_boost, digits=2))) in $(round(dt_ms, digits=1))ms")
    println("[Heat-GDT 1-Click] Committed ($backend_str): seed=($cx,$cy,$cz), K=$K_val, θ=$theta_val, s_boost=$(round(s_boost, digits=2)), voxels=$vox_count, time=$(round(dt_ms, digits=1))ms"); flush(stdout)
    return true
end

"""
GPU Heat-GDT: mouse press starts diffusion — seed the GPU heat field at the cursor's 3D position.
"""
function reactToHeatGDTStart(event::MakieEvents.HeatGDTStartEvent, stateObjects::Vector{StateDataFields})
    try; flush_posthoc_finalize!(; skip_rank_cache=true); catch; end
    _posthoc_cache_gen[] += 1
    println("[Heat-GDT START] Entered reactToHeatGDTStart (window_id=$(event.window_id))"); flush(stdout)
    if event.window_id == 2
        set_ai_status!("[Heat-GDT] Not available on M2 compare screen")
        println("[Heat-GDT START] BLOCKED: window_id==2 (M2 screen)"); flush(stdout)
        return :skip_render
    end
    
    if mri_main_multimodal_mode[]
        p_act = current_hovered_panel[]
        if !(p_act in (1, 2, 3, 4))
            p_act = 1
        end
        target_tp = stateObjects[p_act].onScrollData.currentTpIndex
        if target_tp >= 0 && InferenceClient._heatgdt_diffusivity_tp[] != target_tp
            @info "[Heat-GDT Quad] Switching diffusivity to panel $p_act (TP=$target_tp)"
            reload_heatgdt_diffusivity_for_tp!(target_tp)
        end
    else
        cur_tp = current_tp_index[]
        if cur_tp >= 0 && InferenceClient._heatgdt_diffusivity_tp[] != cur_tp
            @info "[Heat-GDT] Switching diffusivity to current TP=$cur_tp"
            reload_heatgdt_diffusivity_for_tp!(cur_tp)
        end
    end
    
    heat_state = _vk_heat_state[]
    vk_ctx = _vk_heat_ctx[]
    
    if (heat_state === nothing || !heat_state.diffusivity_uploaded || !parentmodule(@__MODULE__)._vk_heat_uploaded[]) && vk_ctx !== nothing
        parentmodule(@__MODULE__).ensure_heatgdt_gpu!(vk_ctx)
        heat_state = _vk_heat_state[]
    end
    
    if heat_state === nothing || vk_ctx === nothing
        set_ai_status!("[Heat-GDT] GPU not initialized — falling back to CPU on release")
        println("[Heat-GDT START] BLOCKED: heat_state=$(heat_state === nothing ? "nothing" : "ok"), vk_ctx=$(vk_ctx === nothing ? "nothing" : "ok")"); flush(stdout)
        return :skip_render
    end
    
    if !parentmodule(@__MODULE__)._vk_heat_uploaded[] || !heat_state.diffusivity_uploaded
        set_ai_status!("[Heat-GDT] GPU not ready: Diffusivity is missing or not uploaded")
        println("[Heat-GDT START] BLOCKED: _vk_heat_uploaded=$(parentmodule(@__MODULE__)._vk_heat_uploaded[]), heat_state.diffusivity_uploaded=$(heat_state.diffusivity_uploaded)"); flush(stdout)
        return :skip_render
    end
    
    tp1 = stateObjects[1]
    if !tp1.valueForMasToSet.is_painting_active
        set_ai_status!("[Heat-GDT] Enter Edit mode first (press E)")
        println("[Heat-GDT START] BLOCKED: is_painting_active=false (edit mode not enabled)"); flush(stdout)
        return :skip_render
    end
    
    cx, cy, cz = 0, 0, 0
    if event.x > 0 && event.y > 0 && !isempty(stateObjects)
        try
            aW = Float64(event.actualWindowWidth > 0 ? event.actualWindowWidth : stateObjects[1].calcDimsStruct.windowWidth)
            aH = Float64(event.actualWindowHeight > 0 ? event.actualWindowHeight : stateObjects[1].calcDimsStruct.windowHeight)
            p_idx = parentmodule(@__MODULE__).ReactOnMouseClickAndDrag._detect_clicked_panel(event.x, event.y, aW, aH, event.window_id, stateObjects)
            if p_idx >= 1 && p_idx <= length(stateObjects)
                pst = stateObjects[p_idx]
                tx, ty = DispUtils.StructsManag.getTextureCoordinatesFromScreen(event.x, event.y, pst.calcDimsStruct, aW, aH)
                cur_sl = pst.currentDisplayedSlice
                cx, cy, cz = parentmodule(@__MODULE__).ReactOnMouseClickAndDrag._map_panel_coords_to_world(p_idx, Int(round(tx)), Int(round(ty)), cur_sl, pst, @__MODULE__)
                current_viewer_position[] = (cx, cy, cz)
            end
        catch e
            @debug "[Heat-GDT] Direct coordinate mapping failed: $e"
        end
    end
    if cx <= 0 || cy <= 0 || cz <= 0
        vpos = current_viewer_position[]
        cx, cy, cz = vpos[1], vpos[2], vpos[3]
    end
    println("[Heat-GDT START] cursor position: ($cx, $cy, $cz)"); flush(stdout)
    if cx <= 0 || cy <= 0 || cz <= 0
        set_ai_status!("[Heat-GDT GPU] Invalid cursor position — move cursor over image first")
        println("[Heat-GDT START] BLOCKED: invalid cursor position ($cx,$cy,$cz)"); flush(stdout)
        return :skip_render
    end
    
    seg_vol = nothing
    for dat in tp1.onScrollData.dataToScroll
        if (lymph_node_validation_mode[] && dat.name == "Anatomy") || (!lymph_node_validation_mode[] && (dat.name == "Mask" || dat.name == "segmentation"))
            seg_vol = dat.dat
            break
        end
    end
    if seg_vol !== nothing && !checkbounds(Bool, seg_vol, cx, cy, cz)
        set_ai_status!("[Heat-GDT GPU] Seed ($cx,$cy,$cz) out of bounds")
        println("[Heat-GDT START] BLOCKED: seed ($cx,$cy,$cz) out of bounds for seg_vol $(size(seg_vol))"); flush(stdout)
        return :skip_render
    end

    if heatgdt_one_click_mode[]
        execute_one_click_heatgdt!(stateObjects, cx, cy, cz)
        _vk_heat_active[] = false
        if _oneclick_already_presented[]
            _oneclick_already_presented[] = false
            return :skip_render
        end
        return nothing
    end
    
    _vk_heat_seed[] = (cx, cy, cz)
    _vk_heat_total_steps[] = 0
    _vk_heat_display_steps[] = 0
    _vk_heat_active[] = true

    active_id = UInt32(current_active_lesion_id[] > 0 ? current_active_lesion_id[] : 1)
    for state in stateObjects
        obj = state.mainForDisplayObjects
        if obj !== nothing && obj.listOfTextSpecifications !== nothing
            for ts in obj.listOfTextSpecifications
                if ts.name == "Mask" || ts.name == "segmentation" || ts.name == "Anatomy"
                    if !isempty(ts.minAndMaxValue)
                        if ts.minAndMaxValue[1] > active_id || ts.minAndMaxValue[2] < active_id
                            ts.minAndMaxValue[1] = min(ts.minAndMaxValue[1], Float32(active_id))
                            ts.minAndMaxValue[2] = max(ts.minAndMaxValue[2], Float32(active_id))
                            if obj.vulkanPipelineState !== nothing
                                obj.vulkanPipelineState.ubo_dirty = true
                            end
                        end
                    end
                end
            end
        end
    end
    _vk_heat_last_dispatch[] = time()
    _vk_heat_start_time[] = time()
    HEAT_GDT_COMMIT_THETA[] = heatgdt_theta[]
    HEAT_GDT_LAST_DISPLAY_THETA[] = HEAT_DISPLAY_RAMP_START
    
    try
        ct_spacing = try
            stateObjects[1].onScrollData.dataToScrollDims.voxelSize
        catch
            (1.0, 1.0, 1.0)
        end
        if any(s <= 0 for s in ct_spacing)
            ct_spacing = (1.0, 1.0, 1.0)
        end

        diff_vol = InferenceClient._heatgdt_diffusivity[]
        K_target = heatgdt_K[]
        s_boost, edge_params, _ = _compute_heat_edge_controls(diff_vol, cx, cy, cz, K_target, ct_spacing; keep_K=true)

        HEAT_GDT_LAST_SPACING[] = ct_spacing
        HEAT_GDT_LAST_K[] = K_target
        _ensure_gpu_smoothing_synced!(heat_state, vk_ctx)

        _wand_gpu_backed[] = VulkanHeatDiffusion.backup_heat_state_gpu!(heat_state, vk_ctx)
        _wand_pre_snapshot[] = _capture_heatgdt_undo_state(heat_state, vk_ctx; gpu_backed_for_next=_wand_gpu_backed[])
        empty!(_wand_pre_voxels)
        _wand_tp_idx[] = _active_tp_for_mask_edit(stateObjects)
        _wand_active_id[] = Int(active_id)
        _wand_stroke_box_min[] = (typemax(Int), typemax(Int), typemax(Int))
        _wand_stroke_box_max[] = (0, 0, 0)

        initial_steps = _wand_initial_steps(K_target)
        theta_val = Float32(heatgdt_theta[])
        HEAT_GDT_LAST_THETA[] = theta_val
        HEAT_GDT_LAST_DISPLAY_THETA[] = theta_val

        # Clear stale auto-PET dilation carried over from a previous lesion before GPU preview
        if heatgdt_auto_dilation_active[]
            heatgdt_auto_dilation_active[] = false
            if heatgdt_dilation[] != 0
                heatgdt_dilation[] = 0
            end
        end

        # Zero-copy GPU Wand start: clear dirty bbox + seed + initial steps + direct GPU slice render (0 CPU copies)
        gpu_targets, gpu_panel_indices, _ = _collect_heatgdt_slice_targets(
            stateObjects, (1, 1, 1), (0, 0, 0); check_box=false
        )
        if !isempty(gpu_targets)
            VulkanHeatDiffusion.seed_and_step_and_render!(
                heat_state, vk_ctx, cx, cy, cz, initial_steps, gpu_targets, active_id;
                seed_radius=1, theta=theta_val, dilation_radius=heatgdt_dilation[],
                spacing=ct_spacing, s_boost=s_boost, edge_params=edge_params
            )
            for pidx in gpu_panel_indices
                p_obj = stateObjects[pidx].mainForDisplayObjects
                if p_obj !== nothing && p_obj.vulkanPipelineState !== nothing
                    p_obj.vulkanPipelineState.ubo_dirty = true
                end
            end
        else
            VulkanHeatDiffusion.seed_only!(heat_state, vk_ctx, cx, cy, cz; seed_radius=1, spacing=ct_spacing, s_boost=s_boost, edge_params=edge_params)
            VulkanHeatDiffusion.run_incremental_steps!(heat_state, vk_ctx, initial_steps;
                theta=theta_val, copy_box_to_cpu=false, spacing=ct_spacing, s_boost=s_boost, edge_params=edge_params, dilation_radius=0)
        end

        _vk_heat_total_steps[] = initial_steps
        _vk_heat_last_dispatch[] = time()
        _wand_stroke_box_min[] = heat_state.current_box_min
        _wand_stroke_box_max[] = heat_state.current_box_max
        set_ai_status!("[Heat-GDT GPU] Growing from ($cx,$cy,$cz)...")
        try; open("/tmp/heatgdt_debug.log", "a") do f; println(f, "[$(round(time(), digits=3))] START: zero-copy seed+$initial_steps steps DONE at ($cx,$cy,$cz), theta=$theta_val, targets=$(length(gpu_targets))"); end; catch; end
    catch e
        _vk_heat_active[] = false
        set_ai_status!("[Heat-GDT GPU] Seed failed: $(sprint(showerror, e))")
        @warn "[Heat-GDT GPU] seed_only! failed" exception=(e, catch_backtrace())
        println("[Heat-GDT START] BLOCKED: seed_only! threw: $(sprint(showerror, e))"); flush(stdout)
        return :skip_render
    end
    
    # Start an async loop to continuously grow the lesion while button is held
    @async begin
        tick_count = 0
        while _vk_heat_active[]
            sleep(0.015)
            ch = main_event_channel[]
            if ch !== nothing && isopen(ch)
                put!(ch, MakieEvents.HeatGDTTickEvent())
                tick_count += 1
            end
        end
    end
    return nothing
end

"""
GPU Heat-GDT: interactive tick — zero GPU→CPU transfer; grows/stamps directly on GPU and writes
visible panels' Mask VkTextures inside a single queue submission.
Returns `:skip_render` when debounced or capped so the consumer skips redundant VSync swapchain waits.
"""
function reactToHeatGDTTick(::MakieEvents.HeatGDTTickEvent, stateObjects::Vector{StateDataFields})
    _dbg(msg) = try; open("/tmp/heatgdt_debug.log", "a") do f; println(f, "[$(round(time(), digits=3))] $msg"); end; catch; end
    
    if !_vk_heat_active[]
        return :skip_render
    end
    
    btn_down = true
    try
        btn_down = parentmodule(@__MODULE__).ReactOnMouseClickAndDrag.is_left_button_down[]
    catch; end
    if !btn_down
        return :skip_render
    end

    now = time()
    tick_interval = _current_heat_tick_interval()
    debounce_elapsed = now - _vk_heat_last_dispatch[]
    if debounce_elapsed < tick_interval
        return :skip_render
    end
    _vk_heat_last_dispatch[] = now
    
    heat_state = _vk_heat_state[]
    vk_ctx = _vk_heat_ctx[]
    if heat_state === nothing || vk_ctx === nothing
        return :skip_render
    end
    
    try
        ct_spacing = try
            stateObjects[1].onScrollData.dataToScrollDims.voxelSize
        catch
            (1.0, 1.0, 1.0)
        end
        if any(s <= 0 for s in ct_spacing)
            ct_spacing = (1.0, 1.0, 1.0)
        end
        
        active_id = UInt32(current_active_lesion_id[] > 0 ? current_active_lesion_id[] : 1)
        theta_val = Float32(heatgdt_theta[])
        HEAT_GDT_LAST_DISPLAY_THETA[] = theta_val
        
        vpos = current_viewer_position[]
        cx, cy, cz = vpos[1], vpos[2], vpos[3]
        old_seed = _vk_heat_seed[]
        dist_vox = sqrt((Float64(cx) - Float64(old_seed[1]))^2 + 
                        (Float64(cy) - Float64(old_seed[2]))^2 + 
                        (Float64(cz) - Float64(old_seed[3]))^2)
        
        diff_vol = InferenceClient._heatgdt_diffusivity[]
        max_wand_steps = max(heatgdt_K[], 200)
        gpu_targets, gpu_panel_indices, _ = _collect_heatgdt_slice_targets(
            stateObjects, (1, 1, 1), (0, 0, 0); check_box=false
        )
        
        t0 = time_ns()
        local steps_this_tick = 0
        if dist_vox >= 2.0
            n_pts = max(1, min(10, round(Int, dist_vox / 2.0)))
            extra_seeds = NTuple{3, Int}[]
            sizehint!(extra_seeds, n_pts)
            for step_i in 1:n_pts
                alpha = step_i / n_pts
                px = clamp(round(Int, Float64(old_seed[1]) + alpha * (Float64(cx) - Float64(old_seed[1]))), 1, heat_state.width)
                py = clamp(round(Int, Float64(old_seed[2]) + alpha * (Float64(cy) - Float64(old_seed[2]))), 1, heat_state.height)
                pz = clamp(round(Int, Float64(old_seed[3]) + alpha * (Float64(cz) - Float64(old_seed[3]))), 1, heat_state.depth)
                push!(extra_seeds, (px, py, pz))
            end
            steps_this_tick = min(clamp(heatgdt_steps_per_frame[], 1, 20), max_wand_steps)
            s_boost, edge_params, _ = _compute_heat_edge_controls(diff_vol, cx, cy, cz, heatgdt_K[], ct_spacing; keep_K=true)
            VulkanHeatDiffusion.step_and_render!(
                heat_state, vk_ctx, steps_this_tick, gpu_targets, active_id;
                theta=theta_val, dilation_radius=heatgdt_dilation[],
                spacing=ct_spacing, s_boost=s_boost, edge_params=edge_params,
                extra_seeds=extra_seeds, seed_radius=1, union_current=true
            )
            _vk_heat_seed[] = (cx, cy, cz)
            _vk_heat_total_steps[] = min(max_wand_steps, _vk_heat_total_steps[] + steps_this_tick)
        else
            steps_this_tick = _wand_steps_per_tick(_vk_heat_total_steps[], max_wand_steps)
            if steps_this_tick <= 0
                return :skip_render
            end
            
            s_boost = heat_state.current_s_boost
            edge_params = heat_state.current_edge_params
            if _vk_heat_total_steps[] >= 30 && length(edge_params) >= 12 && edge_params[12] < 0.5f0
                min_p = min(edge_params[1], edge_params[2], edge_params[3], edge_params[4], edge_params[5], edge_params[6])
                if min_p >= 0.45f0
                    hold_frac = Float32(clamp((_vk_heat_total_steps[] - 20) / max(1, max_wand_steps - 20), 0.0, 1.0))
                    e_bg_cur = edge_params[7]
                    e_bg_target = min_p - 0.04f0
                    e_bg_relaxed = e_bg_cur + 0.55f0 * hold_frac * max(0.0f0, e_bg_target - e_bg_cur)
                    e_clip_relaxed = min(0.96f0, edge_params[8] + 0.10f0 * hold_frac)
                    e_bar_relaxed = max(edge_params[11], e_bg_relaxed + e_clip_relaxed * max(0.02f0, min_p - e_bg_relaxed))
                    edge_params = (
                        edge_params[1], edge_params[2], edge_params[3],
                        edge_params[4], edge_params[5], edge_params[6],
                        e_bg_relaxed, e_clip_relaxed, edge_params[9],
                        edge_params[10], e_bar_relaxed, edge_params[12]
                    )
                end
            end
            VulkanHeatDiffusion.step_and_render!(
                heat_state, vk_ctx, steps_this_tick, gpu_targets, active_id;
                theta=theta_val, dilation_radius=heatgdt_dilation[],
                spacing=ct_spacing, s_boost=s_boost, edge_params=edge_params
            )
            _vk_heat_total_steps[] += steps_this_tick
        end
        t_gpu = time_ns()

        bmin = heat_state.current_box_min
        bmax = heat_state.current_box_max
        prev_min = _wand_stroke_box_min[]
        prev_max = _wand_stroke_box_max[]
        _wand_stroke_box_min[] = (min(prev_min[1], bmin[1]), min(prev_min[2], bmin[2]), min(prev_min[3], bmin[3]))
        _wand_stroke_box_max[] = (max(prev_max[1], bmax[1]), max(prev_max[2], bmax[2]), max(prev_max[3], bmax[3]))

        for pidx in gpu_panel_indices
            p_obj = stateObjects[pidx].mainForDisplayObjects
            if p_obj !== nothing && p_obj.vulkanPipelineState !== nothing
                p_obj.vulkanPipelineState.ubo_dirty = true
            end
        end

        total_ms = (t_gpu - t0) / 1e6
        if PERF_LOG[]
            println("[Heat-GDT GPU Tick] steps=$(steps_this_tick), total_steps=$(_vk_heat_total_steps[]), theta=$(theta_val), fused=$(round(total_ms, digits=2))ms, panels=$(length(gpu_targets))")
        end
        try; open("/tmp/heatgdt_perf.log", "a") do f; println(f, "[Heat-GDT GPU Tick] steps=$(steps_this_tick), total_steps=$(_vk_heat_total_steps[]), theta=$(theta_val), fused=$(round(total_ms, digits=2))ms, panels=$(length(gpu_targets))"); end; catch; end
        yield()
        return nothing
    catch e
        _dbg("TICK EXCEPTION: $(sprint(showerror, e))$(sprint(Base.show_backtrace, catch_backtrace()))")
        @warn "[Heat-GDT GPU] Tick failed" exception=(e, catch_backtrace())
        return :skip_render
    end
end

"""
GPU Heat-GDT: mouse release — final commit of GPU heat tensor to discrete labels in seg_vol,
syncing TP cache, undo history, lesion edits recorder, and any post-hoc auto-dilation.
"""
function reactToHeatGDTStop(::MakieEvents.HeatGDTStopEvent, stateObjects::Vector{StateDataFields})
    if !_vk_heat_active[]; return :skip_render; end
    _vk_heat_active[] = false
    
    heat_state = _vk_heat_state[]
    vk_ctx = _vk_heat_ctx[]
    if heat_state === nothing || vk_ctx === nothing; return :skip_render; end
    
    elapsed = time() - _vk_heat_start_time[]
    commit_theta = Float32(heatgdt_theta[])
    last_display_theta = HEAT_GDT_LAST_DISPLAY_THETA[]
    total_steps = _vk_heat_total_steps[]
    
    try
        tp1 = stateObjects[1]
        seg_vol = nothing
        for dat in tp1.onScrollData.dataToScroll
            if (lymph_node_validation_mode[] && dat.name == "Anatomy") || (!lymph_node_validation_mode[] && (dat.name == "Mask" || dat.name == "segmentation"))
                seg_vol = dat.dat
                break
            end
        end
        
        local wand_pre_union_box = nothing
        local wand_umin_ci = nothing
        local wand_umax_ci = nothing
        local wand_target_id = 0
        local wand_tp_idx = _active_tp_for_mask_edit(stateObjects)
        local wand_is_anat = lymph_node_validation_mode[]
        local wand_prev_heat = _wand_pre_snapshot[]
        local raw_u_w = nothing
        local used_gpu_targets = false
        local gpu_panel_indices = Int[]
        local target_tex_name = wand_is_anat ? "Anatomy" : "Mask"

        if seg_vol !== nothing
            active_id = current_active_lesion_id[] > 0 ? current_active_lesion_id[] : 1
            wand_target_id = Int(active_id)
            label_val = eltype(seg_vol)(active_id)
            
            # Ensure current_box encompasses entire stroke (including any dragged seeds)
            s_min = _wand_stroke_box_min[]
            s_max = _wand_stroke_box_max[]
            w_s, h_s, d_s = size(seg_vol)
            if s_min[1] <= s_max[1]
                cur_bmin = heat_state.current_box_min
                cur_bmax = heat_state.current_box_max
                heat_state.current_box_min = (clamp(min(cur_bmin[1], s_min[1]), 1, w_s), clamp(min(cur_bmin[2], s_min[2]), 1, h_s), clamp(min(cur_bmin[3], s_min[3]), 1, d_s))
                heat_state.current_box_max = (clamp(max(cur_bmax[1], s_max[1]), 1, w_s), clamp(max(cur_bmax[2], s_max[2]), 1, h_s), clamp(max(cur_bmax[3], s_max[3]), 1, d_s))
            end

            # End-of-stroke single extraction at commit_theta + PET auto-dilation check
            VulkanHeatDiffusion.run_incremental_steps!(heat_state, vk_ctx, 0;
                theta=commit_theta, copy_box_to_cpu=true, union_current=true, dilation_radius=0)

            diff_vol = InferenceClient._heatgdt_diffusivity[]
            pet_vol = _find_pet_vol(stateObjects)
            seed_pos = _vk_heat_seed[]
            is_real_hs = heat_state isa VulkanHeatDiffusion.HeatDiffusionState
            dil_vox = is_real_hs ? _maybe_auto_set_pet_dilation!(heat_state, diff_vol, pet_vol,
                seed_pos[1], seed_pos[2], seed_pos[3], heat_state.current_edge_params) : heatgdt_dilation[]
            if is_real_hs && dil_vox > 0
                VulkanHeatDiffusion.redilate_current_mask!(heat_state, vk_ctx, dil_vox;
                    theta=commit_theta, copy_box_to_cpu=true)
            end

            # Start/Tick never modified seg_vol on GPU path, so seg_vol still holds pristine pre-stroke labels
            box_min = heat_state.current_box_min
            box_max = heat_state.current_box_max
            pre_box_local = Int16.(seg_vol[box_min[1]:box_max[1], box_min[2]:box_max[2], box_min[3]:box_max[3]])
            wand_umin_ci = CartesianIndex(box_min[1], box_min[2], box_min[3])
            wand_umax_ci = CartesianIndex(box_max[1], box_max[2], box_max[3])
            wand_pre_union_box = pre_box_local

            HEAT_GDT_UNDO_BOX_MIN[] = wand_umin_ci
            HEAT_GDT_UNDO_BOX_MAX[] = wand_umax_ci
            HEAT_GDT_UNDO_LABELS[] = UInt16.(max.(0, pre_box_local))
            HEAT_GDT_LAST_SEG_VOL[] = seg_vol
            HEAT_GDT_LAST_TARGET_ID[] = UInt16(active_id)

            HEAT_GDT_LAST_THETA[] = commit_theta
            HEAT_GDT_LAST_K[] = max(total_steps, heatgdt_K[])

            vox_count = VulkanHeatDiffusion.apply_box_mask_to_segvol!(heat_state, seg_vol, label_val; theta=commit_theta)
            raw_u_w = is_real_hs ? VulkanHeatDiffusion.read_heat_box_to_cpu(heat_state, vk_ctx) : nothing
            _kick_posthoc_rank_cache_async!(raw_u_w, seg_vol, box_min, box_max, label_val, seed_pos, HEAT_GDT_LAST_SPACING[])

            gpu_targets, gpu_panel_indices, target_tex_name = _collect_heatgdt_slice_targets(
                stateObjects, box_min, box_max; check_box=true
            )
            if !isempty(gpu_targets)
                VulkanHeatDiffusion.render_slices_to_textures!(
                    heat_state, vk_ctx, gpu_targets, UInt32(active_id);
                    source=:mask, theta=0.5f0, dilation_radius=0,
                    use_box=true, box_min=box_min, box_max=box_max
                )
                _sync_heatgdt_display_slices_mem!(stateObjects, gpu_panel_indices, seg_vol, target_tex_name)
                used_gpu_targets = true
            end
            println("[Heat-GDT STOP] Committed to seg_vol: commit_theta=$(commit_theta), label=$(active_id), voxels=$(vox_count), total_steps=$(total_steps), elapsed=$(round(elapsed, digits=2))s"); flush(stdout)
        end
        empty!(_wand_pre_voxels)
        _wand_pre_snapshot[] = nothing
        _wand_gpu_backed[] = false

        if wand_umin_ci !== nothing && wand_umax_ci !== nothing && wand_pre_union_box !== nothing && seg_vol !== nothing
            _push_mask_box_undo!(
                "Heat-GDT Wand (lesion $wand_target_id)",
                wand_tp_idx, wand_target_id, wand_is_anat, seg_vol,
                wand_umin_ci, wand_umax_ci, wand_pre_union_box, stateObjects;
                heat_prev=wand_prev_heat, restore_heat=true, revert_recorder=true
            )
        end
        
        if !used_gpu_targets
            for (pi, state) in enumerate(stateObjects)
                try
                    _force_texture_upload!(stateObjects, pi)
                catch e
                    state.isSliceChanged = true
                    @debug "[Heat-GDT STOP] _force_texture_upload! failed for panel $pi: $e"
                end
            end
        end
        
        if seg_vol !== nothing
            tp_idx = if mri_main_multimodal_mode[]
                p_act = current_hovered_panel[]
                (p_act in (1, 2, 3, 4) && stateObjects[p_act].onScrollData.currentTpIndex >= 0) ? stateObjects[p_act].onScrollData.currentTpIndex : (current_tp_index[] > 0 ? current_tp_index[] : 1)
            else
                current_tp_index[]
            end
            entry = lock(_tp_cache_lock) do
                haskey(tp_data_cache, tp_idx) ? tp_data_cache[tp_idx] : nothing
            end
            if entry !== nothing
                bmin_s = heat_state.current_box_min
                bmax_s = heat_state.current_box_max
                rx_s = bmin_s[1]:bmax_s[1]; ry_s = bmin_s[2]:bmax_s[2]; rz_s = bmin_s[3]:bmax_s[3]
                if lymph_node_validation_mode[]
                    if entry.anat_i16 !== seg_vol && entry.anat_i16 !== nothing
                        @views entry.anat_i16[rx_s, ry_s, rz_s] .= seg_vol[rx_s, ry_s, rz_s]
                    end
                    if entry.anatomy !== seg_vol && entry.anatomy !== nothing
                        @views entry.anatomy[rx_s, ry_s, rz_s] .= UInt16.(max.(0, seg_vol[rx_s, ry_s, rz_s]))
                    end
                    mark_tp_anatomy_dirty!(tp_idx)
                    active_id_int = current_active_lesion_id[] > 0 ? current_active_lesion_id[] : 1
                    mark_expert_edit!(active_id_int)
                    invalidate_and_recompute_lesion_metrics_async!(active_id_int, tp_idx, entry.anat_i16 !== nothing ? entry.anat_i16 : seg_vol)
                else
                    if entry.mask isa Array{Int8, 3}
                        @views entry.mask[rx_s, ry_s, rz_s] .= clamp.(seg_vol[rx_s, ry_s, rz_s], Int8(-128), Int8(127))
                    elseif entry.mask !== seg_vol
                        @views entry.mask[rx_s, ry_s, rz_s] .= seg_vol[rx_s, ry_s, rz_s]
                    end
                    if entry.mask_i16 !== seg_vol
                        @views entry.mask_i16[rx_s, ry_s, rz_s] .= seg_vol[rx_s, ry_s, rz_s]
                    end
                    mark_tp_mask_dirty!(tp_idx)
                    active_id_int = current_active_lesion_id[] > 0 ? current_active_lesion_id[] : 1
                    mark_expert_edit!(active_id_int)
                    invalidate_and_recompute_lesion_metrics_async!(active_id_int, tp_idx, seg_vol)
                    try
                        LER = parentmodule(parentmodule(@__MODULE__)).LesionEditsRecorder
                        s_pos = _vk_heat_seed[]
                        raw_org_w = raw_u_w !== nothing ? (bmin_s[1], bmin_s[2], bmin_s[3]) : nothing
                        LER.record_heatgdt_event!(tp_idx, Int(active_id_int), s_pos, seg_vol;
                            theta=commit_theta, K=HEAT_GDT_LAST_K[], dilation=heatgdt_dilation[],
                            auto_dilation=heatgdt_auto_dilation_active[],
                            smoothing=heatgdt_smoothing_sigma[], edge_modality=string(heatgdt_edge_modality[]),
                            posthoc_offset=0.0,
                            adaptive_contrast=heatgdt_adaptive_contrast[],
                            directional_normalization=heatgdt_directional_normalization[],
                            sensitivity=heatgdt_sensitivity[],
                            s_boost=(heat_state !== nothing ? heat_state.current_s_boost : 1.0f0),
                            mode="wand",
                            raw_heat_box=raw_u_w,
                            raw_box_origin=raw_org_w)
                    catch e
                        @warn "LesionEditsRecorder record_heatgdt_event! failed (wand): $e"
                    end
                end
            end
            
            if (tp_idx in mri_compare_tps || mri_main_multimodal_mode[] || mri_compare_mode[])
                b_min = heat_state.current_box_min
                b_max = heat_state.current_box_max
                bbox_heat = (b_min[1]:b_max[1], b_min[2]:b_max[2], b_min[3]:b_max[3])
                sync_mri_mask_across_modalities!(tp_idx, bbox_heat)
                for pi in 1:length(stateObjects)
                    try
                        _force_texture_upload!(stateObjects, pi)
                    catch; end
                end
            end
        end
        
        set_ai_status!("[Heat-GDT GPU] Done: $(total_steps) steps in $(round(elapsed, digits=1))s")
        if PERF_LOG[]
            println("[Heat-GDT GPU] Complete: $(total_steps) steps, commit_theta=$(commit_theta), elapsed=$(round(elapsed, digits=2))s"); flush(stdout)
        end
    catch e
        @warn "[Heat-GDT GPU] Stop/commit failed" exception=(e, catch_backtrace())
        set_ai_status!("[Heat-GDT GPU] Commit failed: $(sprint(showerror, e))")
    end
    
    HEAT_GDT_COMMIT_THETA[] = heatgdt_theta[]
    HEAT_GDT_LAST_DISPLAY_THETA[] = HEAT_DISPLAY_RAMP_START
    heatgdt_posthoc_size_offset[] = 0.0
    return nothing
end

function reactToHeatGDTSliderScroll(event::MakieEvents.HeatGDTSliderScrollEvent, stateObjects::Vector{StateDataFields})
    dir = event.scroll_delta > 0 ? 1 : (event.scroll_delta < 0 ? -1 : 0)
    dir == 0 && return nothing
    if event.kind === :size
        step = dir * (event.coarse ? 1.0 : 0.5)
        new_off = round(clamp(heatgdt_posthoc_size_offset[] + step, -10.0, 6.0); digits=1)
        if abs(heatgdt_posthoc_size_offset[] - new_off) > 1.0e-6
            heatgdt_posthoc_size_offset[] = new_off
        else
            notify(heatgdt_posthoc_size_offset)
        end
        new_theta = _compute_posthoc_theta(heatgdt_theta[], new_off)
        has_state = HEAT_GDT_LAST_SEG_VOL[] !== nothing && isassigned(HEAT_GDT_UNDO_LABELS) &&
                    isassigned(HEAT_GDT_UNDO_BOX_MIN) && isassigned(HEAT_GDT_UNDO_BOX_MAX) &&
                    (_heatgdt_posthoc_rank_cache[] !== nothing || (_vk_heat_state[] !== nothing && _vk_heat_state[].staging_box_ptr != C_NULL))
        if has_state
            reactToHeatGDTPosthocSize(MakieEvents.HeatGDTPosthocSizeEvent(new_theta, new_off), stateObjects)
        else
            try
                sign_s = new_off >= 0 ? "+" : ""
                set_ai_status!("[Heat-GDT] Size ± offset: $(sign_s)$(new_off)")
            catch; end
        end
        return new_off
    elseif event.kind === :dilation
        new_dil = clamp(Int(heatgdt_dilation[]) + dir, 0, 3)
        reactToHeatGDTDilationChange(MakieEvents.HeatGDTDilationChangeEvent(new_dil), stateObjects)
        return new_dil
    end
    return nothing
end

function reactToHeatGDTPosthocSize(event::MakieEvents.HeatGDTPosthocSizeEvent, stateObjects::Vector{StateDataFields})
    if HEAT_GDT_LAST_SEG_VOL[] === nothing || !isassigned(HEAT_GDT_UNDO_LABELS) || !isassigned(HEAT_GDT_UNDO_BOX_MIN) || !isassigned(HEAT_GDT_UNDO_BOX_MAX)
        @warn "No post-hoc HeatGDT state available."
        return
    end
    # Ensure any pending dilation finalizer refreshes rank_cache before rank-based resize
    flush_posthoc_finalize!(skip_action="posthoc_size")

    seg_vol = HEAT_GDT_LAST_SEG_VOL[]
    target_id = Int(HEAT_GDT_LAST_TARGET_ID[])
    label_val = eltype(seg_vol)(target_id)
    box_min = HEAT_GDT_UNDO_BOX_MIN[]
    box_max = HEAT_GDT_UNDO_BOX_MAX[]
    bmin_t = (Int(box_min[1]), Int(box_min[2]), Int(box_min[3]))
    bmax_t = (Int(box_max[1]), Int(box_max[2]), Int(box_max[3]))
    heat_state = _vk_heat_state[]
    vk_ctx = _vk_heat_ctx[]
    rc = _heatgdt_posthoc_rank_cache[]

    new_theta = event.new_theta
    slider_v = event.slider_val !== nothing ? Float64(event.slider_val) : Float64(heatgdt_posthoc_size_offset[])

    # Capture pre-adjustment mask patch & post-hoc state for Ctrl+Z undo (with pre-scroll offset)
    prev_offset = (rc !== nothing && rc.n0 > 0) ? let
        cur_n = count(==(label_val), @view seg_vol[bmin_t[1]:bmax_t[1], bmin_t[2]:bmax_t[2], bmin_t[3]:bmax_t[3]])
        cur_n <= rc.n0 ? clamp(10.0 * ((cbrt(Float64(max(1, cur_n))) - 1.0) / max(1.0e-6, cbrt(Float64(rc.n0)) - 1.0) - 1.0), -10.0, 0.0) :
                         clamp(6.0 * (cbrt(Float64(cur_n)) - cbrt(Float64(rc.n0))) / max(1.0e-6, max(cbrt(Float64(rc.n0)) * 2.0, cbrt(Float64(rc.n0)) + 4.0) - cbrt(Float64(rc.n0))), 0.0, 6.0)
    end : Float64(heatgdt_posthoc_size_offset[])
    prev_heat = _capture_heatgdt_undo_state(heat_state, vk_ctx)
    if prev_heat !== nothing
        prev_heat = _HeatGDTUndoState(
            prev_heat.seg_vol, prev_heat.target_id, prev_heat.box_min, prev_heat.box_max,
            prev_heat.undo_labels, prev_heat.rank_cache, prev_heat.last_theta,
            prev_heat.commit_theta, prev_heat.last_display_theta, prev_heat.last_K,
            prev_heat.last_spacing, prev_offset, prev_heat.dilation, prev_heat.smoothing,
            prev_heat.u_box, prev_heat.seed_xyz, prev_heat.s_boost, prev_heat.edge_params,
            prev_heat.accumulated_steps, false
        )
    end
    pre_box_patch = Int16.(seg_vol[bmin_t[1]:bmax_t[1], bmin_t[2]:bmax_t[2], bmin_t[3]:bmax_t[3]])
    tp_undo = _active_tp_for_mask_edit(stateObjects)
    rec_ev_before_ph = 0
    try
        rec_ev_before_ph = parentmodule(parentmodule(@__MODULE__)).LesionEditsRecorder.get_pending_event_count(tp_undo, target_id)
    catch; end

    local vox_count::Int = 0
    local deferred_gpu_only_posthoc::Bool = false
    if rc !== nothing && rc.box_min == box_min && rc.box_max == box_max && rc.n0 > 0
        target_n = _compute_posthoc_target_count(rc.n0, rc.n0 + length(rc.outer_order), slider_v)
        vox_count = _apply_posthoc_rank_mask!(seg_vol, HEAT_GDT_UNDO_LABELS[], rc, target_n, label_val)
        if target_n <= rc.n0
            u_bnd = rc.u_box[rc.inner_order[target_n]]
            new_theta = clamp(max(u_bnd, heatgdt_theta[]), 1.0f-6, 0.98f0)
        elseif !isempty(rc.outer_order)
            out_idx = min(length(rc.outer_order), max(1, target_n - rc.n0))
            new_theta = clamp(rc.u_box[rc.outer_order[out_idx]], 1.0f-6, 0.98f0)
        end
        @debug "[Heat-GDT Post-Hoc] Rank resize offset=$(round(slider_v, digits=1)) -> target=$(target_n) (N0=$(rc.n0)), voxels=$(vox_count), theta≈$(round(Float64(new_theta), sigdigits=4))"
    else
        if heat_state === nothing || heat_state.staging_box_ptr == C_NULL
            @warn "No valid GPU staging buffer or rank cache found for post-hoc size adjustment."
            return
        end
        gpu_targets_ph, gpu_panels_ph, _ = _collect_heatgdt_slice_targets(
            stateObjects, bmin_t, bmax_t; check_box=true
        )
        if !isempty(gpu_targets_ph) && vk_ctx !== nothing
            # Zero-copy GPU post-hoc preview: extract+dilate on GPU + direct Mask VkTexture write (0 CPU transfer)
            VulkanHeatDiffusion.redilate_current_mask!(heat_state, vk_ctx, heatgdt_dilation[];
                theta=new_theta, copy_box_to_cpu=false)
            VulkanHeatDiffusion.render_slices_to_textures!(
                heat_state, vk_ctx, gpu_targets_ph, UInt32(target_id);
                source=:mask, theta=0.5f0, dilation_radius=0,
                use_box=true, box_min=bmin_t, box_max=bmax_t
            )
            for pidx in gpu_panels_ph
                p_obj = stateObjects[pidx].mainForDisplayObjects
                if p_obj !== nothing && p_obj.vulkanPipelineState !== nothing
                    p_obj.vulkanPipelineState.ubo_dirty = true
                end
            end
            deferred_gpu_only_posthoc = true
        else
            # Headless / fallback path
            @views seg_vol[bmin_t[1]:bmax_t[1], bmin_t[2]:bmax_t[2], bmin_t[3]:bmax_t[3]] .= HEAT_GDT_UNDO_LABELS[]
            if vk_ctx !== nothing
                VulkanHeatDiffusion.redilate_current_mask!(heat_state, vk_ctx, heatgdt_dilation[];
                    theta=new_theta, copy_box_to_cpu=true)
            end
            vox_count = something(VulkanHeatDiffusion.apply_box_mask_to_segvol!(heat_state, seg_vol, label_val; theta=new_theta), 0)
            @debug "[Heat-GDT Post-Hoc] Re-applied mask with theta=$(new_theta), dilation=$(heatgdt_dilation[]), voxels=$(vox_count)"
        end
    end

    # Update theta refs so subsequent dilation / smoothing adjustments reuse new_theta
    HEAT_GDT_COMMIT_THETA[] = new_theta
    HEAT_GDT_LAST_DISPLAY_THETA[] = new_theta
    HEAT_GDT_LAST_THETA[] = new_theta

    # 3. Direct Vulkan shader slice update into Mask VkTextures + bbox-only TP cache sync (< 1 ms)
    if !deferred_gpu_only_posthoc
        vk_ok = _update_heatgdt_posthoc_vulkan_preview!(
            stateObjects, heat_state, vk_ctx, seg_vol, label_val, bmin_t, bmax_t; upload_mask=true
        )
        _sync_heatgdt_mask_state!(
            stateObjects, seg_vol, target_id, heat_state;
            bbox=(bmin_t, bmax_t), skip_texture_upload=vk_ok, defer_heavy=true
        )
    end
    try
        sign_s = slider_v >= 0 ? "+" : ""
        if deferred_gpu_only_posthoc
            set_ai_status!("[Heat-GDT] Size $(sign_s)$(round(slider_v, digits=1)) (GPU preview, θ≈$(round(Float64(new_theta), sigdigits=3)))")
        else
            set_ai_status!("[Heat-GDT] Size $(sign_s)$(round(slider_v, digits=1)): $(vox_count) voxels")
        end
    catch; end
    raw_u_ph = rc !== nothing ? rc.u_box : nothing
    raw_org_ph = rc !== nothing ? (rc.box_min[1], rc.box_min[2], rc.box_min[3]) : nothing
    _schedule_posthoc_finalize!(
        stateObjects, seg_vol, target_id, tp_undo, "posthoc_size",
        new_theta, heatgdt_dilation[], heatgdt_auto_dilation_active[],
        heatgdt_smoothing_sigma[], string(heatgdt_edge_modality[]), slider_v,
        raw_u_ph, raw_org_ph, bmin_t, bmax_t, heat_state, vk_ctx;
        refresh_rank_cache=false,
        apply_mask=deferred_gpu_only_posthoc,
        undo_labels=(deferred_gpu_only_posthoc ? copy(HEAT_GDT_UNDO_LABELS[]) : nothing)
    )
    seed_key = rc !== nothing ? rc.seed_xyz : (heat_state !== nothing ? (heat_state.seed_x, heat_state.seed_y, heat_state.seed_z) : (0, 0, 0))
    _push_mask_box_undo!(
        "Heat-GDT Size ± ($(round(slider_v, digits=1)))",
        tp_undo, target_id, lymph_node_validation_mode[], seg_vol,
        box_min, box_max, pre_box_patch, stateObjects;
        heat_prev=prev_heat, restore_heat=true, revert_recorder=true,
        group_key=(:posthoc_size, tp_undo, target_id, seed_key), coalesce_window_s=1.0,
        recorder_target_events=rec_ev_before_ph
    )
    return vox_count
end

function reactToHeatGDTDilationChange(event::MakieEvents.HeatGDTDilationChangeEvent, stateObjects::Vector{StateDataFields})
    dil_vox = clamp(event.dilation_vox, 0, 3)
    prev_dil = Int(heatgdt_dilation[])
    heatgdt_auto_dilation_active[] = false
    if heatgdt_dilation[] != dil_vox
        heatgdt_dilation[] = dil_vox
    end

    heat_state = _vk_heat_state[]
    vk_ctx = _vk_heat_ctx[]
    if heat_state === nothing
        return
    end
    heat_state.current_dilation_radius = dil_vox

    if HEAT_GDT_LAST_SEG_VOL[] === nothing || !isassigned(HEAT_GDT_UNDO_LABELS) ||
       !isassigned(HEAT_GDT_UNDO_BOX_MIN) || !isassigned(HEAT_GDT_UNDO_BOX_MAX) ||
       vk_ctx === nothing || heat_state.accumulated_steps <= 0
        try
            set_ai_status!("[Heat-GDT] Dilation set to $dil_vox vox")
        catch; end
        return
    end
    flush_posthoc_finalize!(skip_action="posthoc_dilation")

    seg_vol = HEAT_GDT_LAST_SEG_VOL[]
    target_id = Int(HEAT_GDT_LAST_TARGET_ID[])
    label_val = eltype(seg_vol)(HEAT_GDT_LAST_TARGET_ID[])
    theta_val = HEAT_GDT_LAST_THETA[]

    box_min = HEAT_GDT_UNDO_BOX_MIN[]
    box_max = HEAT_GDT_UNDO_BOX_MAX[]
    bmin_t = (Int(box_min[1]), Int(box_min[2]), Int(box_min[3]))
    bmax_t = (Int(box_max[1]), Int(box_max[2]), Int(box_max[3]))
    prev_heat = _capture_heatgdt_undo_state(heat_state, vk_ctx)
    if prev_heat !== nothing
        prev_heat = _HeatGDTUndoState(
            prev_heat.seg_vol, prev_heat.target_id, prev_heat.box_min, prev_heat.box_max,
            prev_heat.undo_labels, prev_heat.rank_cache, prev_heat.last_theta,
            prev_heat.commit_theta, prev_heat.last_display_theta, prev_heat.last_K,
            prev_heat.last_spacing, prev_heat.posthoc_offset, prev_dil, prev_heat.smoothing,
            prev_heat.u_box, prev_heat.seed_xyz, prev_heat.s_boost, prev_heat.edge_params,
            prev_heat.accumulated_steps, false
        )
    end
    pre_box_patch = Int16.(seg_vol[bmin_t[1]:bmax_t[1], bmin_t[2]:bmax_t[2], bmin_t[3]:bmax_t[3]])
    tp_undo = _active_tp_for_mask_edit(stateObjects)
    rec_ev_before_ph = 0
    try
        rec_ev_before_ph = parentmodule(parentmodule(@__MODULE__)).LesionEditsRecorder.get_pending_event_count(tp_undo, target_id)
    catch; end

    # 1. Restore pre-commit background before applying new dilation radius
    @views seg_vol[bmin_t[1]:bmax_t[1], bmin_t[2]:bmax_t[2], bmin_t[3]:bmax_t[3]] .= HEAT_GDT_UNDO_LABELS[]

    # 2. Re-dilate on GPU from un-dilated heat field without re-running diffusion steps
    VulkanHeatDiffusion.redilate_current_mask!(heat_state, vk_ctx, dil_vox; theta=theta_val, copy_box_to_cpu=true)
    vox_count = something(VulkanHeatDiffusion.apply_box_mask_to_segvol!(heat_state, seg_vol, label_val; theta=theta_val), 0)
    heatgdt_posthoc_size_offset[] = 0.0

    # 3. Direct Vulkan shader slice update from GPU img_mask + bbox-only TP cache sync
    vk_ok = _update_heatgdt_posthoc_vulkan_preview!(
        stateObjects, heat_state, vk_ctx, seg_vol, label_val, bmin_t, bmax_t; upload_mask=false
    )
    _sync_heatgdt_mask_state!(
        stateObjects, seg_vol, target_id, heat_state;
        bbox=(bmin_t, bmax_t), skip_texture_upload=vk_ok, defer_heavy=true
    )
    rc_d = _heatgdt_posthoc_rank_cache[]
    _schedule_posthoc_finalize!(
        stateObjects, seg_vol, target_id, tp_undo, "posthoc_dilation",
        theta_val, dil_vox, false,
        heatgdt_smoothing_sigma[], string(heatgdt_edge_modality[]), 0.0,
        (rc_d !== nothing ? rc_d.u_box : nothing),
        (rc_d !== nothing ? (rc_d.box_min[1], rc_d.box_min[2], rc_d.box_min[3]) : nothing),
        bmin_t, bmax_t, heat_state, vk_ctx;
        refresh_rank_cache=true
    )
    _push_mask_box_undo!(
        "Heat-GDT Dilation ($dil_vox vox)",
        tp_undo, target_id, lymph_node_validation_mode[], seg_vol,
        box_min, box_max, pre_box_patch, stateObjects;
        heat_prev=prev_heat, restore_heat=true, revert_recorder=true,
        group_key=(:posthoc_dilation, tp_undo, target_id, (heat_state.seed_x, heat_state.seed_y, heat_state.seed_z)),
        coalesce_window_s=1.0, recorder_target_events=rec_ev_before_ph
    )
    try
        set_ai_status!("[Heat-GDT] Dilation=$(dil_vox) vox ($(vox_count) voxels)")
    catch; end
end

function reactToHeatGDTSmoothingChange(event::MakieEvents.HeatGDTSmoothingChangeEvent, stateObjects::Vector{StateDataFields})
    try; flush_posthoc_finalize!(); catch; end
    sigma = Float32(clamp(event.sigma, 0.0f0, 3.0f0))
    prev_sigma = Float32(heatgdt_smoothing_sigma[])
    if abs(heatgdt_smoothing_sigma[] - sigma) > 1.0f-4
        heatgdt_smoothing_sigma[] = sigma
    end

    heat_state = _vk_heat_state[]
    vk_ctx = _vk_heat_ctx[]
    if heat_state === nothing || vk_ctx === nothing || !heat_state.diffusivity_uploaded
        try
            set_ai_status!("[Heat-GDT] Smoothing σ=$(round(sigma, digits=2))")
        catch; end
        return
    end

    # Capture GPU + CPU state BEFORE overwriting img_u / diffusivity smoothing
    has_recent = HEAT_GDT_LAST_SEG_VOL[] !== nothing && isassigned(HEAT_GDT_UNDO_LABELS) &&
                 isassigned(HEAT_GDT_UNDO_BOX_MIN) && isassigned(HEAT_GDT_UNDO_BOX_MAX) &&
                 heat_state.seed_x > 0 && heat_state.accumulated_steps > 0
    prev_heat = nothing
    pre_old_patch = nothing
    old_min = nothing
    old_max = nothing
    if has_recent
        seg_pre = HEAT_GDT_LAST_SEG_VOL[]
        old_min = HEAT_GDT_UNDO_BOX_MIN[]
        old_max = HEAT_GDT_UNDO_BOX_MAX[]
        pre_old_patch = Int16.(seg_pre[old_min[1]:old_max[1], old_min[2]:old_max[2], old_min[3]:old_max[3]])
        gpu_backed = VulkanHeatDiffusion.backup_heat_state_gpu!(heat_state, vk_ctx)
        prev_heat = _capture_heatgdt_undo_state(heat_state, vk_ctx; gpu_backed_for_next=gpu_backed)
        if prev_heat !== nothing
            prev_heat = _HeatGDTUndoState(
                prev_heat.seg_vol, prev_heat.target_id, prev_heat.box_min, prev_heat.box_max,
                prev_heat.undo_labels, prev_heat.rank_cache, prev_heat.last_theta,
                prev_heat.commit_theta, prev_heat.last_display_theta, prev_heat.last_K,
                prev_heat.last_spacing, prev_heat.posthoc_offset, prev_heat.dilation, prev_sigma,
                prev_heat.u_box, prev_heat.seed_xyz, prev_heat.s_boost, prev_heat.edge_params,
                prev_heat.accumulated_steps, prev_heat.gpu_undo_matches
            )
        end
    end

    # 1. Apply (or bit-for-bit reverse when sigma <= 0.01) Gaussian smoothing on GPU diffusivity only
    VulkanHeatDiffusion.apply_gaussian_smoothing!(heat_state, vk_ctx, sigma)

    # 2. If a recent Heat-GDT lesion exists, re-run diffusion live from its seed with updated smoothing
    if has_recent
        seg_vol = HEAT_GDT_LAST_SEG_VOL[]
        target_id = Int(HEAT_GDT_LAST_TARGET_ID[])
        label_val = eltype(seg_vol)(HEAT_GDT_LAST_TARGET_ID[])

        seg_vol[old_min[1]:old_max[1], old_min[2]:old_max[2], old_min[3]:old_max[3]] .= HEAT_GDT_UNDO_LABELS[]

        sx, sy, sz = heat_state.seed_x, heat_state.seed_y, heat_state.seed_z
        ct_spacing = HEAT_GDT_LAST_SPACING[]
        K_val = HEAT_GDT_LAST_K[]
        theta_val = HEAT_GDT_LAST_THETA[]
        diff_vol = InferenceClient._heatgdt_diffusivity[]
        s_boost, edge_params, K_val = _compute_heat_edge_controls(diff_vol, sx, sy, sz, K_val, ct_spacing)

        VulkanHeatDiffusion.seed_only!(heat_state, vk_ctx, sx, sy, sz;
            seed_radius=1, spacing=ct_spacing, s_boost=s_boost, edge_params=edge_params)
        VulkanHeatDiffusion.run_incremental_steps!(heat_state, vk_ctx, K_val;
            theta=theta_val, copy_box_to_cpu=true, spacing=ct_spacing, s_boost=s_boost, edge_params=edge_params,
            dilation_radius=heatgdt_dilation[])

        # Capture updated undo background for the new bounding box (since old bbox was restored above)
        new_min = heat_state.current_box_min
        new_max = heat_state.current_box_max
        new_min_ci = CartesianIndex(new_min[1], new_min[2], new_min[3])
        new_max_ci = CartesianIndex(new_max[1], new_max[2], new_max[3])
        HEAT_GDT_UNDO_BOX_MIN[] = new_min_ci
        HEAT_GDT_UNDO_BOX_MAX[] = new_max_ci
        HEAT_GDT_UNDO_LABELS[] = copy(seg_vol[new_min[1]:new_max[1], new_min[2]:new_max[2], new_min[3]:new_max[3]])

        # Build true union pre-smoothing snapshot (combining pre_old_patch over old box with seg_vol over new box)
        ux0 = min(old_min[1], new_min_ci[1]); uy0 = min(old_min[2], new_min_ci[2]); uz0 = min(old_min[3], new_min_ci[3])
        ux1 = max(old_max[1], new_min_ci[1]); ux1 = max(ux1, new_max_ci[1])
        uy1 = max(old_max[2], new_max_ci[2]); uz1 = max(old_max[3], new_max_ci[3])
        umin_ci = CartesianIndex(ux0, uy0, uz0)
        umax_ci = CartesianIndex(ux1, uy1, uz1)
        pre_union_patch = Int16.(seg_vol[ux0:ux1, uy0:uy1, uz0:uz1])
        @inbounds for kz in old_min[3]:old_max[3], ky in old_min[2]:old_max[2], kx in old_min[1]:old_max[1]
            pre_union_patch[kx - ux0 + 1, ky - uy0 + 1, kz - uz0 + 1] = pre_old_patch[kx - old_min[1] + 1, ky - old_min[2] + 1, kz - old_min[3] + 1]
        end
        tp_undo = _active_tp_for_mask_edit(stateObjects)

        vox_count = something(VulkanHeatDiffusion.apply_box_mask_to_segvol!(heat_state, seg_vol, label_val; theta=theta_val), 0)
        _refresh_posthoc_rank_cache_from_gpu!(heat_state, vk_ctx, seg_vol, label_val,
            (sx, sy, sz), ct_spacing)
        heatgdt_posthoc_size_offset[] = 0.0
        _sync_heatgdt_mask_state!(stateObjects, seg_vol, target_id, heat_state)
        try
            LER = parentmodule(parentmodule(@__MODULE__)).LesionEditsRecorder
            rc_sm = _heatgdt_posthoc_rank_cache[]
            LER.record_posthoc_event!(tp_undo, target_id, "posthoc_smoothing", seg_vol;
                theta=theta_val, dilation=heatgdt_dilation[],
                auto_dilation=heatgdt_auto_dilation_active[],
                smoothing=sigma,
                edge_modality=string(heatgdt_edge_modality[]),
                posthoc_offset=0.0,
                raw_heat_box=(rc_sm !== nothing ? rc_sm.u_box : nothing),
                raw_box_origin=(rc_sm !== nothing ? (rc_sm.box_min[1], rc_sm.box_min[2], rc_sm.box_min[3]) : nothing))
        catch; end
        _push_mask_box_undo!(
            "Heat-GDT Smoothing (σ=$(round(sigma, digits=2)))",
            tp_undo, target_id, lymph_node_validation_mode[], seg_vol,
            umin_ci, umax_ci, pre_union_patch, stateObjects;
            heat_prev=prev_heat, restore_heat=true, revert_recorder=true,
            group_key=(:posthoc_smoothing, tp_undo, target_id, (sx, sy, sz)),
            coalesce_window_s=1.0
        )
        try
            set_ai_status!("[Heat-GDT] Smoothing σ=$(round(sigma, digits=2)) ($vox_count voxels)")
        catch; end
    else
        try
            set_ai_status!("[Heat-GDT] Smoothing σ=$(round(sigma, digits=2))")
        catch; end
    end
end

# ══════════════════════════════════════════════════════════════════════════════
# Semantic Report-to-Anatomy Filter
# ══════════════════════════════════════════════════════════════════════════════

const semantic_filter_active = Observable{Bool}(false)
const semantic_mentioned_organs = Ref{Vector{String}}(String[])
const semantic_allowed_lesion_ids = Dict{Int, Set{Int}}()
const semantic_reasoning = Ref{String}("")
const unfiltered_lesion_masks = Dict{Int, Array{Int16, 3}}()

const _SEMANTIC_STOPWORDS = Set(["of", "the", "and", "in", "area", "station", "level"])
const _PARENCHYMAL_SINGLETONS = Set(["liver", "spleen", "pancreas", "prostate", "thyroid", "stomach", "esophagus", "heart", "lung", "brain", "sacrum"])
const _PELVIC_BONE_TOKENS = Set(["hip", "ilium", "ilii", "pubis", "pubic", "ischium", "acetabulum"])

function _normalize_semantic_tokens(name::AbstractString)::Set{String}
    s = lowercase(strip(String(name)))
    (isempty(s) || s == "unknown" || s == "background") && return Set{String}()
    for pfx in ("nvseg_", "skellytour_", "totalseg_", "abdominal_", "pelvic_", "thoracic_", "neck_")
        s = replace(s, pfx => "")
    end
    s = replace(s, r"lymph\s*node[s]?" => "")
    s = replace(s, r"[^a-z0-9]+" => " ")
    toks = Set{String}()
    for t in split(strip(s))
        isempty(t) && continue
        (t in _SEMANTIC_STOPWORDS) && continue
        push!(toks, String(t))
    end
    return toks
end

function organ_matches_semantic_mentions(organ_name::AbstractString, mentioned::Vector{String})::Bool
    onorm = lowercase(strip(String(organ_name)))
    (isempty(onorm) || onorm == "unknown" || onorm == "background" || isempty(mentioned)) && return false
    m_low = [lowercase(strip(String(m))) for m in mentioned if !isempty(strip(String(m)))]
    isempty(m_low) && return false
    (onorm in m_low) && return true

    o_core = strip(replace(replace(onorm, r"^nvseg_" => ""), "_" => " "))
    for m in m_low
        m_core = strip(replace(replace(m, r"^nvseg_" => ""), "_" => " "))
        o_core == m_core && return true
        o_core == "prostatic urethra" && occursin("prostate", m_core) && return true
        occursin("prostate", m_core) && occursin("prostate", o_core) && return true
        occursin("seminal vesicle", o_core) && occursin("seminal vesicle", m_core) && return true
    end

    o_toks = _normalize_semantic_tokens(onorm)
    isempty(o_toks) && return false
    o_has_pelvis = !isempty(intersect(o_toks, _PELVIC_BONE_TOKENS)) || (("pelvis" in o_toks) && ("bone" in o_toks))
    o_sides = intersect(o_toks, ("left", "right"))
    for m in m_low
        m_toks = _normalize_semantic_tokens(m)
        isempty(m_toks) && continue
        if o_toks == m_toks ||
           (length(m_toks) >= 2 && issubset(m_toks, o_toks)) ||
           (length(o_toks) >= 2 && issubset(o_toks, m_toks))
            return true
        end
        if !("cyst" in o_toks) && !("cyst" in m_toks)
            if length(o_toks) == 1 && (first(o_toks) in _PARENCHYMAL_SINGLETONS) && issubset(o_toks, m_toks)
                return true
            end
            if length(m_toks) == 1 && (first(m_toks) in _PARENCHYMAL_SINGLETONS) && issubset(m_toks, o_toks)
                return true
            end
        end
        m_has_pelvis = !isempty(intersect(m_toks, _PELVIC_BONE_TOKENS)) || (("pelvis" in m_toks) && ("bone" in m_toks))
        if o_has_pelvis && m_has_pelvis
            m_sides = intersect(m_toks, ("left", "right"))
            if isempty(o_sides) || isempty(m_sides) || o_sides == m_sides
                return true
            end
        end
    end
    return false
end

function is_semantic_lesion_allowed(tp::Int, lid::Int; organ_hint::AbstractString="")::Bool
    !semantic_filter_active[] && return true
    allowed = get(semantic_allowed_lesion_ids, tp, nothing)
    if allowed !== nothing && (lid in allowed)
        return true
    end
    mentioned = semantic_mentioned_organs[]
    isempty(mentioned) && return false
    tp_orgs = get(tp_organ_mapping, tp, nothing)
    if tp_orgs !== nothing && haskey(tp_orgs, lid)
        organ_matches_semantic_mentions(tp_orgs[lid], mentioned) && return true
    end
    if !isempty(organ_hint)
        organ_matches_semantic_mentions(organ_hint, mentioned) && return true
    end
    return false
end

function _parse_semantic_filter_json!(raw_json::AbstractString)
    empty!(semantic_allowed_lesion_ids)
    empty!(unfiltered_lesion_masks)
    semantic_mentioned_organs[] = String[]
    semantic_reasoning[] = ""

    parsed = JSON.parse(String(raw_json))
    if parsed isa AbstractDict
        mentioned_raw = get(parsed, "mentioned_max_anatomy", Any[])
        semantic_mentioned_organs[] = String[string(x) for x in mentioned_raw if !isempty(strip(string(x)))]
        semantic_reasoning[] = string(get(parsed, "reasoning", ""))

        by_tp = get(parsed, "allowed_lesion_ids_by_tp", nothing)
        if by_tp isa AbstractDict
            for (tp_k, ids_v) in by_tp
                tp_i = tryparse(Int, string(tp_k))
                tp_i === nothing && continue
                id_set = Set{Int}()
                if ids_v isa AbstractVector
                    for x in ids_v
                        xi = x isa Integer ? Int(x) : tryparse(Int, string(x))
                        xi !== nothing && push!(id_set, xi)
                    end
                end
                semantic_allowed_lesion_ids[tp_i] = id_set
            end
        end
    end

    # Augment from tp_organ_mapping if already populated
    if !isempty(semantic_mentioned_organs[]) && !isempty(tp_organ_mapping)
        for (tp_i, org_map) in tp_organ_mapping
            id_set = get!(semantic_allowed_lesion_ids, tp_i, Set{Int}())
            for (lid, org_name) in org_map
                if organ_matches_semantic_mentions(org_name, semantic_mentioned_organs[])
                    push!(id_set, lid)
                end
            end
        end
    end
end

function load_semantic_filter_from_h5!(h5_file)
    # Restore any in-memory filtered masks before resetting state on case switch
    if semantic_filter_active[]
        try
            apply_semantic_filter!(false)
        catch; end
    else
        semantic_filter_active[] = false
    end
    empty!(semantic_allowed_lesion_ids)
    empty!(unfiltered_lesion_masks)
    semantic_mentioned_organs[] = String[]
    semantic_reasoning[] = ""

    if haskey(h5_file, "_meta_/semantic_filter.json")
        raw = read(h5_file["_meta_/semantic_filter.json"])
        raw_str = raw isa AbstractVector{UInt8} ? String(raw) : string(raw)
        _parse_semantic_filter_json!(raw_str)
    end
    return semantic_mentioned_organs[]
end

function load_semantic_filter_from_path!(h5_path::AbstractString)
    isempty(h5_path) && return String[]
    isfile(h5_path) || return String[]
    return lock(_hdf5_io_lock) do
        HDF5.h5open(String(h5_path), "r") do f
            load_semantic_filter_from_h5!(f)
        end
    end
end

function _sync_entry_mask_from_i16!(entry::TpCacheEntry)
    if entry.mask !== nothing && entry.mask !== entry.mask_i16
        if eltype(entry.mask) == Int8
            entry.mask .= clamp.(entry.mask_i16, Int8(-128), Int8(127))
        else
            entry.mask .= entry.mask_i16
        end
    end
end

function _merge_unfiltered_with_live(unfiltered::Array{Int16,3}, live::Array{Int16,3}, allowed_set::Set{Int})::Array{Int16,3}
    out = copy(unfiltered)
    @inbounds for i in eachindex(out, live)
        uv = out[i]
        lv = live[i]
        if uv == Int16(0) || (Int(uv) in allowed_set)
            out[i] = lv
        elseif lv > Int16(0)
            out[i] = lv
        end
    end
    return out
end

function get_unfiltered_mask_for_save(tp_i::Int, entry::TpCacheEntry)
    base_mask = entry.mask_i16 !== nothing ? entry.mask_i16 : entry.mask
    base_mask === nothing && return nothing
    if haskey(unfiltered_lesion_masks, tp_i) && entry.mask_i16 !== nothing
        allowed = get(semantic_allowed_lesion_ids, tp_i, Set{Int}())
        return _merge_unfiltered_with_live(unfiltered_lesion_masks[tp_i], entry.mask_i16, allowed)
    end
    return base_mask
end

function _semantic_allowed_set_for_tp(tp_i::Int)::Set{Int}
    allowed = Set{Int}(get(semantic_allowed_lesion_ids, tp_i, Set{Int}()))
    mentioned = semantic_mentioned_organs[]
    if !isempty(mentioned)
        tp_orgs = get(tp_organ_mapping, tp_i, nothing)
        if tp_orgs !== nothing
            for (lid, org_name) in tp_orgs
                if organ_matches_semantic_mentions(org_name, mentioned)
                    push!(allowed, lid)
                end
            end
        end
    end
    return allowed
end

function _apply_semantic_filter_to_entry!(tp_i::Int, entry::TpCacheEntry, active::Bool)
    entry.mask_i16 === nothing && return
    allowed = _semantic_allowed_set_for_tp(tp_i)
    if active
        if !haskey(unfiltered_lesion_masks, tp_i)
            unfiltered_lesion_masks[tp_i] = copy(entry.mask_i16)
        end
        src = unfiltered_lesion_masks[tp_i]
        dst = entry.mask_i16
        @inbounds for i in eachindex(dst, src)
            v = src[i]
            dst[i] = (v > Int16(0) && !(Int(v) in allowed)) ? Int16(0) : v
        end
        _sync_entry_mask_from_i16!(entry)
    else
        if haskey(unfiltered_lesion_masks, tp_i)
            unfiltered = pop!(unfiltered_lesion_masks, tp_i)
            restored = _merge_unfiltered_with_live(unfiltered, entry.mask_i16, allowed)
            copyto!(entry.mask_i16, restored)
            _sync_entry_mask_from_i16!(entry)
        end
    end
end

function _store_tp_cache_entry!(tp_i::Int, entry::TpCacheEntry)
    tp_data_cache[tp_i] = entry
    if semantic_filter_active[]
        _apply_semantic_filter_to_entry!(tp_i, entry, true)
    end
    return entry
end

function apply_semantic_filter!(active::Bool; stateObjects=nothing)
    semantic_filter_active[] = active
    lock(_tp_cache_lock) do
        for (tp_i, entry) in tp_data_cache
            _apply_semantic_filter_to_entry!(tp_i, entry, active)
        end
    end
    if stateObjects !== nothing
        n_panels = min(length(stateObjects), 10)
        for p in 1:n_panels
            try
                _force_texture_upload!(stateObjects, p)
                if stateObjects[p].mainForDisplayObjects.vulkanPipelineState !== nothing
                    stateObjects[p].mainForDisplayObjects.vulkanPipelineState.ubo_dirty = true
                end
            catch; end
        end
    end
    return active
end

function reactToToggleSemanticFilter(data::MakieEvents.ToggleSemanticFilterEvent, stateObjects::Vector{StateDataFields})
    apply_semantic_filter!(data.active; stateObjects=stateObjects)
    try
        tp = current_tp_index[]
        kept = length(_semantic_allowed_set_for_tp(tp))
        set_ai_status!(data.active ? "[Semantic Filter] ON ($kept lesions matching report)" : "[Semantic Filter] OFF (showing all lesions)")
    catch; end
end

function __init__()
    load_persistent_windowing!()
end
end # module
