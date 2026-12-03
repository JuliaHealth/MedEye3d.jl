module MakieEvents
export ChangePlaneEvent, CompareTimePointsEvent, ShowSingleLesionEvent, ScrollZoomEvent, ScrollEvent, BrushOrSphereScrollEvent, LabelOpacityScrollEvent, PetWindowMaxScrollEvent
export WindowingEvent, PaintValEvent, SyncLesionEvent
export ChangeTimePointEvent, SetTimePointEvent, ToggleLesionEvent, RefreshListEvent, SetM2ReferenceEvent
export AddAutoPetEvent, AIInferenceResultEvent, AIStatusUpdateEvent, SyncMissingEvent, GenManualEvent, HeatGDTHoldEvent
export MapLinkEvent, AutoRunPreprocessEvent, RunPreprocessEvent, ShowBoneMaskEvent, ShowMaskLayerEvent, SaveMRBEvent, KeyboardToggleLayerEvent
export CloseWindowEvent, ResizeWindowEvent, SetWindowTitleEvent, ChangeBrushSizeEvent, ToggleMoveLesionModeEvent
export PetBlendEvent, BoneSubsegResultEvent, ScreenshotEvent, LabelOpacityEvent, SyncViewsEvent, LaunchM2Event
export AcceptLesionEvent, RejectLesionEvent, MarkUncertainEvent, MarkResolvedEvent
export CenterLesionEvent, NextLesionEvent, PrevLesionEvent, ToggleMaskVisibilityEvent, RevertToAIEvent
export FlagRegistrationEvent, SetRegistrationQCEvent, ValidateReportEvent, CaseQCEvent
export NextPhaseEvent, PrevPhaseEvent, SetPhaseEvent
export EditModeEvent, ViewModeEvent, SetTPFirstEvent, SetTPLastEvent
export NewLesionEvent, EraseModeEvent, ShowOnlyPETEvent, ShowOnlyCTEvent, ToggleAnatomyEvent, ToggleSyncScrollEvent
export ToggleCrosshairEvent, ToggleSingleMultiLesionEvent, ToggleHeatGDTModeEvent, OneShotHeatGDTEvent
export ToggleSemanticFilterEvent
export ToggleMRIMultimodalEvent, DeleteLesionEvent, UndoEvent
export HeatGDTStartEvent, HeatGDTTickEvent, HeatGDTStopEvent, HeatGDTPosthocSizeEvent, ToggleMapModeEvent
export HeatGDTDilationChangeEvent, HeatGDTSmoothingChangeEvent
export SwitchHeatGDTEdgeModeEvent, CycleHeatGDTEdgeModeEvent
export ZoomToFitEvent

struct NextPhaseEvent end
struct PrevPhaseEvent end
struct SetPhaseEvent
    phase::String
end

struct CaseQCEvent end
struct ValidateReportEvent end
struct ChangePlaneEvent
    plane :: Symbol # :Axial, :Coronal, :Sagittal
end

struct ToggleMRIMultimodalEvent
    is_main_screen :: Bool
    target :: Symbol  # :auto, :main, :m2
end
ToggleMRIMultimodalEvent() = ToggleMRIMultimodalEvent(true, :auto)
ToggleMRIMultimodalEvent(is_main::Bool) = ToggleMRIMultimodalEvent(is_main, :auto)

struct DeleteLesionEvent
    lesion_id::Int
end

struct UndoEvent end

struct CompareTimePointsEvent
    compare :: Bool
end

struct ShowSingleLesionEvent
    lesion_id::Int
end

struct ToggleSingleMultiLesionEvent end
struct ToggleSemanticFilterEvent
    active::Bool
end
struct ToggleMapModeEvent end

struct ScrollZoomEvent
    zoom_delta::Float64
    window_id::Int
    ScrollZoomEvent(z::Float64, w::Int=1) = new(z, w)
end

struct ScrollEvent
    scroll_delta::Int
    window_id::Int
    ScrollEvent(d::Int, w::Int=1) = new(d, w)
end

struct BrushOrSphereScrollEvent
    scroll_delta::Float64
    window_id::Int
    coarse::Bool
    BrushOrSphereScrollEvent(d::Real, w::Int=1, coarse::Bool=false) = new(Float64(d), w, coarse)
end

struct LabelOpacityScrollEvent
    scroll_delta::Float64
    window_id::Int
    coarse::Bool
    LabelOpacityScrollEvent(d::Real, w::Int=1, coarse::Bool=false) = new(Float64(d), w, coarse)
end

struct PetWindowMaxScrollEvent
    scroll_delta::Float64
    window_id::Int
    coarse::Bool
    PetWindowMaxScrollEvent(d::Real, w::Int=1, coarse::Bool=false) = new(Float64(d), w, coarse)
end

struct WindowingEvent
    modality :: String
    min_val  :: Float32
    max_val  :: Float32
    WindowingEvent(min_val::Real, max_val::Real) = new("CT", Float32(min_val), Float32(max_val))
    WindowingEvent(modality::String, min_val::Real, max_val::Real) = new(modality, Float32(min_val), Float32(max_val))
end

struct PaintValEvent
    val :: Int
    active :: Bool
    PaintValEvent(val::Int, active::Bool=true) = new(val, active)
end

struct SyncLesionEvent
    lesion_id :: Int
    jump_to_center :: Bool
    SyncLesionEvent(lesion_id::Int, jump_to_center::Bool=true) = new(lesion_id, jump_to_center)
end

struct ChangeTimePointEvent
    change :: Int
end

struct SetTimePointEvent
    tp_index::Int
    panel::Int  # 0 = single/all, 1 = left panel (compare), 5 = right panel (compare)
    SetTimePointEvent(tp_index::Int, panel::Int=0) = new(tp_index, panel)
end

struct SetM2ReferenceEvent
    tp_index::Int # -1 = auto/previous, 0 = baseline
end

struct ToggleLesionEvent end
struct RefreshListEvent end

struct HeatGDTHoldEvent
    x::Int
    y::Int
    hold_duration_s::Float64
    actualWindowWidth::Int
    actualWindowHeight::Int
    window_id::Int
end

struct AddAutoPetEvent 
    algorithm::String
    channel::Any  # Channel{Any} or ChannelProxy (parallel startup)
end
struct AIInferenceResultEvent
    algorithm::String
    active_id::Int
    cx::Int
    cy::Int
    cz::Int
    mask::Union{Nothing, Array{<:Real, 3}}
    seg_vol::Any
end
struct AIStatusUpdateEvent
    text::String
end
struct SyncMissingEvent end
struct GenManualEvent
    lesion_id::Int
end

struct MapLinkEvent 
    src_ids::Vector{String}
    dst_ids::Vector{String}
end
struct AutoRunPreprocessEvent
    active :: Bool
end
struct RunPreprocessEvent end
struct ShowBoneMaskEvent
    active :: Bool
end
struct ShowMaskLayerEvent
    layer :: Int
    active :: Bool
end
struct KeyboardToggleLayerEvent
    layer :: Int
end
struct SaveMRBEvent end

struct CloseWindowEvent end
struct ResizeWindowEvent
    width :: Int      # GLFW window size (for coordinate mapping — cursor coords are in this space)
    height :: Int
    fb_width :: Int   # Framebuffer size (for Vulkan swapchain — actual pixel dimensions)
    fb_height :: Int
    window_id :: Int  # 1 for Main Window, 2 for M2 Window
end
# Backward-compatible constructors
ResizeWindowEvent(w::Int, h::Int) = ResizeWindowEvent(w, h, w, h, 1)
ResizeWindowEvent(w::Int, h::Int, fb_w::Int, fb_h::Int) = ResizeWindowEvent(w, h, fb_w, fb_h, 1)

export CloseSecondaryWindowEvent
struct CloseSecondaryWindowEvent end

struct SetWindowTitleEvent
    title :: String
end

struct ChangeBrushSizeEvent
    size :: Int
end
struct ToggleMoveLesionModeEvent
    active :: Bool
end

struct BoneSubsegResultEvent
    panel_tp::Int
    target_id::Int
    pts_surf::Vector{CartesianIndex{3}}
    pts_marr::Vector{CartesianIndex{3}}
end

struct PetBlendEvent
    weight :: Float32  # 0.0 = CT only, 1.0 = full PET overlay
    window_id :: Int
    PetBlendEvent(w::Float32, win::Int=0) = new(w, win)
end

struct ScreenshotEvent
    path::String
    done_channel::Channel{Bool}  # signaled when save completes
end

struct LabelOpacityEvent
    opacity :: Float32  # 0.0 = completely transparent, 1.0 = fully opaque
end


struct SyncViewsEvent
    is_synced::Bool
end

struct LaunchM2Event
    tp_index::Int
    window::Any
    mode::String
    LaunchM2Event(tp_index::Int, window::Any=nothing, mode::String="Pure PET (Current TP)") = new(tp_index, window, mode)
end

# Scientific annotation keyboard shortcuts
struct AcceptLesionEvent end
struct RejectLesionEvent end
struct MarkUncertainEvent end
struct MarkResolvedEvent end  
struct CenterLesionEvent end
struct NextLesionEvent end
struct PrevLesionEvent end
struct ToggleMaskVisibilityEvent
    visible::Bool
end

struct RevertToAIEvent
    lesion_id::Int
    tp_index::Int
    RevertToAIEvent(lid::Int, tp::Int=0) = new(lid, tp)
end

struct FlagRegistrationEvent end

struct SetRegistrationQCEvent
    status::String  # "GOOD", "QUESTIONABLE", "LOCAL_ADJUSTED", "POOR_MANUAL_MATCH", "FAILED_NOT_EVALUABLE"
end

struct ToggleFlickerEvent end
struct ToggleOverlayEvent end

struct SwitchHeatGDTEdgeModeEvent
    modality::Symbol  # :combined, :ct_only, or :pet_only
end
struct CycleHeatGDTEdgeModeEvent end

# Keyboard shortcut events for edit mode and TP navigation
struct EditModeEvent end     # E key - toggle to edit/paint mode
struct ViewModeEvent end     # Esc key - cancel edit, return to view mode
struct SetTPFirstEvent end   # Home key - jump to first TP (baseline)
struct SetTPLastEvent end    # End key - jump to last TP

struct NewLesionEvent end
struct EraseModeEvent end
struct ShowOnlyPETEvent
    active::Bool  # true=press, false=release
end
struct ShowOnlyCTEvent
    active::Bool
end
struct ToggleAnatomyEvent end
struct ToggleSyncScrollEvent end
struct ToggleCrosshairEvent end    # H key - toggle crosshair overlay
struct ToggleHeatGDTModeEvent end  # G key - toggle Heat-GDT segmentation mode
struct OneShotHeatGDTEvent end  # W key - one-shot wand mode

# Measurement mode events
struct ToggleMeasurementModeEvent end
struct DeleteMeasurementEvent
    id::Int
end
struct JumpToMeasurementEvent
    id::Int
end
struct CycleMeasurementSubModeEvent end
struct DeleteLineMeasurementEvent
    id::Int  # -1 = delete all
end
struct JumpToLineMeasurementEvent
    id::Int
end
struct EditMeasurementEvent
    id::Int
end
struct EditLineMeasurementEvent
    id::Int
end

# Heat-GDT GPU Vulkan compute events (interactive segmentation)
struct HeatGDTStartEvent
    x::Int              # cursor x (window coordinates)
    y::Int              # cursor y (window coordinates)
    actualWindowWidth::Int
    actualWindowHeight::Int
    window_id::Int
end

struct HeatGDTTickEvent end  # Lightweight: signals "run more GPU diffusion steps if throttle allows"

struct HeatGDTStopEvent
    window_id::Int
end

struct HeatGDTPosthocSizeEvent
    new_theta::Float32
    slider_val::Union{Float64, Nothing}
    HeatGDTPosthocSizeEvent(new_theta::Float32, slider_val::Union{Float64, Nothing}=nothing) = new(new_theta, slider_val)
end

struct HeatGDTDilationChangeEvent
    dilation_vox::Int
end

struct HeatGDTSmoothingChangeEvent
    sigma::Float32
end

struct HeatGDTSliderScrollEvent
    kind::Symbol       # :size or :dilation
    scroll_delta::Float64
    coarse::Bool
    HeatGDTSliderScrollEvent(kind::Symbol, d::Real, coarse::Bool=false) = new(kind, Float64(d), coarse)
end

struct SetLNValidationModeEvent
    active::Bool
end

struct ZoomToFitEvent
    window_id::Int
    ZoomToFitEvent(window_id::Int=0) = new(window_id)
end

struct RightCtrlSelectLesionEvent
    x::Int
    y::Int
    actualWindowWidth::Int
    actualWindowHeight::Int
    window_id::Int
    RightCtrlSelectLesionEvent(x::Real, y::Real, w::Real, h::Real, win_id::Int=1) =
        new(round(Int, x), round(Int, y), round(Int, w), round(Int, h), win_id)
end

export SetLNValidationModeEvent, ZoomToFitEvent, HeatGDTSliderScrollEvent, RightCtrlSelectLesionEvent

end # module MakieEvents
