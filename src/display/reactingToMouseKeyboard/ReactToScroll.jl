
"""
module that holds functions needed to  react to scrolling
Generally first we need to pass the GLFW callback to the Rocket obeservable
code adapted from https://discourse.julialang.org/t/custom-subject-in-rocket-jl-for-mouse-events-from-glfw/65133/3
"""
module ReactToScroll
using GLFW, Logging
using ..DisplayWords, ..ForDisplayStructs, ..TextureManag, ..DataStructs, ..StructsManag, ..ShadersAndVerticiesForSupervoxels, ..ShadersAndVerticiesForLine, ..MakieEvents

export reactToScroll, reactToScrollZoom, reactToScrollMultiPanel!, reactToBrushOrSphereScroll, reactToLabelOpacityScroll
export registerMouseScrollFunctions

# Module-local PET/CT blend tracking for Ctrl+scroll
const _pet_blend_ref_w1 = Ref(0.5f0)
const _pet_blend_ref_w2 = Ref(0.5f0)



"""
uploading data to given texture; of given types associated
returns subscription in order to enable unsubscribing in the end
window - GLFW window
return scrollback - that holds boolean subject (observable) to which we can react by subscribing appropriate actor
"""
function _is_heatgdt_active()::Bool
    try
        p = parentmodule(@__MODULE__)
        if isdefined(p, :ReactOnMouseClickAndDrag)
            return p.ReactOnMouseClickAndDrag._heatgdt_mode_active[]
        end
    catch; end
    return false
end

function _classify_scroll_event(
    yoff::Real,
    window_id::Int,
    shift_down::Bool,
    left_ctrl_down::Bool,
    right_ctrl_down::Bool,
    left_alt_down::Bool,
    right_alt_down::Bool,
    tab_down::Bool,
    heatgdt_active::Bool,
    grave_down::Bool=false,
    s_down::Bool=false
)
    ctrl_down = left_ctrl_down || right_ctrl_down
    alt_down = left_alt_down || right_alt_down
    scroll_dir = yoff > 0 ? 1.0 : (yoff < 0 ? -1.0 : 0.0)

    if grave_down && !ctrl_down && !alt_down
        return scroll_dir != 0.0 ? LabelOpacityScrollEvent(scroll_dir, window_id, shift_down) : nothing
    elseif s_down && !ctrl_down && !alt_down
        if scroll_dir != 0.0
            s_scroll_used_ref[] = true
            return PetWindowMaxScrollEvent(scroll_dir, window_id, shift_down)
        end
        return nothing
    elseif tab_down && !ctrl_down && !alt_down
        return scroll_dir != 0.0 ? BrushOrSphereScrollEvent(scroll_dir, window_id, shift_down) : nothing
    elseif left_ctrl_down && !right_ctrl_down && !alt_down && heatgdt_active
        return scroll_dir != 0.0 ? HeatGDTSliderScrollEvent(:size, scroll_dir, shift_down) : nothing
    elseif left_alt_down && !right_alt_down && !ctrl_down && !shift_down && heatgdt_active
        return scroll_dir != 0.0 ? HeatGDTSliderScrollEvent(:dilation, scroll_dir, false) : nothing
    elseif ctrl_down && !shift_down && !alt_down
        delta_blend = Float32(yoff > 0 ? 0.05 : -0.05)
        if window_id == 2
            _pet_blend_ref_w2[] = clamp(_pet_blend_ref_w2[] + delta_blend, 0.0f0, 1.0f0)
            return PetBlendEvent(_pet_blend_ref_w2[], 2)
        else
            _pet_blend_ref_w1[] = clamp(_pet_blend_ref_w1[] + delta_blend, 0.0f0, 1.0f0)
            return PetBlendEvent(_pet_blend_ref_w1[], 1)
        end
    elseif shift_down || alt_down
        return ScrollZoomEvent(Float64(yoff), window_id)
    else
        scroll_delta = yoff > 0 ? 1 : (yoff < 0 ? -1 : 0)
        return scroll_delta != 0 ? ScrollEvent(scroll_delta, window_id) : nothing
    end
end

function registerMouseScrollFunctions(window::GLFW.Window, mainChannel::Base.Channel{Any}, window_id::Int=1)
    GLFW.SetScrollCallback(window, (a, xoff, yoff) -> begin
        if isready(mainChannel) && length(mainChannel.data) >= 950
            return # Anti-deadlock drop
        end

        # Check modifier keys using GLFW directly with key-callback fallback
        shift_down = (GLFW.GetKey(window, GLFW.KEY_LEFT_SHIFT) == GLFW.PRESS ||
                      GLFW.GetKey(window, GLFW.KEY_RIGHT_SHIFT) == GLFW.PRESS ||
                      is_shift_down_ref[])
        left_ctrl_down = (GLFW.GetKey(window, GLFW.KEY_LEFT_CONTROL) == GLFW.PRESS || is_left_ctrl_down_ref[])
        right_ctrl_down = GLFW.GetKey(window, GLFW.KEY_RIGHT_CONTROL) == GLFW.PRESS
        left_alt_down = (GLFW.GetKey(window, GLFW.KEY_LEFT_ALT) == GLFW.PRESS || is_left_alt_down_ref[])
        right_alt_down = GLFW.GetKey(window, GLFW.KEY_RIGHT_ALT) == GLFW.PRESS
        tab_down = (GLFW.GetKey(window, GLFW.KEY_TAB) == GLFW.PRESS || is_tab_down_ref[])
        grave_down = (GLFW.GetKey(window, GLFW.KEY_GRAVE_ACCENT) == GLFW.PRESS || is_grave_down_ref[])
        s_down = (GLFW.GetKey(window, GLFW.KEY_S) == GLFW.PRESS || is_s_down_ref[])

        ev = _classify_scroll_event(
            yoff, window_id, shift_down,
            left_ctrl_down, right_ctrl_down,
            left_alt_down, right_alt_down,
            tab_down, _is_heatgdt_active(), grave_down, s_down
        )
        ev !== nothing && put!(mainChannel, ev)
    end)
end #registerMouseScrollFunctions

function _resize_measurement_sphere!(MEH, mainStates::Vector{StateDataFields}, delta::Float32)
    old_val = MEH.active_measurement_radius_mm[]
    new_val = clamp(old_val + delta, 1.0f0, 100.0f0)
    MEH.active_measurement_radius_mm[] = new_val
    if !isempty(mainStates) && mainStates[1].mainForDisplayObjects !== nothing
        obj = mainStates[1].mainForDisplayObjects
        active_idx = findfirst(m -> m.is_active, obj.measurements)
        if active_idx !== nothing
            obj.measurements[active_idx].radius_mm = new_val
        end
    end
    return new_val
end

function _adjust_brush_size!(MEH, mainStates::Vector{StateDataFields}, step::Int)
    cur_width = Int32(1)
    for st in mainStates
        if !isempty(st.textureToModifyVec)
            cur_width = st.textureToModifyVec[1].strokeWidth
            break
        end
        for ts in st.mainForDisplayObjects.listOfTextSpecifications
            if ts.isEditable || ts.name == "Mask" || ts.name == "manualModif" || ts.isMultiDiscreteMask
                cur_width = ts.strokeWidth
                break
            end
        end
        cur_width > 1 && break
    end
    new_width = Int32(clamp(Int(cur_width) + step, 1, 20))
    MEH.reactToChangeBrushSize(MakieEvents.ChangeBrushSizeEvent(Int(new_width)), mainStates)
    try
        LMW = MEH._get_lmw()
        if LMW !== nothing
            obs_dict = getfield(LMW, :_lmw_observables)
            if haskey(obs_dict, :slider_brush)
                sl = obs_dict[:slider_brush]
                try
                    sl.selected_index[] = clamp(Int(new_width), 1, length(sl.range[]))
                catch
                    try sl.value[] = Int(new_width) catch; end
                end
            end
            if haskey(obs_dict, :redraw_trigger)
                obs_dict[:redraw_trigger][] = obs_dict[:redraw_trigger][] + 1
            end
        end
    catch; end
    return new_width
end

"""
    reactToBrushOrSphereScroll(data::BrushOrSphereScrollEvent, mainStates::Vector{StateDataFields})

Handles `Tab + Scroll`:
- In Measurement mode (`MEH.measurements_mode[]`): adjusts `active_measurement_radius_mm[]` (±1 mm, or ±5 mm with Shift).
- In Segmentation mode (paint or eraser active / `WF_EDIT_MASK`): adjusts paint/eraser `strokeWidth` (1..20 px) and syncs the Brush slider.
"""
function reactToBrushOrSphereScroll(data::BrushOrSphereScrollEvent, mainStates::Vector{StateDataFields})
    MEH = parentmodule(@__MODULE__).SegmentationDisplay.MakieEventHandlers
    if MEH.measurements_mode[]
        delta = Float32(data.scroll_delta > 0 ? 1.0f0 : -1.0f0) * (data.coarse ? 5.0f0 : 1.0f0)
        new_val = _resize_measurement_sphere!(MEH, mainStates, delta)
        @debug "Tab+Scroll resized SUV measurement sphere radius -> $(new_val) mm"
        return new_val
    end
    is_seg_mode = any(s -> s.valueForMasToSet.is_painting_active, mainStates) ||
        (isdefined(MEH, :get_workflow_state) && MEH.get_workflow_state() == MEH.ScientificWorkflow.WF_EDIT_MASK)
    if is_seg_mode
        step = (data.scroll_delta > 0 ? 1 : -1) * (data.coarse ? 3 : 1)
        new_w = _adjust_brush_size!(MEH, mainStates, step)
        @debug "Tab+Scroll resized paint/eraser brush -> $(new_w) px"
        return new_w
    end
    return nothing
end

"""
    reactToLabelOpacityScroll(data::LabelOpacityScrollEvent, mainStates::Vector{StateDataFields})

Handles `` ` + Scroll `` (and `` ` + Shift + Scroll `` for coarse steps):
adjusts discrete segmentation / overlay `maskContribution` in `[0.0, 1.0]` (`±0.05` fine, `±0.15` coarse)
and syncs the Label Opacity GUI slider and persisted `display_cfg`.
"""
function reactToLabelOpacityScroll(data::LabelOpacityScrollEvent, mainStates::Vector{StateDataFields})
    MEH = parentmodule(@__MODULE__).SegmentationDisplay.MakieEventHandlers
    is_ln = isdefined(MEH, :lymph_node_validation_mode) && MEH.lymph_node_validation_mode[]
    pref_name = is_ln ? "Anatomy" : "Mask"
    cur_opac = 0.5f0
    found = false
    n_st = length(mainStates)
    panel_order = data.window_id == 2 && n_st >= 6 ? vcat(6:n_st, 1:min(5, n_st)) : collect(1:n_st)
    # Prefer primary segmentation / anatomy spec so auxiliary overlays do not skew current opacity
    for idx in panel_order
        obj = mainStates[idx].mainForDisplayObjects
        obj === nothing && continue
        for tex in obj.listOfTextSpecifications
            if tex.name == pref_name || (!is_ln && tex.name == "segmentation")
                cur_opac = Float32(tex.maskContribution)
                found = true
                break
            end
        end
        found && break
    end
    if !found
        for idx in panel_order
            obj = mainStates[idx].mainForDisplayObjects
            obj === nothing && continue
            for tex in obj.listOfTextSpecifications
                if tex.isMultiDiscreteMask || (!tex.isMainImage && !tex.isNuclearMask)
                    cur_opac = Float32(tex.maskContribution)
                    found = true
                    break
                end
            end
            found && break
        end
    end
    if !found
        try
            LMW = MEH._get_lmw()
            if LMW !== nothing
                obs_dict = getfield(LMW, :_lmw_observables)
                if haskey(obs_dict, :slider_label_opacity)
                    cur_opac = Float32(obs_dict[:slider_label_opacity].value[])
                end
            end
        catch; end
    end
    step_f = Float32((data.scroll_delta > 0 ? 1.0 : -1.0) * (data.coarse ? 0.15 : 0.05))
    new_opac = clamp(round(cur_opac + step_f; digits=2), 0.0f0, 1.0f0)
    return MEH.reactToLabelOpacity(MakieEvents.LabelOpacityEvent(new_opac), mainStates)
end

"""
    reactToPetWindowMaxScroll(data::PetWindowMaxScrollEvent, mainStates::Vector{StateDataFields})

Handles `` S + Scroll `` (and `` S + Shift + Scroll `` for coarse steps):
adjusts the upper bound (top value) of the PET SUV window (`[0.2, 100.0]`, keeping at least `+0.1` above
the lower bound; `±1.0` fine, `±5.0` coarse) across displayed panels, syncs the PET windowing GUI slider
and textboxes, and persists the windowing state.
"""
function reactToPetWindowMaxScroll(data::PetWindowMaxScrollEvent, mainStates::Vector{StateDataFields})
    MEH = parentmodule(@__MODULE__).SegmentationDisplay.MakieEventHandlers
    cur_win = get(MEH.current_windowing, "PET", MEH.DEFAULT_WINDOWING["PET"])
    cur_min = length(cur_win) >= 1 ? Float32(cur_win[1]) : 0.1f0
    cur_max = length(cur_win) >= 2 ? Float32(cur_win[2]) : 10.0f0

    n_st = length(mainStates)
    panel_order = data.window_id == 2 && n_st >= 6 ? vcat(6:n_st, 1:min(5, n_st)) : collect(1:n_st)
    found_tex = false
    for idx in panel_order
        obj = mainStates[idx].mainForDisplayObjects
        obj === nothing && continue
        for tex in obj.listOfTextSpecifications
            tex_name_up = uppercase(strip(tex.name))
            tex_study_up = uppercase(strip(tex.studyType))
            if tex_name_up == "PET" || tex_study_up == "PET"
                if length(tex.minAndMaxValue) >= 2
                    cur_min = Float32(tex.minAndMaxValue[1])
                    cur_max = Float32(tex.minAndMaxValue[2])
                    found_tex = true
                    break
                end
            end
        end
        found_tex && break
    end

    step_suv = Float32((data.scroll_delta > 0 ? 1.0 : -1.0) * (data.coarse ? 5.0 : 1.0))
    min_allowed_max = clamp(round(cur_min + 0.1f0; digits=1), 0.2f0, 100.0f0)
    new_max = clamp(round(cur_max + step_suv; digits=1), min_allowed_max, 100.0f0)

    MEH.reactToWindowing(MakieEvents.WindowingEvent("PET", cur_min, new_max), mainStates)
    try
        LMW = MEH._get_lmw()
        if LMW !== nothing
            obs_dict = getfield(LMW, :_lmw_observables)
            haskey(obs_dict, :sync_windowing_gui) && obs_dict[:sync_windowing_gui]("PET", cur_min, new_max)
        end
    catch; end
    return new_max
end

"""
    reactToScrollZoom(data::ScrollZoomEvent, mainStates::Vector{StateDataFields})

Handles continuous scaling logic when holding `Shift` + `Scroll`.
The zooming dynamically recalculates `calcDimsStruct.zoom` and clips bounds (1.0x - 40.0x zoom). Automatically resets panning logic when fully zoomed out. Triggers a render pass immediately upon recalculation.
"""
function reactToScrollZoom(data::ScrollZoomEvent, mainStates::Vector{StateDataFields})
    MEH = parentmodule(@__MODULE__).SegmentationDisplay.MakieEventHandlers
    if MEH.measurements_mode[]
        # Resize measurement sphere!
        delta = data.scroll_delta > 0 ? 1.0f0 : -1.0f0
        if is_shift_down_ref[]
            delta *= 5.0f0 # Faster resize
        end
        _resize_measurement_sphere!(MEH, mainStates, delta)
        return
    end

    win_idx = clamp(data.window_id, 1, 2)

    zoomState = quadZoomStates[win_idx]
    
    panelIdx = if zoomState.isZoomed
        zoomState.zoomedPanel
    else
        p = mainStates[1].switchIndex
        # Enforce window bounds based on the window the event came from
        if data.window_id == 2 && p <= 5 && length(mainStates) >= 10
            p + 5
        elseif data.window_id == 1 && p > 5
            p - 5
        else
            p
        end
    end
    
    if panelIdx < 1 || panelIdx > length(mainStates)
        panelIdx = data.window_id == 2 ? 6 : 1
    end
    mainState = mainStates[panelIdx]

    # Dynamically scale zooming speed (15% per tick with scaling for higher zoom)
    zoomSpeed = 0.15f0 * max(1.0f0, mainState.calcDimsStruct.zoom / 2.0f0)
    delta = Float32(data.zoom_delta * zoomSpeed)
    
    newZoom = clamp(mainState.calcDimsStruct.zoom + delta, 1.0f0, 40.0f0)
    
    # Only reset to base zoom and center pan when zooming OUT and reaching base scale
    if delta < 0 && newZoom <= 1.02f0
        newZoom = 1.0f0
        mainState.calcDimsStruct.panX = 0.0f0
        mainState.calcDimsStruct.panY = 0.0f0
    end
    
    mainState.calcDimsStruct.zoom = newZoom
    if isdefined(MEH, :mri_main_multimodal_mode) && MEH.mri_main_multimodal_mode[] && panelIdx in (1, 2, 3, 4)
        for p in 1:min(4, length(mainStates))
            mainStates[p].calcDimsStruct.zoom = newZoom
            mainStates[p].calcDimsStruct.panX = mainState.calcDimsStruct.panX
            mainStates[p].calcDimsStruct.panY = mainState.calcDimsStruct.panY
        end
    elseif isdefined(MEH, :mri_compare_mode) && MEH.mri_compare_mode[] && panelIdx in (6, 7, 8, 9) && length(mainStates) >= 9
        for p_mri in 6:9
            mainStates[p_mri].calcDimsStruct.zoom = newZoom
            mainStates[p_mri].calcDimsStruct.panX = mainState.calcDimsStruct.panX
            mainStates[p_mri].calcDimsStruct.panY = mainState.calcDimsStruct.panY
        end
    elseif isdefined(MEH, :compare_mode) && MEH.compare_mode[] && length(mainStates) >= 5
        is_m2 = false
        try; is_m2 = MEH._is_m2_window_active(); catch; end
        if !is_m2
            other_p = panelIdx == 1 ? 5 : (panelIdx == 5 ? 1 : 0)
            if other_p > 0 && other_p <= length(mainStates)
                mainStates[other_p].calcDimsStruct.zoom = newZoom
                mainStates[other_p].calcDimsStruct.panX = mainState.calcDimsStruct.panX
                mainStates[other_p].calcDimsStruct.panY = mainState.calcDimsStruct.panY
            end
        end
    end
    @debug "Shift-Scroll Zoom: $(round(newZoom, digits=2))x (panel=$panelIdx)"
    # GPU zoom: no reactToScroll needed — render loop picks up new zoom via push constants
end



"""
    reactToScroll(data::ScrollEvent, mainStates::Vector{StateDataFields}, toBeSavedForBack::Bool=true)

Core scroll-navigation function executed sequentially by the `GL_Consumer` thread.

# Logic Flow:
1. Calculates target slice by applying `scroll_delta` (multiplied by 10 if fast-scroll `Shift` is active).
2. Extracts the 2D cross-section data (`SingleSliceDat`) from the 3D raw voxel volume (`ThreeDimRawDat`) associated with the active panel.
3. Automatically triggers 3D synchronizations (`reactToScroll` loops recursively) for QuadView configurations. Updates orthogonal coronal/sagittal panels immediately based on world-coordinate intersections with the axial view.
4. Uploads data into GPU textures and calls `glClear`/`glDrawElements` via the consumer block.
"""
function reactToScroll(data::ScrollEvent, mainStates::Vector{StateDataFields}, toBeSavedForBack::Bool=true)
    scrollNumb = data.scroll_delta
    
    t_start = time_ns()
    win_idx = clamp(data.window_id, 1, 2)
    zoomState = quadZoomStates[win_idx]
    
    clickedPanel = if zoomState.isZoomed
        zoomState.zoomedPanel
    else
        p = mainStates[1].switchIndex
        # Enforce window bounds
        if data.window_id == 2 && p <= 5 && length(mainStates) >= 10
            p + 5
        elseif data.window_id == 1 && p > 5
            p - 5
        else
            p
        end
    end
    
    if clickedPanel < 1 || clickedPanel > length(mainStates)
        clickedPanel = data.window_id == 2 ? 6 : 1
    end
    mainState = mainStates[clickedPanel]

    delta = mainState.mainForDisplayObjects.isFastScroll ? scrollNumb * 10 : scrollNumb

    if length(mainStates) > 1 && mainState.mainForDisplayObjects.isSyncScrollOn
        active_panels = Int[]
        slice_overrides = Dict{Int,Int}()
        for (i, pState) in enumerate(mainStates)
            lastSlice = pState.onScrollData.slicesNumber
            if lastSlice > 0
                push!(active_panels, i)
                newSlice = clamp(pState.currentDisplayedSlice + delta, 1, lastSlice)
                slice_overrides[i] = newSlice
            end
        end
        reactToScrollMultiPanel!(active_panels, mainStates, slice_overrides)
    else
        # Single panel scroll (with compare mode dual-window pairing)
        lastSlice = mainState.onScrollData.slicesNumber
        if lastSlice > 0
            newSlice = clamp(mainState.currentDisplayedSlice + delta, 1, lastSlice)
            active_panels = Int[clickedPanel]
            slice_overrides = Dict{Int,Int}(clickedPanel => newSlice)
            
            # If compare mode is active and secondary window panels exist (6..9),
            # synchronize the paired panel to the EXACT same slice!
            try
                MEH = parentmodule(@__MODULE__).SegmentationDisplay.MakieEventHandlers
                if isdefined(MEH, :mri_main_multimodal_mode) && MEH.mri_main_multimodal_mode[] && clickedPanel in (1, 2, 3, 4)
                    for p in 1:min(4, length(mainStates))
                        if p != clickedPanel
                            p_last = mainStates[p].onScrollData.slicesNumber
                            if p_last > 0
                                push!(active_panels, p)
                                slice_overrides[p] = clamp(newSlice, 1, p_last)
                            end
                        end
                    end
                    if isdefined(MEH, :mri_compare_mode) && MEH.mri_compare_mode[] && length(mainStates) >= 9
                        for p_mri in 6:9
                            p_last = mainStates[p_mri].onScrollData.slicesNumber
                            if p_last > 0
                                push!(active_panels, p_mri)
                                slice_overrides[p_mri] = clamp(newSlice, 1, p_last)
                            end
                        end
                    end
                elseif isdefined(MEH, :mri_compare_mode) && MEH.mri_compare_mode[] && length(mainStates) >= 9
                    plane_mri = mainStates[6].onScrollData.dimensionToScroll
                    if clickedPanel in (6, 7, 8, 9)
                        for p_mri in 6:9
                            if p_mri != clickedPanel
                                p_last = mainStates[p_mri].onScrollData.slicesNumber
                                if p_last > 0
                                    push!(active_panels, p_mri)
                                    slice_overrides[p_mri] = clamp(newSlice, 1, p_last)
                                end
                            end
                        end
                        # Also sync matching orientation in Main Window (1/2 for Axial, 3 for Sagittal, 4 for Coronal)
                        w1_pairs = plane_mri == 1 ? [3] : (plane_mri == 2 ? [4] : [1, 2])
                        for w1_p in w1_pairs
                            if w1_p <= length(mainStates)
                                p_last = mainStates[w1_p].onScrollData.slicesNumber
                                if p_last > 0
                                    push!(active_panels, w1_p)
                                    slice_overrides[w1_p] = clamp(newSlice, 1, p_last)
                                end
                            end
                        end
                    else
                        # Scrolled in Main Window (1..4) — sync panels 6..9 if orientation matches
                        w1_dim = clickedPanel == 3 ? 1 : (clickedPanel == 4 ? 2 : mainStates[clickedPanel].onScrollData.dimensionToScroll)
                        if clickedPanel == 1 && mainStates[2].onScrollData.slicesNumber > 0
                            push!(active_panels, 2)
                            slice_overrides[2] = clamp(newSlice, 1, mainStates[2].onScrollData.slicesNumber)
                        elseif clickedPanel == 2 && mainStates[1].onScrollData.slicesNumber > 0
                            push!(active_panels, 1)
                            slice_overrides[1] = clamp(newSlice, 1, mainStates[1].onScrollData.slicesNumber)
                        end
                        if w1_dim == plane_mri
                            for p_mri in 6:9
                                p_last = mainStates[p_mri].onScrollData.slicesNumber
                                if p_last > 0
                                    push!(active_panels, p_mri)
                                    slice_overrides[p_mri] = clamp(newSlice, 1, p_last)
                                end
                            end
                        end
                    end
                elseif MEH.compare_mode[] && length(mainStates) >= 5
                    is_m2 = false
                    try; is_m2 = MEH._is_m2_window_active(); catch; end
                    if !is_m2
                        pair_map = Dict(1 => [5], 5 => [1])
                    else
                        pair_map = Dict(
                            1 => [6, 7, 2],
                            2 => [7, 1, 6],
                            3 => [8],
                            4 => [9],
                            6 => [1, 2, 7],
                            7 => [2, 1, 6],
                            8 => [3],
                            9 => [4]
                        )
                    end
                    if haskey(pair_map, clickedPanel)
                        for paired_idx in pair_map[clickedPanel]
                            if paired_idx <= length(mainStates)
                                p_last = mainStates[paired_idx].onScrollData.slicesNumber
                                if p_last > 0
                                    push!(active_panels, paired_idx)
                                    slice_overrides[paired_idx] = clamp(newSlice, 1, p_last)
                                end
                            end
                        end
                    end
                end
            catch; end
            
            reactToScrollMultiPanel!(active_panels, mainStates, slice_overrides)
        end
    end

    t_end = time_ns()
    action = scrollNumb != 0 ? "SCROLL" : "REDRAW"
    @debug "[BENCH] reactToScroll ($(action)): $(round((t_end-t_start)/1e6, digits=1))ms"
end#reactToScroll
function getSvCurrentSlice(all_supervoxels::Dict{Int, Dict{Int, Dict{String,Any}}}, slice_number, mainState=nothing)
    # Get the current axis
    current_axis = mainState !== nothing ? mainState.onScrollData.dimensionToScroll : 3

    # Check if we have supervoxels for this axis
    if !haskey(all_supervoxels, current_axis)
        return Dict{String,Any}(
            "supervoxel_vertices" => Float32[],
            "supervoxel_indices" => UInt32[],
            "slice_position" => Float64(slice_number)
        )
    end

    # Get the supervoxels for the current axis
    axis_supervoxels = all_supervoxels[current_axis]

    # Find the closest slice
    slice_positions = [sv["slice_position"] for (_, sv) in axis_supervoxels]
    if isempty(slice_positions)
        return Dict{String,Any}(
            "supervoxel_vertices" => Float32[],
            "supervoxel_indices" => UInt32[],
            "slice_position" => Float64(slice_number)
        )
    end

    closest_slice_key = argmin(abs.(collect(keys(axis_supervoxels)) .- slice_number))
    slice_key = collect(keys(axis_supervoxels))[closest_slice_key]

    return axis_supervoxels[slice_key]
end

# function getSvCurrentSlice(all_supervoxels::Dict{Int, Dict{String,Any}}, slice_number)
#     if haskey(all_supervoxels, slice_number)
#         return all_supervoxels[slice_number]
#     else
#         return Dict{String,Any}(
#             "supervoxel_vertices" => Float32[],
#             "supervoxel_indices" => UInt32[],
#             "slice_position" => Float64(slice_number)
#             )

#     end
# end

"""
    reactToScrollMultiPanel!(panels, mainStates, sliceOverrides)

Batch texture upload for multiple panels in ONE pass. Only uploads texture data
(glTexSubImage2D) without text rendering or draw calls — consumer loop renders.

This replaces N sequential `reactToScroll(0, ...)` calls with a single batch,
avoiding per-panel overhead:
  - No per-panel glUseProgram / glBufferData for text shader
  - No per-panel FreeType CPU text rendering
  - No per-panel glDrawElements
  - No per-panel reactivateMainObj buffer upload

`sliceOverrides` is a Dict{Int,Int} mapping panel_idx => slice_number.
If a panel is not in sliceOverrides, its currentDisplayedSlice is used.
"""
function reactToScrollMultiPanel!(panels::Vector{Int}, mainStates::Vector{StateDataFields},
                                  sliceOverrides::Dict{Int,Int}=Dict{Int,Int}())
    t_start = time_ns()
    n_uploads = 0
    for panel_idx in panels
        if panel_idx < 1 || panel_idx > length(mainStates)
            continue
        end
        panelState = mainStates[panel_idx]
        lastSlice = panelState.onScrollData.slicesNumber
        if lastSlice < 1 || panelState.calcDimsStruct.mainQuadVertSize <= 0 || all(iszero, panelState.calcDimsStruct.mainImageQuadVert)
            continue
        end
        
        prev_slice = panelState.currentDisplayedSlice
        current = get(sliceOverrides, panel_idx, prev_slice)
        current = clamp(current, 1, lastSlice)
        slice_changed = (current != prev_slice) || (panelState.currentlyDispDat.sliceNumber == 0)
        panelState.currentDisplayedSlice = current
        panelState.isSliceChanged = true
        
        # Slice 3D→2D for all textures in this panel
        singleSlDat = panelState.onScrollData.dataToScroll |>
            (scrDat) -> map(threeDimDat -> threeToTwoDimm(threeDimDat.type, Int64(current), panelState.onScrollData.dimensionToScroll, threeDimDat), scrDat) |>
            (twoDimList) -> SingleSliceDat(listOfDataAndImageNames=twoDimList, sliceNumber=current)
        
        # Upload image textures only (no text, no draw calls)
        modulelistOfTextSpecs = panelState.mainForDisplayObjects.listOfTextSpecifications
        calcDimStruct = panelState.calcDimsStruct
        for updateDat in singleSlDat.listOfDataAndImageNames
            # Optimization: if slice didn't change, only upload dynamic overlays (Bone, Mask, Anatomy)
            if !slice_changed && updateDat.name != "Bone_Overlay" && updateDat.name != "Mask" && updateDat.name != "manualModif" && updateDat.name != "Anatomy"
                continue
            end
            idx = findfirst(ts -> ts.name == updateDat.name, modulelistOfTextSpecs)
            if idx !== nothing
                texSpec = modulelistOfTextSpecs[idx]
                # GPU zoom/pan: upload raw unzoomed data — zoom/pan applied by vertex shader uvScale/uvOffset uniforms
                TextureManag.updateTexture(updateDat.type, updateDat.dat, texSpec, 0, 0, calcDimStruct.imageTextureWidth, calcDimStruct.imageTextureHeight)
                n_uploads += 1
            end
        end
        
        # NOTE: Text rendering calls removed — activateForTextDisp, addTextToTexture,
        # reactivateMainObj are all no-ops in the Vulkan backend. The condition
        # check and function calls were pure waste per scroll per panel.
        
        panelState.currentlyDispDat = singleSlDat
        
        # Update mouse position tracking (direct construction, no temp array)
        lastMouse = panelState.lastRecordedMousePosition
        panelState.lastRecordedMousePosition = CartesianIndex(lastMouse[1], lastMouse[2], current)
    end
    t_ms = (time_ns() - t_start) / 1e6
    if t_ms > 20.0
        println("  [BENCH] reactToScrollMultiPanel!($(length(panels)) panels, $n_uploads tex): $(round(t_ms, digits=1))ms"); flush(stdout)
    end
end

end #ReactToScroll
