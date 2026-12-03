
"""
code adapted from https://discourse.julialang.org/t/custom-subject-in-rocket-jl-for-mouse-events-from-glfw/65133/3
module coordinating response to the  keyboard input - mainly shortcuts that  helps controlling  active/visible texture2D
"""
#@doc ReactOnKeyboardSTR
module ReactOnKeyboard
using Setfield, GLFW, Dictionaries, Parameters, DataTypesBasic
using ..DisplayWords, ..StructsManag, ..PrepareWindow, ..DataStructs, ..ForDisplayStructs, ..TextureManag, ..OpenGLDisplayUtils, ..Uniforms
using ..KeyboardMouseHelper, ..KeyboardVisibility, ..OtherKeyboardActions, ..WindowControll, ..ChangePlane
using ..MakieEvents
# using ..MaskDiffrence
export reactToKeyInput, reactToKeyboard, registerKeyboardFunctions, processKeysInfo, register_keyboard_channel!

const keyboard_channel_ref = Ref{Union{Nothing, Base.Channel{Any}}}(nothing)
const keyboard_window_ref = Ref{Any}(nothing)
const is_ctrl_down_ref = Ref(false)
const is_alt_down_ref = Ref(false)

function _clear_legacy_modifiers!(st::StateDataFields)
    st.fieldKeyboardStruct.isCtrlPressed = false
    st.fieldKeyboardStruct.isShiftPressed = false
    st.fieldKeyboardStruct.isAltPressed = false
    st.fieldKeyboardStruct.isSpacePressed = false
    st.fieldKeyboardStruct.isTAbPressed = false
    st.fieldKeyboardStruct.isEnterPressed = false
    st.fieldKeyboardStruct.isF1Pressed = false
    st.fieldKeyboardStruct.isF2Pressed = false
    st.fieldKeyboardStruct.isF3Pressed = false
    st.fieldKeyboardStruct.isF4Pressed = false
    st.fieldKeyboardStruct.isF5Pressed = false
    st.fieldKeyboardStruct.isF6Pressed = false
    st.fieldKeyboardStruct.isF7Pressed = false
    st.fieldKeyboardStruct.isF8Pressed = false
    st.fieldKeyboardStruct.isF9Pressed = false
    st.fieldKeyboardStruct.isZPressed = false
    st.fieldKeyboardStruct.isFPressed = false
    st.fieldKeyboardStruct.isSPressed = false
    st.fieldKeyboardStruct.isCPressed = false
    st.fieldKeyboardStruct.isPlusPressed = false
    st.fieldKeyboardStruct.isMinusPressed = false
    st.fieldKeyboardStruct.isLeftBracketPressed = false
    st.fieldKeyboardStruct.isRightBracketPressed = false
end

function _clear_legacy_modifiers!(states::Vector{StateDataFields})
    for st in states
        _clear_legacy_modifiers!(st)
    end
end

function _reset_all_modifier_refs!()
    is_shift_down_ref[] = false
    is_ctrl_down_ref[] = false
    is_left_ctrl_down_ref[] = false
    is_right_ctrl_down_ref[] = false
    is_alt_down_ref[] = false
    is_left_alt_down_ref[] = false
    is_tab_down_ref[] = false
    is_grave_down_ref[] = false
    is_s_down_ref[] = false
    s_scroll_used_ref[] = false
end

function register_keyboard_channel!(ch::Base.Channel{Any})
    keyboard_channel_ref[] = ch
end

function _get_event_channel()
    if keyboard_channel_ref[] !== nothing
        return keyboard_channel_ref[]
    end
    try
        p = parentmodule(@__MODULE__)
        if isdefined(p, :SegmentationDisplay) && isdefined(p.SegmentationDisplay, :MakieEventHandlers)
            return p.SegmentationDisplay.MakieEventHandlers.main_event_channel[]
        end
    catch; end
    return nothing
end

function _is_lesion_review()
    try
        p = parentmodule(@__MODULE__)
        if isdefined(p, :SegmentationDisplay) && isdefined(p.SegmentationDisplay, :MakieEventHandlers)
            st = p.SegmentationDisplay.MakieEventHandlers.get_workflow_state()
            return string(st) == "WF_LESION_REVIEW"
        end
    catch; end
    return true
end

function _get_active_lesion_id()
    try
        p = parentmodule(@__MODULE__)
        if isdefined(p, :SegmentationDisplay) && isdefined(p.SegmentationDisplay, :MakieEventHandlers)
            MEH = p.SegmentationDisplay.MakieEventHandlers
            LMW = MEH._get_lmw()
            if LMW !== nothing
                if haskey(LMW._lmw_observables, :active_lesion_id)
                    lid_str = LMW._lmw_observables[:active_lesion_id][]
                    parsed = LMW.parse_lesion_id(lid_str)
                    if parsed !== nothing && parsed > 0
                        return parsed
                    end
                elseif isdefined(LMW, :active_lesion_id)
                    lid_str = LMW.active_lesion_id[]
                    parsed = LMW.parse_lesion_id(lid_str)
                    if parsed !== nothing && parsed > 0
                        return parsed
                    end
                end
            end
            lid = MEH.current_active_lesion_id[]
            if lid > 0
                return lid
            end
        end
    catch; end
    return 0
end

function _get_ct_preset_bounds(preset_key::String, def_min::Float32, def_max::Float32)::Tuple{Float32, Float32}
    try
        top = parentmodule(@__MODULE__)
        if isdefined(top, :SegmentationDisplay) && isdefined(top.SegmentationDisplay, :MakieEventHandlers)
            MEH = top.SegmentationDisplay.MakieEventHandlers
            if isdefined(MEH, :get_ct_preset_windowing)
                return MEH.get_ct_preset_windowing(preset_key)
            end
        end
    catch; end
    return (def_min, def_max)
end

function _sync_windowing_gui(modality::String, min_v::Float32, max_v::Float32)
    try
        top = parentmodule(@__MODULE__)
        if isdefined(top, :LesionMetadataWindow)
            obs_dict = getfield(top.LesionMetadataWindow, :_lmw_observables)
            if haskey(obs_dict, :sync_windowing_gui)
                obs_dict[:sync_windowing_gui](modality, min_v, max_v)
            else
                key = modality == "CT" ? :sync_ct_gui : :sync_pet_gui
                if haskey(obs_dict, key)
                    obs_dict[key](min_v, max_v)
                end
            end
            # Force Makie redraw (safe)
            if haskey(obs_dict, :redraw_trigger)
                obs_dict[:redraw_trigger][] = obs_dict[:redraw_trigger][] + 1
            end
        end
    catch; end
end

"""
registering functions to the GLFW
window - GLFW window with Visualization
"""
function registerKeyboardFunctions(window::GLFW.Window, mainChannel::Base.Channel{Any})
    keyboard_channel_ref[] = mainChannel
    keyboard_window_ref[] = window
    GLFW.SetWindowFocusCallback(window, (_, focused) -> begin
        if !Bool(focused)
            _reset_all_modifier_refs!()
        end
    end)
    GLFW.SetKeyCallback(window, (_, key, scancode, action, mods) -> begin
        if key == GLFW.KEY_LEFT_SHIFT || key == GLFW.KEY_RIGHT_SHIFT
            is_shift_down_ref[] = (action != GLFW.RELEASE)
        elseif key == GLFW.KEY_LEFT_CONTROL || key == GLFW.KEY_RIGHT_CONTROL
            is_ctrl_down_ref[] = (action != GLFW.RELEASE)
            if key == GLFW.KEY_LEFT_CONTROL
                is_left_ctrl_down_ref[] = (action != GLFW.RELEASE)
            elseif key == GLFW.KEY_RIGHT_CONTROL
                is_right_ctrl_down_ref[] = (action != GLFW.RELEASE)
            end
        elseif key == GLFW.KEY_LEFT_ALT || key == GLFW.KEY_RIGHT_ALT
            is_alt_down_ref[] = (action != GLFW.RELEASE)
            if key == GLFW.KEY_LEFT_ALT
                is_left_alt_down_ref[] = (action != GLFW.RELEASE)
            end
        elseif key == GLFW.KEY_TAB
            is_tab_down_ref[] = (action != GLFW.RELEASE)
        elseif key == GLFW.KEY_GRAVE_ACCENT
            is_grave_down_ref[] = (action != GLFW.RELEASE)
        elseif key == GLFW.KEY_S
            if action == GLFW.PRESS
                if !is_s_down_ref[]
                    s_scroll_used_ref[] = false
                end
                is_s_down_ref[] = true
            elseif action == GLFW.RELEASE
                is_s_down_ref[] = false
            else
                is_s_down_ref[] = true
            end
        else
            # Reconcile modifier refs against actual GLFW event mods on non-modifier keys
            # so focus-loss missed releases can never leave Ctrl/Alt/Shift latched true.
            is_ctrl_down_ref[] = (Int32(mods) & Int32(0x0002)) != 0
            if !is_ctrl_down_ref[]
                is_left_ctrl_down_ref[] = false
                is_right_ctrl_down_ref[] = false
            end
            is_alt_down_ref[] = (Int32(mods) & Int32(0x0004)) != 0
            if !is_alt_down_ref[]
                is_left_alt_down_ref[] = false
            end
            is_shift_down_ref[] = (Int32(mods) & Int32(0x0001)) != 0
        end
        keyInputInstance = KeyInputFields(scancode=Int32(key), action=action, mods=Int32(mods))
        put!(mainChannel, keyInputInstance)
    end)
end #registerKeyboardFunctions


#multiple dispatch controls what will be invoked
processKeysInfo(a::Const{Nothing}, stateObject::StateDataFields, keyInfo::KeyboardStruct) = "" # just doing nothing in case of empty option
processKeysInfo(a::Identity{Tuple{Const{Nothing},Identity{TextureSpec{T}}}}, stateObject::StateDataFields, keyInfo::KeyboardStruct) where {T} = "" # just doing nothing in case of empty option
processKeysInfo(a::Identity{Tuple{Const{Nothing},Const{Nothing}}}, stateObject::StateDataFields, keyInfo::KeyboardStruct) = "" # just doing nothing in case of empty option
processKeysInfo(a::Identity{Tuple{Identity{TextureSpec{T}},Const{Nothing}}}, stateObject::StateDataFields, keyInfo::KeyboardStruct) where {T} = "" # just doing nothing in case of empty option
#just passing definitions from submodules
processKeysInfo(textSpecObs::Identity{TextureSpec{T}}, stateObject::StateDataFields, keyInfo::KeyboardStruct) where {T} = KeyboardVisibility.processKeysInfo(textSpecObs, stateObject, keyInfo)
processKeysInfo(toScrollDatPrim::Identity{DataToScrollDims}, stateObject::StateDataFields, keyInfo::KeyboardStruct, toBeSavedForBack::Bool=true) = ChangePlane.processKeysInfo(toScrollDatPrim, stateObject, keyInfo, toBeSavedForBack)
# processKeysInfo(maskNumbs::Identity{Tuple{Identity{TextureSpec{T}},Identity{TextureSpec{G}}}}, stateObject::StateDataFields, keyInfo::KeyboardStruct) where {T,G} = MaskDiffrence.processKeysInfo(maskNumbs, stateObject, keyInfo)
processKeysInfo(numbb::Identity{Int64}, stateObject::StateDataFields, keyInfo::KeyboardStruct, toBeSavedForBack::Bool=true) = OtherKeyboardActions.processKeysInfo(numbb, stateObject, keyInfo, toBeSavedForBack)
processKeysInfo(numbb::Identity{Bool}, stateObject::StateDataFields, keyInfo::KeyboardStruct) = OtherKeyboardActions.processKeysInfoUndo(numbb, stateObject, keyInfo)
processKeysInfo(annot::Identity{AnnotationStruct}, stateObject::StateDataFields, keyInfo::KeyboardStruct, toBeSavedForBack::Bool=true) = OtherKeyboardActions.processKeysInfo(annot, stateObject, keyInfo, toBeSavedForBack)
processKeysInfo(isTobeFast::Identity{Tuple{Bool,Bool}}, stateObject::StateDataFields, keyInfo::KeyboardStruct, toBeSavedForBack::Bool=true) = KeyboardMouseHelper.processKeysInfo(isTobeFast, stateObject, keyInfo, toBeSavedForBack)
processKeysInfo(annot::Identity{ToggleSyncScroll}, stateObject::StateDataFields, keyInfo::KeyboardStruct, toBeSavedForBack::Bool=true) = OtherKeyboardActions.processKeysInfo(annot, stateObject, keyInfo, toBeSavedForBack)

processKeysInfo(wind::Identity{WindowControlStruct}, stateObject::StateDataFields, keyInfo::KeyboardStruct, toBeSavedForBack::Bool=true) = WindowControll.processKeysInfo(wind, stateObject, keyInfo, toBeSavedForBack)





"""
Given keyInfo struct wit information about pressed keys it can process them to make some actions  - generally activating keyboard shortcuts
shift + number - make mask associated with given number visible
ctrl + number -  make mask associated with given number invisible
alt + number -  make mask associated with given number active for mouse interaction
tab + number - sets the number that will be  used as an input to masks modified by mouse
shift + numberA + "m" +numberB  - display diffrence between masks associated with numberA and numberB - also it makes automaticall mask A and B invisible
ctrl + numberA + "m" +numberB  - stops displaying diffrence between masks associated with numberA and numberB - also it makes automaticall mask A and B visible
space + 1 or 2 or 3 - change the plane of view (transverse, coronal, sagittal)
ctrl + z - undo last action
tab +/- increase or decrease stroke width
F1, F2 ... - switch between defined window display characteristics - like min shown white and mx shown black ...
"""
function reactToKeyboard(keyInfo::KeyboardStruct, mainState::StateDataFields)
    #we got this only when ctrl/shift/als is released or enter is pressed
    obj = mainState.mainForDisplayObjects
    # processing here on is based on multiple dispatch mainly
    processKeysInfo(parseString(keyInfo.lastKeysPressed, mainState, keyInfo), mainState, keyInfo)
end#reactToKeyboard


function _trigger_open_prior_report()
    try
        top = parentmodule(@__MODULE__)
        if isdefined(top, :LesionMetadataWindow)
            lmw_obs = getfield(top.LesionMetadataWindow, :_lmw_observables)
            if haskey(lmw_obs, :obs_open_prior_report)
                obs = lmw_obs[:obs_open_prior_report]
                obs[] = obs[] + 1
                return true
            end
        end
        if isdefined(top, :PriorReportWindow)
            top.PriorReportWindow.open_prior_report_window(; lang="EN")
            return true
        end
    catch e
        @warn "[PRIOR-REPORT] Shortcut failed: $e"
    end
    return false
end

"""
Function reactToKeyInput, handled keyboardStruct modification with the keyInput data
passed through the channel
"""
function reactToKeyInput(keyInputInfo::KeyInputFields, mainStates::Vector{StateDataFields})
    mainState = mainStates[mainStates[1].switchIndex]

    keyReleaseAction = collect(instances(GLFW.Action))[1]
    keyPressAction = collect(instances(GLFW.Action))[2]
    act = nothing
    if keyInputInfo.action == keyReleaseAction
        act = 1
    elseif keyInputInfo.action == keyPressAction
        act = 2
    else
        act = -1
    end

    if (act > 0)# so we have press or relese
        scCode = ""
        if keyInputInfo.scancode == Int32(GLFW.KEY_RIGHT_CONTROL) || keyInputInfo.scancode == Int32(GLFW.KEY_LEFT_CONTROL)
            is_ctrl_down_ref[] = (keyInputInfo.action != GLFW.RELEASE)
            if keyInputInfo.scancode == Int32(GLFW.KEY_LEFT_CONTROL)
                is_left_ctrl_down_ref[] = (keyInputInfo.action != GLFW.RELEASE)
            elseif keyInputInfo.scancode == Int32(GLFW.KEY_RIGHT_CONTROL)
                is_right_ctrl_down_ref[] = (keyInputInfo.action != GLFW.RELEASE)
            end
            scCode = "ctrl"

        elseif keyInputInfo.scancode == Int32(GLFW.KEY_LEFT_SHIFT) || keyInputInfo.scancode == Int32(GLFW.KEY_RIGHT_SHIFT)
            scCode = "shift"

        elseif keyInputInfo.scancode == Int32(GLFW.KEY_RIGHT_ALT) || keyInputInfo.scancode == Int32(GLFW.KEY_LEFT_ALT)
            is_alt_down_ref[] = (keyInputInfo.action != GLFW.RELEASE)
            if keyInputInfo.scancode == Int32(GLFW.KEY_LEFT_ALT)
                is_left_alt_down_ref[] = (keyInputInfo.action != GLFW.RELEASE)
            end
            scCode = "alt"

        elseif keyInputInfo.scancode == Int32(GLFW.KEY_SPACE)
            scCode = "space"

        elseif keyInputInfo.scancode == Int32(GLFW.KEY_TAB)
            is_tab_down_ref[] = (keyInputInfo.action != GLFW.RELEASE)
            scCode = "tab"

        elseif keyInputInfo.scancode == Int32(GLFW.KEY_GRAVE_ACCENT)
            is_grave_down_ref[] = (keyInputInfo.action != GLFW.RELEASE)
            scCode = "grave"

        elseif keyInputInfo.scancode == Int32(GLFW.KEY_ENTER)
            scCode = "enter"

        elseif keyInputInfo.scancode == Int32(GLFW.KEY_F1)
            if keyInputInfo.action == GLFW.PRESS
                wmin, wmax = _get_ct_preset_bounds("CT_SOFT", -160.0f0, 240.0f0)
                ch = _get_event_channel()
                ch !== nothing && put!(ch, MakieEvents.WindowingEvent("CT", wmin, wmax))
                _sync_windowing_gui("CT", wmin, wmax)
            end
            return
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_F2)
            if keyInputInfo.action == GLFW.PRESS
                wmin, wmax = _get_ct_preset_bounds("CT_BONE", -450.0f0, 1050.0f0)
                ch = _get_event_channel()
                ch !== nothing && put!(ch, MakieEvents.WindowingEvent("CT", wmin, wmax))
                _sync_windowing_gui("CT", wmin, wmax)
            end
            return
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_F3)
            if keyInputInfo.action == GLFW.PRESS
                wmin, wmax = _get_ct_preset_bounds("CT_LUNG", -1350.0f0, 150.0f0)
                ch = _get_event_channel()
                ch !== nothing && put!(ch, MakieEvents.WindowingEvent("CT", wmin, wmax))
                _sync_windowing_gui("CT", wmin, wmax)
            end
            return
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_F4)
            if keyInputInfo.action == GLFW.PRESS
                ch = _get_event_channel()
                ch !== nothing && put!(ch, MakieEvents.WindowingEvent("CT", -40.0f0, 120.0f0))
                _sync_windowing_gui("CT", -40.0f0, 120.0f0)
            end
            return
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_F5)
            if keyInputInfo.action == GLFW.PRESS
                ch = _get_event_channel()
                ch !== nothing && put!(ch, MakieEvents.WindowingEvent("CT", -30.0f0, 200.0f0))
                _sync_windowing_gui("CT", -30.0f0, 200.0f0)
            end
            return
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_F6)
            if keyInputInfo.action == GLFW.PRESS
                ch = _get_event_channel()
                ch !== nothing && put!(ch, MakieEvents.WindowingEvent("CT", -125.0f0, 225.0f0))
                _sync_windowing_gui("CT", -125.0f0, 225.0f0)
            end
            return
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_F7)
            if keyInputInfo.action == GLFW.PRESS
                ch = _get_event_channel()
                ch !== nothing && put!(ch, MakieEvents.WindowingEvent("PET", 0.0f0, 5.0f0))
                _sync_windowing_gui("PET", 0.0f0, 5.0f0)
            end
            return
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_F8)
            if keyInputInfo.action == GLFW.PRESS
                ch = _get_event_channel()
                ch !== nothing && put!(ch, MakieEvents.WindowingEvent("PET", 0.0f0, 10.0f0))
                _sync_windowing_gui("PET", 0.0f0, 10.0f0)
            end
            return
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_F9)
            if keyInputInfo.action == GLFW.PRESS
                ch = _get_event_channel()
                ch !== nothing && put!(ch, MakieEvents.WindowingEvent("PET", 0.0f0, 15.0f0))
                _sync_windowing_gui("PET", 0.0f0, 15.0f0)
            end
            return

        elseif keyInputInfo.scancode == Int32(GLFW.KEY_Z)
            _ctrl_z = is_ctrl_down_ref[] || ((keyInputInfo.mods & Int32(0x0002)) != 0)
            if keyInputInfo.action == GLFW.PRESS && !_ctrl_z
                ch = _get_event_channel()
                ch !== nothing && put!(ch, MakieEvents.ZoomToFitEvent(0))
                return
            elseif keyInputInfo.action == GLFW.PRESS && _ctrl_z
                # Ctrl+Z: undo last action (lesion deletion, etc.)
                ch = _get_event_channel()
                ch !== nothing && put!(ch, MakieEvents.UndoEvent())
                return
            end
            scCode = "z"

        elseif keyInputInfo.scancode == Int32(GLFW.KEY_0) || keyInputInfo.scancode == Int32(GLFW.KEY_KP_0)
            if keyInputInfo.action == GLFW.PRESS && !is_ctrl_down_ref[] && !is_shift_down_ref[] && !is_alt_down_ref[]
                ch = _get_event_channel()
                ch !== nothing && put!(ch, MakieEvents.ZoomToFitEvent(0))
                return
            end
            scCode = "0"

        elseif keyInputInfo.scancode == Int32(GLFW.KEY_F)
            if keyInputInfo.action == GLFW.PRESS
                ch = _get_event_channel()
                if is_shift_down_ref[]
                    ch !== nothing && put!(ch, MakieEvents.ZoomToFitEvent(0))
                else
                    ch !== nothing && put!(ch, MakieEvents.ToggleFlickerEvent())
                end
            end
            scCode = "f"

        elseif keyInputInfo.scancode == Int32(GLFW.KEY_O)
            if keyInputInfo.action == GLFW.PRESS
                ch = _get_event_channel()
                ch !== nothing && put!(ch, MakieEvents.ToggleOverlayEvent())
            end
            scCode = "o"


        # S - Tap toggles sync scroll (on release if not scrolled); Hold + Scroll adjusts PET window max SUV
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_S)
            if keyInputInfo.action == GLFW.PRESS
                if !is_s_down_ref[]
                    s_scroll_used_ref[] = false
                end
                is_s_down_ref[] = true
            elseif keyInputInfo.action == GLFW.REPEAT
                is_s_down_ref[] = true
            elseif keyInputInfo.action == GLFW.RELEASE
                was_scroll_used = s_scroll_used_ref[]
                s_scroll_used_ref[] = false
                is_s_down_ref[] = false
                if !was_scroll_used
                    ch = _get_event_channel()
                    ch !== nothing && put!(ch, MakieEvents.ToggleSyncScrollEvent())
                end
            end
            return

        # C - Toggle compare mode (unmodified C) / Toggle MRI Comparison mode (Shift+C)
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_C)
            if keyInputInfo.action == GLFW.PRESS
                try
                    top = parentmodule(@__MODULE__)
                    if isdefined(top, :LesionMetadataWindow)
                        lmw_obs = getfield(top.LesionMetadataWindow, :_lmw_observables)
                        if is_shift_down_ref[] && haskey(lmw_obs, :obs_toggle_mri_compare)
                            obs = lmw_obs[:obs_toggle_mri_compare]
                            obs[] = obs[] + 1
                        elseif haskey(lmw_obs, :obs_set_compare_mode)
                            obs = lmw_obs[:obs_set_compare_mode]
                            obs[] = !obs[]
                        end
                    end
                catch e
                    @warn "[KEY_C] Compare mode toggle failed: $e"
                end
            end
            return

        # Y - Toggle MRI Multimodal mode: auto-routes to M2 if open, else main window
        # Shift+Y - Force MRI Multimodal on main window (Panels 1–4), regardless of M2
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_Y)
            if keyInputInfo.action == GLFW.PRESS
                try
                    if is_shift_down_ref[]
                        # Shift+Y: force main window
                        ch = _get_event_channel()
                        ch !== nothing && put!(ch, MakieEvents.ToggleMRIMultimodalEvent(true, :main))
                    else
                        # Y: auto-route — M2 if open, else main
                        ch = _get_event_channel()
                        ch !== nothing && put!(ch, MakieEvents.ToggleMRIMultimodalEvent(true, :auto))
                    end
                catch e
                    @warn "[KEY_Y] MRI mode toggle failed: $e"
                end
            end
            return

        # Scientific annotation keyboard shortcuts
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_A)
            if keyInputInfo.action == GLFW.PRESS && _is_lesion_review()
                ch = _get_event_channel()
                ch !== nothing && put!(ch, MakieEvents.AcceptLesionEvent())
            end
            return

        elseif keyInputInfo.scancode == Int32(GLFW.KEY_R)
            _ctrl_r = is_ctrl_down_ref[] || ((keyInputInfo.mods & Int32(0x0002)) != 0)
            if keyInputInfo.action == GLFW.PRESS
                if _ctrl_r
                    _trigger_open_prior_report()
                elseif _is_lesion_review()
                    ch = _get_event_channel()
                    if ch !== nothing
                        if is_shift_down_ref[]
                            put!(ch, MakieEvents.FlagRegistrationEvent())
                        else
                            put!(ch, MakieEvents.RejectLesionEvent())
                        end
                    end
                end
            end
            return

        elseif keyInputInfo.scancode == Int32(GLFW.KEY_F10)
            if keyInputInfo.action == GLFW.PRESS
                _trigger_open_prior_report()
            end
            return

        elseif keyInputInfo.scancode == Int32(GLFW.KEY_U)
            if keyInputInfo.action == GLFW.PRESS && _is_lesion_review()
                ch = _get_event_channel()
                ch !== nothing && put!(ch, MakieEvents.MarkUncertainEvent())
            end
            return

        # B - Toggle max anatomy overlay (Shift+B = Heat-GDT Edge: Both)
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_B)
            if keyInputInfo.action == GLFW.PRESS
                ch = _get_event_channel()
                if ch !== nothing
                    _shift_down = is_shift_down_ref[] || ((keyInputInfo.mods & Int32(0x0001)) != 0)
                    put!(ch, _shift_down ? MakieEvents.SwitchHeatGDTEdgeModeEvent(:combined) : MakieEvents.ToggleAnatomyEvent())
                end
            end
            return

        # H - Toggle crosshair overlay
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_H)
            if keyInputInfo.action == GLFW.PRESS
                ch = _get_event_channel()
                ch !== nothing && put!(ch, MakieEvents.ToggleCrosshairEvent())
            end
            return


        elseif keyInputInfo.scancode == Int32(GLFW.KEY_X)
            if keyInputInfo.action == GLFW.PRESS && _is_lesion_review()
                ch = _get_event_channel()
                ch !== nothing && put!(ch, MakieEvents.MarkResolvedEvent())
            end
            return
            
        # K - Toggle Lesion mask visibility
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_K)
            if keyInputInfo.action == GLFW.PRESS
                ch = _get_event_channel()
                ch !== nothing && put!(ch, MakieEvents.KeyboardToggleLayerEvent(1))
            end
            return
            
        # J - Toggle Marrow visibility
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_J)
            if keyInputInfo.action == GLFW.PRESS
                ch = _get_event_channel()
                ch !== nothing && put!(ch, MakieEvents.KeyboardToggleLayerEvent(3))
            end
            return
            
        # I - Toggle Surface visibility
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_I)
            if keyInputInfo.action == GLFW.PRESS
                ch = _get_event_channel()
                ch !== nothing && put!(ch, MakieEvents.KeyboardToggleLayerEvent(2))
            end
            return

        # N - New Lesion (same as "New" button in GUI)
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_N)
            if keyInputInfo.action == GLFW.PRESS
                ch = _get_event_channel()
                ch !== nothing && put!(ch, MakieEvents.NewLesionEvent())
            end
            return

        # P hold - Show only PET/SPECT (Shift+P = Heat-GDT Edge: PET Only)
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_P)
            ch = _get_event_channel()
            if ch !== nothing
                _shift_down = is_shift_down_ref[] || ((keyInputInfo.mods & Int32(0x0001)) != 0)
                if keyInputInfo.action == GLFW.PRESS
                    put!(ch, _shift_down ? MakieEvents.SwitchHeatGDTEdgeModeEvent(:pet_only) : MakieEvents.ShowOnlyPETEvent(true))
                elseif keyInputInfo.action == GLFW.RELEASE
                    put!(ch, MakieEvents.ShowOnlyPETEvent(false))
                end
            end
            return

        elseif keyInputInfo.scancode == Int32(GLFW.KEY_D)
            if keyInputInfo.action == GLFW.PRESS
                ch = _get_event_channel()
                ch !== nothing && put!(ch, MakieEvents.CenterLesionEvent())
            end
            return

        elseif keyInputInfo.scancode == Int32(GLFW.KEY_Q)
            ch = _get_event_channel()
            if ch !== nothing
                if keyInputInfo.action == GLFW.PRESS
                    put!(ch, MakieEvents.ToggleMaskVisibilityEvent(false))
                elseif keyInputInfo.action == GLFW.RELEASE
                    put!(ch, MakieEvents.ToggleMaskVisibilityEvent(true))
                end
            end
            return

        # T hold - Show only CT (Shift+T = Heat-GDT Edge: CT Only)
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_T)
            ch = _get_event_channel()
            if ch !== nothing
                _shift_down = is_shift_down_ref[] || ((keyInputInfo.mods & Int32(0x0001)) != 0)
                if keyInputInfo.action == GLFW.PRESS
                    put!(ch, _shift_down ? MakieEvents.SwitchHeatGDTEdgeModeEvent(:ct_only) : MakieEvents.ShowOnlyCTEvent(true))
                elseif keyInputInfo.action == GLFW.RELEASE
                    put!(ch, MakieEvents.ShowOnlyCTEvent(false))
                end
            end
            return

        # M - Toggle single vs multi-lesion mode (unmodified M) / Toggle measurement mode (Shift+M)
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_M)
            if keyInputInfo.action == GLFW.PRESS
                ch = _get_event_channel()
                if ch !== nothing
                    if is_shift_down_ref[]
                        put!(ch, MakieEvents.ToggleMeasurementModeEvent())
                    else
                        put!(ch, MakieEvents.ToggleSingleMultiLesionEvent())
                    end
                end
            end
            return

        # V - Toggle move lesion mode (moVe)
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_V)
            if keyInputInfo.action == GLFW.PRESS
                try
                    top = parentmodule(@__MODULE__)
                    if isdefined(top, :LesionMetadataWindow)
                        lmw_obs = getfield(top.LesionMetadataWindow, :_lmw_observables)
                        if haskey(lmw_obs, :obs_toggle_move_lesion)
                            obs = lmw_obs[:obs_toggle_move_lesion]
                            obs[] = obs[] + 1  # trigger toggle
                        end
                    end
                catch e
                    @warn "[KEY_V] Move lesion toggle failed: $e"
                end
            end
            return

        # L - Cycle measurement sub-mode: Sphere ↔ Line (Shift+L)
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_L)
            if keyInputInfo.action == GLFW.PRESS && is_shift_down_ref[]
                ch = _get_event_channel()
                ch !== nothing && put!(ch, MakieEvents.CycleMeasurementSubModeEvent())
            end
            return

        # Del - Toggle erase mode (in paint mode)
        # Ctrl+Del - Delete current lesion (with undo via Ctrl+Z)
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_DELETE)
            _ctrl_from_mods = (keyInputInfo.mods & Int32(0x0002)) != 0  # GLFW_MOD_CONTROL
            println("[KEY_DELETE] action=$(keyInputInfo.action) ctrl_ref=$(is_ctrl_down_ref[]) ctrl_mods=$(_ctrl_from_mods) mods=$(keyInputInfo.mods)"); flush(stdout)
            if keyInputInfo.action == GLFW.PRESS
                if is_ctrl_down_ref[] || _ctrl_from_mods
                    # Ctrl+Delete: delete current lesion
                    ch = _get_event_channel()
                    println("[KEY_CTRL_DELETE] channel=$(ch !== nothing ? "OK" : "NULL")"); flush(stdout)
                    if ch !== nothing
                        try
                            lid = _get_active_lesion_id()
                            println("[KEY_CTRL_DELETE] lid=$lid"); flush(stdout)
                            if lid > 0
                                put!(ch, MakieEvents.DeleteLesionEvent(lid))
                                println("[KEY_CTRL_DELETE] DeleteLesionEvent($lid) queued"); flush(stdout)
                            else
                                @warn "[KEY_CTRL_DELETE] No active lesion to delete"
                            end
                        catch e
                            @warn "[KEY_CTRL_DELETE] Delete lesion failed: $e"
                        end
                    end
                else
                    ch = _get_event_channel()
                    ch !== nothing && put!(ch, MakieEvents.EraseModeEvent())
                end
            end
            return

        # Ctrl+Backspace - Also delete current lesion (alternative shortcut)
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_BACKSPACE)
            _ctrl_from_mods_bs = (keyInputInfo.mods & Int32(0x0002)) != 0
            if keyInputInfo.action == GLFW.PRESS && (is_ctrl_down_ref[] || _ctrl_from_mods_bs)
                println("[KEY_CTRL_BACKSPACE] Triggered, looking up lesion..."); flush(stdout)
                ch = _get_event_channel()
                if ch !== nothing
                    try
                        lid = _get_active_lesion_id()
                        if lid > 0
                            put!(ch, MakieEvents.DeleteLesionEvent(lid))
                        else
                            @warn "[KEY_CTRL_BACKSPACE] No active lesion to delete"
                        end
                    catch e
                        @warn "[KEY_CTRL_BACKSPACE] Delete lesion failed: $e"
                    end
                end
            end
            return

        # O - Toggle interactive mapping mode (all right lesions vs single lesion)
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_O)
            if keyInputInfo.action == GLFW.PRESS
                ch = _get_event_channel()
                ch !== nothing && put!(ch, MakieEvents.ToggleMapModeEvent())
            end
            return

        elseif keyInputInfo.scancode == Int32(GLFW.KEY_KP_ADD) || keyInputInfo.scancode == Int32(GLFW.KEY_EQUAL)
            scCode = "+"

        elseif keyInputInfo.scancode == Int32(GLFW.KEY_KP_SUBTRACT) || keyInputInfo.scancode == Int32(GLFW.KEY_MINUS)
            scCode = "-"

        elseif keyInputInfo.scancode == Int32(GLFW.KEY_1)
            scCode = "1"

        elseif keyInputInfo.scancode == Int32(GLFW.KEY_2)
            scCode = "2"

        elseif keyInputInfo.scancode == Int32(GLFW.KEY_3)
            scCode = "3"
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_LEFT_BRACKET)
            scCode = "["
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_RIGHT_BRACKET)
            scCode = "]"

        # E - toggle edit/paint mode (same action as Paint button in GUI)
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_E)
            if keyInputInfo.action == GLFW.PRESS
                _clear_legacy_modifiers!(mainStates)
                ch = _get_event_channel()
                ch !== nothing && put!(ch, MakieEvents.EditModeEvent())
            end
            return

        # Esc - cancel edit mode (paint/erase/Heat-GDT/move), return to view (same as View button in GUI)
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_ESCAPE)
            if keyInputInfo.action == GLFW.PRESS
                _clear_legacy_modifiers!(mainStates)
                ch = _get_event_channel()
                ch !== nothing && put!(ch, MakieEvents.ViewModeEvent())
            end
            return

        # Up arrow - previous lesion (Ctrl+Up = previous unreviewed)
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_UP)
            if keyInputInfo.action in (GLFW.PRESS, GLFW.REPEAT)
                ch = _get_event_channel()
                ch !== nothing && put!(ch, MakieEvents.PrevLesionEvent())
            end
            return

        # Down arrow - next lesion (Ctrl+Down = next unreviewed)
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_DOWN)
            if keyInputInfo.action in (GLFW.PRESS, GLFW.REPEAT)
                ch = _get_event_channel()
                ch !== nothing && put!(ch, MakieEvents.NextLesionEvent())
            end
            return

        # Alt+Left - previous timepoint (same as << TP button)
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_LEFT)
            if keyInputInfo.action == GLFW.PRESS && is_alt_down_ref[]
                ch = _get_event_channel()
                ch !== nothing && put!(ch, MakieEvents.ChangeTimePointEvent(-1))
            end
            return

        # Alt+Right - next timepoint (same as TP >> button)
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_RIGHT)
            if keyInputInfo.action == GLFW.PRESS && is_alt_down_ref[]
                ch = _get_event_channel()
                ch !== nothing && put!(ch, MakieEvents.ChangeTimePointEvent(1))
            end
            return

        # Home - first TP (baseline)
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_HOME)
            if keyInputInfo.action == GLFW.PRESS
                ch = _get_event_channel()
                ch !== nothing && put!(ch, MakieEvents.SetTPFirstEvent())
            end
            return

        # End - last TP
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_END)
            if keyInputInfo.action == GLFW.PRESS
                ch = _get_event_channel()
                ch !== nothing && put!(ch, MakieEvents.SetTPLastEvent())
            end
            return

        # G - Toggle Heat-GDT segmentation mode (Shift+G = Cycle Heat-GDT Edge: Both -> CT -> PET)
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_G)
            if keyInputInfo.action == GLFW.PRESS
                ch = _get_event_channel()
                if ch !== nothing
                    _shift_down = is_shift_down_ref[] || ((keyInputInfo.mods & Int32(0x0001)) != 0)
                    put!(ch, _shift_down ? MakieEvents.CycleHeatGDTEdgeModeEvent() : MakieEvents.ToggleHeatGDTModeEvent())
                end
            end
            return
        # W - One-Shot Heat-GDT Wand Mode
        elseif keyInputInfo.scancode == Int32(GLFW.KEY_W)
            if keyInputInfo.action == GLFW.PRESS
                ch = _get_event_channel()
                ch !== nothing && put!(ch, MakieEvents.OneShotHeatGDTEvent())
            end
            return

        else
            scCode = "notImp"
        end
        mainState.fieldKeyboardStruct.isCtrlPressed = (act == 1) && scCode == "ctrl"
        mainState.fieldKeyboardStruct.isShiftPressed = (act == 1) && scCode == "shift"
        mainState.fieldKeyboardStruct.isAltPressed = (act == 1) && scCode == "alt"
        mainState.fieldKeyboardStruct.isSpacePressed = (act == 1) && scCode == "space"
        mainState.fieldKeyboardStruct.isTAbPressed = (act == 1) && scCode == "tab"
        mainState.fieldKeyboardStruct.isEnterPressed = (act == 1) && scCode == "enter"
        mainState.fieldKeyboardStruct.isF1Pressed = (act == 1) && scCode == "f1"
        mainState.fieldKeyboardStruct.isF2Pressed = (act == 1) && scCode == "f2"
        mainState.fieldKeyboardStruct.isF3Pressed = (act == 1) && scCode == "f3"
        mainState.fieldKeyboardStruct.isF4Pressed = (act == 1) && scCode == "f4"
        mainState.fieldKeyboardStruct.isF5Pressed = (act == 1) && scCode == "f5"
        mainState.fieldKeyboardStruct.isF6Pressed = (act == 1) && scCode == "f6"
        mainState.fieldKeyboardStruct.isF7Pressed = (act == 1) && scCode == "f7"
        mainState.fieldKeyboardStruct.isF8Pressed = (act == 1) && scCode == "f8"
        mainState.fieldKeyboardStruct.isF9Pressed = (act == 1) && scCode == "f9"
        mainState.fieldKeyboardStruct.isZPressed = (act == 1) && scCode == "z"
        mainState.fieldKeyboardStruct.isFPressed = (act == 1) && scCode == "f"
        mainState.fieldKeyboardStruct.isSPressed = (act == 1) && scCode == "s"
        mainState.fieldKeyboardStruct.isCPressed = (act == 1) && scCode == "c"
        mainState.fieldKeyboardStruct.isPlusPressed = scCode == (act == 1) && scCode == "+"
        mainState.fieldKeyboardStruct.isMinusPressed = (act == 1) && scCode == "-"
        mainState.fieldKeyboardStruct.isLeftBracketPressed = (act == 1) && scCode == "["
        mainState.fieldKeyboardStruct.isRightBracketPressed = (act == 1) && scCode == "]"

        # add specific flags for brackets but wait! 
        # I cannot just add fieldKeyboardStruct.isLeftBracketPressed unless it is declared. 
        # So I will just check scCode inside ReactToKeyboard instead of adding to KeyboardStruct! Wait, ReactToKeyboard processes KeyboardStruct. 
        push!(mainState.fieldKeyboardStruct.lastKeysPressed, scCode)
    end
    reactToKeyboard(mainState.fieldKeyboardStruct, mainState)
    # Prevent legacy release-latched flags (especially isCtrlPressed) from sticking true after chord dispatch
    _clear_legacy_modifiers!(mainStates)
end



"""
return true in case the combination of keys should invoke some action
"""
function shouldBeExecuted(keyInfo::KeyboardStruct, act::Int64)::Bool
    if (act > 0)# so we have press or relese

        if keyInfo.mostRecentScanCode in [Int32(GLFW.KEY_RIGHT_CONTROL), Int32(GLFW.KEY_LEFT_CONTROL), Int32(GLFW.KEY_LEFT_SHIFT), Int32(GLFW.KEY_RIGHT_SHIFT), Int32(GLFW.KEY_RIGHT_ALT), Int32(GLFW.KEY_LEFT_ALT), Int32(GLFW.KEY_SPACE),
            Int32(GLFW.KEY_TAB), Int32(GLFW.KEY_F4), Int32(GLFW.KEY_F5), Int32(GLFW.KEY_F6)]
            return act == 2
        elseif keyInfo.mostRecentScanCode in [Int32(GLFW.KEY_ENTER), Int32(GLFW.KEY_F1), Int32(GLFW.KEY_F2), Int32(GLFW.KEY_F3), Int32(GLFW.KEY_KP_ADD), Int32(GLFW.KEY_EQUAL),
            Int32(GLFW.KEY_KP_SUBTRACT), Int32(GLFW.KEY_MINUS), Int32(GLFW.KEY_Z), Int32(GLFW.KEY_F), Int32(GLFW.KEY_S), Int32(GLFW.KEY_C)]
            return act == 1
        else
            return false
        end
    end#if
    # if we got here we did not found anything intresting
    return false

end#shouldBeExecuted




"""
given number from keyboard input it return array With texture that holds the texture specification we are looking for
listOfTextSpecifications - list with all registered Texture specifications
numb - string that may represent number - if it does not function will return empty option
return Option - either Texture specification or empty Option
"""
function findTextureBasedOnNumb(listOfTextSpecifications::Vector{TextureSpec}, numb::Int32, dict::Dictionary{Int32,Int64})::Option
    if (haskey(dict, numb))
        return Option(listOfTextSpecifications[dict[numb]])
    end#if
    #if we are here it mean no such texture was found
    @info "no texture associated with this number" numb
    return Option()

end #findTextureBasedOnNumb


"""
Given string it parser it to given object on the basis of with and multiple dispatch futher actions will be done
it checks each character weather is numeric - gets substring of all numeric characters and parses it into integer
listOfTextSpecifications - list with all registered Texture specifications
return option of diffrent type depending on input
"""
function parseString(str::Vector{String}, stateObject::StateDataFields, keyInfo::KeyboardStruct)::Option{}
    joined = join(str)
    filtered = filter(x -> isnumeric(x), joined)
    # println("here you go filtered with numeric ", filtered)
    listOfTextSpecs = stateObject.mainForDisplayObjects.listOfTextSpecifications
    searchDict = stateObject.mainForDisplayObjects.numIndexes
    
    if (keyInfo.isCPressed)
        return Option(ToggleSyncScroll())
    end
    
    # for controlling window
    if (keyInfo.isF1Pressed)
        return Option(WindowControlStruct(letterCode="F1"))
    elseif (keyInfo.isF2Pressed)
        return Option(WindowControlStruct(letterCode="F2"))
    elseif (keyInfo.isF3Pressed)
        return Option(WindowControlStruct(letterCode="F3"))
    elseif (keyInfo.isF4Pressed)
        return Option(WindowControlStruct(letterCode="F4"))
    elseif (keyInfo.isF5Pressed)
        return Option(WindowControlStruct(letterCode="F5"))
    elseif (keyInfo.isF6Pressed)
        return Option(WindowControlStruct(letterCode="F6"))
    elseif (keyInfo.isF7Pressed)
        return Option(WindowControlStruct(letterCode="F7"))
    elseif (keyInfo.isF8Pressed)
        return Option(WindowControlStruct(letterCode="F8"))
    elseif (keyInfo.isF9Pressed)
        return Option(WindowControlStruct(letterCode="F9"))
        # for undoing actions
    elseif (keyInfo.isZPressed)
        return Option(true)
    elseif (keyInfo.isFPressed)
        return Option((true, false))
    elseif (keyInfo.isSPressed)
        return Option((false, true))
        # for control of stroke width
    elseif (keyInfo.isTAbPressed && keyInfo.isPlusPressed)
        return Option(AnnotationStruct(1))
    elseif (keyInfo.isTAbPressed && keyInfo.isMinusPressed)
        return Option(AnnotationStruct(-1))
    elseif (keyInfo.isLeftBracketPressed)
        return Option(AnnotationStruct(-1))
    elseif (keyInfo.isRightBracketPressed)
        return Option(AnnotationStruct(1))
    elseif (isempty(filtered))#nothing to be done
        return Option()
        # when we want to set new value for manual mask change
    elseif (keyInfo.isTAbPressed && !isempty(filtered))
        return Option(parse(Int64, filtered))
        #in case we want to change the dimension of plane for slicing data
    elseif (keyInfo.isSpacePressed && !isempty(filtered) && parse(Int64, filtered[length(filtered)]) < 4)
        return Option(setproperties(stateObject.onScrollData.dataToScrollDims, (dimensionToScroll = parse(Int64, filtered[length(filtered)]))))
        # in case we want to display diffrence of two masks
    elseif (occursin("m", joined))

        mapped = map(splitted -> filter(x -> isnumeric(x), splitted), split(joined, "m")) |>
                 (filtered) -> filter(it -> it != "", filtered) |>
                               (filtered) -> map(it -> parse(Int32, it), filtered)
        if (length(mapped) == 2)
            textSpectOptions = map(it -> findTextureBasedOnNumb(listOfTextSpecs, it, searchDict), mapped)
            return Option((textSpectOptions[1], textSpectOptions[2]))

        end#if
        return Option()
        # in case we want to undo last action
    end#if
    #in case we have single number
    return findTextureBasedOnNumb(listOfTextSpecs, parse(Int32, filtered[length(filtered)]), searchDict)
end#strToNumber


end #..ReactOnMouseClickAndDrag
