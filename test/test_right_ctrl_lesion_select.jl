using Test
using GLFW
using Observables
using JSON
using GLMakie
using ColorTypes

using MedEye3d
using MedEye3d.ForDisplayStructs
using MedEye3d.DataStructs
using MedEye3d.MakieEvents
using MedEye3d.SegmentationDisplay
using MedEye3d.LesionMetadataWindow

const RK = MedEye3d.ReactOnKeyboard
const RMCD = MedEye3d.ReactOnMouseClickAndDrag
const MEH = SegmentationDisplay.MakieEventHandlers

@testset "Right-Ctrl + Left-Click Lesion Selection & Metadata Jump" begin
    @testset "1. Right-Ctrl vs Left-Ctrl Modifier Tracking" begin
        old_ctrl = RK.is_ctrl_down_ref[]
        old_lctrl = is_left_ctrl_down_ref[]
        old_rctrl = is_right_ctrl_down_ref[]

        try
            RK._reset_all_modifier_refs!()
            @test !RK.is_ctrl_down_ref[]
            @test !is_left_ctrl_down_ref[]
            @test !is_right_ctrl_down_ref[]

            dummy_state = StateDataFields()
            states = [dummy_state]

            # Press Right Ctrl -> only is_right_ctrl_down_ref becomes true
            RK.reactToKeyInput(KeyInputFields(scancode=Int32(GLFW.KEY_RIGHT_CONTROL), action=GLFW.PRESS, mods=Int32(0)), states)
            @test is_right_ctrl_down_ref[] == true
            @test !is_left_ctrl_down_ref[]
            @test RK.is_ctrl_down_ref[] == true

            # Release Right Ctrl -> resets
            RK.reactToKeyInput(KeyInputFields(scancode=Int32(GLFW.KEY_RIGHT_CONTROL), action=GLFW.RELEASE, mods=Int32(0)), states)
            @test !is_right_ctrl_down_ref[]
            @test !is_left_ctrl_down_ref[]
            @test !RK.is_ctrl_down_ref[]

            # Press Left Ctrl -> Right Ctrl remains false
            RK.reactToKeyInput(KeyInputFields(scancode=Int32(GLFW.KEY_LEFT_CONTROL), action=GLFW.PRESS, mods=Int32(0)), states)
            @test is_left_ctrl_down_ref[] == true
            @test !is_right_ctrl_down_ref[]

            RK._reset_all_modifier_refs!()
            @test !is_left_ctrl_down_ref[]
            @test !is_right_ctrl_down_ref[]
        finally
            RK.is_ctrl_down_ref[] = old_ctrl
            is_left_ctrl_down_ref[] = old_lctrl
            is_right_ctrl_down_ref[] = old_rctrl
        end
    end

    @testset "2. Viewer Right-Ctrl Click Selects Lesion Even During Edit/HeatGDT/Meas & Syncs LMW" begin
        old_lid = MEH.current_active_lesion_id[]
        old_tp = MEH.current_tp_index[]
        old_cmp = MEH.compare_mode[]
        old_meas = MEH.measurements_mode[]
        old_heat = RMCD._heatgdt_mode_active[]
        old_ln = MEH.lymph_node_validation_mode[]

        # Open headless-safe Metadata window on temp JSON with lesions 1 and 2
        tmp_json = tempname() * ".json"
        write(tmp_json, JSON.json(Dict(
            "1" => Dict("LesionType" => "Lymph Node Meta", "BaseAnatomy" => "obturator"),
            "2" => Dict("LesionType" => "Bone Meta", "BaseAnatomy" => "rib_left_5"),
        )))

        try
            active_les = Observable("1: obturator")
            les_ids = Observable(["1: obturator", "2: rib_left_5"])
            LesionMetadataWindow.create_metadata_window(active_les, les_ids, nothing; save_path = tmp_json)
            sleep(0.4)

            nx, ny, nz = 20, 20, 10
            mask = zeros(Int16, nx, ny, nz)
            mask[4:6, 4:6, 5] .= Int16(1)
            mask[13:17, 13:17, 5] .= Int16(2)
            mask_snapshot = copy(mask)

            ct = zeros(Float32, nx, ny, nz)
            pet = zeros(Float32, nx, ny, nz)

            # Quad top-left panel (Panel 1): NDC x in [-1, 0], y in [0, 1] -> screen (0..100, 0..100) for 200x200 window
            tl_verts = Float32[
                -1.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0,
                 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0,
                 0.0f0, 1.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0,
                -1.0f0, 1.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0,
            ]
            other_verts = Float32[
                 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0,
                 1.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0,
                 1.0f0, 1.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0,
                 0.0f0, 1.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0,
            ]

            function _mk_panel(verts, mask_arr)
                ts_ct = TextureSpec{Float32}(name="CT", isMainImage=true, minAndMaxValue=Float32[-160, 240])
                ts_mask = TextureSpec{Int16}(name="Mask", isMainImage=false, isMultiDiscreteMask=true, isIntegerTexture=true, minAndMaxValue=Int16[1, 10000])
                calc = CalcDimsStruct(
                    windowWidth = 200, windowHeight = 200,
                    imageTextureWidth = nx, imageTextureHeight = ny,
                    mainImageQuadVert = verts, mainQuadVertSize = 32 * sizeof(Float32),
                    zoom = 1.0f0, panX = 0.0f0, panY = 0.0f0,
                )
                scr = FullScrollableDat(
                    dimensionToScroll = 3,
                    slicesNumber = Int32(nz),
                    currentTpIndex = 0,
                    dataToScroll = [
                        ThreeDimRawDat{Float32}(type=Float32, name="CT", dat=ct),
                        ThreeDimRawDat{Int16}(type=Int16, name="Mask", dat=mask_arr),
                    ],
                )
                disp = forDisplayObjects(listOfTextSpecifications = TextureSpec[ts_ct, ts_mask])
                return StateDataFields(
                    calcDimsStruct = calc,
                    onScrollData = scr,
                    mainForDisplayObjects = disp,
                    currentDisplayedSlice = 5,
                    valueForMasToSet = valueForMasToSetStruct(value = 1, is_painting_active = true),
                )
            end

            states = [_mk_panel(tl_verts, mask), _mk_panel(other_verts, mask), _mk_panel(other_verts, mask), _mk_panel(other_verts, mask)]

            MEH.current_active_lesion_id[] = 1
            MEH.current_tp_index[] = 0
            MEH.compare_mode[] = false
            MEH.lymph_node_validation_mode[] = false
            MEH.measurements_mode[] = true
            RMCD._heatgdt_mode_active[] = true

            # Click on lesion 2 centered at voxel (15, 15):
            # Panel 1 is (0..100, 0..100) with Y-up in NDC: uvX = 15/20 = 0.75 => x = 75, uvY = 15/20 = 0.75 => vkY = 0.75 => y = 25
            ev_hit = RightCtrlSelectLesionEvent(75, 25, 200, 200, 1)
            ok = SegmentationDisplay.on_next!(states, ev_hit)
            @test ok == true
            @test MEH.current_active_lesion_id[] == 2
            @test mask == mask_snapshot  # Paint/HeatGDT did NOT mutate mask!

            fw = LesionMetadataWindow._lmw_observables
            @test LesionMetadataWindow.parse_lesion_id(fw[:active_lesion_id][]) == 2
            @test fw[:menu_base_anat].selection[] == "rib_left_5"

            # Dynamic fallback: Right-Ctrl click on lesion 3 added directly into mask but not yet in lesion_ids[]
            mask[8:10, 8:10, 5] .= Int16(3)
            # Voxel (9, 9): uvX = 0.45 => x = 45, uvY = 0.45 => vkY = 0.45 => y = 55
            ev_new = RightCtrlSelectLesionEvent(45, 55, 200, 200, 1)
            @test SegmentationDisplay.on_next!(states, ev_new) == true
            @test MEH.current_active_lesion_id[] == 3
            @test LesionMetadataWindow.parse_lesion_id(fw[:active_lesion_id][]) == 3

            # Background click returns false and preserves active lesion 3
            ev_bg = RightCtrlSelectLesionEvent(5, 95, 200, 200, 1)
            @test SegmentationDisplay.on_next!(states, ev_bg) == false
            @test MEH.current_active_lesion_id[] == 3
        finally
            MEH.current_active_lesion_id[] = old_lid
            MEH.current_tp_index[] = old_tp
            MEH.compare_mode[] = old_cmp
            MEH.measurements_mode[] = old_meas
            RMCD._heatgdt_mode_active[] = old_heat
            MEH.lymph_node_validation_mode[] = old_ln
            rm(tmp_json; force=true)
        end
    end
end
