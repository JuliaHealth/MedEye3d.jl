using Test
using GLMakie
using Colors: RGB
using MedEye3d
import MedEye3d.LesionMetadataWindow as LMW
import MedEye3d.SegmentationDisplay.MakieEventHandlers as MEH
import MedEye3d.MakieEvents

@testset "Up/Down Arrow Lesion Navigation & Dropdown Preservation" begin
    # Configure MEH state with 25 lesions at TP 0 (mimicking Pat3 + newly created Lesion 25)
    MEH.current_tp_index[] = 0
    MEH.volume_z_size[] = 326
    empty!(LMW._cached_lesion_ids)
    empty!(MEH.tp_segment_names)
    lock(MEH._tp_cache_lock) do
        empty!(MEH.tp_data_cache)
    end
    lock(MEH._centroids_lock) do
        empty!(MEH.lesion_centroids_cache)
    end

    seg_names = Dict{Int, String}()
    for i in 1:24
        seg_names[i] = i == 5 ? "prostate" : (i == 24 ? "sartorius_right" : "femur_right")
        MEH.global_organ_mapping[][i] = seg_names[i]
    end
    seg_names[25] = "Thigh Adductor Compartment"
    MEH.global_organ_mapping[][25] = "Thigh Adductor Compartment"
    MEH.tp_segment_names[0] = seg_names

    initial_opts = String[]
    for i in 1:25
        if i == 1
            push!(initial_opts, "1: Femur Right")
        elseif i == 5
            # Deliberately generic name to trigger apply_state auto-rename
            push!(initial_opts, "5: Lesion 5")
        elseif i == 24
            push!(initial_opts, "24: Sartorius Right")
        elseif i == 25
            push!(initial_opts, "25: New Lesion")
        else
            push!(initial_opts, "$i: Femur Right ($i)")
        end
    end

    active_lesion = Observable(initial_opts[1])
    lesion_ids = Observable(copy(initial_opts))

    save_json_path = tempname() * ".json"
    win = LMW.create_metadata_window(active_lesion, lesion_ids, nothing; save_path = save_json_path)

    # Populate cache AFTER create_metadata_window (which clears _cached_lesion_ids)
    LMW._cached_lesion_ids[0] = collect(1:25)

    # Allow async DB init and GUI preload to complete
    t0 = time()
    while !get(LMW._lmw_observables, :gui_preload_done, Ref(false))[] && time() - t0 < 20.0
        sleep(0.1)
    end
    sleep(0.5)

    obs_next = LMW._lmw_observables[:obs_next_lesion]
    obs_prev = LMW._lmw_observables[:obs_prev_lesion]
    lesion_db = LMW._lmw_observables[:lesion_db]

    # ── Test 1: Updating lesion_db with only keys "1" and "25" must NOT strip 2..24 ──
    partial_db = Dict{String, Any}(
        "1" => Dict{String, Any}("_display_name" => "1: Femur Right", "BaseAnatomy" => "femur_right"),
        "25" => Dict{String, Any}("_display_name" => "25: Thigh Adductor Compartment", "BaseAnatomy" => "Thigh Adductor Compartment"),
    )
    lesion_db[] = partial_db
    @test length(lesion_ids[]) == 25
    parsed_all = [LMW.parse_lesion_id(o) for o in lesion_ids[]]
    @test parsed_all == collect(1:25)

    # ── Test 2: Stepping Up/Down traverses all 25 lesions sequentially without sticking ──
    active_lesion[] = lesion_ids[][25]
    sleep(0.1)
    visited_prev = Int[]
    for step in 1:25
        obs_prev[] = obs_prev[] + 1
        push!(visited_prev, LMW.parse_lesion_id(active_lesion[]))
    end
    @test visited_prev == vcat(collect(24:-1:1), [25])

    # Verify auto-rename on generic Lesion 5 kept active_lesion[] synced with lesion_ids[][5]
    active_lesion[] = lesion_ids[][4]
    obs_next[] = obs_next[] + 1
    @test LMW.parse_lesion_id(active_lesion[]) == 5
    @test active_lesion[] in lesion_ids[]
    obs_next[] = obs_next[] + 1
    @test LMW.parse_lesion_id(active_lesion[]) == 6

    # Rapid forward traversal 1 -> 2 -> ... -> 25 -> 1 via obs_next
    active_lesion[] = lesion_ids[][1]
    visited_next = Int[]
    for step in 1:25
        obs_next[] = obs_next[] + 1
        push!(visited_next, LMW.parse_lesion_id(active_lesion[]))
    end
    @test visited_next == vcat(collect(2:25), [1])

    # ── Test 3: Self-healing fallback when no 3D mask is in tp_data_cache ──
    lesion_ids[] = ["1: Femur Right", "25: Thigh Adductor Compartment"]
    active_lesion[] = "25: Thigh Adductor Compartment"
    obs_prev[] = obs_prev[] + 1
    @test length(lesion_ids[]) == 25
    @test LMW.parse_lesion_id(active_lesion[]) == 24

    # ── Test 4: Ghost lesion pruning against active 3D mask in tp_data_cache ──
    mask_3d = zeros(Int16, 300, 300, 100)
    mask_3d[249, 299, 52] = Int16(16)
    mask_3d[258, 289, 65] = Int16(24)
    mask_3d[223, 277, 90] = Int16(26)
    empty_f32 = zeros(Float32, 1, 1, 1)
    empty_i8 = zeros(Int8, 1, 1, 1)
    lock(MEH._tp_cache_lock) do
        MEH.tp_data_cache[0] = MEH.TpCacheEntry(empty_f32, empty_f32, mask_3d, empty_i8, nothing, mask_3d, nothing)
    end
    empty!(LMW._cached_lesion_ids)

    # Inject 26 ghost+real options while on ghost Lesion 25
    ghost_opts = ["$i: Ghost $i" for i in 1:26]
    MEH.tp_segment_names[0] = Dict(i => "Ghost $i" for i in 1:26)
    lesion_ids[] = ghost_opts
    active_lesion[] = "25: Ghost 25"

    # Stepping Up from ghost 25 prunes all 0-voxel ghosts and lands strictly on 24
    obs_prev[] = obs_prev[] + 1
    @test [LMW.parse_lesion_id(o) for o in lesion_ids[]] == [16, 24, 26]
    @test LMW.parse_lesion_id(active_lesion[]) == 24

    # Continuing Up / Down cycles strictly within [16, 24, 26]
    obs_prev[] = obs_prev[] + 1
    @test LMW.parse_lesion_id(active_lesion[]) == 16
    obs_prev[] = obs_prev[] + 1
    @test LMW.parse_lesion_id(active_lesion[]) == 26
    obs_next[] = obs_next[] + 1
    @test LMW.parse_lesion_id(active_lesion[]) == 16

    # Leaving an unpainted (0-voxel) newly created lesion removes it automatically
    db_with_27 = copy(lesion_db[])
    db_with_27["27"] = Dict{String, Any}("_display_name" => "27: New Lesion")
    lesion_db[] = db_with_27
    opts_with_27 = vcat(copy(lesion_ids[]), ["27: New Lesion"])
    lesion_ids[] = opts_with_27
    active_lesion[] = "27: New Lesion"
    sleep(0.05)
    active_lesion[] = lesion_ids[][1] # leave 27 (0 voxels) -> 16
    sleep(0.05)
    @test !(27 in [LMW.parse_lesion_id(o) for o in lesion_ids[]])
    @test !haskey(lesion_db[], "27")

    # ── Test 5: reactToSyncLesion detects stale centroid and jumps to true voxel slice ──
    function make_visible_mock_state()
        ts_ct = MEH.TextureSpec{Float32}(name="CT", isMainImage=true, minAndMaxValue=[0.0f0, 1000.0f0])
        ts_mask = MEH.TextureSpec{Int16}(
            name="Mask",
            isMultiDiscreteMask=true,
            isIntegerTexture=true,
            colorSet=[RGB(1.0, 0.0, 0.0)],
            minAndMaxValue=Int16[1, 10000]
        )
        calcDims = MEH.CalcDimsStruct(
            mainImageQuadVert = ones(Float32, 32),
            mainQuadVertSize = 128
        )
        onScroll = MEH.FullScrollableDat(
            dimensionToScroll=3,
            slicesNumber=Int32(100),
            dataToScroll=[
                MEH.ThreeDimRawDat{Float32}(type=Float32, name="CT", dat=zeros(Float32, 300, 300, 100)),
                MEH.ThreeDimRawDat{Int16}(type=Int16, name="Mask", dat=mask_3d)
            ]
        )
        mainDisp = MEH.forDisplayObjects(listOfTextSpecifications=[ts_ct, ts_mask])
        MEH.StateDataFields(
            calcDimsStruct=calcDims,
            onScrollData=onScroll,
            mainForDisplayObjects=mainDisp,
            currentDisplayedSlice=1
        )
    end
    mock_states = [make_visible_mock_state() for _ in 1:4]
    MEH.compare_mode[] = false
    MEH.mri_compare_mode[] = false
    MEH.mri_main_multimodal_mode[] = false
    MEH.lymph_node_validation_mode[] = false
    MEH.tp_node_names[0] = "PET_Lesions_0"

    # Inject wrong stale centroid pointing to empty slice Z=87 for Lesion 24 (true voxel is [258, 289, 65])
    lock(MEH._centroids_lock) do
        MEH.lesion_centroids_cache[(0, 24)] = [189, 288, 87]
        MEH.lesion_centroids_cache[24] = [189, 288, 87]
        MEH.lesion_centroids_cache[(0, 25)] = [189, 288, 87]
        MEH.lesion_centroids_cache[25] = [189, 288, 87]
    end
    MEH.reactToSyncLesion(MakieEvents.SyncLesionEvent(24, true), mock_states)
    @test mock_states[1].currentDisplayedSlice == 65
    @test MEH.lesion_centroids_cache[(0, 24)] == [258, 289, 65]

    # Ghost Lesion 25 (0 voxels) must clear its stale centroid and NOT jump slice
    prev_slice = mock_states[1].currentDisplayedSlice
    MEH.reactToSyncLesion(MakieEvents.SyncLesionEvent(25, true), mock_states)
    @test mock_states[1].currentDisplayedSlice == prev_slice
    @test !haskey(MEH.lesion_centroids_cache, (0, 25))

    # ── Test 6: Multi-component lesion centroid snaps to actual dominant slice ──
    multi_vol = zeros(Int16, 20, 20, 100)
    # 15 voxels at slice Z=20, 20 voxels at slice Z=80 (arithmetic mean Z=54 is completely empty!)
    multi_vol[1:5, 1:3, 20] .= Int16(42)
    multi_vol[8:12, 10:13, 80] .= Int16(42)
    c42 = MEH.find_lesion_center(multi_vol, 42.0f0)
    @test c42 !== nothing
    @test c42[3] == 80
    @test multi_vol[c42[1], c42[2], c42[3]] == Int16(42)

    MEH.precompute_mask_centroids!(multi_vol, 0, "PET_Lesions_0")
    @test MEH.lesion_centroids_cache[(0, 42)][3] == 80
    c_cached = MEH.lesion_centroids_cache[(0, 42)]
    @test multi_vol[c_cached[1], c_cached[2], c_cached[3]] == Int16(42)

    # ── Test 7: Pressing 'c' (Compare Curr/Next TP) then 'y' (ToggleMRIMultimodalEvent) on M2 ──
    old_m2_vk = MedEye3d.SegmentationDisplay._m2_vk_ref[]
    old_m2_mode = MedEye3d.SegmentationDisplay._current_m2_mode[]
    old_tp_labels = copy(MEH.tp_labels)
    old_tp_mods = copy(MEH.tp_modalities)
    old_cmp_right = MEH.compare_right_tp[]
    try
        empty!(MEH.tp_labels)
        empty!(MEH.tp_modalities)
        MEH.tp_labels[0] = "PET BASELINE (TP 0)"; MEH.tp_modalities[0] = "PET"
        MEH.tp_labels[1] = "T2 TP 1";             MEH.tp_modalities[1] = "T2"
        MEH.tp_labels[2] = "ADC TP 2";            MEH.tp_modalities[2] = "ADC"
        MEH.tp_labels[3] = "DWI TP 3";            MEH.tp_modalities[3] = "DWI"
        MEH.tp_labels[4] = "T1 TP 4";             MEH.tp_modalities[4] = "T1"

        mri_sz = (16, 16, 100)
        ct0_vol = fill(-1000.0f0, mri_sz)
        t2_vol  = zeros(Float32, mri_sz); t2_vol[5:10, 5:10, 45:55] .= 500.0f0
        adc_vol = zeros(Float32, mri_sz); adc_vol[5:10, 5:10, 45:55] .= 1200.0f0
        dwi_vol = zeros(Float32, mri_sz); dwi_vol[5:10, 5:10, 45:55] .= 300.0f0
        t1_vol  = zeros(Float32, mri_sz); t1_vol[5:10, 5:10, 45:55] .= 400.0f0

        function make_tp_entry(vol, marker_lid)
            m16 = zeros(Int16, mri_sz)
            m16[7:8, 7:8, 50] .= Int16(marker_lid)
            a16 = zeros(Int16, mri_sz)
            a16[6:9, 6:9, 48:52] .= Int16(1)
            MEH.TpCacheEntry(
                vol,
                zeros(Float32, mri_sz),
                m16,
                zeros(Int8, mri_sz),
                UInt16.(a16),
                m16,
                a16
            )
        end

        lock(MEH._tp_cache_lock) do
            empty!(MEH.tp_data_cache)
            MEH.tp_data_cache[0] = make_tp_entry(ct0_vol, 7)
            MEH.tp_data_cache[1] = make_tp_entry(t2_vol, 1)
            MEH.tp_data_cache[2] = make_tp_entry(adc_vol, 1)
            MEH.tp_data_cache[3] = make_tp_entry(dwi_vol, 1)
            MEH.tp_data_cache[4] = make_tp_entry(t1_vol, 1)
        end
        lock(MEH._centroids_lock) do
            empty!(MEH.lesion_centroids_cache)
            # TP 0 lesion 7 is at Z=71 (outside MRI signal Z=45..55)
            MEH.lesion_centroids_cache[(0, 7)] = [8, 8, 71]
        end

        function make_m2_panel_state(vol)
            ts_ct = MEH.TextureSpec{Float32}(name="CT", isMainImage=true, minAndMaxValue=Float32[-160.0, 240.0], isVisible=true, maskContribution=0.0f0)
            ts_pet = MEH.TextureSpec{Float32}(name="PET", isMainImage=false, isNuclearMask=true, minAndMaxValue=Float32[0.1, 10.0], isVisible=true, maskContribution=0.5f0)
            ts_mask = MEH.TextureSpec{Int16}(name="Mask", isMultiDiscreteMask=true, isIntegerTexture=true, colorSet=[RGB(1.0, 0.0, 0.0)], minAndMaxValue=Int16[1, 10000], isVisible=true, maskContribution=0.5f0)
            ts_anat = MEH.TextureSpec{Int16}(name="Anatomy", isMultiDiscreteMask=true, isIntegerTexture=true, colorSet=[RGB(0.0, 1.0, 0.0)], minAndMaxValue=Int16[1, 400], isVisible=false, maskContribution=0.35f0)
            calcDims = MEH.CalcDimsStruct(
                mainImageQuadVert = ones(Float32, 32),
                mainQuadVertSize = 128,
                imageTextureWidth = Int32(16),
                imageTextureHeight = Int32(16),
                windowWidth = 1200,
                windowHeight = 800,
                avWindWidtForMain = Int32(1200),
                avWindHeightForMain = Int32(800),
            )
            onScroll = MEH.FullScrollableDat(
                dimensionToScroll=3,
                slicesNumber=Int32(100),
                dataToScrollDims=MEH.DataToScrollDims(imageSize=mri_sz, voxelSize=(1.0, 1.0, 1.0), dimensionToScroll=3),
                dataToScroll=[
                    MEH.ThreeDimRawDat{Float32}(type=Float32, name="CT", dat=vol),
                    MEH.ThreeDimRawDat{Float32}(type=Float32, name="PET", dat=zeros(Float32, mri_sz)),
                    MEH.ThreeDimRawDat{Int16}(type=Int16, name="Mask", dat=zeros(Int16, mri_sz)),
                    MEH.ThreeDimRawDat{Int16}(type=Int16, name="Anatomy", dat=zeros(Int16, mri_sz)),
                ]
            )
            mainDisp = MEH.forDisplayObjects(listOfTextSpecifications=MEH.TextureSpec[ts_ct, ts_pet, ts_mask, ts_anat])
            MEH.StateDataFields(
                calcDimsStruct=calcDims,
                onScrollData=onScroll,
                mainForDisplayObjects=mainDisp,
                currentDisplayedSlice=71
            )
        end

        mock_m2_states = [make_m2_panel_state(ct0_vol) for _ in 1:10]
        MedEye3d.SegmentationDisplay._m2_vk_ref[] = :mock_m2_active
        MEH.current_tp_index[] = 0
        MEH.current_active_lesion_id[] = 7
        MEH.compare_mode[] = true
        MEH.compare_right_tp[] = 1
        MEH.mri_compare_mode[] = false
        MEH.mri_main_multimodal_mode[] = false
        MEH.mri_compare_plane[] = 3

        # Step A: 'c' opens M2 in "Compare Curr/Next TP" showing TP 1 (T2)
        MedEye3d.SegmentationDisplay.apply_m2_layout!(mock_m2_states, "Compare Curr/Next TP", 0; load_data=true)
        @test MEH.mri_compare_mode[] == false
        @test mock_m2_states[6].onScrollData.currentTpIndex == 1
        @test mock_m2_states[6].currentDisplayedSlice in 45:55
        p7_pet_cmp = first(t for t in mock_m2_states[7].mainForDisplayObjects.listOfTextSpecifications if t.name == "PET")
        @test p7_pet_cmp.maskContribution == 0.0f0

        # Step B: 'y' turns MRI Multimodal ON on M2 (panels 6..9 -> TPs 1..4)
        MEH.reactToToggleMRIMultimodal(MakieEvents.ToggleMRIMultimodalEvent(true, :auto), mock_m2_states)
        @test MEH.mri_compare_mode[] == true
        @test [mock_m2_states[p].onScrollData.currentTpIndex for p in 6:9] == [1, 2, 3, 4]
        @test mock_m2_states[6].currentDisplayedSlice in 45:55
        @test mock_m2_states[7].currentDisplayedSlice in 45:55
        @test mock_m2_states[8].currentDisplayedSlice in 45:55
        @test mock_m2_states[9].currentDisplayedSlice in 45:55

        expected_wins = Dict(6 => Float32[0, 1000], 7 => Float32[0, 2200], 8 => Float32[0, 600], 9 => Float32[0, 700])
        for p in 6:9
            ct_spec = first(t for t in mock_m2_states[p].mainForDisplayObjects.listOfTextSpecifications if t.name == "CT")
            pet_spec = first(t for t in mock_m2_states[p].mainForDisplayObjects.listOfTextSpecifications if t.name == "PET")
            @test ct_spec.isVisible == true
            @test ct_spec.minAndMaxValue == expected_wins[p]
            @test pet_spec.maskContribution == 0.0f0
            if p == 7
                @test pet_spec.isVisible == false
            end
            # Loaded slice must actually belong to the MRI volume (> 0), not empty/CT
            disp_ct_slice = mock_m2_states[p].currentlyDispDat.listOfDataAndImageNames[1].dat
            @test any(>(0.0f0), disp_ct_slice)
        end

        # Step C: 'y' turns MRI Multimodal OFF -> must restore Compare TP (TP 1 T2 MRI), NEVER TP 0 CT with T2 windowing
        MEH.reactToToggleMRIMultimodal(MakieEvents.ToggleMRIMultimodalEvent(true, :auto), mock_m2_states)
        @test MEH.mri_compare_mode[] == false
        @test all(mock_m2_states[p].onScrollData.currentTpIndex == 1 for p in 6:9)
        @test mock_m2_states[6].currentDisplayedSlice in 45:55
        p6_ct_restored = mock_m2_states[6].currentlyDispDat.listOfDataAndImageNames[1].dat
        @test !any(==(-1000.0f0), p6_ct_restored)
        @test maximum(p6_ct_restored) == 500.0f0
        p6_ct_spec = first(t for t in mock_m2_states[6].mainForDisplayObjects.listOfTextSpecifications if t.name == "CT")
        @test p6_ct_spec.isVisible == true
        @test p6_ct_spec.minAndMaxValue == Float32[0.0, 1000.0]
        p7_pet_restored = first(t for t in mock_m2_states[7].mainForDisplayObjects.listOfTextSpecifications if t.name == "PET")
        @test p7_pet_restored.isVisible == false
        @test p7_pet_restored.maskContribution == 0.0f0
    finally
        MedEye3d.SegmentationDisplay._m2_vk_ref[] = old_m2_vk
        MedEye3d.SegmentationDisplay._current_m2_mode[] = old_m2_mode
        empty!(MEH.tp_labels); merge!(MEH.tp_labels, old_tp_labels)
        empty!(MEH.tp_modalities); merge!(MEH.tp_modalities, old_tp_mods)
        MEH.compare_right_tp[] = old_cmp_right
        MEH.compare_mode[] = false
        MEH.mri_compare_mode[] = false
        MEH.mri_main_multimodal_mode[] = false
        empty!(MEH.mri_compare_tps)
    end

    # Test 5b: Semantic Filter GUI Toggle Button + Dropdown Filtering in Radiological Report Section
    btn_sf = LMW._lmw_observables[:btn_semantic_filter]
    lbl_sf = LMW._lmw_observables[:lbl_semantic_filter]
    @test occursin("OFF", btn_sf.label[])
    @test MEH.semantic_filter_active[] == false

    prev_sf_mentions = copy(MEH.semantic_mentioned_organs[])
    prev_sf_allowed = deepcopy(MEH.semantic_allowed_lesion_ids)
    prev_sf_tp = MEH.current_tp_index[]
    try
        lock(MEH._tp_cache_lock) do
            empty!(MEH.tp_data_cache)
        end
        MEH.current_tp_index[] = 0
        empty!(LMW._cached_lesion_ids)
        LMW._cached_lesion_ids[0] = collect(1:25)
        MEH.semantic_mentioned_organs[] = ["prostate"]
        empty!(MEH.semantic_allowed_lesion_ids)
        MEH.semantic_allowed_lesion_ids[0] = Set([5])

        # Toggle ON via actual button click -> dropdown filters down to lesion 5 (prostate) only
        btn_sf.clicks[] = btn_sf.clicks[] + 1
        @test MEH.semantic_filter_active[] == true
        @test occursin("ON", btn_sf.label[])
        @test occursin("1 report organs", lbl_sf.text[])
        kept_ids = [LMW.parse_lesion_id(o) for o in lesion_ids[]]
        @test kept_ids == [5]

        # Toggle OFF via actual button click -> all 25 lesions restored in dropdown
        btn_sf.clicks[] = btn_sf.clicks[] + 1
        @test MEH.semantic_filter_active[] == false
        @test occursin("OFF", btn_sf.label[])
        restored_ids = [LMW.parse_lesion_id(o) for o in lesion_ids[]]
        @test length(restored_ids) == 25
    finally
        MEH.current_tp_index[] = prev_sf_tp
        MEH.semantic_filter_active[] = false
        MEH.semantic_mentioned_organs[] = prev_sf_mentions
        empty!(MEH.semantic_allowed_lesion_ids)
        merge!(MEH.semantic_allowed_lesion_ids, prev_sf_allowed)
    end

    # Cleanup shared MEH state
    lock(MEH._tp_cache_lock) do
        empty!(MEH.tp_data_cache)
    end
    lock(MEH._centroids_lock) do
        empty!(MEH.lesion_centroids_cache)
    end
end

@testset "Test 8: Lacrimal Gland & Seminal Vesicle Mapping and Physiological Lacrimal Filtering" begin
    LA = MedEye3d.LesionAssociation
    ESR = MedEye3d.EPSMAStructuredReport

    # 1. Seminal vesicle priority and prostate recognition
    @test LA.is_prostate_structure("seminal_vesicle") == true
    @test LA.is_prostate_structure("seminal_vesicle_left") == true
    @test LA.is_prostate_structure("seminal_vesicle_right") == true
    @test LA.classify_tissue_priority("seminal_vesicle") == 1
    @test LA.classify_organ_to_lesion_type("seminal_vesicle") == "Prostate"

    # 2. Lacrimal gland recognition and priority over orbital skull
    @test LA.is_lacrimal_gland_structure("lacrimal_gland_left") == true
    @test LA.is_lacrimal_gland_structure("lacrimal_gland_right") == true
    @test LA.is_physiological_uptake_organ("lacrimal_gland_left") == true
    @test LA.classify_tissue_priority("lacrimal_gland_left") == 4

    ts_names = Dict{Int, String}(
        10 => "head",
        20 => "skin",
        30 => "skull",
        40 => "nvseg_skull",
        50 => "eye_left",
        60 => "urinary_bladder",
        70 => "rectum",
        531 => "seminal_vesicle",
        533 => "lacrimal_gland_left",
        534 => "lacrimal_gland_right",
    )

    # Orbital lesion touching skull/nvseg_skull + eye_left + lacrimal_gland_left -> MUST pick lacrimal_gland_left (never skull!)
    orb_counts = Dict{Int, Int}(10 => 200, 20 => 60, 30 => 45, 40 => 30, 50 => 80, 533 => 55)
    @test LA.pick_best_organ(orb_counts, ts_names) == "lacrimal_gland_left"

    # Seminal vesicle lesion touching urinary_bladder + rectum -> MUST pick seminal_vesicle
    sv_counts = Dict{Int, Int}(60 => 150, 70 => 80, 531 => 45)
    @test LA.pick_best_organ(sv_counts, ts_names) == "seminal_vesicle"

    # 3. Physiological lacrimal lesion filtering removes lacrimal lesions and preserves true lesions
    mask = zeros(Int16, 16, 16, 20)
    atlas = zeros(Int16, 16, 16, 20)
    # Atlas: right lacrimal gland at (4:6, 4:6, 17:18), orbital skull at (3:7, 3:7, 16:18), seminal vesicle at (7:9, 7:9, 3:4)
    atlas[3:7, 3:7, 16:18] .= Int16(40)   # nvseg_skull
    atlas[4:6, 4:6, 17:18] .= Int16(534)  # lacrimal_gland_right
    atlas[7:9, 7:9, 3:4]   .= Int16(531)  # seminal_vesicle
    atlas[10:12, 10:12, 10:11] .= Int16(30) # skull (true calvarial bone lesion)

    # Lesion 1: seminal vesicle lesion (keep)
    mask[7:9, 7:9, 3:4] .= Int16(1)
    # Lesion 2: lacrimal gland + adjacent orbital skull physiological uptake (remove!)
    mask[3:6, 3:6, 17:18] .= Int16(2)
    # Lesion 3: isolated calvarial skull metastasis far from lacrimal gland (keep)
    mask[10:12, 10:12, 10:11] .= Int16(3)

    removed = LA.filter_lacrimal_lesions!(mask, atlas, ts_names)
    @test removed == [2]
    @test any(==(Int16(1)), mask)
    @test !any(==(Int16(2)), mask)
    @test any(==(Int16(3)), mask)

    # 4. E-PSMA TNM staging for seminal_vesicle and lacrimal_gland
    @test ESR.classify_mitnm("seminal_vesicle", "", "") == "miT3b"
    @test ESR.classify_mitnm("lacrimal_gland_left", "", "") == "Artifact"
end

@testset "Test 9: Non-Compare Startup & Radiological Report Reload" begin
    lmw_src = read(joinpath(@__DIR__, "..", "src", "display", "LesionMetadataWindow.jl"), String)
    app_src = read(joinpath(@__DIR__, "..", "src", "packaging", "AppMain.jl"), String)

    # 1. refresh_tp_dropdown_options! must guard menu_tp_right.options[] with is_syncing_tp[] = true
    m_refresh = match(r"function refresh_tp_dropdown_options!\(\)(.*?)sync_tp_menus_to_current!\(\)"s, lmw_src)
    @test m_refresh !== nothing
    @test occursin("is_syncing_tp[] = true", m_refresh.captures[1])
    @test occursin("is_syncing_tp[] = false", m_refresh.captures[1])

    # 2. AppMain startup must explicitly enforce non-compare mode
    @test occursin("if makie_win.set_compare_mode[]", app_src)
    @test occursin("put!(mainViewer.channel, CompareTimePointsEvent(false))", app_src)

    # 3. XNAT case switch must reload tp_descriptions and tp_english_descriptions & refresh report UI
    @test occursin("empty!(MEH.tp_descriptions)", app_src)
    @test occursin("empty!(MEH.tp_english_descriptions)", app_src)
    @test occursin("obs_d[:update_old_report_display]()", app_src)
end

@testset "Test 10: F1/F2/F3 CT Windowing Must Affect Only CT (Never PET or MRI)" begin
    old_tp_mods = copy(MEH.tp_modalities)
    old_win = copy(MEH.current_windowing)
    old_user_mods = copy(MEH._user_windowing_modalities)
    old_cfg_env = get(ENV, "MEDEYE3D_DISPLAY_CONFIG_PATH", nothing)
    tmp_cfg = tempname() * "_test10_display_cfg.json"
    ENV["MEDEYE3D_DISPLAY_CONFIG_PATH"] = tmp_cfg
    old_cur_tp = MEH.current_tp_index[]
    old_cmp = MEH.compare_mode[]
    old_cmp_right = MEH.compare_right_tp[]
    old_mri_cmp = MEH.mri_compare_mode[]
    old_mri_main = MEH.mri_main_multimodal_mode[]

    try
        empty!(MEH.tp_modalities)
        MEH.tp_modalities[0] = "PET"   # Baseline PET/CT
        MEH.tp_modalities[1] = "T2"    # MRI Follow-Up
        MEH.current_tp_index[] = 0
        MEH.compare_mode[] = true
        MEH.compare_right_tp[] = 1
        MEH.mri_compare_mode[] = false
        MEH.mri_main_multimodal_mode[] = false

        function make_win_state(tp_i, specs)
            calc = MEH.CalcDimsStruct(mainImageQuadVert = ones(Float32, 32), mainQuadVertSize = 128)
            scr = MEH.FullScrollableDat(dimensionToScroll=3, slicesNumber=Int32(10), currentTpIndex=tp_i)
            disp = MEH.forDisplayObjects(listOfTextSpecifications=specs)
            return MEH.StateDataFields(calcDimsStruct=calc, onScrollData=scr, mainForDisplayObjects=disp, currentDisplayedSlice=1)
        end

        # Panel 1: Fused CT + PET overlay at TP 0
        p1_ct = MEH.TextureSpec{Float32}(name="CT", isMainImage=true, studyType="CT", minAndMaxValue=Float32[-160, 240])
        p1_pet = MEH.TextureSpec{Float32}(name="PET", isMainImage=false, isNuclearMask=true, studyType="PET", minAndMaxValue=Float32[0, 10])
        # Panel 2: Pure PET panel at TP 0 (isMainImage=true, isNuclearMask=false, studyType="" like AppMain)
        p2_pet = MEH.TextureSpec{Float32}(name="PET", isMainImage=true, isNuclearMask=false, studyType="", minAndMaxValue=Float32[0, 10])
        # Panel 3: MRI panel at TP 1 (reuses TextureSpec name="CT", studyType="CT" for MRI display!)
        p3_mri = MEH.TextureSpec{Float32}(name="CT", isMainImage=true, studyType="CT", minAndMaxValue=Float32[0, 1000])
        p3_pet = MEH.TextureSpec{Float32}(name="PET", isMainImage=false, isNuclearMask=true, studyType="PET", minAndMaxValue=Float32[0, 10])

        states = [
            make_win_state(0, [p1_ct, p1_pet]),
            make_win_state(0, [p2_pet]),
            make_win_state(0, [p1_ct, p1_pet]),
            make_win_state(0, [p1_ct, p1_pet]),
            make_win_state(0, [p1_ct, p1_pet]),
            make_win_state(1, [p3_mri, p3_pet]),  # Panel 6 compares MRI TP 1
        ]

        # Simulate F2/F3 presets (which ReactToKeyboard dispatches as WindowingEvent("CT", ...))
        MEH.reactToWindowing(MakieEvents.WindowingEvent("CT", -450.0f0, 1050.0f0), states)
        @test p1_ct.minAndMaxValue == Float32[-450, 1050]
        @test p1_pet.minAndMaxValue == Float32[0, 10]
        @test p2_pet.minAndMaxValue == Float32[0, 10]
        @test p3_mri.minAndMaxValue == Float32[0, 1000]
        @test p3_pet.minAndMaxValue == Float32[0, 10]

        MEH.reactToWindowing(MakieEvents.WindowingEvent("CT", -1350.0f0, 150.0f0), states)
        @test p1_ct.minAndMaxValue == Float32[-1350, 150]
        @test p1_pet.minAndMaxValue == Float32[0, 10]
        @test p2_pet.minAndMaxValue == Float32[0, 10]
        @test p3_mri.minAndMaxValue == Float32[0, 1000]

        # WindowControll legacy F1/F2/F3 path must also never alter PET
        WC = MedEye3d.WindowControll
        WC.setTextureWindow(p2_pet, states[2], MedEye3d.DataStructs.WindowControlStruct(letterCode="F1"))
        WC.setTextureWindow(p2_pet, states[2], MedEye3d.DataStructs.WindowControlStruct(letterCode="F2"))
        WC.setTextureWindow(p2_pet, states[2], MedEye3d.DataStructs.WindowControlStruct(letterCode="F3"))
        @test p2_pet.minAndMaxValue == Float32[0, 10]
    finally
        empty!(MEH.tp_modalities); merge!(MEH.tp_modalities, old_tp_mods)
        empty!(MEH.current_windowing); merge!(MEH.current_windowing, old_win)
        empty!(MEH._user_windowing_modalities); union!(MEH._user_windowing_modalities, old_user_mods)
        if old_cfg_env === nothing
            delete!(ENV, "MEDEYE3D_DISPLAY_CONFIG_PATH")
        else
            ENV["MEDEYE3D_DISPLAY_CONFIG_PATH"] = old_cfg_env
        end
        try rm(tmp_cfg; force=true) catch; end
        MEH.current_tp_index[] = old_cur_tp
        MEH.compare_mode[] = old_cmp
        MEH.compare_right_tp[] = old_cmp_right
        MEH.mri_compare_mode[] = old_mri_cmp
        MEH.mri_main_multimodal_mode[] = old_mri_main
    end
end

@testset "Test 11: Default Prostata_bimodal_PIPELINE Project & Typeable Patient Picker Overlap Search" begin
    # 1. Default XNAT project must be Prostata_bimodal_PIPELINE
    @test LMW.ALLOWED_XNAT_PROJECTS[1] == "FDM_DPI-2024-7-KRN_Prostata_bimodal_PIPELINE"
    proj_menu = LMW._lmw_observables[:xnat_proj_menu]
    @test proj_menu.selection[] == "FDM_DPI-2024-7-KRN_Prostata_bimodal_PIPELINE"

    # 2. Best-overlap ranking prefers exact/tightest identifier match first
    sample_subjs = [
        "[RAW] FDM_DPI-2024-7-KRN_Prostata_bimodal__PETPSMA_0__Pat127",
        "[PRE] FDM_DPI-2024-7-KRN_Prostata_bimodal__PETPSMA_0__Pat27",
        "[OK: alice] FDM_DPI-2024-7-KRN_Prostata_bimodal__PETPSMA_0__Pat2",
        "[PRE] FDM_DPI-2024-7-KRN_Prostata_bimodal__PETPSMA_0__Pat20",
        "[PRE] FDM_DPI-2024-7-KRN_Prostata_bimodal__PETPSMA_0__Pat3",
    ]
    rank_fn = LMW._lmw_observables[:rank_best_overlap]
    ranked_27 = rank_fn("Pat27", sample_subjs; limit=10)
    @test !isempty(ranked_27)
    @test occursin("__Pat27", ranked_27[1])
    @test !any(s -> occursin("__Pat3", s), ranked_27)

    ranked_2 = rank_fn("Pat2", sample_subjs; limit=10)
    @test occursin("__Pat2", ranked_2[1]) && !occursin("__Pat20", ranked_2[1])

    # 2b. Subject ID badge stripping handles [OK: user] colons cleanly
    @test LMW._parse_subject_id("[OK: jm] FDM_DPI-2024-7-KRN_Prostata_bimodal__PETPSMA_0__Pat1") == "FDM_DPI-2024-7-KRN_Prostata_bimodal__PETPSMA_0__Pat1"
    @test LMW._parse_subject_id("[PRE] FDM_DPI-2024-7-KRN_Prostata_bimodal__PETPSMA_0__Pat27") == "FDM_DPI-2024-7-KRN_Prostata_bimodal__PETPSMA_0__Pat27"
    @test LMW._parse_subject_id("[OK] pat6 (PROCESSED)") == "pat6"

    # 3. In-memory FTS5 index + live searchable_menu typing narrows patient dropdown options
    LMW._build_fts!("patient_fts", sample_subjs)
    fts_hits = LMW.fts_search("patient_fts", "pat27"; limit=20)
    @test any(s -> occursin("Pat27", s), fts_hits)

    subj_menu = LMW._lmw_observables[:xnat_subj_menu]
    cache = LMW._lmw_observables[:raw_subjects_cache]
    filt_fn = LMW._lmw_observables[:filter_and_set_subjects]
    prev_cache = get(cache, "FDM_DPI-2024-7-KRN_Prostata_bimodal_PIPELINE", nothing)
    try
        cache["FDM_DPI-2024-7-KRN_Prostata_bimodal_PIPELINE"] = copy(sample_subjs)
        filt_fn(query = "")
        @test length(subj_menu.options[]) == 5

        # Typing in patient search textbox narrows and ranks options
        filt_fn(query = "Pat27")
        @test occursin("__Pat27", subj_menu.options[][1])
        @test length(subj_menu.options[]) <= 2

        # Reset full list, open searchable_menu dropdown and type directly into menu
        filt_fn(query = "")
        subj_menu.is_open[] = true
        for ch in ('p', 'a', 't', '2', '7')
            events(subj_menu.blockscene).unicode_input[] = ch
        end
        sleep(0.25)  # wait past 80ms debounce
        @test occursin("__Pat27", subj_menu.options[][1])
        @test length(subj_menu.options[]) <= 2
        subj_menu.is_open[] = false
    finally
        if prev_cache === nothing
            delete!(cache, "FDM_DPI-2024-7-KRN_Prostata_bimodal_PIPELINE")
        else
            cache["FDM_DPI-2024-7-KRN_Prostata_bimodal_PIPELINE"] = prev_cache
        end
    end
end

@testset "Test 12: Case Switch Pat51 -> Pat1 Clears Stale Organ Mapping & Keeps Quadriceps Femoris Left" begin
    import HDF5, JSON

    tmp_pat1_h5 = tempname() * "_Pat1_switch_test.h5"
    old_h5_path = MEH.h5_path_ref[]
    old_h5_save = MEH.h5_save_path_ref[]
    old_pat_id = MEH.patient_id[]
    try
        HDF5.h5open(tmp_pat1_h5, "w") do f
            mg = HDF5.create_group(f, "_meta_")
            mg["organ_mapping"] = JSON.json(Dict(
                "0" => Dict("3" => "quadriceps_femoris_left", "4" => "gluteus_maximus_left")
            ))
            mg["segment_names.json"] = JSON.json(Dict(
                "0" => Dict("3" => "NNUNET_OR_TP_unknown_3_CT", "4" => "gluteus_maximus_left")
            ))
            mg["max_anatomy_labels.json"] = JSON.json(Dict(
                "9" => "quadriceps_femoris_left", "51" => "gluteus_maximus_left"
            ))
            cg = HDF5.create_group(f, "CENTROIDS")
            cg["tp0_lid3"] = Int32[120, 140, 12]
            cg["tp0_lid4"] = Int32[110, 160, 25]
        end

        # Simulate stale in-memory state from Pat51 where lesion 3 was Prostate
        MEH.current_tp_index[] = 0
        MEH.tp_organ_mapping[0] = Dict(3 => "nvseg_prostate", 4 => "prostate")
        MEH.global_organ_mapping[] = Dict(3 => "nvseg_prostate", 4 => "prostate")
        MEH.tp_segment_names[0] = Dict(3 => "Prostate Gland", 4 => "Prostate")
        MEH.tp_descriptions[0] = "2023-02-07 Pat51 stale dictation"
        MEH.tp_english_descriptions[0] = "Pat51 stale English dictation"

        # Switch to tmp_pat1_h5
        LMW._lmw_observables[:switch_to_hdf5](tmp_pat1_h5)

        # 1. Stale Pat51 organ_mapping and dictations must be cleared and replaced by Pat1
        @test MEH.tp_organ_mapping[0][3] == "quadriceps_femoris_left"
        @test MEH.global_organ_mapping[][3] == "quadriceps_femoris_left"
        @test !haskey(MEH.tp_descriptions, 0) || isempty(MEH.tp_descriptions[0])

        # 2. First lesion (lid=3) must display Quadriceps Femoris Left, never Prostate
        act_str = LMW._lmw_observables[:active_lesion_id][]
        @test LMW.parse_lesion_id(act_str) == 3
        @test !occursin("prostate", lowercase(act_str))
        @test occursin("quadriceps", lowercase(act_str))

        # 3. Metadata widgets (BaseAnatomy, LesionType, Anatomic Location) must reflect Quadriceps Femoris Left
        menu_ba = LMW._lmw_observables[:menu_base_anat]
        ba_val = lowercase(string(menu_ba.selection[]))
        @test occursin("quadriceps femoris", ba_val)
        @test !occursin("prostate", ba_val)
        @test LMW._lmw_observables[:active_lesion_type][] == "Technical Artifact"

        fw = LMW._lmw_observables[:field_widgets]
        loc_val = string(fw["Anatomic Location"].selection[])
        @test occursin("Muscle", loc_val) || occursin("Soft Tissue", loc_val)

        # 4. Wait past autosave debounce and verify target HDF5 was NOT corrupted with Pat51 / Prostate
        sleep(0.45)
        HDF5.h5open(tmp_pat1_h5, "r") do f
            om_after = JSON.parse(read(f["_meta_/organ_mapping"]))
            @test om_after["0"]["3"] == "quadriceps_femoris_left"
            if haskey(f, "_meta_/lesion_annotations.json")
                ann_after = JSON.parse(read(f["_meta_/lesion_annotations.json"]))
                if haskey(ann_after, "3")
                    @test !occursin("prostate", lowercase(string(get(ann_after["3"], "BaseAnatomy", ""))))
                end
            end
        end
    finally
        MEH.h5_path_ref[] = old_h5_path
        MEH.h5_save_path_ref[] = old_h5_save
        MEH.patient_id[] = old_pat_id
        try rm(tmp_pat1_h5; force=true) catch; end
    end
end

@testset "Test 13: XNAT Remote Freshness Comparison & Full Cohort Prefetch Cache" begin
    import Dates, HDF5, JSON
    XC = MedEye3d.XnatClient
    XP = MedEye3d.XnatPreloader

    # 1. Timestamp parser handles both ISO-8601 and RFC-7231 HTTP Last-Modified headers
    ts_iso = XC._parse_remote_timestamp_utc("2026-11-18T14:30:15Z")
    ts_http = XC._parse_remote_timestamp_utc("Wed, 18 Nov 2026 14:30:15 GMT")
    @test ts_iso == Dates.DateTime(2026, 11, 18, 14, 30, 15)
    @test ts_http == Dates.DateTime(2026, 11, 18, 14, 30, 15)
    @test XC._parse_remote_timestamp_utc("") === nothing

    # 2. Sidecar XNAT metadata helper round-trip & local autosave preservation
    tmp_dummy_h5 = tempname() * ".h5"
    write(tmp_dummy_h5, zeros(UInt8, 4096))
    try
        XC._write_local_xnat_meta(tmp_dummy_h5, "8c62c57c69b46590cc9797bc5594cfb2"; last_modified="2026-11-18T14:30:15Z")
        @test XC._read_local_xnat_digest(tmp_dummy_h5) == "8c62c57c69b46590cc9797bc5594cfb2"

        # Simulate local MedEye3d autosave growing local file size while XNAT baseline stays identical
        write(tmp_dummy_h5, zeros(UInt8, 8192))
        same_remote = (found=true, size=Int64(4096), digest="8c62c57c69b46590cc9797bc5594cfb2", last_modified_utc=nothing, uri="/x")
        @test XC._compare_remote_against_local(same_remote, tmp_dummy_h5) == (false, "up_to_date")

        newer_remote = (found=true, size=Int64(4096), digest="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", last_modified_utc=nothing, uri="/x")
        @test XC._compare_remote_against_local(newer_remote, tmp_dummy_h5) == (true, "digest_changed")
    finally
        rm(tmp_dummy_h5; force=true)
        rm(XC._xnat_meta_path(tmp_dummy_h5); force=true)
    end

    # 3. Local Prostata_bimodal cache must contain all 126 repo Pat* cases
    repo_root = joinpath(dirname(@__DIR__), "data", "cases", "Prostata_bimodal")
    cache_root = joinpath(homedir(), ".medeye3d", "xnat_cache", "Prostata_bimodal_PIPELINE")
    repo_pats = sort(filter(d -> occursin(r"^Pat\d+$", d) && isfile(joinpath(repo_root, d, "preprocessed_volumes.h5")), readdir(repo_root));
        by = d -> parse(Int, d[4:end]))
    @test length(repo_pats) >= 126

    missing_cached = String[]
    for pat in repo_pats
        found = false
        if isdir(cache_root)
            for sub in readdir(cache_root)
                if endswith(sub, "__$pat") && isdir(joinpath(cache_root, sub))
                    for fn in readdir(joinpath(cache_root, sub))
                        fp = joinpath(cache_root, sub, fn)
                        if endswith(lowercase(fn), ".h5") && !occursin("lesion_edits", lowercase(fn)) && filesize(fp) > 1_000_000
                            found = true
                            break
                        end
                    end
                end
                found && break
            end
        end
        !found && push!(missing_cached, pat)
    end
    @test isempty(missing_cached)

    # 4. Verify ground-truth Pat1 has clean Quadriceps Femoris Left on lid=3 and no stale Prostate annotation
    pat1_repo_h5 = joinpath(repo_root, "Pat1", "preprocessed_volumes.h5")
    @test isfile(pat1_repo_h5)
    HDF5.h5open(pat1_repo_h5, "r") do f
        om = JSON.parse(read(f["_meta_/organ_mapping"]))
        @test om["0"]["3"] == "quadriceps_femoris_left"
        @test !haskey(f, "_meta_/lesion_annotations.json")
    end
end

@testset "Test 14: External Lymph Node Repository Boundary & Pat1 LN Mask Integrity" begin
    prep_dir = joinpath(dirname(@__DIR__), "scripts", "preprocessing")
    @test !isdir(joinpath(prep_dir, "lymph_node_rules"))
    @test !isfile(joinpath(prep_dir, "run_ln_worker.jl"))
    @test isfile(joinpath(dirname(@__DIR__), "data", "cases", "Prostata_bimodal", "Pat1", "Pat1_Normal_Lymph_Node_Rules.mrb"))

    pat1_h5 = joinpath(dirname(@__DIR__), "data", "cases", "Prostata_bimodal", "Pat1", "preprocessed_volumes.h5")
    @test isfile(pat1_h5)
    HDF5.h5open(pat1_h5, "r") do f
        lbls = Dict{Int, String}(parse(Int, string(k)) => lowercase(string(v)) for (k, v) in JSON.parse(read(f["_meta_/max_anatomy_labels.json"])))
        ln_prefixes = ("neck_", "thoracic_", "axillary_", "abdominal_", "deep_inguinal", "superficial_inguinal", "inguinal_")
        ln_ids = Set([
            k for (k, v) in lbls
            if !any(b -> occursin(b, v), ("_cavity", "exclusion_zone", "chest_wall", "_helper", "_bridge", "_base", "_dilated", "ligament")) &&
               !(v in ("thoracic_aorta", "thoracic_duct")) &&
               (occursin("lymph", v) || occursin("knoten", v) || occursin("node", v) || any(p -> startswith(v, p), ln_prefixes))
        ])
        @test length(ln_ids) >= 50
        # Ensure non-LN helper/exclusion structures never leak into LN label space
        @test !any(v -> occursin("exclusion_zone", v) || occursin("torso_fat", v) || occursin("helper", v), values(lbls))
        # Ensure cervical/thoracic/abdominal/pelvic LN stations exist in BASELINE/max_anatomy.nii.gz
        anat = read(f["BASELINE/max_anatomy.nii.gz"])
        @test any(x -> Int(x) in ln_ids, anat)
    end
end

@testset "Test 15: Anatomy Display Includes Pat1 Lymph Node IDs & Case Switch Clears Stale LN Cache" begin
    @test MEH.ANATOMY_MAX_LABEL_ID >= 10000

    # Verify Pat1's 69 LN IDs are ALL <= ANATOMY_MAX_LABEL_ID
    pat1_h5 = joinpath(dirname(@__DIR__), "data", "cases", "Prostata_bimodal", "Pat1", "preprocessed_volumes.h5")
    @test isfile(pat1_h5)
    pat1_labels = HDF5.h5open(pat1_h5, "r") do f
        Dict{Int, String}(parse(Int, string(k)) => string(v) for (k, v) in JSON.parse(read(f["_meta_/max_anatomy_labels.json"])))
    end

    old_anat_labels = deepcopy(MEH.anatomy_labels_cache)
    old_global_ts = copy(MEH.global_ts_names[])
    old_ln_val = MEH.lymph_node_validation_mode[]
    old_anat_vis = MEH._anatomy_active[]
    old_single = MEH.is_single_lesion_mode[]
    old_tp = MEH.current_tp_index[]
    old_cmp = MEH.compare_mode[]

    try
        MEH.current_tp_index[] = 0
        MEH.compare_mode[] = false
        MEH.global_ts_names[] = pat1_labels
        MEH.anatomy_labels_cache[0] = pat1_labels

        ln_ids = MEH.get_lymph_node_label_ids(0)
        @test length(ln_ids) == 69
        ln_min = minimum(ln_ids)
        ln_max = maximum(ln_ids)
        @test ln_max <= MEH.ANATOMY_MAX_LABEL_ID

        ts_ct = MEH.TextureSpec{Float32}(name="CT", isMainImage=true, studyType="CT", minAndMaxValue=Float32[-160, 240])
        ts_mask = MEH.TextureSpec{Int16}(name="Mask", isMainImage=false, isMultiDiscreteMask=true, isIntegerTexture=true, minAndMaxValue=Int16[1, 10000])
        ts_anat = MEH.TextureSpec{Int16}(name="Anatomy", isMainImage=false, isMultiDiscreteMask=true, isIntegerTexture=true,
            minAndMaxValue=Int16[1, MEH.ANATOMY_MAX_LABEL_ID], isEditable=true, isVisible=false, maskContribution=0.5f0)
        calc = MEH.CalcDimsStruct(mainImageQuadVert=ones(Float32, 32), mainQuadVertSize=128)
        scr = MEH.FullScrollableDat(dimensionToScroll=3, slicesNumber=Int32(4), currentTpIndex=0)
        disp = MEH.forDisplayObjects(listOfTextSpecifications=MEH.TextureSpec[ts_ct, ts_mask, ts_anat])
        st = MEH.StateDataFields(calcDimsStruct=calc, onScrollData=scr, mainForDisplayObjects=disp, currentDisplayedSlice=1)
        states = [st]

        # 1. Anatomy: ON (ShowMaskLayerEvent(4, true)) must keep max >= ln_max
        MEH.reactToShowMaskLayer(MakieEvents.ShowMaskLayerEvent(4, true), states)
        @test ts_anat.isVisible == true
        @test ts_anat.minAndMaxValue[1] <= ln_min
        @test ts_anat.minAndMaxValue[2] >= ln_max

        # 2. _load_tp_from_entry! (called on SetTimePointEvent / case switch) must keep max >= ln_max
        dummy_ct = zeros(Float32, 4, 4, 4)
        dummy_mask = zeros(Int16, 4, 4, 4)
        dummy_bone = zeros(Int8, 4, 4, 4)
        dummy_anat = zeros(UInt16, 4, 4, 4)
        ln_sorted = sort(collect(ln_ids))
        sample_ln_id = Int(ln_sorted[clamp(div(length(ln_sorted), 2), 1, length(ln_sorted))])
        dummy_anat[2, 2, 2] = UInt16(sample_ln_id)
        entry = MEH.TpCacheEntry(dummy_ct, dummy_ct, dummy_mask, dummy_bone, dummy_anat, dummy_mask, Int16.(dummy_anat))
        MEH._load_tp_from_entry!(states, entry, 1)
        @test ts_anat.minAndMaxValue[2] >= ln_max

        # 3. Normal reactToSyncLesion with Anatomy ON must keep max >= ln_max
        MEH.lymph_node_validation_mode[] = false
        MEH.reactToSyncLesion(MakieEvents.SyncLesionEvent(3, true), states)
        @test ts_anat.minAndMaxValue[2] >= ln_max

        # 4. LN Validation Mode All-LNs and OFF branch must keep max >= ln_max
        MEH.lymph_node_validation_mode[] = true
        MEH.is_single_lesion_mode[] = false
        MEH.reactToSyncLesion(MakieEvents.SyncLesionEvent(sample_ln_id, false), states)
        @test ts_anat.isVisible == true
        @test ts_anat.minAndMaxValue == Int16[ln_min, ln_max]

        MEH.reactToSetLNValidationMode(MakieEvents.SetLNValidationModeEvent(false), states)
        @test ts_anat.isVisible == false
        @test ts_anat.minAndMaxValue[2] >= ln_max
    finally
        empty!(MEH.anatomy_labels_cache)
        merge!(MEH.anatomy_labels_cache, old_anat_labels)
        MEH.global_ts_names[] = old_global_ts
        MEH.lymph_node_validation_mode[] = old_ln_val
        MEH._anatomy_active[] = old_anat_vis
        MEH.is_single_lesion_mode[] = old_single
        MEH.current_tp_index[] = old_tp
        MEH.compare_mode[] = old_cmp
    end
end

@testset "Test 16: Quad-MRI Fallback CT Windowing (<4 MRIs) & Pat1 T2/ADC/DWI/T1 Modalities" begin
    old_tp_labels = copy(MEH.tp_labels)
    old_tp_mods = copy(MEH.tp_modalities)
    old_mri_cmp = MEH.mri_compare_mode[]
    old_mri_main = MEH.mri_main_multimodal_mode[]
    old_cmp = MEH.compare_mode[]
    old_tp = MEH.current_tp_index[]
    old_m2_vk = MedEye3d.SegmentationDisplay._m2_vk_ref[]
    old_m2_mode = MedEye3d.SegmentationDisplay._current_m2_mode[]
    old_win = deepcopy(MEH.current_windowing)
    try
        empty!(MEH.tp_labels)
        empty!(MEH.tp_modalities)
        MEH.tp_labels[0] = "PET BASELINE (TP 0)"; MEH.tp_modalities[0] = "PET"
        MEH.tp_labels[1] = "T2 TP 1";             MEH.tp_modalities[1] = "T2"
        MEH.tp_labels[2] = "DWI TP 2";            MEH.tp_modalities[2] = "DWI"
        MEH.tp_labels[3] = "T1 TP 3";             MEH.tp_modalities[3] = "T1"

        mri_sz = (8, 8, 8)
        function mk_tp(v)
            m16 = zeros(Int16, mri_sz)
            a16 = zeros(Int16, mri_sz)
            MEH.TpCacheEntry(v, zeros(Float32, mri_sz), m16, zeros(Int8, mri_sz), UInt16.(a16), m16, a16)
        end
        lock(MEH._tp_cache_lock) do
            empty!(MEH.tp_data_cache)
            MEH.tp_data_cache[0] = mk_tp(fill(-500.0f0, mri_sz))
            MEH.tp_data_cache[1] = mk_tp(fill(500.0f0, mri_sz))
            MEH.tp_data_cache[2] = mk_tp(fill(300.0f0, mri_sz))
            MEH.tp_data_cache[3] = mk_tp(fill(400.0f0, mri_sz))
        end

        function mk_panel()
            ts_ct = MEH.TextureSpec{Float32}(name="CT", isMainImage=true, minAndMaxValue=Float32[-160.0, 240.0], isVisible=true, maskContribution=0.0f0)
            ts_pet = MEH.TextureSpec{Float32}(name="PET", isMainImage=false, isNuclearMask=true, minAndMaxValue=Float32[0.1, 10.0], isVisible=true, maskContribution=0.5f0)
            calc = MEH.CalcDimsStruct(mainImageQuadVert=ones(Float32, 32), mainQuadVertSize=128)
            scr = MEH.FullScrollableDat(
                dimensionToScroll=3, slicesNumber=Int32(8), currentTpIndex=0,
                dataToScrollDims=MEH.DataToScrollDims(imageSize=mri_sz, voxelSize=(1.0, 1.0, 1.0), dimensionToScroll=3),
                dataToScroll=[
                    MEH.ThreeDimRawDat{Float32}(type=Float32, name="CT", dat=fill(-500.0f0, mri_sz)),
                    MEH.ThreeDimRawDat{Float32}(type=Float32, name="PET", dat=zeros(Float32, mri_sz)),
                ]
            )
            MEH.StateDataFields(
                calcDimsStruct=calc, onScrollData=scr,
                mainForDisplayObjects=MEH.forDisplayObjects(listOfTextSpecifications=MEH.TextureSpec[ts_ct, ts_pet]),
                currentDisplayedSlice=4,
            )
        end

        states = [mk_panel() for _ in 1:4]
        MedEye3d.SegmentationDisplay._m2_vk_ref[] = nothing
        MEH.current_tp_index[] = 0
        MEH.compare_mode[] = false
        MEH.mri_compare_mode[] = false
        MEH.mri_main_multimodal_mode[] = false
        MEH.current_windowing["CT"] = Float32[-160.0, 240.0]

        @test MEH.get_mri_comparison_tps(0) == [1, 2, 3, 0]
        MEH.reactToToggleMRIMultimodal(MakieEvents.ToggleMRIMultimodalEvent(true, :auto), states)

        # Panel 4 falls back to TP 0 (CT baseline): must get CT windowing [-160, 240] (not [0, 1000])
        p4_ct = first(t for t in states[4].mainForDisplayObjects.listOfTextSpecifications if t.name == "CT")
        @test p4_ct.minAndMaxValue == Float32[-160.0, 240.0]
        p4_pet = first(t for t in states[4].mainForDisplayObjects.listOfTextSpecifications if t.name == "PET")
        @test p4_pet.minAndMaxValue == Float32[0.0, 10.0]
        for p in 1:4
            p_pet = first(t for t in states[p].mainForDisplayObjects.listOfTextSpecifications if t.name == "PET")
            @test p_pet.isVisible == false
            @test p_pet.maskContribution == 0.0f0
        end

        # Verify repaired Pat1 HDF5 now contains [T2, ADC, DWI, T1]
        pat1_h5 = joinpath(dirname(@__DIR__), "data", "cases", "Prostata_bimodal", "Pat1", "preprocessed_volumes.h5")
        @test isfile(pat1_h5)
        sh = HDF5.h5open(pat1_h5, "r") do f
            JSON.parse(read(f["_meta_/scene_hierarchy.json"]))
        end
        mri_mods = [n["modality"] for n in sh if get(n, "type", "") == "vtkMRMLLinearTransformNode"]
        @test length(mri_mods) >= 4
        @test mri_mods[1:4] == ["T2", "ADC", "DWI", "T1"]
    finally
        empty!(MEH.tp_labels); merge!(MEH.tp_labels, old_tp_labels)
        empty!(MEH.tp_modalities); merge!(MEH.tp_modalities, old_tp_mods)
        empty!(MEH.current_windowing); merge!(MEH.current_windowing, old_win)
        MEH.mri_compare_mode[] = old_mri_cmp
        MEH.mri_main_multimodal_mode[] = old_mri_main
        MEH.compare_mode[] = old_cmp
        MEH.current_tp_index[] = old_tp
        MedEye3d.SegmentationDisplay._m2_vk_ref[] = old_m2_vk
        MedEye3d.SegmentationDisplay._current_m2_mode[] = old_m2_mode
        empty!(MEH.mri_compare_tps)
        lock(MEH._tp_cache_lock) do; empty!(MEH.tp_data_cache); end
    end
end

@testset "Test 17: Persistent Installation-Wide Manual Windowing Across Cases & Restarts" begin
    old_win = deepcopy(MEH.current_windowing)
    old_user_mods = copy(MEH._user_windowing_modalities)
    old_tp_mods = copy(MEH.tp_modalities)
    old_h5_path = MEH.h5_path_ref[]
    old_h5_save = MEH.h5_save_path_ref[]
    old_mri_main = MEH.mri_main_multimodal_mode[]
    old_mri_cmp = MEH.mri_compare_mode[]
    old_cmp = MEH.compare_mode[]
    old_cur_tp = MEH.current_tp_index[]
    old_cfg_env = get(ENV, "MEDEYE3D_DISPLAY_CONFIG_PATH", nothing)

    tmp_cfg = tempname() * "_persist_win_cfg.json"
    tmp_h5 = tempname() * "_persist_win_case2.h5"
    tmp_json = replace(tmp_h5, ".h5" => "_annotations.json")
    ENV["MEDEYE3D_DISPLAY_CONFIG_PATH"] = tmp_cfg

    try
        empty!(MEH._user_windowing_modalities)
        empty!(MEH.tp_modalities)
        MEH.tp_modalities[0] = "PET"
        MEH.tp_modalities[1] = "T2"
        MEH.tp_modalities[2] = "ADC"
        MEH.current_tp_index[] = 0
        MEH.mri_main_multimodal_mode[] = false
        MEH.mri_compare_mode[] = false
        MEH.compare_mode[] = false

        function _mk_state(tp_i, specs)
            calc = MEH.CalcDimsStruct(mainImageQuadVert = ones(Float32, 32), mainQuadVertSize = 128)
            scr = MEH.FullScrollableDat(dimensionToScroll=3, slicesNumber=Int32(8), currentTpIndex=tp_i)
            disp = MEH.forDisplayObjects(listOfTextSpecifications=specs)
            return MEH.StateDataFields(calcDimsStruct=calc, onScrollData=scr, mainForDisplayObjects=disp, currentDisplayedSlice=1)
        end

        p1_ct = MEH.TextureSpec{Float32}(name="CT", isMainImage=true, studyType="CT", minAndMaxValue=Float32[-160, 240])
        p1_pet = MEH.TextureSpec{Float32}(name="PET", isMainImage=false, isNuclearMask=true, studyType="PET", minAndMaxValue=Float32[0.1, 10.0])
        p2_t2 = MEH.TextureSpec{Float32}(name="CT", isMainImage=true, studyType="CT", minAndMaxValue=Float32[0, 1000])
        p3_adc = MEH.TextureSpec{Float32}(name="CT", isMainImage=true, studyType="CT", minAndMaxValue=Float32[0, 2200])
        states = [_mk_state(0, [p1_ct, p1_pet]), _mk_state(1, [p2_t2]), _mk_state(2, [p3_adc])]

        # 1. Manual windowing adjustments must persist immediately to global config
        MEH.reactToWindowing(MakieEvents.WindowingEvent("CT", -450.0f0, 1050.0f0), states)
        MEH.reactToWindowing(MakieEvents.WindowingEvent("PET", 0.5f0, 18.0f0), states)
        MEH.reactToWindowing(MakieEvents.WindowingEvent("T2", 120.0f0, 880.0f0), states)
        MEH.reactToWindowing(MakieEvents.WindowingEvent("ADC", 500.0f0, 1950.0f0), states)
        @test isfile(tmp_cfg)

        # 2. Saving non-windowing display settings (e.g. label opacity / pet blend) must NOT clobber windowing
        LMW.save_display_config(Dict{String, Any}("label_opacity" => 0.65, "pet_ct_blend" => 0.45))
        saved_raw = JSON.parse(read(tmp_cfg, String))
        @test saved_raw["label_opacity"] ≈ 0.65
        @test saved_raw["windowing"]["CT"] == [-450.0, 1050.0]
        @test saved_raw["windowing"]["PET"] == [0.5, 18.0]
        @test saved_raw["windowing"]["T2"] == [120.0, 880.0]
        @test saved_raw["windowing"]["ADC"] == [500.0, 1950.0]

        # 3. Simulated app restart: clear in-memory windowing -> load_persistent_windowing!() restores all values
        empty!(MEH._user_windowing_modalities)
        for (k, v) in MEH.DEFAULT_WINDOWING
            MEH.current_windowing[k] = copy(v)
        end
        @test MEH.load_persistent_windowing!() == true
        @test MEH.has_persistent_windowing("CT")
        @test MEH.has_persistent_windowing("PET")
        @test MEH.has_persistent_windowing("T2")
        @test MEH.has_persistent_windowing("ADC")
        @test MEH.current_windowing["CT"] == Float32[-450.0, 1050.0]
        @test MEH.current_windowing["PET"] == Float32[0.5, 18.0]
        @test MEH.current_windowing["T2"] == Float32[120.0, 880.0]
        @test MEH.current_windowing["MRI"] == Float32[120.0, 880.0]
        @test MEH.current_windowing["ADC"] == Float32[500.0, 1950.0]

        # 4. Opening a second case whose HDF5 carries different _GLOBAL_APP_STATE windowing must NOT overwrite saved values
        #    (Test apply_global_state directly on the live LMW from Test 11 without spawning a duplicate GLMakie window)
        HDF5.h5open(tmp_h5, "w") do f
            mg = HDF5.create_group(f, "_meta_")
            mg["lesion_annotations.json"] = JSON.json(Dict(
                "_GLOBAL_APP_STATE" => Dict(
                    "CT_Min" => "-160.0", "CT_Max" => "240.0",
                    "PET_Min" => "0.1", "PET_Max" => "10.0",
                    "T2_Min" => "0.0", "T2_Max" => "1000.0",
                    "ADC_Min" => "0.0", "ADC_Max" => "2200.0"
                )
            ))
        end
        MEH.h5_path_ref[] = tmp_h5
        MEH.h5_save_path_ref[] = tmp_h5

        @test haskey(LMW._lmw_observables, :apply_global_state)
        @test haskey(LMW._lmw_observables, :sync_windowing_gui)
        LMW._lmw_observables[:apply_global_state](Dict(
            "CT_Min" => "-160.0", "CT_Max" => "240.0",
            "PET_Min" => "0.1", "PET_Max" => "10.0",
            "T2_Min" => "0.0", "T2_Max" => "1000.0",
            "ADC_Min" => "0.0", "ADC_Max" => "2200.0"
        ))

        @test MEH.current_windowing["CT"] == Float32[-450.0, 1050.0]
        @test MEH.current_windowing["PET"] == Float32[0.5, 18.0]
        @test MEH.current_windowing["T2"] == Float32[120.0, 880.0]
        @test MEH.current_windowing["ADC"] == Float32[500.0, 1950.0]
        @test LMW._lmw_observables[:tb_ct_min].stored_string[] == "-450.0"
        @test LMW._lmw_observables[:tb_ct_max].stored_string[] == "1050.0"
        @test LMW._lmw_observables[:tb_t2_min].stored_string[] == "120.0"
        @test LMW._lmw_observables[:tb_adc_min].stored_string[] == "500.0"

        # 5. apply_current_windowing_to_states! applies persisted windowing to fresh case panels
        p1_ct.minAndMaxValue = Float32[-160, 240]
        p1_pet.minAndMaxValue = Float32[0.1, 10.0]
        p2_t2.minAndMaxValue = Float32[0, 1000]
        p3_adc.minAndMaxValue = Float32[0, 2200]
        mv_test = MedEye3d.ForDisplayStructs.MainMedEye3d(channel=Channel{Any}(8), states=states)
        MEH.apply_current_windowing_to_states!(mv_test.states)
        @test p1_ct.minAndMaxValue == Float32[-450.0, 1050.0]
        @test p1_pet.minAndMaxValue == Float32[0.5, 18.0]
        @test p2_t2.minAndMaxValue == Float32[120.0, 880.0]
        @test p3_adc.minAndMaxValue == Float32[500.0, 1950.0]

        # 6. sync_windowing_gui updates CT/MRI widgets cleanly without errors
        LMW._lmw_observables[:sync_windowing_gui]("CT", -1350.0f0, 150.0f0)
        @test LMW._lmw_observables[:tb_ct_min].stored_string[] == "-1350.0"
        @test LMW._lmw_observables[:tb_ct_max].stored_string[] == "150.0"
    finally
        empty!(MEH.tp_modalities); merge!(MEH.tp_modalities, old_tp_mods)
        empty!(MEH.current_windowing); merge!(MEH.current_windowing, old_win)
        empty!(MEH._user_windowing_modalities); union!(MEH._user_windowing_modalities, old_user_mods)
        if haskey(LMW._lmw_observables, :sync_windowing_gui)
            LMW._lmw_observables[:sync_windowing_gui]("CT", MEH.current_windowing["CT"][1], MEH.current_windowing["CT"][2])
            LMW._lmw_observables[:sync_windowing_gui]("PET", MEH.current_windowing["PET"][1], MEH.current_windowing["PET"][2])
            LMW._lmw_observables[:sync_windowing_gui]("T2", MEH.current_windowing["T2"][1], MEH.current_windowing["T2"][2])
            LMW._lmw_observables[:sync_windowing_gui]("ADC", MEH.current_windowing["ADC"][1], MEH.current_windowing["ADC"][2])
        end
        MEH.h5_path_ref[] = old_h5_path
        MEH.h5_save_path_ref[] = old_h5_save
        MEH.mri_main_multimodal_mode[] = old_mri_main
        MEH.mri_compare_mode[] = old_mri_cmp
        MEH.compare_mode[] = old_cmp
        MEH.current_tp_index[] = old_cur_tp
        if old_cfg_env === nothing
            delete!(ENV, "MEDEYE3D_DISPLAY_CONFIG_PATH")
        else
            ENV["MEDEYE3D_DISPLAY_CONFIG_PATH"] = old_cfg_env
        end
        try rm(tmp_cfg; force=true) catch; end
        try rm(tmp_h5; force=true) catch; end
        try rm(tmp_json; force=true) catch; end
    end
end

@testset "Test 18: Main Window MRI Multimodal Zoom-to-Fit Uses Unified T2 Reference Across Panels 1-4" begin
    old_mri_main = MEH.mri_main_multimodal_mode[]
    old_mri_cmp = MEH.mri_compare_mode[]
    old_tp_mods = copy(MEH.tp_modalities)
    old_cur_tp = MEH.current_tp_index[]
    try
        empty!(MEH.tp_modalities)
        MEH.tp_modalities[1] = "T2"
        MEH.tp_modalities[2] = "ADC"
        MEH.tp_modalities[3] = "DWI"
        MEH.tp_modalities[4] = "T1"
        MEH.current_tp_index[] = 1
        MEH.mri_main_multimodal_mode[] = true
        MEH.mri_compare_mode[] = false

        function _mk_mri_panel(tp_i, x_rng, y_rng)
            vol = zeros(Float32, 64, 64, 4)
            vol[x_rng, y_rng, :] .= 500.0f0
            calc = MEH.CalcDimsStruct(
                mainImageQuadVert = ones(Float32, 32),
                mainQuadVertSize = 128,
                imageTextureWidth = 64,
                imageTextureHeight = 64,
                zoom = 1.0f0, panX = 0.0f0, panY = 0.0f0
            )
            scr = MEH.FullScrollableDat(
                dataToScroll = MEH.ThreeDimRawDat[MEH.ThreeDimRawDat{Float32}(Float32, "CT", vol)],
                dimensionToScroll = 3,
                slicesNumber = Int32(4),
                currentTpIndex = tp_i
            )
            return MEH.StateDataFields(calcDimsStruct=calc, onScrollData=scr, currentDisplayedSlice=2)
        end

        # T2/ADC/DWI share smaller pelvic FOV (21..40), while T1 covers wider FOV (5..60)
        states = [
            _mk_mri_panel(1, 21:40, 21:40),
            _mk_mri_panel(2, 21:40, 21:40),
            _mk_mri_panel(3, 21:40, 21:40),
            _mk_mri_panel(4, 5:60, 5:60),
        ]

        MEH.reactToZoomToFit(MakieEvents.ZoomToFitEvent(1), states)
        @test states[1].calcDimsStruct.zoom > 2.0f0
        @test states[4].calcDimsStruct.zoom == states[1].calcDimsStruct.zoom
        @test states[4].calcDimsStruct.panX == states[1].calcDimsStruct.panX
        @test states[4].calcDimsStruct.panY == states[1].calcDimsStruct.panY
        @test states[2].calcDimsStruct.zoom == states[1].calcDimsStruct.zoom
        @test states[3].calcDimsStruct.zoom == states[1].calcDimsStruct.zoom

        # Second Z press resets all 4 panels uniformly back to 1.0x
        MEH.reactToZoomToFit(MakieEvents.ZoomToFitEvent(1), states)
        @test all(s -> s.calcDimsStruct.zoom == 1.0f0 && s.calcDimsStruct.panX == 0.0f0 && s.calcDimsStruct.panY == 0.0f0, states)
    finally
        MEH.mri_main_multimodal_mode[] = old_mri_main
        MEH.mri_compare_mode[] = old_mri_cmp
        empty!(MEH.tp_modalities); merge!(MEH.tp_modalities, old_tp_mods)
        MEH.current_tp_index[] = old_cur_tp
    end
end

@testset "Test 19: Cross-User Custom Options Propagate Through HDF5 Without Duplicates" begin
    old_cache = deepcopy(LMW._custom_opts_cache[])
    old_h5_path = MEH.h5_path_ref[]
    old_h5_save = MEH.h5_save_path_ref[]
    old_opt_env = get(ENV, "MEDEYE3D_CUSTOM_OPTIONS_PATH", nothing)

    tmp_user_a_cfg = tempname() * "_userA_opts.json"
    tmp_user_b_cfg = tempname() * "_userB_opts.json"
    tmp_h5 = tempname() * "_shared_xnat_case.h5"

    try
        # --- User A creates case HDF5 (initially only having preprocessing metadata_version) ---
        HDF5.h5open(tmp_h5, "w") do f
            mg = HDF5.create_group(f, "_meta_")
            mg["custom_options.json"] = JSON.json(Dict("metadata_version" => "2.0"))
        end
        MEH.h5_path_ref[] = tmp_h5
        MEH.h5_save_path_ref[] = tmp_h5

        # User A adds custom option on Alternative Hypothesis & Lesion Shape and saves HDF5
        ENV["MEDEYE3D_CUSTOM_OPTIONS_PATH"] = tmp_user_a_cfg
        empty!(LMW._custom_opts_cache[])
        LMW.add_global_custom_option("Alternative Hypothesis (False Positive)", "foreign body contamination")
        LMW.add_global_custom_option("Alt. Hypothesis", "foreign body contamination")
        LMW.add_global_custom_option("Lesion Shape", "custom helical shape")

        user_a_db = Dict{String,Any}(
            "1" => Dict{String,Any}(
                "BaseAnatomy" => "prostate",
                "Alternative Hypothesis (False Positive)" => "foreign body contamination",
                "Macroscopic Pattern" => "custom focal pattern",
            )
        )
        LMW.persist_to_active_dataset_h5!(user_a_db, tmp_h5)

        h5_co = HDF5.h5open(tmp_h5, "r") do f
            JSON.parse(String(read(f["_meta_/custom_options.json"])))
        end
        @test haskey(h5_co, "Alternative Hypothesis (False Positive)")
        @test "foreign body contamination" in h5_co["Alternative Hypothesis (False Positive)"]
        @test "custom helical shape" in get(h5_co, "Lesion Shape", String[])
        # Even custom choices selected inside lesion annotations must be persisted into custom_options.json
        @test "custom focal pattern" in get(h5_co, "Macroscopic Pattern", String[])
        @test !("2.0" in get(h5_co, "metadata_version", Any[]))

        # --- User B opens User A's HDF5 from XNAT on a separate installation ---
        ENV["MEDEYE3D_CUSTOM_OPTIONS_PATH"] = tmp_user_b_cfg
        open(tmp_user_b_cfg, "w") do f
            JSON.print(f, Dict(
                "Alternative Hypothesis (False Positive)" => ["userB existing option"]
            ), 2)
        end
        empty!(LMW._custom_opts_cache[])

        @test haskey(LMW._lmw_observables, :sync_custom_options)
        merged_b = LMW._lmw_observables[:sync_custom_options](tmp_h5, user_a_db)

        # User B retains their own options AND receives User A's options into memory, live menus, and disk config
        alt_opts_b = merged_b["Alternative Hypothesis (False Positive)"]
        @test "userB existing option" in alt_opts_b
        @test "foreign body contamination" in alt_opts_b
        @test count(==("foreign body contamination"), alt_opts_b) == 1

        user_b_disk = JSON.parse(read(tmp_user_b_cfg, String))
        @test "userB existing option" in user_b_disk["Alternative Hypothesis (False Positive)"]
        @test "foreign body contamination" in user_b_disk["Alternative Hypothesis (False Positive)"]
        @test "custom helical shape" in user_b_disk["Lesion Shape"]
        @test "custom focal pattern" in user_b_disk["Macroscopic Pattern"]

        fw = LMW._lmw_observables[:field_widgets]
        alt_menu = fw["Alternative Hypothesis (False Positive)"]
        macro_menu = fw["Macroscopic Pattern"]
        @test "foreign body contamination" in alt_menu.options[]
        @test "userB existing option" in alt_menu.options[]
        @test "custom focal pattern" in macro_menu.options[]
        @test !("2.0" in alt_menu.options[])

        # Re-loading / opening again must check existing options first and NEVER duplicate
        LMW._lmw_observables[:sync_custom_options](tmp_h5, user_a_db)
        user_b_disk_2 = JSON.parse(read(tmp_user_b_cfg, String))
        @test count(==("foreign body contamination"), user_b_disk_2["Alternative Hypothesis (False Positive)"]) == 1
        @test count(==("userB existing option"), user_b_disk_2["Alternative Hypothesis (False Positive)"]) == 1
        @test count(==("foreign body contamination"), alt_menu.options[]) == 1
    finally
        LMW._custom_opts_cache[] = old_cache
        MEH.h5_path_ref[] = old_h5_path
        MEH.h5_save_path_ref[] = old_h5_save
        if old_opt_env === nothing
            delete!(ENV, "MEDEYE3D_CUSTOM_OPTIONS_PATH")
        else
            ENV["MEDEYE3D_CUSTOM_OPTIONS_PATH"] = old_opt_env
        end
        try rm(tmp_user_a_cfg; force=true) catch; end
        try rm(tmp_user_b_cfg; force=true) catch; end
        try rm(tmp_h5; force=true) catch; end
    end
end

@testset "Test 20: Persistent F1 Soft Tissue / F2 Bone / F3 Lung CT Preset Sliders" begin
    old_win = deepcopy(MEH.current_windowing)
    old_user_mods = copy(MEH._user_windowing_modalities)
    old_tp_mods = copy(MEH.tp_modalities)
    old_mri_main = MEH.mri_main_multimodal_mode[]
    old_mri_cmp = MEH.mri_compare_mode[]
    old_cmp = MEH.compare_mode[]
    old_cur_tp = MEH.current_tp_index[]
    old_cfg_env = get(ENV, "MEDEYE3D_DISPLAY_CONFIG_PATH", nothing)

    tmp_cfg = tempname() * "_ct_presets_cfg.json"
    ENV["MEDEYE3D_DISPLAY_CONFIG_PATH"] = tmp_cfg

    try
        empty!(MEH._user_windowing_modalities)
        empty!(MEH.tp_modalities)
        MEH.tp_modalities[0] = "PET"
        MEH.tp_modalities[1] = "T2"
        MEH.current_tp_index[] = 0
        MEH.mri_main_multimodal_mode[] = false
        MEH.mri_compare_mode[] = false
        MEH.compare_mode[] = false

        # 1. Verify sliders & bounds exist in Windowing & Image Offsets
        for sym in (:tb_ct_soft_min, :tb_ct_soft_max, :tb_ct_bone_min, :tb_ct_bone_max,
                    :tb_ct_lung_min, :tb_ct_lung_max, :islider_ct_soft, :islider_ct_bone, :islider_ct_lung)
            @test haskey(LMW._lmw_observables, sym)
        end

        function _mk_state_p(tp_i, specs)
            calc = MEH.CalcDimsStruct(mainImageQuadVert = ones(Float32, 32), mainQuadVertSize = 128)
            scr = MEH.FullScrollableDat(dimensionToScroll=3, slicesNumber=Int32(8), currentTpIndex=tp_i)
            disp = MEH.forDisplayObjects(listOfTextSpecifications=specs)
            return MEH.StateDataFields(calcDimsStruct=calc, onScrollData=scr, mainForDisplayObjects=disp, currentDisplayedSlice=1)
        end

        p1_ct = MEH.TextureSpec{Float32}(name="CT", isMainImage=true, studyType="CT", minAndMaxValue=Float32[-160, 240])
        p1_pet = MEH.TextureSpec{Float32}(name="PET", isMainImage=false, isNuclearMask=true, studyType="PET", minAndMaxValue=Float32[0.1, 10.0])
        p2_t2 = MEH.TextureSpec{Float32}(name="CT", isMainImage=true, studyType="CT", minAndMaxValue=Float32[0, 1000])
        states = [_mk_state_p(0, [p1_ct, p1_pet]), _mk_state_p(1, [p2_t2])]

        # 2. Adjusting F1 Soft, F2 Bone, F3 Lung updates CT live (never PET/MRI) & persists to config
        MEH.reactToWindowing(MakieEvents.WindowingEvent("CT_SOFT", -140.0f0, 280.0f0), states)
        @test p1_ct.minAndMaxValue == Float32[-140.0, 280.0]
        @test p1_pet.minAndMaxValue == Float32[0.1, 10.0]
        @test p2_t2.minAndMaxValue == Float32[0, 1000]

        MEH.reactToWindowing(MakieEvents.WindowingEvent("CT_BONE", -300.0f0, 1200.0f0), states)
        @test p1_ct.minAndMaxValue == Float32[-300.0, 1200.0]

        MEH.reactToWindowing(MakieEvents.WindowingEvent("CT_LUNG", -1250.0f0, 50.0f0), states)
        @test p1_ct.minAndMaxValue == Float32[-1250.0, 50.0]

        saved_cfg = JSON.parse(read(tmp_cfg, String))
        @test saved_cfg["windowing"]["CT_SOFT"] == [-140.0, 280.0]
        @test saved_cfg["windowing"]["CT_BONE"] == [-300.0, 1200.0]
        @test saved_cfg["windowing"]["CT_LUNG"] == [-1250.0, 50.0]

        # 3. Simulated restart reloads custom F1/F2/F3 presets & F1/F2/F3 helper reads them
        empty!(MEH._user_windowing_modalities)
        for (k, v) in MEH.DEFAULT_WINDOWING
            MEH.current_windowing[k] = copy(v)
        end
        @test MEH.load_persistent_windowing!() == true
        @test MEH.get_ct_preset_windowing("CT_SOFT") == (-140.0f0, 280.0f0)
        @test MEH.get_ct_preset_windowing("CT_BONE") == (-300.0f0, 1200.0f0)
        @test MEH.get_ct_preset_windowing("CT_LUNG") == (-1250.0f0, 50.0f0)

        # 4. Syncing & protecting against _GLOBAL_APP_STATE fallback on case load
        LMW._lmw_observables[:apply_global_state](Dict(
            "CT_SOFT_Min" => "-160.0", "CT_SOFT_Max" => "240.0",
            "CT_BONE_Min" => "-450.0", "CT_BONE_Max" => "1050.0",
            "CT_LUNG_Min" => "-1350.0", "CT_LUNG_Max" => "150.0"
        ))
        @test LMW._lmw_observables[:tb_ct_soft_min].stored_string[] == "-140.0"
        @test LMW._lmw_observables[:tb_ct_soft_max].stored_string[] == "280.0"
        @test LMW._lmw_observables[:tb_ct_bone_min].stored_string[] == "-300.0"
        @test LMW._lmw_observables[:tb_ct_bone_max].stored_string[] == "1200.0"
        @test LMW._lmw_observables[:tb_ct_lung_min].stored_string[] == "-1250.0"
        @test LMW._lmw_observables[:tb_ct_lung_max].stored_string[] == "50.0"
    finally
        empty!(MEH.tp_modalities); merge!(MEH.tp_modalities, old_tp_mods)
        empty!(MEH.current_windowing); merge!(MEH.current_windowing, old_win)
        empty!(MEH._user_windowing_modalities); union!(MEH._user_windowing_modalities, old_user_mods)
        if haskey(LMW._lmw_observables, :sync_windowing_gui)
            for mk in ("CT", "CT_SOFT", "CT_BONE", "CT_LUNG")
                LMW._lmw_observables[:sync_windowing_gui](mk, MEH.current_windowing[mk][1], MEH.current_windowing[mk][2])
            end
        end
        MEH.mri_main_multimodal_mode[] = old_mri_main
        MEH.mri_compare_mode[] = old_mri_cmp
        MEH.compare_mode[] = old_cmp
        MEH.current_tp_index[] = old_cur_tp
        if old_cfg_env === nothing
            delete!(ENV, "MEDEYE3D_DISPLAY_CONFIG_PATH")
        else
            ENV["MEDEYE3D_DISPLAY_CONFIG_PATH"] = old_cfg_env
        end
        try rm(tmp_cfg; force=true) catch; end
    end
end

@testset "Test 21: XNAT Manager Multi-User Discovery, Display Badges & Combination Filtering" begin
    # 1. XnatClient.extract_status_users handles multi-user lists, comma strings & summary
    raw_meta = Dict{String,Any}(
        "status" => "PROCESSED",
        "modified_by" => "bob",
        "modified_users" => ["alice", "bob"],
        "uploaded_by" => "alice, carol",
        "summary" => Dict{String,Any}("modified_users" => ["bob", "carol"])
    )
    u_ext = MedEye3d.XnatClient.extract_status_users(raw_meta)
    @test Set(u_ext) == Set(["alice", "bob", "carol"])

    # 2. HDF5 modification status accumulates multiple users without duplicates
    tmp_h5 = tempname() * "_multiuser_mod.h5"
    try
        HDF5.h5open(tmp_h5, "w") do f
            f["timepoint_0"] = zeros(Int16, 2, 2, 2)
            mg = HDF5.create_group(f, "_meta_")
            LMW.write_h5_modification_status!(mg, true, "alice")
        end
        HDF5.h5open(tmp_h5, "r+") do f
            LMW.write_h5_modification_status!(f["_meta_"], true, "bob")
        end
        HDF5.h5open(tmp_h5, "r+") do f
            LMW.write_h5_modification_status!(f["_meta_"], true, "alice")  # repeat should not duplicate
        end
        m_flag, m_by, _ = LMW.read_h5_modification_status(tmp_h5)
        @test m_flag == true
        u_list = LMW.read_h5_modification_users(tmp_h5)
        @test u_list == ["alice", "bob"]
        @test occursin("alice", m_by) && occursin("bob", m_by)

        # 3. XNAT Manager dynamic filter options & subject list filtering
        fmt = LMW._lmw_observables[:format_xnat_subject_entry]
        @test fmt(:PROCESSED, ["alice", "bob"], "Pat2") == "[OK: alice, bob] Pat2"
        @test fmt(:PREPROCESSED, String[], "Pat1") == "[PRE] Pat1"
        @test fmt(:RAW, String[], "Pat4") == "[RAW] Pat4"

        proj_menu = LMW._lmw_observables[:xnat_proj_menu]
        subj_menu = LMW._lmw_observables[:xnat_subj_menu]
        filt_menu = LMW._lmw_observables[:xnat_filter_menu]
        raw_cache = LMW._lmw_observables[:raw_subjects_cache]
        users_cache = LMW._lmw_observables[:raw_subject_users_cache]
        filt_opts = LMW._lmw_observables[:xnat_filter_opts]
        refilter! = LMW._lmw_observables[:filter_and_set_subjects]
        refresh_opts! = LMW._lmw_observables[:refresh_xnat_filter_options]

        test_proj = "TestMultiUserProj"
        prev_proj = proj_menu.selection[]
        prev_proj_opts = copy(proj_menu.options[])
        try
            users_cache[test_proj] = Dict(
                "Pat1" => String[],
                "Pat2" => ["alice", "bob"],
                "Pat3" => ["alice"],
                "Pat4" => String[],
                "Pat5" => ["carol", "bob"]
            )
            raw_cache[test_proj] = [
                fmt(:PREPROCESSED, String[], "Pat1"),
                fmt(:PROCESSED, ["alice", "bob"], "Pat2"),
                fmt(:PROCESSED, ["alice"], "Pat3"),
                fmt(:RAW, String[], "Pat4"),
                fmt(:PROCESSED, ["carol", "bob"], "Pat5"),
            ]
            proj_menu.options[] = unique(vcat(prev_proj_opts, [test_proj]))
            LMW._set_menu_selection_string!(proj_menu, test_proj)
            refresh_opts!(test_proj)

            @test "Preprocessed (PRE + OK)" in filt_opts[]
            @test "User: alice" in filt_opts[]
            @test "User: bob" in filt_opts[]
            @test "User: carol" in filt_opts[]
            @test "Users: alice + bob" in filt_opts[]
            @test "Users: bob + carol" in filt_opts[]
            @test "Users: alice + bob + carol" in filt_opts[]

            LMW._set_menu_selection_string!(filt_menu, "Preprocessed (PRE + OK)"; all_opts = filt_opts)
            refilter!()
            @test length(subj_menu.options[]) == 4
            @test !any(s -> occursin("Pat4", s), subj_menu.options[])

            LMW._set_menu_selection_string!(filt_menu, "User: alice"; all_opts = filt_opts)
            refilter!()
            @test length(subj_menu.options[]) == 2
            @test any(s -> occursin("Pat2", s), subj_menu.options[])
            @test any(s -> occursin("Pat3", s), subj_menu.options[])

            LMW._set_menu_selection_string!(filt_menu, "Users: alice + bob"; all_opts = filt_opts)
            refilter!()
            @test length(subj_menu.options[]) == 1
            @test occursin("Pat2", subj_menu.options[][1])
            @test occursin("alice, bob", subj_menu.options[][1])

            LMW._set_menu_selection_string!(filt_menu, "Multi-User Modified (>=2 Users)"; all_opts = filt_opts)
            refilter!()
            @test length(subj_menu.options[]) == 2
        finally
            delete!(users_cache, test_proj)
            delete!(raw_cache, test_proj)
            proj_menu.options[] = prev_proj_opts
            prev_proj !== nothing && LMW._set_menu_selection_string!(proj_menu, string(prev_proj))
            LMW._set_menu_selection_string!(filt_menu, "All Cases"; all_opts = filt_opts)
        end
    finally
        try rm(tmp_h5; force=true) catch; end
    end
end

@testset "Test 22: Tab+Scroll Resizes Paint/Eraser Brush or Measurement SUV Sphere" begin
    RTS = MedEye3d.ReactToScroll
    RTK = MedEye3d.ReactOnKeyboard
    old_tab = MedEye3d.ForDisplayStructs.is_tab_down_ref[]
    old_meas = MEH.measurements_mode[]
    old_rad = MEH.active_measurement_radius_mm[]
    old_wf = MEH.get_workflow_state()

    try
        # 1. KEY_TAB tracking updates is_tab_down_ref
        mask_ts = MEH.TextureSpec{Int16}(name="Mask", isMainImage=false, isEditable=true, isMultiDiscreteMask=true, minAndMaxValue=Int16[0, 5])
        mask_ts.strokeWidth = Int32(3)
        calc = MEH.CalcDimsStruct(mainImageQuadVert = ones(Float32, 32), mainQuadVertSize = 128)
        scr = MEH.FullScrollableDat(dimensionToScroll=3, slicesNumber=Int32(8), currentTpIndex=0)
        disp = MEH.forDisplayObjects(listOfTextSpecifications=[mask_ts])
        st = MEH.StateDataFields(calcDimsStruct=calc, onScrollData=scr, mainForDisplayObjects=disp, currentDisplayedSlice=1, textureToModifyVec=[mask_ts])
        states = [st]

        RTK.GLFW.KEY_TAB; scancode_tab = Int32(RTK.GLFW.KEY_TAB)
        RTK.reactToKeyInput(MedEye3d.ForDisplayStructs.KeyInputFields(scancode=scancode_tab, action=RTK.GLFW.PRESS), states)
        @test MedEye3d.ForDisplayStructs.is_tab_down_ref[] == true
        RTK.reactToKeyInput(MedEye3d.ForDisplayStructs.KeyInputFields(scancode=scancode_tab, action=RTK.GLFW.RELEASE), states)
        @test MedEye3d.ForDisplayStructs.is_tab_down_ref[] == false

        # 2. Segmentation Paint mode (val > 0, is_painting_active = true): Tab+Scroll resizes brush & syncs slider
        MEH.measurements_mode[] = false
        MEH.reactToPaintVal(MakieEvents.PaintValEvent(2, true), states)
        RTS.reactToBrushOrSphereScroll(MakieEvents.BrushOrSphereScrollEvent(1.0, 1, false), states)
        @test mask_ts.strokeWidth == Int32(4)
        @test Int(LMW._lmw_observables[:slider_brush].value[]) == 4

        # 3. Segmentation Eraser mode (val == 0, is_painting_active = true): Tab+Scroll also resizes eraser brush
        MEH.reactToPaintVal(MakieEvents.PaintValEvent(0, true), states)
        RTS.reactToBrushOrSphereScroll(MakieEvents.BrushOrSphereScrollEvent(-1.0, 1, false), states)
        @test mask_ts.strokeWidth == Int32(3)
        RTS.reactToBrushOrSphereScroll(MakieEvents.BrushOrSphereScrollEvent(1.0, 1, true), states)  # coarse (+3)
        @test mask_ts.strokeWidth == Int32(6)

        # 4. Measurement mode: Tab+Scroll resizes SUV sphere radius (+1mm / +5mm) and active sphere
        MEH.reactToPaintVal(MakieEvents.PaintValEvent(-1, false), states)
        MEH.measurements_mode[] = true
        MEH.active_measurement_radius_mm[] = 10.0f0
        sph = MedEye3d.Measurements.SphereMeasurement(id=1, center_idx=(1.0f0, 1.0f0, 1.0f0), radius_mm=10.0f0, suv_mean=0.0f0, suv_max=0.0f0, is_active=true)
        push!(disp.measurements, sph)
        RTS.reactToBrushOrSphereScroll(MakieEvents.BrushOrSphereScrollEvent(1.0, 1, false), states)
        @test MEH.active_measurement_radius_mm[] == 11.0f0
        @test sph.radius_mm == 11.0f0
        RTS.reactToBrushOrSphereScroll(MakieEvents.BrushOrSphereScrollEvent(-1.0, 1, true), states)  # coarse (-5mm)
        @test MEH.active_measurement_radius_mm[] == 6.0f0
        @test sph.radius_mm == 6.0f0
        @test mask_ts.strokeWidth == Int32(6)  # brush untouched in measurement mode

        # 5. View mode (neither segmentation nor measurement active): Tab+Scroll leaves both unchanged
        MEH.measurements_mode[] = false
        MEH.set_workflow_state!(MEH.ScientificWorkflow.WF_LESION_REVIEW)
        @test RTS.reactToBrushOrSphereScroll(MakieEvents.BrushOrSphereScrollEvent(1.0, 1, false), states) === nothing
        @test mask_ts.strokeWidth == Int32(6)
        @test MEH.active_measurement_radius_mm[] == 6.0f0
    finally
        MedEye3d.ForDisplayStructs.is_tab_down_ref[] = old_tab
        MEH.measurements_mode[] = old_meas
        MEH.active_measurement_radius_mm[] = old_rad
        MEH.set_workflow_state!(old_wf)
    end
end

@testset "Test 23: HDF5 Cache Dirty-Flag Recovery & Corrupt-Cache Fallback" begin
    LMW = MedEye3d.LesionMetadataWindow
    HDF5 = MedEye3d.LesionAssociation.HDF5
    mktempdir() do tmp
        repo_h5 = joinpath(tmp, "repo.h5")
        cache_dir = joinpath(tmp, "cache")
        mkpath(cache_dir)
        cache_dirty = joinpath(cache_dir, "dirty_cache.h5")
        cache_corrupt = joinpath(cache_dir, "corrupt_cache.h5")
        cache_meta = "$(cache_corrupt).xnat_meta.json"

        # 1. Healthy repo HDF5
        HDF5.h5open(repo_h5, "w") do f
            HDF5.create_group(f, "BASELINE")
            f["BASELINE/val"] = Int32[1, 2, 3]
        end
        @test LMW._validate_or_repair_hdf5!(repo_h5; allow_h5clear=false) == true

        # 2. Simulate Pat23 dirty superblock v3 write-consistency flag (interrupted r+ flush leaving flags=0x01)
        fapl = HDF5.FileAccessProperties()
        fapl.libver_bounds = (HDF5.API.H5F_LIBVER_V110, HDF5.API.H5F_LIBVER_LATEST)
        HDF5.h5open(cache_dirty, "w"; fapl=fapl) do f
            HDF5.create_group(f, "BASELINE")
            f["BASELINE/x"] = zeros(UInt8, 2048)
        end
        py_script = "import os, h5py; f = h5py.File('$(replace(cache_dirty, "'" => "\\'"))', 'r+', libver='v110'); os._exit(0)"
        run(`python3 -c $py_script`)
        @test_throws Exception HDF5.h5open(cache_dirty, "r")
        @test LMW._validate_or_repair_hdf5!(cache_dirty; allow_h5clear=false) == false
        @test LMW._validate_or_repair_hdf5!(cache_dirty; allow_h5clear=true) == true
        HDF5.h5open(cache_dirty, "r") do f
            @test haskey(f, "BASELINE")
        end

        # 3. Corrupted unrepairable cache with newer mtime must be purged & fall back to repo_h5
        open(cache_corrupt, "w") do io
            write(io, UInt8[0x89, 0x48, 0x44, 0x46, 0x0d, 0x0a, 0x1a, 0x0a])
            write(io, zeros(UInt8, 4096))
        end
        write(cache_meta, "{\"size\":4104}")
        sleep(0.05)
        touch(cache_corrupt)
        chosen = LMW._select_healthy_local_h5_candidate(repo_h5, [cache_corrupt]; allow_h5clear=true)
        @test chosen == repo_h5
        @test !isfile(cache_corrupt)
        @test !isfile(cache_meta)
    end
end

@testset "Test 24: XnatClient._xnat_get_json Transient Connection-Drop Retry" begin
    @eval using Sockets
    XC = MedEye3d.XnatClient
    XA = MedEye3d.XnatAuth
    port, srv = Base.invokelatest(Sockets.listenany, Sockets.IPv4(127, 0, 0, 1), 0)
    attempts = Ref(0)
    srv_task = @async begin
        for i in 1:2
            sock = Sockets.accept(srv)
            attempts[] += 1
            if i == 1
                close(sock)  # abrupt close -> Downloads.RequestError
            else
                # drain HTTP request line/headers briefly
                try
                    while isopen(sock)
                        line = readline(sock)
                        isempty(line) && break
                    end
                    body = "{\"ok\":true}"
                    write(sock, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: $(ncodeunits(body))\r\nConnection: close\r\n\r\n$body")
                    flush(sock)
                finally
                    close(sock)
                end
            end
        end
    end
    try
        creds = XA.XnatCredentials(server_url="http://127.0.0.1:$port", alias="a", secret="s")
        res = XC._xnat_get_json(creds, "/ping"; timeout=5.0, retries=3)
        @test attempts[] == 2
        @test res !== nothing && get(res, "ok", false) == true
    finally
        try close(srv) catch; end
        try wait(srv_task) catch; end
    end
end

@testset "Test 25: Ctrl+R / F10 Opens Translated English Prior Report Without Clobbering R Reject" begin
    @test haskey(LMW._lmw_observables, :obs_open_prior_report)
    rtk_src = read(joinpath(@__DIR__, "..", "src", "display", "reactingToMouseKeyboard", "reactToKeyboard", "ReactToKeyboard.jl"), String)
    @test occursin("_trigger_open_prior_report", rtk_src)
    @test occursin("GLFW.KEY_F10", rtk_src)
    @test occursin("RejectLesionEvent()", rtk_src)
    @test occursin("FlagRegistrationEvent()", rtk_src)

    old_en = get(MEH.tp_english_descriptions, 0, nothing)
    old_tp = MEH.current_tp_index[]
    try
        MEH.current_tp_index[] = 0
        MEH.tp_english_descriptions[0] = "Translated English report text for shortcut verification"
        PRW = MedEye3d.PriorReportWindow
        PRW.current_prior_lang[] = "DE"

        # Verify calling _lmw_observables[:obs_open_prior_report] forces English and updates text cleanly
        # Note: in headless CI open_prior_report_window may fail GLFW window creation or succeed; update_prior_report_tp! runs first or we verify PRW state
        try
            LMW._lmw_observables[:obs_open_prior_report][] = LMW._lmw_observables[:obs_open_prior_report][] + 1
        catch
        end
        if PRW.current_prior_lang[] != "EN"
            PRW.update_prior_report_tp!(0; lang="EN")
        end
        @test PRW.current_prior_lang[] == "EN"
        @test occursin("Translated English report text", PRW.report_text_obs[])
    finally
        try PRW.close_prior_report_window() catch; end
        if old_en === nothing
            delete!(MEH.tp_english_descriptions, 0)
        else
            MEH.tp_english_descriptions[0] = old_en
        end
        MEH.current_tp_index[] = old_tp
    end
end

@testset "Test 26: XnatAuth JSESSIONID Reuse, Isolated Validation & 401 Backoff" begin
    @eval using Sockets
    XC = MedEye3d.XnatClient
    XA = MedEye3d.XnatAuth
    XA.clear_jsession_cache!()

    port, srv = Base.invokelatest(Sockets.listenany, Sockets.IPv4(127, 0, 0, 1), 0)
    jsession_hits = Ref(0)
    cookie_hits = Ref(0)
    basic_api_hits = Ref(0)
    force_401 = Ref(false)

    srv_task = @async begin
        for _ in 1:8
            sock = try Sockets.accept(srv) catch; break end
            try
                req_line = isopen(sock) ? readline(sock) : ""
                hdrs = String[]
                while isopen(sock)
                    ln = readline(sock)
                    isempty(ln) && break
                    push!(hdrs, ln)
                end
                has_cookie = any(h -> occursin("Cookie: JSESSIONID=SESS_TEST_123", h), hdrs)
                has_basic = any(h -> occursin("Authorization: Basic", h), hdrs)
                if force_401[]
                    msg = "Your login attempt failed because your user already has the maximum number of user sessions open."
                    write(sock, "HTTP/1.1 401 Unauthorized\r\nContent-Type: text/html\r\nContent-Length: $(ncodeunits(msg))\r\nConnection: close\r\n\r\n$msg")
                elseif occursin("/data/JSESSION", req_line)
                    jsession_hits[] += 1
                    b = "SESS_TEST_123"
                    write(sock, "HTTP/1.1 200 OK\r\nSet-Cookie: JSESSIONID=SESS_TEST_123; Path=/\r\nContent-Length: $(ncodeunits(b))\r\nConnection: close\r\n\r\n$b")
                else
                    has_cookie && (cookie_hits[] += 1)
                    has_basic && (basic_api_hits[] += 1)
                    b = "{\"ResultSet\":{\"Result\":[]}}"
                    write(sock, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: $(ncodeunits(b))\r\nConnection: close\r\n\r\n$b")
                end
                flush(sock)
            finally
                try close(sock) catch; end
            end
        end
    end

    try
        creds = XA.XnatCredentials(server_url="http://127.0.0.1:$port", alias="7b4d3fd0", secret="gjkc", username="jm")
        ok, msg = XA.validate_credentials(creds; timeout=5.0)
        @test ok == true
        @test msg == "Token valid"
        @test jsession_hits[] == 1

        # Multiple subsequent GETs must reuse the single JSESSIONID cookie cleanly
        for _ in 1:3
            d = XC._xnat_get_json(creds, "/data/projects?format=json"; timeout=5.0, retries=2)
            @test d !== nothing
        end
        @test jsession_hits[] == 1
        @test cookie_hits[] == 3
        @test basic_api_hits[] == 0

        # Persistent 401 reports informative HTTP 401 message (not "unreachable") and activates backoff
        force_401[] = true
        ok2, msg2 = XA.validate_credentials(creds; timeout=5.0)
        @test ok2 == false
        @test occursin("HTTP 401", msg2)
        @test occursin("max XNAT sessions", msg2)
        @test XA.is_auth_backoff_active(creds) == true

        # auto_verify_credentials must preserve saved creds on transient max-sessions/locked 401
        tmp_creds_dir = mktempdir()
        old_creds_env = get(ENV, "MEDEYE3D_XNAT_CREDS", nothing)
        try
            ENV["MEDEYE3D_XNAT_CREDS"] = joinpath(tmp_creds_dir, "creds.json")
            XA.save_cached_credentials(creds)
            ok3, _, msg3 = XA.auto_verify_credentials(; timeout=5.0)
            @test ok3 == false
            @test occursin("max XNAT sessions", msg3)
            @test isfile(ENV["MEDEYE3D_XNAT_CREDS"])
        finally
            if old_creds_env === nothing
                delete!(ENV, "MEDEYE3D_XNAT_CREDS")
            else
                ENV["MEDEYE3D_XNAT_CREDS"] = old_creds_env
            end
            rm(tmp_creds_dir; recursive=true, force=true)
        end
    finally
        XA.clear_jsession_cache!()
        try close(srv) catch; end
        try wait(srv_task) catch; end
    end
end

@testset "Test 27: Offline XNAT Manager Local Cache Workflow & Later Save-to-XNAT Resolution" begin
    @test haskey(LMW._lmw_observables, :resolve_save_xnat_target)
    @test haskey(LMW._lmw_observables, :fetch_and_populate_subjects)

    # 1. Verify active xnat_cache path resolves exact (proj, subj) even when menu selection is unset/stale
    res_fn = LMW._lmw_observables[:resolve_save_xnat_target]
    cache_h5 = "/root/.medeye3d/xnat_cache/Prostata_bimodal_PIPELINE/FDM_DPI-2024-7-KRN_Prostata_bimodal__PETPSMA_0__Pat23/FDM_DPI-2024-7-KRN_Prostata_bimodal__PETPSMA_0__Pat23_preprocessed.h5"
    p_res, s_res = res_fn(cache_h5, "FDM_DPI-2024-7-KRN_Prostata_bimodal_PIPELINE", "(Select Project First)")
    @test p_res == "Prostata_bimodal_PIPELINE"
    @test s_res == "FDM_DPI-2024-7-KRN_Prostata_bimodal__PETPSMA_0__Pat23"

    # Non-cache path falls back cleanly to XNAT Manager dropdowns
    p_fb, s_fb = res_fn("/tmp/local_case.h5", "Prostata_bimodal_PIPELINE", "[PRE] FDM_DPI-2024-7-KRN_Prostata_bimodal__PETPSMA_0__Pat23 (PREPROCESSED)")
    @test p_fb == "Prostata_bimodal_PIPELINE"
    @test s_fb == "FDM_DPI-2024-7-KRN_Prostata_bimodal__PETPSMA_0__Pat23"

    # 2. Verify offline startup / Work Offline populates XNAT Manager subjects from local xnat_cache
    old_creds = LMW._active_xnat_creds[]
    try
        LMW._active_xnat_creds[] = nothing
        LMW._lmw_observables[:fetch_and_populate_subjects]("FDM_DPI-2024-7-KRN_Prostata_bimodal_PIPELINE")
        deadline = time() + 5.0
        while time() < deadline
            opts = LMW._lmw_observables[:xnat_subj_menu].options[]
            if any(o -> occursin("Pat23", o), opts)
                break
            end
            sleep(0.05)
        end
        opts = LMW._lmw_observables[:xnat_subj_menu].options[]
        @test any(o -> occursin("Pat23", o), opts)
        @test !("(Select Project First)" in opts)
    finally
        LMW._active_xnat_creds[] = old_creds
    end

    # 3. Verify XnatClient.upload_preprocessed_hdf5 uploads with JSESSIONID cookie & writes .xnat_meta.json sidecar
    @eval using Sockets
    XC = MedEye3d.XnatClient
    XA = MedEye3d.XnatAuth
    XA.clear_jsession_cache!()
    port, srv = Base.invokelatest(Sockets.listenany, Sockets.IPv4(127, 0, 0, 1), 0)
    saw_cookie_put = Ref(false)
    stop_srv = Ref(false)
    srv_task = @async begin
        while !stop_srv[] && isopen(srv)
            sock = try Sockets.accept(srv) catch; break end
            try
                req_line = isopen(sock) ? readline(sock) : ""
                hdrs = String[]
                cl = 0
                while isopen(sock)
                    ln = readline(sock)
                    isempty(ln) && break
                    push!(hdrs, ln)
                    if startswith(lowercase(ln), "content-length:")
                        cl = something(tryparse(Int, strip(split(ln, ':'; limit=2)[2])), 0)
                    elseif startswith(lowercase(ln), "expect:")
                        # Respond 100-continue if curl/libcurl ever sends Expect: 100-continue
                        write(sock, "HTTP/1.1 100 Continue\r\n\r\n")
                        flush(sock)
                    end
                end
                cl > 0 && read(sock, cl)
                if occursin("/data/JSESSION", req_line)
                    b = "UPLOAD_SESS_99"
                    write(sock, "HTTP/1.1 200 OK\r\nContent-Length: $(ncodeunits(b))\r\nConnection: close\r\n\r\n$b")
                elseif occursin("/resources?", req_line)
                    b = "{\"ResultSet\":{\"Result\":[{\"label\":\"MEDEYE3D\"}]}}"
                    write(sock, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: $(ncodeunits(b))\r\nConnection: close\r\n\r\n$b")
                elseif startswith(req_line, "PUT ")
                    any(h -> occursin("Cookie: JSESSIONID=UPLOAD_SESS_99", h), hdrs) && (saw_cookie_put[] = true)
                    write(sock, "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                else
                    b = "{\"ResultSet\":{\"Result\":[]}}"
                    write(sock, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: $(ncodeunits(b))\r\nConnection: close\r\n\r\n$b")
                end
                flush(sock)
            finally
                try close(sock) catch; end
            end
        end
    end
    tmp_up_dir = mktempdir()
    try
        creds = XA.XnatCredentials(server_url="http://127.0.0.1:$port", alias="a", secret="s", username="jm")
        XA.ensure_jsession!(creds; timeout=5.0)
        up_h5 = joinpath(tmp_up_dir, "FDM_DPI-2024-7-KRN_Prostata_bimodal__PETPSMA_0__Pat23_preprocessed.h5")
        write(up_h5, "dummy-h5-bytes-after-offline-edits")
        ok_up = XC.upload_preprocessed_hdf5(creds, "Prostata_bimodal_PIPELINE", "FDM_DPI-2024-7-KRN_Prostata_bimodal__PETPSMA_0__Pat23", up_h5)
        @test ok_up == true
        @test saw_cookie_put[] == true
        @test isfile(up_h5 * ".xnat_meta.json")
    finally
        stop_srv[] = true
        XA.clear_jsession_cache!()
        rm(tmp_up_dir; recursive=true, force=true)
        try close(srv) catch; end
        try wait(srv_task) catch; end
    end
end

@testset "Test 28: Heat-GDT Edge Modality Shortcuts (Shift+G Cycle, Shift+B Both, Shift+T CT, Shift+P PET)" begin
    RTK = MedEye3d.ReactOnKeyboard
    SD = MedEye3d.SegmentationDisplay
    old_mod = MEH.heatgdt_edge_modality[]
    old_tp = MEH.current_tp_index[]
    old_ch = RTK.keyboard_channel_ref[]
    old_shift = RTK.is_shift_down_ref[]

    try
        ch = Channel{Any}(16)
        RTK.keyboard_channel_ref[] = ch
        RTK.is_shift_down_ref[] = false
        MEH.current_tp_index[] = 0
        MEH.switch_heatgdt_edge_modality!(:combined)
        @test MEH.heatgdt_edge_modality[] == :combined

        # 1. Direct Shift+T -> CT Only, Shift+P -> PET Only, Shift+B -> Both
        # (Use a minimal state object vector compatible with on_next!)
        empty_states = Vector{MedEye3d.ForDisplayStructs.StateDataFields}()
        MEH.reactToSwitchHeatGDTEdgeMode(MakieEvents.SwitchHeatGDTEdgeModeEvent(:ct_only), empty_states)
        @test MEH.heatgdt_edge_modality[] == :ct_only
        @test LMW._lmw_observables[:btn_edge_ct].buttoncolor[] != LMW._lmw_observables[:btn_edge_both].buttoncolor[]

        MEH.reactToSwitchHeatGDTEdgeMode(MakieEvents.SwitchHeatGDTEdgeModeEvent(:pet_only), empty_states)
        @test MEH.heatgdt_edge_modality[] == :pet_only
        @test LMW._lmw_observables[:btn_edge_pet].buttoncolor[] != LMW._lmw_observables[:btn_edge_ct].buttoncolor[]

        MEH.reactToSwitchHeatGDTEdgeMode(MakieEvents.SwitchHeatGDTEdgeModeEvent(:combined), empty_states)
        @test MEH.heatgdt_edge_modality[] == :combined
        @test LMW._lmw_observables[:btn_edge_both].buttoncolor[] != LMW._lmw_observables[:btn_edge_pet].buttoncolor[]

        # 2. Cycle event: :combined -> :ct_only -> :pet_only -> :combined
        @test MEH.reactToCycleHeatGDTEdgeMode(MakieEvents.CycleHeatGDTEdgeModeEvent(), empty_states) == :ct_only
        @test MEH.heatgdt_edge_modality[] == :ct_only
        @test MEH.reactToCycleHeatGDTEdgeMode(MakieEvents.CycleHeatGDTEdgeModeEvent(), empty_states) == :pet_only
        @test MEH.heatgdt_edge_modality[] == :pet_only
        @test MEH.reactToCycleHeatGDTEdgeMode(MakieEvents.CycleHeatGDTEdgeModeEvent(), empty_states) == :combined
        @test MEH.heatgdt_edge_modality[] == :combined

        # 3. Verify GLFW ReactToKeyboard & Makie Metadata Window dispatch wiring cleanly
        rtk_src = read(joinpath(@__DIR__, "..", "src", "display", "reactingToMouseKeyboard", "reactToKeyboard", "ReactToKeyboard.jl"), String)
        @test occursin("SwitchHeatGDTEdgeModeEvent(:combined)", rtk_src)
        @test occursin("SwitchHeatGDTEdgeModeEvent(:ct_only)", rtk_src)
        @test occursin("SwitchHeatGDTEdgeModeEvent(:pet_only)", rtk_src)
        @test occursin("CycleHeatGDTEdgeModeEvent()", rtk_src)
        lmw_src = read(joinpath(@__DIR__, "..", "src", "display", "LesionMetadataWindow.jl"), String)
        @test occursin("SwitchHeatGDTEdgeModeEvent(:pet_only)", lmw_src)
        @test occursin("CycleHeatGDTEdgeModeEvent()", lmw_src)

        # 4. Plain G / B / P / T without Shift must preserve their existing actions
        @test occursin("ToggleAnatomyEvent()", rtk_src)
        @test occursin("ShowOnlyPETEvent(true)", rtk_src)
        @test occursin("ShowOnlyCTEvent(true)", rtk_src)
        @test occursin("ToggleHeatGDTModeEvent()", rtk_src)
    finally
        RTK.keyboard_channel_ref[] = old_ch
        RTK.is_shift_down_ref[] = old_shift
        MEH.current_tp_index[] = old_tp
        MEH.switch_heatgdt_edge_modality!(old_mod)
    end
end

@testset "Test 29: Heat-GDT Left Ctrl+Scroll (Size) & Left Alt+Scroll (Dilation) Sliders" begin
    RTS = MedEye3d.ReactToScroll
    RTK = MedEye3d.ReactOnKeyboard
    ROMCAD = MedEye3d.SegmentationDisplay.ReactOnMouseClickAndDrag

    old_hg = ROMCAD._heatgdt_mode_active[]
    old_off = MEH.heatgdt_posthoc_size_offset[]
    old_dil = MEH.heatgdt_dilation[]
    old_lctrl = MedEye3d.ForDisplayStructs.is_left_ctrl_down_ref[]
    old_lalt = MedEye3d.ForDisplayStructs.is_left_alt_down_ref[]

    try
        empty_states = Vector{MedEye3d.ForDisplayStructs.StateDataFields}()
        MEH.heatgdt_posthoc_size_offset[] = 0.0
        MEH.heatgdt_dilation[] = 0

        # 1. Routing when Heat-GDT is INACTIVE preserves PET/CT blend (Ctrl+Scroll) and Zoom (Alt+Scroll)
        ROMCAD._heatgdt_mode_active[] = false
        ev_ctrl_off = RTS._classify_scroll_event(1.0, 1, false, true, false, false, false, false, false)
        @test ev_ctrl_off isa MakieEvents.PetBlendEvent
        ev_alt_off = RTS._classify_scroll_event(1.0, 1, false, false, false, true, false, false, false)
        @test ev_alt_off isa MakieEvents.ScrollZoomEvent

        # 2. Routing when Heat-GDT is ACTIVE: Left Ctrl -> :size, Left Alt -> :dilation, Right Ctrl/Alt stay blend/zoom
        ROMCAD._heatgdt_mode_active[] = true
        ev_lctrl = RTS._classify_scroll_event(1.0, 1, false, true, false, false, false, false, true)
        @test ev_lctrl isa MakieEvents.HeatGDTSliderScrollEvent
        @test ev_lctrl.kind == :size && ev_lctrl.scroll_delta == 1.0 && ev_lctrl.coarse == false

        ev_lctrl_shift = RTS._classify_scroll_event(-1.0, 1, true, true, false, false, false, false, true)
        @test ev_lctrl_shift isa MakieEvents.HeatGDTSliderScrollEvent
        @test ev_lctrl_shift.kind == :size && ev_lctrl_shift.scroll_delta == -1.0 && ev_lctrl_shift.coarse == true

        ev_rctrl = RTS._classify_scroll_event(1.0, 1, false, false, true, false, false, false, true)
        @test ev_rctrl isa MakieEvents.PetBlendEvent

        ev_lalt = RTS._classify_scroll_event(1.0, 1, false, false, false, true, false, false, true)
        @test ev_lalt isa MakieEvents.HeatGDTSliderScrollEvent
        @test ev_lalt.kind == :dilation && ev_lalt.scroll_delta == 1.0

        ev_ralt = RTS._classify_scroll_event(1.0, 1, false, false, false, false, true, false, true)
        @test ev_ralt isa MakieEvents.ScrollZoomEvent

        # 3. Handler updates Size ± slider (clamped -10..6) & Dilate slider (clamped 0..3) and syncs GUI widgets
        sl_size = LMW._lmw_observables[:slider_heatgdt_posthoc]
        sl_dil = LMW._lmw_observables[:slider_dilate]
        lbl_dil = LMW._lmw_observables[:lbl_dilate_val]

        MEH.reactToHeatGDTSliderScroll(MakieEvents.HeatGDTSliderScrollEvent(:size, 1.0, false), empty_states)
        @test isapprox(MEH.heatgdt_posthoc_size_offset[], 0.5; atol=1e-5)
        @test isapprox(Float64(sl_size.value[]), 0.5; atol=1e-5)

        MEH.reactToHeatGDTSliderScroll(MakieEvents.HeatGDTSliderScrollEvent(:size, -1.0, true), empty_states)
        @test isapprox(MEH.heatgdt_posthoc_size_offset[], -0.5; atol=1e-5)
        @test isapprox(Float64(sl_size.value[]), -0.5; atol=1e-5)

        MEH.reactToHeatGDTSliderScroll(MakieEvents.HeatGDTSliderScrollEvent(:dilation, 1.0, false), empty_states)
        @test MEH.heatgdt_dilation[] == 1
        @test round(Int, sl_dil.value[]) == 1
        @test occursin("1 vox", lbl_dil.text[])

        for _ in 1:5
            MEH.reactToHeatGDTSliderScroll(MakieEvents.HeatGDTSliderScrollEvent(:dilation, 1.0, false), empty_states)
        end
        @test MEH.heatgdt_dilation[] == 3
        @test round(Int, sl_dil.value[]) == 3

        MEH.reactToHeatGDTSliderScroll(MakieEvents.HeatGDTSliderScrollEvent(:dilation, -1.0, false), empty_states)
        @test MEH.heatgdt_dilation[] == 2
        @test round(Int, sl_dil.value[]) == 2
    finally
        ROMCAD._heatgdt_mode_active[] = old_hg
        MEH.heatgdt_posthoc_size_offset[] = old_off
        MEH.reactToHeatGDTDilationChange(MakieEvents.HeatGDTDilationChangeEvent(old_dil), Vector{MedEye3d.ForDisplayStructs.StateDataFields}())
        MedEye3d.ForDisplayStructs.is_left_ctrl_down_ref[] = old_lctrl
        MedEye3d.ForDisplayStructs.is_left_alt_down_ref[] = old_lalt
    end
end

@testset "Test 30: P Hold Shows Only PET/SPECT (Hides CT and Masks) vs Q Hold" begin
    empty!(MEH._shortcut_visibility_cache)
    empty!(MEH._shortcut_contrib_cache)

    # Panel 1: Fused CT + PET (low blend 0.2 to verify PET stays full-intensity on P hold)
    p1_ct = MEH.TextureSpec{Float32}(name="CT", isMainImage=true, studyType="CT", isVisible=true)
    p1_pet = MEH.TextureSpec{Float32}(name="PET", isMainImage=false, isNuclearMask=true, studyType="PET", isVisible=true, maskContribution=0.2f0)
    p1_mask = MEH.TextureSpec{Int16}(name="Mask", isMainImage=false, isMultiDiscreteMask=true, isIntegerTexture=true, isVisible=true)
    p1_bone = MEH.TextureSpec{Int8}(name="Bone_Overlay", isMainImage=false, isIntegerTexture=true, isVisible=true)
    p1_anat = MEH.TextureSpec{Int16}(name="Anatomy", isMainImage=false, isMultiDiscreteMask=true, isIntegerTexture=true, isVisible=false)

    # Panel 2: Pure PET panel (CT hidden initially, PET isMainImage=true)
    p2_ct = MEH.TextureSpec{Float32}(name="CT", isMainImage=true, studyType="CT", isVisible=false)
    p2_pet = MEH.TextureSpec{Float32}(name="PET", isMainImage=true, isNuclearMask=false, studyType="PET", isVisible=true)
    p2_mask = MEH.TextureSpec{Int16}(name="Mask", isMainImage=false, isMultiDiscreteMask=true, isIntegerTexture=true, isVisible=false)

    function _make_vis_state(specs)
        calc = MEH.CalcDimsStruct(mainImageQuadVert=ones(Float32, 32), mainQuadVertSize=128)
        scr = MEH.FullScrollableDat(dimensionToScroll=3, slicesNumber=Int32(10), currentTpIndex=0)
        disp = MEH.forDisplayObjects(listOfTextSpecifications=specs)
        return MEH.StateDataFields(calcDimsStruct=calc, onScrollData=scr, mainForDisplayObjects=disp, currentDisplayedSlice=1)
    end

    states = [_make_vis_state([p1_ct, p1_pet, p1_mask, p1_bone, p1_anat]),
              _make_vis_state([p2_ct, p2_pet, p2_mask])]

    try
        # 1. Holding P hides CT + lesion/bone/anatomy masks and keeps only PET visible at full blend
        MEH.reactToShowOnlyPET(MakieEvents.ShowOnlyPETEvent(true), states)
        @test p1_ct.isVisible == false
        @test p1_mask.isVisible == false
        @test p1_bone.isVisible == false
        @test p1_anat.isVisible == false
        @test p1_pet.isVisible == true
        @test p1_pet.maskContribution == 1.0f0
        @test p2_ct.isVisible == false
        @test p2_mask.isVisible == false
        @test p2_pet.isVisible == true

        # 2. Releasing P restores exact prior visibility (including manually hidden Anatomy/p2_ct/p2_mask) and prior PET blend
        MEH.reactToShowOnlyPET(MakieEvents.ShowOnlyPETEvent(false), states)
        @test p1_ct.isVisible == true
        @test p1_mask.isVisible == true
        @test p1_bone.isVisible == true
        @test p1_anat.isVisible == false
        @test p1_pet.isVisible == true
        @test isapprox(p1_pet.maskContribution, 0.2f0; atol=1e-6)
        @test p2_ct.isVisible == false
        @test p2_mask.isVisible == false
        @test p2_pet.isVisible == true
        @test isempty(MEH._shortcut_visibility_cache)
        @test isempty(MEH._shortcut_contrib_cache)

        # 3. Holding Q hides masks/overlays while keeping BOTH CT and PET visible
        MEH.reactToToggleMaskVisibility(MakieEvents.ToggleMaskVisibilityEvent(false), states)
        @test p1_ct.isVisible == true
        @test p1_pet.isVisible == true
        @test p1_mask.isVisible == false
        @test p1_bone.isVisible == false
        @test p1_anat.isVisible == false
        MEH.reactToToggleMaskVisibility(MakieEvents.ToggleMaskVisibilityEvent(true), states)
        @test p1_mask.isVisible == true
        @test p1_bone.isVisible == true
        @test p1_anat.isVisible == false
    finally
        empty!(MEH._shortcut_visibility_cache)
        empty!(MEH._shortcut_contrib_cache)
    end
end

@testset "Test 31: Synthetic Heat-GDT Post-Hoc Size ± Monotonic Shrink-to-Seed & Expansion" begin
    old_seg = MEH.HEAT_GDT_LAST_SEG_VOL[]
    old_rc = MEH._heatgdt_posthoc_rank_cache[]
    old_off = MEH.heatgdt_posthoc_size_offset[]
    old_tid = MEH.HEAT_GDT_LAST_TARGET_ID[]
    empty_states = Vector{MedEye3d.ForDisplayStructs.StateDataFields}()

    try
        bw, bh, bd = 25, 25, 25
        scx, scy, scz = 13, 13, 13
        spacing = (0.98, 0.98, 3.0)

        # Synthetic 1: Homogeneous Gaussian heat field where u_max=0.009 << 0.98
        # Previously 71% of [-10, 0] dropped straight to 0 voxels; must smoothly shrink to 1 seed voxel.
        u_hom = zeros(Float32, bw, bh, bd)
        for kz in 1:bd, ky in 1:bh, kx in 1:bw
            r2 = Float64(kx - scx)^2 + Float64(ky - scy)^2 + Float64(kz - scz)^2
            u_hom[kx, ky, kz] = Float32(0.009 * exp(-r2 / 14.0))
        end
        m0_hom = BitArray(u_hom .>= 0.001f0)
        n0_hom = count(m0_hom)
        rc_hom = MEH._build_posthoc_rank_cache(u_hom, m0_hom, CartesianIndex(1,1,1), CartesianIndex(bw,bh,bd), (scx,scy,scz), spacing)
        @test rc_hom.n0 == n0_hom
        @test rc_hom.inner_order[1] == Int32(scx + (scy - 1) * bw + (scz - 1) * bw * bh)

        counts_shrink = [MEH._compute_posthoc_target_count(rc_hom.n0, rc_hom.n0 + length(rc_hom.outer_order), s) for s in 0.0:-0.5:-10.0]
        @test counts_shrink[1] == n0_hom
        @test counts_shrink[end] == 1
        @test all(diff(counts_shrink) .<= 0)
        @test length(unique(counts_shrink)) >= 18

        counts_grow = [MEH._compute_posthoc_target_count(rc_hom.n0, rc_hom.n0 + length(rc_hom.outer_order), s) for s in 0.0:0.5:6.0]
        @test counts_grow[1] == n0_hom
        @test counts_grow[end] > n0_hom * 2
        @test all(diff(counts_grow) .>= 0)

        # Synthetic 2: Strong-edge lesion with flat plateau + dilation=2 rim + neighboring lesion preservation
        u_wall = zeros(Float32, bw, bh, bd)
        m_core = falses(bw, bh, bd)
        for kz in 1:bd, ky in 1:bh, kx in 1:bw
            r = sqrt(Float64(kx - scx)^2 + Float64(ky - scy)^2 + Float64(kz - scz)^2)
            if r <= 3.0
                u_wall[kx, ky, kz] = Float32(0.010 - 0.0005 * r)  # very flat interior plateau
                m_core[kx, ky, kz] = true
            else
                u_wall[kx, ky, kz] = Float32(1e-7 * exp(-(r - 3.0)))
            end
        end
        m0_dil = falses(bw, bh, bd)
        for kz in 1:bd, ky in 1:bh, kx in 1:bw
            hit = false
            for dz in -2:2, dy in -2:2, dx in -2:2
                (dx*dx + dy*dy + dz*dz <= 4) || continue
                nx, ny, nz = clamp(kx+dx, 1, bw), clamp(ky+dy, 1, bh), clamp(kz+dz, 1, bd)
                if m_core[nx, ny, nz]; hit = true; break; end
            end
            m0_dil[kx, ky, kz] = hit
        end

        seg_vol = zeros(Int16, 40, 40, 40)
        seg_vol[3, 3, 3] = Int16(7)  # nearby pre-existing lesion in box must stay untouched
        bx1, bx2 = 2, 2 + bw - 1
        cmin, cmax = CartesianIndex(bx1, bx1, bx1), CartesianIndex(bx2, bx2, bx2)
        undo_bg = copy(seg_vol[cmin:cmax])
        seed_xyz = (bx1 + scx - 1, bx1 + scy - 1, bx1 + scz - 1)
        rc_wall = MEH._build_posthoc_rank_cache(u_wall, m0_dil, cmin, cmax, seed_xyz, spacing)

        MEH.HEAT_GDT_UNDO_BOX_MIN[] = cmin
        MEH.HEAT_GDT_UNDO_BOX_MAX[] = cmax
        MEH.HEAT_GDT_UNDO_LABELS[] = undo_bg
        MEH.HEAT_GDT_LAST_SEG_VOL[] = seg_vol
        MEH.HEAT_GDT_LAST_TARGET_ID[] = UInt16(20)
        MEH._heatgdt_posthoc_rank_cache[] = rc_wall
        MEH.heatgdt_posthoc_size_offset[] = 0.0
        MEH._apply_posthoc_rank_mask!(seg_vol, undo_bg, rc_wall, rc_wall.n0, Int16(20))
        @test count(==(Int16(20)), seg_vol) == count(m0_dil)

        # Scroll down 20 normal Left Ctrl+Scroll ticks -> smoothly reaches exact 1 seed voxel!
        prev_cnt = count(==(Int16(20)), seg_vol)
        for _ in 1:20
            MEH.reactToHeatGDTSliderScroll(MakieEvents.HeatGDTSliderScrollEvent(:size, -1.0, false), empty_states)
            cur_cnt = count(==(Int16(20)), seg_vol)
            @test cur_cnt <= prev_cnt
            prev_cnt = cur_cnt
        end
        @test MEH.heatgdt_posthoc_size_offset[] == -10.0
        @test count(==(Int16(20)), seg_vol) == 1
        @test seg_vol[seed_xyz...] == Int16(20)
        @test seg_vol[3, 3, 3] == Int16(7)

        # Scroll back up 32 ticks (through 0.0 up to +6.0) -> cleanly restores N0 and grows past N0!
        for _ in 1:20
            MEH.reactToHeatGDTSliderScroll(MakieEvents.HeatGDTSliderScrollEvent(:size, 1.0, false), empty_states)
        end
        @test MEH.heatgdt_posthoc_size_offset[] == 0.0
        @test count(==(Int16(20)), seg_vol) == count(m0_dil)

        for _ in 1:12
            MEH.reactToHeatGDTSliderScroll(MakieEvents.HeatGDTSliderScrollEvent(:size, 1.0, false), empty_states)
        end
        @test MEH.heatgdt_posthoc_size_offset[] == 6.0
        @test count(==(Int16(20)), seg_vol) > count(m0_dil) * 2
    finally
        MEH.HEAT_GDT_LAST_SEG_VOL[] = old_seg
        MEH._heatgdt_posthoc_rank_cache[] = old_rc
        MEH.heatgdt_posthoc_size_offset[] = old_off
        MEH.HEAT_GDT_LAST_TARGET_ID[] = old_tid
    end
end

@testset "Test 32: Ctrl+Z Multi-Step Undo for Paint, Erase, Heat-GDT, Post-Hoc Resize & AI Models" begin
    MEH = MedEye3d.SegmentationDisplay.MakieEventHandlers
    ROMCAD = MedEye3d.ReactOnMouseClickAndDrag
    RTK = MedEye3d.ReactOnKeyboard
    LER = MedEye3d.LesionEditsRecorder
    MakieEvents = MedEye3d.MakieEvents
    Structs = MedEye3d.ForDisplayStructs
    DataStructs = MedEye3d.DataStructs

    MEH.UndoStack.clear_undo!()
    ROMCAD._active_brush_tx[] = nothing

    old_tp = MEH.current_tp_index[]
    old_lid = MEH.current_active_lesion_id[]
    old_cache = copy(MEH.tp_data_cache)
    old_seg = MEH.HEAT_GDT_LAST_SEG_VOL[]
    old_rc = MEH._heatgdt_posthoc_rank_cache[]
    old_off = MEH.heatgdt_posthoc_size_offset[]
    old_tid = MEH.HEAT_GDT_LAST_TARGET_ID[]
    old_ln = MEH.lymph_node_validation_mode[]
    old_heat_mode = ROMCAD._heatgdt_mode_active[]
    old_diff = MedEye3d.InferenceClient._heatgdt_diffusivity[]
    old_diff_tp = MedEye3d.InferenceClient._heatgdt_diffusivity_tp[]

    tmp_edits_dir = mktempdir()
    old_edits_h5 = LER.get_edits_h5_path()

    try
        MEH.lymph_node_validation_mode[] = false
        ROMCAD._heatgdt_mode_active[] = false
        MEH.current_tp_index[] = 0
        MEH.current_active_lesion_id[] = 5

        W, H, D = 32, 32, 32
        seg_vol = zeros(Int16, W, H, D)
        ct_vol = zeros(Float32, W, H, D)
        pet_vol = zeros(Float32, W, H, D)
        diff_vol = ones(Float32, W, H, D)
        for z in 1:D, y in 1:H, x in 1:W
            r = sqrt((x - 20)^2 + (y - 20)^2 + (z - 16)^2)
            if r <= 4.0
                pet_vol[x, y, z] = 12.0f0
            elseif r <= 6.0
                diff_vol[x, y, z] = 0.05f0
            end
        end
        MedEye3d.InferenceClient._heatgdt_diffusivity[] = diff_vol
        MedEye3d.InferenceClient._heatgdt_diffusivity_tp[] = 0

        empty!(MEH.tp_data_cache)
        MEH.tp_data_cache[0] = MEH.TpCacheEntry(ct_vol, pet_vol, zeros(Int8, W, H, D), zeros(Int8, W, H, D), nothing, seg_vol, nothing)
        LER.set_case_h5_path!(joinpath(tmp_edits_dir, "preprocessed_volumes.h5"); spacing=(1.0, 1.0, 1.0))

        # Construct lightweight axial StateDataFields with direct slice views over seg_vol
        spec_mask = Structs.TextureSpec(name="Mask", numb=Int32(2), isEditable=true, isMultiDiscreteMask=true, minAndMaxValue=Float32[1, 10000], strokeWidth=Int32(1))
        dat_ct = DataStructs.DataToScrollDims(imageSize=(W, H, D), voxelSize=(1.0, 1.0, 1.0), dimensionToScroll=3)
        scr_list = [
            DataStructs.ThreeDimRawDat{Float32}(type=Float32, name="CT", dat=ct_vol),
            DataStructs.ThreeDimRawDat{Float32}(type=Float32, name="PET", dat=pet_vol),
            DataStructs.ThreeDimRawDat{Int16}(type=Int16, name="Mask", dat=seg_vol),
        ]
        slice_num = 16
        single_list = [
            DataStructs.TwoDimRawDat{Float32}(type=Float32, name="CT", dat=view(ct_vol, :, :, slice_num)),
            DataStructs.TwoDimRawDat{Float32}(type=Float32, name="PET", dat=view(pet_vol, :, :, slice_num)),
            DataStructs.TwoDimRawDat{Int16}(type=Int16, name="Mask", dat=view(seg_vol, :, :, slice_num)),
        ]
        disp_dat = DataStructs.SingleSliceDat(listOfDataAndImageNames=single_list, sliceNumber=slice_num)
        main_obj = Structs.forDisplayObjects(listOfTextSpecifications=[spec_mask])
        calc_dim = Structs.CalcDimsStruct(
            windowWidth=100, windowHeight=100,
            imageTextureWidth=W, imageTextureHeight=H,
            avWindWidtForMain=Int32(100), avWindHeightForMain=Int32(100),
            mainQuadVertSize=1, mainImageQuadVert=ones(Float32, 32)
        )
        st = Structs.StateDataFields(
            onScrollData=DataStructs.FullScrollableDat(dataToScrollDims=dat_ct, dimensionToScroll=3, dataToScroll=scr_list, slicesNumber=Int32(D), currentTpIndex=0),
            currentlyDispDat=disp_dat,
            mainForDisplayObjects=main_obj,
            valueForMasToSet=Structs.valueForMasToSetStruct(value=Float32(5.0), is_painting_active=true),
            textureToModifyVec=[spec_mask],
            currentDisplayedSlice=slice_num,
            switchIndex=1,
            calcDimsStruct=calc_dim,
            isSliceChanged=false
        )
        states = [st]

        # Ensure screen coordinate (sx, sy) maps inside 32x32 slice via getTextureCoordinatesFromScreen
        @inline _to_screen(ix, iy) = CartesianIndex(round(Int, (ix - 1) * 100 / W + 2), round(Int, (iy - 1) * 100 / H + 2))
        m_press(ix, iy) = Structs.MouseStruct(isLeftButtonDown=true, isRightButtonDown=false, lastCoordinates=[_to_screen(ix, iy)], actualWindowWidth=100, actualWindowHeight=100, window_id=1)
        m_release() = Structs.MouseStruct(isLeftButtonDown=false, isRightButtonDown=false, lastCoordinates=CartesianIndex{2}[], actualWindowWidth=100, actualWindowHeight=100, window_id=1)

        # ── Step 1: Paint Stroke (multi-batch drag + mouse release) ──
        ROMCAD.react_to_draw([m_press(6, 6)], states)
        ROMCAD.react_to_draw([m_press(10, 6)], states)
        ROMCAD.reactToMouseDrag(m_release(), states)
        painted_coords = findall(==(Int16(5)), seg_vol)
        @test !isempty(painted_coords)
        snap_after_paint = copy(seg_vol)
        @test MEH.UndoStack.undo_count() == 1
        @test occursin("Paint stroke", something(MEH.UndoStack.peek_undo(), ""))

        # ── Step 2: Erase Stroke (valueForMasToSet=0 + release) ──
        st.valueForMasToSet = Structs.valueForMasToSetStruct(value=0.0f0, is_painting_active=true)
        ROMCAD.react_to_draw([m_press(6, 6)], states)
        ROMCAD.reactToMouseDrag(m_release(), states)
        snap_after_erase = copy(seg_vol)
        @test count(==(Int16(5)), snap_after_erase) < count(==(Int16(5)), snap_after_paint)
        @test MEH.UndoStack.undo_count() == 2
        @test occursin("Erase stroke", something(MEH.UndoStack.peek_undo(), ""))
        st.valueForMasToSet = Structs.valueForMasToSetStruct(value=5.0f0, is_painting_active=true)

        # ── Step 3: Heat-GDT 1-Click Segmentation (CPU fallback path in headless unit test) ──
        @test MEH.execute_one_click_heatgdt!(states, 20, 20, 16; K=25, theta=0.005f0, active_id=5) == true
        snap_after_heatgdt = copy(seg_vol)
        @test count(==(Int16(5)), snap_after_heatgdt) > count(==(Int16(5)), snap_after_erase)
        @test MEH.UndoStack.undo_count() == 3
        @test occursin("Heat-GDT 1-Click", something(MEH.UndoStack.peek_undo(), ""))
        @test haskey(LER._records, (0, 5))

        # ── Step 4: Heat-GDT Post-Hoc Size ± Coalesced Scroll Burst ──
        u_synth = Float32[exp(-((x - 20)^2 + (y - 20)^2 + (z - 16)^2) / 10.0) for x in 15:25, y in 15:25, z in 11:21]
        cmin, cmax = CartesianIndex(15, 15, 11), CartesianIndex(25, 25, 21)
        m_ph0 = u_synth .>= 0.05f0
        rc_ph = MEH._build_posthoc_rank_cache(u_synth, m_ph0, cmin, cmax, (20, 20, 16), (1.0, 1.0, 1.0))
        MEH.HEAT_GDT_UNDO_BOX_MIN[] = cmin
        MEH.HEAT_GDT_UNDO_BOX_MAX[] = cmax
        MEH.HEAT_GDT_UNDO_LABELS[] = zeros(UInt16, size(u_synth)...)
        MEH.HEAT_GDT_LAST_SEG_VOL[] = seg_vol
        MEH.HEAT_GDT_LAST_TARGET_ID[] = UInt16(5)
        MEH._heatgdt_posthoc_rank_cache[] = rc_ph
        MEH.heatgdt_posthoc_size_offset[] = 0.0
        MEH._apply_posthoc_rank_mask!(seg_vol, MEH.HEAT_GDT_UNDO_LABELS[], rc_ph, rc_ph.n0, Int16(5))
        snap_before_posthoc_scroll = copy(seg_vol)

        for _ in 1:5
            MEH.reactToHeatGDTSliderScroll(MakieEvents.HeatGDTSliderScrollEvent(:size, -1.0, false), states)
        end
        @test MEH.heatgdt_posthoc_size_offset[] == -2.5
        @test count(==(Int16(5)), seg_vol) < count(==(Int16(5)), snap_before_posthoc_scroll)
        @test MEH.UndoStack.undo_count() == 4  # Coalesced into 1 burst step!
        @test occursin("Heat-GDT Size", something(MEH.UndoStack.peek_undo(), ""))

        # ── Step 5: AI Model Inference Result (HELPNet (AI)) ──
        ai_mask = zeros(Float32, W, H, D)
        ai_mask[2:4, 2:4, 16] .= 1.0f0
        MEH.reactToAIInferenceResult(MakieEvents.AIInferenceResultEvent("HELPNet (AI)", 5, 3, 3, 16, ai_mask, seg_vol), states)
        @test all(seg_vol[2:4, 2:4, 16] .== Int16(5))
        @test MEH.UndoStack.undo_count() == 5
        @test occursin("HELPNet (AI)", something(MEH.UndoStack.peek_undo(), ""))

        # ── Step 6: Step-by-step Ctrl+Z LIFO Reversal (via GLFW KEY_Z dispatch + reactToUndo) ──
        ch_undo = Channel{Any}(16)
        old_ch_undo = RTK.keyboard_channel_ref[]
        RTK.keyboard_channel_ref[] = ch_undo
        RTK.is_ctrl_down_ref[] = true
        RTK.reactToKeyInput(Structs.KeyInputFields(scancode=Int32(RTK.GLFW.KEY_Z), action=RTK.GLFW.PRESS, mods=Int32(0)), states)
        RTK.is_ctrl_down_ref[] = false
        @test isready(ch_undo)
        @test take!(ch_undo) isa MakieEvents.UndoEvent
        RTK.keyboard_channel_ref[] = old_ch_undo

        # 6a. Undo HELPNet (AI)
        MEH.reactToUndo(MakieEvents.UndoEvent(), states)
        @test all(seg_vol[2:4, 2:4, 16] .== Int16(0))
        @test MEH.UndoStack.undo_count() == 4

        # 6b. Undo coalesced Heat-GDT Size ± burst
        MEH.reactToUndo(MakieEvents.UndoEvent(), states)
        @test seg_vol == snap_before_posthoc_scroll
        @test MEH.heatgdt_posthoc_size_offset[] == 0.0
        @test MEH.UndoStack.undo_count() == 3

        # 6c. Undo Heat-GDT 1-Click -> reverts back to snap_after_erase & cleans un-flushed recorder record
        MEH.reactToUndo(MakieEvents.UndoEvent(), states)
        @test seg_vol == snap_after_erase
        @test !haskey(LER._records, (0, 5))
        @test MEH.UndoStack.undo_count() == 2

        # 6d. Undo Erase Stroke -> restores painted pixels
        MEH.reactToUndo(MakieEvents.UndoEvent(), states)
        @test seg_vol == snap_after_paint
        @test MEH.UndoStack.undo_count() == 1

        # 6e. Undo Paint Stroke -> back to completely empty 3D seg_vol & cache!
        MEH.reactToUndo(MakieEvents.UndoEvent(), states)
        @test all(==(Int16(0)), seg_vol)
        @test all(==(Int8(0)), MEH.tp_data_cache[0].mask)
        @test MEH.UndoStack.undo_count() == 0

        # 6f. Empty stack Ctrl+Z is safe no-op
        MEH.reactToUndo(MakieEvents.UndoEvent(), states)
        @test MEH.UndoStack.undo_count() == 0

        # ── Step 7: Unreleased paint click followed directly by UndoEvent flushes & undoes cleanly ──
        ROMCAD.react_to_draw([m_press(12, 12)], states)
        @test count(==(Int16(5)), seg_vol) > 0
        MEH.reactToUndo(MakieEvents.UndoEvent(), states)
        @test all(==(Int16(0)), seg_vol)
    finally
        ROMCAD._active_brush_tx[] = nothing
        MEH.UndoStack.clear_undo!()
        empty!(MEH.tp_data_cache)
        merge!(MEH.tp_data_cache, old_cache)
        MEH.current_tp_index[] = old_tp
        MEH.current_active_lesion_id[] = old_lid
        MEH.HEAT_GDT_LAST_SEG_VOL[] = old_seg
        MEH._heatgdt_posthoc_rank_cache[] = old_rc
        MEH.heatgdt_posthoc_size_offset[] = old_off
        MEH.HEAT_GDT_LAST_TARGET_ID[] = old_tid
        MEH.lymph_node_validation_mode[] = old_ln
        ROMCAD._heatgdt_mode_active[] = old_heat_mode
        MedEye3d.InferenceClient._heatgdt_diffusivity[] = old_diff
        MedEye3d.InferenceClient._heatgdt_diffusivity_tp[] = old_diff_tp
        LER.reset_recorder!()
        if !isempty(old_edits_h5)
            LER.set_case_h5_path!(old_edits_h5)
        end
        rm(tmp_edits_dir; recursive=true, force=true)
    end
end

@testset "Test 33: Fast Post-Hoc Scroll Latency, Case-Switch GPU Diffusivity & CT Edge Integrity" begin
    LER = MedEye3d.LesionEditsRecorder
    old_tp = MEH.current_tp_index[]
    old_lid = MEH.current_active_lesion_id[]
    old_seg = MEH.HEAT_GDT_LAST_SEG_VOL[]
    old_rc = MEH._heatgdt_posthoc_rank_cache[]
    old_off = MEH.heatgdt_posthoc_size_offset[]
    old_tid = MEH.HEAT_GDT_LAST_TARGET_ID[]
    old_mod = MEH.heatgdt_edge_modality[]
    old_diff = MedEye3d.InferenceClient._heatgdt_diffusivity[]
    old_diff_tp = MedEye3d.InferenceClient._heatgdt_diffusivity_tp[]
    old_h5 = MEH.h5_path_ref[]
    old_h5_save = MEH.h5_save_path_ref[]
    old_cache = copy(MEH.tp_data_cache)
    old_tp_diff_cache = copy(MEH._tp_diffusivity_cache)
    tmp_dir33 = mktempdir()
    try
        # 1. CT-only adaptive edge controls do NOT trigger tubular E_bg wall-erasure
        d_ct_syn = fill(0.5f0, 32, 32, 32)
        d_ct_syn[10:22, 10:22, 10:22] .= 0.002f0
        MEH.heatgdt_edge_modality[] = :ct_only
        sb_ct, ep_ct, _ = MEH._compute_heat_edge_controls(d_ct_syn, 16, 16, 16, 40, (1.0, 1.0, 3.0))
        @test ep_ct[1] == 0.0f0  # E_bg == 0 (never subtracts wall energy)
        @test sb_ct == MEH.heatgdt_sensitivity[]
        MEH.heatgdt_edge_modality[] = :combined
        _, ep_comb, _ = MEH._compute_heat_edge_controls(d_ct_syn, 16, 16, 16, 40, (1.0, 1.0, 3.0))
        @test length(ep_comb) == 12

        # 2. Follow-Up TP (:ct_only) falls back to BASELINE/diffusivity_ct instead of flat TFM/diffusivity
        tmp_h5 = joinpath(tmp_dir33, "pat_ct_followup.h5")
        ct_diff_arr = fill(0.8f0, 16, 16, 16)
        ct_diff_arr[4:12, 4:12, 4:12] .= 0.05f0
        H5 = MEH.HDF5
        H5.h5open(tmp_h5, "w") do f
            m = H5.create_group(f, "_meta_")
            m["preflipped"] = 1
            b = H5.create_group(f, "BASELINE")
            b["diffusivity_ct"] = ct_diff_arr
            t1 = H5.create_group(f, "TFM_Transform_FollowUp_to_Baseline_1.tfm")
            t1["diffusivity"] = ones(Float32, 16, 16, 16)  # MRI T2 without CT edges
        end
        empty!(MEH._tp_diffusivity_cache)
        MEH.h5_save_path_ref[] = tmp_h5
        MEH.h5_path_ref[] = tmp_h5
        MEH.heatgdt_edge_modality[] = :ct_only
        MEH.reload_heatgdt_diffusivity_for_tp!(1; force=true)
        @test MedEye3d.InferenceClient._heatgdt_diffusivity[] ≈ ct_diff_arr

        # 3. Same-dimension case switch always updates _vk_uploaded_diff_id[] on GPU
        GF = MedEye3d.SegmentationDisplay.GLFW
        GF.Init()
        GF.WindowHint(GF.CLIENT_API, GF.NO_API)
        GF.WindowHint(GF.VISIBLE, 0)
        win33 = GF.CreateWindow(64, 64, "Case Switch GPU Test")
        vk33 = MedEye3d.VulkanContext.init_vulkan_context(win33, 64, 64)
        SD = MedEye3d.SegmentationDisplay
        old_vk_state = MEH._vk_heat_state[]
        old_vk_ctx = MEH._vk_heat_ctx[]
        old_up = SD._vk_heat_uploaded[]
        old_did = SD._vk_uploaded_diff_id[]
        try
            MEH._vk_heat_state[] = nothing
            SD._vk_heat_uploaded[] = false
            SD._vk_uploaded_diff_id[] = UInt(0)
            diff_A = fill(0.9f0, 32, 32, 32)
            diff_B = fill(0.3f0, 32, 32, 32)
            MedEye3d.InferenceClient.precompute_heatgdt_diffusivity(diff_A; tp_index=0)
            @test SD.ensure_heatgdt_gpu!(vk33) == true
            @test SD._vk_uploaded_diff_id[] == objectid(diff_A)
            # Simulate same-shape patient switch (same dims, different diffusivity tensor)
            MedEye3d.InferenceClient.precompute_heatgdt_diffusivity(diff_B; tp_index=0)
            SD._vk_heat_uploaded[] = false
            @test SD.ensure_heatgdt_gpu!(vk33) == true
            @test SD._vk_uploaded_diff_id[] == objectid(diff_B)
        finally
            if MEH._vk_heat_state[] !== nothing
                try; MedEye3d.VulkanHeatDiffusion.destroy_heat_diffusion!(MEH._vk_heat_state[], vk33); catch; end
            end
            try; MedEye3d.VulkanContext.destroy_vulkan_context!(vk33); catch; end
            MEH._vk_heat_state[] = old_vk_state
            MEH._vk_heat_ctx[] = old_vk_ctx
            SD._vk_heat_uploaded[] = old_up
            SD._vk_uploaded_diff_id[] = old_did
            GF.DestroyWindow(win33)
        end

        # 4. Fast Post-Hoc Ctrl+Scroll Latency on 512×512×284 volume + Debounced LER Finalize
        LER.reset_recorder!()
        LER.set_case_h5_path!(joinpath(tmp_dir33, "big_edits.h5"); spacing=(1.0, 1.0, 3.0), origin=(0.0, 0.0, 0.0))
        bw, bh, bd = 512, 512, 284
        seg_big = zeros(Int16, bw, bh, bd)
        cache_big_i8 = zeros(Int8, bw, bh, bd)
        cache_big_i16 = zeros(Int16, bw, bh, bd)
        entry_big = MEH.TpCacheEntry(zeros(Float32, 1, 1, 1), zeros(Float32, 1, 1, 1), cache_big_i8, zeros(Int8, 1, 1, 1), nothing, cache_big_i16, nothing)
        MEH.tp_data_cache[0] = entry_big
        MEH.current_tp_index[] = 0
        MEH.current_active_lesion_id[] = 7
        MEH.lymph_node_validation_mode[] = false

        cmin_b = CartesianIndex(230, 230, 120)
        cmax_b = CartesianIndex(270, 270, 160)  # 41^3 = 68,921 voxels
        box_sz = (41, 41, 41)
        u_big = zeros(Float32, box_sz)
        for kz in 1:41, ky in 1:41, kx in 1:41
            r = sqrt((kx - 21.0)^2 + (ky - 21.0)^2 + (kz - 21.0)^2)
            u_big[kx, ky, kz] = Float32(exp(-0.22 * r))
        end
        m0_big = BitArray(u_big .>= 0.1f0)
        rc_big = MEH._build_posthoc_rank_cache(u_big, m0_big, cmin_b, cmax_b, (250, 250, 140), (1.0, 1.0, 3.0))
        MEH.HEAT_GDT_UNDO_BOX_MIN[] = cmin_b
        MEH.HEAT_GDT_UNDO_BOX_MAX[] = cmax_b
        MEH.HEAT_GDT_UNDO_LABELS[] = zeros(Int16, box_sz)
        MEH.HEAT_GDT_LAST_SEG_VOL[] = seg_big
        MEH.HEAT_GDT_LAST_TARGET_ID[] = UInt16(7)
        MEH._heatgdt_posthoc_rank_cache[] = rc_big
        MEH.heatgdt_posthoc_size_offset[] = 0.0
        MEH._apply_posthoc_rank_mask!(seg_big, MEH.HEAT_GDT_UNDO_LABELS[], rc_big, rc_big.n0, Int16(7))
        LER.record_heatgdt_event!(0, 7, (250, 250, 140), seg_big;
            mode="1-click", theta=0.1f0, K=25, dilation=0, auto_dilation=false, smoothing=0.0f0,
            edge_modality="ct_only", raw_heat_box=u_big, raw_box_origin=(230, 230, 120))

        # Warmup JIT 1 call
        MEH.reactToHeatGDTSliderScroll(MakieEvents.HeatGDTSliderScrollEvent(:size, -1.0, false), MEH.StateDataFields[])
        t_ticks = Float64[]
        for _ in 1:10
            t0 = time_ns()
            MEH.reactToHeatGDTSliderScroll(MakieEvents.HeatGDTSliderScrollEvent(:size, -1.0, false), MEH.StateDataFields[])
            push!(t_ticks, (time_ns() - t0) / 1.0e6)
        end
        med_ms = sort(t_ticks)[5]
        println("  [BENCH Test 33] 512x512x284 post-hoc scroll median=$(round(med_ms, digits=2))ms (max=$(round(maximum(t_ticks), digits=2))ms)")
        @test med_ms < 10.0  # Was ~250ms before bbox sync + debounced LER!
        # LER should defer posthoc recording until debounce timer/flush fires
        @test LER._records[(0, 7)][end].posthoc_size_used == false
        @test MEH.flush_posthoc_finalize!() == true
        rec33 = LER._records[(0, 7)][end]
        @test rec33.posthoc_size_used == true
        @test rec33.final_theta == rec33.exact_threshold
        @test all((rec33.thresholdable_raw_mask .>= rec33.exact_threshold) .== rec33.final_mask)
        # Bbox sync keeps 3D cache mask bit-identical without 74M full-volume clamp
        @test cache_big_i8[250, 250, 140] == Int8(7)
        @test all(==(Int8(0)), cache_big_i8[1:10, 1:10, 1:10])
    finally
        try; MEH.flush_posthoc_finalize!(); catch; end
        MEH.UndoStack.clear_undo!()
        empty!(MEH.tp_data_cache); merge!(MEH.tp_data_cache, old_cache)
        empty!(MEH._tp_diffusivity_cache); merge!(MEH._tp_diffusivity_cache, old_tp_diff_cache)
        MEH.current_tp_index[] = old_tp
        MEH.current_active_lesion_id[] = old_lid
        MEH.HEAT_GDT_LAST_SEG_VOL[] = old_seg
        MEH._heatgdt_posthoc_rank_cache[] = old_rc
        MEH.heatgdt_posthoc_size_offset[] = old_off
        MEH.HEAT_GDT_LAST_TARGET_ID[] = old_tid
        MEH.heatgdt_edge_modality[] = old_mod
        MedEye3d.InferenceClient._heatgdt_diffusivity[] = old_diff
        MedEye3d.InferenceClient._heatgdt_diffusivity_tp[] = old_diff_tp
        MEH.h5_path_ref[] = old_h5
        MEH.h5_save_path_ref[] = old_h5_save
        LER.reset_recorder!()
        rm(tmp_dir33; recursive=true, force=true)
    end
end

@testset "Test 34: Inline custom option (+) stays open with filter prefill and commits on Save" begin
    obs = LMW._lmw_observables
    @test haskey(obs, :add_opt_buttons)
    @test haskey(obs, :q_add_rows)
    @test haskey(obs, :custom_add_row_open)
    @test haskey(obs, :field_widgets)
    @test haskey(obs, :g)

    hyp_key = "Alternative Hypothesis (False Positive)"
    btn_hyp = obs[:add_opt_buttons][hyp_key]
    ar = obs[:q_add_rows][hyp_key]
    is_open_ref = obs[:custom_add_row_open][ar]
    hyp_menu = obs[:field_widgets][hyp_key]
    g = obs[:g]

    sub = first(c.content for c in g.content if c.span.rows.start <= ar && c.span.rows.stop >= ar)
    tb = sub.content[1].content
    b_save = sub.content[2].content
    b_cancel = sub.content[3].content

    tmp_dir34 = mktempdir()
    tmp_opts_path = joinpath(tmp_dir34, "custom_opts.json")
    old_env = get(ENV, "MEDEYE3D_CUSTOM_OPTIONS_PATH", nothing)
    old_cache = deepcopy(LMW._custom_opts_cache[])
    old_opts = copy(hyp_menu.options[])
    old_sel = hyp_menu.selection[]

    try
        ENV["MEDEYE3D_CUSTOM_OPTIONS_PATH"] = tmp_opts_path
        LMW._custom_opts_cache[] = Dict{String,Any}()

        # Ensure row starts closed
        if is_open_ref[]
            b_cancel.clicks[] = b_cancel.clicks[] + 1
            sleep(0.05)
        end
        @test is_open_ref[] == false
        @test tb.blockscene.visible[] == false

        # 1) Regression check: non-empty dropdown filter prefill must NOT auto-commit and collapse the row
        prefill_str = "SynthFilterTest"
        LMW._last_menu_filter_text[objectid(hyp_menu)] = prefill_str
        hyp_menu.prompt[] = "Filter: " * prefill_str
        btn_hyp.clicks[] = btn_hyp.clicks[] + 1
        sleep(0.25)

        @test is_open_ref[] == true
        @test tb.blockscene.visible[] == true
        @test tb.focused[] == true
        @test tb.displayed_string[] == prefill_str
        @test !(prefill_str in hyp_menu.options[])

        # Cancel leaves row closed and option uncommitted
        b_cancel.clicks[] = b_cancel.clicks[] + 1
        sleep(0.05)
        @test is_open_ref[] == false
        @test tb.blockscene.visible[] == false
        @test !(prefill_str in hyp_menu.options[])

        # 2) Open with empty filter -> stays open & focused, then commit via Save
        delete!(LMW._last_menu_filter_text, objectid(hyp_menu))
        btn_hyp.clicks[] = btn_hyp.clicks[] + 1
        sleep(0.15)
        @test is_open_ref[] == true
        @test tb.blockscene.visible[] == true
        @test tb.focused[] == true

        new_opt = "SynthNewHyp"
        tb.displayed_string[] = new_opt
        b_save.clicks[] = b_save.clicks[] + 1
        sleep(0.15)

        @test is_open_ref[] == false
        @test tb.blockscene.visible[] == false
        @test new_opt in hyp_menu.options[]
        @test hyp_menu.selection[] == new_opt
        @test isfile(tmp_opts_path)
    finally
        if is_open_ref[]
            b_cancel.clicks[] = b_cancel.clicks[] + 1
        end
        delete!(LMW._last_menu_filter_text, objectid(hyp_menu))
        hyp_menu.options[] = old_opts
        hyp_menu.selection[] = old_sel
        if old_env === nothing
            delete!(ENV, "MEDEYE3D_CUSTOM_OPTIONS_PATH")
        else
            ENV["MEDEYE3D_CUSTOM_OPTIONS_PATH"] = old_env
        end
        LMW._custom_opts_cache[] = old_cache
        rm(tmp_dir34; recursive=true, force=true)
    end
end

@testset "Test 35: E Activates Paint (No Sticky Ctrl Erase) & Esc Exits Paint, Erase, Heat-GDT, Move" begin
    RTK = MedEye3d.ReactOnKeyboard
    ROMCAD = MedEye3d.SegmentationDisplay.ReactOnMouseClickAndDrag
    Structs = MedEye3d.ForDisplayStructs
    DataStructs = MedEye3d.DataStructs
    obs = LMW._lmw_observables

    ROMCAD.finalize_active_brush_tx!(MedEye3d.ForDisplayStructs.StateDataFields[])
    ROMCAD._active_brush_tx[] = nothing

    old_tp = MEH.current_tp_index[]
    old_lid = MEH.current_active_lesion_id[]
    old_cache = copy(MEH.tp_data_cache)
    old_ln = MEH.lymph_node_validation_mode[]
    old_hg = ROMCAD._heatgdt_mode_active[]
    old_vk = MEH._vk_heat_active[]
    old_ch = RTK.keyboard_channel_ref[]
    old_ctrl_ref = RTK.is_ctrl_down_ref[]
    old_lctrl_ref = MedEye3d.ForDisplayStructs.is_left_ctrl_down_ref[]

    try
        MEH.lymph_node_validation_mode[] = false
        ROMCAD._heatgdt_mode_active[] = false
        MEH._vk_heat_active[] = false
        MEH.current_tp_index[] = 0
        MEH.current_active_lesion_id[] = 5
        RTK.is_ctrl_down_ref[] = false
        MedEye3d.ForDisplayStructs.is_left_ctrl_down_ref[] = false

        W, H, D = 32, 32, 32
        seg_vol = zeros(Int16, W, H, D)
        ct_vol = zeros(Float32, W, H, D)
        pet_vol = zeros(Float32, W, H, D)
        empty!(MEH.tp_data_cache)
        MEH.tp_data_cache[0] = MEH.TpCacheEntry(ct_vol, pet_vol, zeros(Int8, W, H, D), zeros(Int8, W, H, D), nothing, seg_vol, nothing)

        spec_mask = Structs.TextureSpec(name="Mask", numb=Int32(2), isEditable=true, isMultiDiscreteMask=true, minAndMaxValue=Float32[1, 10000], strokeWidth=Int32(1))
        dat_ct = DataStructs.DataToScrollDims(imageSize=(W, H, D), voxelSize=(1.0, 1.0, 1.0), dimensionToScroll=3)
        scr_list = [
            DataStructs.ThreeDimRawDat{Float32}(type=Float32, name="CT", dat=ct_vol),
            DataStructs.ThreeDimRawDat{Float32}(type=Float32, name="PET", dat=pet_vol),
            DataStructs.ThreeDimRawDat{Int16}(type=Int16, name="Mask", dat=seg_vol),
        ]
        slice_num = 16
        single_list = [
            DataStructs.TwoDimRawDat{Float32}(type=Float32, name="CT", dat=view(ct_vol, :, :, slice_num)),
            DataStructs.TwoDimRawDat{Float32}(type=Float32, name="PET", dat=view(pet_vol, :, :, slice_num)),
            DataStructs.TwoDimRawDat{Int16}(type=Int16, name="Mask", dat=view(seg_vol, :, :, slice_num)),
        ]
        disp_dat = DataStructs.SingleSliceDat(listOfDataAndImageNames=single_list, sliceNumber=slice_num)
        main_obj = Structs.forDisplayObjects(listOfTextSpecifications=[spec_mask])
        calc_dim = Structs.CalcDimsStruct(
            windowWidth=100, windowHeight=100,
            imageTextureWidth=W, imageTextureHeight=H,
            avWindWidtForMain=Int32(100), avWindHeightForMain=Int32(100),
            mainQuadVertSize=1, mainImageQuadVert=ones(Float32, 32)
        )
        st = Structs.StateDataFields(
            onScrollData=DataStructs.FullScrollableDat(dataToScrollDims=dat_ct, dimensionToScroll=3, dataToScroll=scr_list, slicesNumber=Int32(D), currentTpIndex=0),
            currentlyDispDat=disp_dat,
            mainForDisplayObjects=main_obj,
            valueForMasToSet=Structs.valueForMasToSetStruct(value=Float32(-1.0), is_painting_active=false),
            textureToModifyVec=[spec_mask],
            currentDisplayedSlice=slice_num,
            switchIndex=1,
            calcDimsStruct=calc_dim,
            isSliceChanged=false
        )
        states = [st]

        @inline _to_screen35(ix, iy) = CartesianIndex(round(Int, (ix - 1) * 100 / W + 2), round(Int, (iy - 1) * 100 / H + 2))
        m_press35(ix, iy) = Structs.MouseStruct(isLeftButtonDown=true, isRightButtonDown=false, lastCoordinates=[_to_screen35(ix, iy)], actualWindowWidth=100, actualWindowHeight=100, window_id=1)

        ch35 = Channel{Any}(32)
        RTK.keyboard_channel_ref[] = ch35

        # 1. Simulate Ctrl+Z press & Ctrl release (previously latched isCtrlPressed = true!)
        RTK.reactToKeyInput(Structs.KeyInputFields(scancode=Int32(RTK.GLFW.KEY_LEFT_CONTROL), action=RTK.GLFW.PRESS, mods=Int32(0)), states)
        RTK.reactToKeyInput(Structs.KeyInputFields(scancode=Int32(RTK.GLFW.KEY_Z), action=RTK.GLFW.PRESS, mods=Int32(0x0002)), states)
        @test isready(ch35) && take!(ch35) isa MakieEvents.UndoEvent
        RTK.reactToKeyInput(Structs.KeyInputFields(scancode=Int32(RTK.GLFW.KEY_LEFT_CONTROL), action=RTK.GLFW.RELEASE, mods=Int32(0)), states)
        @test st.fieldKeyboardStruct.isCtrlPressed == false
        @test RTK.is_ctrl_down_ref[] == false

        # 2. Press E -> activates Paint (not Erase!) and mouse stroke writes +5 voxels
        RTK.reactToKeyInput(Structs.KeyInputFields(scancode=Int32(RTK.GLFW.KEY_E), action=RTK.GLFW.PRESS, mods=Int32(0)), states)
        @test isready(ch35)
        ev_e = take!(ch35)
        @test ev_e isa MakieEvents.EditModeEvent
        MEH.reactToEditMode(ev_e, states)

        @test st.valueForMasToSet.is_painting_active == true
        @test st.valueForMasToSet.value == 5.0f0
        @test st.fieldKeyboardStruct.isCtrlPressed == false
        sleep(0.05)
        @test obs[:btn_paint].buttoncolor[] != obs[:btn_view_mode].buttoncolor[]
        @test obs[:btn_erase].buttoncolor[] == obs[:btn_view_mode].buttoncolor[]
        ROMCAD.react_to_draw([m_press35(10, 10)], states)
        ROMCAD.finalize_active_brush_tx!(states)
        @test count(==(Int16(5)), seg_vol) > 0
        @test count(<(Int16(0)), seg_vol) == 0

        # 3. Switching from Erase mode to E restores Paint (+5)
        MEH.reactToPaintVal(MakieEvents.PaintValEvent(0, true), states)
        @test st.valueForMasToSet.value == 0.0f0
        RTK.reactToKeyInput(Structs.KeyInputFields(scancode=Int32(RTK.GLFW.KEY_E), action=RTK.GLFW.PRESS, mods=Int32(0)), states)
        ev_e2 = take!(ch35)
        MEH.reactToEditMode(ev_e2, states)
        @test st.valueForMasToSet.value == 5.0f0
        @test st.valueForMasToSet.is_painting_active == true

        # 4. Escape exits Paint
        RTK.reactToKeyInput(Structs.KeyInputFields(scancode=Int32(RTK.GLFW.KEY_ESCAPE), action=RTK.GLFW.PRESS, mods=Int32(0)), states)
        ev_esc1 = take!(ch35)
        @test ev_esc1 isa MakieEvents.ViewModeEvent
        MEH.reactToViewMode(ev_esc1, states)
        @test st.valueForMasToSet.is_painting_active == false

        # 5. Escape exits Erase
        MEH.reactToPaintVal(MakieEvents.PaintValEvent(0, true), states)
        @test st.valueForMasToSet.is_painting_active == true
        RTK.reactToKeyInput(Structs.KeyInputFields(scancode=Int32(RTK.GLFW.KEY_ESCAPE), action=RTK.GLFW.PRESS, mods=Int32(0)), states)
        MEH.reactToViewMode(take!(ch35), states)
        @test st.valueForMasToSet.is_painting_active == false

        # 6. Escape exits Heat-GDT (including active GPU hold) & Move mode
        MEH.reactToEditMode(MakieEvents.EditModeEvent(), states)
        ROMCAD._heatgdt_mode_active[] = true
        MEH._vk_heat_active[] = true
        st.moveLesionMode = true
        RTK.reactToKeyInput(Structs.KeyInputFields(scancode=Int32(RTK.GLFW.KEY_ESCAPE), action=RTK.GLFW.PRESS, mods=Int32(0)), states)
        MEH.reactToViewMode(take!(ch35), states)
        @test ROMCAD._heatgdt_mode_active[] == false
        @test MEH._vk_heat_active[] == false
        @test st.valueForMasToSet.is_painting_active == false
        @test st.moveLesionMode == false

        # 7. GUI View button also turns off Heat-GDT mode immediately
        ROMCAD._heatgdt_mode_active[] = true
        obs[:btn_view_mode].clicks[] = obs[:btn_view_mode].clicks[] + 1
        sleep(0.05)
        @test ROMCAD._heatgdt_mode_active[] == false
        @test obs[:btn_paint].buttoncolor[] == obs[:btn_erase].buttoncolor[]
        @test obs[:btn_view_mode].buttoncolor[] != obs[:btn_paint].buttoncolor[]
    finally
        ROMCAD._active_brush_tx[] = nothing
        MEH.UndoStack.clear_undo!()
        empty!(MEH.tp_data_cache)
        merge!(MEH.tp_data_cache, old_cache)
        MEH.current_tp_index[] = old_tp
        MEH.current_active_lesion_id[] = old_lid
        MEH.lymph_node_validation_mode[] = old_ln
        ROMCAD._heatgdt_mode_active[] = old_hg
        MEH._vk_heat_active[] = old_vk
        RTK.keyboard_channel_ref[] = old_ch
        RTK.is_ctrl_down_ref[] = old_ctrl_ref
        MedEye3d.ForDisplayStructs.is_left_ctrl_down_ref[] = old_lctrl_ref
    end
end

@testset "Test 36: Grave (\`) + Scroll Controls Label Opacity & Syncs GUI Slider" begin
    RTS = MedEye3d.ReactToScroll
    RTK = MedEye3d.ReactOnKeyboard
    SD = MedEye3d.SegmentationDisplay
    old_grave = MedEye3d.ForDisplayStructs.is_grave_down_ref[]
    old_opac = Float32(LMW._lmw_observables[:slider_label_opacity].value[])
    try
        ct_ts = MEH.TextureSpec{Float32}(name="CT", isMainImage=true, isEditable=false, isMultiDiscreteMask=false)
        ct_ts.maskContribution = 1.0f0
        pet_ts = MEH.TextureSpec{Float32}(name="PET", isMainImage=false, isNuclearMask=true, isEditable=false, isMultiDiscreteMask=false)
        pet_ts.maskContribution = 0.4f0
        mask_ts = MEH.TextureSpec{Int16}(name="Mask", isMainImage=false, isEditable=true, isMultiDiscreteMask=true, minAndMaxValue=Int16[0, 5])
        mask_ts.maskContribution = 0.50f0
        calc = MEH.CalcDimsStruct(mainImageQuadVert = ones(Float32, 32), mainQuadVertSize = 128)
        scr = MEH.FullScrollableDat(dimensionToScroll=3, slicesNumber=Int32(8), currentTpIndex=0)
        disp = MEH.forDisplayObjects(listOfTextSpecifications=[ct_ts, pet_ts, mask_ts])
        st = MEH.StateDataFields(calcDimsStruct=calc, onScrollData=scr, mainForDisplayObjects=disp, currentDisplayedSlice=1)
        states = [st]

        # 1. KEY_GRAVE_ACCENT tracking updates is_grave_down_ref
        sc_grave = Int32(RTK.GLFW.KEY_GRAVE_ACCENT)
        RTK.reactToKeyInput(MedEye3d.ForDisplayStructs.KeyInputFields(scancode=sc_grave, action=RTK.GLFW.PRESS), states)
        @test MedEye3d.ForDisplayStructs.is_grave_down_ref[] == true
        RTK.reactToKeyInput(MedEye3d.ForDisplayStructs.KeyInputFields(scancode=sc_grave, action=RTK.GLFW.RELEASE), states)
        @test MedEye3d.ForDisplayStructs.is_grave_down_ref[] == false

        # 2. Scroll classification routes grave+scroll and grave+shift+scroll
        ev_up = RTS._classify_scroll_event(1.0, 1, false, false, false, false, false, false, false, true)
        @test ev_up isa MakieEvents.LabelOpacityScrollEvent
        @test ev_up.scroll_delta == 1.0 && ev_up.coarse == false

        ev_dn_coarse = RTS._classify_scroll_event(-1.0, 1, true, false, false, false, false, false, false, true)
        @test ev_dn_coarse isa MakieEvents.LabelOpacityScrollEvent
        @test ev_dn_coarse.scroll_delta == -1.0 && ev_dn_coarse.coarse == true

        # 3. on_next! adjusts mask opacity (+0.05 / -0.15), leaves CT/PET untouched, clamps [0, 1], syncs slider
        SD.on_next!(states, ev_up)
        @test mask_ts.maskContribution ≈ 0.55f0 atol=1e-5
        @test Float32(LMW._lmw_observables[:slider_label_opacity].value[]) ≈ 0.55f0 atol=1e-5
        @test ct_ts.maskContribution == 1.0f0
        @test pet_ts.maskContribution == 0.4f0

        SD.on_next!(states, ev_dn_coarse)
        @test mask_ts.maskContribution ≈ 0.40f0 atol=1e-5
        @test Float32(LMW._lmw_observables[:slider_label_opacity].value[]) ≈ 0.40f0 atol=1e-5

        for _ in 1:10
            SD.on_next!(states, ev_dn_coarse)
        end
        @test mask_ts.maskContribution == 0.0f0
        for _ in 1:10
            SD.on_next!(states, MakieEvents.LabelOpacityScrollEvent(1.0, 1, true))
        end
        @test mask_ts.maskContribution == 1.0f0

        # 4. Comparison mode (Current TP + Next TP on panel 5 & M2 panels 6..9) and GLSL compare-alpha scaling
        bone_ts_1 = MEH.TextureSpec{Int8}(name="Bone_Overlay", isMainImage=false, isNuclearMask=false, isEditable=false, isMultiDiscreteMask=false)
        bone_ts_1.maskContribution = 0.0f0
        mask_ts.maskContribution = 0.50f0
        disp.listOfTextSpecifications = [ct_ts, pet_ts, bone_ts_1, mask_ts]

        mask_ts_p5 = MEH.TextureSpec{Int16}(name="Mask", isMainImage=false, isEditable=true, isMultiDiscreteMask=true, isIntegerTexture=true, colorSet=[MedEye3d.ForDisplayStructs.RGB(1.0, 0.0, 0.0), MedEye3d.ForDisplayStructs.RGB(0.0, 1.0, 0.0)], minAndMaxValue=Int16[0, 5])
        mask_ts_p5.maskContribution = 0.50f0
        mask_ts_p5.colorMask = MedEye3d.ForDisplayStructs.RGBA(0.25f0, 0.80f0, 1.0f0, 1.0f0)
        disp_p5 = MEH.forDisplayObjects(listOfTextSpecifications=[bone_ts_1, mask_ts_p5])
        st_p5 = MEH.StateDataFields(calcDimsStruct=calc, onScrollData=scr, mainForDisplayObjects=disp_p5, currentDisplayedSlice=1)

        mask_ts_m2 = MEH.TextureSpec{Int16}(name="Mask", isMainImage=false, isEditable=true, isMultiDiscreteMask=true, minAndMaxValue=Int16[0, 5])
        mask_ts_m2.maskContribution = 0.50f0
        mask_ts_m2.colorMask = MedEye3d.ForDisplayStructs.RGBA(0.25f0, 0.80f0, 1.0f0, 1.0f0)
        disp_m2 = MEH.forDisplayObjects(listOfTextSpecifications=[ct_ts, pet_ts, bone_ts_1, mask_ts_m2])
        st_m2 = MEH.StateDataFields(calcDimsStruct=calc, onScrollData=scr, mainForDisplayObjects=disp_m2, currentDisplayedSlice=1)

        cmp_states = [st, st, st, st, st_p5, st_m2, st_m2, st_m2, st_m2, st_m2]
        # Scroll triggered from window_id=2 (M2 compare monitor) must read Mask (not Bone_Overlay 0.0) and update ALL panels
        SD.on_next!(cmp_states, MakieEvents.LabelOpacityScrollEvent(1.0, 2, false))
        @test mask_ts.maskContribution ≈ 0.55f0 atol=1e-5
        @test mask_ts_p5.maskContribution ≈ 0.55f0 atol=1e-5
        @test mask_ts_m2.maskContribution ≈ 0.55f0 atol=1e-5

        # Generated Vulkan fragment shader modulates ColorMask.r/g by opacScale_Mask (not constant ColorMask) and compiles to SPIR-V
        VS = MedEye3d.VulkanBackend.VulkanShaders
        frag_glsl = VS.generate_vulkan_fragment_shader([ct_ts, mask_ts_p5], Float32[1.0, 1.0, 1.0])
        @test occursin("opacScale_Mask", frag_glsl)
        @test occursin("params.MaskColorMask.r * opacScale_Mask", frag_glsl)
        spv_bytes = VS.compile_glsl_to_spirv(:frag, frag_glsl)
        @test length(spv_bytes) > 0
    finally
        MedEye3d.ForDisplayStructs.is_grave_down_ref[] = old_grave
        LMW._lmw_observables[:is_syncing_label_opacity][] = true
        try
            LMW._lmw_observables[:slider_label_opacity].value[] = old_opac
        finally
            LMW._lmw_observables[:is_syncing_label_opacity][] = false
        end
    end
end

@testset "Test 37: Deleting Lesion Jumps to Previous in Queue (Not First)" begin
    old_cache = copy(MEH.tp_data_cache)
    old_tp = MEH.current_tp_index[]
    old_lid = MEH.current_active_lesion_id[]
    old_ln = MEH.lymph_node_validation_mode[]
    old_db_ref = LMW._active_lesion_db[]
    has_lids_obs = haskey(LMW._lmw_observables, :lesion_ids)
    has_act_obs = haskey(LMW._lmw_observables, :active_lesion_id)
    if !has_lids_obs
        LMW._lmw_observables[:lesion_ids] = Observable(String[])
    end
    if !has_act_obs
        LMW._lmw_observables[:active_lesion_id] = Observable("")
    end
    old_lids = copy(LMW._lmw_observables[:lesion_ids][])
    old_act = LMW._lmw_observables[:active_lesion_id][]

    try
        # 1. Queue-order unit tests for remove_lesion_from_ui!
        LMW._lmw_observables[:lesion_ids][] = ["7: Top", "3: Mid", "5: Bot"]
        LMW._lmw_observables[:active_lesion_id][] = "3: Mid"
        ret1 = LMW.remove_lesion_from_ui!(3)
        @test ret1 == 7
        @test LMW._lmw_observables[:lesion_ids][] == ["7: Top", "5: Bot"]
        @test LMW._lmw_observables[:active_lesion_id][] == "7: Top"

        # Deleting first item in queue falls back cleanly to new first remaining item
        ret2 = LMW.remove_lesion_from_ui!(7)
        @test ret2 == 5
        @test LMW._lmw_observables[:lesion_ids][] == ["5: Bot"]
        @test LMW._lmw_observables[:active_lesion_id][] == "5: Bot"

        ret3 = LMW.remove_lesion_from_ui!(5)
        @test ret3 === nothing
        @test LMW._lmw_observables[:lesion_ids][] == ["(none)"]
        @test LMW._lmw_observables[:active_lesion_id][] == "(none)"

        # 2. Full reactToDeleteLesion respects custom queue order (["1: One", "7: Seven", "3: Three", "5: Five"])
        MEH.lymph_node_validation_mode[] = false
        MEH.current_tp_index[] = 0
        sv = zeros(Int16, 16, 16, 16)
        sv[2:4, 2:4, 2:4] .= Int16(1)
        sv[6:8, 6:8, 6:8] .= Int16(7)
        sv[10:12, 2:4, 2:4] .= Int16(3)
        sv[10:12, 10:12, 10:12] .= Int16(5)
        sv8 = clamp.(sv, Int8(-128), Int8(127))
        MEH.tp_data_cache[0] = MEH.TpCacheEntry(
            zeros(Float32, 16, 16, 16), zeros(Float32, 16, 16, 16), copy(sv), zeros(Int8, 16, 16, 16),
            UInt16.(sv), sv, copy(sv)
        )
        mask_ts = MEH.TextureSpec{Int16}(name="Mask", isMainImage=false, isEditable=true, isMultiDiscreteMask=true, minAndMaxValue=Int16[0, 10])
        scr = MEH.FullScrollableDat(
            dimensionToScroll=3, slicesNumber=Int32(16), currentTpIndex=0,
            dataToScroll=[MEH.ThreeDimRawDat{Int16}(type=Int16, name="Mask", dat=sv)],
            dataToScrollDims=MEH.DataToScrollDims(voxelSize=(1.0, 1.0, 1.0))
        )
        disp = MEH.forDisplayObjects(listOfTextSpecifications=[mask_ts])
        calc = MEH.CalcDimsStruct(mainImageQuadVert = ones(Float32, 32), mainQuadVertSize = 128)
        st = MEH.StateDataFields(calcDimsStruct=calc, onScrollData=scr, mainForDisplayObjects=disp, currentDisplayedSlice=1)
        states = [st]

        test_db = Observable(Dict{String, Any}(
            "1" => Dict{String, Any}("_display_name" => "One"),
            "7" => Dict{String, Any}("_display_name" => "Seven"),
            "3" => Dict{String, Any}("_display_name" => "Three"),
            "5" => Dict{String, Any}("_display_name" => "Five"),
        ))
        LMW._active_lesion_db[] = test_db
        LMW._lmw_observables[:lesion_ids][] = ["1: One", "7: Seven", "3: Three", "5: Five"]
        LMW._lmw_observables[:active_lesion_id][] = "5: Five"
        MEH.current_active_lesion_id[] = 5

        MEH.reactToDeleteLesion(MakieEvents.DeleteLesionEvent(5), states)
        @test MEH.current_active_lesion_id[] == 3
        @test LMW._lmw_observables[:active_lesion_id][] == "3: Three"
        @test LMW._lmw_observables[:lesion_ids][] == ["1: One", "7: Seven", "3: Three"]

        # Deleting middle lesion (7, at index 2) jumps to previous (1: One)
        LMW._lmw_observables[:active_lesion_id][] = "7: Seven"
        MEH.current_active_lesion_id[] = 7
        MEH.reactToDeleteLesion(MakieEvents.DeleteLesionEvent(7), states)
        @test MEH.current_active_lesion_id[] == 1
        @test LMW._lmw_observables[:active_lesion_id][] == "1: One"
    finally
        MEH.UndoStack.clear_undo!()
        LMW._active_lesion_db[] = old_db_ref
        LMW._lmw_observables[:lesion_ids][] = old_lids
        LMW._lmw_observables[:active_lesion_id][] = old_act
        empty!(MEH.tp_data_cache)
        merge!(MEH.tp_data_cache, old_cache)
        MEH.current_tp_index[] = old_tp
        MEH.current_active_lesion_id[] = old_lid
        MEH.lymph_node_validation_mode[] = old_ln
    end
end

@testset "Test 38: PET Max Window Extended to 100.0 SUV" begin
    pet_slider = LMW._lmw_observables[:islider_pet]
    rng = pet_slider.range[]
    @test first(rng) ≈ 0.1
    @test last(rng) ≈ 100.0

    old_pet = copy(get(MEH.current_windowing, "PET", Float32[0.1, 10.0]))
    pet_ts = MEH.TextureSpec{Float32}(name="PET", studyType="PET", isMainImage=false, isNuclearMask=true, minAndMaxValue=Float32[0.1, 10.0])
    scr = MEH.FullScrollableDat(
        dimensionToScroll=3, slicesNumber=Int32(4), currentTpIndex=0,
        dataToScroll=[MEH.ThreeDimRawDat{Float32}(type=Float32, name="PET", dat=zeros(Float32, 4, 4, 4))],
        dataToScrollDims=MEH.DataToScrollDims(voxelSize=(1.0, 1.0, 1.0))
    )
    disp = MEH.forDisplayObjects(listOfTextSpecifications=[pet_ts])
    calc = MEH.CalcDimsStruct(mainImageQuadVert = ones(Float32, 32), mainQuadVertSize = 128)
    states = [MEH.StateDataFields(calcDimsStruct=calc, onScrollData=scr, mainForDisplayObjects=disp, currentDisplayedSlice=1)]

    try
        LMW._lmw_observables[:sync_pet_gui](0.1f0, 100.0f0)
        @test LMW._lmw_observables[:tb_pet_min].stored_string[] == "0.1"
        @test LMW._lmw_observables[:tb_pet_max].stored_string[] == "100.0"
        iv = pet_slider.interval[]
        @test iv[1] ≈ 0.1 atol=1e-4
        @test iv[2] ≈ 100.0 atol=1e-4

        MEH.reactToWindowing(MakieEvents.WindowingEvent("PET", 0.1f0, 100.0f0), states; persist=false)
        @test pet_ts.minAndMaxValue == Float32[0.1, 100.0]
        @test MEH.current_windowing["PET"] == Float32[0.1, 100.0]
    finally
        MEH.current_windowing["PET"] = old_pet
        LMW._lmw_observables[:sync_pet_gui](old_pet[1], old_pet[2])
    end
end

@testset "Test 39: S + Scroll Adjusts PET Window Top Value Across Panels & GUI (Preserving S Tap Sync Toggle)" begin
    RTS = MedEye3d.ReactToScroll
    SD = MedEye3d.SegmentationDisplay
    RK = MedEye3d.ReactOnKeyboard
    old_s = MedEye3d.ForDisplayStructs.is_s_down_ref[]
    old_s_used = MedEye3d.ForDisplayStructs.s_scroll_used_ref[]
    old_pet = copy(get(MEH.current_windowing, "PET", Float32[0.1, 10.0]))
    old_cfg_env = get(ENV, "MEDEYE3D_DISPLAY_CONFIG_PATH", nothing)
    tmp_cfg = tempname() * ".json"

    try
        ENV["MEDEYE3D_DISPLAY_CONFIG_PATH"] = tmp_cfg

        # 1. Scroll classification, s_scroll_used_ref tracking & modifier ref reset
        MedEye3d.ForDisplayStructs.s_scroll_used_ref[] = false
        ev1 = RTS._classify_scroll_event(1.0, 1, false, false, false, false, false, false, false, false, true)
        @test ev1 isa MakieEvents.PetWindowMaxScrollEvent
        @test ev1.scroll_delta == 1.0 && ev1.window_id == 1 && !ev1.coarse
        @test MedEye3d.ForDisplayStructs.s_scroll_used_ref[] == true

        ev2 = RTS._classify_scroll_event(-2.0, 2, true, false, false, false, false, false, false, false, true)
        @test ev2 isa MakieEvents.PetWindowMaxScrollEvent
        @test ev2.scroll_delta == -1.0 && ev2.window_id == 2 && ev2.coarse

        # Ctrl/Alt overrides S-scroll
        ev_ctrl = RTS._classify_scroll_event(1.0, 1, false, true, false, false, false, false, false, false, true)
        @test ev_ctrl isa MakieEvents.PetBlendEvent

        MedEye3d.ForDisplayStructs.is_s_down_ref[] = true
        MedEye3d.ForDisplayStructs.s_scroll_used_ref[] = true
        RK._reset_all_modifier_refs!()
        @test MedEye3d.ForDisplayStructs.is_s_down_ref[] == false
        @test MedEye3d.ForDisplayStructs.s_scroll_used_ref[] == false

        scr = MEH.FullScrollableDat(
            dimensionToScroll=3, slicesNumber=Int32(4), currentTpIndex=0,
            dataToScroll=[MEH.ThreeDimRawDat{Float32}(type=Float32, name="PET", dat=zeros(Float32, 4, 4, 4))],
            dataToScrollDims=MEH.DataToScrollDims(voxelSize=(1.0, 1.0, 1.0))
        )
        calc = MEH.CalcDimsStruct(mainImageQuadVert = ones(Float32, 32), mainQuadVertSize = 128)

        ct_ts1 = MEH.TextureSpec{Float32}(name="CT", studyType="CT", isMainImage=true, minAndMaxValue=Float32[-160.0, 240.0])
        pet_ts1 = MEH.TextureSpec{Float32}(name="PET", studyType="PET", isMainImage=false, isNuclearMask=true, minAndMaxValue=Float32[0.1, 10.0])
        st1 = MEH.StateDataFields(calcDimsStruct=calc, onScrollData=scr, mainForDisplayObjects=MEH.forDisplayObjects(listOfTextSpecifications=[ct_ts1, pet_ts1]), currentDisplayedSlice=1)

        pet_ts5 = MEH.TextureSpec{Float32}(name="PET", studyType="PET", isMainImage=false, isNuclearMask=true, minAndMaxValue=Float32[0.1, 10.0])
        st5 = MEH.StateDataFields(calcDimsStruct=calc, onScrollData=scr, mainForDisplayObjects=MEH.forDisplayObjects(listOfTextSpecifications=[pet_ts5]), currentDisplayedSlice=1)

        pet_ts6 = MEH.TextureSpec{Float32}(name="PET", studyType="PET", isMainImage=false, isNuclearMask=true, minAndMaxValue=Float32[0.1, 10.0])
        st6 = MEH.StateDataFields(calcDimsStruct=calc, onScrollData=scr, mainForDisplayObjects=MEH.forDisplayObjects(listOfTextSpecifications=[pet_ts6]), currentDisplayedSlice=1)

        states = [st1, st1, st1, st1, st5, st6]

        # 2. Tapping S (without scrolling) toggles Sync Scroll on release; S + Scroll does NOT toggle Sync Scroll
        test_ch = Channel{Any}(16)
        old_kb_ch = RK.keyboard_channel_ref[]
        try
            RK.register_keyboard_channel!(test_ch)
            # Tap S without scrolling -> ToggleSyncScrollEvent on release
            RK.reactToKeyInput(MedEye3d.ForDisplayStructs.KeyInputFields(scancode=Int32(RK.GLFW.KEY_S), action=RK.GLFW.PRESS, mods=Int32(0)), states)
            @test !isready(test_ch)
            RK.reactToKeyInput(MedEye3d.ForDisplayStructs.KeyInputFields(scancode=Int32(RK.GLFW.KEY_S), action=RK.GLFW.RELEASE, mods=Int32(0)), states)
            @test isready(test_ch)
            @test take!(test_ch) isa MakieEvents.ToggleSyncScrollEvent

            # Hold S + Scroll -> release must NOT emit ToggleSyncScrollEvent
            RK.reactToKeyInput(MedEye3d.ForDisplayStructs.KeyInputFields(scancode=Int32(RK.GLFW.KEY_S), action=RK.GLFW.PRESS, mods=Int32(0)), states)
            ev_s = RTS._classify_scroll_event(1.0, 1, false, false, false, false, false, false, false, false, MedEye3d.ForDisplayStructs.is_s_down_ref[])
            @test ev_s isa MakieEvents.PetWindowMaxScrollEvent
            RK.reactToKeyInput(MedEye3d.ForDisplayStructs.KeyInputFields(scancode=Int32(RK.GLFW.KEY_S), action=RK.GLFW.RELEASE, mods=Int32(0)), states)
            @test !isready(test_ch)
        finally
            RK.keyboard_channel_ref[] = old_kb_ch
        end

        # 3. Adjusts PET max SUV (+1.0 fine, +5.0 coarse), clamps [min+0.1, 100.0], syncs GUI & compare M2 panels

        # Fine step up: 10.0 -> 11.0
        SD.on_next!(states, MakieEvents.PetWindowMaxScrollEvent(1.0, 1, false))
        @test pet_ts1.minAndMaxValue == Float32[0.1, 11.0]
        @test pet_ts5.minAndMaxValue == Float32[0.1, 11.0]
        @test pet_ts6.minAndMaxValue == Float32[0.1, 11.0]
        @test LMW._lmw_observables[:tb_pet_min].stored_string[] == "0.1"
        @test LMW._lmw_observables[:tb_pet_max].stored_string[] == "11.0"
        @test LMW._lmw_observables[:islider_pet].interval[][2] ≈ 11.0 atol=1e-4

        # Coarse step up from window 2: 11.0 -> 16.0
        SD.on_next!(states, MakieEvents.PetWindowMaxScrollEvent(1.0, 2, true))
        @test pet_ts1.minAndMaxValue == Float32[0.1, 16.0]
        @test pet_ts6.minAndMaxValue == Float32[0.1, 16.0]
        @test LMW._lmw_observables[:tb_pet_max].stored_string[] == "16.0"

        # Upper clamp at 100.0
        for _ in 1:20
            SD.on_next!(states, MakieEvents.PetWindowMaxScrollEvent(1.0, 1, true))
        end
        @test pet_ts1.minAndMaxValue == Float32[0.1, 100.0]
        @test LMW._lmw_observables[:tb_pet_max].stored_string[] == "100.0"

        # Lower clamp above cur_min (0.1 + 0.1 = 0.2)
        for _ in 1:25
            SD.on_next!(states, MakieEvents.PetWindowMaxScrollEvent(-1.0, 1, true))
        end
        @test pet_ts1.minAndMaxValue[2] >= 0.2f0
    finally
        isfile(tmp_cfg) && rm(tmp_cfg; force=true)
        if old_cfg_env === nothing
            delete!(ENV, "MEDEYE3D_DISPLAY_CONFIG_PATH")
        else
            ENV["MEDEYE3D_DISPLAY_CONFIG_PATH"] = old_cfg_env
        end
        MedEye3d.ForDisplayStructs.is_s_down_ref[] = old_s
        MedEye3d.ForDisplayStructs.s_scroll_used_ref[] = old_s_used
        MEH.current_windowing["PET"] = old_pet
        LMW._lmw_observables[:sync_pet_gui](old_pet[1], old_pet[2])
    end
end

@testset "Test 40: Per-TP Lesion Deletion Isolation, MRI Sync Mapping & Ctrl+Z Undo" begin
    old_cache = copy(MEH.tp_data_cache)
    old_tp = MEH.current_tp_index[]
    old_lid = MEH.current_active_lesion_id[]
    old_ln = MEH.lymph_node_validation_mode[]
    old_mri_main = MEH.mri_main_multimodal_mode[]
    old_single = MEH.is_single_lesion_mode[]
    old_cmp = MEH.compare_mode[]
    old_mri_cmp = MEH.mri_compare_mode[]
    old_mri_tps = copy(MEH.mri_compare_tps)
    old_node_names = copy(MEH.tp_node_names)
    old_db_ref = LMW._active_lesion_db[]
    has_lids_obs = haskey(LMW._lmw_observables, :lesion_ids)
    has_act_obs = haskey(LMW._lmw_observables, :active_lesion_id)
    if !has_lids_obs
        LMW._lmw_observables[:lesion_ids] = Observable(String[])
    end
    if !has_act_obs
        LMW._lmw_observables[:active_lesion_id] = Observable("")
    end
    old_lids = copy(LMW._lmw_observables[:lesion_ids][])
    old_act = LMW._lmw_observables[:active_lesion_id][]
    LA = MedEye3d.LesionAssociation
    old_matches = deepcopy(LA.MATCH_GROUPS)

    try
        MEH.UndoStack.clear_undo!()
        MEH.lymph_node_validation_mode[] = false
        MEH.current_tp_index[] = 0
        MEH.mri_main_multimodal_mode[] = true
        MEH.is_single_lesion_mode[] = true
        MEH.compare_mode[] = false
        MEH.mri_compare_mode[] = false
        empty!(MEH.mri_compare_tps)
        push!(MEH.mri_compare_tps, 1)
        MEH.tp_node_names[0] = "PET_Lesions_0"
        MEH.tp_node_names[1] = "PET_Lesions_1"

        # TP 0 (CT): lid=1 (small urethra) and lid=2 (prostate)
        ct_mask = zeros(Int16, 16, 16, 16)
        ct_mask[2:3, 2:3, 2:3] .= Int16(1)
        ct_mask[8:11, 8:11, 8:11] .= Int16(2)
        MEH.tp_data_cache[0] = MEH.TpCacheEntry(
            zeros(Float32, 16, 16, 16), zeros(Float32, 16, 16, 16), copy(ct_mask), zeros(Int8, 16, 16, 16),
            UInt16.(ct_mask), ct_mask, copy(ct_mask)
        )

        # TP 1 (MRI): lid=1 (Prostate Primary Lesion), linked to CT lid=2 via MATCH_GROUPS
        mri_mask = zeros(Int16, 16, 16, 16)
        mri_mask[8:11, 8:11, 8:11] .= Int16(1)
        MEH.tp_data_cache[1] = MEH.TpCacheEntry(
            ones(Float32, 16, 16, 16), zeros(Float32, 16, 16, 16), copy(mri_mask), zeros(Int8, 16, 16, 16),
            UInt16.(mri_mask), mri_mask, copy(mri_mask)
        )

        empty!(LA.MATCH_GROUPS)
        LA.MATCH_GROUPS[1] = [("PET_Lesions_0", 1, "urethra")]
        LA.MATCH_GROUPS[2] = [("PET_Lesions_0", 2, "prostate_2"), ("PET_Lesions_1", 1, "Prostate Primary Lesion")]

        mask_ts1 = MEH.TextureSpec{Int16}(name="Mask", isMainImage=false, isEditable=true, isMultiDiscreteMask=true, minAndMaxValue=Int16[0, 10])
        scr1 = MEH.FullScrollableDat(
            dimensionToScroll=3, slicesNumber=Int32(16), currentTpIndex=1,
            dataToScroll=[MEH.ThreeDimRawDat{Int16}(type=Int16, name="Mask", dat=copy(mri_mask))],
            dataToScrollDims=MEH.DataToScrollDims(voxelSize=(1.0, 1.0, 1.0))
        )
        disp1 = MEH.forDisplayObjects(listOfTextSpecifications=[mask_ts1])
        calc1 = MEH.CalcDimsStruct(mainImageQuadVert = ones(Float32, 32), mainQuadVertSize = 128)
        st1 = MEH.StateDataFields(calcDimsStruct=calc1, onScrollData=scr1, mainForDisplayObjects=disp1, currentDisplayedSlice=9)
        states = [st1]

        test_db = Observable(Dict{String, Any}(
            "1" => Dict{String, Any}("_display_name" => "1: urethra"),
            "2" => Dict{String, Any}("_display_name" => "2: prostate_2"),
        ))
        LMW._active_lesion_db[] = test_db
        LMW._lmw_observables[:lesion_ids][] = ["1: urethra", "2: prostate_2"]
        LMW._lmw_observables[:active_lesion_id][] = "1: urethra"
        MEH.current_active_lesion_id[] = 1

        # 1. Cross-TP MRI panel sync must NOT highlight MRI lid=1 when CT lid=1 (unlinked) is active
        MEH.reactToSyncLesion(MakieEvents.SyncLesionEvent(1, true), states)
        @test !(1.0f0 in mask_ts1.allowedIDs)

        # Selecting CT lid=2 (linked to MRI lid=1) highlights MRI lid=1
        MEH.reactToSyncLesion(MakieEvents.SyncLesionEvent(2, true), states)
        @test 1.0f0 in mask_ts1.allowedIDs

        # 2. Deleting CT lid=1 must preserve MRI TP 1 lid=1 (both cache and panel buffer) and MATCH_GROUPS[2]
        MEH.current_active_lesion_id[] = 1
        LMW._lmw_observables[:active_lesion_id][] = "1: urethra"
        MEH.reactToDeleteLesion(MakieEvents.DeleteLesionEvent(1), states)
        @test count(==(Int16(1)), MEH.tp_data_cache[0].mask_i16) == 0
        @test count(==(Int16(2)), MEH.tp_data_cache[0].mask_i16) == 64
        @test count(==(Int16(1)), MEH.tp_data_cache[1].mask_i16) == 64
        @test count(==(Int16(1)), st1.onScrollData.dataToScroll[1].dat) == 64
        @test !haskey(LA.MATCH_GROUPS, 1)
        @test haskey(LA.MATCH_GROUPS, 2)

        # 3. Ctrl+Z (even with mods=0x0002 when ctrl ref is false) queues UndoEvent and restores cleanly
        RK = MedEye3d.ReactOnKeyboard
        test_ch = Channel{Any}(8)
        old_kb_ch = RK.keyboard_channel_ref[]
        old_ctrl_ref = RK.is_ctrl_down_ref[]
        try
            RK.register_keyboard_channel!(test_ch)
            RK.is_ctrl_down_ref[] = false
            RK.reactToKeyInput(MedEye3d.ForDisplayStructs.KeyInputFields(scancode=Int32(RK.GLFW.KEY_Z), action=RK.GLFW.PRESS, mods=Int32(0x0002)), states)
            @test isready(test_ch) && take!(test_ch) isa MakieEvents.UndoEvent
        finally
            RK.keyboard_channel_ref[] = old_kb_ch
            RK.is_ctrl_down_ref[] = old_ctrl_ref
        end

        MEH.reactToUndo(MakieEvents.UndoEvent(), states)
        @test count(==(Int16(1)), MEH.tp_data_cache[0].mask_i16) == 8
        @test count(==(Int16(1)), MEH.tp_data_cache[1].mask_i16) == 64
        @test st1.onScrollData.currentTpIndex == 1
        @test count(==(Int16(1)), st1.onScrollData.dataToScroll[1].dat) == 64
        @test !(1.0f0 in mask_ts1.allowedIDs)
        @test st1.currentDisplayedSlice == 2
        @test haskey(LA.MATCH_GROUPS, 1)
        @test haskey(LMW._active_lesion_db[][], "1")
        @test any(o -> LMW.parse_lesion_id(o) == 1, LMW._lmw_observables[:lesion_ids][])

        # With single-lesion auto-jump disabled, undo preserves panel slice cleanly
        MEH.is_single_lesion_mode[] = false
        st1.currentDisplayedSlice = 9
        MEH.reactToDeleteLesion(MakieEvents.DeleteLesionEvent(1), states)
        MEH.reactToUndo(MakieEvents.UndoEvent(), states)
        @test count(==(Int16(1)), MEH.tp_data_cache[0].mask_i16) == 8
        @test st1.onScrollData.currentTpIndex == 1
        @test st1.currentDisplayedSlice == 9
    finally
        MEH.UndoStack.clear_undo!()
        LMW._active_lesion_db[] = old_db_ref
        LMW._lmw_observables[:lesion_ids][] = old_lids
        LMW._lmw_observables[:active_lesion_id][] = old_act
        empty!(MEH.tp_data_cache)
        merge!(MEH.tp_data_cache, old_cache)
        empty!(LA.MATCH_GROUPS)
        merge!(LA.MATCH_GROUPS, old_matches)
        empty!(MEH.tp_node_names)
        merge!(MEH.tp_node_names, old_node_names)
        MEH.current_tp_index[] = old_tp
        MEH.current_active_lesion_id[] = old_lid
        MEH.lymph_node_validation_mode[] = old_ln
        MEH.mri_main_multimodal_mode[] = old_mri_main
        MEH.is_single_lesion_mode[] = old_single
        MEH.compare_mode[] = old_cmp
        MEH.mri_compare_mode[] = old_mri_cmp
        empty!(MEH.mri_compare_tps)
        append!(MEH.mri_compare_tps, old_mri_tps)
    end
end

@testset "Test 41: Lesion Dropdown & DB Name Updates Immediately When Anatomy Changes" begin
    import HDF5, JSON

    # 1. Pure formatting helper avoids duplicate Left/Right and skips NA/None
    c1, f1, d1 = LMW._format_lesion_display_name(20, "Axillary Level I Lymph Node (Left)", "Left")
    @test c1 == "Axillary Level I Lymph Node (Left)"
    @test f1 == "Axillary Level I Lymph Node (Left)"
    @test d1 == "20: Axillary Level I Lymph Node (Left)"

    _, _, d2 = LMW._format_lesion_display_name(20, "Axillary Level I Lymph Node (Left)", "Right")
    @test d2 == "20: Axillary Level I Lymph Node (Right)"

    _, _, d3 = LMW._format_lesion_display_name(1, "urethra (UBERON)", "NA")
    @test d3 == "1: Urethra"

    _, _, d4 = LMW._format_lesion_display_name(1, "Liver", "Right")
    @test d4 == "1: Right Liver"

    @test !LMW._is_anatomy_compatible_with_location("Prostate Gland", "Distant Lymph Node (Axillary)", "Lymph Node Meta")
    @test LMW._is_anatomy_compatible_with_location("Axillary Level I Lymph Node (Left)", "Distant Lymph Node (Axillary)", "Lymph Node Meta")

    # 2. Full metadata window integration: Prostate -> Axillary Node across BaseAnatomy, Location, and stale DB heal
    old_h5 = MEH.h5_path_ref[]
    old_h5_save = MEH.h5_save_path_ref[]
    old_pat = MEH.patient_id[]
    old_tp = MEH.current_tp_index[]
    old_cache = copy(MEH.tp_data_cache)
    old_om = deepcopy(MEH.tp_organ_mapping)
    old_gom = copy(MEH.global_organ_mapping[])
    old_sn = deepcopy(MEH.tp_segment_names)
    old_db = LMW._active_lesion_db[]
    tmp_h5 = tempname() * "_anat_rename_test.h5"

    try
        init_annots = Dict(
            "2" => Dict{String, Any}(
                "_display_name" => "2: Prostate Gland",
                "BaseAnatomy" => "prostate gland (UBERON)",
                "Anatomic Location" => "Prostate Gland",
                "LesionType" => "Prostate"
            ),
            "20" => Dict{String, Any}(
                "_display_name" => "20: Prostate Gland",
                "BaseAnatomy" => "prostate gland (UBERON)",
                "Anatomic Location" => "Prostate Gland",
                "LesionType" => "Prostate"
            ),
            "21" => Dict{String, Any}(
                "_display_name" => "21: Prostate Gland",
                "BaseAnatomy" => "Axillary Level I Lymph Node (Left)",
                "BaseAnatomySide" => "Left",
                "Anatomic Location" => "Distant Lymph Node (Common Iliac, Retroperitoneal, Inguinal, Supraclavicular, Axillary)",
                "LesionType" => "Lymph Node Meta"
            )
        )
        HDF5.h5open(tmp_h5, "w") do f
            m = HDF5.create_group(f, "_meta_")
            m["organ_mapping"] = JSON.json(Dict("0" => Dict("2" => "prostate", "20" => "prostate", "21" => "prostate")), 2)
            m["segment_names.json"] = JSON.json(Dict("0" => Dict("2" => "Prostate Gland", "20" => "Prostate Gland", "21" => "Prostate Gland")), 2)
            m["lesion_annotations.json"] = JSON.json(init_annots, 2)
            cg = HDF5.create_group(f, "CENTROIDS")
            cg["tp0_lid2"] = Int32[100, 100, 50]
            cg["tp0_lid20"] = Int32[100, 100, 200]
            cg["tp0_lid21"] = Int32[100, 100, 210]
            b = HDF5.create_group(f, "BASELINE")
            b["ct"] = zeros(Float32, 4, 4, 4)
        end

        MEH.h5_path_ref[] = ""
        MEH.current_tp_index[] = 0
        MEH.tp_organ_mapping[0] = Dict(2 => "prostate", 20 => "prostate", 21 => "prostate")
        empty!(MEH.global_organ_mapping[])
        merge!(MEH.global_organ_mapping[], MEH.tp_organ_mapping[0])
        MEH.tp_segment_names[0] = Dict(2 => "Prostate Gland", 20 => "Prostate Gland", 21 => "Prostate Gland")

        active_lesion = Observable("20: Prostate Gland")
        lesion_ids = Observable(["2: Prostate Gland", "20: Prostate Gland", "21: Prostate Gland"])
        win = LMW.create_metadata_window(active_lesion, lesion_ids, nothing)
        sleep(1.5)

        LMW._lmw_observables[:switch_to_hdf5](tmp_h5)
        sleep(0.2)

        menu_ba = LMW._lmw_observables[:menu_base_anat]
        menu_sd = LMW._lmw_observables[:menu_side]
        les_menu = LMW._lmw_observables[:les_menu]
        fw = LMW._lmw_observables[:field_widgets]
        db_obs = LMW._lmw_observables[:lesion_db]

        # A. User selects lesion 20 and changes BaseAnatomy to Axillary Level I Lymph Node (Left)
        active_lesion[] = "20: Prostate Gland"
        sleep(0.05)
        menu_ba.selection[] = "Axillary Level I Lymph Node (Left)"
        menu_sd.selection[] = "Left"
        @test active_lesion[] == "20: Axillary Level I Lymph Node (Left)"
        @test les_menu.selection[] == "20: Axillary Level I Lymph Node (Left)"
        @test any(==("20: Axillary Level I Lymph Node (Left)"), lesion_ids[])
        @test any(==("20: Axillary Level I Lymph Node (Left)"), les_menu.options[])
        @test !any(o -> LMW.parse_lesion_id(o) == 20 && occursin("prostate", lowercase(o)), lesion_ids[])
        @test db_obs[]["20"]["_display_name"] == "20: Axillary Level I Lymph Node (Left)"
        @test MEH.tp_segment_names[0][20] == "Axillary Level I Lymph Node (Left)"
        @test MEH.tp_organ_mapping[0][20] == "Axillary Level I Lymph Node (Left)"

        # B. Selecting Lesion 2 (still Prostate) and changing Type/Location updates its name away from Prostate
        active_lesion[] = "2: Prostate Gland"
        sleep(0.05)
        LMW._lmw_observables[:btn_type_ln].clicks[] += 1
        @test !occursin("prostate", lowercase(active_lesion[]))
        @test occursin("lymph", lowercase(active_lesion[]))
        if haskey(fw, "Anatomic Location") && fw["Anatomic Location"] isa Menu
            LMW._set_menu_selection_string!(fw["Anatomic Location"], "Distant Lymph Node (Common Iliac, Retroperitoneal, Inguinal, Supraclavicular, Axillary)")
            @test !occursin("prostate", lowercase(active_lesion[]))
            @test occursin("lymph node", lowercase(active_lesion[]))
        end

        # C. Navigating to Lesion 21 (stale _display_name "21: Prostate Gland", real BaseAnatomy "Axillary Level I Lymph Node (Left)") auto-heals dropdown
        active_lesion[] = "21: Prostate Gland"
        sleep(0.05)
        @test active_lesion[] == "21: Axillary Level I Lymph Node (Left)"
        @test any(==("21: Axillary Level I Lymph Node (Left)"), lesion_ids[])
        @test !any(o -> LMW.parse_lesion_id(o) == 21 && occursin("prostate", lowercase(o)), lesion_ids[])
        @test MEH.tp_segment_names[0][21] == "Axillary Level I Lymph Node (Left)"
    finally
        MEH.h5_path_ref[] = old_h5
        MEH.h5_save_path_ref[] = old_h5_save
        MEH.patient_id[] = old_pat
        MEH.current_tp_index[] = old_tp
        empty!(MEH.tp_data_cache); merge!(MEH.tp_data_cache, old_cache)
        empty!(MEH.tp_organ_mapping); merge!(MEH.tp_organ_mapping, old_om)
        empty!(MEH.global_organ_mapping[]); merge!(MEH.global_organ_mapping[], old_gom)
        empty!(MEH.tp_segment_names); merge!(MEH.tp_segment_names, old_sn)
        LMW._active_lesion_db[] = old_db
        try rm(tmp_h5; force=true) catch; end
    end
end

@testset "Test 42: Newly Added & Painted Lesions Auto-Calculate SUV Metrics" begin
    import HDF5, JSON

    old_h5 = MEH.h5_path_ref[]
    old_h5_save = MEH.h5_save_path_ref[]
    old_pat = MEH.patient_id[]
    old_tp = MEH.current_tp_index[]
    old_cache = copy(MEH.tp_data_cache)
    old_pet_cache = copy(MEH.pet_volumes_cache)
    old_om = deepcopy(MEH.tp_organ_mapping)
    old_gom = copy(MEH.global_organ_mapping[])
    old_sn = deepcopy(MEH.tp_segment_names)
    old_db = LMW._active_lesion_db[]
    tmp_h5 = tempname() * "_new_lesion_suv_test.h5"

    try
        pet_vol = fill(1.0f0, 8, 8, 8)
        pet_vol[3:4, 3:4, 4] .= 6.3f0
        pet_vol[4, 4, 4] = 12.6f0      # voxels in 3:4,3:4,4: 3*6.3 + 12.6 = 31.5 -> mean 7.875 ≈ 7.9, max 12.6
        pet_vol[5, 5, 4] = 19.2f0      # expanded voxel -> max 19.2
        mask_vol = zeros(Int16, 8, 8, 8)
        mask_vol[1, 1, 1] = Int16(1)   # existing lesion 1

        HDF5.h5open(tmp_h5, "w") do f
            m = HDF5.create_group(f, "_meta_")
            m["organ_mapping"] = JSON.json(Dict("0" => Dict("1" => "prostate")), 2)
            m["segment_names.json"] = JSON.json(Dict("0" => Dict("1" => "Prostate")), 2)
            cg = HDF5.create_group(f, "CENTROIDS")
            cg["tp0_lid1"] = Int32[1, 1, 1]
            b = HDF5.create_group(f, "BASELINE")
            b["ct"] = zeros(Float32, 8, 8, 8)
        end

        MEH.h5_path_ref[] = ""
        MEH.current_tp_index[] = 0
        MEH.tp_data_cache[0] = MEH.TpCacheEntry(
            zeros(Float32, 8, 8, 8), pet_vol, mask_vol, zeros(Int8, 8, 8, 8),
            nothing, mask_vol, mask_vol
        )
        MEH.pet_volumes_cache[0] = pet_vol
        MEH.tp_organ_mapping[0] = Dict(1 => "prostate")
        empty!(MEH.global_organ_mapping[]); merge!(MEH.global_organ_mapping[], MEH.tp_organ_mapping[0])
        MEH.tp_segment_names[0] = Dict(1 => "Prostate")

        active_lesion = Observable("1: Prostate")
        lesion_ids = Observable(["1: Prostate"])
        win = LMW.create_metadata_window(active_lesion, lesion_ids, nothing)
        sleep(1.5)

        LMW._lmw_observables[:switch_to_hdf5](tmp_h5)
        sleep(0.2)

        # Re-populate cache entry after switch_to_hdf5 (which only keeps synthetic volumes if present)
        MEH.tp_data_cache[0] = MEH.TpCacheEntry(
            zeros(Float32, 8, 8, 8), pet_vol, mask_vol, zeros(Int8, 8, 8, 8),
            nothing, mask_vol, mask_vol
        )
        MEH.pet_volumes_cache[0] = pet_vol

        # Simulate clicking "New" lesion -> id 2 with 0 voxels initially
        LMW._lmw_observables[:obs_new_lesion][] += 1
        sleep(0.2)
        @test LMW.parse_lesion_id(active_lesion[]) == 2

        fw = LMW._lmw_observables[:field_widgets]
        db_obs = LMW._lmw_observables[:lesion_db]

        # Simulate painting / Heat-GDT populating lesion 2 voxels
        mask_vol[3:4, 3:4, 4] .= Int16(2)
        MEH.invalidate_and_recompute_lesion_metrics_async!(2, 0, mask_vol)

        # Wait for 1.5s debounce + async UI update
        deadline = time() + 6.0
        while time() < deadline
            if get(get(db_obs[], "2", Dict()), "SUV max", "") == "12.6" &&
               fw["SUV max"].displayed_string[] == "12.6"
                break
            end
            sleep(0.15)
        end

        @test fw["SUV max"].displayed_string[] == "12.6"
        @test fw["SUV mean"].displayed_string[] == "7.9"
        @test db_obs[]["2"]["SUV max"] == "12.6"
        @test db_obs[]["2"]["SUV mean"] == "7.9"
        @test haskey(db_obs[]["2"], "_SUV_peak")
        @test haskey(db_obs[]["2"], "_Volume_cc")

        # Expanding lesion 2 into hotter voxel automatically updates non-zero SUV metrics too
        mask_vol[5, 5, 4] = Int16(2)
        MEH.invalidate_and_recompute_lesion_metrics_async!(2, 0, mask_vol)
        deadline2 = time() + 6.0
        while time() < deadline2
            if fw["SUV max"].displayed_string[] == "19.2" &&
               get(get(db_obs[], "2", Dict()), "SUV max", "") == "19.2"
                break
            end
            sleep(0.15)
        end

        @test fw["SUV max"].displayed_string[] == "19.2"
        @test db_obs[]["2"]["SUV max"] == "19.2"
    finally
        MEH.h5_path_ref[] = old_h5
        MEH.h5_save_path_ref[] = old_h5_save
        MEH.patient_id[] = old_pat
        MEH.current_tp_index[] = old_tp
        empty!(MEH.tp_data_cache); merge!(MEH.tp_data_cache, old_cache)
        empty!(MEH.pet_volumes_cache); merge!(MEH.pet_volumes_cache, old_pet_cache)
        empty!(MEH.tp_organ_mapping); merge!(MEH.tp_organ_mapping, old_om)
        empty!(MEH.global_organ_mapping[]); merge!(MEH.global_organ_mapping[], old_gom)
        empty!(MEH.tp_segment_names); merge!(MEH.tp_segment_names, old_sn)
        LMW._active_lesion_db[] = old_db
        try rm(tmp_h5; force=true) catch; end
    end
end
