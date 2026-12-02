using Test
using LinearAlgebra
using Statistics
using JSON
using HDF5

using MedEye3d
using MedEye3d.UOTLesionTracker
using MedEye3d.LesionAssociation

function _draw_sphere!(arr::Array{T, 3}, mask::BitArray{3}, center::NTuple{3, Float64}, radius_vox::Float64, val::T) where {T}
    nx, ny, nz = size(arr)
    r2 = radius_vox^2
    @inbounds for iz in 1:nz, iy in 1:ny, ix in 1:nx
        d2 = (ix - center[1])^2 + (iy - center[2])^2 + (iz - center[3])^2
        if d2 <= r2
            arr[ix, iy, iz] = val
            mask[ix, iy, iz] = true
        end
    end
end

function _build_synthetic_multi_tp_h5(h5_path::String)
    nx, ny, nz = 40, 40, 48
    sp_xyz = Float64[1.5, 1.5, 3.0]
    orig_xyz = Float64[0.0, 0.0, 0.0]

    # Build CT/PET-like structural + functional volumes across TP0, TP1, TP2 (empty), plus T2 MRI
    ct0 = fill(-200.0f0, nx, ny, nz)
    ct1 = fill(-200.0f0, nx, ny, nz)
    pet0 = zeros(Float32, nx, ny, nz)
    pet1 = zeros(Float32, nx, ny, nz)
    anat = zeros(Int32, nx, ny, nz)

    # Organ boxes: liver (lid 5), prostate (lid 100), parotid (lid 200)
    anat[15:30, 15:30, 28:38] .= Int32(5)
    anat[16:26, 16:26, 8:16]  .= Int32(100)
    anat[5:10, 5:10, 40:44]   .= Int32(200)

    # TP0 lesions:
    # - lid 1: liver lesion (CONT -> TP1 lid 1)
    # - lid 2: prostate lesion (SPLIT -> TP1 lid 2 & lid 3)
    # - lid 3: chest/soft_tissue lesion (DIS)
    # - lid 4: physiological parotid lesion (must be filtered out)
    l0 = zeros(Int32, nx, ny, nz)
    m_tmp = falses(nx, ny, nz)
    _draw_sphere!(l0, m_tmp, (22.0, 22.0, 33.0), 3.0, Int32(1))
    pet0[l0 .== 1] .= 8.5f0
    ct0[l0 .== 1] .= 45.0f0

    m_tmp .= false
    _draw_sphere!(l0, m_tmp, (21.0, 21.0, 12.0), 3.2, Int32(2))
    pet0[l0 .== 2] .= 11.0f0
    ct0[l0 .== 2] .= 35.0f0

    m_tmp .= false
    _draw_sphere!(l0, m_tmp, (32.0, 8.0, 20.0), 2.5, Int32(3))
    pet0[l0 .== 3] .= 6.0f0
    ct0[l0 .== 3] .= 30.0f0

    m_tmp .= false
    _draw_sphere!(l0, m_tmp, (7.5, 7.5, 42.0), 2.2, Int32(4))
    pet0[l0 .== 4] .= 12.0f0
    ct0[l0 .== 4] .= 40.0f0

    # TP1 lesions:
    # - lid 1: liver lesion shifted slightly
    # - lid 2 & 3: split daughters of TP0 prostate lesion
    # - lid 4: new lesion in far region (APP)
    l1 = zeros(Int32, nx, ny, nz)
    m_tmp .= false
    _draw_sphere!(l1, m_tmp, (22.2, 22.0, 33.3), 3.3, Int32(1))
    pet1[l1 .== 1] .= 9.0f0
    ct1[l1 .== 1] .= 46.0f0

    m_tmp .= false
    _draw_sphere!(l1, m_tmp, (19.5, 21.0, 11.5), 2.2, Int32(2))
    pet1[l1 .== 2] .= 7.5f0
    ct1[l1 .== 2] .= 36.0f0

    m_tmp .= false
    _draw_sphere!(l1, m_tmp, (23.0, 21.5, 13.0), 2.1, Int32(3))
    pet1[l1 .== 3] .= 7.2f0
    ct1[l1 .== 3] .= 34.0f0

    m_tmp .= false
    _draw_sphere!(l1, m_tmp, (8.0, 32.0, 22.0), 2.6, Int32(4))
    pet1[l1 .== 4] .= 10.5f0
    ct1[l1 .== 4] .= 42.0f0

    # TP2: empty scan (0 lesions -> all TP1 disappear)
    l2 = zeros(Int32, nx, ny, nz)

    # T2 MRI study (TFM_T2_3.tfm) with prostate lesion lid 1 matching TP1 lid 2
    t2_vol = fill(0.0f0, nx, ny, nz)
    t2_vol[14:28, 14:28, 6:18] .= 120.0f0
    mri_anat = zeros(Int32, nx, ny, nz)
    mri_anat[16:26, 16:26, 8:16] .= Int32(1) # Peripheral zone
    l_mri = zeros(Int32, nx, ny, nz)
    m_tmp .= false
    _draw_sphere!(l_mri, m_tmp, (19.8, 21.0, 11.7), 2.5, Int32(1))
    t2_vol[l_mri .== 1] .= 45.0f0

    scene_hierarchy = [
        Dict("name" => "Fixed_CT_Volume_0.nii.gz", "type" => "vtkMRMLScalarVolumeNode", "modality" => "CT"),
        Dict("name" => "SUV_PET_Image_0.nii.gz", "type" => "vtkMRMLScalarVolumeNode", "modality" => "PET"),
        Dict("name" => "PET_Lesions_0.nii.gz", "type" => "vtkMRMLSegmentationNode", "segments" => ["liver_1", "prostate_2", "chest_3", "parotid_4"]),
        Dict(
            "name" => "Transform_FollowUp_to_Baseline_1.tfm",
            "type" => "vtkMRMLLinearTransformNode",
            "children" => [
                Dict("name" => "Fixed_CT_Volume_1.nii.gz", "type" => "vtkMRMLScalarVolumeNode", "modality" => "CT"),
                Dict("name" => "SUV_PET_Image_1.nii.gz", "type" => "vtkMRMLScalarVolumeNode", "modality" => "PET"),
                Dict("name" => "PET_Lesions_1.nii.gz", "type" => "vtkMRMLSegmentationNode", "segments" => ["liver_tp1", "pros_a", "pros_b", "new_chest"]),
            ],
        ),
        Dict(
            "name" => "Transform_FollowUp_to_Baseline_2.tfm",
            "type" => "vtkMRMLLinearTransformNode",
            "children" => [
                Dict("name" => "Fixed_CT_Volume_2.nii.gz", "type" => "vtkMRMLScalarVolumeNode", "modality" => "CT"),
                Dict("name" => "PET_Lesions_2.nii.gz", "type" => "vtkMRMLSegmentationNode", "segments" => String[]),
            ],
        ),
        Dict(
            "name" => "T2_3.tfm",
            "type" => "vtkMRMLLinearTransformNode",
            "modality" => "T2",
            "children" => [
                Dict("name" => "Fixed_CT_Volume_3.nii.gz", "type" => "vtkMRMLScalarVolumeNode", "modality" => "T2"),
                Dict("name" => "PET_Lesions_3.nii.gz", "type" => "vtkMRMLSegmentationNode", "segments" => ["mri_pz_lesion"]),
            ],
        ),
    ]

    max_anat_labels = Dict("5" => "liver", "100" => "prostate", "200" => "parotid_gland_left")
    pros_anat_labels = Dict("1" => "peripheral_zone", "2" => "transition_zone")
    seg_names = Dict(
        "0" => Dict("1" => "liver_1", "2" => "prostate_2", "3" => "chest_3", "4" => "parotid_4"),
        "1" => Dict("1" => "liver_tp1", "2" => "pros_a", "3" => "pros_b", "4" => "new_chest"),
        "3" => Dict("1" => "mri_pz_lesion"),
    )

    prior_matches = [
        Dict(
            "name" => "PET_Lesions_0", "raw_lesion" => "Segment_1", "node" => "parent",
            "lesion" => "liver_1", "volume_mm3" => 100.0, "group_id" => 1, "children" => Any[],
        )
    ]

    HDF5.h5open(h5_path, "w") do f
        meta = create_group(f, "_meta_")
        meta["preflipped"] = Int32[1]
        meta["scene_hierarchy.json"] = JSON.json(scene_hierarchy)
        meta["max_anatomy_labels.json"] = JSON.json(max_anat_labels)
        meta["prostate_anatomy_labels.json"] = JSON.json(pros_anat_labels)
        meta["segment_names.json"] = JSON.json(seg_names)
        meta["matches.json"] = JSON.json(prior_matches)

        for (gname, ct_arr, pet_arr, l_arr, a_arr, suffix) in [
            ("BASELINE", ct0, pet0, l0, anat, 0),
            ("TFM_Transform_FollowUp_to_Baseline_1.tfm", ct1, pet1, l1, anat, 1),
            ("TFM_Transform_FollowUp_to_Baseline_2.tfm", ct1, pet1, l2, anat, 2),
            ("TFM_T2_3.tfm", t2_vol, nothing, l_mri, mri_anat, 3),
        ]
            g = create_group(f, gname)
            g["Fixed_CT_Volume_$(suffix).nii.gz"] = ct_arr
            HDF5.attrs(g["Fixed_CT_Volume_$(suffix).nii.gz"])["spacing"] = sp_xyz
            HDF5.attrs(g["Fixed_CT_Volume_$(suffix).nii.gz"])["origin"] = orig_xyz
            if pet_arr !== nothing
                g["SUV_PET_Image_$(suffix).nii.gz"] = pet_arr
                HDF5.attrs(g["SUV_PET_Image_$(suffix).nii.gz"])["spacing"] = sp_xyz
                HDF5.attrs(g["SUV_PET_Image_$(suffix).nii.gz"])["origin"] = orig_xyz
            end
            g["PET_Lesions_$(suffix).nii.gz"] = l_arr
            g["max_anatomy.nii.gz"] = a_arr
        end
    end
end

@testset "MedEye3d.UOTLesionTracker Test Suite" begin
    @testset "1. Step 7 Worked 2D Diaphragm Excursion Phantom" begin
        res = UOTLesionTracker.run_diaphragm_phantom_verification(; verbose = false)
        @test res["passed"] == true
        d = res["diagnostics"]
        @test isapprox(d["J_interior_50_50"], 0.96; atol = 1e-4)
        @test d["lap_interior_50_50_mm_inv"] < 0.01
        @test d["lap_pleura_iso_50_24_mm_inv"] > 1.0
        @test d["lap_pleura_slide_50_24_mm_inv"] < 0.5 * d["lap_pleura_iso_50_24_mm_inv"]
        @test d["Gamma_slide_0_0"] > 1.0
        @test d["Gamma_slide_1_1"] > 0.3
        @test d["Gamma_slide_1_2"] > 0.3
        @test d["Gamma_slide_1_3_leak"] < 1e-3
        @test d["varadhan_liver_aniso_mm"] < 0.7 * d["varadhan_liver_iso_mm"]
        @test d["varadhan_pleura_aniso_mm"] > d["varadhan_pleura_iso_mm"] + 3.0
        @test res["sliding_events"]["src"]["L0_0"] == "CONT"
        @test res["sliding_events"]["src"]["L0_1"] == "SPLIT"
        @test res["sliding_events"]["src"]["L0_2"] == "DIS"
        @test res["sliding_events"]["dst"]["T1_3"] == "APP"
    end

    @testset "2. 3D Anisotropic Affine Nullspace & Anisotropic EDT" begin
        nx, ny, nz = 21, 19, 17
        sp = (1.5, 2.0, 3.5)
        A = [0.05 -0.02 0.01; 0.03 -0.04 0.02; -0.01 0.02 0.08]
        c = [4.0, -3.0, 2.5]
        u = zeros(Float64, 3, nx, ny, nz)
        for iz in 1:nz, iy in 1:ny, ix in 1:nx
            x = (ix - 1) * sp[1]; y = (iy - 1) * sp[2]; z = (iz - 1) * sp[3]
            for l in 1:3
                u[l, ix, iy, iz] = A[l, 1] * x + A[l, 2] * y + A[l, 3] * z + c[l]
            end
        end
        kin = UOTLesionTracker.compute_kinematics_and_sliding_trust(u, sp)
        expected_J = det(I + A)
        @test maximum(abs.(kin.jacobian_det .- expected_J)) < 1e-4
        @test maximum(kin.laplacian_iso_norm) < 1e-5
        @test all(kin.tau_slide .> 0.9)

        # Anisotropic EDT accuracy from a single seed at (6, 5, 4)
        inp = trues(11, 11, 11)
        inp[6, 5, 4] = false
        edt = UOTLesionTracker.distance_transform_edt(inp, sp)
        @test isapprox(edt[6, 5, 4], 0.0; atol = 1e-12)
        @test isapprox(edt[8, 6, 5], sqrt((2 * sp[1])^2 + sp[2]^2 + sp[3]^2); atol = 1e-10)
    end

    @testset "3. Log-Sinkhorn Stability, Asymmetric Marginals & FUGW" begin
        # Edge cases M=0, N=0, extreme cost
        @test size(UOTLesionTracker.solve_uot_sinkhorn_log(Float64[], [1.0], zeros(0, 1))) == (0, 1)
        @test size(UOTLesionTracker.solve_uot_sinkhorn_log([1.0], Float64[], zeros(1, 0))) == (1, 0)
        G_big = UOTLesionTracker.solve_uot_sinkhorn_log([1.0, 2.0], [1.5, 2.5], [1e4 0.1; 0.2 1e4]; lam = 2.0, mu = 2.0, eps = 0.05)
        @test all(isfinite, G_big)
        @test G_big[1, 1] < 1e-10 && G_big[1, 2] > 0.5 && G_big[2, 1] > 0.5

        inst_a = UOTLesionTracker.LesionInstance("a1", 0, 0, "CT", "N0", 1, 1, "l1", 10, 1000.0, 6.2, 1.0, [10.0, 20.0, 30.0], [1.0, 1.0, 1.0], [1,1,1,1,1,1], "liver", "liver", 5.0, 4.0, nothing)
        inst_b = UOTLesionTracker.LesionInstance("a2", 0, 0, "CT", "N0", 2, 1, "l2", 20, 2000.0, 7.8, 2.0^(2/3), [40.0, 50.0, 90.0], [2.0, 2.0, 2.0], [1,1,1,1,1,1], "bone", "bone", 8.0, 6.0, nothing)
        inst_c = UOTLesionTracker.LesionInstance("b1", 1, 1, "PET", "N1", 1, 1, "r1", 10, 1000.0, 6.2, 1.0, [-10.0, -20.0, 30.0], [1.0, 1.0, 1.0], [1,1,1,1,1,1], "liver", "liver", 5.2, 4.1, nothing)
        inst_d = UOTLesionTracker.LesionInstance("b2", 1, 1, "PET", "N1", 2, 1, "r2", 20, 2000.0, 7.8, 2.0^(2/3), [-40.0, -50.0, 90.0], [2.0, 2.0, 2.0], [1,1,1,1,1,1], "bone", "bone", 8.1, 6.0, nothing)

        lam, mu, rho = UOTLesionTracker.calibrate_asymmetric_marginals([inst_a, inst_b], [inst_c, inst_d]; src_modality = "CT", dst_modality = "PET")
        @test isapprox(rho, 1.0; atol = 1e-6)
        @test lam < mu

        G_fugw, _ = UOTLesionTracker.solve_fugw_plan([inst_a, inst_b], [inst_c, inst_d]; lam = 2.0, mu = 2.0, eps = 0.1, alpha_fugw = 0.5)
        @test G_fugw[1, 1] > G_fugw[1, 2]
        @test G_fugw[2, 2] > G_fugw[2, 1]
    end

    @testset "4. Synthetic 3D HDF5 Lifecycle & LesionAssociation Roundtrip" begin
        mktempdir() do tmpdir
            h5_path = joinpath(tmpdir, "synthetic_multi_tp.h5")
            _build_synthetic_multi_tp_h5(h5_path)

            cfg = UOTTrackingConfig(reg_backend = "none", cost_mode = "hybrid")
            report = UOTLesionTracker.track_hdf5_uot!(h5_path; config = cfg, dry_run = false, write_matches = true, verbose = false)

            @test report["summary_event_counts"]["CONT"] >= 1
            @test report["summary_event_counts"]["SPLIT"] >= 1
            @test report["summary_event_counts"]["DIS"] >= 1
            @test report["summary_event_counts"]["APP"] >= 1

            # Physiological parotid (seg 4 in TP0) must be excluded
            st0 = report["studies"][1]
            @test 4 in st0["excluded_physiological_lids"]
            @test st0["instance_count"] == 3

            # Verify HDF5 persistence + backup + LesionAssociation roundtrip
            HDF5.h5open(h5_path, "r") do f
                @test haskey(f["_meta_"], "uot_lesion_tracking.json")
                @test haskey(f["_meta_"], "matches_pre_uot_backup.json")
                @test haskey(f["_meta_"], "matches.json")
            end

            groups = LesionAssociation.load_matches_from_h5(h5_path)
            @test !isempty(groups)
            # Confirm prostate TP0 seg 2 split + MRI seg 1 grouped cleanly
            has_split_group = any(values(groups)) do members
                nodes = Set((m[1], m[2]) for m in members)
                ("PET_Lesions_0", 2) in nodes && ("PET_Lesions_1", 2) in nodes && ("PET_Lesions_1", 3) in nodes && ("PET_Lesions_3", 1) in nodes
            end
            @test has_split_group
        end
    end

    @testset "5. Cross-Language Python <-> Julia Numerical Parity" begin
        mktempdir() do tmpdir
            h5_path = joinpath(tmpdir, "parity_case.h5")
            _build_synthetic_multi_tp_h5(h5_path)
            py_script = normpath(joinpath(@__DIR__, "..", "scripts", "preprocessing", "uot_lesion_tracking.py"))
            @test isfile(py_script)

            for cmode in ("4a", "4b", "hybrid")
                py_json_path = joinpath(tmpdir, "py_report_$(cmode).json")
                cmd = `python3 $py_script --h5 $h5_path --reg-backend none --cost-mode $cmode --dry-run --output-json $py_json_path`
                run(cmd)
                py_rep = JSON.parsefile(py_json_path)

                cfg = UOTTrackingConfig(reg_backend = "none", cost_mode = cmode)
                jl_rep = UOTLesionTracker.track_hdf5_uot!(h5_path; config = cfg, dry_run = true, verbose = false)

                @test length(py_rep["studies"]) == length(jl_rep["studies"])
                @test length(py_rep["pairs"]) == length(jl_rep["pairs"])

                for (p_py, p_jl) in zip(py_rep["pairs"], jl_rep["pairs"])
                    @test p_py["pair_id"] == p_jl["pair_id"]
                    @test p_py["src_events"] == p_jl["src_events"]
                    @test p_py["dst_events"] == p_jl["dst_events"]

                    g_py_rows = p_py["gamma_matrix"]
                    g_jl_rows = p_jl["gamma_matrix"]
                    c_py_rows = p_py["cost_matrix"]
                    c_jl_rows = p_jl["cost_matrix"]
                    @test length(g_py_rows) == length(g_jl_rows)
                    if !isempty(g_py_rows) && !isempty(g_py_rows[1])
                        G_py = Float64[g_py_rows[i][j] for i in 1:length(g_py_rows), j in 1:length(g_py_rows[1])]
                        G_jl = Float64[g_jl_rows[i][j] for i in 1:length(g_jl_rows), j in 1:length(g_jl_rows[1])]
                        C_py = Float64[c_py_rows[i][j] for i in 1:length(c_py_rows), j in 1:length(c_py_rows[1])]
                        C_jl = Float64[c_jl_rows[i][j] for i in 1:length(c_jl_rows), j in 1:length(c_jl_rows[1])]
                        max_dg = maximum(abs.(G_py .- G_jl))
                        max_dc = maximum(abs.(C_py .- C_jl))
                        @info "Parity [$cmode] $(p_py["pair_id"]): max|dG|=$max_dg, max|dC|=$max_dc"
                        @test max_dg < 1e-5
                        @test max_dc < 1e-4
                    end
                end
            end
        end
    end
end
