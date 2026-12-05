using Test
using HDF5
using JSON
using GLMakie
using Observables
using MedEye3d
import MedEye3d.LesionMetadataWindow as LMW
import MedEye3d.SegmentationDisplay.MakieEventHandlers as MEH

@testset "XNAT Navigator Width & Sequential Patient Loading" begin
    tmpdir = mktempdir()
    orig_env = get(ENV, "MEDEYE3D_CUSTOM_OPTIONS_PATH", nothing)
    orig_creds = LMW._active_xnat_creds[]
    orig_opts_cache = deepcopy(LMW._custom_opts_cache[])
    orig_h5_ref = MEH.h5_path_ref[]
    orig_h5_save = MEH.h5_save_path_ref[]

    try
        tmp_co = joinpath(tmpdir, "custom_options.json")
        open(tmp_co, "w") do io
            write(io, "{}")
        end
        ENV["MEDEYE3D_CUSTOM_OPTIONS_PATH"] = tmp_co
        empty!(LMW._custom_opts_cache[])

        save_p = joinpath(tmpdir, "annot.json")
        active_lesion = Observable("1: Prostate Gland")
        lesion_ids = Observable(["1: Prostate Gland"])
        win = LMW.create_metadata_window(active_lesion, lesion_ids, nothing; save_path=save_p)
        fig = win.fig
        Makie.update_state_before_display!(fig)

        # Wait briefly for initial preload to settle without hitting network mutations afterward
        t0 = time()
        while !get(LMW._lmw_observables, :gui_preload_done, Ref(false))[] && time() - t0 < 15.0
            sleep(0.05)
        end
        # Wait for async startup credential check to finish, then pin offline for deterministic nav tests
        sleep(0.3)
        LMW._active_xnat_creds[] = nothing

        m_subj = LMW._lmw_observables[:xnat_subj_menu]
        g = LMW._lmw_observables[:g]

        # ── 1. Width Check (>= 40% wider than prior 345.3 px, spanning cols 2:4) ──
        subj_gc = nothing
        for c in g.content
            if c.content === m_subj
                subj_gc = c
                break
            end
        end
        @test subj_gc !== nothing
        @test subj_gc.span.cols == 2:4

        bb = m_subj.layoutobservables.computedbbox[]
        w_px = Float32(bb.widths[1])
        fig_w = Float32(size(fig.scene)[1])
        @info "Measured XNAT patient dropdown width = $(round(w_px, digits=1)) px (figure width = $(fig_w) px)"
        @test w_px >= 485.0f0   # 345.3 * 1.4 = 483.4 px; 2:4 full span should exceed this cleanly
        @test Float32(bb.origin[1] + w_px) <= fig_w

        # Verify status label sits cleanly on the next row spanning 2:4
        r_subj = subj_gc.span.rows.start
        status_gc = filter(c -> c.span.rows.start == r_subj + 1 && c.content isa Label, g.content)
        @test !isempty(status_gc)
        @test status_gc[1].span.cols == 2:4

        # ── 2. Sequential switching between multiple patient HDF5 cases ──────────
        function _make_case_h5(path::String, lid::Int, organ::String)
            HDF5.h5open(path, "w") do f
                m = create_group(f, "_meta_")
                m["organ_mapping"] = JSON.json(Dict("0" => Dict(string(lid) => organ)), 2)
                m["segment_names.json"] = JSON.json(Dict("0" => Dict(string(lid) => titlecase(organ))), 2)
                m["lesion_annotations.json"] = JSON.json(Dict(
                    string(lid) => Dict(
                        "LesionType" => "Bone Meta",
                        "BaseAnatomy" => organ,
                        "BaseAnatomySide" => "Left",
                        "_display_name" => "$(lid): $(titlecase(organ))"
                    )
                ), 2)
            end
        end

        h5_a = joinpath(tmpdir, "Pat23_preprocessed.h5")
        h5_b = joinpath(tmpdir, "Pat24_preprocessed.h5")
        _make_case_h5(h5_a, 10, "rib_left_5")
        _make_case_h5(h5_b, 20, "femur_right")

        sw! = LMW._lmw_observables[:switch_to_hdf5]
        obs_sw = LMW._lmw_observables[:on_switch_case]

        # Seed a dummy dirty flag to ensure _switch_to_hdf5! clears stale dirty sets
        push!(MEH.dirty_mask_tps, 99)
        sw!(h5_a)
        @test obs_sw[] == h5_a
        @test MEH.h5_path_ref[] == h5_a
        @test !(99 in MEH.dirty_mask_tps)
        @test any(s -> startswith(s, "10:"), lesion_ids[])

        sw!(h5_b)
        @test obs_sw[] == h5_b
        @test MEH.h5_path_ref[] == h5_b
        @test any(s -> startswith(s, "20:"), lesion_ids[])

        sw!(h5_a)
        @test obs_sw[] == h5_a
        @test MEH.h5_path_ref[] == h5_a
        @test any(s -> startswith(s, "10:"), lesion_ids[])

        # ── 3. Filtered dropdown selection + Next/Prev stepping across patients ──
        m_proj = LMW._lmw_observables[:xnat_proj_menu]
        tb_search = LMW._lmw_observables[:xnat_patient_search]
        step! = LMW._lmw_observables[:step_xnat_subject]
        raw_cache = LMW._lmw_observables[:raw_subjects_cache]
        filter_fn = LMW._lmw_observables[:filter_and_set_subjects]

        proj_name = string(m_proj.selection[])
        long_entries = String[
            "[OK: jm, user] FDM_DPI-2024-7-KRN_Prostata_bimodal__PETPSMA_0__Pat23",
            "[PRE] FDM_DPI-2024-7-KRN_Prostata_bimodal__PETPSMA_0__Pat24",
            "[RAW] FDM_DPI-2024-7-KRN_Prostata_bimodal__PETPSMA_0__Pat25"
        ]
        raw_cache[proj_name] = copy(long_entries)
        filter_fn(; query="")
        @test m_subj.options[] == long_entries

        # Select Pat23, then narrow via search box to Pat24, notify same selection,
        # and verify search box clears & full list returns while Pat24 stays active.
        m_subj.selection[] = long_entries[1]
        @test LMW._parse_subject_id(string(m_subj.selection[])) == "FDM_DPI-2024-7-KRN_Prostata_bimodal__PETPSMA_0__Pat23"

        tb_search.displayed_string[] = "Pat24"
        @test length(m_subj.options[]) == 1
        @test LMW._parse_subject_id(string(m_subj.options[][1])) == "FDM_DPI-2024-7-KRN_Prostata_bimodal__PETPSMA_0__Pat24"

        # Simulate clicking/confirming the single filtered entry even if selection[] was already set
        m_subj.selection[] = long_entries[2]
        notify(m_subj.selection)
        @test isempty(strip(tb_search.displayed_string[]))
        @test length(m_subj.options[]) == 3
        @test LMW._parse_subject_id(string(m_subj.selection[])) == "FDM_DPI-2024-7-KRN_Prostata_bimodal__PETPSMA_0__Pat24"

        # Step Next -> Pat25, then Prev -> Pat24 -> Pat23
        @test step!(1; save_before=false) == true
        @test LMW._parse_subject_id(string(m_subj.selection[])) == "FDM_DPI-2024-7-KRN_Prostata_bimodal__PETPSMA_0__Pat25"

        @test step!(-1; save_before=false) == true
        @test LMW._parse_subject_id(string(m_subj.selection[])) == "FDM_DPI-2024-7-KRN_Prostata_bimodal__PETPSMA_0__Pat24"

        @test step!(-1; save_before=false) == true
        @test LMW._parse_subject_id(string(m_subj.selection[])) == "FDM_DPI-2024-7-KRN_Prostata_bimodal__PETPSMA_0__Pat23"

        # Background filter refresh preserves the active loaded patient selection
        filter_fn(; query="")
        @test LMW._parse_subject_id(string(m_subj.selection[])) == "FDM_DPI-2024-7-KRN_Prostata_bimodal__PETPSMA_0__Pat23"

        # ── 4. Modal click & async load-generation guard source checks ──────────
        lmw_src = read(joinpath(dirname(@__DIR__), "src", "display", "LesionMetadataWindow.jl"), String)
        @test occursin("_resolve_clicked_menu_option(open_menu, pos)", lmw_src)
        @test occursin("_apply_menu_option_click!(open_menu, opt_str)", lmw_src)
        @test occursin("if m.selection[] == prev_sel\n            notify(m.selection)", lmw_src)
        @test occursin("request_autosave()", lmw_src)
        @test !occursin("trigger_autosave()\n                    end\n                end\n            end\n        catch; end\n    end\n\n    # Priority 100", lmw_src)
        @test occursin("_patient_load_gen[] != my_load_gen", lmw_src)
    finally
        if orig_env === nothing
            delete!(ENV, "MEDEYE3D_CUSTOM_OPTIONS_PATH")
        else
            ENV["MEDEYE3D_CUSTOM_OPTIONS_PATH"] = orig_env
        end
        LMW._active_xnat_creds[] = orig_creds
        LMW._custom_opts_cache[] = orig_opts_cache
        MEH.h5_path_ref[] = orig_h5_ref
        MEH.h5_save_path_ref[] = orig_h5_save
        rm(tmpdir; recursive=true, force=true)
    end
end
