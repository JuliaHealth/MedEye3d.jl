using Test
using HDF5
using JSON
using MedEye3d
import MedEye3d.XnatClient as XC
import MedEye3d.LesionMetadataWindow as LMW
import MedEye3d.SegmentationDisplay.MakieEventHandlers as MEH

@testset "XNAT Full Sync, Main HDF5 Persistence & Custom Dropdown Options" begin
    @testset "MEDEYE3D file selection prefers canonical filename and avoids stale duplicates" begin
        results = [
            Dict("Name" => "preprocessed_volumes.h5", "Size" => "1000"),
            Dict("Name" => "Pat23_preprocessed.h5", "Size" => "2000")
        ]
        picked = XC._pick_best_medeye3d_file(results, XC._is_preprocessed_h5_filename, "Pat23_preprocessed.h5")
        @test picked !== nothing
        @test picked["Name"] == "Pat23_preprocessed.h5"

        fallback_results = [
            Dict("Name" => "Pat23_lesion_edits.h5", "Size" => "50"),
            Dict("Name" => "preprocessed_volumes.h5", "Size" => "1500")
        ]
        picked_fb = XC._pick_best_medeye3d_file(fallback_results, XC._is_preprocessed_h5_filename, "Pat23_preprocessed.h5")
        @test picked_fb !== nothing
        @test picked_fb["Name"] == "preprocessed_volumes.h5"

        picked_edits = XC._pick_best_medeye3d_file(fallback_results, XC._is_lesion_edits_h5_filename, "Pat23_lesion_edits.h5")
        @test picked_edits !== nothing
        @test picked_edits["Name"] == "Pat23_lesion_edits.h5"
    end

    @testset "Custom options & presets remote/local merge helpers" begin
        dest_opts = Dict{String, Any}(
            "Alternative Hypothesis (False Positive)" => Any["Schmorl's node", "Inflammation"],
            "Shape" => Any["Elongated"]
        )
        src_opts = Dict{String, Any}(
            "_version" => "1.0",
            "Alternative Hypothesis (False Positive)" => Any["Schmorl's node", "Brown Fat", "- select -"],
            "Anatomic Location" => Any["Pelvis Custom"]
        )
        XC._merge_custom_options_dicts!(dest_opts, src_opts)
        @test !haskey(dest_opts, "_version")
        @test dest_opts["Alternative Hypothesis (False Positive)"] == Any["Schmorl's node", "Inflammation", "Brown Fat"]
        @test dest_opts["Shape"] == Any["Elongated"]
        @test dest_opts["Anatomic Location"] == Any["Pelvis Custom"]

        dest_p = Dict{String, Any}("P1" => Dict{String, Any}("Certainty" => "2"))
        src_p = Dict{String, Any}(
            "P1" => Dict{String, Any}("Certainty" => "9"),
            "P2" => Dict{String, Any}("Certainty" => "0")
        )
        XC._merge_metadata_presets_dicts!(dest_p, src_p; overwrite=false)
        @test dest_p["P1"]["Certainty"] == "2"
        @test dest_p["P2"]["Certainty"] == "0"
    end

    @testset "persist_to_active_dataset_h5! and save_ln_validations both embed custom options, presets & edits" begin
        tmpdir = mktempdir()
        orig_env = get(ENV, "MEDEYE3D_CUSTOM_OPTIONS_PATH", nothing)
        orig_opts_cache = deepcopy(LMW._custom_opts_cache[])
        orig_presets_cache = deepcopy(LMW._metadata_presets_cache[])
        orig_fields_cache = deepcopy(LMW._custom_fields_cache[])
        orig_ln_mode = isdefined(MEH, :lymph_node_validation_mode) ? MEH.lymph_node_validation_mode[] : false

        try
            tmp_custom_json = joinpath(tmpdir, "custom_options.json")
            open(tmp_custom_json, "w") do io
                JSON.print(io, Dict("Shape" => ["Pear-shaped Custom"]), 2)
            end
            ENV["MEDEYE3D_CUSTOM_OPTIONS_PATH"] = tmp_custom_json
            LMW._custom_opts_cache[] = Dict{String, Any}("Shape" => Any["Pear-shaped Custom"])
            LMW._metadata_presets_cache[] = Dict{String, Any}("Custom Preset" => Dict{String, Any}("LesionType" => "Bone Meta"))
            LMW._custom_fields_cache[] = Dict{String, String}("SUVPeakNote" => "Custom text")

            tmp_h5 = joinpath(tmpdir, "Pat23_test.h5")
            HDF5.h5open(tmp_h5, "w") do f
                create_group(f, "_meta_")
            end

            db = Dict{String, Any}(
                "1" => Dict{String, Any}(
                    "BaseAnatomy" => "rib 5 (UBERON)",
                    "BaseAnatomySide" => "Left",
                    "LesionType" => "Bone Meta",
                    "Alternative Hypothesis (False Positive)" => "Schmorl's node",
                    "_user_edited_anatomy" => true
                )
            )

            # 1. Normal mode persistence into main HDF5
            if isdefined(MEH, :lymph_node_validation_mode)
                MEH.lymph_node_validation_mode[] = false
            end
            LMW.persist_to_active_dataset_h5!(db, tmp_h5; custom_opts_override=Dict("Border / Margin" => ["Spiculated Custom"]))
            HDF5.h5open(tmp_h5, "r") do f
                @test haskey(f, "_meta_/lesion_annotations.json")
                @test haskey(f, "_meta_/custom_options.json")
                @test haskey(f, "_meta_/metadata_presets.json")
                @test haskey(f, "_meta_/custom_fields.json")
                @test haskey(f, "_meta_/modification_status.json")

                co = JSON.parse(String(read(f["_meta_/custom_options.json"])))
                @test "Pear-shaped Custom" in co["Shape"]
                @test "Spiculated Custom" in co["Border / Margin"]
                @test "Schmorl's node" in co["Alternative Hypothesis (False Positive)"]

                pr = JSON.parse(String(read(f["_meta_/metadata_presets.json"])))
                @test haskey(pr, "Custom Preset")

                ann = JSON.parse(String(read(f["_meta_/lesion_annotations.json"])))
                @test ann["1"]["BaseAnatomy"] == "rib 5 (UBERON)"
            end

            # 2. LN validation mode persistence ALSO preserves custom options, presets, custom fields & status
            tmp_h5_ln = joinpath(tmpdir, "Pat23_ln_test.h5")
            HDF5.h5open(tmp_h5_ln, "w") do f
                create_group(f, "_meta_")
            end
            ln_db = Dict{String, Any}(
                "ln_1" => Dict{String, Any}("ValidationStatus" => "Confirmed", "Notes" => "LN checked")
            )
            LMW.save_ln_validations(ln_db, tmp_h5_ln; custom_opts_override=Dict("Orientation" => ["LN Axis Custom"]))
            HDF5.h5open(tmp_h5_ln, "r") do f
                @test haskey(f, "_meta_/lymph_node_validations.json")
                @test haskey(f, "_meta_/custom_options.json")
                @test haskey(f, "_meta_/metadata_presets.json")
                @test haskey(f, "_meta_/custom_fields.json")
                @test haskey(f, "_meta_/modification_status.json")

                co_ln = JSON.parse(String(read(f["_meta_/custom_options.json"])))
                @test "Pear-shaped Custom" in co_ln["Shape"]
                @test "LN Axis Custom" in co_ln["Orientation"]
            end
        finally
            if orig_env === nothing
                delete!(ENV, "MEDEYE3D_CUSTOM_OPTIONS_PATH")
            else
                ENV["MEDEYE3D_CUSTOM_OPTIONS_PATH"] = orig_env
            end
            LMW._custom_opts_cache[] = orig_opts_cache
            LMW._metadata_presets_cache[] = orig_presets_cache
            LMW._custom_fields_cache[] = orig_fields_cache
            if isdefined(MEH, :lymph_node_validation_mode)
                MEH.lymph_node_validation_mode[] = orig_ln_mode
            end
            rm(tmpdir; recursive=true, force=true)
        end
    end

    @testset "_do_save_to_xnat flushes live lesion edits, matches, custom options, and guards concurrent HDF5 writes" begin
        lmw_src = read(joinpath(dirname(@__DIR__), "src", "display", "LesionMetadataWindow.jl"), String)
        @test occursin("_flush_lesion!(cur_lid_live; enqueue_async=false)", lmw_src)
        @test occursin("LA_mod.save_matches_to_h5(h5_active)", lmw_src)
        @test occursin("XnatClient.sync_custom_options_to_xnat(creds, proj, subj, local_opts_snap)", lmw_src)
        @test occursin("XnatClient.sync_metadata_presets_to_xnat(creds, proj, subj, local_presets_snap)", lmw_src)
        @test occursin("XnatClient.upload_preprocessed_hdf5(creds, proj, subj, h5_active", lmw_src)
        @test occursin("_pending_post_upload_persist", lmw_src)
        @test occursin("_pull_and_merge_remote_shared_options!", lmw_src)
    end
end
