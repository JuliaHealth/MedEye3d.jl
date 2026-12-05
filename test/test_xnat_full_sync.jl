using Test
using HDF5
using JSON
using Sockets
using MedEye3d
import MedEye3d.XnatAuth as XA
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

            # 3. GLOBAL_CUSTOM_FIELDS_PATH is defined and empty _custom_fields_cache[] does NOT throw UndefVarError
            @test isdefined(LMW, :GLOBAL_CUSTOM_FIELDS_PATH)
            @test endswith(LMW.GLOBAL_CUSTOM_FIELDS_PATH, ".medeye3d_custom_fields.json")
            empty!(LMW._custom_fields_cache[])
            tmp_h5_empty_cf = joinpath(tmpdir, "Pat23_empty_cf.h5")
            HDF5.h5open(tmp_h5_empty_cf, "w") do f
                create_group(f, "_meta_")
            end
            LMW.persist_to_active_dataset_h5!(db, tmp_h5_empty_cf)
            HDF5.h5open(tmp_h5_empty_cf, "r") do f
                @test haskey(f, "_meta_/lesion_annotations.json")
                @test haskey(f, "_meta_/modification_status.json")
            end
            tmp_h5_ln_empty_cf = joinpath(tmpdir, "Pat23_ln_empty_cf.h5")
            HDF5.h5open(tmp_h5_ln_empty_cf, "w") do f
                create_group(f, "_meta_")
            end
            @test LMW.save_ln_validations(ln_db, tmp_h5_ln_empty_cf) == true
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
        @test occursin("compact_hdf5_lossless!(p_c)", lmw_src)
        @test occursin("XnatClient.sync_custom_options_to_xnat(creds, proj, subj, local_opts_snap)", lmw_src)
        @test occursin("XnatClient.sync_metadata_presets_to_xnat(creds, proj, subj, local_presets_snap)", lmw_src)
        @test occursin("XnatClient.upload_preprocessed_hdf5(creds, proj, subj, h5_active", lmw_src)
        @test occursin("_pending_post_upload_persist", lmw_src)
        @test occursin("_pull_and_merge_remote_shared_options!", lmw_src)
    end

    @testset "Lossless HDF5 compaction reclaims dead space without altering any data or attributes" begin
        if Sys.which("h5repack") !== nothing
            tmpdir = mktempdir()
            try
                h5_bloat = joinpath(tmpdir, "bloated_test.h5")
                vol_f32 = reshape(Float32.(collect(1:(32 * 64 * 64))) .* 0.125f0, 32, 64, 64)
                mask_i16 = Int16.(mod.(reshape(1:(32 * 64 * 64), 32, 64, 64), 17))
                meta_ann = JSON.json(Dict("1" => Dict("BaseAnatomy" => "rib 5 (UBERON)", "Certainty" => "8")), 2)

                HDF5.h5open(h5_bloat, "w") do f
                    attrs(f)["root_tag"] = "Pat23_test"
                    grp_b = create_group(f, "BASELINE")
                    attrs(grp_b)["spacing"] = Float64[1.5, 1.5, 3.0]
                    ds_v = create_dataset(grp_b, "SUV_PET_Image_0.nii.gz", Float32, size(vol_f32); chunk=(16, 32, 32), compress=3)
                    write(ds_v, vol_f32)
                    attrs(ds_v)["unit"] = "SUV"
                    ds_m = create_dataset(grp_b, "mask", Int16, size(mask_i16); chunk=(16, 32, 32), compress=3)
                    write(ds_m, mask_i16)
                    attrs(ds_m)["labels"] = Int32[1, 2, 5]

                    meta = create_group(f, "_meta_")
                    meta["lesion_annotations.json"] = meta_ann
                end

                # Induce >64 MB of unreferenced HDF5 dead space trapped before tail writes (matching _meta_ rewrite bloat)
                scratch = UInt8.(mod.(1:(12 * 1024 * 1024), 251))
                for iter in 1:7
                    HDF5.h5open(h5_bloat, "r+") do f
                        f["_tmp_bloat_$(iter)"] = scratch
                        f["_meta_/tail_$(iter)"] = "anchor_$(iter)"
                        delete_object(f, "_tmp_bloat_$(iter)")
                    end
                end

                # Direct unit check of attribute collection (catches any regression in HDF5.attributes indexing)
                src_mf = HDF5.h5open(h5_bloat, "r") do f
                    LMW._collect_hdf5_manifest(f)
                end
                @test src_mf.groups["/"]["root_tag"] == "Pat23_test"
                @test src_mf.datasets["/BASELINE/mask"].attrs["labels"] == Int32[1, 2, 5]

                res = LMW.compact_hdf5_lossless!(h5_bloat)
                @test res.compacted == true
                @test res.reason == "ok"
                @test res.after_bytes < res.before_bytes
                @test res.before_bytes - res.after_bytes >= 64 * 1024 * 1024

                # Bit-for-bit equality check on every dataset and attribute
                HDF5.h5open(h5_bloat, "r") do f
                    @test attrs(f)["root_tag"] == "Pat23_test"
                    @test attrs(f["BASELINE"])["spacing"] == Float64[1.5, 1.5, 3.0]
                    @test isequal(read(f["BASELINE/SUV_PET_Image_0.nii.gz"]), vol_f32)
                    @test attrs(f["BASELINE/SUV_PET_Image_0.nii.gz"])["unit"] == "SUV"
                    @test isequal(read(f["BASELINE/mask"]), mask_i16)
                    @test attrs(f["BASELINE/mask"])["labels"] == Int32[1, 2, 5]
                    @test read(f["_meta_/lesion_annotations.json"]) == meta_ann
                    @test read(f["_meta_/tail_7"]) == "anchor_7"
                end

                # Second pass should be a fast no-op
                res2 = LMW.compact_hdf5_lossless!(h5_bloat)
                @test res2.compacted == false
                @test res2.reason == "already_compact"
            finally
                rm(tmpdir; recursive=true, force=true)
            end
        else
            @test_skip Sys.which("h5repack") !== nothing
        end
    end

    @testset "XnatClient.upload_file surfaces explicit HTTP 413 without redundant curl retry" begin
        req_count = Threads.Atomic{Int}(0)
        srv = Sockets.listen(Sockets.IPv4(127, 0, 0, 1), 0)
        port = Int(Sockets.getsockname(srv)[2])
        accept_task = Threads.@spawn begin
            try
                while isopen(srv)
                    sock = accept(srv)
                    Threads.atomic_add!(req_count, 1)
                    try
                        clen = 0
                        while true
                            line = readline(sock)
                            isempty(strip(line)) && break
                            m = match(r"^Content-Length:\s*(\d+)"i, line)
                            if m !== nothing
                                clen = parse(Int, m.captures[1])
                            end
                        end
                        clen > 0 && read(sock, clen)
                        body = "Entity too large"
                        write(sock, "HTTP/1.1 413 Payload Too Large\r\nContent-Type: text/plain\r\nContent-Length: $(length(body))\r\nConnection: close\r\n\r\n$(body)")
                        flush(sock)
                    catch
                    finally
                        try close(sock) catch; end
                    end
                end
            catch
            end
        end

        tmp_payload = tempname() * ".h5"
        write(tmp_payload, rand(UInt8, 4096))
        try
            mock_creds = XA.XnatCredentials(server_url="http://127.0.0.1:$(port)", alias="test", secret="secret", username="tester")
            ok = XC.upload_file(mock_creds, "/data/projects/P/subjects/S/resources/MEDEYE3D/files/test.h5", tmp_payload)
            @test ok == false
            @test req_count[] == 1
        finally
            try close(srv) catch; end
            try rm(tmp_payload; force=true) catch; end
        end
    end
end
