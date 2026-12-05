using Test
using Dates
using JSON
using Sockets
using MedEye3d

const XC = MedEye3d.XnatClient
const XA = MedEye3d.XnatAuth

@testset "XNAT Remote Freshness & Local Conflict Backup Tests" begin
    @testset "1. Exact Pat23 regression: changed remote digest supersedes newer local mtime" begin
        tmp_dir = mktempdir()
        try
            local_h5 = joinpath(tmp_dir, "Pat23_preprocessed.h5")
            write(local_h5, fill(UInt8(0x11), 4096))
            old_dig = "767f8b4469285ed54a35c2926bbb4235"
            new_dig = "92aee97258e8a4b4e13a5a3cde42c370"
            XC._write_local_xnat_meta(local_h5, old_dig; last_modified="2026-11-24T10:31:01Z", modified_by="jm")

            # Simulate local save growing local_h5 and giving it a newer local mtime than rabczak's upload
            write(local_h5, fill(UInt8(0x22), 8192))
            touch(local_h5)

            remote_older_than_local_touch = (
                found=true,
                size=Int64(5000),
                digest=new_dig,
                last_modified_utc=Dates.now(Dates.UTC) - Dates.Day(2),
                uri="/remote/Pat23",
                modified_by="rabczak",
                status_last_modified="2026-12-03T22:57:39.672Z"
            )
            @test XC._compare_remote_against_local(remote_older_than_local_touch, local_h5) == (true, "digest_changed")

            # Same digest change with same size on remote must also trigger digest_changed
            remote_same_sz = (
                found=true,
                size=Int64(8192),
                digest=new_dig,
                last_modified_utc=Dates.now(Dates.UTC) - Dates.Day(2),
                uri="/remote/Pat23",
                modified_by="rabczak",
                status_last_modified="2026-12-03T22:57:39.672Z"
            )
            @test XC._compare_remote_against_local(remote_same_sz, local_h5) == (true, "digest_changed")
        finally
            rm(tmp_dir; recursive=true, force=true)
        end
    end

    @testset "2. Unchanged remote preserves local autosaves (Test 13 guard)" begin
        tmp_dir = mktempdir()
        try
            local_h5 = joinpath(tmp_dir, "local_autosaved.h5")
            write(local_h5, fill(UInt8(0x01), 4096))
            same_dig = "8c62c57c69b46590cc9797bc5594cfb2"
            XC._write_local_xnat_meta(local_h5, same_dig; last_modified="2026-11-18T14:30:15Z", modified_by="jm")

            # Local autosave grows file and updates mtime while XNAT stays untouched
            write(local_h5, fill(UInt8(0x02), 8192))
            same_remote_no_ts = (found=true, size=Int64(4096), digest=same_dig, last_modified_utc=nothing, uri="/x")
            @test XC._compare_remote_against_local(same_remote_no_ts, local_h5) == (false, "up_to_date")

            same_remote_older_ts = (
                found=true,
                size=Int64(4096),
                digest=same_dig,
                last_modified_utc=Dates.DateTime(2026, 11, 18, 14, 30, 15),
                uri="/x",
                modified_by="jm",
                status_last_modified="2026-11-18T14:30:15Z"
            )
            @test XC._compare_remote_against_local(same_remote_older_ts, local_h5) == (false, "up_to_date")
        finally
            rm(tmp_dir; recursive=true, force=true)
        end
    end

    @testset "3. Remote status.json updates (modified_by or status timestamp) trigger refresh even when digest matches" begin
        tmp_dir = mktempdir()
        try
            local_h5 = joinpath(tmp_dir, "status_change.h5")
            write(local_h5, fill(UInt8(0x03), 4096))
            dig = "8c62c57c69b46590cc9797bc5594cfb2"
            XC._write_local_xnat_meta(local_h5, dig; last_modified="2026-12-03T16:00:00Z", modified_by="jm")

            # Make local mtime very recent (e.g. local touch after remote status update)
            touch(local_h5)

            # A. Different modified_by with same digest/size and older status ts than local mtime
            rem_mod_by = (
                found=true,
                size=Int64(4096),
                digest=dig,
                last_modified_utc=Dates.DateTime(2026, 12, 3, 16, 0, 0),
                uri="/x",
                modified_by="rabczak",
                status_last_modified="2026-12-03T16:00:00Z"
            )
            @test XC._compare_remote_against_local(rem_mod_by, local_h5) == (true, "remote_modified_by_changed")

            # B. Newer remote status.json timestamp than baseline status timestamp (even if older than local mtime)
            rem_newer_ts = (
                found=true,
                size=Int64(4096),
                digest=dig,
                last_modified_utc=Dates.DateTime(2026, 12, 3, 22, 57, 39),
                uri="/x",
                modified_by="jm",
                status_last_modified="2026-12-03T22:57:39Z"
            )
            @test XC._compare_remote_against_local(rem_newer_ts, local_h5) == (true, "remote_newer")

            # C. When baseline.last_modified >= info.last_modified_utc and digest+size+user match,
            # having an older local file mtime (e.g. compaction before status upload) must NOT trigger spurious re-download
            run(`touch -d "2026-12-03T15:00:00Z" $local_h5`)
            rem_just_uploaded = (
                found=true,
                size=Int64(4096),
                digest=dig,
                last_modified_utc=Dates.DateTime(2026, 12, 3, 15, 30, 0),
                uri="/x",
                modified_by="jm",
                status_last_modified="2026-12-03T15:30:00Z"
            )
            @test XC._compare_remote_against_local(rem_just_uploaded, local_h5) == (false, "up_to_date")
        finally
            rm(tmp_dir; recursive=true, force=true)
        end
    end

    @testset "4. No sidecar: size mismatch & MD5 mismatch never suppressed by local mtime; matching MD5 caches sidecar" begin
        tmp_dir = mktempdir()
        try
            # A. Size mismatch with no sidecar and older remote ts
            h5_sz = joinpath(tmp_dir, "nosidecar_size.h5")
            write(h5_sz, fill(UInt8(0x41), 4096))
            rem_sz = (
                found=true,
                size=Int64(5120),
                digest="0123456789abcdef0123456789abcdef",
                last_modified_utc=Dates.now(Dates.UTC) - Dates.Day(1),
                uri="/x"
            )
            @test XC._compare_remote_against_local(rem_sz, h5_sz) == (true, "size_changed")
            @test !isfile(XC._xnat_meta_path(h5_sz))

            # B. Same size, different bytes/MD5, older remote ts: must return digest_changed and NOT pollute sidecar
            h5_md5 = joinpath(tmp_dir, "nosidecar_md5.h5")
            write(h5_md5, fill(UInt8(0x42), 4096))
            local_md5 = XC._compute_local_md5(h5_md5)
            @test length(local_md5) == 32
            other_md5 = local_md5 == "00000000000000000000000000000000" ? "11111111111111111111111111111111" : "00000000000000000000000000000000"
            rem_md5_diff = (
                found=true,
                size=Int64(4096),
                digest=other_md5,
                last_modified_utc=Dates.now(Dates.UTC) - Dates.Day(1),
                uri="/x"
            )
            @test XC._compare_remote_against_local(rem_md5_diff, h5_md5) == (true, "digest_changed")
            @test !isfile(XC._xnat_meta_path(h5_md5))

            # C. Same size, matching MD5, older remote ts: up_to_date and caches sidecar cleanly
            rem_md5_same = (
                found=true,
                size=Int64(4096),
                digest=local_md5,
                last_modified_utc=Dates.now(Dates.UTC) - Dates.Day(1),
                uri="/x",
                modified_by="jm",
                status_last_modified="2026-12-03T10:00:00Z"
            )
            @test XC._compare_remote_against_local(rem_md5_same, h5_md5) == (false, "up_to_date")
            @test isfile(XC._xnat_meta_path(h5_md5))
            b = XC._read_local_xnat_baseline(h5_md5)
            @test b.digest == local_md5
            @test b.modified_by == "jm"
            @test b.last_modified == "2026-12-03T10:00:00Z"

            # D. Pat51 regression: no sidecar, local file LARGER than remote (autosave growth),
            # older remote status.json, same user -> up_to_date; different modifier -> remote_modified_by_changed
            h5_grown = joinpath(tmp_dir, "nosidecar_grown.h5")
            write(h5_grown, fill(UInt8(0x43), 8192))
            rem_ts_dt = Dates.now(Dates.UTC) - Dates.Day(10)
            rem_ts_str = Dates.format(rem_ts_dt, Dates.dateformat"yyyy-mm-ddTHH:MM:SS.sss")
            rem_grown_same_user = (
                found=true,
                size=Int64(4096),
                digest="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                last_modified_utc=rem_ts_dt,
                uri="/x",
                modified_by="jm",
                status_last_modified=rem_ts_str
            )
            @test XC._compare_remote_against_local(rem_grown_same_user, h5_grown; current_user="jm") == (false, "up_to_date")
            rem_grown_other_user = (
                found=true,
                size=Int64(4096),
                digest="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                last_modified_utc=rem_ts_dt,
                uri="/x",
                modified_by="rabczak",
                status_last_modified=rem_ts_str
            )
            @test XC._compare_remote_against_local(rem_grown_other_user, h5_grown; current_user="jm") == (true, "remote_modified_by_changed")

            # E. Baseline sidecar recorded with remote size/digest on locally-grown file:
            # unchanged remote -> up_to_date, future remote upload -> digest_changed
            XC._write_local_xnat_meta(h5_grown, "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
                last_modified=rem_ts_str, modified_by="jm")
            # Rewrite sidecar size to remote baseline size (simulating hydrated baseline on grown file)
            meta_p = XC._xnat_meta_path(h5_grown)
            write(meta_p, replace(read(meta_p, String), "\"size\":8192" => "\"size\":4096"))
            @test XC._compare_remote_against_local(rem_grown_same_user, h5_grown; current_user="jm") == (false, "up_to_date")
            rem_grown_updated = (
                found=true,
                size=Int64(4096),
                digest="bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                last_modified_utc=rem_ts_dt,
                uri="/x",
                modified_by="jm",
                status_last_modified=rem_ts_str
            )
            @test XC._compare_remote_against_local(rem_grown_updated, h5_grown; current_user="jm") == (true, "digest_changed")
        finally
            rm(tmp_dir; recursive=true, force=true)
        end
    end

    @testset "5. Mock XNAT download: _should_skip_existing honors changed digest & creates .local_conflict_*.bak" begin
        XA.clear_jsession_cache!()
        tmp_dir = mktempdir()
        remote_bytes = Vector{UInt8}(undef, 4096)
        for i in eachindex(remote_bytes)
            remote_bytes[i] = UInt8((i * 7 + 13) % 256)
        end
        remote_tmp = joinpath(tmp_dir, "remote_src.h5")
        write(remote_tmp, remote_bytes)
        remote_dig = XC._compute_local_md5(remote_tmp)
        rm(remote_tmp; force=true)
        @test length(remote_dig) == 32

        local_orig_bytes = fill(UInt8(0xAA), 6144)
        subj = "FDM_DPI-2024-7-KRN_Prostata_bimodal__PETPSMA_0__Pat23"
        proj = "Prostata_bimodal_PIPELINE"
        target_h5 = joinpath(tmp_dir, "$(subj)_preprocessed.h5")
        write(target_h5, fill(UInt8(0x01), 4096))
        XC._write_local_xnat_meta(target_h5, "767f8b4469285ed54a35c2926bbb4235"; last_modified="2026-11-24T10:00:00Z", modified_by="jm")
        # Modify local cache file after baseline
        write(target_h5, local_orig_bytes)

        port, srv = Sockets.listenany(Sockets.IPv4(127, 0, 0, 1), 0)
        stop_srv = Ref(false)
        srv_task = @async begin
            while !stop_srv[] && isopen(srv)
                sock = try Sockets.accept(srv) catch; break end
                try
                    req_line = isopen(sock) ? readline(sock) : ""
                    while isopen(sock)
                        ln = readline(sock)
                        isempty(ln) && break
                    end
                    if occursin("/data/JSESSION", req_line)
                        b = "FRESH_TEST_SESS"
                        write(sock, "HTTP/1.1 200 OK\r\nContent-Length: $(ncodeunits(b))\r\nConnection: close\r\n\r\n$b")
                    elseif occursin("/resources/MEDEYE3D/files?", req_line)
                        res = Dict("ResultSet" => Dict("Result" => [Dict(
                            "Name" => "$(subj)_preprocessed.h5",
                            "Size" => string(length(remote_bytes)),
                            "digest" => remote_dig,
                            "URI" => "/data/projects/$proj/subjects/$subj/resources/MEDEYE3D/files/$(subj)_preprocessed.h5"
                        )]))
                        b = JSON.json(res)
                        write(sock, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: $(ncodeunits(b))\r\nConnection: close\r\n\r\n$b")
                    elseif occursin("/resources/ANNOTATIONS/files/status.json", req_line)
                        b = "{\"modified_by\":\"rabczak\",\"last_modified\":\"2026-12-03T22:57:39.672Z\",\"updated_at\":\"2026-12-03T22:57:39.672Z\"}"
                        write(sock, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: $(ncodeunits(b))\r\nConnection: close\r\n\r\n$b")
                    elseif occursin("/files/$(subj)_preprocessed.h5", req_line)
                        write(sock, "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: $(length(remote_bytes))\r\nConnection: close\r\n\r\n")
                        write(sock, remote_bytes)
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

        try
            creds = XA.XnatCredentials(server_url="http://127.0.0.1:$port", alias="a", secret="s", username="jm")
            # Ensure get_remote_preprocessed_info returns new fields cleanly
            info = XC.get_remote_preprocessed_info(creds, proj, subj)
            @test info.found == true
            @test info.digest == remote_dig
            @test info.modified_by == "rabczak"
            @test info.status_last_modified == "2026-12-03T22:57:39.672Z"

            # Even with force=false, changed digest must NOT be skipped
            dl_ok = XC.download_preprocessed_hdf5(creds, proj, subj, target_h5; force=false)
            @test dl_ok == true
            @test read(target_h5) == remote_bytes

            # Sidecar updated to remote metadata
            b_after = XC._read_local_xnat_baseline(target_h5)
            @test b_after.digest == remote_dig
            @test b_after.modified_by == "rabczak"
            @test b_after.last_modified == "2026-12-03T22:57:39.672Z"

            # Conflict backup preserves exact un-uploaded local bytes
            baks = filter(fn -> occursin(".local_conflict_", fn) && endswith(fn, ".bak"), readdir(tmp_dir))
            @test length(baks) == 1
            bak_path = joinpath(tmp_dir, baks[1])
            @test read(bak_path) == local_orig_bytes
            @test isfile(bak_path * ".xnat_meta.json")
            # Backup does not end in .h5, so HDF5 cache discovery ignores it
            @test !endswith(lowercase(baks[1]), ".h5")
        finally
            stop_srv[] = true
            XA.clear_jsession_cache!()
            try close(srv) catch; end
            try wait(srv_task) catch; end
            rm(tmp_dir; recursive=true, force=true)
        end
    end

    @testset "6. Read-only check against actual local Pat23 cache vs remote XNAT metadata" begin
        real_pat23 = joinpath(
            homedir(), ".medeye3d", "xnat_cache", "Prostata_bimodal_PIPELINE",
            "FDM_DPI-2024-7-KRN_Prostata_bimodal__PETPSMA_0__Pat23",
            "FDM_DPI-2024-7-KRN_Prostata_bimodal__PETPSMA_0__Pat23_preprocessed.h5"
        )
        if isfile(real_pat23)
            mt_before = mtime(real_pat23)
            sz_before = filesize(real_pat23)
            meta_before = isfile(XC._xnat_meta_path(real_pat23)) ? read(XC._xnat_meta_path(real_pat23)) : UInt8[]

            xnat_pat23_info = (
                found=true,
                size=Int64(1924596719),
                digest="92aee97258e8a4b4e13a5a3cde42c370",
                last_modified_utc=Dates.DateTime(2026, 12, 3, 22, 57, 39),
                uri="/data/projects/Prostata_bimodal_PIPELINE/subjects/FDM_DPI-2024-7-KRN_Prostata_bimodal__PETPSMA_0__Pat23/resources/MEDEYE3D/files/FDM_DPI-2024-7-KRN_Prostata_bimodal__PETPSMA_0__Pat23_preprocessed.h5",
                modified_by="rabczak",
                status_last_modified="2026-12-03T22:57:39.672"
            )
            @test XC._compare_remote_against_local(xnat_pat23_info, real_pat23) == (true, "digest_changed")

            # Verify test is strictly read-only on user's Pat23 cache
            @test mtime(real_pat23) == mt_before
            @test filesize(real_pat23) == sz_before
            meta_after = isfile(XC._xnat_meta_path(real_pat23)) ? read(XC._xnat_meta_path(real_pat23)) : UInt8[]
            @test meta_after == meta_before
        else
            @info "Skipping live Pat23 read-only check (cache file not present)"
            @test true
        end
    end

    @testset "7. Suffixed subject isolation (Pat23_fused / Pat23_rabczak_recovered never alias onto Pat23)" begin
        XA.clear_jsession_cache!()
        base_lbl = "FDM_DPI-2024-7-KRN_Prostata_bimodal__PETPSMA_0__Pat23"
        fused_lbl = "$(base_lbl)_fused"
        rab_lbl = "$(base_lbl)_rabczak_recovered"

        subjs_payload = Ref(Dict("ResultSet" => Dict("Result" => [
            Dict("label" => base_lbl, "ID" => "S_BASE")
        ])))
        port, srv = Sockets.listenany(Sockets.IPv4(127, 0, 0, 1), 0)
        stop_srv = Ref(false)
        srv_task = @async begin
            while !stop_srv[] && isopen(srv)
                sock = try Sockets.accept(srv) catch; break end
                try
                    req_line = isopen(sock) ? readline(sock) : ""
                    while isopen(sock)
                        ln = readline(sock)
                        isempty(ln) && break
                    end
                    if occursin("/data/JSESSION", req_line)
                        b = "ISO_TEST_SESS"
                        write(sock, "HTTP/1.1 200 OK\r\nContent-Length: $(ncodeunits(b))\r\nConnection: close\r\n\r\n$b")
                    elseif occursin("/subjects?", req_line)
                        b = JSON.json(subjs_payload[])
                        write(sock, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: $(ncodeunits(b))\r\nConnection: close\r\n\r\n$b")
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

        try
            creds = XA.XnatCredentials(server_url="http://127.0.0.1:$port", alias="a", secret="s", username="jm")
            # Suffixed labels not yet on XNAT must NEVER alias to base Pat23
            @test XC.resolve_subject_label(creds, "Prostata_bimodal_PIPELINE", fused_lbl) == fused_lbl
            @test XC.resolve_subject_label(creds, "Prostata_bimodal_PIPELINE", rab_lbl) == rab_lbl
            # Shorthand "pat23" / "Pat23" still resolves cleanly
            @test XC.resolve_subject_label(creds, "Prostata_bimodal_PIPELINE", "pat23") == base_lbl
            @test XC.resolve_subject_label(creds, "Prostata_bimodal_PIPELINE", "Pat23") == base_lbl

            # Even when Pat23_fused appears FIRST in subject list on XNAT, "pat23" still prefers exact Pat23
            subjs_payload[] = Dict("ResultSet" => Dict("Result" => [
                Dict("label" => fused_lbl, "ID" => "S_FUSED"),
                Dict("label" => rab_lbl, "ID" => "S_RAB"),
                Dict("label" => base_lbl, "ID" => "S_BASE")
            ]))
            @test XC.resolve_subject_label(creds, "Prostata_bimodal_PIPELINE", "pat23") == base_lbl
            @test XC.resolve_subject_label(creds, "Prostata_bimodal_PIPELINE", fused_lbl) == fused_lbl
            @test XC.resolve_subject_label(creds, "Prostata_bimodal_PIPELINE", rab_lbl) == rab_lbl

            # Verify LesionMetadataWindow anchors Pat<N> at end-of-string
            @test match(r"[pP]at\d+$", fused_lbl) === nothing
            @test match(r"[pP]at\d+$", rab_lbl) === nothing
            @test match(r"[pP]at\d+$", base_lbl) !== nothing
            lmw_src = read(joinpath(dirname(@__DIR__), "src", "display", "LesionMetadataWindow.jl"), String)
            @test length(collect(eachmatch(r"match\(r\"\[pP\]at\\d\+\$\", subj\)", lmw_src))) >= 2
        finally
            stop_srv[] = true
            XA.clear_jsession_cache!()
            try close(srv) catch; end
            try wait(srv_task) catch; end
        end
    end
end
