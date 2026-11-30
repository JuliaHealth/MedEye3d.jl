module InferenceClient

using Sockets
using JSON
using Base64
using MedImages
using ..ConnectedComponents

try
    using CUDA: CuArray
catch
end

export start_python_worker, run_helpnet_inference, run_nninteractive, run_bone_subsegmentation_remote,
       insert_patch!, preload_ct_for_nninteractive, send_json_request,
       prompt_start_ai_models, is_worker_reachable, is_ai_enabled, set_ai_enabled!,
       get_last_ai_error, set_last_ai_error!, find_ai_script, get_inference_dir,
       run_heatgdt, is_heatgdt_available, precompute_heatgdt_diffusivity, clear_heatgdt_diffusivity!,
       warmup_heatgdt!

"""
    read_with_timeout(conn::TCPSocket, timeout_s::Real=30.0) -> String

Read from a TCP socket with a timeout. Closes the socket and throws if the read
doesn't complete within `timeout_s` seconds. Prevents hanging on ghost listeners.
"""
function read_with_timeout(conn::Sockets.TCPSocket, timeout_s::Real=30.0)::String
    result_ch = Channel{Any}(1)
    reader = @async begin
        try
            data = read(conn, String)
            put!(result_ch, data)
        catch e
            put!(result_ch, e)
        end
    end
    # Wait for result or timeout
    deadline = time() + timeout_s
    while !isready(result_ch)
        if time() > deadline
            try; close(conn); catch; end
            throw(ErrorException("TCP read timed out after $(timeout_s)s — AI worker not responding"))
        end
        sleep(0.05)
    end
    result = take!(result_ch)
    if result isa Exception
        throw(result)
    end
    return result::String
end

global PYTHON_PROC = nothing
const AI_ENABLED = Ref{Bool}(true)
const LAST_AI_ERROR = Ref{String}("")

"""
    get_last_ai_error() -> String

Returns the most recent descriptive error encountered when starting or communicating with the AI worker.
"""
function get_last_ai_error()::String
    return LAST_AI_ERROR[]
end

"""
    set_last_ai_error!(err::String)

Sets the most recent descriptive error message for AI worker diagnostics.
"""
function set_last_ai_error!(err::String)
    LAST_AI_ERROR[] = err
    return err
end

"""
    find_ai_script(script_name::String) -> String

Finds the absolute path to an AI helper script across development, bundled, installed, and user directories.
"""
function find_ai_script(script_name::String)::String
    candidates = [
        joinpath(dirname(Sys.BINDIR), "scripts", "ai", script_name),
        joinpath(Sys.BINDIR, "scripts", "ai", script_name),
        normpath(joinpath(@__DIR__, "..", "..", "scripts", "ai", script_name)),
        joinpath(pwd(), "scripts", "ai", script_name),
        joinpath(homedir(), ".medeye3d", "scripts", "ai", script_name)
    ]
    for c in candidates
        if isfile(c)
            return normpath(c)
        end
    end
    return ""
end

"""
    get_inference_dir() -> String

Returns a verified writable directory for temporary inference volume data exchange with the AI container.
"""
function get_inference_dir()::String
    # 1. Dev directory if exists and writable
    dev_dir = normpath(joinpath(@__DIR__, "..", "..", "tmp_inference"))
    if isdir(dirname(dev_dir))
        try
            mkpath(dev_dir)
            test_file = joinpath(dev_dir, ".perm_test")
            write(test_file, "test")
            rm(test_file; force=true)
            return dev_dir
        catch
        end
    end
    # 2. User profile directory
    user_dir = joinpath(homedir(), ".medeye3d", "tmp_inference")
    try
        mkpath(user_dir)
        return user_dir
    catch
    end
    # 3. System temp directory
    tmp_dir = joinpath(tempdir(), "medeye3d_inference")
    mkpath(tmp_dir)
    return tmp_dir
end

"""
    is_ai_enabled() -> Bool

Returns whether AI inference models are currently enabled for this session.
"""
function is_ai_enabled()::Bool
    return AI_ENABLED[]
end

"""
    set_ai_enabled!(val::Bool)

Enables or disables AI inference models for this session.
"""
function set_ai_enabled!(val::Bool)
    AI_ENABLED[] = val
    if !val
        ENV["MEDEYE3D_START_AI"] = "0"
    else
        ENV["MEDEYE3D_START_AI"] = "1"
    end
    return val
end

"""
    get_ai_host()::String

Returns the remote or local AI worker hostname / IP address configured via `MEDEYE3D_AI_HOST`
(defaults to `"127.0.0.1"` for local execution or SSH port-forwarded tunnel).
"""
function get_ai_host()::String
    return get(ENV, "MEDEYE3D_AI_HOST", "127.0.0.1")
end

"""
    get_ai_port(default_port=5006)::Int

Returns the AI worker TCP port configured via `MEDEYE3D_AI_PORT` (defaults to 5006).
"""
function get_ai_port(default_port=5006)::Int
    return parse(Int, get(ENV, "MEDEYE3D_AI_PORT", string(default_port)))
end

"""
    is_worker_reachable(; host=get_ai_host(), port=get_ai_port())::Bool

Quickly tests if the AI worker TCP server is reachable and responding to commands.
"""
function is_worker_reachable(; host=get_ai_host(), port=get_ai_port())::Bool
    try
        conn = connect(host, port)
        write(conn, JSON.json(Dict("command" => "ping")))
        resp_str = read_with_timeout(conn, 5.0)
        close(conn)
        resp = JSON.parse(resp_str)
        return get(resp, "status", "") == "success"
    catch
        return false
    end
end

"""
    prompt_start_ai_models(args::Vector{String}=ARGS) -> Bool

Prompts the user on startup whether to run the local AI inference models (nnInteractive & HELPNet).
Checks CLI flags (`--ai` / `--no-ai`), environment variables (`MEDEYE3D_START_AI`),
persistent configuration, and native OS dialogs.
"""
function prompt_start_ai_models(args::Vector{String}=ARGS)::Bool
    # 1. CLI flags have highest priority
    if any(a -> a in ("--no-ai", "--disable-ai", "--without-ai"), args)
        println("[InferenceClient] AI inference models disabled via CLI flag.")
        set_ai_enabled!(false)
        return false
    end
    if any(a -> a in ("--ai", "--enable-ai", "--with-ai"), args)
        println("[InferenceClient] AI inference models enabled via CLI flag.")
        set_ai_enabled!(true)
        return true
    end

    # 2. Environment variable
    env_ai = lowercase(strip(get(ENV, "MEDEYE3D_START_AI", "")))
    if env_ai in ("0", "false", "no", "disable", "disabled")
        println("[InferenceClient] AI inference models disabled via MEDEYE3D_START_AI.")
        set_ai_enabled!(false)
        return false
    elseif env_ai in ("1", "true", "yes", "enable", "enabled")
        println("[InferenceClient] AI inference models enabled via MEDEYE3D_START_AI.")
        set_ai_enabled!(true)
        return true
    end

    # 3. Headless / automated / CI environment
    if haskey(ENV, "CI") || get(ENV, "MEDEYE3D_NONINTERACTIVE", "") in ("1", "true")
        println("[InferenceClient] Headless / CI environment detected. Defaulting to viewer mode.")
        set_ai_enabled!(false)
        return false
    end

    # 4. Persistent configuration
    cfg_path = joinpath(homedir(), ".medeye3d_display_config.json")
    if isfile(cfg_path)
        try
            cfg = JSON.parse(read(cfg_path, String))
            pref = lowercase(strip(get(cfg, "start_ai_models", "ask")))
            if pref in ("always", "true", "yes", "enable")
                println("[InferenceClient] AI inference models enabled via saved preference.")
                set_ai_enabled!(true)
                return true
            elseif pref in ("never", "false", "no", "disable")
                println("[InferenceClient] AI inference models disabled via saved preference.")
                set_ai_enabled!(false)
                return false
            end
        catch e
            @debug "Failed to read display config: $e"
        end
    end

    # 5. If already reachable, inform user and use it
    if is_worker_reachable()
        println("[InferenceClient] AI Worker is already active at $(get_ai_host()):$(get_ai_port()).")
        set_ai_enabled!(true)
        return true
    end

    # 6. Docker/AI prompt disabled -- default to viewer-only mode.
    #    AI inference can still be enabled via CLI flags (--ai), env var (MEDEYE3D_START_AI=1),
    #    or saved preference in ~/.medeye3d_display_config.json {"start_ai_models": "always"}.
    println("[InferenceClient] AI inference models dialog skipped (disabled). Use --ai flag or config to enable.")
    set_ai_enabled!(false)
    return false
end

function send_json_request(req::Dict; port=get_ai_port(), timeout_s=3600.0)
    host = get_ai_host()
    try
        conn = connect(host, port)
        write(conn, JSON.json(req))
        resp_str = read_with_timeout(conn, timeout_s)
        close(conn)
        return JSON.parse(resp_str)
    catch e
        return Dict("status" => "error", "message" => string(e))
    end
end

"""
    start_python_worker(worker_script_path::String = "") -> Bool

Ensures the MedEye3d AI inference worker is reachable at host:port.
If not running locally, attempts to start it via Docker (or local Python).
Returns `true` if connected successfully, or `false` otherwise.
"""
function start_python_worker(worker_script_path::String = "")::Bool
    host = get_ai_host()
    port = get_ai_port()
    println("[InferenceClient] Ensuring MedEye3d AI Worker is reachable at $host:$port..."); flush(stdout)

    # 1. If already connected, return immediately
    if is_worker_reachable(; host=host, port=port)
        println("[InferenceClient] AI Worker is ready and connected at $host:$port."); flush(stdout)
        set_ai_enabled!(true)
        set_last_ai_error!("")
        try verify_docker_code_sync() catch end
        return true
    end

    fatal_launcher_error = false

    # 2. Try to start local worker if host is local
    if host in ("127.0.0.1", "localhost")
        if Sys.iswindows()
            # Try start_docker_worker.ps1
            ps_script = find_ai_script("start_docker_worker.ps1")
            inf_dir = get_inference_dir()
            if !isempty(ps_script)
                println("[InferenceClient] Launching Windows Docker AI worker ($ps_script)..."); flush(stdout)
                try
                    out_buf = IOBuffer()
                    err_buf = IOBuffer()
                    cmd = `powershell -NoProfile -ExecutionPolicy Bypass -File $ps_script -Port $port -InferenceDir $inf_dir`
                    proc = run(pipeline(ignorestatus(cmd), stdout=out_buf, stderr=err_buf), wait=true)
                    out_str = String(take!(out_buf))
                    err_str = String(take!(err_buf))
                    exit_code = proc.exitcode

                    if !isempty(out_str)
                        print("[InferenceClient] Docker launcher: $out_str"); flush(stdout)
                    end
                    if !isempty(err_str)
                        print("[InferenceClient] Docker launcher stderr: $err_str"); flush(stdout)
                    end

                    if exit_code != 0
                        err_reason = if exit_code == 1
                            "Docker CLI not found in PATH. Please install Docker Desktop (https://www.docker.com) and ensure 'docker' is in your system PATH."
                        elseif exit_code == 2
                            "Docker Desktop daemon is not running. Please start Docker Desktop and ensure the Docker engine is running."
                        elseif exit_code == 3
                            "Failed to build Docker image 'medeye3d-ai:latest'. Check Docker Desktop logs and disk space."
                        elseif exit_code == 4
                            "Docker image 'medeye3d-ai:latest' not found."
                        elseif exit_code == 5
                            "Failed to start Docker container 'medeye3d-ai'. Check Docker Desktop logs."
                        else
                            "Docker launch script exited with code $exit_code: $(strip(err_str))"
                        end
                        set_last_ai_error!(err_reason)
                        println("[InferenceClient ERROR] $err_reason"); flush(stdout)
                        fatal_launcher_error = true
                    end
                catch e
                    err_msg = "Failed to run Docker launcher script: $e"
                    set_last_ai_error!(err_msg)
                    println("[InferenceClient ERROR] $err_msg"); flush(stdout)
                    fatal_launcher_error = true
                end
            else
                err_msg = "Could not find 'start_docker_worker.ps1' in application bundle or repository."
                set_last_ai_error!(err_msg)
                println("[InferenceClient WARNING] $err_msg"); flush(stdout)
            end

            # If Docker launch had fatal error and port is not open, check local Python worker fallback
            if !is_worker_reachable(; host=host, port=port)
                py_script = !isempty(worker_script_path) && isfile(worker_script_path) ?
                    worker_script_path :
                    find_ai_script("python_worker.py")
                if !isempty(py_script) && isfile(py_script)
                    has_py = try
                        run(pipeline(`python -c "import torch"`, stdout=devnull, stderr=devnull), wait=true)
                        true
                    catch
                        false
                    end
                    if has_py
                        println("[InferenceClient] Attempting local python_worker.py fallback..."); flush(stdout)
                        try
                            run(`python $py_script`, wait=false)
                            fatal_launcher_error = false
                        catch e
                            println("[InferenceClient] Local python worker launch notice: $e"); flush(stdout)
                        end
                    end
                end
            end
        else
            docker_script = find_ai_script("start_docker_worker.sh")
            if !isempty(docker_script)
                out_buf = IOBuffer()
                err_buf = IOBuffer()
                cmd = `bash $docker_script`
                proc = run(pipeline(ignorestatus(cmd), stdout=out_buf, stderr=err_buf), wait=true)
                out_str = String(take!(out_buf))
                err_str = String(take!(err_buf))
                if proc.exitcode != 0
                    err_reason = "Docker script 'start_docker_worker.sh' failed with exit code $(proc.exitcode): $(strip(err_str))"
                    set_last_ai_error!(err_reason)
                    println("[InferenceClient ERROR] $err_reason"); flush(stdout)
                    fatal_launcher_error = true
                end
            else
                err_msg = "Could not find 'start_docker_worker.sh'"
                set_last_ai_error!(err_msg)
                println("[InferenceClient WARNING] $err_msg"); flush(stdout)
            end
        end
    end

    # If launcher failed fatally and port is definitely not reachable, return immediately without 45s sleep loop
    if fatal_launcher_error && !is_worker_reachable(; host=host, port=port)
        println("[InferenceClient] Aborting AI connection: Docker launcher encountered fatal error and AI port $port is offline."); flush(stdout)
        return false
    end

    # 3. Wait up to 45 seconds for the Python TCP server to be reachable & responsive
    connected = false
    for i in 1:45
        if is_worker_reachable(; host=host, port=port)
            println("[InferenceClient] AI Worker is ready at $host:$port."); flush(stdout)
            connected = true
            set_ai_enabled!(true)
            set_last_ai_error!("")
            try verify_docker_code_sync() catch end
            break
        end
        if i % 10 == 0
            println("[InferenceClient] Waiting for AI Worker to initialize ($i/45s)..."); flush(stdout)
        end
        sleep(1)
    end

    if !connected
        timeout_msg = "AI Worker not responsive at $host:$port after 45s (GPU model loading timeout or container exited)."
        set_last_ai_error!(timeout_msg)
        println("[InferenceClient] Notice: $timeout_msg"); flush(stdout)
        println("[InferenceClient] For remote GPU server over SSH, ensure tunnel is active: ssh -N -L $port:localhost:$port user@server"); flush(stdout)
        return false
    end
    return true
end

"""
Verify the Docker container is running the correct python_worker.py code.
Checks that INFERENCE_LOCK exists — if missing, the container is running stale code.
"""
function verify_docker_code_sync()
    try
        result = read(`docker exec medeye3d-ai grep -c INFERENCE_LOCK /app/python_worker.py`, String)
        count = parse(Int, strip(result))
        if count < 2
            @error "[InferenceClient] CRITICAL: Docker container running OLD python_worker.py without INFERENCE_LOCK! Run: docker rm -f medeye3d-ai && bash scripts/ai/start_docker_worker.sh"
        else
            println("[InferenceClient] ✓ Docker code sync verified (INFERENCE_LOCK present)"); flush(stdout)
        end
    catch e
        @warn "[InferenceClient] Could not verify Docker code sync: $e"
    end
end

function extract_patch(vol::Array{Float32, 3}, cx::Int, cy::Int, cz::Int; patch_size::Int=64, pad_val::Float32=0.0f0)
    w, h, d = size(vol)
    patch = fill(pad_val, patch_size, patch_size, patch_size)
    
    hw = patch_size ÷ 2
    
    src_x1 = max(1, cx - hw)
    src_x2 = min(w, cx + (patch_size - hw - 1))
    dst_x1 = 1 + (src_x1 - (cx - hw))
    dst_x2 = patch_size - ((cx + (patch_size - hw - 1)) - src_x2)

    src_y1 = max(1, cy - hw)
    src_y2 = min(h, cy + (patch_size - hw - 1))
    dst_y1 = 1 + (src_y1 - (cy - hw))
    dst_y2 = patch_size - ((cy + (patch_size - hw - 1)) - src_y2)

    src_z1 = max(1, cz - hw)
    src_z2 = min(d, cz + (patch_size - hw - 1))
    dst_z1 = 1 + (src_z1 - (cz - hw))
    dst_z2 = patch_size - ((cz + (patch_size - hw - 1)) - src_z2)
    
    patch[dst_x1:dst_x2, dst_y1:dst_y2, dst_z1:dst_z2] .= vol[src_x1:src_x2, src_y1:src_y2, src_z1:src_z2]
    return patch
end

function insert_patch!(vol::AbstractArray{T, 3}, patch::AbstractArray{<:Real, 3}, cx::Int, cy::Int, cz::Int; label_val::T=T(1)) where T
    w, h, d = size(vol)
    pw, ph, pd = size(patch)
    
    hw = pw ÷ 2
    hh = ph ÷ 2
    hd = pd ÷ 2
    
    src_x1 = max(1, cx - hw)
    src_x2 = min(w, cx + (pw - hw - 1))
    dst_x1 = 1 + (src_x1 - (cx - hw))
    dst_x2 = pw - ((cx + (pw - hw - 1)) - src_x2)

    src_y1 = max(1, cy - hh)
    src_y2 = min(h, cy + (ph - hh - 1))
    dst_y1 = 1 + (src_y1 - (cy - hh))
    dst_y2 = ph - ((cy + (ph - hh - 1)) - src_y2)

    src_z1 = max(1, cz - hd)
    src_z2 = min(d, cz + (pd - hd - 1))
    dst_z1 = 1 + (src_z1 - (cz - hd))
    dst_z2 = pd - ((cz + (pd - hd - 1)) - src_z2)
    
    mask_slice = patch[dst_x1:dst_x2, dst_y1:dst_y2, dst_z1:dst_z2]
    
    @views target_slice = vol[src_x1:src_x2, src_y1:src_y2, src_z1:src_z2]
    for i in eachindex(mask_slice)
        if mask_slice[i] > 0
            target_slice[i] = label_val
        end
    end
    vol[src_x1:src_x2, src_y1:src_y2, src_z1:src_z2] .= target_slice
end

function run_helpnet_inference(ct_vol::Array{Float32, 3}, pet_vol::Array{Float32, 3}, points_vol::Union{Nothing, Array{Float32, 3}}, cx::Int, cy::Int, cz::Int; port=get_ai_port())
    if !is_ai_enabled()
        println("[InferenceClient] HELPNet inference skipped: AI models are disabled."); flush(stdout)
        return nothing
    end

    # Docker container (medeye3d-ai) is started once at app startup — here we only communicate via TCP

    out_dir = get_inference_dir()
    mkpath(out_dir)
    
    ct_patch = extract_patch(ct_vol, cx, cy, cz, pad_val=-1000.0f0)
    pet_patch = extract_patch(pet_vol, cx, cy, cz, pad_val=0.0f0)
    # HELPNet expects a SINGLE center point as its 3rd input channel, NOT a full scribble mask.
    # When given multiple scribble voxels, HELPNet's attention is confused and returns 0 predictions.
    # The scribble coordinates are used to determine (cx,cy,cz) which centers the 64³ patch — 
    # the model then segments around this single point.
    point_patch = zeros(Float32, 64, 64, 64)
    point_patch[33, 33, 33] = 1.0f0  # single center point in the 64³ patch
    
    ct_path = joinpath(out_dir, "ct_in.nii.gz")
    pet_path = joinpath(out_dir, "pet_in.nii.gz")
    point_path = joinpath(out_dir, "point_in.nii.gz")
    
    dummy_sp = (1.0, 1.0, 1.0)
    dummy_or = (0.0, 0.0, 0.0)
    dummy_dir = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    
    im_ct = MedImage(voxel_data=ct_patch, spacing=dummy_sp, origin=dummy_or, direction=dummy_dir, image_type=MedImages.MedImage_data_struct.MRI_type, image_subtype=MedImages.MedImage_data_struct.CT_subtype, patient_id="dummy")
    im_pet = MedImage(voxel_data=pet_patch, spacing=dummy_sp, origin=dummy_or, direction=dummy_dir, image_type=MedImages.MedImage_data_struct.MRI_type, image_subtype=MedImages.MedImage_data_struct.CT_subtype, patient_id="dummy")
    im_pt = MedImage(voxel_data=point_patch, spacing=dummy_sp, origin=dummy_or, direction=dummy_dir, image_type=MedImages.MedImage_data_struct.MRI_type, image_subtype=MedImages.MedImage_data_struct.CT_subtype, patient_id="dummy")
    
    MedImages.create_nii_from_medimage(im_ct, ct_path)
    MedImages.create_nii_from_medimage(im_pet, pet_path)
    MedImages.create_nii_from_medimage(im_pt, point_path)
    
    req = Dict(
        "command" => "helpnet",
        "ct_path" => "/tmp/medeye3d_inference/$(basename(ct_path))",
        "pet_path" => "/tmp/medeye3d_inference/$(basename(pet_path))",
        "point_path" => "/tmp/medeye3d_inference/$(basename(point_path))",
        "out_dir" => "/tmp/medeye3d_inference"
    )
    
    host = get_ai_host()
    conn = nothing
    for attempt in 1:3
        try
            conn = connect(host, port)
            break
        catch e
            if attempt < 3
                sleep(1.0)
            end
        end
    end
    if conn === nothing
        last_err = get_last_ai_error()
        detail = isempty(last_err) ? "Is Docker container 'medeye3d-ai' running? Check Docker Desktop or run start_docker_worker.ps1." : last_err
        set_last_ai_error!("Connection refused at $host:$port ($detail)")
        println("[InferenceClient ERROR] Failed to connect to Python Worker at $host:$port: connection refused. $detail"); flush(stdout)
        return nothing
    end

    try
        write(conn, JSON.json(req))
        resp_str = read_with_timeout(conn, 60.0)
        close(conn)
        
        resp = JSON.parse(resp_str)
        if resp["status"] == "success"
            pred_file = basename(resp["prediction_path"])
            local_pred_path = joinpath(out_dir, pred_file)
            pred_im = MedImages.load_image(local_pred_path, "unknown")
            raw_mask = Array{UInt8}(pred_im.voxel_data)
            # Post-process: extract only largest connected component using GPU/CPU KernelAbstractions
            clean_mask = try
                ConnectedComponents.extract_largest_connected_component(raw_mask)
            catch lcc_err
                println("[InferenceClient] HELPNet post-processing (LCC) fallback to raw mask: $lcc_err"); flush(stdout)
                raw_mask
            end
            println("[InferenceClient] HELPNet post-processing (LCC): $(count(raw_mask .> 0)) -> $(count(clean_mask .> 0)) voxels"); flush(stdout)
            set_last_ai_error!("")
            return clean_mask
        else
            err_msg = string(get(resp, "message", "Unknown error from HELPNet worker"))
            set_last_ai_error!("HELPNet error: $err_msg")
            println("[InferenceClient ERROR] Python Worker Error: $err_msg"); flush(stdout)
            return nothing
        end
    catch e
        set_last_ai_error!("Failed to communicate with Python Worker at $host:$port: $e")
        println("[InferenceClient ERROR] Failed to communicate with Python Worker at $host:$port: $e"); flush(stdout)
        return nothing
    end
end

function run_helpnet_inference(ct_vol::Array{Float32, 3}, pet_vol::Array{Float32, 3}, cx::Int, cy::Int, cz::Int; port=get_ai_port())
    return run_helpnet_inference(ct_vol, pet_vol, nothing, cx, cy, cz; port=port)
end

"""
    run_nninteractive(ct_vol, pet_vol, scribble_coords, cx, cy, cz; port=get_ai_port(), autozoom=true)

Run nnInteractive segmentation. `scribble_coords` is a `Vector{Vector{Int}}` of
0-indexed [x,y,z] coordinates — avoids the expensive `findall` + full-volume allocation.
Supports inline base64 mask transfer from Docker (skips NIfTI file I/O).
"""
function run_nninteractive(ct_vol::Array{Float32, 3}, pet_vol::Array{Float32, 3},
                          scribble_coords::Vector{Vector{Int}},
                          negative_coords::Vector{Vector{Int}},
                          cx::Int, cy::Int, cz::Int;
                          port=get_ai_port(), autozoom=true, spacing::Tuple=(1.0, 1.0, 1.0))
    if !is_ai_enabled()
        println("[InferenceClient] nnInteractive inference skipped: AI models are disabled."); flush(stdout)
        return nothing
    end

    out_dir = get_inference_dir()
    mkpath(out_dir)
    
    if isempty(scribble_coords)
        error("No scribble coordinates provided for NNInteractive. No fallbacks allowed.")
    end
    
    # Include spacing in hash so cached files with wrong spacing are invalidated
    ct_hash = hash((ct_vol, spacing))
    ct_path = joinpath(out_dir, "nn_ct_$(ct_hash).nii.gz")
    
    if !isfile(ct_path)
        sp = spacing; dummy_or = (0.0, 0.0, 0.0)
        dummy_dir = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        im_ct = MedImage(voxel_data=ct_vol, spacing=sp, origin=dummy_or, direction=dummy_dir, image_type=MedImages.MedImage_data_struct.MRI_type, image_subtype=MedImages.MedImage_data_struct.CT_subtype, patient_id="dummy")
        MedImages.create_nii_from_medimage(im_ct, ct_path)
        println("[InferenceClient] CT saved with spacing=$sp: $ct_path"); flush(stdout)
    end
    
    req = Dict(
        "command" => "nninteractive",
        "ct_path" => "/tmp/medeye3d_inference/$(basename(ct_path))",
        "scribble_coords" => scribble_coords,
        "negative_coords" => negative_coords,
        "out_dir" => "/tmp/medeye3d_inference",
        "autozoom" => autozoom,
        "inline_result" => true  # Request inline base64 mask transfer
    )
    
    host = get_ai_host()
    conn = nothing
    for attempt in 1:3
        try
            conn = connect(host, port)
            break
        catch e
            if attempt < 3
                sleep(1.0)
            end
        end
    end
    if conn === nothing
        last_err = get_last_ai_error()
        detail = isempty(last_err) ? "Is Docker container 'medeye3d-ai' running? Check Docker Desktop or run start_docker_worker.ps1." : last_err
        set_last_ai_error!("Connection refused at $host:$port ($detail)")
        println("[InferenceClient ERROR] Failed to connect to Python Worker at $host:$port: connection refused. $detail"); flush(stdout)
        return nothing
    end

    try
        write(conn, JSON.json(req))
        resp_str = read_with_timeout(conn, 60.0)
        close(conn)
        
        resp = JSON.parse(resp_str)
        if resp["status"] == "success"
            set_last_ai_error!("")
            # Prefer inline base64 transfer (no file I/O)
            if haskey(resp, "mask_b64")
                raw = base64decode(resp["mask_b64"])
                shape = Tuple(resp["mask_shape"])
                bbox = resp["bbox"]  # [[x1,x2], [y1,y2], [z1,z2]] in ZYX
                sub_mask = reshape(reinterpret(UInt8, raw), Tuple(resp["sub_shape"]))
                # Insert sub-mask into full-size output at bbox position
                full_mask = zeros(UInt8, shape)
                z1, z2 = bbox[1][1]+1, bbox[1][2]
                y1, y2 = bbox[2][1]+1, bbox[2][2]
                x1, x2 = bbox[3][1]+1, bbox[3][2]
                full_mask[x1:x2, y1:y2, z1:z2] .= sub_mask
                return full_mask
            else
                # Fallback: read from NIfTI file
                pred_file = basename(resp["prediction_path"])
                local_pred_path = joinpath(out_dir, pred_file)
                pred_im = MedImages.load_image(local_pred_path, "unknown")
                return Array{UInt8}(pred_im.voxel_data)
            end
        else
            err_msg = string(get(resp, "message", "Unknown error from nnInteractive worker"))
            set_last_ai_error!("nnInteractive error: $err_msg")
            println("[InferenceClient ERROR] Python Worker Error: $err_msg"); flush(stdout)
            return nothing
        end
    catch e
        set_last_ai_error!("Failed to communicate with Python Worker at $host:$port: $e")
        println("[InferenceClient ERROR] Failed to communicate with Python Worker at $host:$port: $e"); flush(stdout)
        return nothing
    end
end

# Legacy API: accept points_vol (3D volume) and extract coords internally
function run_nninteractive(ct_vol::Array{Float32, 3}, pet_vol::Array{Float32, 3}, points_vol::Union{Nothing, Array{Float32, 3}}, cx::Int, cy::Int, cz::Int; port=get_ai_port(), autozoom=true, spacing::Tuple=(1.0, 1.0, 1.0))
    if points_vol === nothing || count(points_vol .> 0) == 0
        error("No user-painted scribbles provided for NNInteractive. No fallbacks allowed.")
    end
    scribble_indices = findall(points_vol .> 0)
    scribble_coords = [[c[1]-1, c[2]-1, c[3]-1] for c in scribble_indices]
    
    negative_indices = findall(points_vol .< 0)
    negative_coords = [[c[1]-1, c[2]-1, c[3]-1] for c in negative_indices]
    
    return run_nninteractive(ct_vol, pet_vol, scribble_coords, negative_coords, cx, cy, cz; port=port, autozoom=autozoom, spacing=spacing)
end

"""
    preload_ct_for_nninteractive(ct_vol; port=get_ai_port())

Preload CT into Docker nnInteractive GPU memory for faster subsequent inference.
Fire-and-forget — runs in a background thread. Errors are logged but don't propagate.
"""
function preload_ct_for_nninteractive(ct_vol::Array{Float32, 3}; port=get_ai_port(), spacing::Tuple=(1.0, 1.0, 1.0))
    if !is_ai_enabled()
        return nothing
    end
    Threads.@spawn begin
        try
            host = get_ai_host()
            # Fast check if AI server is listening before doing any heavy I/O
            test_conn = try
                connect(host, port)
            catch
                return nothing
            end
            close(test_conn)

            out_dir = get_inference_dir()
            mkpath(out_dir)
            
            ct_hash = hash((ct_vol, spacing))
            ct_path = joinpath(out_dir, "nn_ct_$(ct_hash).nii.gz")
            
            # Save CT to NIfTI if not already on disk
            if !isfile(ct_path)
                sp = spacing
                dummy_or = (0.0, 0.0, 0.0)
                dummy_dir = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
                im_ct = MedImage(voxel_data=ct_vol, spacing=sp, origin=dummy_or,
                    direction=dummy_dir,
                    image_type=MedImages.MedImage_data_struct.MRI_type,
                    image_subtype=MedImages.MedImage_data_struct.CT_subtype,
                    patient_id="dummy")
                MedImages.create_nii_from_medimage(im_ct, ct_path)
                println("[InferenceClient] CT saved for preload with spacing=$sp: $ct_path"); flush(stdout)
            end
            
            req = Dict(
                "command" => "preload_ct",
                "ct_path" => "/tmp/medeye3d_inference/$(basename(ct_path))",
                "out_dir" => "/tmp/medeye3d_inference"
            )
            
            conn = connect(host, port)
            write(conn, JSON.json(req))
            resp_str = read_with_timeout(conn, 30.0)
            close(conn)
            
            resp = JSON.parse(resp_str)
            if resp["status"] == "success"
                println("[InferenceClient] CT preloaded into nnInteractive GPU ✓"); flush(stdout)
            else
                println("[InferenceClient] CT preload warning: $(resp["message"])"); flush(stdout)
            end
        catch e
            # Non-fatal — preload is an optimization, not a requirement
            println("[InferenceClient] CT preload failed (non-fatal): $e"); flush(stdout)
        end
    end
    return nothing
end

"""
    run_bone_subsegmentation_remote(lesion_mask::Array{UInt8, 3}, bone_mask::Array{UInt8, 3}, spacing; port=get_ai_port())

Run PyTorch-based bone subsegmentation remotely on the Docker container's GPU using Base64 inline transfer.
Returns `(surface_mask, marrow_mask)` as `Array{Bool, 3}`.
"""
function run_bone_subsegmentation_remote(lesion_mask::AbstractArray{T, 3}, bone_mask::AbstractArray{U, 3}, spacing; port=get_ai_port()) where {T, U}
    if !is_ai_enabled()
        return nothing, nothing
    end
    shape = size(lesion_mask)
    
    # Pack as UInt8
    lesion_uint8 = convert(Array{UInt8, 3}, lesion_mask .> 0)
    bone_uint8 = convert(Array{UInt8, 3}, bone_mask .> 0)
    
    lesion_b64 = base64encode(lesion_uint8)
    bone_b64 = base64encode(bone_uint8)
    
    req = Dict(
        "command" => "bone_subsegmentation",
        "shape" => collect(shape),
        "spacing" => collect(spacing),
        "lesion_mask_b64" => lesion_b64,
        "bone_mask_b64" => bone_b64
    )
    
    host = get_ai_host()
    try
        conn = connect(host, port)
        write(conn, JSON.json(req))
        resp_str = read_with_timeout(conn, 30.0)
        close(conn)
        
        resp = JSON.parse(resp_str)
        if resp["status"] == "success"
            surf_raw = base64decode(resp["surf_mask_b64"])
            marr_raw = base64decode(resp["marr_mask_b64"])
            
            surf_arr = reshape(reinterpret(UInt8, surf_raw), shape) .> 0
            marr_arr = reshape(reinterpret(UInt8, marr_raw), shape) .> 0
            
            return surf_arr, marr_arr
        else
            println("[InferenceClient ERROR] Bone Subsegmentation failed: $(resp["message"])"); flush(stdout)
            return nothing, nothing
        end
    catch e
        println("[InferenceClient ERROR] Failed to communicate with Python Worker at $host:$port: $e"); flush(stdout)
        return nothing, nothing
    end
end

# ── Heat-GDT Native Julia Inference ─────────────────────────────────────────
# Unlike HELPNet/nnInteractive, Heat-GDT runs entirely in Julia — no Docker needed.
# The edge network produces a diffusivity field D(x) once per volume load.
# Interactive clicks then run a lightweight PDE solver on the precomputed field.

const _heatgdt_diffusivity = Ref{Union{Nothing, Array{Float32, 3}}}(nothing)
const _heatgdt_edge_map = Ref{Union{Nothing, Array{Float32, 3}}}(nothing)
const _heatgdt_diffusivity_tp = Ref{Int}(-1)  # Which TP index the current diffusivity belongs to

"""
    is_heatgdt_available() -> Bool

Checks if the Heat-GDT diffusivity field has been precomputed for the current volume.
"""
function is_heatgdt_available()::Bool
    return _heatgdt_diffusivity[] !== nothing
end

"""
    precompute_heatgdt_diffusivity(diffusivity_vol::Array{Float32, 3}; tp_index::Int=-1)

Stores a precomputed diffusivity field D(x) for the current volume.
Called when a study is loaded and the diffusivity dataset exists in the HDF5 file.
"""
function precompute_heatgdt_diffusivity(diffusivity_vol::Array{Float32, 3}; tp_index::Int=-1)
    _heatgdt_diffusivity[] = diffusivity_vol
    _heatgdt_diffusivity_tp[] = tp_index
    @info "[InferenceClient] Heat-GDT diffusivity field loaded ($(size(diffusivity_vol)), tp=$tp_index)"
end

"""
    clear_heatgdt_diffusivity!()

Clears the cached diffusivity field. Called when switching time points
so the GPU buffer can be re-uploaded with the new TP's diffusivity.
"""
function clear_heatgdt_diffusivity!()
    _heatgdt_diffusivity[] = nothing
    _heatgdt_diffusivity_tp[] = -1
end

"""
    run_heatgdt(ct_vol::Array{Float32,3}, pet_vol::Array{Float32,3},
                points_vol::Array{Float32,3}, cx::Int, cy::Int, cz::Int;
                K::Int=200, dt::Float32=0.16f0, theta::Float32=0.001044f0, tau::Float32=0.0001f0)

Run Heat-GDT interactive segmentation on a 64³ patch centered at (cx, cy, cz).
Uses learned champion TotalSeg-Edge-PDE parameters (Epoch 105) and BFS connected-component extraction.
Uses precomputed diffusivity field if available, otherwise falls back to constant diffusivity.

Returns a binary `Array{UInt8, 3}` mask (64³ patch coordinates), or `nothing` on failure.
"""
function run_heatgdt(ct_vol::Array{Float32,3}, pet_vol::Array{Float32,3},
                     points_vol::Array{Float32,3}, cx::Int, cy::Int, cz::Int;
                     K::Int=200, dt::Float32=0.16f0, theta::Float32=0.001044f0, tau::Float32=0.0001f0,
                     spacing::NTuple{3,Real}=(1.0, 1.0, 1.0), s_boost::Float32=1.0f0,
                     edge_params::Union{Nothing, NTuple{4, Real}, NTuple{10, Real}, NTuple{12, Real}, AbstractVector{<:Real}}=nothing,
                     raw_heat_out::Union{Nothing, Base.RefValue}=nothing)
    
    # Extract 64³ diffusivity patch
    D_patch = if _heatgdt_diffusivity[] !== nothing
        extract_patch(_heatgdt_diffusivity[], cx, cy, cz; pad_val=1.0f0)
    else
        # Fallback: uniform diffusivity (no edge information)
        @warn "[InferenceClient] Heat-GDT: No precomputed diffusivity. Using uniform D=1.0."
        ones(Float32, 64, 64, 64)
    end

    if edge_params !== nothing
        ep = Float32.(edge_params)
        is_directional = length(ep) >= 10 && ep[10] > 0.5f0
        E_barrier = (length(ep) >= 11 && ep[11] > 0.05f0) ? ep[11] : 0.35f0
        is_tubular = length(ep) >= 12 && ep[12] > 0.5f0
        if is_tubular && s_boost > 1.25f0
            s_boost = 1.25f0
        end
        
        E_raw = -log.(clamp.(D_patch, 1.0f-5, 1.0f0)) .* 0.09905025f0
        D_eff = similar(D_patch)
        
        if is_directional
            p_xp, p_xm, p_yp, p_ym, p_zp, p_zm = ep[1:6]
            E_bg = ep[7]
            edge_clip = ep[8]
            gamma_eff = ep[9]
            sx, sy, sz = Float32.(spacing)
            
            for z in 1:64, y in 1:64, x in 1:64
                disp_x = (Float32(x) - 33.0f0) * sx
                disp_y = (Float32(y) - 33.0f0) * sy
                disp_z = (Float32(z) - 33.0f0) * sz
                dist2 = disp_x^2 + disp_y^2 + disp_z^2
                
                E_peak_dir = if dist2 < 1.0f-8
                    if is_tubular
                        min(p_xp, p_xm, p_yp, p_ym, p_zp, p_zm)
                    else
                        (p_xp + p_xm + p_yp + p_ym + p_zp + p_zm) / 6.0f0
                    end
                else
                    inv_dist = 1.0f0 / sqrt(dist2)
                    dx = disp_x * inv_dist
                    dy = disp_y * inv_dist
                    dz = disp_z * inv_dist
                    
                    w_xp = max(dx, 0.0f0)^2
                    w_xm = max(-dx, 0.0f0)^2
                    w_yp = max(dy, 0.0f0)^2
                    w_ym = max(-dy, 0.0f0)^2
                    w_zp = max(dz, 0.0f0)^2
                    w_zm = max(-dz, 0.0f0)^2
                    
                    w_xp * p_xp + w_xm * p_xm + w_yp * p_yp + w_ym * p_ym + w_zp * p_zp + w_zm * p_zm
                end
                
                e_val = E_raw[x, y, z]
                if e_val >= E_barrier
                    D_eff[x, y, z] = 1.0f-5
                else
                    e_scale = 1.0f0 / max(E_peak_dir - E_bg, 0.02f0)
                    e_rel = clamp((e_val - E_bg) * e_scale, 0.0f0, 1.0f0)
                    if e_rel >= edge_clip
                        D_eff[x, y, z] = 1.0f-5
                    else
                        D_eff[x, y, z] = clamp(exp(-gamma_eff * e_rel), 1.0f-5, 1.0f0)
                    end
                end
            end
            D_patch = D_eff
        elseif ep[2] > 0.0f0  # isotropic mode
            E_bg, E_scale, gamma_eff, edge_clip = ep[1:4]
            E_rel = clamp.((E_raw .- E_bg) .* E_scale, 0.0f0, 1.0f0)
            D_eff = clamp.(exp.(-gamma_eff .* E_rel), 1.0f-5, 1.0f0)
            barrier_mask = (E_rel .>= edge_clip) .| (E_raw .>= E_barrier)
            D_eff[barrier_mask] .= 1.0f-5
            D_patch = D_eff
        end
    end

    if s_boost != 1.0f0
        D_patch = clamp.(D_patch .^ s_boost, 1.0f-5, 1.0f0)
    end
    
    # Create seed from the painted scribble points
    seed_mask = extract_patch(points_vol, cx, cy, cz; pad_val=0.0f0)
    
    # Ensure at least one seed voxel if the patch extraction somehow missed it
    if sum(seed_mask) == 0
        seed_mask[33, 33, 33] = 1.0f0
    end
    
    # Reshape for batch dimension: (X, Y, Z, B)
    D_4d = reshape(D_patch, 64, 64, 64, 1)
    seed_4d = reshape(seed_mask, 64, 64, 64, 1)
    
    try
        # Try GPU path first
        D_gpu = nothing
        seed_gpu = nothing
        use_gpu = false
        
        try
            # Attempt CUDA
            D_gpu = CuArray{Float32}(D_4d)
            seed_gpu = CuArray{Float32}(seed_4d)
            use_gpu = true
        catch
            # CPU fallback
            D_gpu = D_4d
            seed_gpu = seed_4d
        end
        
        # Run heat diffusion with replicate (Neumann zero-flux) boundary conditions.
        # This matches the Vulkan compute shader (diffuse_step.comp) exactly:
        #   neighbor = clamp(pos ± 1, 0, dims-1)
        #
        # For GPU arrays, we use a pad→crop approach to avoid per-element indexing:
        #   padded = pad_replicate(u)   — adds 1 voxel on each side (replicating edges)
        #   neighbor = padded[shifted_range]
        #   face_D = 0.5*(D_center + D_neighbor_padded)
        
        N = 64  # patch size
        
        # Helper: replicate-pad a 3D (N,N,N,1) array by 1 on each side → (N+2,N+2,N+2,1)
        # Then extract shifted neighbor views
        function _replicate_pad(arr)
            # arr is (N, N, N, B) where B=1
            # Pad each spatial dim by 1 on each side using edge replication
            s = size(arr)
            padded = similar(arr, s[1]+2, s[2]+2, s[3]+2, s[4])
            # Copy center
            padded[2:end-1, 2:end-1, 2:end-1, :] .= arr
            # Replicate edges (6 faces)
            padded[1, :, :, :] .= padded[2, :, :, :]
            padded[end, :, :, :] .= padded[end-1, :, :, :]
            padded[:, 1, :, :] .= padded[:, 2, :, :]
            padded[:, end, :, :] .= padded[:, end-1, :, :]
            padded[:, :, 1, :] .= padded[:, :, 2, :]
            padded[:, :, end, :] .= padded[:, :, end-1, :]
            return padded
        end
        
        # Precompute face conductivities with replicate boundaries
        D_padded = _replicate_pad(D_gpu)
        # Neighbor D values extracted from padded array
        D_xp_nbr = D_padded[3:N+2, 2:N+1, 2:N+1, :]  # x+1
        D_xm_nbr = D_padded[1:N,   2:N+1, 2:N+1, :]  # x-1
        D_yp_nbr = D_padded[2:N+1, 3:N+2, 2:N+1, :]  # y+1
        D_ym_nbr = D_padded[2:N+1, 1:N,   2:N+1, :]  # y-1
        D_zp_nbr = D_padded[2:N+1, 2:N+1, 3:N+2, :]  # z+1
        D_zm_nbr = D_padded[2:N+1, 2:N+1, 1:N,   :]  # z-1
        
        # Face-averaged conductivities using harmonic mean to prevent leakage across sharp barriers
        eps_face = 1.0f-7
        D_xp = (2.0f0 .* D_gpu .* D_xp_nbr) ./ (D_gpu .+ D_xp_nbr .+ eps_face)
        D_xm = (2.0f0 .* D_gpu .* D_xm_nbr) ./ (D_gpu .+ D_xm_nbr .+ eps_face)
        D_yp = (2.0f0 .* D_gpu .* D_yp_nbr) ./ (D_gpu .+ D_yp_nbr .+ eps_face)
        D_ym = (2.0f0 .* D_gpu .* D_ym_nbr) ./ (D_gpu .+ D_ym_nbr .+ eps_face)
        D_zp = (2.0f0 .* D_gpu .* D_zp_nbr) ./ (D_gpu .+ D_zp_nbr .+ eps_face)
        D_zm = (2.0f0 .* D_gpu .* D_zm_nbr) ./ (D_gpu .+ D_zm_nbr .+ eps_face)
        
        # Normalized inverse-squared spacing weights for anisotropic grids
        dx, dy, dz = Float32(spacing[1]), Float32(spacing[2]), Float32(spacing[3])
        min_sp = (dx > 0 && dy > 0 && dz > 0) ? min(dx, dy, dz) : 1.0f0
        wx = (dx > 0) ? (min_sp / dx)^2 : 1.0f0
        wy = (dy > 0) ? (min_sp / dy)^2 : 1.0f0
        wz = (dz > 0) ? (min_sp / dz)^2 : 1.0f0

        # Run heat diffusion (K steps of the PDE: ∂u/∂t = ∇·(D∇u))
        u = seed_gpu
        for k in 1:K
            # Replicate-pad current heat field
            u_padded = _replicate_pad(u)
            
            # Extract shifted neighbors from padded array
            u_xp = u_padded[3:N+2, 2:N+1, 2:N+1, :]
            u_xm = u_padded[1:N,   2:N+1, 2:N+1, :]
            u_yp = u_padded[2:N+1, 3:N+2, 2:N+1, :]
            u_ym = u_padded[2:N+1, 1:N,   2:N+1, :]
            u_zp = u_padded[2:N+1, 2:N+1, 3:N+2, :]
            u_zm = u_padded[2:N+1, 2:N+1, 1:N,   :]
            
            flux = wx .* (D_xp .* (u_xp .- u) .+ D_xm .* (u_xm .- u)) .+
                   wy .* (D_yp .* (u_yp .- u) .+ D_ym .* (u_ym .- u)) .+
                   wz .* (D_zp .* (u_zp .- u) .+ D_zm .* (u_zm .- u))
            u = u .+ dt .* flux
            # Maintain continuous Dirichlet heat source at seed (matching Vulkan compute shader)
            u = max.(u, seed_gpu)
        end
        
        # Extract mask via sigmoid thresholding
        if raw_heat_out !== nothing
            u_cpu = use_gpu ? Array(u[:, :, :, 1]) : copy(u[:, :, :, 1])
            raw_heat_out[] = u_cpu
        end
        mask_field = 1.0f0 ./ (1.0f0 .+ exp.(-(u .- theta) ./ tau))
        
        # Move to CPU and binarize
        mask_cpu = use_gpu ? Array(mask_field[:, :, :, 1]) : mask_field[:, :, :, 1]
        binary_mask = UInt8.(mask_cpu .> 0.5f0)
        
        # Post-process: extract connected component from seed voxels (Protocol B)
        clean_mask = zeros(UInt8, 64, 64, 64)
        seed_pts = findall(seed_mask .> 0.5f0)
        if !isempty(seed_pts)
            # Find closest binary_mask voxel if seed voxel wasn't above threshold
            active_seeds = Tuple{Int, Int, Int}[]
            for pt in seed_pts
                if binary_mask[pt] > 0
                    push!(active_seeds, (pt[1], pt[2], pt[3]))
                end
            end
            if isempty(active_seeds)
                # Expand search near primary seed (33, 33, 33)
                p0 = seed_pts[1]
                min_d2 = Inf
                best_pt = nothing
                for dz in -3:3, dy in -3:3, dx in -3:3
                    qx, qy, qz = p0[1] + dx, p0[2] + dy, p0[3] + dz
                    if 1 <= qx <= 64 && 1 <= qy <= 64 && 1 <= qz <= 64
                        if binary_mask[qx, qy, qz] > 0
                            d2 = dx^2 + dy^2 + dz^2
                            if d2 < min_d2
                                min_d2 = d2
                                best_pt = (qx, qy, qz)
                            end
                        end
                    end
                end
                if best_pt !== nothing
                    push!(active_seeds, best_pt)
                end
            end

            if !isempty(active_seeds)
                queue = copy(active_seeds)
                for s in queue
                    clean_mask[s[1], s[2], s[3]] = 0x01
                end
                head = 1
                shifts = ((-1,0,0), (1,0,0), (0,-1,0), (0,1,0), (0,0,-1), (0,0,1))
                while head <= length(queue)
                    qx, qy, qz = queue[head]
                    head += 1
                    for (dx, dy, dz) in shifts
                        nx, ny, nz = qx + dx, qy + dy, qz + dz
                        if 1 <= nx <= 64 && 1 <= ny <= 64 && 1 <= nz <= 64
                            if binary_mask[nx, ny, nz] > 0 && clean_mask[nx, ny, nz] == 0
                                clean_mask[nx, ny, nz] = 0x01
                                push!(queue, (nx, ny, nz))
                            end
                        end
                    end
                end
            else
                clean_mask = binary_mask
            end
        else
            clean_mask = try
                ConnectedComponents.extract_largest_connected_component(binary_mask)
            catch lcc_err
                binary_mask
            end
        end
        
        voxels = count(clean_mask .> 0)
        println("[InferenceClient] Heat-GDT: $(voxels) voxels segmented (K=$K, θ=$theta, τ=$tau)"); flush(stdout)
        set_last_ai_error!("")
        return clean_mask
        
    catch e
        err_msg = "Heat-GDT inference failed: $e"
        set_last_ai_error!(err_msg)
        println("[InferenceClient ERROR] $err_msg"); flush(stdout)
        return nothing
    end
end

"""
    warmup_heatgdt!()

Precompile/warm up the Heat-GDT PDE solver and connected component extractor
so the first user click/stroke responds instantaneously without JIT latency.
"""
function warmup_heatgdt!()
    try
        dummy_ct = zeros(Float32, 64, 64, 64)
        dummy_pet = zeros(Float32, 64, 64, 64)
        dummy_pts = zeros(Float32, 64, 64, 64)
        dummy_pts[33, 33, 33] = 1.0f0
        # Run a quick 2-step solve to compile all internal kernels, broadcast loops, and BFS queues
        run_heatgdt(dummy_ct, dummy_pet, dummy_pts, 33, 33, 33; K=2)
        @info "[InferenceClient] Heat-GDT solver warmed up and precompiled."
    catch e
        @debug "[InferenceClient] Heat-GDT warmup skipped: $e"
    end
end

end # module
