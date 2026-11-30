module MedEye3dApp

using MedEye3d
using MedEye3d.ForDisplayStructs
using MedEye3d.DataStructs
using MedEye3d.StructsManag
using MedEye3d.SegmentationDisplay
using MedEye3d.MakieEvents
using MedEye3d.LesionMetadataWindow
using MedEye3d.LesionAssociation
using MedImages
using ColorTypes
using Logging
using Statistics
using LinearAlgebra
using Dates
using GLMakie
import Observables
import GLFW
import HDF5
import JSON

const MEH = MedEye3d.SegmentationDisplay.MakieEventHandlers

# ── Clipboard safety patch ────────────────────────────────────────────────────
# Makie's editabletext calls InteractiveUtils.clipboard() directly on Ctrl+C/V.
# In Docker / headless environments without xclip/xsel this throws a hard error.
# Monkey-patch to silently degrade instead of crashing the app.
try
    import InteractiveUtils
    if Sys.islinux()
        try
            InteractiveUtils.clipboard("__clipboard_test__")
        catch
            @eval InteractiveUtils function clipboard(x::AbstractString)
                try
                    open(`xclip -selection clipboard`, "w") do io
                        print(io, x)
                    end
                catch
                    @warn "Clipboard not available (no xclip/xsel). Text not copied." maxlog=1
                end
            end
            @eval InteractiveUtils function clipboard()
                try
                    return read(`xclip -selection clipboard -o`, String)
                catch
                    return ""
                end
            end
            println("[STARTUP] Patched InteractiveUtils.clipboard for headless/Docker environment"); flush(stdout)
        end
    end
catch; end

export julia_main

"""
    get_writable_log_dir() -> String

Returns a writable directory path for application log files on Windows.
Priority order:
  1. MEDEYE3D_LOG_DIR environment variable
  2. Custom log directory set by the installer (stored in `log_config.json` in the app data/ dir)
  3. `%APPDATA%\\MedEye3D\\logs` or `%LOCALAPPDATA%\\MedEye3D\\logs`
  4. `tempdir()`
"""
function get_writable_log_dir()::String
    # 1. Environment variable override
    env_log_dir = get(ENV, "MEDEYE3D_LOG_DIR", "")
    if !isempty(env_log_dir)
        try
            mkpath(env_log_dir)
            return env_log_dir
        catch
        end
    end

    # 2. Installer-configured log directory (log_config.json in app bundle)
    #    Use Sys.BINDIR for runtime path (works in PackageCompiler compiled apps)
    #    Sys.BINDIR points to {app}/bin/ at runtime
    app_root = dirname(Sys.BINDIR)
    for cfg_candidate in [
        joinpath(app_root, "data", "log_config.json"),    # {app}/data/log_config.json (installer writes here)
        joinpath(Sys.BINDIR, "log_config.json"),           # {app}/bin/log_config.json (fallback)
    ]
        if isfile(cfg_candidate)
            try
                cfg = JSON.parse(read(cfg_candidate, String))
                custom_dir = get(cfg, "log_dir", "")
                if !isempty(custom_dir)
                    # Handle relative paths (e.g. "docs" or "Documents/MedEye3D_logs")
                    if !isabspath(custom_dir)
                        custom_dir = joinpath(homedir(), "Documents", custom_dir)
                    end
                    try
                        mkpath(custom_dir)
                        return custom_dir
                    catch err
                        # If creation fails, continue search/fallback
                    end
                end
            catch
            end
        end
    end

    # 3. Default: %APPDATA%\MedEye3D\logs or %LOCALAPPDATA%\MedEye3D\logs
    appdata = get(ENV, "APPDATA", "")
    base_dir = if !isempty(appdata) && isdir(appdata)
        joinpath(appdata, "MedEye3D", "logs")
    else
        localappdata = get(ENV, "LOCALAPPDATA", "")
        if !isempty(localappdata) && isdir(localappdata)
            joinpath(localappdata, "MedEye3D", "logs")
        else
            joinpath(tempdir(), "MedEye3D_logs")
        end
    end
    try
        mkpath(base_dir)
        return base_dir
    catch
        return tempdir()
    end
end

"""
    handle_log_cli_args(args::Vector{String})::Cint

Handles log inspection CLI options (--logs, --open-logs, --log-dir, --show-logs, --view-logs, --tail-logs, --follow-logs)
before standard application startup so logs are not cleared or rotated prematurely.
"""
function handle_log_cli_args(args::Vector{String})::Cint
    log_dir = get_writable_log_dir()
    out_log = joinpath(log_dir, "medeye3d_output.log")
    err_log = joinpath(log_dir, "medeye3d_error.log")
    session_log = joinpath(log_dir, "medeye3d_session.log")

    if "--log-dir" in args
        try
            println(stdout, log_dir)
            flush(stdout)
        catch
        end
        return Cint(0)
    elseif "--show-logs" in args || "--view-logs" in args
        try
            println(stdout, "=======================================================")
            println(stdout, " MedEye3D Output Log: $out_log")
            println(stdout, "=======================================================")
            if isfile(out_log)
                print(stdout, read(out_log, String))
            else
                println(stdout, "(No active output log file found at $out_log)")
            end
            println(stdout, "\n=======================================================")
            println(stdout, " MedEye3D Error Log: $err_log")
            println(stdout, "=======================================================")
            if isfile(err_log)
                print(stdout, read(err_log, String))
            else
                println(stdout, "(No error log file found at $err_log)")
            end
            flush(stdout)
        catch
        end
        return Cint(0)
    elseif "--tail-logs" in args || "--follow-logs" in args
        try
            println(stdout, "=======================================================")
            println(stdout, " Tailing MedEye3D Output Log ($out_log)")
            println(stdout, " Press Ctrl+C to stop following")
            println(stdout, "=======================================================")
            flush(stdout)
            if Sys.iswindows()
                run(`powershell.exe -NoProfile -Command "if (Test-Path '$out_log') { Get-Content -Path '$out_log' -Wait -Tail 40 } else { Write-Host 'Waiting for MedEye3D to generate logs at $out_log...'; while (-not (Test-Path '$out_log')) { Start-Sleep -Milliseconds 500 }; Get-Content -Path '$out_log' -Wait -Tail 40 }"`)
            end
        catch
        end
        return Cint(0)
    else # --logs or --open-logs
        try
            println(stdout, "=======================================================")
            println(stdout, " MedEye3D Application Logs")
            println(stdout, "=======================================================")
            println(stdout, " Directory:   $log_dir")
            println(stdout, " Output Log:  $out_log")
            println(stdout, " Error Log:   $err_log")
            println(stdout, " Session Log: $session_log")
            println(stdout, "=======================================================")
            flush(stdout)
            if Sys.iswindows()
                run(`explorer.exe $(replace(log_dir, '/' => '\\'))`)
            end
        catch
        end
        return Cint(0)
    end
end

"""
    run_viewer_loop(mainViewer)

Continuously pumps GLFW OS window events on the main thread and keeps the visualizer and Makie control panel responsive until closed.
"""
function auto_place_windows!(m1_win, m2_win, m3_win)
    monitors = GLFW.GetMonitors()
    n = length(monitors)
    if n >= 2
        if m1_win !== nothing
            pos_x, pos_y = GLFW.GetMonitorPos(monitors[1])
            GLFW.SetWindowPos(m1_win, pos_x + 50, pos_y + 50)
        end
        if m2_win !== nothing
            pos_x, pos_y = GLFW.GetMonitorPos(monitors[2])
            GLFW.SetWindowPos(m2_win, pos_x + 50, pos_y + 50)
        end
    end
    if n >= 3
        if m3_win !== nothing
            pos_x, pos_y = GLFW.GetMonitorPos(monitors[3])
            GLFW.SetWindowPos(m3_win, pos_x + 50, pos_y + 50)
        end
    end
end

function run_viewer_loop(mainViewer, makie_win=nothing)
    window = if !isempty(mainViewer.states) && mainViewer.states[1].mainForDisplayObjects !== nothing
        mainViewer.states[1].mainForDisplayObjects.window
    else
        nothing
    end

    println("MedEye3D main event loop active. Window: ", window !== nothing ? "ready" : "none")
    try
        if get(ENV, "MEDEYE3D_TEST_MODE", "false") == "true"
            println(">> [TEST_MODE] Pumping events and testing M2 launch...")
            for _ in 1:20
                GLFW.PollEvents()
                sleep(0.01)
            end

            println(">> [TEST_MODE] Testing Shift-Scroll Zoom in & out on Main Window...")
            put!(mainViewer.channel, MedEye3d.MakieEvents.ScrollZoomEvent(1.0, 1))
            for _ in 1:10; GLFW.PollEvents(); sleep(0.01); end
            put!(mainViewer.channel, MedEye3d.MakieEvents.ScrollZoomEvent(-1.0, 1))
            for _ in 1:10; GLFW.PollEvents(); sleep(0.01); end

            println(">> [TEST_MODE] Testing double-click zoom & restore on Main Window...")
            put!(mainViewer.channel, MedEye3d.ForDisplayStructs.DoubleClickEvent(x=100, y=100, actualWindowWidth=1100, actualWindowHeight=1100, window_id=1))
            for _ in 1:10; GLFW.PollEvents(); sleep(0.01); end
            put!(mainViewer.channel, MedEye3d.ForDisplayStructs.DoubleClickEvent(x=100, y=100, actualWindowWidth=1100, actualWindowHeight=1100, window_id=1))
            for _ in 1:10; GLFW.PollEvents(); sleep(0.01); end

            println(">> [TEST_MODE] Testing Heat-GDT Wand (W key) & mouse seed/diffusion...")
            # Wait for startup phase to finish loading overlay if still loading
            for _ in 1:100
                if !MedEye3d.SegmentationDisplay.MakieEventHandlers.app_is_loading[]
                    break
                end
                GLFW.PollEvents()
                sleep(0.1)
            end
            println(">> [TEST_MODE] app_is_loading = ", MedEye3d.SegmentationDisplay.MakieEventHandlers.app_is_loading[], ", _vk_heat_uploaded = ", MedEye3d.SegmentationDisplay._vk_heat_uploaded[])
            @assert MedEye3d.SegmentationDisplay._vk_heat_uploaded[] "Heat diffusion not uploaded on startup!"

            # 2. Press W key (Toggle Heat-GDT Wand)
            put!(mainViewer.channel, MedEye3d.ForDisplayStructs.KeyInputFields(scancode=Int32(0), action=GLFW.PRESS))
            for _ in 1:10; GLFW.PollEvents(); sleep(0.01); end

            # 3. Simulate mouse click in image (HeatGDTStartEvent)
            put!(mainViewer.channel, MedEye3d.MakieEvents.HeatGDTStartEvent(256, 256, 1100, 1100, 1))
            for _ in 1:20; GLFW.PollEvents(); sleep(0.01); end

            # 4. Simulate mouse release (HeatGDTStopEvent)
            put!(mainViewer.channel, MedEye3d.MakieEvents.HeatGDTStopEvent(1))
            for _ in 1:10; GLFW.PollEvents(); sleep(0.01); end
            println(">> [TEST_MODE] Heat-GDT Wand seed and diffusion test completed successfully!")

            if makie_win !== nothing
                println(">> [TEST_MODE] Triggering M2 window launch in default mode '$(makie_win.m2_mode[])'...")
                notify(makie_win.trigger_m2)
                for _ in 1:50
                    GLFW.PollEvents()
                    lock(makie_win.ui_lock) do
                        for f in makie_win.ui_queue
                            try; f(); catch e; @warn "UI task failed: $e"; end
                        end
                        empty!(makie_win.ui_queue)
                    end
                    sleep(0.01)
                end

                println(">> [TEST_MODE] Testing Shift-Scroll Zoom on M2 Window...")
                put!(mainViewer.channel, MedEye3d.MakieEvents.ScrollZoomEvent(1.0, 2))
                for _ in 1:10; GLFW.PollEvents(); sleep(0.01); end
                put!(mainViewer.channel, MedEye3d.MakieEvents.ScrollZoomEvent(-1.0, 2))
                for _ in 1:10; GLFW.PollEvents(); sleep(0.01); end

                println(">> [TEST_MODE] Testing double-click zoom & restore on M2 Window...")
                put!(mainViewer.channel, MedEye3d.ForDisplayStructs.DoubleClickEvent(x=100, y=100, actualWindowWidth=1200, actualWindowHeight=800, window_id=2))
                for _ in 1:10; GLFW.PollEvents(); sleep(0.01); end
                put!(mainViewer.channel, MedEye3d.ForDisplayStructs.DoubleClickEvent(x=100, y=100, actualWindowWidth=1200, actualWindowHeight=800, window_id=2))
                for _ in 1:10; GLFW.PollEvents(); sleep(0.01); end

                println(">> [TEST_MODE] Switching M2 to 'Next TP (Quad View)'...")
                makie_win.m2_mode[] = "Next TP (Quad View)"
                for _ in 1:30; GLFW.PollEvents(); sleep(0.01); end

                println(">> [TEST_MODE] Switching M2 to 'Compare Curr/Next TP' (triggers Compare Mode)...")
                makie_win.m2_mode[] = "Compare Curr/Next TP"
                for _ in 1:60; GLFW.PollEvents(); sleep(0.02); end
                try; run(`scrot /tmp/test_compare_curr_next.png`); catch; end

                println(">> [TEST_MODE] Switching M2 back to 'Pure PET (Current TP)' (triggers Main View)...")
                makie_win.m2_mode[] = "Pure PET (Current TP)"
                for _ in 1:30; GLFW.PollEvents(); sleep(0.01); end
            end
            println(">> [TEST_MODE] Test completed successfully without deadlocks or crashes!")
            try
                if isopen(mainViewer.channel)
                    close(mainViewer.channel)
                end
            catch; end
            for _ in 1:20
                GLFW.PollEvents()
                sleep(0.01)
            end
            exit(0)
        end

        if window !== nothing
            GLFW.SetWindowShouldClose(window, false)
        end
        println("Channel open? ", isopen(mainViewer.channel), " window should close? ", window !== nothing ? GLFW.WindowShouldClose(window) : "none"); while isopen(mainViewer.channel) && (window === nothing || !GLFW.WindowShouldClose(window))
            GLFW.PollEvents()
            
            # Process any deferred UI tasks on the main thread
            if makie_win !== nothing
                lock(makie_win.ui_lock) do
                    for f in makie_win.ui_queue
                        try; f(); catch e; @warn "UI task failed: $e"; end
                    end
                    empty!(makie_win.ui_queue)
                end
            end
            
            sleep(0.005)
        end
    catch e
        @error "Exception in viewer loop: $e" exception=(e, catch_backtrace())
    finally
        try
            if isopen(mainViewer.channel)
                close(mainViewer.channel)
            end
        catch; end
        try
            MEH.shutdown_h5_persistence!()
        catch; end
        for _ in 1:20
            try; GLFW.PollEvents(); catch; end
            sleep(0.01)
        end
    end
    println("MedEye3D session finished.")
end

"""
    launch_simple_volume(vol_ct::Array{Float32, 3}, title::String; spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0), quad::Bool=true)

Visualizes a single 3D scalar volume with optional multi-planar QuadView.
"""
function launch_simple_volume(vol_ct::Array{Float32, 3}, title::String; spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0), quad::Bool=true)
    dim_x, dim_y, dim_z = size(vol_ct)
    vol_mask = zeros(Float32, dim_x, dim_y, dim_z)

    min_ct, max_ct = Float32(minimum(vol_ct)), Float32(maximum(vol_ct))
    if min_ct == max_ct
        max_ct += 1.0f0
    end

    textureSpec_ct = TextureSpec{Float32}(
        name="CT",
        isMainImage=true,
        studyType="CT",
        color=RGB(1.0, 1.0, 1.0),
        minAndMaxValue=Float32.([min_ct, min(max_ct, 1500.0f0)])
    )

    textureSpec_mask = TextureSpec{Float32}(
        name="Mask",
        isMainImage=false,
        color=RGB(1.0, 0.0, 0.0),
        minAndMaxValue=Float32.([0, 1]),
        maskContribution=0.5f0,
        isEditable=true
    )

    specs = TextureSpec[deepcopy(textureSpec_ct), deepcopy(textureSpec_mask)]
    tuples = Any[("CT", vol_ct), ("Mask", vol_mask)]

    if quad
        vol_ct_coronal = PermutedDimsArray(vol_ct, (1, 3, 2))
        vol_mask_coronal = PermutedDimsArray(vol_mask, (1, 3, 2))
        spacing_coronal = (spacing[1], spacing[3], spacing[2])

        vol_ct_sagittal = PermutedDimsArray(vol_ct, (2, 3, 1))
        vol_mask_sagittal = PermutedDimsArray(vol_mask, (2, 3, 1))
        spacing_sagittal = (spacing[2], spacing[3], spacing[1])

        voxelDataTupleVector = Vector{Vector{Any}}([
            tuples,
            Any[("Mask", vol_mask)],
            Any[("CT", vol_ct_coronal), ("Mask", vol_mask_coronal)],
            Any[("CT", vol_ct_sagittal), ("Mask", vol_mask_sagittal)]
        ])

        textureSpecArray = Vector{Vector{TextureSpec}}([
            specs,
            TextureSpec[deepcopy(textureSpec_mask)],
            TextureSpec[deepcopy(textureSpec_ct), deepcopy(textureSpec_mask)],
            TextureSpec[deepcopy(textureSpec_ct), deepcopy(textureSpec_mask)]
        ])

        spacings = [[spacing], [spacing], [spacing_coronal], [spacing_sagittal]]
        origins = [[origin], [origin], [origin], [origin]]
    else
        voxelDataTupleVector = Vector{Vector{Any}}([tuples])
        textureSpecArray = Vector{Vector{TextureSpec}}([specs])
        spacings = [[spacing]]
        origins = [[origin]]
    end

    dummyStudySrc = Vector{Vector{Tuple{String,String}}}()
    println("Opening MedEye3D window for: ", title)
    mainViewer = SegmentationDisplay.displayImage(
        dummyStudySrc;
        textureSpecArray=textureSpecArray,
        voxelDataTupleVector=voxelDataTupleVector,
        spacings=spacings,
        origins=origins,
        fractionOfMainImage=Float32(1.0),
        windowWidth=1280,
        quadView=quad
    )

    run_viewer_loop(mainViewer)
end

"""
    launch_demo(; quad::Bool=true)

Launches a standalone interactive 3D medical visualizer with synthetic CT and segmentation mask.
"""
function launch_demo(; quad::Bool=true)
    println("Initializing MedEye3D Demo Visualization...")

    # Create synthetic CT volume
    dim_x, dim_y, dim_z = 128, 128, 64
    vol_ct = zeros(Float32, dim_x, dim_y, dim_z)
    vol_mask = zeros(Float32, dim_x, dim_y, dim_z)

    cx, cy, cz = dim_x ÷ 2, dim_y ÷ 2, dim_z ÷ 2
    for z in 1:dim_z, y in 1:dim_y, x in 1:dim_x
        vol_ct[x, y, z] = -100.0f0 + 40.0f0 * sin(0.08f0 * x) * cos(0.08f0 * y)
        dx = (x - cx) / (dim_x * 0.35f0)
        dy = (y - cy) / (dim_y * 0.35f0)
        dz = (z - cz) / (dim_z * 0.35f0)
        r2 = dx*dx + dy*dy + dz*dz
        if r2 < 1.0f0
            vol_ct[x, y, z] = 40.0f0 + 120.0f0 * (1.0f0 - Float32(sqrt(r2)))
        end
        lx = (x - (cx + 16)) / 10.0f0
        ly = (y - (cy + 8)) / 10.0f0
        lz = (z - (cz - 4)) / 8.0f0
        if (lx*lx + ly*ly + lz*lz) < 1.0f0
            vol_mask[x, y, z] = 1.0f0
        end
    end

    spacing = (1.0, 1.0, 1.5)
    origin = (0.0, 0.0, 0.0)

    textureSpec_ct = TextureSpec{Float32}(name="CT", isMainImage=true, studyType="CT", color=RGB(1.0, 1.0, 1.0), minAndMaxValue=Float32.([-150, 250]))
    textureSpec_mask = TextureSpec{Float32}(name="Mask", isMainImage=false, color=RGB(1.0, 0.2, 0.2), minAndMaxValue=Float32.([0, 1]), maskContribution=0.5f0, isEditable=true)

    if quad
        vol_ct_coronal = PermutedDimsArray(vol_ct, (1, 3, 2))
        vol_mask_coronal = PermutedDimsArray(vol_mask, (1, 3, 2))
        spacing_coronal = (spacing[1], spacing[3], spacing[2])

        vol_ct_sagittal = PermutedDimsArray(vol_ct, (2, 3, 1))
        vol_mask_sagittal = PermutedDimsArray(vol_mask, (2, 3, 1))
        spacing_sagittal = (spacing[2], spacing[3], spacing[1])

        voxelDataTupleVector = Vector{Vector{Any}}([
            Any[("CT", vol_ct), ("Mask", vol_mask)],
            Any[("Mask", vol_mask)],
            Any[("CT", vol_ct_coronal), ("Mask", vol_mask_coronal)],
            Any[("CT", vol_ct_sagittal), ("Mask", vol_mask_sagittal)]
        ])

        textureSpecArray = Vector{Vector{TextureSpec}}([
            TextureSpec[deepcopy(textureSpec_ct), deepcopy(textureSpec_mask)],
            TextureSpec[deepcopy(textureSpec_mask)],
            TextureSpec[deepcopy(textureSpec_ct), deepcopy(textureSpec_mask)],
            TextureSpec[deepcopy(textureSpec_ct), deepcopy(textureSpec_mask)]
        ])

        spacings = [[spacing], [spacing], [spacing_coronal], [spacing_sagittal]]
        origins = [[origin], [origin], [origin], [origin]]
    else
        voxelDataTupleVector = Vector{Vector{Any}}([Any[("CT", vol_ct), ("Mask", vol_mask)]])
        textureSpecArray = Vector{Vector{TextureSpec}}([TextureSpec[deepcopy(textureSpec_ct), deepcopy(textureSpec_mask)]])
        spacings = [[spacing]]
        origins = [[origin]]
    end

    dummyStudySrc = Vector{Vector{Tuple{String,String}}}()
    println("Opening MedEye3D Demo window...")
    mainViewer = SegmentationDisplay.displayImage(
        dummyStudySrc;
        textureSpecArray=textureSpecArray,
        voxelDataTupleVector=voxelDataTupleVector,
        spacings=spacings,
        origins=origins,
        fractionOfMainImage=Float32(1.0),
        windowWidth=1280,
        quadView=quad
    )

    run_viewer_loop(mainViewer)
end

"""
    launch_from_h5(h5_path::String; quad::Bool=true)

Loads and visualizes multi-modal medical datasets from a preprocessed HDF5 database (`preprocessed_volumes.h5`).
Initializes the complete clinical workflow:
- 5-layer textures (CT, Nuclear PET overlay, discrete Mask, Bone Surface/Marrow overlay, Anatomy)
- Panel 2 pure PET view and multi-planar QuadView (Axial, Coronal, Sagittal)
- Makie metadata control panel window (sliders, lesion dropdown, AI segmentation triggers, report generation)
- Real-time timepoint navigation (PET, SPECT, followups)
"""
function launch_from_h5(h5_path::String; quad::Bool=true)
    if isdir(h5_path)
        cand = joinpath(h5_path, "preprocessed_volumes.h5")
        if isfile(cand)
            h5_path = cand
        end
    end
    println("Opening HDF5 medical dataset: ", h5_path)
    if !isfile(h5_path)
        @error "Provided HDF5 file does not exist: $h5_path"
        return
    end

    ENV["HDF5_USE_FILE_LOCKING"] = "FALSE"
    
    h5_init = try
        HDF5.h5open(h5_path, "r")
    catch e
        err_str = sprint(showerror, e)
        h5clear_bin = Sys.which("h5clear")
        if h5clear_bin !== nothing && (occursin("already open for write", err_str) || occursin("h5clear", err_str))
            @warn "Detected dirty HDF5 consistency flag on startup ($h5_path); running h5clear -s..."
            try
                run(pipeline(`$h5clear_bin -s $h5_path`; stdout=devnull, stderr=devnull))
                HDF5.h5open(h5_path, "r")
            catch e2
                @error "Failed to open HDF5 file even after h5clear: $e2"
                return
            end
        else
            @error "Failed to open HDF5 file: $e"
            return
        end
    end

    # Check if this is a preprocessed multi-study dataset
    is_multimodal = haskey(h5_init, "BASELINE")
    
    if !is_multimodal
        root_keys = keys(h5_init)
        vol_ct = Float32.(read(h5_init[first(root_keys)]))
        close(h5_init)
        return launch_simple_volume(vol_ct, basename(h5_path); quad=quad)
    end

    # 1. Parse studies and time points from scene_hierarchy / metadata
    meta_dates = Dict{String, String}()
    meta_modalities = Dict{String, String}()
    date_entries_map = Dict{String, Dict{String, Any}}()
    meta_json = nothing
    if haskey(h5_init, "_meta_/metadata.json")
        try
            meta_json = JSON.parse(read(h5_init["_meta_/metadata.json"]))
        catch e
            @warn "Could not parse _meta_/metadata.json: $e"
        end
    end
    try
        MEH.load_semantic_filter_from_h5!(h5_init)
    catch e
        @warn "Could not load _meta_/semantic_filter.json: $e"
    end
    if meta_json === nothing
        meta_fallback = joinpath(dirname(h5_path), "metadata.json")
        if isfile(meta_fallback)
            try
                meta_json = JSON.parsefile(meta_fallback)
            catch e
                @warn "Could not parse fallback metadata.json: $e"
            end
        end
    end

    if meta_json !== nothing
        try
            MEH.global_dicom_metadata[] = meta_json isa Dict ? meta_json : Dict("items" => meta_json)
            meta_items = meta_json isa AbstractVector ? meta_json : [meta_json]
            for item in meta_items
                if item isa Dict
                    for (k, v) in item
                        if v isa Dict
                            if length(k) >= 8 && all(isdigit, k[1:8])
                                date_entries_map[k] = v
                            end
                            d_str = if length(k) >= 8 && all(isdigit, k[1:8])
                                prefix = "$(k[1:4])-$(k[5:6])-$(k[7:8])"
                                suffix = length(k) > 8 ? " (" * replace(strip(c -> c == '_', k[9:end]), "_" => " ") * ")" : ""
                                prefix * suffix
                            else
                                k
                            end
                            for sub_k in keys(v)
                                sub_dict = v[sub_k]
                                if sub_dict isa Dict && haskey(sub_dict, "name")
                                    v_name = sub_dict["name"]
                                    meta_dates[v_name] = d_str
                                    if haskey(sub_dict, "Modality")
                                        meta_modalities[v_name] = sub_dict["Modality"]
                                    end
                                end
                            end
                        end
                    end
                end
            end
        catch e
            @warn "Could not parse metadata.json dates: $e"
        end
    end

    studies = []
    if haskey(h5_init, "_meta_/scene_hierarchy.json")
        try
            hierarchy = JSON.parse(read(h5_init["_meta_/scene_hierarchy.json"]))
            function extract_study(children, tfm_name)
                ct_name = ""; pet_name = ""; mask_name = ""; ts_name = ""; max_anatomy_source = ""; max_anatomy_labels = ""; skellytour_source = ""; modality = "PET"
                for child in children
                    if child["type"] == "vtkMRMLLinearTransformNode"; continue; end
                    name = child["name"]
                    child_mod = get(child, "modality", get(child, "Modality", get(meta_modalities, name, "")))
                    if child["type"] == "vtkMRMLScalarVolumeNode"
                        if occursin("NM", name) || occursin("PET", name) || occursin("SUV", name)
                            pet_name = name * ".nii.gz"
                            if isempty(ct_name) && isempty(child_mod) && (occursin("NM", name) || occursin("SPECT", name)); modality = "SPECT"; end
                        elseif occursin("CT", name) || occursin("MR", name) || occursin("T2", name) || occursin("ADC", name) || occursin("DWI", name) || occursin("T1", name) || occursin("DCE", name) || occursin("DYN", name)
                            ct_name = name * ".nii.gz"
                            if !isempty(child_mod)
                                modality = child_mod
                            elseif occursin("ADC", name)
                                modality = "ADC"
                            elseif occursin("DWI", name) || occursin("BVAL", name)
                                modality = "DWI"
                            elseif occursin("T1", name)
                                modality = "T1"
                            elseif occursin("DCE", name) || occursin("DYN", name)
                                modality = "DCE"
                            elseif occursin("MR", name) || occursin("T2", name)
                                modality = "T2"
                            else
                                modality = "CT"
                            end
                        end
                    elseif child["type"] == "vtkMRMLSegmentationNode"
                        if occursin("Lesions", name)
                            mask_name = name * ".nii.gz"
                        elseif startswith(name, "max_anatomy_")
                            max_anatomy_source = get(child, "source", "")
                            max_anatomy_labels = get(child, "labels", "")
                        elseif startswith(name, "skellytour_")
                            skellytour_source = get(child, "source", "")
                        elseif occursin("TS_all", name) || occursin("TotalSegmentator", name)
                            ts_name = name * ".nii.gz"
                        end
                    end
                end
                if isempty(ct_name) || isempty(pet_name); return nothing; end
                ct_base = replace(ct_name, ".nii.gz" => "")
                parts = split(ct_base, "_")
                orig_tp = tryparse(Int, parts[end])
                if orig_tp === nothing; orig_tp = 0; end
                if haskey(meta_modalities, ct_base)
                    modality = meta_modalities[ct_base]
                end
                pet_base = replace(pet_name, ".nii.gz" => "")
                date_str = get(meta_dates, ct_base, get(meta_dates, pet_base, "$modality TP $orig_tp"))
                mask_base = replace(replace(mask_name, ".seg.nrrd" => ""), ".nii.gz" => "")
                return (modality, orig_tp, date_str, ct_name, pet_name, mask_name, mask_base, tfm_name, ts_name, max_anatomy_source, max_anatomy_labels, skellytour_source)
            end

            b = extract_study(hierarchy, "")
            if b !== nothing; push!(studies, b); end
            for node in hierarchy
                if node["type"] == "vtkMRMLLinearTransformNode"
                    tfm_name = node["name"]
                    tfm_file = tfm_name * ".tfm"
                    s = extract_study(get(node, "children", []), tfm_file)
                    if s !== nothing; push!(studies, s); end
                end
            end
            sort!(studies, by = x -> ((length(x[3]) >= 10 && isdigit(x[3][1])) ? x[3][1:10] : "9999-99-99", x[2]))

            # Harvest original RTOG / clinical segment names per timepoint
            function harvest_segments!(nodes, studies_list)
                for node in nodes
                    name = get(node, "name", "")
                    if get(node, "type", "") == "vtkMRMLSegmentationNode" && haskey(node, "segments")
                        # Match this segmentation node to the correct study by mask filename
                        seg_base = replace(name, ".nii.gz" => "")
                        matched_idx = -1
                        matched_modality = ""
                        for (si, study) in enumerate(studies_list)
                            mask_base = replace(study[6], ".nii.gz" => "")
                            if seg_base == mask_base
                                matched_idx = si - 1  # 0-indexed study index
                                matched_modality = uppercase(string(study[1]))
                                break
                            end
                        end
                        if matched_idx >= 0
                            is_mri_tp = matched_modality in ("T2", "MRI", "MR", "T1", "ADC", "DWI", "DCE", "DYNAMIC", "PROSTATE")
                            segs = node["segments"]
                            if segs isa AbstractVector
                                dict = get!(MEH.tp_segment_names, matched_idx, Dict{Int, String}())
                                for (idx, item) in enumerate(segs)
                                    s_val = item isa AbstractDict ? get(item, "name", "Segment $idx") : string(item)
                                    p_lid = LesionMetadataWindow.parse_lesion_id(s_val)
                                    target_lid = p_lid !== nothing ? p_lid : idx
                                    # On MRI timepoints, sanitize stale CT lymph node names
                                    if is_mri_tp
                                        parts = split(s_val, ": "; limit=2)
                                        if length(parts) == 2
                                            organ_part = strip(parts[2])
                                            if LesionAssociation.is_lymph_node_structure(organ_part)
                                                s_val = "Lesion $target_lid: Prostate"
                                            end
                                        end
                                    end
                                    dict[target_lid] = s_val
                                end
                            end
                        end
                    end
                    if haskey(node, "children")
                        harvest_segments!(node["children"], studies_list)
                    end
                end
            end
            harvest_segments!(hierarchy, studies)
        catch e
            @warn "Failed to parse scene hierarchy: $e"
        end
    end

    if isempty(studies)
        base_ct = first(filter(k -> occursin("CT", k) || occursin("ct", k), keys(h5_init["BASELINE"])))
        base_pet = first(filter(k -> occursin("PET", k) || occursin("SUV", k), keys(h5_init["BASELINE"])))
        base_mask = first(filter(k -> occursin("Lesion", k) || occursin("mask", k), keys(h5_init["BASELINE"])))
        push!(studies, ("PET", 0, "BASELINE", base_ct, base_pet, base_mask, "PET_Lesions_0", "", "", "", "", ""))
    end

    function _read_h5_geom_tuple(h5f::HDF5.File, ct_fname::AbstractString, attr_name::String, default_val::NTuple{3, Float64})
        try
            base_ct_path = "BASELINE/$ct_fname"
            if haskey(h5f, base_ct_path)
                ct_attrs = HDF5.attributes(h5f[base_ct_path])
                if haskey(ct_attrs, attr_name)
                    return NTuple{3, Float64}(Tuple(Float64.(read(ct_attrs[attr_name]))))
                end
            end
            if haskey(h5f, "BASELINE")
                base_attrs = HDF5.attributes(h5f["BASELINE"])
                if haskey(base_attrs, attr_name)
                    return NTuple{3, Float64}(Tuple(Float64.(read(base_attrs[attr_name]))))
                end
            end
        catch
        end
        return default_val
    end

    base_ct_fname = studies[1][4]
    base_mask_fname = studies[1][6]
    first_spacing = _read_h5_geom_tuple(h5_init, base_ct_fname, "spacing", (1.5234375, 1.5234375, 3.0))
    first_origin = _read_h5_geom_tuple(h5_init, base_ct_fname, "origin", (0.0, 0.0, 0.0))
    display_spacing = first_spacing

    is_preflipped = haskey(h5_init, "_meta_/preflipped") && read(h5_init["_meta_/preflipped"]) == 1
    if haskey(h5_init, "BASELINE/$(base_mask_fname)_expert")
        try
            raw_first_mask = read(h5_init["BASELINE/$(base_mask_fname)_expert"])
        catch e
            @warn "[AppMain] Corrupted _expert mask, falling back to original" exception=(e, catch_backtrace())
            raw_first_mask = read(h5_init["BASELINE/$base_mask_fname"])
        end
    else
        raw_first_mask = read(h5_init["BASELINE/$base_mask_fname"])
    end
    first_mask = is_preflipped ? Float32.(raw_first_mask) : reverse(Float32.(raw_first_mask), dims=2)
    valid_tp0_lids = Set{Int}(Int(x) for x in unique(first_mask) if x > 0)

    # Auto-load precomputed Heat-GDT diffusivity matching default heatgdt_edge_modality[]
    try
        init_mod = MEH.heatgdt_edge_modality[]
        init_ds = init_mod === :ct_only ? "diffusivity_ct" : (init_mod === :pet_only ? "diffusivity_pet" : "diffusivity")
        bl_grp = haskey(h5_init, "BASELINE") ? h5_init["BASELINE"] : nothing
        ds_name = (bl_grp !== nothing && haskey(bl_grp, init_ds)) ? init_ds : ((bl_grp !== nothing && haskey(bl_grp, "diffusivity")) ? "diffusivity" : "")
        if !isempty(ds_name)
            @info "[HeatDiffusion] Loading diffusivity tensor from HDF5 (BASELINE/$ds_name, modality=$init_mod)"
            diff_vol = Float32.(read(bl_grp[ds_name]))
            if !is_preflipped
                diff_vol = reverse(diff_vol, dims=2)
            end
            MedEye3d.InferenceClient.precompute_heatgdt_diffusivity(diff_vol; tp_index=0)
            MEH._tp_diffusivity_cache[(0, init_mod)] = diff_vol
            if ds_name == "diffusivity"
                MEH._tp_diffusivity_cache[0] = diff_vol
            end
            MEH.heatgdt_current_loaded_modality[] = init_mod
            # Warm up Heat-GDT so first interaction has zero JIT compilation latency
            MedEye3d.InferenceClient.warmup_heatgdt!()
        else
            @warn "[HeatDiffusion] 'diffusivity' dataset missing in HDF5 group 'BASELINE'. No fallback available."
        end
    catch e
        @warn "Failed to load diffusivity tensor from HDF5: $e"
    end

    ts_atlas_aligned = nothing
    ts_names = Dict{Int,String}()
    bone_atlas = nothing
    skelly_atlas = nothing
    organ_mapping = Dict{Int, String}()

    if haskey(h5_init, "ATLAS/max_anatomy_expert")
        ts_atlas_aligned = read(h5_init["ATLAS/max_anatomy_expert"])
    elseif haskey(h5_init, "ATLAS/max_anatomy")
        ts_atlas_aligned = read(h5_init["ATLAS/max_anatomy"])
    end
    if ts_atlas_aligned !== nothing && !is_preflipped
        ts_atlas_aligned = reverse(ts_atlas_aligned, dims=2)
    end

    persisted_annotations = Dict{String, Any}()
    if haskey(h5_init, "_meta_")
        if haskey(h5_init, "_meta_/lesion_annotations.json")
            try
                dset = h5_init["_meta_/lesion_annotations.json"]
                dt = HDF5.datatype(dset)
                skip = false
                try
                    if !HDF5.h5t_is_variable_str(dt.id) && HDF5.sizeof(dt) > 50 * 1024 * 1024
                        @warn "_meta_/lesion_annotations.json fixed string is excessively large ($(HDF5.sizeof(dt)) bytes), skipping."
                        skip = true
                    end
                catch; end
                if !skip
                    raw_str = read(dset)
                    if sizeof(raw_str) < 50 * 1024 * 1024
                        persisted_annotations = JSON.parse(raw_str)
                        println("[AppMain] Loaded $(length(persisted_annotations)) persisted lesion annotations from _meta_/lesion_annotations.json"); flush(stdout)
                    else
                        @warn "_meta_/lesion_annotations.json content exceeds 50MB ($(sizeof(raw_str)) bytes), skipping."
                    end
                end
            catch e
                @warn "Failed to parse _meta_/lesion_annotations.json: $e"
            end
        end
    end
    if isempty(persisted_annotations)
        companion_json = replace(h5_path, r"\.(h5|hdf5)$"i => "_annotations.json")
        for cand_json in [companion_json, LesionMetadataWindow.DEFAULT_SAVE_PATH]
            if isfile(cand_json)
                if filesize(cand_json) > 50 * 1024 * 1024
                    @warn "Companion annotations file $cand_json is too large ($(filesize(cand_json)) bytes), skipping."
                    continue
                end
                try
                    persisted_annotations = JSON.parse(read(cand_json, String))
                    if !isempty(persisted_annotations)
                        println("[AppMain] Loaded $(length(persisted_annotations)) persisted lesion annotations from companion $cand_json"); flush(stdout)
                        break
                    end
                catch e
                    @warn "Failed to parse companion annotations $cand_json: $e"
                end
            end
        end
    end
    if haskey(h5_init, "_meta_")
        if haskey(h5_init, "_meta_/max_anatomy_labels.json")
            try
                raw_labels = JSON.parse(read(h5_init["_meta_/max_anatomy_labels.json"]))
                ts_names = Dict{Int,String}(parse(Int, k) => v for (k, v) in raw_labels)
            catch; end
        end
        if isempty(ts_names)
            for k in sort(collect(keys(h5_init["_meta_"])))
                if startswith(k, "anatomy_labels_tp_")
                    try
                        tp_raw = JSON.parse(read(h5_init["_meta_/$k"]))
                        for (id_str, name) in tp_raw
                            id = parse(Int, id_str)
                            if !occursin("_class_", name) && !haskey(ts_names, id)
                                ts_names[id] = name
                            end
                        end
                        break
                    catch; end
                end
            end
        end
        if haskey(h5_init, "_meta_/bone_label_ids")
            try
                raw_b = read(h5_init["_meta_/bone_label_ids"])
                MEH.bone_label_ids[] = Set{Int}(Int.(raw_b))
                println("[AppMain] Loaded $(length(MEH.bone_label_ids[])) bone label IDs from _meta_/bone_label_ids"); flush(stdout)
            catch e
                @warn "Failed to read _meta_/bone_label_ids: $e"
            end
        end
        if haskey(h5_init, "_meta_/organ_mapping")
            try
                raw = JSON.parse(read(h5_init["_meta_/organ_mapping"]))
                if !isempty(raw)
                    first_val = first(values(raw))
                    if first_val isa Dict
                        # New per-TP format — process TPs sorted with baseline (0) LAST
                        # so baseline values take precedence in the global mapping.
                        # Within each TP, use tissue priority to avoid overwriting a
                        # better organ (e.g., bone) with a worse one (e.g., muscle).
                        sorted_tps = sort(collect(keys(raw)); by = k -> (parse(Int, k) == 0 ? typemax(Int) : parse(Int, k)))
                        for tp_str in sorted_tps
                            tp_map = raw[tp_str]
                            tp_idx = parse(Int, tp_str)
                            MEH.tp_organ_mapping[tp_idx] = Dict{Int, String}()
                            for (lid_str, organ) in tp_map
                                lid = parse(Int, lid_str)
                                MEH.tp_organ_mapping[tp_idx][lid] = organ
                                # Only populate global if key is new, existing is Unknown/empty,
                                # or new organ has equal/better tissue priority
                                existing = get(MEH.global_organ_mapping[], lid, "")
                                should_write = isempty(existing) || existing == "Unknown"
                                if !should_write
                                    try
                                        new_pri = LesionAssociation.classify_tissue_priority(organ)
                                        old_pri = LesionAssociation.classify_tissue_priority(existing)
                                        should_write = new_pri <= old_pri  # lower = better priority
                                    catch
                                        # Don't overwrite prostate with lymph node even on baseline
                                        should_write = (tp_idx == 0) && !LesionAssociation.is_prostate_structure(existing)
                                    end
                                end
                                if should_write
                                    MEH.global_organ_mapping[][lid] = organ
                                    organ_mapping[lid] = organ
                                end
                            end
                        end
                    else
                        # Legacy flat format
                        for (lid_str, organ) in raw
                            lid = parse(Int, lid_str)
                            MEH.global_organ_mapping[][lid] = organ
                            organ_mapping[lid] = organ
                        end
                    end
                end
            catch e
                @warn "Failed to parse organ_mapping: $e"
            end
        end
        if haskey(h5_init, "_meta_/segment_names.json")
            try
                raw_sn = JSON.parse(read(h5_init["_meta_/segment_names.json"]))
                for (tp_str, sdict) in raw_sn
                    tp_i = parse(Int, tp_str)
                    target = get!(MEH.tp_segment_names, tp_i, Dict{Int, String}())
                    for (sid_str, sname) in sdict
                        target[parse(Int, sid_str)] = string(sname)
                    end
                end
            catch; end
        end
        if haskey(MEH.tp_segment_names, 0)
            filter!(kv -> kv.first in valid_tp0_lids, MEH.tp_segment_names[0])
        end
    end

    # Re-evaluate stale skull/Unknown lesions against max_anatomy (so CADS lacrimal_gland / seminal_vesicle win)
    # and remove physiological lacrimal gland lesions from active PET lesions.
    if ts_atlas_aligned !== nothing && !isempty(ts_names) && size(ts_atlas_aligned) == size(first_mask)
        for lid in collect(valid_tp0_lids)
            cur_org = lowercase(get(organ_mapping, lid, get(MEH.global_organ_mapping[], lid, "")))
            if isempty(cur_org) || cur_org == "unknown" || occursin("skull", cur_org)
                re_org = LesionAssociation.classify_and_pick_best_organ(first_mask, ts_atlas_aligned, ts_names, lid)
                if !isempty(re_org)
                    organ_mapping[lid] = re_org
                    MEH.global_organ_mapping[][lid] = re_org
                    get!(MEH.tp_organ_mapping, 0, Dict{Int,String}())[lid] = re_org
                end
            end
        end
    end
    removed_lacrimal = LesionAssociation.filter_lacrimal_lesions!(first_mask, ts_atlas_aligned, ts_names; organ_mapping=organ_mapping)
    if !isempty(removed_lacrimal)
        removed_lac_set = Set{Int}(removed_lacrimal)
        setdiff!(valid_tp0_lids, removed_lac_set)
        for r_lid in removed_lacrimal
            delete!(organ_mapping, r_lid)
            delete!(MEH.global_organ_mapping[], r_lid)
            haskey(MEH.tp_organ_mapping, 0) && delete!(MEH.tp_organ_mapping[0], r_lid)
            haskey(MEH.tp_segment_names, 0) && delete!(MEH.tp_segment_names[0], r_lid)
        end
        for k_ann in collect(keys(persisted_annotations))
            startswith(k_ann, "_") && continue
            p_lid = LesionMetadataWindow.parse_lesion_id(k_ann)
            if p_lid !== nothing && (p_lid in removed_lac_set)
                delete!(persisted_annotations, k_ann)
            end
        end
        println("[AppMain] Removed $(length(removed_lacrimal)) physiological lacrimal gland lesions: $removed_lacrimal"); flush(stdout)
    end

    # Sanitize stale lymph-node misclassifications for prostate lesions in persisted annotations
    # Also detect bimodal prostate cases (any study has MRI modality)
    has_mri_modality = any(s -> uppercase(string(s[1])) in ("T2", "MRI", "MR", "T1", "ADC", "DWI", "DCE", "DYNAMIC", "PROSTATE"), studies)
    for (k, entry) in persisted_annotations
        if entry isa AbstractDict && !startswith(k, "_")
            lid = LesionMetadataWindow.parse_lesion_id(k)
            lid === nothing && continue
            user_ed = get(entry, "_user_edited_anatomy", false)
            if user_ed === false || user_ed == "false"
                curr_org = get(organ_mapping, lid, get(MEH.global_organ_mapping[], lid, ""))
                ba = get(entry, "BaseAnatomy", "")
                disp = get(entry, "_display_name", "")
                is_stale_ln = LesionAssociation.is_lymph_node_structure(ba) || occursin("Inguinal", disp) || occursin("Inguinal", ba)
                # Sanitize if: (a) organ_mapping says prostate but BaseAnatomy says lymph node, OR
                #              (b) this is a bimodal MRI case and BaseAnatomy says lymph node (organ_mapping may be empty/corrupted)
                should_sanitize = is_stale_ln && (LesionAssociation.is_prostate_structure(curr_org) || (has_mri_modality && (isempty(curr_org) || curr_org == "Unknown")))
                if should_sanitize
                    delete!(entry, "BaseAnatomy")
                    delete!(entry, "BaseAnatomySide")
                    delete!(entry, "ClinicalLesionName")
                    delete!(entry, "OriginalName")
                    delete!(entry, "Anatomic Location")
                    delete!(entry, "Anatomical Sublocation")
                    delete!(entry, "Anatomical Details")
                    clean_org = if !isempty(curr_org) && curr_org != "Unknown"
                        replace(curr_org, "_" => " ")
                    else
                        "Prostate"
                    end
                    entry["_display_name"] = "$lid: $clean_org"
                    println("[AppMain] Sanitized stale lymph-node annotation for prostate lesion $lid (was '$ba' -> '$clean_org')")
                end
            end
        end
    end

    if haskey(h5_init, "ATLAS/skellytour")
        skelly_atlas = read(h5_init["ATLAS/skellytour"])
    end
    if haskey(h5_init, "ATLAS/bone_atlas")
        bone_atlas = read(h5_init["ATLAS/bone_atlas"])
    end

    # Centroids
    if haskey(h5_init, "CENTROIDS")
        for key in keys(h5_init["CENTROIDS"])
            parts = split(key, "_lid")
            if length(parts) == 2
                tp_str = replace(parts[1], "tp" => "")
                tp_idx = parse(Int, tp_str)
                lid = parse(Int, parts[2])
                if tp_idx == 0 && !(lid in valid_tp0_lids)
                    continue
                end
                coords = read(h5_init["CENTROIDS/$key"])
                c = [Int(coords[1]), Int(coords[2]), Int(coords[3])]
                MEH.lesion_centroids_cache[(tp_idx, lid)] = c
                node_name = get(Dict(s_idx - 1 => study[7] for (s_idx, study) in enumerate(studies)), tp_idx, "")
                if !isempty(node_name)
                    MEH.lesion_centroids_cache[(node_name, lid)] = c
                end
                if tp_idx == 0
                    MEH.lesion_centroids_cache[lid] = c
                end
                continue
            end
            parts_ln = split(key, "_ln")
            if length(parts_ln) == 2
                tp_str = replace(parts_ln[1], "tp" => "")
                tp_idx = tryparse(Int, tp_str)
                aid = tryparse(Int, parts_ln[2])
                if tp_idx !== nothing && aid !== nothing
                    coords = read(h5_init["CENTROIDS/$key"])
                    c = [Int(coords[1]), Int(coords[2]), Int(coords[3])]
                    MEH.ln_centroids_cache[(tp_idx, aid)] = c
                    node_name = get(Dict(s_idx - 1 => study[7] for (s_idx, study) in enumerate(studies)), tp_idx, "")
                    if !isempty(node_name)
                        MEH.ln_centroids_cache[(node_name, aid)] = c
                    end
                    if tp_idx == 0
                        MEH.ln_centroids_cache[aid] = c
                    end
                end
            end
        end
    end

    # Bone subsegments precomputed cache loading
    if haskey(h5_init, "BONE_SUBSEG")
        vol_size = ts_atlas_aligned !== nothing ? size(ts_atlas_aligned) : (512, 512, 326)
        cis_b = CartesianIndices(vol_size)
        node_to_tp = Dict{String, Int}(study[7] => s_idx - 1 for (s_idx, study) in enumerate(studies))
        bone_grp = h5_init["BONE_SUBSEG"]
        
        for obj in keys(bone_grp)
            if endswith(obj, "_surf")
                marr_key = replace(obj, "_surf" => "_marr")
                if haskey(bone_grp, marr_key)
                    try
                        surf_data = read(bone_grp[obj])
                        marr_data = read(bone_grp[marr_key])
                        surf_pts = ndims(surf_data) == 1 ? cis_b[surf_data] : findall(surf_data .> 0)
                        marr_pts = ndims(marr_data) == 1 ? cis_b[marr_data] : findall(marr_data .> 0)
                        
                        obj_base = replace(obj, "_surf" => "")
                        parts = split(obj_base, "_lesion_")
                        if length(parts) == 2
                            prefix = String(parts[1])
                            lid = parse(Int, parts[2])
                            
                            if haskey(node_to_tp, prefix)
                                tp_i = node_to_tp[prefix]
                                MEH.bone_subsegments_cache[(tp_i, lid)] = (surf_pts, marr_pts)
                                MEH.bone_subsegments_cache[(prefix, lid)] = (surf_pts, marr_pts)
                            elseif startswith(prefix, "tp_")
                                tp_num = tryparse(Int, replace(prefix, "tp_" => ""))
                                if tp_num !== nothing
                                    MEH.bone_subsegments_cache[(tp_num, lid)] = (surf_pts, marr_pts)
                                    MEH.bone_subsegments_cache[(prefix, lid)] = (surf_pts, marr_pts)
                                end
                            else
                                MEH.bone_subsegments_cache[(prefix, lid)] = (surf_pts, marr_pts)
                            end
                        elseif startswith(obj_base, "lesion_")
                            lid = parse(Int, replace(obj_base, "lesion_" => ""))
                            MEH.bone_subsegments_cache[(0, lid)] = (surf_pts, marr_pts)
                        end
                    catch err
                        @warn "Failed to parse bone subseg $obj: $err"
                    end
                end
            end
        end
    end

    close(h5_init)

    # Initialize MEH global state early so event handlers and UI widgets have full atlas data
    MEH.global_bone_atlas[] = skelly_atlas !== nothing ? skelly_atlas : (bone_atlas !== nothing ? bone_atlas : zeros(Float32, 1, 1, 1))
    MEH.global_organ_mapping[] = organ_mapping
    MEH.global_ts_atlas[] = ts_atlas_aligned
    MEH.global_ts_names[] = ts_names
    MEH.patient_id[] = basename(h5_path)
    MEH.h5_path_ref[] = h5_path
    MEH.h5_save_path_ref[] = h5_path
    MEH.current_tp_index[] = 0
    MEH.volume_z_size[] = size(first_mask, 3)

    # 2. Textures configuration
    colors_mapped = map(c -> RGB(c[1]/255, c[2]/255, c[3]/255), MedEye3d.distinctColorsSaved.listOfColors)
    MEH.load_persistent_windowing!()
    display_cfg = LesionMetadataWindow.load_display_config()
    init_pet_blend = Float32(get(display_cfg, "pet_ct_blend", 0.5))
    init_label_opacity = Float32(get(display_cfg, "label_opacity", 0.5))
    init_ct_win = MEH.has_persistent_windowing("CT") ? copy(MEH.current_windowing["CT"]) : Float32[-150.0, 250.0]
    init_pet_win = MEH.has_persistent_windowing("PET") ? copy(MEH.current_windowing["PET"]) : Float32[0.1, 10.0]

    textureSpec_ct = TextureSpec{Float32}(name="CT", isMainImage=true, studyType="CT", color=RGB(1.0, 1.0, 1.0), minAndMaxValue=copy(init_ct_win))
    textureSpec_pet = TextureSpec{Float32}(name="PET", isMainImage=false, isNuclearMask=true, studyType="PET", color=RGB(1.0, 0.5, 0.0), minAndMaxValue=copy(init_pet_win), maskContribution=init_pet_blend)
    textureSpec_mask = TextureSpec{Int16}(
        name="Mask", isMainImage=false, isMultiDiscreteMask=true, isIntegerTexture=true,
        colorSet=colors_mapped, minAndMaxValue=Int16.([0, length(colors_mapped)]),
        isEditable=true, maskContribution=init_label_opacity
    )
    textureSpec_pure_pet = TextureSpec{Float32}(name="PET", isMainImage=true, studyType="PET", color=RGB(1.0, 0.5, 0.0), minAndMaxValue=copy(init_pet_win))
    textureSpec_bone = TextureSpec{Int8}(
        name="Bone_Overlay", isMainImage=false, isIntegerTexture=true,
        color=RGB(0.0, 1.0, 1.0), minAndMaxValue=Int8.([0, 3]),
        isVisible=true, maskContribution=init_label_opacity
    )
    anatomy_colors = map(1:1000) do idx
        h6 = ((idx * 0.618033988749895) % 1.0) * 6.0
        s = 0.72 + 0.18 * (idx % 2)
        v = 0.75 + 0.20 * ((idx ÷ 2) % 2)
        c = v * s
        x = c * (1.0 - abs((h6 % 2.0) - 1.0))
        m = v - c
        sec = floor(Int, h6) % 6
        r1, g1, b1 = sec == 0 ? (c, x, 0.0) : sec == 1 ? (x, c, 0.0) : sec == 2 ? (0.0, c, x) : sec == 3 ? (0.0, x, c) : sec == 4 ? (x, 0.0, c) : (c, 0.0, x)
        RGB(r1 + m, g1 + m, b1 + m)
    end
    textureSpec_anatomy = TextureSpec{Int16}(
        name="Anatomy", isMainImage=false, isMultiDiscreteMask=true, isIntegerTexture=true,
        colorSet=anatomy_colors, minAndMaxValue=Int16.([1, MEH.ANATOMY_MAX_LABEL_ID]),
        isEditable=true, isVisible=false, maskContribution=init_label_opacity
    )

    textureSpec_ct_p2 = deepcopy(textureSpec_ct)
    textureSpec_ct_p2.isVisible = false
    textureSpec_ct_p2.maskContribution = 0.0f0

    textureSpecArray = Vector{Vector{TextureSpec}}([
        # Main Window (TP 0) Quad View
        TextureSpec[deepcopy(textureSpec_ct), deepcopy(textureSpec_pet), deepcopy(textureSpec_mask), deepcopy(textureSpec_bone), deepcopy(textureSpec_anatomy)],
        TextureSpec[textureSpec_ct_p2, deepcopy(textureSpec_pure_pet), deepcopy(textureSpec_mask), deepcopy(textureSpec_bone), deepcopy(textureSpec_anatomy)],
        TextureSpec[deepcopy(textureSpec_ct), deepcopy(textureSpec_pet), deepcopy(textureSpec_mask), deepcopy(textureSpec_bone), deepcopy(textureSpec_anatomy)],
        TextureSpec[deepcopy(textureSpec_ct), deepcopy(textureSpec_pet), deepcopy(textureSpec_mask), deepcopy(textureSpec_bone), deepcopy(textureSpec_anatomy)],
        TextureSpec[deepcopy(textureSpec_ct), deepcopy(textureSpec_pet), deepcopy(textureSpec_mask), deepcopy(textureSpec_bone), deepcopy(textureSpec_anatomy)],
        
        # M2 Window (TP 1) Quad View
        TextureSpec[deepcopy(textureSpec_ct), deepcopy(textureSpec_pet), deepcopy(textureSpec_mask), deepcopy(textureSpec_bone), deepcopy(textureSpec_anatomy)],
        TextureSpec[deepcopy(textureSpec_ct), deepcopy(textureSpec_pet), deepcopy(textureSpec_mask), deepcopy(textureSpec_bone), deepcopy(textureSpec_anatomy)],
        TextureSpec[deepcopy(textureSpec_ct), deepcopy(textureSpec_pet), deepcopy(textureSpec_mask), deepcopy(textureSpec_bone), deepcopy(textureSpec_anatomy)],
        TextureSpec[deepcopy(textureSpec_ct), deepcopy(textureSpec_pet), deepcopy(textureSpec_mask), deepcopy(textureSpec_bone), deepcopy(textureSpec_anatomy)],
        TextureSpec[deepcopy(textureSpec_ct), deepcopy(textureSpec_pet), deepcopy(textureSpec_mask), deepcopy(textureSpec_bone), deepcopy(textureSpec_anatomy)]
    ])

    tp_labels_map = Dict{Int, String}()
    tp_nodes_map = Dict{Int, String}()

    # Build chronological date lists for PET, SPECT, and MRI from metadata.json
    pet_meta_dates = sort([k for (k, v) in date_entries_map if haskey(v, "PET") || haskey(v, "PT") || occursin("PET", k)])
    spect_meta_dates = sort([k for (k, v) in date_entries_map if haskey(v, "SPECT") || haskey(v, "NM") || occursin("SPECT", k)])
    mri_meta_dates = sort([k for (k, v) in date_entries_map if haskey(v, "MRI") || haskey(v, "MR") || occursin("MRI", k) || occursin("MR", k)])
    all_meta_dates = sort(collect(keys(date_entries_map)))

    pet_counter = 0
    spect_counter = 0

    for (s_idx, study) in enumerate(studies)
        tp_i = s_idx - 1
        modality = study[1]
        orig_tp = study[2]
        date_str = study[3]
        node_name = study[7]
        ct_fname = length(study) >= 4 ? study[4] : ""
        pet_fname = length(study) >= 5 ? study[5] : ""

        # Resolve matching date entry from metadata.json
        matched_date_key = ""
        matched_info = Dict{String, Any}()

        # Strategy 1: Check if ct_fname or pet_fname has date string in it
        for (dk, dv) in date_entries_map
            if occursin(dk, ct_fname) || occursin(dk, pet_fname)
                matched_date_key = dk
                matched_info = dv
                break
            end
        end

        # Strategy 2: Check by modality and chronological/orig_tp index
        if isempty(matched_date_key)
            if uppercase(modality) == "PET"
                pet_counter += 1
                if orig_tp + 1 <= length(pet_meta_dates)
                    matched_date_key = pet_meta_dates[orig_tp + 1]
                elseif pet_counter <= length(pet_meta_dates)
                    matched_date_key = pet_meta_dates[pet_counter]
                end
            elseif uppercase(modality) == "SPECT"
                spect_counter += 1
                if spect_counter <= length(spect_meta_dates)
                    matched_date_key = spect_meta_dates[spect_counter]
                end
            elseif uppercase(modality) in ("T2", "MRI", "MR", "ADC", "DWI", "T1", "DCE", "DYNAMIC")
                if !isempty(mri_meta_dates)
                    matched_date_key = mri_meta_dates[1]
                end
            elseif s_idx <= length(all_meta_dates)
                matched_date_key = all_meta_dates[s_idx]
            end
            if !isempty(matched_date_key) && haskey(date_entries_map, matched_date_key)
                matched_info = date_entries_map[matched_date_key]
            end
        end

        # Format date string nicely if date was resolved
        if !isempty(matched_date_key) && length(matched_date_key) >= 8 && all(isdigit, matched_date_key[1:8])
            formatted_date = "$(matched_date_key[1:4])-$(matched_date_key[5:6])-$(matched_date_key[7:8])"
            # Update date_str if it was generic
            if startswith(date_str, "PET TP") || startswith(date_str, "SPECT TP")
                date_str = formatted_date
            end
        end

        # Extract German and English descriptions
        desc_de = get(matched_info, "Description", "")
        desc_en = get(matched_info, "EnglishDescription", "")

        # If English description is missing but German is available, translate on-the-fly
        if isempty(desc_en) && !isempty(desc_de)
            try
                @info "[Translation] Translating German description for TP $tp_i ($matched_date_key)..."
                desc_en = MedEye3d.LLMDictation.translate_report_to_english(desc_de)
                if !isempty(desc_en) && !startswith(desc_en, "Error") && !startswith(desc_en, "API Error") && !startswith(desc_en, "Connection Error")
                    matched_info["EnglishDescription"] = desc_en
                    @info "[Translation] Successfully translated TP $tp_i ($matched_date_key): $(length(desc_en)) chars"
                else
                    desc_en = ""
                end
            catch te
                @warn "[Translation] Could not translate description for TP $tp_i: $te"
            end
        end

        MEH.tp_descriptions[tp_i] = desc_de
        MEH.tp_english_descriptions[tp_i] = desc_en
        @info "[AppMain] TP $tp_i ($modality $date_str): desc_de=$(length(desc_de)) chars, desc_en=$(length(desc_en)) chars"

        lbl = "$modality $date_str (TP $tp_i)"
        tp_labels_map[tp_i] = lbl
        tp_nodes_map[tp_i] = node_name
        MEH.tp_labels[tp_i] = lbl
        MEH.tp_modalities[tp_i] = modality
        MEH.tp_node_names[tp_i] = node_name
    end

    # Initialize anatomy labels for all timepoints, layering prostate-specific labels on MRI TPs
    for (tp_i, mod) in MEH.tp_modalities
        MEH.anatomy_labels_cache[tp_i] = copy(ts_names)
    end
    HDF5.h5open(h5_path, "r") do h5_r
        if haskey(h5_r, "_meta_/prostate_anatomy_labels.json")
            try
                raw_data = read(h5_r["_meta_/prostate_anatomy_labels.json"])
                json_str = raw_data isa AbstractString ? String(raw_data) : String(copy(raw_data))
                raw_prostate = JSON.parse(json_str)
                prostate_labels = Dict{Int,String}(parse(Int, string(k)) => string(v) for (k, v) in raw_prostate)
                for (tp_i, mod) in MEH.tp_modalities
                    if uppercase(strip(mod)) in ("T2", "MRI", "MR", "T1", "ADC", "DWI", "DCE", "DYNAMIC", "PROSTATE")
                        MEH.anatomy_labels_cache[tp_i] = copy(prostate_labels)
                    end
                end
                println("[ANATOMY] Loaded $(length(prostate_labels)) prostate anatomy labels for MRI timepoints: $(collect(values(prostate_labels)))"); flush(stdout)
                # Clear stale organ mappings for MRI TP lesions that were previously classified
                # using body atlas labels instead of prostate-specific labels (label-map mismatch fix)
                mri_tps = Set{Int}()
                for (tp_i, mod) in MEH.tp_modalities
                    if uppercase(strip(mod)) in ("T2", "MRI", "MR", "T1", "ADC", "DWI", "DCE", "DYNAMIC", "PROSTATE")
                        push!(mri_tps, tp_i)
                    end
                end
                if !isempty(mri_tps)
                    n_cleared = 0
                    for tp_i in mri_tps
                        tp_organs = get(MEH.tp_organ_mapping, tp_i, nothing)
                        if tp_organs !== nothing
                            n_cleared += length(tp_organs)
                            empty!(tp_organs)
                        end
                    end
                    if n_cleared > 0
                        println("[ANATOMY] Cleared $n_cleared stale organ mappings for MRI TPs (will reclassify with prostate labels)"); flush(stdout)
                    end
                end
            catch e
                @warn "[ANATOMY] Failed to load prostate anatomy labels: $e" exception=(e, catch_backtrace())
            end
        end
    end

    function load_single_tp_from_h5(tp_i::Int)
        active_h5_path = (!isempty(MEH.h5_path_ref[]) && isfile(MEH.h5_path_ref[])) ? MEH.h5_path_ref[] : h5_path
        active_studies = !isempty(MEH.studies_ref[]) ? MEH.studies_ref[] : studies
        if tp_i < 0 || tp_i >= length(active_studies)
            return nothing
        end
        study = active_studies[tp_i + 1]
        modality, orig_tp, date_str, ct_fname, pet_fname, mask_fname, node_name, tfm_fname = study[1:8]
        group = tfm_fname == "" ? "BASELINE" : "TFM_" * tfm_fname
        
        try
            return lock(MEH._hdf5_io_lock) do
                HDF5.h5open(active_h5_path, "r") do h5_file
                    if !haskey(h5_file, group)
                        @warn "[AppMain] Timepoint $tp_i group '$group' not found in $active_h5_path"
                        return nothing
                    end
                    is_pf = haskey(h5_file, "_meta_/preflipped") && read(h5_file["_meta_/preflipped"]) == 1
                    ct_vol = Float32.(read(h5_file["$group/$ct_fname"]))
                    pet_vol = Float32.(read(h5_file["$group/$pet_fname"]))
                    if haskey(h5_file, "$group/$(mask_fname)_expert")
                        try
                            mask_vol = read(h5_file["$group/$(mask_fname)_expert"])
                        catch e
                            @warn "[AppMain] Corrupted _expert mask for $group, falling back to original" exception=(e, catch_backtrace())
                            mask_vol = read(h5_file["$group/$mask_fname"])
                        end
                    else
                        mask_vol = read(h5_file["$group/$mask_fname"])
                    end
                    
                    if modality == "SPECT"
                        pos_dat = pet_vol[pet_vol .> 0]
                        p99 = isempty(pos_dat) ? 1.0f0 : Float32(quantile(pos_dat, 0.99))
                        scale_factor = 8.0f0 / max(p99, 1.0f0)
                        pet_vol = max.(0.0f0, pet_vol .* scale_factor)
                    elseif uppercase(modality) in ("T2", "MRI", "MR", "T1", "ADC", "DWI", "DCE", "DYNAMIC")
                        ct_vol = max.(0.0f0, ct_vol)
                        pos_dat = ct_vol[ct_vol .> 0]
                        if !isempty(pos_dat)
                            p99 = Float32(quantile(pos_dat, 0.99))
                            if p99 > 1500.0f0 || p99 < 400.0f0
                                scale_factor = 1000.0f0 / max(p99, 1.0f0)
                                ct_vol = ct_vol .* scale_factor
                                @info "[MRI Normalization] Rescaled $modality TP $orig_tp to [0, 1000] (p99=$p99 -> 1000.0, scale=$scale_factor)"
                            end
                        end
                    end
                    
                    needs_reverse = !is_pf
                    if needs_reverse
                        ct_vol_base = reverse(ct_vol, dims=2)
                        pet_vol_base = reverse(pet_vol, dims=2)
                        mask_vol_base = reverse(mask_vol, dims=2)
                    else
                        ct_vol_base = ct_vol; pet_vol_base = pet_vol; mask_vol_base = mask_vol
                    end
                    
                    lock(MEH._centroids_lock) do
                        MEH.pet_volumes_cache[tp_i] = pet_vol_base
                    end
                    
                    if eltype(mask_vol_base) == Int16
                        mask_compact = mask_vol_base
                    elseif eltype(mask_vol_base) <: Integer
                        mask_compact = Int16.(mask_vol_base)
                    else
                        mask_vol_base = max.(0.0f0, mask_vol_base)
                        mask_compact = Int16.(round.(mask_vol_base))
                    end
                    is_mri_tp_flag = uppercase(strip(modality)) in ("T2", "MRI", "MR", "ADC", "DWI", "T1", "DCE", "DYNAMIC", "PROSTATE")

                    sz = size(ct_vol_base)
                    bone_mask = zeros(Int8, sz)
                    
                    anatomy_vol = nothing
                    try
                        if haskey(h5_file, "$group/max_anatomy.nii.gz_expert")
                            raw_anat = read(h5_file["$group/max_anatomy.nii.gz_expert"])
                            if needs_reverse
                                raw_anat = reverse(Float32.(raw_anat), dims=2)
                            end
                            anatomy_vol = eltype(raw_anat) <: Integer ? UInt16.(raw_anat) : UInt16.(round.(max.(0.0f0, Float32.(raw_anat))))
                        else
                            for k in keys(h5_file[group])
                                if k == "max_anatomy.nii.gz" || startswith(k, "max_anatomy")
                                    raw_anat = read(h5_file["$group/$k"])
                                    if needs_reverse
                                        raw_anat = reverse(Float32.(raw_anat), dims=2)
                                    end
                                    anatomy_vol = eltype(raw_anat) <: Integer ? UInt16.(raw_anat) : UInt16.(round.(max.(0.0f0, Float32.(raw_anat))))
                                    break
                                end
                            end
                        end
                    catch; end

                    # For non-MRI timepoints without native anatomy, fallback to baseline / atlas anatomy
                    if !is_mri_tp_flag && (anatomy_vol === nothing || length(unique(anatomy_vol)) <= 2)
                        for fallback_path in ["ATLAS/max_anatomy_expert", "BASELINE/max_anatomy.nii.gz_expert", "ATLAS/max_anatomy", "BASELINE/max_anatomy.nii.gz"]
                            if haskey(h5_file, fallback_path)
                                try
                                    raw_fallback = read(h5_file[fallback_path])
                                    if needs_reverse
                                        raw_fallback = reverse(Float32.(raw_fallback), dims=2)
                                    end
                                    base_anat = eltype(raw_fallback) <: Integer ? UInt16.(raw_fallback) : UInt16.(round.(max.(0.0f0, Float32.(raw_fallback))))
                                    anatomy_vol = base_anat
                                    println("  [TP $tp_i] Integrated full baseline anatomy from $fallback_path"); flush(stdout)
                                    break
                                catch; end
                            end
                        end
                    end

                    # Remove physiological lacrimal gland uptake lesions on CT baseline/follow-up PET timepoints
                    if tp_i == 0 && !is_mri_tp_flag
                        atlas_for_filter = (anatomy_vol !== nothing && size(anatomy_vol) == size(mask_compact)) ? anatomy_vol : MEH.global_ts_atlas[]
                        names_for_filter = MEH.global_ts_names[]
                        om_for_filter = get(MEH.tp_organ_mapping, 0, MEH.global_organ_mapping[])
                        if atlas_for_filter !== nothing && !isempty(names_for_filter) && size(atlas_for_filter) == size(mask_compact)
                            for lid_f in Int.(unique(mask_compact))
                                lid_f <= 0 && continue
                                cur_o = lowercase(get(om_for_filter, lid_f, get(MEH.global_organ_mapping[], lid_f, "")))
                                if isempty(cur_o) || cur_o == "unknown" || occursin("skull", cur_o)
                                    re_o = LesionAssociation.classify_and_pick_best_organ(mask_compact, atlas_for_filter, names_for_filter, lid_f)
                                    if !isempty(re_o)
                                        MEH.global_organ_mapping[][lid_f] = re_o
                                        get!(MEH.tp_organ_mapping, 0, Dict{Int,String}())[lid_f] = re_o
                                    end
                                end
                            end
                        end
                        removed_tp0_lac = LesionAssociation.filter_lacrimal_lesions!(mask_compact, atlas_for_filter, names_for_filter; organ_mapping=om_for_filter)
                        if !isempty(removed_tp0_lac)
                            for r_lid in removed_tp0_lac
                                delete!(MEH.global_organ_mapping[], r_lid)
                                haskey(MEH.tp_organ_mapping, 0) && delete!(MEH.tp_organ_mapping[0], r_lid)
                                haskey(MEH.tp_segment_names, 0) && delete!(MEH.tp_segment_names[0], r_lid)
                            end
                            println("  [TP $tp_i] Filtered $(length(removed_tp0_lac)) physiological lacrimal gland lesions: $removed_tp0_lac"); flush(stdout)
                        end
                    end
                    
                    mask_i16 = Int16.(mask_compact)
                    anat_i16 = anatomy_vol !== nothing ? Int16.(anatomy_vol) : nothing
                    MEH.precompute_mask_centroids!(mask_compact, tp_i, node_name)
                    if anat_i16 !== nothing
                        try MEH.precompute_anatomy_ln_centroids!(anat_i16, tp_i, node_name) catch; end
                    end
                    try; MedEye3d.LesionMetadataWindow.precompute_all_volumes!(mask_compact, tp_i); catch; end
                    return MEH.TpCacheEntry(ct_vol_base, pet_vol_base, mask_compact, bone_mask, anatomy_vol, mask_i16, anat_i16)
                end
            end
        catch e
            @warn "[AppMain] Failed to load timepoint $tp_i ($group) from HDF5: $e" exception=(e, catch_backtrace())
            return nothing
        end
    end

    MEH.register_tp_loader!(load_single_tp_from_h5)
    MEH.register_h5_mask_saver!(h5_path, studies)
    try
        sp_meta = Tuple{Float64, Float64, Float64}(Float64.(first_spacing))
        or_meta = Tuple{Float64, Float64, Float64}(Float64.(first_origin))
        MedEye3d.LesionEditsRecorder.set_case_h5_path!(h5_path; spacing=sp_meta, origin=or_meta)
    catch e
        @warn "[AppMain] LesionEditsRecorder init failed: $e"
    end
    first_entry = load_single_tp_from_h5(0)
    lock(MEH._tp_cache_lock) do
        MEH.tp_data_cache[0] = first_entry
    end

    function entry_to_vdt(e::MEH.TpCacheEntry)
        mask_i16 = e.mask_i16
        bone_i8 = e.bone_mask
        anat_i16 = if e.anat_i16 !== nothing
            e.anat_i16
        elseif ts_atlas_aligned !== nothing
            Int16.(ts_atlas_aligned)
        else
            zeros(Int16, size(e.ct))
        end
        
        sz = size(e.ct)
        Vector{Vector{Any}}([
            Any[("CT", e.ct), ("PET", e.pet), ("Mask", mask_i16), ("Bone_Overlay", bone_i8), ("Anatomy", anat_i16)],
            Any[("CT", e.ct), ("PET", e.pet), ("Mask", mask_i16), ("Bone_Overlay", bone_i8), ("Anatomy", anat_i16)],
            Any[("CT", PermutedDimsArray(e.ct, (2,3,1))), ("PET", PermutedDimsArray(e.pet, (2,3,1))), ("Mask", PermutedDimsArray(mask_i16, (2,3,1))), ("Bone_Overlay", zeros(Int8, sz[2], sz[3], sz[1])), ("Anatomy", PermutedDimsArray(anat_i16, (2,3,1)))],
            Any[("CT", PermutedDimsArray(e.ct, (1,3,2))), ("PET", PermutedDimsArray(e.pet, (1,3,2))), ("Mask", PermutedDimsArray(mask_i16, (1,3,2))), ("Bone_Overlay", zeros(Int8, sz[1], sz[3], sz[2])), ("Anatomy", PermutedDimsArray(anat_i16, (1,3,2)))],
            Any[("CT", e.ct), ("PET", e.pet), ("Mask", mask_i16), ("Bone_Overlay", zeros(Int8, sz)), ("Anatomy", anat_i16)]
        ])
    end
    first_voxelDataTupleVector = entry_to_vdt(first_entry)
    m2_vdt = entry_to_vdt(first_entry)
    m2_vdt[2] = deepcopy(m2_vdt[5]) # Panel 7 (M2 Top-Right) gets full 5-texture spec for MRI Comparison & Quad modes
    append!(first_voxelDataTupleVector, m2_vdt) # Append 5 more panels for M2 (starts as a copy of TP0)

    ds = display_spacing
    spacings = [[ds], [ds], [(ds[2], ds[3], ds[1])], [(ds[1], ds[3], ds[2])], [ds]]
    append!(spacings, deepcopy(spacings))
    origins = [[(0.0, 0.0, 0.0)] for _ in 1:10]
    dummyStudySrc = Vector{Vector{Tuple{String,String}}}()

    # 3. Lesion List & Match Groups
    try; LesionAssociation.load_matches_from_h5(h5_path); catch; end
    match_groups = LesionAssociation.get_match_groups()
    try; GLFW.PollEvents(); catch; end

    MEH.precompute_mask_centroids!(first_mask, 0, get(tp_nodes_map, 0, "PET_Lesions_0"))
    lesion_ids_ints = sort(collect(valid_tp0_lids))
    tp0_sn = get(MEH.tp_segment_names, 0, Dict{Int, String}())
    try; GLFW.PollEvents(); catch; end

    lesion_list = if isempty(lesion_ids_ints)
        ["(none)"]
    else
        map(lesion_ids_ints) do i
            seg_int = Int(i)
            display_name = ""
            # 0. Try persisted annotations first
            if haskey(persisted_annotations, string(seg_int))
                p_entry = persisted_annotations[string(seg_int)]
                if p_entry isa AbstractDict
                    p_disp = get(p_entry, "_display_name", "")
                    p_anat = get(p_entry, "BaseAnatomy", "")
                    p_side = get(p_entry, "BaseAnatomySide", "")
                    if !isempty(p_disp) && !startswith(p_disp, "Lesion ")
                        clean_disp = replace(p_disp, Regex("^$(seg_int):\\s*") => "")
                        display_name = clean_disp
                    elseif !isempty(p_anat)
                        clean_a = replace(p_anat, r"\s*\(UBERON\)" => "")
                        clean_a = titlecase(replace(clean_a, "_" => " "))
                        display_name = (isempty(p_side) || p_side == "None" ? "" : "$p_side ") * clean_a
                    end
                end
            end
            # 1. Try seg_names, skip generic placeholders
            if isempty(display_name) && haskey(tp0_sn, seg_int) && !isempty(tp0_sn[seg_int])
                sn = replace(tp0_sn[seg_int], Regex("^$(seg_int):\\s*") => "")
                if !startswith(sn, "unknown_") && !startswith(sn, "Segment") && !startswith(sn, "artificial_")
                    cent = get(MEH.lesion_centroids_cache, (0, seg_int), get(MEH.lesion_centroids_cache, seg_int, nothing))
                    cz = cent !== nothing ? cent[3] : 0
                    sn, _ = LesionAssociation.sanitize_anatomy_by_z(sn, "", cz, MEH.volume_z_size[])
                    if !isempty(sn)
                        display_name = sn
                    end
                end
            end
            # 2. Try per-TP organ mapping (from preprocessing)
            if isempty(display_name) && haskey(MEH.tp_organ_mapping, 0)
                tp0_organs = MEH.tp_organ_mapping[0]
                if haskey(tp0_organs, seg_int)
                    raw = tp0_organs[seg_int]
                    cent = get(MEH.lesion_centroids_cache, (0, seg_int), get(MEH.lesion_centroids_cache, seg_int, nothing))
                    cz = cent !== nothing ? cent[3] : 0
                    raw, _ = LesionAssociation.sanitize_anatomy_by_z(raw, "", cz, MEH.volume_z_size[])
                    if !isempty(raw)
                        display_name = titlecase(replace(raw, "_" => " "))
                    end
                end
            end
            # 3. Try legacy organ_mapping
            if isempty(display_name) && haskey(organ_mapping, seg_int)
                raw = organ_mapping[seg_int]
                cent = get(MEH.lesion_centroids_cache, (0, seg_int), get(MEH.lesion_centroids_cache, seg_int, nothing))
                cz = cent !== nothing ? cent[3] : 0
                raw, _ = LesionAssociation.sanitize_anatomy_by_z(raw, "", cz, MEH.volume_z_size[])
                if !isempty(raw)
                    display_name = titlecase(replace(raw, "_" => " "))
                end
            end
            # 4. Fallback
            if isempty(display_name)
                display_name = "Lesion $seg_int"
            end
            found_gid = nothing; found_matches = 0
            node_name_0 = get(tp_nodes_map, 0, "PET_Lesions_0")
            for (gid, members) in match_groups
                for (node, s_int, _) in members
                    if node == node_name_0 && s_int == seg_int
                        found_gid = gid; found_matches = length(members); break
                    end
                end
                found_gid !== nothing && break
            end
            found_gid !== nothing ? "$seg_int: $display_name [Grp $found_gid, $(found_matches) TPs]" : "$seg_int: $display_name"
        end
    end

    # Unmatched Candidate Sweep: Include groups without TP0 members
    node_name_0 = get(tp_nodes_map, 0, "PET_Lesions_0")
    unmatched_candidates = String[]
    for gid in sort(collect(keys(match_groups)))
        members = match_groups[gid]
        has_tp0 = any(m -> m[1] == node_name_0, members)
        if !has_tp0
            push!(unmatched_candidates, "$(1000 + gid): [SWEEP] Unmatched Candidate (Grp $gid)")
        end
    end
    if !isempty(unmatched_candidates)
        if lesion_list == ["(none)"]
            lesion_list = copy(unmatched_candidates)
        else
            append!(lesion_list, unmatched_candidates)
        end
    end

    active_lesion = Observables.Observable("(none)")
    if !isempty(lesion_list) && lesion_list[1] != "(none)"
        pref_id = ""
        if haskey(persisted_annotations, "_GLOBAL_APP_STATE")
            gst = persisted_annotations["_GLOBAL_APP_STATE"]
            if gst isa AbstractDict && haskey(gst, "active_lesion_id") && !isempty(gst["active_lesion_id"])
                pref_id = string(gst["active_lesion_id"])
            end
        end
        pref_int = LesionMetadataWindow.parse_lesion_id(pref_id)
        found_idx = 1
        if pref_int !== nothing
            for (idx, opt) in enumerate(lesion_list)
                if LesionMetadataWindow.parse_lesion_id(opt) == pref_int
                    found_idx = idx
                    break
                end
            end
        else
            # If no preference is stored, prefer a prostate lesion if present
            for (idx, opt) in enumerate(lesion_list)
                opt_l = lowercase(opt)
                if occursin("prostate", opt_l)
                    found_idx = idx
                    break
                end
            end
        end
        active_lesion[] = lesion_list[found_idx]
    end
    lesion_ids = Observables.Observable(lesion_list)

    # 4. Create Makie control window layout
    println("Creating Makie control panel layout...")
    annot_companion = replace(h5_path, r"\.(h5|hdf5)$"i => "_annotations.json")
    makie_win = LesionMetadataWindow.create_metadata_window(active_lesion, lesion_ids, nothing; save_path = annot_companion)

    # 5. Launch Vulkan display
    println("Launching MedEye3D Vulkan display...")
    mainViewer = SegmentationDisplay.displayImage(
        dummyStudySrc;
        textureSpecArray=textureSpecArray,
        voxelDataTupleVector=first_voxelDataTupleVector,
        spacings=spacings,
        origins=origins,
        windowWidth=1100,
        fractionOfMainImage=Float32(1.0),
        quadView=true
    )

    # 6. Connect Makie window to Vulkan channel & display
    println("Connecting Makie window to Vulkan channel...")
    try; GLFW.PollEvents(); catch; end
    LesionMetadataWindow.connect_channel!(makie_win, mainViewer.channel)
    makie_screen = LesionMetadataWindow.display_metadata_window(makie_win.fig)
    try; GLFW.PollEvents(); catch; end
    
    # 6b. Multi-Monitor M2 Launcher
    m2_window_cache = Ref{Any}(nothing)
    
    # Auto-place initial windows
    if !isempty(mainViewer.states) && mainViewer.states[1].mainForDisplayObjects !== nothing
        m1_win = mainViewer.states[1].mainForDisplayObjects.window
        m3_win = hasproperty(makie_screen, :glscreen) ? makie_screen.glscreen : nothing
        auto_place_windows!(m1_win, m2_window_cache[], m3_win)
    end
    try; GLFW.PollEvents(); catch; end

    on(makie_win.trigger_m2) do _
        println(">> [MULTI-MONITOR] Requesting Secondary Window spawn (mode: $(makie_win.m2_mode[]))...")
        
        if m2_window_cache[] === nothing
            # Create the window on the main thread (thread 1) to avoid X11/Wayland deadlocks
            GLFW.WindowHint(GLFW.CLIENT_API, GLFW.NO_API)
            new_window = GLFW.CreateWindow(1200, 800, "MedEye3D - Compare (M2)")
            GLFW.WindowHint(GLFW.CLIENT_API, GLFW.OPENGL_API)
            
            if new_window !== nothing
                GLFW.ShowWindow(new_window)
                m2_window_cache[] = new_window
                
                if !isempty(mainViewer.states) && mainViewer.states[1].mainForDisplayObjects !== nothing
                    m1_win = mainViewer.states[1].mainForDisplayObjects.window
                    m3_win = hasproperty(makie_screen, :glscreen) ? makie_screen.glscreen : nothing
                    auto_place_windows!(m1_win, new_window, m3_win)
                end
                
                # Register callbacks on the main thread!
                if length(mainViewer.states) >= 10
                    MedEye3d.ReactOnMouseClickAndDrag.registerMouseClickFunctions(new_window, mainViewer.states[6].calcDimsStruct, mainViewer.channel, 2)
                    MedEye3d.ReactToScroll.registerMouseScrollFunctions(new_window, mainViewer.channel, 2)
                    MedEye3d.ReactOnKeyboard.registerKeyboardFunctions(new_window, mainViewer.channel)
                    
                    GLFW.SetFramebufferSizeCallback(new_window, (win, fb_w, fb_h) -> begin
                        win_w, win_h = GLFW.GetWindowSize(win)
                        put!(mainViewer.channel, MedEye3d.MakieEvents.ResizeWindowEvent(Int(win_w), Int(win_h), Int(fb_w), Int(fb_h), 2))
                    end)
                    
                    # Fire an initial resize event to ensure layout calculates correctly
                    win_w, win_h = GLFW.GetWindowSize(new_window)
                    fb_w, fb_h = GLFW.GetFramebufferSize(new_window)
                    put!(mainViewer.channel, MedEye3d.MakieEvents.ResizeWindowEvent(Int(win_w), Int(win_h), Int(fb_w), Int(fb_h), 2))
                end
            end
        end
        
        mode_val = makie_win.m2_mode[]
        tp_cur = MedEye3d.SegmentationDisplay.MakieEventHandlers.current_tp_index[]
        if MedEye3d.SegmentationDisplay._current_m2_mode[] != mode_val
            put!(mainViewer.channel, LaunchM2Event(tp_cur, m2_window_cache[], mode_val))
        end
    end
    
    on(makie_win.m2_mode) do val
        val === nothing && return
        # Prevent re-dispatch loop if backend is already in this mode
        if MedEye3d.SegmentationDisplay._current_m2_mode[] != val
            tp_cur = MedEye3d.SegmentationDisplay.MakieEventHandlers.current_tp_index[]
            if m2_window_cache[] !== nothing
                put!(mainViewer.channel, LaunchM2Event(tp_cur, m2_window_cache[], val))
            elseif val != "Pure PET (Current TP)"
                notify(makie_win.trigger_m2)
            end
        end
        is_cmp = (val == "Compare Curr/Next TP")
        if makie_win.set_compare_mode[] != is_cmp
            makie_win.set_compare_mode[] = is_cmp
        end
    end
    
    # Compare mode is decoupled from M2 window creation.
    # Compare button only preloads next-TP data. If M2 is already open, auto-update it.
    # If M2 is NOT open, create it first, then switch to compare mode.
    on(makie_win.set_compare_mode) do val
        if val
            if m2_window_cache[] === nothing
                # M2 doesn't exist yet — trigger creation first
                notify(makie_win.trigger_m2)
            end
            # Now M2 should be open — switch it to compare mode
            tp_cur = MedEye3d.SegmentationDisplay.MakieEventHandlers.current_tp_index[]
            if makie_win.m2_mode[] != "Compare Curr/Next TP"
                makie_win.m2_mode[] = "Compare Curr/Next TP"
            elseif MedEye3d.SegmentationDisplay._current_m2_mode[] != "Compare Curr/Next TP"
                put!(mainViewer.channel, LaunchM2Event(tp_cur, m2_window_cache[], "Compare Curr/Next TP"))
            end
        else
            if makie_win.m2_mode[] == "Compare Curr/Next TP"
                makie_win.m2_mode[] = "Pure PET (Current TP)"
            end
        end
    end

    on(MedEye3d.SegmentationDisplay.MakieEventHandlers.tp_switched) do tp_idx
        if m2_window_cache[] !== nothing
            put!(mainViewer.channel, LaunchM2Event(tp_idx, m2_window_cache[], makie_win.m2_mode[]))
        end
    end

    # Live Case Switching Listener (triggered when user selects a patient in XNAT GUI)
    on(makie_win.on_switch_case) do new_h5_path
        (isempty(new_h5_path) || !isfile(new_h5_path)) && return
        println(">> [XNAT-SWITCH] Reloading 3D viewer from switched HDF5: $new_h5_path"); flush(stdout)
        obs_lmw = MedEye3d.LesionMetadataWindow._lmw_observables
        set_prog = get(obs_lmw, :set_xnat_progress, nothing)
        case_lbl = basename(dirname(new_h5_path))
        if case_lbl == "xnat_cache" || isempty(case_lbl)
            case_lbl = replace(basename(new_h5_path), "_preprocessed.h5" => "")
        end
        try
            set_prog !== nothing && set_prog(68.0, "Parsing scene hierarchy for $case_lbl...")
            lock(MEH._hdf5_io_lock) do
                HDF5.h5open(new_h5_path, "r") do h5_new
                    # 1. Parse studies from new file's scene_hierarchy.json
                    new_studies = []
                    if haskey(h5_new, "_meta_/scene_hierarchy.json")
                        try
                            hier = JSON.parse(read(h5_new["_meta_/scene_hierarchy.json"]))
                            function _ext_study(children, tfm_name)
                                ct_n = ""; pet_n = ""; mask_n = ""; ts_n = ""; max_a = ""; max_l = ""; sk_s = ""; mod = "PET"
                                for ch in children
                                    ch["type"] == "vtkMRMLLinearTransformNode" && continue
                                    nm = ch["name"]
                                    c_mod = get(ch, "modality", get(ch, "Modality", ""))
                                    if ch["type"] == "vtkMRMLScalarVolumeNode"
                                        if occursin("NM", nm) || occursin("PET", nm) || occursin("SUV", nm)
                                            pet_n = nm * ".nii.gz"
                                        elseif occursin("CT", nm) || occursin("MR", nm) || occursin("T2", nm) || occursin("ADC", nm) || occursin("DWI", nm) || occursin("T1", nm) || occursin("DCE", nm) || occursin("DYN", nm)
                                            ct_n = nm * ".nii.gz"
                                            if !isempty(c_mod) && uppercase(c_mod) != "CT"
                                                mod = uppercase(c_mod)
                                            end
                                        end
                                    elseif ch["type"] == "vtkMRMLSegmentationNode"
                                        if occursin("Lesion", nm) || occursin("mask", nm)
                                            mask_n = nm * ".nii.gz"; ts_n = nm
                                        elseif occursin("max_anatomy", nm)
                                            max_a = get(ch, "source", "max_anatomy.nii.gz")
                                        elseif occursin("skellytour", nm)
                                            sk_s = get(ch, "source", "skellytour.nii.gz")
                                        end
                                    end
                                end
                                return (mod, ct_n, pet_n, mask_n, ts_n, tfm_name, max_a, max_l, sk_s)
                            end
                            # 1) Extract top-level BASELINE study (whose volume nodes are root entries in scene_hierarchy.json)
                            b_root = _ext_study(hier, "")
                            if !isempty(b_root[2]) && !isempty(b_root[3])
                                m, c, p, k, t, tf, ma, ml, sk = b_root
                                push!(new_studies, (m, 0, "BASELINE", c, p, k, t, tf, ma, ml, sk, ""))
                            end
                            # 2) Extract any nested BASELINE or FollowUp Transform studies
                            tp_cnt = 0
                            for node in hier
                                if get(node, "name", "") == "BASELINE" && haskey(node, "children") && isempty(new_studies)
                                    m, c, p, k, t, tf, ma, ml, sk = _ext_study(node["children"], "")
                                    push!(new_studies, (m, 0, "BASELINE", c, p, k, t, tf, ma, ml, sk, ""))
                                elseif get(node, "type", "") == "vtkMRMLLinearTransformNode" && haskey(node, "children")
                                    tp_cnt += 1
                                    m, c, p, k, t, tf, ma, ml, sk = _ext_study(node["children"], node["name"] * ".tfm")
                                    push!(new_studies, (m, tp_cnt, "$m TP $tp_cnt", c, p, k, t, tf, ma, ml, sk, ""))
                                end
                            end
                        catch e
                            @warn "[XNAT-SWITCH] Failed parsing scene_hierarchy.json: $e"
                        end
                    end
                    if isempty(new_studies) && haskey(h5_new, "BASELINE")
                        base_ct = first(filter(k -> occursin("CT", k) || occursin("ct", k), keys(h5_new["BASELINE"])))
                        base_pet = first(filter(k -> occursin("PET", k) || occursin("SUV", k), keys(h5_new["BASELINE"])))
                        base_mask = first(filter(k -> occursin("Lesion", k) || occursin("mask", k), keys(h5_new["BASELINE"])))
                        push!(new_studies, ("PET", 0, "BASELINE", base_ct, base_pet, base_mask, "PET_Lesions_0", "", "", "", "", ""))
                    end

                    if !isempty(new_studies)
                        empty!(studies)
                        append!(studies, new_studies)
                        try
                            if MedEye3d.LesionEditsRecorder.has_pending_edits()
                                MEH.flush_all_dirty_masks!()
                            end
                            sw_ct = new_studies[1][4]
                            sw_sp = _read_h5_geom_tuple(h5_new, sw_ct, "spacing", (1.5234375, 1.5234375, 3.0))
                            sw_or = _read_h5_geom_tuple(h5_new, sw_ct, "origin", (0.0, 0.0, 0.0))
                            MedEye3d.LesionEditsRecorder.set_case_h5_path!(new_h5_path; spacing=sw_sp, origin=sw_or)
                        catch e
                            @warn "[XNAT-SWITCH] LesionEditsRecorder reset failed: $e"
                        end
                        MEH.register_h5_mask_saver!(new_h5_path, studies)
                        MEH.mri_compare_mode[] = false
                        MEH.mri_main_multimodal_mode[] = false
                        empty!(MEH.mri_compare_tps)
                        empty!(MEH.tp_labels)
                        empty!(MEH.tp_modalities)
                        empty!(MEH.tp_node_names)
                        empty!(MEH.tp_descriptions)
                        empty!(MEH.tp_english_descriptions)
                        try
                            MEH.load_semantic_filter_from_h5!(h5_new)
                        catch e
                            @warn "Could not load _meta_/semantic_filter.json on case switch: $e"
                        end

                        sw_date_entries = Dict{String, Any}()
                        if haskey(h5_new, "_meta_/metadata.json")
                            try
                                sw_meta = JSON.parse(read(h5_new["_meta_/metadata.json"]))
                                MEH.global_dicom_metadata[] = sw_meta isa Dict ? sw_meta : Dict("items" => sw_meta)
                                if sw_meta isa Dict
                                    for (mk, mv) in sw_meta
                                        if mv isa Dict && length(mk) >= 8 && all(isdigit, mk[1:8])
                                            sw_date_entries[mk] = mv
                                        end
                                    end
                                end
                            catch; end
                        end
                        sw_pet_dates = sort([k for (k, v) in sw_date_entries if haskey(v, "PET") || haskey(v, "PT") || occursin("PET", k)])
                        sw_mri_dates = sort([k for (k, v) in sw_date_entries if haskey(v, "MRI") || haskey(v, "MR") || occursin("MRI", k) || occursin("MR", k)])

                        for (s_i, st) in enumerate(studies)
                            tp_idx = s_i - 1
                            lbl = "$(st[1]) $(st[3]) (TP $tp_idx)"
                            MEH.tp_labels[tp_idx] = lbl
                            MEH.tp_modalities[tp_idx] = st[1]
                            MEH.tp_node_names[tp_idx] = st[7]
                            m_key = ""
                            if uppercase(st[1]) == "PET" && !isempty(sw_pet_dates)
                                m_key = sw_pet_dates[min(st[2] + 1, length(sw_pet_dates))]
                            elseif uppercase(st[1]) in ("T2", "MRI", "MR", "ADC", "DWI", "T1", "DCE", "DYNAMIC") && !isempty(sw_mri_dates)
                                m_key = sw_mri_dates[1]
                            end
                            if !isempty(m_key) && haskey(sw_date_entries, m_key)
                                minfo = sw_date_entries[m_key]
                                MEH.tp_descriptions[tp_idx] = get(minfo, "Description", "")
                                MEH.tp_english_descriptions[tp_idx] = get(minfo, "EnglishDescription", "")
                            else
                                MEH.tp_descriptions[tp_idx] = ""
                                MEH.tp_english_descriptions[tp_idx] = ""
                            end
                        end
                    end

                    # 2. Reload diffusivity for TP 0 and upload to GPU Heat-GDT
                    set_prog !== nothing && set_prog(76.0, "Uploading GPU Heat-GDT diffusivity for $case_lbl...")
                    empty!(MEH._tp_diffusivity_cache)
                    is_pf = haskey(h5_new, "_meta_/preflipped") && read(h5_new["_meta_/preflipped"]) == 1
                    sw_mod = MEH.heatgdt_edge_modality[]
                    sw_ds = sw_mod === :ct_only ? "diffusivity_ct" : (sw_mod === :pet_only ? "diffusivity_pet" : "diffusivity")
                    sw_bl = haskey(h5_new, "BASELINE") ? h5_new["BASELINE"] : nothing
                    sw_read = (sw_bl !== nothing && haskey(sw_bl, sw_ds)) ? sw_ds : ((sw_bl !== nothing && haskey(sw_bl, "diffusivity")) ? "diffusivity" : "")
                    if !isempty(sw_read)
                        diff_v = Float32.(read(sw_bl[sw_read]))
                        if !is_pf
                            diff_v = reverse(diff_v, dims=2)
                        end
                        MEH._tp_diffusivity_cache[(0, sw_mod)] = diff_v
                        if sw_read == "diffusivity"
                            MEH._tp_diffusivity_cache[0] = diff_v
                        end
                        MEH.heatgdt_current_loaded_modality[] = sw_mod
                        MedEye3d.InferenceClient.precompute_heatgdt_diffusivity(diff_v; tp_index=0)
                        MedEye3d.SegmentationDisplay._vk_heat_uploaded[] = false
                    end

                    # 3. Reload ATLAS, anatomy labels, segment names, and centroids
                    set_prog !== nothing && set_prog(86.0, "Loading anatomy & bone atlases for $case_lbl...")
                    sw_atlas = if haskey(h5_new, "ATLAS/max_anatomy_expert")
                        read(h5_new["ATLAS/max_anatomy_expert"])
                    elseif haskey(h5_new, "ATLAS/max_anatomy")
                        read(h5_new["ATLAS/max_anatomy"])
                    else
                        nothing
                    end
                    if sw_atlas !== nothing
                        if !is_pf
                            sw_atlas = reverse(sw_atlas, dims=2)
                        end
                        MEH.global_ts_atlas[] = sw_atlas
                        MEH.volume_z_size[] = size(sw_atlas, 3)
                    end
                    if haskey(h5_new, "ATLAS/skellytour")
                        MEH.global_bone_atlas[] = read(h5_new["ATLAS/skellytour"])
                    end
                    empty!(MEH.tp_segment_names)
                    empty!(MEH.tp_organ_mapping)
                    new_global_om = Dict{Int, String}()
                    if haskey(h5_new, "_meta_/organ_mapping")
                        try
                            raw_om = JSON.parse(read(h5_new["_meta_/organ_mapping"]))
                            if !isempty(raw_om)
                                first_val = first(values(raw_om))
                                if first_val isa AbstractDict
                                    sorted_tps = sort(collect(keys(raw_om)); by = k -> (parse(Int, string(k)) == 0 ? typemax(Int) : parse(Int, string(k))))
                                    for tp_str in sorted_tps
                                        tp_map = raw_om[tp_str]
                                        tp_idx = parse(Int, string(tp_str))
                                        MEH.tp_organ_mapping[tp_idx] = Dict{Int, String}()
                                        for (lid_str, organ) in tp_map
                                            lid = parse(Int, string(lid_str))
                                            org_s = string(organ)
                                            MEH.tp_organ_mapping[tp_idx][lid] = org_s
                                            if tp_idx == 0 || !haskey(new_global_om, lid) || isempty(new_global_om[lid]) || new_global_om[lid] == "Unknown"
                                                new_global_om[lid] = org_s
                                            end
                                        end
                                    end
                                else
                                    for (lid_str, organ) in raw_om
                                        lid = parse(Int, string(lid_str))
                                        new_global_om[lid] = string(organ)
                                    end
                                end
                            end
                        catch; end
                    end
                    MEH.global_organ_mapping[] = new_global_om
                    if haskey(h5_new, "_meta_/segment_names.json")
                        try
                            raw_sn = JSON.parse(read(h5_new["_meta_/segment_names.json"]))
                            for (tp_str, sdict) in raw_sn
                                tp_i = parse(Int, tp_str)
                                target = get!(MEH.tp_segment_names, tp_i, Dict{Int, String}())
                                for (sid_str, sname) in sdict
                                    target[parse(Int, sid_str)] = string(sname)
                                end
                            end
                        catch; end
                    end
                    new_ts_names = Dict{Int, String}()
                    if haskey(h5_new, "_meta_/max_anatomy_labels.json")
                        try
                            raw_labels = JSON.parse(read(h5_new["_meta_/max_anatomy_labels.json"]))
                            new_ts_names = Dict{Int, String}(parse(Int, k) => v for (k, v) in raw_labels)
                            MEH.global_ts_names[] = new_ts_names
                        catch; end
                    end
                    for (tp_i, _) in MEH.tp_modalities
                        MEH.anatomy_labels_cache[tp_i] = copy(new_ts_names)
                    end
                    if haskey(h5_new, "_meta_/prostate_anatomy_labels.json")
                        try
                            raw_prostate = JSON.parse(read(h5_new["_meta_/prostate_anatomy_labels.json"]))
                            prostate_labels = Dict{Int, String}(parse(Int, string(k)) => string(v) for (k, v) in raw_prostate)
                            for (tp_i, mod) in MEH.tp_modalities
                                if uppercase(strip(mod)) in ("T2", "MRI", "MR", "T1", "ADC", "DWI", "DCE", "DYNAMIC", "PROSTATE")
                                    MEH.anatomy_labels_cache[tp_i] = copy(prostate_labels)
                                end
                            end
                        catch; end
                    end
                    if haskey(h5_new, "CENTROIDS")
                        node_map_sw = Dict(s_idx - 1 => st[7] for (s_idx, st) in enumerate(studies))
                        for key in keys(h5_new["CENTROIDS"])
                            parts = split(key, "_lid")
                            if length(parts) == 2
                                tp_idx = tryparse(Int, replace(parts[1], "tp" => ""))
                                lid = tryparse(Int, parts[2])
                                if tp_idx !== nothing && lid !== nothing
                                    coords = read(h5_new["CENTROIDS/$key"])
                                    c = [Int(coords[1]), Int(coords[2]), Int(coords[3])]
                                    MEH.lesion_centroids_cache[(tp_idx, lid)] = c
                                    if tp_idx == 0
                                        MEH.lesion_centroids_cache[lid] = c
                                    end
                                end
                                continue
                            end
                            parts_ln = split(key, "_ln")
                            if length(parts_ln) == 2
                                tp_idx = tryparse(Int, replace(parts_ln[1], "tp" => ""))
                                aid = tryparse(Int, parts_ln[2])
                                if tp_idx !== nothing && aid !== nothing
                                    coords = read(h5_new["CENTROIDS/$key"])
                                    c = [Int(coords[1]), Int(coords[2]), Int(coords[3])]
                                    MEH.ln_centroids_cache[(tp_idx, aid)] = c
                                    nname = get(node_map_sw, tp_idx, "")
                                    !isempty(nname) && (MEH.ln_centroids_cache[(nname, aid)] = c)
                                    if tp_idx == 0
                                        MEH.ln_centroids_cache[aid] = c
                                    end
                                end
                            end
                        end
                    end
                end
            end
            try; LesionAssociation.load_matches_from_h5(new_h5_path); catch; end

            # 4. Trigger full TP 0 reload into Vulkan textures & refresh lesion list
            set_prog !== nothing && set_prog(94.0, "Uploading CT/PET/Lesion 3D textures to GPU...")
            put!(mainViewer.channel, MedEye3d.MakieEvents.SetTimePointEvent(0, 1))
            MEH.apply_current_windowing_to_states!(mainViewer.states)
            put!(mainViewer.channel, MedEye3d.MakieEvents.ScrollEvent(0, 1))
            put!(mainViewer.channel, MedEye3d.MakieEvents.SetWindowTitleEvent("MedEye3d - $case_lbl (Ready)"))
            @async begin
                for _w in 1:60
                    sleep(0.05)
                    if haskey(MEH.tp_data_cache, 0)
                        break
                    end
                end
                first_valid_lid = 0
                try
                    tp0_entry = lock(MEH._tp_cache_lock) do
                        haskey(MEH.tp_data_cache, 0) ? MEH.tp_data_cache[0] : nothing
                    end
                    tp0_mask = tp0_entry !== nothing ? tp0_entry.mask : nothing
                    tp0_anat = tp0_entry !== nothing ? (tp0_entry.anat_i16 !== nothing ? tp0_entry.anat_i16 : tp0_entry.anatomy) : nothing
                    if tp0_mask !== nothing
                        sw_valid_lids = Set{Int}(Int(x) for x in unique(tp0_mask) if x > 0)
                        if haskey(MEH.tp_segment_names, 0)
                            filter!(kv -> kv.first in sw_valid_lids, MEH.tp_segment_names[0])
                        end
                        lock(MEH._centroids_lock) do
                            for k in collect(keys(MEH.lesion_centroids_cache))
                                if (k isa Tuple && k[1] == 0 && !(k[2] in sw_valid_lids)) || (k isa Integer && !(k in sw_valid_lids))
                                    delete!(MEH.lesion_centroids_cache, k)
                                end
                            end
                        end
                        MEH.precompute_mask_centroids!(tp0_mask, 0, MEH.get_node_name_for_tp(0))
                        if tp0_anat !== nothing && isempty(MEH.ln_centroids_cache)
                            try MEH.precompute_anatomy_ln_centroids!(tp0_anat, 0, MEH.get_node_name_for_tp(0)) catch; end
                        end
                        if !isempty(sw_valid_lids)
                            first_valid_lid = minimum(sw_valid_lids)
                        end
                        obs_d = MedEye3d.LesionMetadataWindow._lmw_observables
                        empty!(MedEye3d.LesionMetadataWindow._cached_lesion_ids)
                        if haskey(obs_d, :refresh_dropdown_tp)
                            obs_d[:refresh_dropdown_tp][] = 0
                        end
                        if haskey(obs_d, :update_old_report_display)
                            try obs_d[:update_old_report_display]() catch; end
                        end
                    end
                catch; end
                if first_valid_lid > 0
                    try
                        put!(mainViewer.channel, MedEye3d.MakieEvents.SyncLesionEvent(first_valid_lid, true))
                    catch; end
                end
                set_prog !== nothing && set_prog(100.0, "READY — $case_lbl loaded & ready for interaction"; state=:ready)
            end
            println(">> [XNAT-SWITCH] Successfully switched viewer to $new_h5_path"); flush(stdout)
        catch e
            set_prog !== nothing && set_prog(0.0, "Error loading $case_lbl: $(sprint(showerror, e))"; state=:error)
            @warn "[XNAT-SWITCH] Error switching dataset to $new_h5_path: $e" exception=(e, catch_backtrace())
        end
    end


    # 7. Warmup JIT & initial event synchronization (never start in compare mode)
    if makie_win !== nothing
        if makie_win.set_compare_mode[]
            makie_win.set_compare_mode[] = false
        end
        if makie_win.m2_mode[] == "Compare Curr/Next TP"
            makie_win.m2_mode[] = "Pure PET (Current TP)"
        end
    end
    put!(mainViewer.channel, CompareTimePointsEvent(false))
    put!(mainViewer.channel, MakieEvents.ScrollEvent(0, 1))

    if !MedEye3d.InferenceClient.is_ai_enabled()
        MEH.set_ai_status!("[AI Disabled] (Viewer Mode)")
    end

    put!(mainViewer.channel, MedEye3d.MakieEvents.SetWindowTitleEvent("MedEye3d - LOADING APPLICATION... PLEASE WAIT"))

    @async begin
        t_startup = time_ns()
        
        # Phase 1: Pre-build E-PSMA structured reports (heavy work)
        try
            MedEye3d.EPSMAStructuredReport.prebuild_reports!()
            println("[STARTUP] E-PSMA reports pre-built"); flush(stdout)
        catch e
            @warn "[STARTUP] E-PSMA report pre-build failed" exception=(e, catch_backtrace())
        end
        
        # Phase 2: Wait for GUI preload (bbox cache, scroll, etc.) AND GPU Heat Diffusion to complete
        # Polling ensures all engines and HDF5 preloads are fully initialized before loading screen vanishes.
        obs = makie_win !== nothing ? MedEye3d.LesionMetadataWindow._lmw_observables : Dict()
        all_ready = false
        for _i in 1:200  # Wait up to 20 seconds (200 × 100ms)
            gui_done = !haskey(obs, :gui_preload_done) || obs[:gui_preload_done][]
            heat_done = (!MedEye3d.InferenceClient.is_heatgdt_available() || MedEye3d.SegmentationDisplay._vk_heat_uploaded[])
            if gui_done && heat_done
                all_ready = true
                break
            end
            try; GLFW.PollEvents(); catch; end
            sleep(0.1)
        end
        if !all_ready
            gui_ok = !haskey(obs, :gui_preload_done) || obs[:gui_preload_done][]
            heat_ok = MedEye3d.SegmentationDisplay._vk_heat_uploaded[]
            @warn "[STARTUP] Preload did not fully complete within 20s (gui=$gui_ok, heat_uploaded=$heat_ok), proceeding anyway"
        end
        
        # Phase 3: Small settle time for rendering/shaders
        sleep(0.3)
        
        try
            put!(mainViewer.channel, MedEye3d.MakieEvents.SetWindowTitleEvent("MedEye3d - Ready"))
            if makie_win !== nothing
                if haskey(obs, :loading_overlay_bg)
                    obs[:loading_overlay_bg].visible = false
                    obs[:loading_overlay_txt].visible = false
                end
                # Open separate XNAT companion window on startup
                if haskey(obs, :login_visible)
                    println("[STARTUP] Opening separate XNAT companion login window on startup"); flush(stdout)
                    obs[:login_visible][] = true
                end
            end
            
            # Flush any Wayland compositor close events queued during heavy startup
            GLFW.PollEvents()
            win = (!isempty(mainViewer.states) && mainViewer.states[1].mainForDisplayObjects !== nothing) ? mainViewer.states[1].mainForDisplayObjects.window : nothing
            if win !== nothing
                GLFW.SetWindowShouldClose(win, false)
            end
            
            MEH.app_is_loading[] = false
            put!(mainViewer.channel, MedEye3d.MakieEvents.ScrollEvent(0, 1))
            t_ms = (time_ns() - t_startup) / 1e6
            println("[STARTUP] App ready in $(round(t_ms, digits=0))ms (all_ready=$all_ready, heat_uploaded=$(MedEye3d.SegmentationDisplay._vk_heat_uploaded[]))"); flush(stdout)
        catch e
            @warn "Failed to hide loading screen: $e"
        finally
            MEH.app_is_loading[] = false
        end
    end

    println("MedEye3D interactive clinical workflow initialized."); flush(stdout)
    
    run_viewer_loop(mainViewer, makie_win)
end

"""
    launch_from_file(file_path::String; quad::Bool=true)

Loads and visualizes a medical image (NIfTI, DICOM, HDF5, etc.) from `file_path`.
"""
function launch_from_file(file_path::String; quad::Bool=true)
    println("Loading medical image: ", file_path)
    if !isfile(file_path)
        @error "Provided file path does not exist: $file_path"
        return
    end

    if endswith(lowercase(file_path), ".h5") || endswith(lowercase(file_path), ".hdf5")
        return launch_from_h5(file_path; quad=quad)
    end

    med_img = MedImages.load_image(file_path, "")
    vol_img = Float32.(med_img.voxel_data)
    spacing = Tuple(Float64.(med_img.spacing))
    origin = Tuple(Float64.(med_img.origin))

    launch_simple_volume(vol_img, basename(file_path); spacing=spacing, origin=origin, quad=quad)
end

"""
    run_app(args::Vector{String})

Dispatches CLI actions: help, version, image loading, or interactive study selector GUI.
"""
function run_app(args::Vector{String})
    println("MedEye3D standalone runtime initializing...")
    println("Arguments: ", args)
    println("Julia version: ", VERSION)
    println("Threads available: ", Threads.nthreads())

    if "--help" in args || "-h" in args
        println("""
        MedEye3D - High-Performance 3D Medical Image Annotation & Visualization
        
        Usage:
          MedEye3D.exe [options] [image_file]

        Options:
          -h, --help        Show this help message
          -v, --version     Show version information
          --logs, --open-logs Open the logs directory in Windows Explorer
          --log-dir         Print the path to the logs directory
          --show-logs       Print the latest output and error logs to console
          --tail-logs       Follow the application output log in real-time
          --ai, --enable-ai Enable and run local AI inference models (nnInteractive & HELPNet)
          --no-ai           Disable AI inference models (run in viewer-only mode)
          --demo            Launch default test case or synthetic 3D phantom viewer
          [file_path]       Open medical image file (.nii, .nii.gz, .mha, .h5)
        """)
        return
    end

    if "--version" in args || "-v" in args
        println("MedEye3D Version 0.5.11 (x86_64-w64-mingw32)")
        return
    end

    MedEye3d.Telemetry.log_action("APP_START", Dict("args" => args))

    # Query / configure whether to run AI inference models (nnInteractive & HELPNet) locally
    run_ai = MedEye3d.InferenceClient.prompt_start_ai_models(args)
    if run_ai
        println("[STARTUP] Local AI inference models (nnInteractive & HELPNet) requested.")
        MedEye3d.InferenceClient.set_ai_enabled!(true)
        # Launch worker in background so file selection and viewer startup are immediate
        @async begin
            try
                worker_ok = MedEye3d.InferenceClient.start_python_worker()
                if worker_ok
                    println("[STARTUP] AI inference models ready and connected.")
                else
                    err_msg = MedEye3d.InferenceClient.get_last_ai_error()
                    detail = isempty(err_msg) ? "Port $(MedEye3d.InferenceClient.get_ai_port()) unreachable" : err_msg
                    println("[STARTUP] Notice: Local AI inference models could not be started: $detail. Operating in viewer-only mode.")
                end
            catch e
                @warn "[STARTUP] Failed to initialize AI inference worker: $e"
            end
        end
    else
        println("[STARTUP] AI inference models disabled by user choice or configuration.")
        MedEye3d.InferenceClient.set_ai_enabled!(false)
    end

    app_root = dirname(Sys.BINDIR)
    default_h5_candidates = [
        joinpath(app_root, "data", "preprocessed_volumes.h5"),
        "D:\\MedEye3d.jl\\data\\preprocessed_volumes.h5",
        joinpath(@__DIR__, "..", "..", "data", "preprocessed_volumes.h5"),
        joinpath(get(ENV, "APPDATA", ""), "MedEye3D", "data", "preprocessed_volumes.h5"),
        joinpath(homedir(), "Downloads", "preprocessed_volumes.h5"),
        joinpath(homedir(), "Desktop", "preprocessed_volumes.h5"),
        joinpath(homedir(), "Documents", "preprocessed_volumes.h5"),
        joinpath(pwd(), "preprocessed_volumes.h5")
    ]
    default_h5_idx = findfirst(isfile, default_h5_candidates)
    default_h5 = default_h5_idx !== nothing ? default_h5_candidates[default_h5_idx] : nothing

    proj_idx = findfirst(==("--xnat-project"), args)
    subj_idx = findfirst(==("--xnat-subject"), args)
    if proj_idx !== nothing && proj_idx < length(args) && subj_idx !== nothing && subj_idx < length(args)
        xnat_proj = args[proj_idx + 1]
        xnat_subj = args[subj_idx + 1]
        println("[STARTUP] Direct XNAT launch requested: $xnat_proj / $xnat_subj")
        ok, creds, msg = MedEye3d.XnatAuth.auto_verify_credentials()
        if ok && creds !== nothing
            cache_dir = MedEye3d.XnatPreloader.get_local_cache_dir(xnat_proj, xnat_subj)
            target_h5 = joinpath(cache_dir, "$(xnat_subj)_preprocessed.h5")
            println("[STARTUP] Fetching preprocessed HDF5 from XNAT ($target_h5)...")
            dl_ok = MedEye3d.XnatClient.download_preprocessed_hdf5(creds, xnat_proj, xnat_subj, target_h5)
            if dl_ok && isfile(target_h5)
                launch_from_h5(target_h5; quad=true)
                return
            else
                println("[STARTUP] No preprocessed HDF5 found on XNAT for $xnat_subj. Running automatic preprocessing & upload...")
                script_path = joinpath(dirname(@__DIR__), "..", "scripts", "xnat", "xnat_preprocess_patient.sh")
                if isfile(script_path)
                    try
                        run(`bash $script_path --project $xnat_proj --subject $xnat_subj`)
                    catch e
                        @warn "Preprocessing execution error: $e"
                    end
                end
                if isfile(target_h5)
                    launch_from_h5(target_h5; quad=true)
                    return
                else
                    println("[STARTUP] Warning: Could not preprocess or download HDF5 for $xnat_subj. Falling back to file selector.")
                end
            end
        else
            println("[STARTUP] XNAT credentials invalid: $msg. Falling back to file selector.")
        end
    end

    file_args = filter(a -> !startswith(a, "-"), args)
    if !isempty(file_args) && isfile(file_args[1])
        MedEye3d.Telemetry.log_action("CLI_LOAD_FILE", Dict("path" => basename(file_args[1])))
        launch_from_file(file_args[1]; quad=true)
    elseif "--demo" in args
        if default_h5 !== nothing
            println("Launching default test dataset: ", default_h5)
            MedEye3d.Telemetry.log_action("CLI_LOAD_DEMO_DATASET")
            launch_from_h5(default_h5; quad=true)
        else
            MedEye3d.Telemetry.log_action("CLI_LOAD_SYNTHETIC_PHANTOM")
            launch_demo(; quad=true)
        end
    else
        println("Opening MedEye3D File Selector / Demo Launcher...")
        action, path = MedEye3d.StudySelectorWindow.prompt_open_or_demo()
        if action == :file && isfile(path)
            println("Selected file: ", path)
            MedEye3d.Telemetry.log_action("GUI_LOAD_FILE", Dict("path" => basename(path)))
            launch_from_file(path; quad=true)
        elseif default_h5 !== nothing
            println("No file selected. Launching default test dataset: ", default_h5)
            MedEye3d.Telemetry.log_action("GUI_LOAD_DEFAULT_DATASET")
            launch_from_h5(default_h5; quad=true)
        else
            println("No file selected. Launching interactive 3D demo phantom visualizer...")
            MedEye3d.Telemetry.log_action("GUI_LOAD_SYNTHETIC_PHANTOM")
            launch_demo(; quad=true)
        end
    end
end

"""
    julia_main()::Cint

Standard C-compatible entrypoint function required by PackageCompiler.jl.
Captures stdio and stderr into real-time flushed log files in `%APPDATA%\\MedEye3D\\logs`,
initializes loggers, catches unhandled exceptions, and returns exit code 0.
"""
function julia_main()::Cint
    # Intercept log inspection and monitoring flags before rotating files
    if any(a -> a in ARGS, ["--logs", "--open-logs", "--log-dir", "--show-logs", "--view-logs", "--tail-logs", "--follow-logs"])
        return handle_log_cli_args(ARGS)
    end

    log_dir = get_writable_log_dir()
    out_log_path = joinpath(log_dir, "medeye3d_output.log")
    err_log_path = joinpath(log_dir, "medeye3d_error.log")
    session_log_path = joinpath(log_dir, "medeye3d_session.log")

    # Rotate previous logs safely
    try
        if isfile(out_log_path)
            mv(out_log_path, joinpath(log_dir, "medeye3d_output_prev.log"), force=true)
        end
        if isfile(err_log_path)
            mv(err_log_path, joinpath(log_dir, "medeye3d_error_prev.log"), force=true)
        end
    catch
    end

    # Wrap log file creation in try/catch — if this fails, write emergency crash log next to exe
    local out_file, err_file
    try
        mkpath(log_dir)
        out_file = open(out_log_path, "w")
        err_file = open(err_log_path, "w")
    catch log_err
        # Emergency fallback: write crash info next to the executable
        emergency_log = joinpath(Sys.BINDIR, "medeye3d_CRASH.log")
        try
            open(emergency_log, "w") do ef
                println(ef, "MedEye3D EMERGENCY CRASH LOG - $(Dates.now())")
                println(ef, "Failed to create log files in: $log_dir")
                println(ef, "Error: $log_err")
                println(ef, "out_log_path: $out_log_path")
                println(ef, "err_log_path: $err_log_path")
                println(ef, "Sys.BINDIR: $(Sys.BINDIR)")
                println(ef, "APPDATA: ", get(ENV, "APPDATA", "<not set>"))
                println(ef, "pwd: $(pwd())")
                flush(ef)
            end
        catch; end
        # Fall back to temp directory
        log_dir = tempdir()
        out_log_path = joinpath(log_dir, "medeye3d_output.log")
        err_log_path = joinpath(log_dir, "medeye3d_error.log")
        session_log_path = joinpath(log_dir, "medeye3d_session.log")
        out_file = open(out_log_path, "w")
        err_file = open(err_log_path, "w")
    end

    init_msg = """
    =======================================================
     MedEye3D Session Started: $(Dates.now())
     Log Directory: $log_dir
     Output Log:    $out_log_path
     Error Log:     $err_log_path
     Julia Version: $VERSION
     Threads:       $(Threads.nthreads())
     Arguments:     $ARGS
    =======================================================
    """
    println(out_file, init_msg)
    flush(out_file)

    try
        open(session_log_path, "a") do sess
            println(sess, init_msg)
            flush(sess)
        end
    catch
    end

    exit_code = Cint(0)
    redirect_stdio(stdout=out_file, stderr=err_file) do
        logger = SimpleLogger(err_file, Logging.Info)
        with_logger(logger) do
            try
                run_app(ARGS)
            catch e
                exit_code = Cint(1)
                err_msg = "FATAL UNHANDLED EXCEPTION: $(sprint(showerror, e))\n$(sprint(Base.show_backtrace, catch_backtrace()))"
                println(stderr, err_msg)
                flush(stderr)
                try
                    open(session_log_path, "a") do sess
                        println(sess, "ERROR [$(Dates.now())]: $err_msg")
                        flush(sess)
                    end
                catch
                end
            finally
                end_msg = "MedEye3D Session Ended: $(Dates.now()) (Exit code: $exit_code)\n"
                println(stdout, end_msg)
                flush(stdout)
                flush(stderr)
                try
                    open(session_log_path, "a") do sess
                        println(sess, end_msg)
                        flush(sess)
                    end
                catch
                end
                try close(out_file) catch end
                try close(err_file) catch end
            end
        end
    end

    return exit_code
end

end # module MedEye3dApp
