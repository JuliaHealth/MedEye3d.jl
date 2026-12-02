#!/usr/bin/env julia
"""
CLI wrapper for MedEye3d.UOTLesionTracker (Registration-Aware Unbalanced
Optimal Transport and Sliding-Laplacian lesion tracking).

Examples:
    JULIA_NUM_THREADS=1 julia --project=. scripts/preprocessing/run_uot_lesion_tracking.jl --self-test-phantom --verbose
    JULIA_NUM_THREADS=1 julia --project=. scripts/preprocessing/run_uot_lesion_tracking.jl data/cases/Prostata_bimodal/Pat23/preprocessed_volumes.h5 --dry-run --verbose
"""

using Pkg
Pkg.activate(joinpath(@__DIR__, "..", ".."))

using MedEye3d
using MedEye3d.UOTLesionTracker

function _print_usage()
    println("""
Usage:
  julia --project=. scripts/preprocessing/run_uot_lesion_tracking.jl [<h5_path>] [options]

Options:
  --cost-mode <4a|4b|hybrid|fugw>        UOT ground cost formulation (default: hybrid)
  --reg-backend <auto|svf|external|none> Dense 3D registration backend (default: auto)
  --disp-field <path>                    External 4D displacement NIfTI/HDF5 path
  --device <auto|cuda|cpu>               Compute device for MIND-SSC & SVF (default: auto)
  --instance-level <component|label>     26-connected components vs integer label level
  --mass-mode <surface|cm3>              Lesion measure: (vol_cm3)^(2/3) or vol_cm3
  --prefer-expert                        Prefer *_expert segmentation datasets when present
  --no-filter-physio                     Disable parotid/submandibular/lacrimal/bladder exclusion
  --write-matches                        Write _meta_/matches.json (backs up prior matches)
  --dry-run                              Compute and print without writing to HDF5
  --output-json <path>                   Optional path to export JSON tracking report
  --self-test-phantom                    Run Step 7 2D diaphragm phantom verification
  --verbose                              Print detailed study & pair diagnostics
  -h, --help                             Show this help message
""")
end

function main()
    h5_path::Union{Nothing, String} = nothing
    cost_mode = "hybrid"
    reg_backend = "auto"
    disp_field::Union{Nothing, String} = nothing
    device = "auto"
    instance_level = "component"
    mass_mode = "surface"
    prefer_expert = false
    filter_physiological = true
    write_matches = false
    dry_run = false
    output_json::Union{Nothing, String} = nothing
    self_test_phantom = false
    verbose = false

    i = 1
    while i <= length(ARGS)
        arg = ARGS[i]
        if arg == "-h" || arg == "--help"
            _print_usage()
            return 0
        elseif arg == "--cost-mode"
            i += 1; i > length(ARGS) && error("--cost-mode requires a value")
            cost_mode = ARGS[i]
        elseif arg == "--reg-backend"
            i += 1; i > length(ARGS) && error("--reg-backend requires a value")
            reg_backend = ARGS[i]
        elseif arg == "--disp-field"
            i += 1; i > length(ARGS) && error("--disp-field requires a value")
            disp_field = ARGS[i]
        elseif arg == "--device"
            i += 1; i > length(ARGS) && error("--device requires a value")
            device = ARGS[i]
        elseif arg == "--instance-level"
            i += 1; i > length(ARGS) && error("--instance-level requires a value")
            instance_level = ARGS[i]
        elseif arg == "--mass-mode"
            i += 1; i > length(ARGS) && error("--mass-mode requires a value")
            mass_mode = ARGS[i]
        elseif arg == "--output-json"
            i += 1; i > length(ARGS) && error("--output-json requires a value")
            output_json = ARGS[i]
        elseif arg == "--prefer-expert"
            prefer_expert = true
        elseif arg == "--no-filter-physio" || arg == "--no-filter-physiological"
            filter_physiological = false
        elseif arg == "--write-matches"
            write_matches = true
        elseif arg == "--dry-run"
            dry_run = true
        elseif arg == "--self-test-phantom"
            self_test_phantom = true
        elseif arg == "--verbose"
            verbose = true
        elseif !startswith(arg, "-") && h5_path === nothing
            h5_path = arg
        else
            error("Unknown or unexpected argument: $arg")
        end
        i += 1
    end

    if self_test_phantom
        res = UOTLesionTracker.run_diaphragm_phantom_verification(; verbose = true)
        if !res["passed"]
            return 1
        end
        h5_path === nothing && return 0
    end

    if h5_path === nothing
        _print_usage()
        error("Must provide <h5_path> or --self-test-phantom")
    end

    cfg = UOTTrackingConfig(
        instance_level = instance_level,
        mass_mode = mass_mode,
        prefer_expert = prefer_expert,
        filter_physiological = filter_physiological,
        reg_backend = reg_backend,
        disp_field_path = disp_field,
        device = device,
        cost_mode = cost_mode,
    )

    UOTLesionTracker.track_hdf5_uot!(
        h5_path;
        config = cfg,
        dry_run = dry_run,
        write_matches = write_matches,
        output_json = output_json,
        verbose = verbose,
    )
    return 0
end

exit(main())
