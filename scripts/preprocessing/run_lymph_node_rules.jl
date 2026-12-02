#!/usr/bin/env julia
#=
run_lymph_node_rules.jl — Executes the external `lymph_node_rules` GPU pipeline
using MedEye3d.jl's precompiled `ln_julia_env` (avoids Manifest.toml conflicts
between host depots without mutating the external repository).

Usage:
  CUDA_VISIBLE_DEVICES=1 julia --project=scripts/preprocessing/ln_julia_env \
      scripts/preprocessing/run_lymph_node_rules.jl <case_raw_dir> [options]

Options:
  --ln-root <dir>     Path to lymph_node_rules repo (default: ENV["LN_RULES_DIR"] or /mnt/big/project_ssd/lymph_node_rules)
  --out-ln-dir <dir>  If provided (or default <parent>/lymph_nodes), runs pack_lymph_nodes_nifti.py
  --skip-pack         Skip NIfTI lymph node station packing after DagVm
  --force, -f         Recompute primary_masks.h5 and final_results_gpu.h5 even if cached
=#

using Pkg
Pkg.activate(joinpath(@__DIR__, "ln_julia_env"); io=devnull)

using CUDA
using KernelAbstractions
using HDF5
using NIfTI
using JSON
using Statistics
using Printf

const DEFAULT_LN_ROOT = get(ENV, "LN_RULES_DIR", "/mnt/big/project_ssd/lymph_node_rules")
const DEFAULT_SEG_PY  = get(ENV, "LN_SEG_PYTHON", "/mnt/big/project_ssd/lymph_node_rules/for_joanna/.local/conda/envs/seg/bin/python")

function parse_args(args::Vector{String})
    pos = String[]
    opts = Dict{String, String}()
    flags = Set{String}()
    i = 1
    while i <= length(args)
        a = args[i]
        if a in ("--force", "-f", "--skip-pack", "--help", "-h")
            push!(flags, a)
            i += 1
        elseif startswith(a, "--") && i + 1 <= length(args)
            opts[a] = args[i + 1]
            i += 2
        else
            push!(pos, a)
            i += 1
        end
    end
    return pos, opts, flags
end

function run_and_save_dag(ln_root::String, case_dir::String, primary_h5::String; force::Bool=false)
    DagVm = Main.DagVm
    json_dir = joinpath(ln_root, "jsons")
    if !isdir(json_dir)
        error("Clinical rules json dir not found: $json_dir")
    end

    final_h5 = joinpath(case_dir, "final_results_gpu.h5")
    packed_h5 = joinpath(case_dir, "packed_anatomical_tensor.h5")
    packed_reg = joinpath(case_dir, "packed_anatomical_tensor_registry.json")
    if !force && isfile(final_h5) && isfile(packed_h5) && filesize(final_h5) > 50_000
        println("=== [LN Rules] Reusing cached final_results_gpu.h5 & packed_anatomical_tensor.h5 ===")
        return
    end

    GC.gc(true)
    CUDA.reclaim()
    println("=== [LN Rules] Step 2: GPU DagVm station computation ($json_dir) ===")
    gen_masks, timing_dict, packed_tensor = Base.invokelatest(
        DagVm.run_pipeline, primary_h5; json_dir=json_dir, resolve_overlaps=true
    )

    timing_dict["case"] = basename(case_dir)
    out_dir = joinpath(case_dir, "lymph_node_outputs")
    mkpath(out_dir)
    for tp in (joinpath(case_dir, "pure_julia_gpu_time.json"), joinpath(out_dir, "pure_julia_gpu_time.json"))
        open(tp, "w") do io
            JSON.print(io, timing_dict, 4)
        end
    end

    println("Saving $(length(gen_masks)) masks to $final_h5...")
    h5open(final_h5, "w"; libver_bounds=(v"1.8", v"1.10")) do f
        for (k, v) in gen_masks
            arr = collect(v)
            if eltype(arr) == Bool
                arr = UInt8.(arr)
            elseif eltype(arr) != UInt8
                arr = UInt8.(arr .> 0)
            end
            if ndims(arr) == 3
                chk = (min(128, size(arr, 1)), min(128, size(arr, 2)), min(32, size(arr, 3)))
                f[k, chunk=chk, compress=1] = arr
            end
        end
    end

    if packed_tensor !== nothing && (force || !isfile(packed_h5))
        packed_cpu = Array(packed_tensor.data)
        num_used = packed_tensor.num_channels_used
        packed_used = packed_cpu[:, :, :, 1:num_used]
        h5open(packed_h5, "w"; libver_bounds=(v"1.8", v"1.10")) do f
            f["packed_tensor"] = packed_used
            attrs(f["packed_tensor"])["description"] = "4D UInt8 packed anatomical tensor (X, Y, Z, C)"
            attrs(f["packed_tensor"])["num_channels_used"] = num_used
            attrs(f["packed_tensor"])["shape"] = collect(Int64, size(packed_used))
        end
        registry_dict = Dict{String, Any}(
            name => Dict("channel" => ch, "id" => Int(id))
            for (name, (ch, id)) in packed_tensor.registry
        )
        open(packed_reg, "w") do io
            JSON.print(io, Dict(
                "description" => "PackedTensor registry: maps anatomical structure names to (channel_index, integer_id) in packed_anatomical_tensor.h5",
                "num_channels_used" => num_used,
                "total_masks" => length(registry_dict),
                "dims" => [packed_tensor.dims...],
                "masks" => registry_dict,
            ), 4)
        end
        println("✅ Saved packed_anatomical_tensor.h5 ($(num_used) channels, $(length(registry_dict)) masks)")
    end
end

function main()
    pos, opts, flags = parse_args(ARGS)
    if isempty(pos) || "--help" in flags || "-h" in flags
        println("Usage: julia --project=scripts/preprocessing/ln_julia_env $PROGRAM_FILE <case_raw_dir> [--ln-root DIR] [--out-ln-dir DIR] [--skip-pack] [--force]")
        exit(isempty(pos) ? 1 : 0)
    end

    case_raw_dir = abspath(pos[1])
    ln_root = abspath(get(opts, "--ln-root", DEFAULT_LN_ROOT))
    force = ("--force" in flags) || ("-f" in flags)
    skip_pack = "--skip-pack" in flags

    if !isdir(case_raw_dir)
        error("Case directory not found: $case_raw_dir")
    end
    julia_gpu_dir = joinpath(ln_root, "src", "julia_gpu")
    if !isdir(julia_gpu_dir)
        error("lymph_node_rules/src/julia_gpu not found at: $julia_gpu_dir (set LN_RULES_DIR or --ln-root)")
    end

    # Ensure `python3` resolves to `seg` env so `synthesize_missing_segmentations.py` has nibabel.
    if isfile(DEFAULT_SEG_PY)
        seg_bin = dirname(DEFAULT_SEG_PY)
        cur_path = get(ENV, "PATH", "")
        if !startswith(cur_path, seg_bin * ":")
            ENV["PATH"] = seg_bin * ":" * cur_path
        end
    end

    Base.include(Main, joinpath(julia_gpu_dir, "preprocessing", "MedImagesIO.jl"))
    Base.include(Main, joinpath(julia_gpu_dir, "preprocessing", "Landmarks.jl"))
    Base.include(Main, joinpath(julia_gpu_dir, "preprocessing", "PrimaryHDF5.jl"))
    Base.include(Main, joinpath(julia_gpu_dir, "preprocessing", "coordinator.jl"))
    Base.include(Main, joinpath(julia_gpu_dir, "main", "Evaluator.jl"))
    Base.include(Main, joinpath(julia_gpu_dir, "main", "MaskPacker.jl"))
    Base.include(Main, joinpath(julia_gpu_dir, "main", "StaticArena.jl"))
    Base.include(Main, joinpath(julia_gpu_dir, "main", "GpuCCL.jl"))
    Base.include(Main, joinpath(julia_gpu_dir, "main", "RuleExecutors.jl"))
    @eval Main using .RuleExecutors
    Base.include(Main, joinpath(julia_gpu_dir, "main", "kernels_custom_rules.jl"))
    @eval Main using .CustomRules
    Base.include(Main, joinpath(julia_gpu_dir, "main", "DagVm.jl"))

    Coordinator = Main.Coordinator

    println("=== [LN Rules] Step 1: Structure synthesis & primary_masks.h5 ===")
    Base.invokelatest(
        Coordinator.coordinate_case_pipeline,
        case_raw_dir;
        force_step1=false,
        force_step2=force,
        run_dag_fn=(cdir, h5p) -> run_and_save_dag(ln_root, cdir, h5p; force=force),
    )

    if !skip_pack
        out_ln_dir = abspath(get(opts, "--out-ln-dir", joinpath(dirname(case_raw_dir), "lymph_nodes")))
        pack_script = joinpath(ln_root, "scripts", "pack_lymph_nodes_nifti.py")
        all_ln_nii = joinpath(out_ln_dir, "all_lymph_nodes.nii.gz")
        if isfile(pack_script) && (force || !isfile(all_ln_nii))
            py_bin = isfile(DEFAULT_SEG_PY) ? DEFAULT_SEG_PY : "python3"
            println("=== [LN Rules] Step 3: Packing canonical LN NIfTIs -> $out_ln_dir ===")
            run(`$py_bin $pack_script $case_raw_dir $out_ln_dir`)
        end
    end

    println("✅ [LN Rules] Pipeline completed cleanly for: $case_raw_dir")
end

main()
