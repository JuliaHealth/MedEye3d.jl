#!/usr/bin/env python3
"""
preprocess_from_raw.py — Turnkey From-Scratch MedEye3d.jl Preprocessor
======================================================================

Starts STRICTLY from raw base images and base lesion segmentations (NO precomputed
lymph nodes, NO precomputed TotalSegmentator/CADS/Skellytour/Dataset501 masks,
NO precomputed CT-MRI registration transforms):

  1. Base SUV calibration (if PET DICOM directory supplied and SUV NIfTI absent)
  2. External `lymph_node_rules` whole-body CT anatomy segmentation
     (TotalSegmentator + SlicerDental + MuscleMap + NV-Segment-CTMR + Skellytour)
     + anatomical postprocessing + missing-structure synthesis
  3. External `lymph_node_rules` GPU DagVm execution (via MedEye3d `ln_julia_env`)
     + canonical lymph node NIfTI packing (`lymph_nodes/all_lymph_nodes.nii.gz`)
  4. CADS Tasks 556 & 558 (`seminal_vesicle`, `sigmoid_colon`, `spinal_canal`,
     `lacrimal_gland_left/right`, `optic_chiasm`, `optic_nerve_left/right`, `pituitary_gland`)
  5. Optional MRI bimodal branch (auto-enabled when MRI files exist in `--mri-dir` / `raw/`):
     - Unpack/repair interleaved DWI & eADC
     - TotalSegmentator MR (`total_mr`, with axial T1 fallback if pelvic bones < 3)
     - Dataset501_ProstateZonesLesions (`nnUNetv2_predict` on T2+ADC+DWI)
     - Two-stage Arun SVD + GPU SWD CT-MRI registration
  6. Mode-specific HDF5 packaging + champion neural edge/diffusivity fields
     (`TotalSegEdgePDE`, `TotalSegEdgePDE_PET`, `TotalSegEdgeNet v1`):
     - `bimodal` / `petct`: direct PyTorch sliding-window + pre-flipped HDF5 + invariant audit
     - `spectct`: per-TP Skellytour `--subseg`, Julia `preprocess_dataset.jl --skip-diffusivity`,
       and per-TP neural diffusivity replacement using $P_{99}$ SPECT scaling
"""

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import h5py
import numpy as np
import SimpleITK as sitk

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
LN_RULES_DIR = os.environ.get("LN_RULES_DIR", "/mnt/big/project_ssd/lymph_node_rules")
LN_SEG_PYTHON = os.environ.get(
    "LN_SEG_PYTHON",
    os.path.join(LN_RULES_DIR, "for_joanna", ".local", "conda", "envs", "seg", "bin", "python"),
)
LN_JULIA_ENV = os.path.join(SCRIPT_DIR, "ln_julia_env")
LN_RUNNER_JL = os.path.join(SCRIPT_DIR, "run_lymph_node_rules.jl")

sys.path.insert(0, SCRIPT_DIR)
from batch_process_cohort_dual_gpu import (
    PROSTATE_ZONE_LABELS,
    calibrate_suv_image,
    classify_mri_modality,
    compute_mri_diffusivity,
    compute_neural_edges,
    compute_two_stage_registration,
    layer_and_sanitize_ct_anatomy,
    select_ranked_mri_sequences,
    unpack_stacked_mri_volume,
)
from cads_anatomy_wiring import (
    filter_lacrimal_lesions,
    load_resampled_cads_arrays,
    merge_cads_structures,
    remove_edge_slice_lesions,
    run_cads_inference_for_ct,
)


def _find_python(preferred: str) -> str:
    return preferred if preferred and os.path.isfile(preferred) else sys.executable


def _stage_base_inputs(args, raw_dir: str, case_dir: str) -> tuple:
    """Copy or validate user-supplied base images into canonical paths."""
    os.makedirs(raw_dir, exist_ok=True)
    if args.mode == "spectct":
        ct_path = os.path.abspath(args.ct or os.path.join(case_dir, "Fixed_CT_Volume_0.nii.gz"))
        if not os.path.isfile(ct_path):
            raise FileNotFoundError(f"Baseline SPECT/CT CT not found: {ct_path}")
        return ct_path, None, None

    ct_path = os.path.join(raw_dir, "Fixed_CT_Volume.nii.gz")
    if args.ct:
        src_ct = os.path.abspath(args.ct)
        if src_ct != os.path.abspath(ct_path):
            shutil.copyfile(src_ct, ct_path)
    elif not os.path.isfile(ct_path):
        alt = os.path.join(case_dir, "Fixed_CT_Volume.nii.gz")
        if os.path.isfile(alt):
            shutil.copyfile(alt, ct_path)
    if not os.path.isfile(ct_path):
        raise FileNotFoundError(f"Base CT not found (pass --ct or place at {ct_path})")

    pet_path = os.path.join(raw_dir, "SUV_PET_Image_0.nii.gz")
    if args.pet:
        src_pet = os.path.abspath(args.pet)
        if src_pet != os.path.abspath(pet_path):
            shutil.copyfile(src_pet, pet_path)
    elif args.pet_dicom_dir and os.path.isdir(args.pet_dicom_dir):
        ct_img = sitk.ReadImage(ct_path)
        calibrate_suv_image(os.path.abspath(args.pet_dicom_dir), ct_img, "", pet_path)

    les_dest = None
    if args.ct_lesions:
        ext = ".seg.nrrd" if args.ct_lesions.endswith(".seg.nrrd") else ".nii.gz"
        les_dest = os.path.join(raw_dir, f"NNUNET_OR_Processed_Lesions_CT{ext}")
        if os.path.abspath(args.ct_lesions) != os.path.abspath(les_dest):
            shutil.copyfile(os.path.abspath(args.ct_lesions), les_dest)
    else:
        for cand in [
            os.path.join(raw_dir, "NNUNET_OR_Processed_Lesions_CT.seg.nrrd"),
            os.path.join(raw_dir, "Processed_Lesions_CT.seg.nrrd"),
            os.path.join(raw_dir, "PET_Lesions_0.nii.gz"),
            os.path.join(raw_dir, "NNUNET_OR_Processed_Lesions_CT.nii.gz"),
        ]:
            if os.path.isfile(cand):
                les_dest = cand
                break

    if args.mri_dir and os.path.isdir(args.mri_dir):
        for fn in sorted(os.listdir(args.mri_dir)):
            if fn.endswith((".nii.gz", ".nii")) and classify_mri_modality(fn):
                dst_m = os.path.join(raw_dir, fn)
                if not os.path.exists(dst_m):
                    shutil.copyfile(os.path.join(args.mri_dir, fn), dst_m)

    return ct_path, pet_path if os.path.isfile(pet_path) else None, les_dest


def run_ln_ct_segmentation(ct_path: str, seg_dir: str, gpu_id: int, fast: bool = False,
                           models=None, force: bool = False):
    """Step 1: Run external lymph_node_rules CT multi-model segmentation + postprocessing."""
    os.makedirs(seg_dir, exist_ok=True)
    seg_py = _find_python(LN_SEG_PYTHON)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PATH"] = os.path.dirname(seg_py) + ":" + env.get("PATH", "")

    # Avoid `lymph_node_rules/scripts` shadowing MuscleMap's `scripts.mm_segment` package.
    mm_bin = os.path.join(os.path.dirname(seg_py), "mm_segment")
    mm_marker = os.path.join(seg_dir, ".musclemap_task_completed")
    if (models is None or "musclemap" in models) and os.path.isfile(mm_bin) and (force or not os.path.isfile(mm_marker)):
        mm_env = env.copy()
        mm_env.pop("PYTHONPATH", None)
        mm_overlap = os.environ.get("MM_OVERLAP", "50")
        mm_chunk = os.environ.get("MM_CHUNK_SIZE", "8")
        print(f"    [LN Seg] Running MuscleMap pre-pass (clean PYTHONPATH, -s {mm_overlap} -c {mm_chunk})...")
        mm_res = subprocess.run([mm_bin, "-i", ct_path, "-o", seg_dir, "-s", mm_overlap, "-c", mm_chunk], env=mm_env)
        if mm_res.returncode == 0:
            with open(mm_marker, "w") as mf:
                mf.write("completed\n")

    done_marker = os.path.join(seg_dir, ".ts_task_total_completed")
    if not force and os.path.isfile(done_marker) and os.path.isfile(os.path.join(seg_dir, "liver.nii.gz")):
        print(f"    [LN Seg] Reusing existing segmentations in {seg_dir}")
        return

    seg_script = os.path.join(LN_RULES_DIR, "src", "anatomy_segmentation", "run_segmentation.py")
    post_script = os.path.join(LN_RULES_DIR, "src", "anatomy_segmentation", "postprocess_anatomy.py")
    if not os.path.isfile(seg_script):
        raise FileNotFoundError(f"lymph_node_rules run_segmentation.py missing at {seg_script}")

    env["PYTHONPATH"] = LN_RULES_DIR + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    cmd = [seg_py, seg_script, ct_path, seg_dir]
    if models:
        cmd.extend(["--models", *models])
    if fast:
        cmd.append("--fast")
    print(f"    [LN Seg] Running: {' '.join(cmd)}")
    subprocess.run(cmd, env=env, check=True)

    if os.path.isfile(post_script):
        subprocess.run([seg_py, post_script, seg_dir], env=env, check=True)


def run_ln_gpu_dag(raw_dir: str, out_ln_dir: str, gpu_id: int, force: bool = False):
    """Step 2: Run lymph_node_rules synthesis + primary_masks.h5 + DagVm + LN NIfTI packing."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["LN_RULES_DIR"] = LN_RULES_DIR
    env["LN_SEG_PYTHON"] = _find_python(LN_SEG_PYTHON)
    cmd = [
        "julia",
        f"--project={LN_JULIA_ENV}",
        LN_RUNNER_JL,
        raw_dir,
        "--ln-root", LN_RULES_DIR,
        "--out-ln-dir", out_ln_dir,
    ]
    if force:
        cmd.append("--force")
    print(f"    [LN DagVm] Running: {' '.join(cmd)}")
    subprocess.run(cmd, env=env, check=True)


def run_dataset501_prostate_seg(raw_dir: str, case_id: str, gpu_id: int, force: bool = False) -> str:
    """Run Dataset501_ProstateZonesLesions (T2 + ADC + DWI -> prostate_segmentation.nii.gz)."""
    out_ps = os.path.join(raw_dir, "prostate_segmentation.nii.gz")
    if not force and os.path.isfile(out_ps) and os.path.getsize(out_ps) > 2048:
        print(f"    [Dataset501] Reusing existing {out_ps}")
        return out_ps

    mri_map = {
        fn: os.path.join(raw_dir, fn)
        for fn in os.listdir(raw_dir)
        if fn.endswith((".nii.gz", ".nii"))
        and not fn.startswith(("Fixed_CT", "SUV", "CT", "totalseg", "prostate_segmentation"))
        and classify_mri_modality(fn)
    }
    ranked = select_ranked_mri_sequences(mri_map)
    t2_seq = next((s for s in ranked if s["mod"] == "T2" and s["plane"] == "ax"), None) or next((s for s in ranked if s["mod"] == "T2"), None)
    adc_seq = next((s for s in ranked if s["mod"] == "ADC" and "eadc" not in s["fn"].lower()), None)
    dwi_seq = next((s for s in ranked if s["mod"] == "DWI" and s["plane"] == "ax"), None) or next((s for s in ranked if s["mod"] == "DWI"), None)
    if not (t2_seq and adc_seq and dwi_seq):
        print(f"    [Dataset501] Skipping (requires T2+ADC+DWI; found t2={bool(t2_seq)}, adc={bool(adc_seq)}, dwi={bool(dwi_seq)})")
        return ""

    models_dir = os.path.join(REPO_ROOT, "models")
    ds_dir = os.path.join(models_dir, "Dataset501_ProstateZonesLesions")
    if not os.path.isdir(ds_dir):
        print(f"    [WARN] Dataset501 weights missing at {ds_dir}; skipping prostate zone segmentation")
        return ""

    t2_im = sitk.ReadImage(t2_seq["item"])
    adc_im = unpack_stacked_mri_volume(sitk.ReadImage(adc_seq["item"]), "ADC", adc_seq["fn"], ref_t2=t2_im)
    dwi_im = unpack_stacked_mri_volume(sitk.ReadImage(dwi_seq["item"]), "DWI", dwi_seq["fn"], ref_t2=t2_im, ref_adc=adc_im)

    with tempfile.TemporaryDirectory() as td:
        in_d = os.path.join(td, "in")
        out_d = os.path.join(td, "out")
        os.makedirs(in_d)
        os.makedirs(out_d)
        sitk.WriteImage(sitk.Cast(t2_im, sitk.sitkFloat32), os.path.join(in_d, f"{case_id}_0000.nii.gz"))
        sitk.WriteImage(sitk.Resample(adc_im, t2_im, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32), os.path.join(in_d, f"{case_id}_0001.nii.gz"))
        sitk.WriteImage(sitk.Resample(dwi_im, t2_im, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32), os.path.join(in_d, f"{case_id}_0002.nii.gz"))

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        env["nnUNet_results"] = models_dir
        env["nnUNet_raw"] = td
        env["nnUNet_preprocessed"] = td
        nn_bin = shutil.which("nnUNetv2_predict") or "/usr/local/bin/nnUNetv2_predict"
        cmd = [
            nn_bin, "-i", in_d, "-o", out_d,
            "-d", "501", "-c", "3d_fullres", "-f", "0", "1", "2", "3", "4",
            "-chk", "checkpoint_final.pth", "--disable_progress_bar",
        ]
        print(f"    [Dataset501] Predicting 8 prostate zones + tumor...")
        subprocess.run(cmd, env=env, check=True)
        pred_file = os.path.join(out_d, f"{case_id}.nii.gz")
        if os.path.isfile(pred_file):
            shutil.copyfile(pred_file, out_ps)
            return out_ps
    return ""


def _load_lesions(les_path: str, ref_img: sitk.Image) -> tuple:
    """Load CT lesions (.seg.nrrd or .nii.gz) resampled onto `ref_img` grid."""
    if not les_path or not os.path.isfile(les_path):
        shape = sitk.GetArrayFromImage(ref_img).shape
        return np.zeros(shape, dtype=np.int16), {}

    seg_names = {}
    cl_img = sitk.ReadImage(les_path)
    for k in cl_img.GetMetaDataKeys():
        if k.startswith("Segment") and k.endswith("_Name"):
            prefix = k[:-5]
            val_k = f"{prefix}_LabelValue"
            if cl_img.HasMetaDataKey(val_k):
                seg_names[str(int(cl_img.GetMetaData(val_k)))] = cl_img.GetMetaData(k)

    if cl_img.GetNumberOfComponentsPerPixel() > 1:
        comb_arr = np.zeros(cl_img.GetSize()[::-1], dtype=np.int16)
        for k in cl_img.GetMetaDataKeys():
            if k.startswith("Segment") and k.endswith("_LabelValue"):
                prefix = k[:-11]
                lv = int(cl_img.GetMetaData(k))
                layer_idx = int(cl_img.GetMetaData(f"{prefix}_Layer")) if cl_img.HasMetaDataKey(f"{prefix}_Layer") else 0
                comp_img = sitk.VectorIndexSelectionCast(cl_img, layer_idx, sitk.sitkInt16)
                comp_arr = sitk.GetArrayFromImage(comp_img)
                comb_arr[comp_arr == lv] = lv
        comb_img = sitk.GetImageFromArray(comb_arr)
        comb_img.CopyInformation(cl_img)
        cl_img = comb_img

    same_grid = (
        cl_img.GetSize() == ref_img.GetSize()
        and np.allclose(cl_img.GetSpacing(), ref_img.GetSpacing(), atol=1e-2)
        and np.allclose(cl_img.GetOrigin(), ref_img.GetOrigin(), atol=1e-1)
    )
    if not same_grid:
        cl_img = sitk.Resample(cl_img, ref_img, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkInt16)
    return sitk.GetArrayFromImage(cl_img).astype(np.int16), seg_names


def _verify_h5_invariants(h5_path: str):
    """Audit critical MedEye3d HDF5 invariants before reporting success."""
    with h5py.File(h5_path, "r") as f:
        assert "_meta_" in f, "Missing _meta_ group"
        assert int(f["_meta_/preflipped"][()]) == 1, "_meta_/preflipped must be 1"
        assert "BASELINE" in f, "Missing BASELINE group"
        assert "ATLAS/max_anatomy" in f, "Missing ATLAS/max_anatomy"
        for k in ("diffusivity", "diffusivity_pet", "diffusivity_ct"):
            assert k in f["BASELINE"], f"Missing BASELINE/{k}"
        max_anat = f["ATLAS/max_anatomy"][:]
        live_ids = {int(x) for x in np.unique(max_anat) if x > 0}
        assert len(live_ids) > 0, "ATLAS/max_anatomy is empty"
        labels_dict = json.loads(f["_meta_/max_anatomy_labels.json"][()])
        assert set(int(k) for k in labels_dict.keys()) == live_ids, "Label dict mismatch with ATLAS/max_anatomy IDs"


def process_petct_or_bimodal(args):
    """From-scratch pipeline for PET/CT and PET/CT + MRI cases."""
    case_dir = os.path.abspath(args.case_dir)
    raw_dir = os.path.join(case_dir, "raw")
    case_id = args.case_id or os.path.basename(case_dir)
    gpu_id = args.gpu

    ct_path, pet_path, les_path = _stage_base_inputs(args, raw_dir, case_dir)
    seg_dir = os.path.join(raw_dir, "segmentations")
    ln_dir = os.path.join(case_dir, "lymph_nodes")
    cads_dir = os.path.join(case_dir, "cads")

    print(f"=== [1/6] External lymph_node_rules CT Segmentation ({case_id}) ===")
    run_ln_ct_segmentation(ct_path, seg_dir, gpu_id=gpu_id, fast=args.fast_ts, models=args.models, force=args.force_seg)

    print(f"=== [2/6] External lymph_node_rules GPU DAG & LN Station Packing ===")
    run_ln_gpu_dag(raw_dir, ln_dir, gpu_id=gpu_id, force=args.force_ln)

    print(f"=== [3/6] CADS Tasks 556 & 558 ===")
    run_cads_inference_for_ct(ct_path, cads_dir, gpu_id=gpu_id, force=args.force_seg)

    ct_img = sitk.ReadImage(ct_path)
    ct_arr = sitk.GetArrayFromImage(ct_img).astype(np.float32)
    ct_shape = ct_arr.shape

    if pet_path and os.path.isfile(pet_path):
        pet_im = sitk.ReadImage(pet_path)
        if pet_im.GetSize() != ct_img.GetSize() or not np.allclose(pet_im.GetSpacing(), ct_img.GetSpacing(), atol=1e-2):
            pet_im = sitk.Resample(pet_im, ct_img, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        pet_arr = sitk.GetArrayFromImage(pet_im).astype(np.float32)
    else:
        pet_arr = np.zeros(ct_shape, dtype=np.float32)

    # Check MRI presence
    mri_map = {
        fn: os.path.join(raw_dir, fn)
        for fn in os.listdir(raw_dir)
        if fn.endswith((".nii.gz", ".nii"))
        and not fn.startswith(("Fixed_CT", "SUV", "CT", "totalseg", "prostate_segmentation", "PET_Lesions"))
        and classify_mri_modality(fn)
    }
    has_mri = bool(mri_map) and args.mode != "petct"

    ranked_mri = []
    tfm_obj = None
    mri_anatomy_arr = np.zeros(ct_shape, dtype=np.uint16)
    mr_gold_arr = np.zeros(ct_shape, dtype=np.int16)
    t2_arr = None
    extra_mri_series = []

    if has_mri:
        print(f"=== [4/6] MRI ProstateZonesLesions (Dataset501) & Two-Stage CT-MRI Registration ===")
        run_dataset501_prostate_seg(raw_dir, case_id, gpu_id=gpu_id, force=args.force_seg)
        tfm_path = compute_two_stage_registration(ct_img, raw_dir, device=f"cuda:{gpu_id}")
        tfm_obj = sitk.ReadTransform(tfm_path)
        ranked_mri = select_ranked_mri_sequences(mri_map)[:5]

        pros_nii = os.path.join(raw_dir, "prostate_segmentation.nii.gz")
        if os.path.isfile(pros_nii):
            p_img = sitk.ReadImage(pros_nii)
            p_arr = sitk.GetArrayFromImage(p_img)
            mr_l9 = (p_arr == 9).astype(np.uint8)
            if mr_l9.any():
                l9_im = sitk.GetImageFromArray(mr_l9)
                l9_im.CopyInformation(p_img)
                mr_gold_arr = sitk.GetArrayFromImage(
                    sitk.Resample(l9_im, ct_img, tfm_obj, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
                ).astype(np.int16)
            p8 = (np.isin(p_arr, list(range(1, 9)))).astype(np.uint16) * p_arr
            if p8.any():
                p8_im = sitk.GetImageFromArray(p8)
                p8_im.CopyInformation(p_img)
                mri_anatomy_arr = sitk.GetArrayFromImage(
                    sitk.Resample(p8_im, ct_img, tfm_obj, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt16)
                ).astype(np.uint16)

        t2_seq = next((s for s in ranked_mri if s["mod"] == "T2"), None)
        ref_t2_im = sitk.ReadImage(t2_seq["item"]) if t2_seq else None
        ref_adc_im = next((sitk.ReadImage(s["item"]) for s in ranked_mri if s["mod"] == "ADC"), None)
        ordered_mri = ([t2_seq] + [s for s in ranked_mri if s is not t2_seq]) if t2_seq else ranked_mri

        def _resample_mri(im_in):
            on_grid = (
                im_in.GetSize() == ct_img.GetSize()
                and np.allclose(im_in.GetSpacing(), ct_img.GetSpacing(), atol=1e-2)
                and np.allclose(im_in.GetOrigin(), ct_img.GetOrigin(), atol=1.0)
            )
            res_im = sitk.Resample(im_in, ct_img, sitk.Transform() if on_grid else tfm_obj, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
            arr_out = sitk.GetArrayFromImage(res_im).astype(np.float32)
            if np.max(arr_out) == 0.0 and on_grid:
                res_im = sitk.Resample(im_in, ct_img, tfm_obj, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
                arr_out = sitk.GetArrayFromImage(res_im).astype(np.float32)
            return np.maximum(0.0, arr_out)

        tp_idx = 2 if t2_seq else 1
        for seq in ordered_mri:
            im = sitk.ReadImage(seq["item"])
            im = unpack_stacked_mri_volume(im, seq["mod"], seq["fn"], ref_t2=ref_t2_im, ref_adc=ref_adc_im)
            arr = _resample_mri(im)
            pos = arr[arr > 0]
            if len(pos) > 0:
                p99 = float(np.percentile(pos, 99))
                scale = (1500.0 if seq["mod"] == "ADC" else 1000.0) / max(p99, 1.0)
                arr = arr * scale
            if t2_seq is not None and seq is t2_seq:
                t2_arr = arr
            else:
                extra_mri_series.append({"tp_idx": tp_idx, "mod": seq["mod"], "fn": seq["fn"], "desc": f"{seq['mod']} MRI Registered", "arr": arr})
                tp_idx += 1

    print(f"=== [5/6] Anatomy Layering, CADS Merge & Best XNAT Neural Edge Models ===")
    max_anat, anat_labels, bone_ids, bone_atlas, skellytour, excl_mask = layer_and_sanitize_ct_anatomy(ct_shape, raw_dir)
    cads_556, cads_558 = load_resampled_cads_arrays(case_dir, ref_img=ct_img)
    if cads_556 is not None or cads_558 is not None:
        max_anat, anat_labels = merge_cads_structures(max_anat, cads_556, cads_558, labels_dict=anat_labels, flip_y_cads=False)
        for k_s, k_name in anat_labels.items():
            if "lacrimal" in k_name:
                excl_mask[max_anat == int(k_s)] = 1

    edge_comb, edge_ct, edge_pet, diff_comb, diff_ct, diff_pet = compute_neural_edges(
        ct_arr, pet_arr, excl_mask, device=f"cuda:{gpu_id}"
    )

    ct_raw_arr = sitk.GetArrayFromImage(ct_img)
    ct_les_arr, ct_seg_names = _load_lesions(les_path, ct_img)
    flip_y = lambda a: np.flip(a, axis=1)

    ct_arr_f = flip_y(ct_raw_arr)
    pet_arr_f = flip_y(pet_arr)
    ct_les_f = flip_y(ct_les_arr)
    mr_gold_f = flip_y(mr_gold_arr)
    max_anat_f = flip_y(max_anat)
    bone_atlas_f = flip_y(bone_atlas)
    skellytour_f = flip_y(skellytour)
    mri_anat_f = flip_y(mri_anatomy_arr)

    for lid in [int(x) for x in np.unique(ct_les_f) if x > 0]:
        ct_seg_names.setdefault(str(lid), f"Lesion {lid}")
    for r_lid in remove_edge_slice_lesions(ct_les_f, edge_slices=2):
        ct_seg_names.pop(str(r_lid), None)
    rm_lac_ct, ct_labels, ct_organs = filter_lacrimal_lesions(ct_les_f, max_anat_f, anat_labels, seg_names=ct_seg_names)
    for r_lid in rm_lac_ct:
        ct_seg_names.pop(str(r_lid), None)

    mr_seg_names = {}
    mr_labels, mr_organs = [], {}
    if mr_gold_f.any():
        remove_edge_slice_lesions(mr_gold_f, edge_slices=2)
        _, mr_labels, mr_organs = filter_lacrimal_lesions(mr_gold_f, max_anat_f, anat_labels)
        if mr_labels == [1]:
            mr_organs = {"1": "Prostate"}
            mr_seg_names = {"1": "Prostate Primary Lesion"}

    matches = []
    mr_best_parent = {}
    if mr_labels and ct_labels:
        for mlid in mr_labels:
            mr_m = (mr_gold_f == mlid)
            best_lid, best_cnt = None, 0
            for lid in ct_labels:
                ov = int(np.sum(mr_m & (ct_les_f == lid)))
                if ov > best_cnt:
                    best_cnt, best_lid = ov, lid
            if best_lid is not None:
                mr_best_parent.setdefault(best_lid, []).append(mlid)
    for lid in ct_labels:
        children = [
            {"name": "PET_Lesions_1", "raw_lesion": f"Segment_{mlid}", "node": "child", "group_id": int(lid), "lesion": mr_seg_names.get(str(mlid), "Prostate Primary Lesion")}
            for mlid in mr_best_parent.get(lid, [])
        ]
        matches.append({
            "name": "PET_Lesions_0",
            "raw_lesion": f"Segment_{lid}",
            "node": "parent",
            "group_id": int(lid),
            "lesion": ct_seg_names.get(str(lid), f"Lesion {lid}"),
            "children": children,
        })

    centroids = {}
    for lid in ct_labels:
        zc, yc, xc = np.mean(np.argwhere(ct_les_f == lid), axis=0)
        centroids[f"tp0_lid{lid}"] = np.array([round(xc) + 1, round(yc) + 1, round(zc) + 1], dtype=np.int32)
    for mlid in mr_labels:
        zc, yc, xc = np.mean(np.argwhere(mr_gold_f == mlid), axis=0)
        centroids[f"tp1_lid{mlid}"] = np.array([round(xc) + 1, round(yc) + 1, round(zc) + 1], dtype=np.int32)

    print(f"=== [6/6] Packing Pre-flipped HDF5 -> {os.path.join(case_dir, args.out_h5)} ===")
    out_h5 = os.path.join(case_dir, args.out_h5)
    tmp_h5 = out_h5 + ".tmp"
    with h5py.File(tmp_h5, "w", libver="v110") as h5:
        sp = np.array(ct_img.GetSpacing(), dtype=np.float64)
        orig = np.array(ct_img.GetOrigin(), dtype=np.float64)
        dr = np.array(ct_img.GetDirection(), dtype=np.float64)

        def _attrs(ds):
            ds.attrs["spacing"] = sp
            ds.attrs["origin"] = orig
            ds.attrs["direction"] = dr

        b = h5.create_group("BASELINE")
        _attrs(b)
        for name, arr in (
            ("Fixed_CT_Volume_0.nii.gz", ct_arr_f),
            ("SUV_PET_Image_0.nii.gz", pet_arr_f),
            ("PET_Lesions_0.nii.gz", ct_les_f),
            ("max_anatomy.nii.gz", max_anat_f),
            ("skellytour.nii.gz", skellytour_f),
            ("diffusivity", flip_y(diff_comb)),
            ("edge_ct", flip_y(edge_ct)),
            ("diffusivity_ct", flip_y(diff_ct)),
            ("edge_pet", flip_y(edge_pet)),
            ("diffusivity_pet", flip_y(diff_pet)),
        ):
            _attrs(b.create_dataset(name, data=arr, compression="gzip", compression_opts=4, shuffle=True))

        a = h5.create_group("ATLAS")
        for name, arr in (("max_anatomy", max_anat_f), ("bone_atlas", bone_atlas_f), ("skellytour", skellytour_f)):
            _attrs(a.create_dataset(name, data=arr, compression="gzip", compression_opts=4, shuffle=True))

        scene_hierarchy = [
            {"name": "Fixed_CT_Volume_0", "type": "vtkMRMLScalarVolumeNode", "modality": "CT"},
            {"name": "SUV_PET_Image_0", "type": "vtkMRMLScalarVolumeNode", "modality": "PET"},
            {"name": "PET_Lesions_0", "type": "vtkMRMLSegmentationNode", "segments": [ct_seg_names.get(str(i), f"Lesion {i}") for i in ct_labels]},
            {"name": "max_anatomy_fixed_ct_0", "source": "max_anatomy.nii.gz", "type": "vtkMRMLSegmentationNode"},
            {"name": "skellytour_fixed_ct_0", "source": "skellytour.nii.gz", "type": "vtkMRMLSegmentationNode"},
        ]

        organ_mapping = {"0": ct_organs}
        segment_names_dict = {"0": ct_seg_names}
        mr_tps = []
        if t2_arr is not None:
            mr_tps.append({"tp_idx": 1, "mod": "T2", "desc": "T2 MRI Registered", "arr": t2_arr})
        mr_tps.extend(extra_mri_series)
        for s in mr_tps:
            ti = s["tp_idx"]
            diff_m = compute_mri_diffusivity(s["arr"], mri_anatomy=mri_anatomy_arr, exclusion_mask=excl_mask)
            grp = h5.create_group(f"TFM_Transform_FollowUp_to_Baseline_{ti}.tfm")
            for k, arr in (
                (f"Fixed_CT_Volume_{ti}.nii.gz", flip_y(s["arr"])),
                (f"SUV_PET_Image_{ti}.nii.gz", pet_arr_f),
                (f"PET_Lesions_{ti}.nii.gz", mr_gold_f),
                ("max_anatomy.nii.gz", mri_anat_f),
                ("diffusivity", flip_y(diff_m)),
            ):
                _attrs(grp.create_dataset(k, data=arr, compression="gzip", compression_opts=4, shuffle=True))
            organ_mapping[str(ti)] = dict(mr_organs) if mr_labels else {}
            segment_names_dict[str(ti)] = dict(mr_seg_names) if mr_labels else {}
            scene_hierarchy.append({
                "name": f"Transform_FollowUp_to_Baseline_{ti}",
                "type": "vtkMRMLLinearTransformNode",
                "transform_type": "Rigid/Affine (Linear)",
                "modality": s["mod"],
                "children": [
                    {"name": f"Fixed_CT_Volume_{ti}", "type": "vtkMRMLScalarVolumeNode", "modality": s["mod"], "series_description": s["desc"]},
                    {"name": f"SUV_PET_Image_{ti}", "type": "vtkMRMLScalarVolumeNode", "modality": "PET"},
                    {"name": f"PET_Lesions_{ti}", "type": "vtkMRMLSegmentationNode", "segments": list(mr_seg_names.values())},
                    {"name": f"max_anatomy_fixed_ct_{ti}", "source": "max_anatomy.nii.gz", "type": "vtkMRMLSegmentationNode"},
                ],
            })

        c_grp = h5.create_group("CENTROIDS")
        for ck, cv in centroids.items():
            c_grp.create_dataset(ck, data=cv)

        m_grp = h5.create_group("_meta_")
        m_grp.create_dataset("preflipped", data=np.int64(1))
        m_grp.create_dataset("bone_label_ids", data=np.array(bone_ids, dtype=np.int32))
        m_grp.create_dataset("matches.json", data=json.dumps(matches))
        m_grp.create_dataset("max_anatomy_labels.json", data=json.dumps(anat_labels))
        m_grp.create_dataset("prostate_anatomy_labels.json", data=json.dumps(PROSTATE_ZONE_LABELS))
        m_grp.create_dataset("custom_options.json", data=json.dumps({"metadata_version": "2.0"}))
        meta_payload = {"patient_id": case_id, "case_id": case_id}
        try:
            from populate_radiological_reports import EXCEL_PATH as _RPT_XLSX, load_excel_reports as _load_rpt, build_metadata_dict as _build_rpt
            _pid_m = re.search(r"\d+", case_id)
            if _pid_m and os.path.isfile(_RPT_XLSX):
                _recs = _load_rpt(_RPT_XLSX)
                _pid = int(_pid_m.group())
                if _pid in _recs:
                    meta_payload = _build_rpt(meta_payload, case_id, _recs[_pid], {})
        except Exception:
            pass
        m_grp.create_dataset("metadata.json", data=json.dumps(meta_payload, ensure_ascii=False))
        m_grp.create_dataset("modification_status.json", data=json.dumps({"manually_modified": False, "modified_by": "", "last_modified": ""}))
        m_grp.create_dataset("scene_hierarchy.json", data=json.dumps(scene_hierarchy))
        m_grp.create_dataset("organ_mapping", data=json.dumps(organ_mapping))
        m_grp.create_dataset("segment_names.json", data=json.dumps(segment_names_dict))

    try:
        from batch_process_cohort_dual_gpu import get_llm_config
        from apply_edge_slices_and_semantic_filter import compute_and_store_semantic_filter
        api_base, api_key, llm_model = get_llm_config()
        if api_key:
            compute_and_store_semantic_filter(tmp_h5, api_base, api_key, model=llm_model, force=True)
    except Exception:
        pass

    os.replace(tmp_h5, out_h5)
    _verify_h5_invariants(out_h5)
    print(f"✅ [DONE] Verified HDF5 written to {out_h5} ({os.path.getsize(out_h5) / (1024 * 1024):.1f} MB)")


def _build_excl_mask_from_h5(h5f) -> np.ndarray:
    """Extract physiologic exclusion mask (bladder, kidney, lacrimal, parotid, submandibular) from ATLAS/max_anatomy."""
    if "ATLAS/max_anatomy" not in h5f or "_meta_/max_anatomy_labels.json" not in h5f:
        return None
    anat = h5f["ATLAS/max_anatomy"][:]
    labels_dict = json.loads(h5f["_meta_/max_anatomy_labels.json"][()])
    excl_ids = [
        int(k)
        for k, v in labels_dict.items()
        if any(u in str(v).lower() for u in ("bladder", "kidney", "lacrimal", "parotid", "submandibular"))
    ]
    return np.isin(anat, excl_ids).astype(np.uint8) if excl_ids else np.zeros(anat.shape, dtype=np.uint8)


def _ensure_spect_scene_hierarchy(case_dir: str, ct_files: list):
    """Build a minimal scene_hierarchy.json from discovered raw TP files when absent."""
    sh_path = os.path.join(case_dir, "scene_hierarchy.json")
    if os.path.isfile(sh_path):
        return
    nodes = []
    for idx, ct_f in enumerate(ct_files):
        m = re.search(r"_(\d+)\.nii\.gz$", ct_f)
        tp = m.group(1) if m else str(idx)
        ct_name = os.path.basename(ct_f)
        pet_cands = [
            f"SUV_PET_Image_{tp}.nii.gz",
            f"SPECT_NM_Vendor_Volume_{tp}.nii.gz",
            f"Fixed_PET_Volume_{tp}.nii.gz",
        ]
        pet_name = next((c for c in pet_cands if os.path.isfile(os.path.join(case_dir, c))), f"SUV_PET_Image_{tp}.nii.gz")
        les_cands = [f"PET_Lesions_{tp}.nii.gz", f"SPECT_Lesions_{tp}.nii.gz"]
        les_name = next((c for c in les_cands if os.path.isfile(os.path.join(case_dir, c))), f"PET_Lesions_{tp}.nii.gz")
        tp_children = [
            {"name": ct_name[:-7], "type": "vtkMRMLScalarVolumeNode", "modality": "CT" if idx == 0 else "NM"},
            {"name": pet_name[:-7], "type": "vtkMRMLScalarVolumeNode", "modality": "PET" if "SUV" in pet_name else "NM"},
            {"name": les_name[:-7], "type": "vtkMRMLSegmentationNode", "segments": []},
            {"name": f"max_anatomy_fixed_ct_{tp}", "source": f"anatomy_out_fixed_ct_{tp}/max_anatomy.nii.gz", "labels": f"anatomy_out_fixed_ct_{tp}/max_anatomy_labels.json", "type": "vtkMRMLSegmentationNode"},
            {"name": f"skellytour_fixed_ct_{tp}", "source": f"Skellytour_{tp}.nii.gz", "type": "vtkMRMLSegmentationNode"},
        ]
        tfm_name = f"Transform_FollowUp_to_Baseline_{tp}"
        if idx == 0 or not os.path.isfile(os.path.join(case_dir, f"{tfm_name}.tfm")):
            nodes.extend(tp_children)
        else:
            nodes.append({
                "name": tfm_name,
                "type": "vtkMRMLLinearTransformNode",
                "transform_type": "Rigid/Affine (Linear)",
                "children": tp_children,
            })
    with open(sh_path, "w") as sf:
        json.dump(nodes, sf, indent=2)
    print(f"    [SPECT/CT] Generated {sh_path} ({len(ct_files)} timepoints)")


def process_spectct(args):
    """From-scratch pipeline for multi-timepoint SPECT/CT cases."""
    case_dir = os.path.abspath(args.case_dir)
    gpu_id = args.gpu

    # Discover CT scans per timepoint (e.g. Fixed_CT_Volume_0.nii.gz, ...)
    ct_files = sorted(
        glob.glob(os.path.join(case_dir, "Fixed_CT_Volume_*.nii.gz")),
        key=lambda p: int(re.search(r"_(\d+)\.nii\.gz$", p).group(1)) if re.search(r"_(\d+)\.nii\.gz$", p) else 999,
    )
    if not ct_files:
        raise FileNotFoundError(f"No Fixed_CT_Volume_*.nii.gz found in {case_dir}")

    seg_py = _find_python(LN_SEG_PYTHON)
    skelly_bin = os.path.join(os.path.dirname(seg_py), "skellytour")
    if not os.path.isfile(skelly_bin):
        skelly_bin = shutil.which("skellytour") or "skellytour"

    base_ct = ct_files[0]
    base_anat_dir = None

    for ct_f in ct_files:
        m = re.search(r"_(\d+)\.nii\.gz$", ct_f)
        tp = m.group(1) if m else "0"
        anat_dir = os.path.join(case_dir, f"anatomy_out_fixed_ct_{tp}")
        if base_anat_dir is None:
            base_anat_dir = anat_dir
        run_ln_ct_segmentation(ct_f, anat_dir, gpu_id=gpu_id, fast=args.fast_ts, models=args.models, force=args.force_seg)

        skelly_dir = os.path.join(case_dir, f"skelly_{tp}")
        skelly_nii = os.path.join(case_dir, f"Skellytour_{tp}.nii.gz")
        if args.force_seg or not os.path.isfile(skelly_nii):
            # Reuse existing Skellytour subseg output produced during run_ln_ct_segmentation when available
            existing_sub = sorted(glob.glob(os.path.join(anat_dir, "*subseg*.nii*")))
            if existing_sub and not args.force_seg:
                shutil.copyfile(existing_sub[0], skelly_nii)
            else:
                os.makedirs(skelly_dir, exist_ok=True)
                env_sk = os.environ.copy()
                env_sk["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
                env_sk["PATH"] = os.path.dirname(seg_py) + ":" + env_sk.get("PATH", "")
                print(f"    [SPECT/CT TP{tp}] Running Skellytour --subseg...")
                subprocess.run([skelly_bin, "-i", ct_f, "-o", skelly_dir, "-m", "low", "--subseg", "--fast", "--overwrite"], env=env_sk, check=True)
                out_s = sorted(
                    glob.glob(os.path.join(skelly_dir, "*.nii*")),
                    key=lambda p: (0 if "subseg" in os.path.basename(p).lower() else 1, p),
                )
                if out_s:
                    shutil.copyfile(out_s[0], skelly_nii)

    _ensure_spect_scene_hierarchy(case_dir, ct_files)

    # Ensure baseline lymph_node_rules GPU DAG + CADS 556/558 exist
    ln_raw_stage = os.path.join(case_dir, "ln_raw_stage")
    os.makedirs(ln_raw_stage, exist_ok=True)
    ct_link = os.path.join(ln_raw_stage, "Fixed_CT_Volume.nii.gz")
    seg_link = os.path.join(ln_raw_stage, "segmentations")
    if not os.path.lexists(ct_link):
        os.symlink(base_ct, ct_link)
    if not os.path.lexists(seg_link):
        os.symlink(base_anat_dir, seg_link)
    run_ln_gpu_dag(ln_raw_stage, os.path.join(case_dir, "lymph_nodes"), gpu_id=gpu_id, force=args.force_ln)
    cads_res = run_cads_inference_for_ct(base_ct, os.path.join(case_dir, "cads"), gpu_id=gpu_id, force=args.force_seg)

    # Run Julia preprocess_dataset.jl --skip-diffusivity (.tfm GPU resampling + BONE_SUBSEG)
    preproc_jl = os.path.join(SCRIPT_DIR, "preprocess_dataset.jl")
    env_jl = os.environ.copy()
    env_jl["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env_jl["JULIA_NUM_THREADS"] = "1"
    env_jl["LN_RULES_DIR"] = LN_RULES_DIR
    env_jl["LN_SEG_PYTHON"] = seg_py
    subprocess.run(
        ["julia", f"--project={REPO_ROOT}", preproc_jl, case_dir, args.out_h5, "--skip-diffusivity"],
        env=env_jl,
        check=True,
    )

    h5_path = os.path.join(case_dir, args.out_h5)
    ct_img = sitk.ReadImage(base_ct)
    ct_shape = sitk.GetArrayFromImage(ct_img).shape
    max_anat, anat_labels, bone_ids, bone_atlas, _, excl_mask = layer_and_sanitize_ct_anatomy(ct_shape, ln_raw_stage)
    cads_556 = None
    cads_558 = None
    if cads_res.get("task_556") and os.path.isfile(cads_res["task_556"]):
        cads_556 = sitk.GetArrayFromImage(sitk.Resample(sitk.ReadImage(cads_res["task_556"]), ct_img, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt16))
    if cads_res.get("task_558") and os.path.isfile(cads_res["task_558"]):
        cads_558 = sitk.GetArrayFromImage(sitk.Resample(sitk.ReadImage(cads_res["task_558"]), ct_img, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt16))
    if cads_556 is not None or cads_558 is not None:
        max_anat, anat_labels = merge_cads_structures(max_anat, cads_556, cads_558, labels_dict=anat_labels, flip_y_cads=False)
        for k_s, k_name in anat_labels.items():
            if "lacrimal" in k_name:
                excl_mask[max_anat == int(k_s)] = 1

    flip_y = lambda a: np.flip(a, axis=1)
    max_anat_f = flip_y(max_anat)
    bone_atlas_f = flip_y(np.isin(max_anat, [int(k) for k, v in anat_labels.items() if any(b in v for b in ("bone", "femur", "hip", "sacrum", "vertebra", "rib", "sternum", "ilium", "ischium", "skull", "mandible"))]).astype(np.float32))

    # Upgrade max_anatomy + compute PyTorch neural edge/diffusivity fields across every TP with P99 SPECT scaling
    with h5py.File(h5_path, "r+") as f:
        for grp_k, dset_k, arr_d in (
            ("ATLAS", "max_anatomy", max_anat_f),
            ("ATLAS", "bone_atlas", bone_atlas_f),
            ("BASELINE", "max_anatomy.nii.gz", max_anat_f),
        ):
            if dset_k in f[grp_k]:
                del f[grp_k][dset_k]
            f[grp_k].create_dataset(dset_k, data=arr_d, compression="gzip", compression_opts=4, shuffle=True)
        for mk in ("max_anatomy_labels.json", "bone_label_ids"):
            if mk in f["_meta_"]:
                del f["_meta_"][mk]
        f["_meta_"].create_dataset("max_anatomy_labels.json", data=json.dumps(anat_labels))
        f["_meta_"].create_dataset("bone_label_ids", data=np.array(bone_ids, dtype=np.int32))

        groups = ["BASELINE"] + sorted([k for k in f.keys() if k.startswith("TFM_")])
        for grp_name in groups:
            g = f[grp_name]
            ct_k = next((k for k in g.keys() if "CT" in k and k.endswith(".nii.gz")), None)
            func_k = next((k for k in g.keys() if any(t in k for t in ("SUV", "SPECT", "NM", "PET")) and "Lesion" not in k and k.endswith(".nii.gz")), None)
            if not ct_k or not func_k:
                continue
            ct_arr = np.flip(g[ct_k][:].astype(np.float32), axis=1)
            func_arr = np.flip(g[func_k][:].astype(np.float32), axis=1)
            pos = func_arr[func_arr > 0]
            p99 = float(np.percentile(pos, 99.0)) if len(pos) > 0 else 1.0
            func_scaled = func_arr * (15.0 / max(p99, 1e-6))

            _, edge_ct, edge_pet, diff_comb, diff_ct, diff_pet = compute_neural_edges(
                ct_arr, func_scaled, excl_mask, device=f"cuda:{gpu_id}"
            )
            ref_ds = g[ct_k]
            for dname, arr in (
                ("diffusivity", flip_y(diff_comb)),
                ("edge_ct", flip_y(edge_ct)),
                ("diffusivity_ct", flip_y(diff_ct)),
                ("edge_pet", flip_y(edge_pet)),
                ("diffusivity_pet", flip_y(diff_pet)),
            ):
                if dname in g:
                    del g[dname]
                ds = g.create_dataset(dname, data=arr, compression="gzip", compression_opts=4, shuffle=True)
                for a_k in ("spacing", "origin", "direction"):
                    if a_k in ref_ds.attrs:
                        ds.attrs[a_k] = ref_ds.attrs[a_k]

    _verify_h5_invariants(h5_path)
    print(f"✅ [DONE] SPECT/CT HDF5 written and verified: {h5_path}")


def main():
    ap = argparse.ArgumentParser(description="End-to-end preprocessing from base images and lesion segmentations only")
    ap.add_argument("--case-dir", required=True, help="Target patient case directory (creates raw/, cads/, lymph_nodes/, preprocessed_volumes.h5)")
    ap.add_argument("--mode", choices=["bimodal", "petct", "spectct"], default="bimodal", help="Imaging workflow mode")
    ap.add_argument("--case-id", help="Patient identifier (defaults to basename of --case-dir)")
    ap.add_argument("--ct", help="Path to raw baseline CT (.nii.gz)")
    ap.add_argument("--pet", help="Path to raw AC SUV PET (.nii.gz)")
    ap.add_argument("--pet-dicom-dir", help="Path to AC PET DICOM folder if SUV NIfTI is not yet calibrated")
    ap.add_argument("--ct-lesions", help="Path to CT lesion segmentation (.seg.nrrd or .nii.gz)")
    ap.add_argument("--mri-dir", help="Optional directory of raw MRI series NIfTIs")
    ap.add_argument("--out-h5", default="preprocessed_volumes.h5", help="Output HDF5 filename inside --case-dir")
    ap.add_argument("--gpu", type=int, default=1, help="CUDA GPU index (default: 1)")
    ap.add_argument("--fast-ts", action="store_true", help="Pass --fast to compatible TotalSegmentator CT tasks")
    ap.add_argument("--models", nargs="+", help="Override lymph_node_rules CT model list")
    ap.add_argument("--force-seg", action="store_true", help="Force recomputation of CT/CADS/Dataset501 segmentations")
    ap.add_argument("--force-ln", action="store_true", help="Force recomputation of lymph_node_rules GPU DagVm")
    ap.add_argument("--run-uot-tracking", action="store_true",
                    help="Optional: after HDF5 creation, run registration-aware Unbalanced Optimal Transport lesion tracking "
                         "(writes _meta_/uot_lesion_tracking.json; see docs/lesion_tracking_ubalanced_OT.md)")
    ap.add_argument("--uot-write-matches", action="store_true",
                    help="With --run-uot-tracking: also rewrite _meta_/matches.json from UOT lineage "
                         "(previous matches are backed up to _meta_/matches_pre_uot_backup.json)")
    args = ap.parse_args()

    if args.mode == "spectct":
        process_spectct(args)
    else:
        process_petct_or_bimodal(args)

    if args.run_uot_tracking:
        _run_optional_uot_tracking(args)


def _run_optional_uot_tracking(args):
    """Opt-in UOT lesion tracking on the freshly written HDF5. Never fails the preprocessing run."""
    h5_path = os.path.join(args.case_dir, args.out_h5)
    try:
        if SCRIPT_DIR not in sys.path:
            sys.path.insert(0, SCRIPT_DIR)
        import uot_lesion_tracking as uot

        import torch
        dev = f"cuda:{args.gpu}" if torch.cuda.is_available() and torch.cuda.device_count() > args.gpu else "auto"
        cfg = uot.UOTTrackingConfig(device=dev)
        print(f"=== [UOT] Registration-aware UOT lesion tracking on {h5_path} ===")
        uot.track_hdf5_case(h5_path, config=cfg, write_matches=args.uot_write_matches, verbose=True)
        print("✅ [UOT] Wrote _meta_/uot_lesion_tracking.json" + (" and _meta_/matches.json" if args.uot_write_matches else ""))
    except Exception as e:  # tracking is optional; keep the verified HDF5 intact
        print(f"⚠️  [UOT] Lesion tracking skipped: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
