#!/usr/bin/env python3
"""
Repair max_anatomy in preprocessed_volumes.h5 for all Prostata bimodal cases.
Uses the FIXED layer_and_sanitize_ct_anatomy() from batch_process_cohort_dual_gpu.py
which properly handles old LN station skipping and dead label purging.

This can be run AFTER the anatomy + LN rules pipeline completes, to rebuild
the max_anatomy dataset in each case's preprocessed_volumes.h5.

HDF5 structure:
  BASELINE/max_anatomy.nii.gz  — CT whole-body anatomy
  ATLAS/max_anatomy            — copy of CT atlas
  TFM_*/max_anatomy.nii.gz    — MRI 8-zone prostate anatomy (NOT touched here)
  _meta_/max_anatomy_labels.json — label dict

Usage:
    python3 repair_max_anatomy_all.py [--cases Pat3,Pat6] [--dry-run]
"""

import os
import sys
import json
import time
import glob
import shutil
import numpy as np
import h5py
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cads_anatomy_wiring import (
    merge_cads_structures, load_resampled_cads_arrays, is_lymph_label_name,
    is_excluded_non_organ_mask, is_lung_label_name, iter_authoritative_lymph_node_masks,
    pick_best_organ,
)
from apply_edge_slices_and_semantic_filter import organ_matches_mentioned

MEDEYE_DIR = "/workspaces/MedEye3d.jl"
if not os.path.isdir(MEDEYE_DIR):
    MEDEYE_DIR = "/mnt/big/project_ssd/project_ssd/MedEye3d.jl"
CASES_DIR = os.path.join(MEDEYE_DIR, "data/cases/Prostata_bimodal")
CACHE_ROOT = os.path.expanduser("~/.medeye3d/xnat_cache")


_NVSEG_EXACT_ALIASES = {
    "nvseg_left_kidney": "kidney_left",
    "nvseg_right_kidney": "kidney_right",
    "nvseg_left_kidney_cyst": "kidney_cyst_left",
    "nvseg_right_kidney_cyst": "kidney_cyst_right",
    "nvseg_left_atrial_appendage": "atrial_appendage_left",
    "nvseg_right_atrial_appendage": "atrial_appendage_right",
    "nvseg_left_lung_upper_lobe": "lung_upper_lobe_left",
    "nvseg_left_lung_lower_lobe": "lung_lower_lobe_left",
    "nvseg_right_lung_upper_lobe": "lung_upper_lobe_right",
    "nvseg_right_lung_middle_lobe": "lung_middle_lobe_right",
    "nvseg_right_lung_lower_lobe": "lung_lower_lobe_right",
}

_EXCLUDED_RAW_AUX = frozenset({
    "bridge", "crown", "implant", "coracobrachial",
    "lung_airways", "lung_arteries", "lung_veins",
    "ts_iliac_artery_left", "ts_iliac_artery_right",
    "ts_iliac_vena_left", "ts_iliac_vena_right",
    "nv_iliac_artery_left", "nv_iliac_artery_right",
    "nv_iliac_vena_left", "nv_iliac_vena_right",
})

_COARSE_PARENT_NAMES = frozenset({
    "liver", "heart", "brain", "colon", "pharynx",
    "teeth_upper", "teeth_lower", "upper_jawbone", "lower_jawbone",
    "ventricle", "aorta", "portal_vein_and_splenic_vein",
    "iliac_artery_left", "iliac_artery_right",
    "iliac_vena_left", "iliac_vena_right",
    "eye_left", "eye_right", "lung_left", "lung_right",
})

_FINE_SUBORGAN_ORDER = {
    # Liver segments painted before hepatic/portal vessels & tumor
    "liver_segment_1": 10, "liver_segment_2": 10, "liver_segment_3": 10, "liver_segment_4": 10,
    "liver_segment_5": 10, "liver_segment_6": 10, "liver_segment_7": 10, "liver_segment_8": 10,
    "liver_vessels": 11, "portal_vein": 12, "splenic_vein": 12, "liver_tumor": 13,
    # Heart chambers & myocardium, then outflow/valves
    "heart_atrium_left": 20, "heart_atrium_right": 20, "heart_myocardium": 20,
    "heart_ventricle_left": 20, "heart_ventricle_right": 20, "atrial_appendage_left": 21,
    "left_ventricular_outflow_tract": 22, "left_coronary_cusp": 23,
    "right_coronary_cusp": 23, "non_coronary_cusp": 23,
    "pulmonary_artery": 24, "pulmonary_vein": 24,
    # Brain lobes/structures, then fine ventricular parts
    "cerebellum": 30, "brainstem": 30, "frontal_lobe": 30, "parietal_lobe": 30,
    "occipital_lobe": 30, "temporal_lobe": 30, "insular_cortex": 31,
    "internal_capsule": 31, "caudate_nucleus": 31, "lentiform_nucleus": 31,
    "thalamus": 31, "central_sulcus": 31, "septum_pellucidum": 31,
    "subarachnoid_space": 32, "venous_sinuses": 32,
    "third_ventricle": 33, "fourth_ventricle": 33,
    "ventricle_body_left": 33, "ventricle_body_right": 33,
    "ventricle_frontal_horn_left": 33, "ventricle_frontal_horn_right": 33,
    "ventricle_occipital_horn_left": 33, "ventricle_occipital_horn_right": 33,
    "ventricle_temporal_horn_left": 33, "ventricle_temporal_horn_right": 33,
    "ventricle_trigone_left": 33, "ventricle_trigone_right": 33,
    # GI / GU / Eye / Pharynx / Vascular / Effusions
    "rectum": 40, "kidney_cyst_left": 41, "kidney_cyst_right": 41,
    "nvseg_left_kidney_cyst": 40, "nvseg_right_kidney_cyst": 40,
    "eye_lens_left": 42, "eye_lens_right": 42,
    "nasopharynx": 43, "oropharynx": 43, "hypopharynx": 43,
    "aorta_ascending": 44, "aorta_descending": 44,
    "iliac_artery_common_left": 45, "iliac_artery_common_right": 45,
    "iliac_artery_external_left": 45, "iliac_artery_external_right": 45,
    "iliac_vena_common_left": 45, "iliac_vena_common_right": 45,
    "iliac_vena_external_left": 45, "iliac_vena_external_right": 45,
    "celiac_trunk": 45, "superior_mesenteric_artery": 45,
    "brachiocephalic_trunk": 45, "brachiocephalic_vein_left": 45, "brachiocephalic_vein_right": 45,
    "common_carotid_artery_left": 45, "common_carotid_artery_right": 45,
    "internal_carotid_artery_left": 45, "internal_carotid_artery_right": 45,
    "internal_jugular_vein_left": 45, "internal_jugular_vein_right": 45,
    "subclavian_artery_left": 45, "subclavian_artery_right": 45,
    "renal_arteries": 45, "renal_vein_left": 45, "renal_vein_right": 45,
    "inferior_vena_cava": 45, "superior_vena_cava": 45,
    "pleural_effusion": 46, "pericardial_effusion": 46,
}

_MUSCLE_KEYWORDS = (
    "muscle", "gluteus_", "autochthon", "iliopsoas", "iliacus_", "psoas_major",
    "pectoralis_", "subscapularis", "supraspinatus", "infraspinatus",
    "latissimus_dorsi", "rectus_abdominis", "external_oblique", "internal_oblique",
    "erector_spinae", "trapezius", "deltoid", "sartorius", "quadriceps",
    "scalene_", "platysma", "masseter", "temporalis", "pterygoid",
    "coracobrachial", "serratus_anterior", "teres_major", "triceps_brachii",
    "quadratus_lumborum", "sternocleidomastoid", "pharyngeal_constrictor",
    "prevertebral", "longus_colli", "digastric", "thigh_medial", "thigh_posterior",
    "levator_scapulae", "sterno_thyroid", "thyrohyoid", "transversospinalis",
    "obturator_externus", "obturator_internus", "piriformis", "tongue",
)

_BONE_KEYWORDS = (
    "bone", "femur", "hip_", "sacrum", "vertebra", "rib_", "sternum",
    "ilium", "ischium", "pubis", "clavic", "humerus", "scapula",
    "skull", "mandible", "jawbone", "patella", "tibia", "fibula",
    "ulna", "radius", "carpal", "metacarpal", "tarsal", "phalanges",
    "hyoid", "zygomatic", "costal", "intervertebral_discs",
)


def _is_muscle_name(name: str) -> bool:
    ln = name.lower()
    return any(k in ln for k in _MUSCLE_KEYWORDS)


def _is_bone_name(name: str) -> bool:
    ln = name.lower()
    if _is_muscle_name(ln):
        return False
    if any(v in ln for v in ("artery", "vein", "vena", "canal", "sinus")):
        return False
    return any(b in ln for b in _BONE_KEYWORDS) or ("_fdi" in ln)


def _canonical_for_nvseg(name: str) -> str:
    ln = name.lower()
    if ln in _NVSEG_EXACT_ALIASES:
        return _NVSEG_EXACT_ALIASES[ln]
    if not ln.startswith("nvseg_"):
        return ln
    rest = ln[len("nvseg_"):]
    if rest.startswith("left_"):
        return rest[len("left_"):] + "_left"
    if rest.startswith("right_"):
        return rest[len("right_"):] + "_right"
    return rest


def _structure_layer_key(name: str) -> tuple:
    """Strict coarse -> regular -> fine sub-organ -> bone/teeth/pulp -> muscle sort key."""
    ln = name.lower()
    if ln in _FINE_SUBORGAN_ORDER:
        return (2, _FINE_SUBORGAN_ORDER[ln], ln)
    if _is_muscle_name(ln):
        return (4, 0, ln)
    if "_pulp_fdi" in ln or ln.endswith(("_alveolar_canal", "lingual_canal")) or "_incisive_canal_" in ln:
        return (3, 3, ln)
    if "_fdi" in ln or ln == "mandible":
        return (3, 2, ln)
    if _is_bone_name(ln):
        tier_sub = 0 if ln.startswith("nvseg_") else 1
        return (3, tier_sub, ln)
    if ln in _COARSE_PARENT_NAMES or ln.startswith("nvseg_"):
        return (0, 0 if ln.startswith("nvseg_") else 1, ln)
    return (1, 0, ln)


def _is_lymph_station_name(name):
    """Check if a mask name represents a lymph node station (mirrors Julia is_lymph_node_structure)."""
    ln = name.lower()
    if ln in ("thoracic_aorta", "thoracic_duct"):
        return False
    return is_lymph_label_name(ln)


def _load_nonempty_segmentation_masks(ct_shape, raw_dir, has_fresh_ln):
    """Load non-empty boolean anatomy masks preferring granular raw/segmentations/*.nii.gz."""
    import concurrent.futures
    import SimpleITK as sitk

    masks_by_name = {}
    seg_dir = os.path.join(raw_dir, "segmentations")
    nii_jobs = []
    if os.path.isdir(seg_dir):
        for fn in sorted(os.listdir(seg_dir)):
            if not fn.endswith(".nii.gz"):
                continue
            clean = fn[:-7].lower()
            if clean in _EXCLUDED_RAW_AUX or is_excluded_non_organ_mask(clean):
                continue
            if has_fresh_ln and _is_lymph_station_name(clean):
                continue
            nii_jobs.append((clean, os.path.join(seg_dir, fn)))

    if nii_jobs:
        def _read_one(job):
            clean, fp = job
            try:
                arr = sitk.GetArrayFromImage(sitk.ReadImage(fp))
                if arr.shape != ct_shape:
                    return clean, None
                m = arr > 0
                if not m.any():
                    return clean, None
                return clean, m
            except Exception:
                return clean, None

        workers = min(8, max(1, len(nii_jobs)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for clean, m in ex.map(_read_one, nii_jobs):
                if m is not None:
                    masks_by_name[clean] = m

    # Fallback: fill any missing masks (or full source when raw/segmentations is absent) from packed_anatomical_tensor.h5
    anat_h5 = os.path.join(raw_dir, "packed_anatomical_tensor.h5")
    reg_path = os.path.join(raw_dir, "packed_anatomical_tensor_registry.json")
    if os.path.isfile(anat_h5):
        reg = None
        if os.path.isfile(reg_path):
            with open(reg_path, "r") as rf:
                reg = json.load(rf)
        with h5py.File(anat_h5, "r") as af:
            if reg is None and "registry" in af:
                raw_reg = af["registry"][()]
                s_reg = raw_reg.decode() if isinstance(raw_reg, bytes) else (bytes(raw_reg).decode() if hasattr(raw_reg, "tobytes") else str(raw_reg))
                reg = json.loads(s_reg)
            if reg is not None:
                masks_dict = reg.get("masks", reg)
                need_load = []
                for name, meta in masks_dict.items():
                    if not isinstance(meta, dict):
                        continue
                    clean = name.lower()
                    if clean in masks_by_name or clean in _EXCLUDED_RAW_AUX or is_excluded_non_organ_mask(clean):
                        continue
                    if has_fresh_ln and _is_lymph_station_name(clean):
                        continue
                    # Do not pull nvseg_<X> from packed tensor if canonical <X> was already loaded from raw/segmentations
                    if clean.startswith("nvseg_") and _canonical_for_nvseg(clean) in masks_by_name:
                        continue
                    need_load.append((clean, meta))
                if need_load:
                    pt = af["packed_tensor"][:]
                    for clean, meta in need_load:
                        ch = meta.get("channel", 1) - 1
                        mid = meta.get("id", 1)
                        if 0 <= ch < pt.shape[0]:
                            mask = (pt[ch] == mid)
                            if mask.shape == ct_shape and mask.any():
                                masks_by_name[clean] = mask

    return masks_by_name


def layer_and_sanitize_ct_anatomy(ct_shape, raw_dir):
    """Build maximally granular max_anatomy (coarse -> fine -> LN -> lungs, no coarse clobber)."""
    max_anatomy = np.zeros(ct_shape, dtype=np.uint16)
    labels_dict = {}
    bone_ids = []
    lbl_idx = 1
    exclusion_mask = np.zeros(ct_shape, dtype=np.uint8)

    def _next_lbl_idx():
        nonlocal lbl_idx
        while 531 <= lbl_idx <= 539:
            lbl_idx += 1
        cur = lbl_idx
        lbl_idx += 1
        return cur

    case_dir = os.path.dirname(os.path.abspath(raw_dir))
    ln_dir_exists = os.path.isdir(os.path.join(case_dir, "lymph_nodes")) or os.path.isdir(os.path.join(raw_dir, "lymph_nodes"))
    ln_h5 = os.path.join(raw_dir, "final_results_gpu.h5")
    has_fresh_ln = ln_dir_exists or os.path.isfile(ln_h5)

    masks_by_name = _load_nonempty_segmentation_masks(ct_shape, raw_dir, has_fresh_ln)
    live_names = set(masks_by_name.keys())

    # Dynamic coarse-parent suppression when non-empty finer sub-segments exist
    banned = set()
    if any(n.startswith("liver_segment_") for n in live_names):
        banned.update({"liver", "nvseg_liver"})
    has_lung_lobes = any(
        n in live_names for n in (
            "lung_upper_lobe_left", "lung_lower_lobe_left",
            "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right",
        )
    )
    if has_lung_lobes:
        banned.update({"lung_left", "lung_right"})
    if any(n.startswith(("vertebrae_c", "vertebrae_t", "vertebrae_l", "vertebrae_s")) for n in live_names):
        banned.add("vertebrae_body")
    if any(n.startswith(("rib_left_", "rib_right_")) for n in live_names):
        banned.add("ribs_combined")
    for n in live_names:
        if n.startswith("nvseg_"):
            canon = _canonical_for_nvseg(n)
            if canon in live_names or (n == "nvseg_brain" and "brain" in live_names):
                banned.add(n)
        if f"{n}_left" in live_names and f"{n}_right" in live_names:
            banned.add(n)

    deferred_lungs = []
    regular_names = []
    for clean in live_names:
        if clean in banned:
            continue
        if is_lung_label_name(clean):
            deferred_lungs.append(clean)
        else:
            regular_names.append(clean)

    regular_names.sort(key=_structure_layer_key)
    for clean in regular_names:
        mask = masks_by_name[clean]
        cid = _next_lbl_idx()
        max_anatomy[mask] = cid
        labels_dict[str(cid)] = clean
        if _is_bone_name(clean):
            bone_ids.append(cid)
        if any(u in clean for u in ("bladder", "kidney", "lacrimal", "parotid", "submandibular")):
            exclusion_mask[mask] = 1

    fresh_ln_count = 0
    ln_sources = set()
    if has_fresh_ln:
        for clean, m_ln, src_tag in iter_authoritative_lymph_node_masks(ct_shape, raw_dir):
            cid = _next_lbl_idx()
            max_anatomy[m_ln] = cid
            labels_dict[str(cid)] = clean
            fresh_ln_count += 1
            ln_sources.add(src_tag.split("/")[0])
        print(f"    Integrated {fresh_ln_count} authoritative LN stations (source={sorted(ln_sources)})")

    # Layer 2: Lung lobes ONLY — the only anatomy allowed to override lymph node areas
    for clean in sorted(deferred_lungs):
        cid = _next_lbl_idx()
        max_anatomy[masks_by_name[clean]] = cid
        labels_dict[str(cid)] = clean

    # Purge dead labels (coarse parents completely overwritten by fine children)
    live_ids = set(np.unique(max_anatomy))
    dead_keys = [k for k in labels_dict if int(k) not in live_ids]
    for k in dead_keys:
        del labels_dict[k]
    dead_id_set = {int(k) for k in dead_keys}
    bone_ids = [bid for bid in bone_ids if bid not in dead_id_set]
    if dead_keys:
        print(f"    Purged {len(dead_keys)} overwritten/dead label IDs")

    bone_atlas = np.isin(max_anatomy, bone_ids).astype(np.float32)
    skellytour = bone_atlas.copy()
    return max_anatomy, labels_dict, bone_ids, bone_atlas, skellytour, exclusion_mask


def repair_case(case_name, dry_run=False, sync_cache=True):
    """Repair max_anatomy in a single case's preprocessed_volumes.h5."""
    case_dir = os.path.join(CASES_DIR, case_name)
    h5_path = os.path.join(case_dir, "preprocessed_volumes.h5")
    raw_dir = os.path.join(case_dir, "raw")
    
    if not os.path.isfile(h5_path):
        return "NO_H5"
    
    anat_h5 = os.path.join(raw_dir, "packed_anatomical_tensor.h5")
    seg_dir = os.path.join(raw_dir, "segmentations")
    if not os.path.isfile(anat_h5) and not os.path.isdir(seg_dir):
        return "NO_ANAT"
    
    # Get CT shape from the HDF5 BASELINE group
    try:
        with h5py.File(h5_path, "r") as f:
            if "BASELINE" not in f:
                return "NO_BASELINE"
            bl = f["BASELINE"]
            # Get shape from CT volume or max_anatomy
            if "Fixed_CT_Volume_0.nii.gz" in bl:
                ct_shape = bl["Fixed_CT_Volume_0.nii.gz"].shape
            elif "max_anatomy.nii.gz" in bl:
                ct_shape = bl["max_anatomy.nii.gz"].shape
            elif "max_anatomy" in bl:
                ct_shape = bl["max_anatomy"].shape
            else:
                return "NO_CT_DATASET"
    except Exception as e:
        return f"ERROR_READ: {e}"
    
    if dry_run:
        has_ln = os.path.isfile(os.path.join(raw_dir, "final_results_gpu.h5"))
        return f"DRY_RUN (shape={ct_shape}, has_ln={has_ln})"
    
    print(f"  [{case_name}] Rebuilding max_anatomy (shape={ct_shape})...")
    
    # Run the fixed layer_and_sanitize_ct_anatomy
    max_anatomy, labels_dict, bone_ids, bone_atlas, skellytour, exclusion_mask = \
        layer_and_sanitize_ct_anatomy(ct_shape, raw_dir)

    # Always preserve/merge CADS Task 556 & 558 structures (seminal_vesicle, lacrimal glands, etc.)
    cads_556_arr, cads_558_arr = load_resampled_cads_arrays(case_dir)
    if cads_556_arr is not None or cads_558_arr is not None:
        max_anatomy, labels_dict = merge_cads_structures(
            max_anatomy,
            cads_556_arr=cads_556_arr,
            cads_558_arr=cads_558_arr,
            labels_dict=labels_dict,
            flip_y_cads=False
        )
        for lid_s, lname in labels_dict.items():
            if "lacrimal" in str(lname).lower():
                exclusion_mask[max_anatomy == int(lid_s)] = 1
    
    n_labels = len(labels_dict)
    n_lymph = sum(1 for v in labels_dict.values() if _is_lymph_station_name(v))
    lymph_voxels = 0
    for lid, name in labels_dict.items():
        if _is_lymph_station_name(name):
            lymph_voxels += int(np.sum(max_anatomy == int(lid)))
    
    # Y-flip to match preflipped HDF5
    max_anatomy_f = np.flip(max_anatomy, axis=1).copy()
    bone_atlas_f = np.flip(bone_atlas, axis=1).copy()
    skellytour_f = np.flip(skellytour, axis=1).copy()
    
    # Write to HDF5
    try:
        with h5py.File(h5_path, "a") as f:
            # Update BASELINE/max_anatomy.nii.gz
            bl = f["BASELINE"]
            for key in ["max_anatomy.nii.gz", "max_anatomy"]:
                if key in bl:
                    # Preserve spatial attrs
                    old_ds = bl[key]
                    sp_attrs = {}
                    for attr in ["spacing", "origin", "direction"]:
                        if attr in old_ds.attrs:
                            sp_attrs[attr] = old_ds.attrs[attr]
                    del bl[key]
                    ds = bl.create_dataset(key, data=max_anatomy_f, compression="gzip", compression_opts=4, shuffle=True)
                    for attr, val in sp_attrs.items():
                        ds.attrs[attr] = val
                    break
            else:
                # Create if didn't exist
                bl.create_dataset("max_anatomy.nii.gz", data=max_anatomy_f, compression="gzip", compression_opts=4, shuffle=True)
            
            # Update ATLAS/max_anatomy
            if "ATLAS" in f:
                atl = f["ATLAS"]
                for key in ["max_anatomy", "max_anatomy.nii.gz"]:
                    if key in atl:
                        sp_attrs = {}
                        for attr in ["spacing", "origin", "direction"]:
                            if attr in atl[key].attrs:
                                sp_attrs[attr] = atl[key].attrs[attr]
                        del atl[key]
                        ds = atl.create_dataset(key, data=max_anatomy_f, compression="gzip", compression_opts=4, shuffle=True)
                        for attr, val in sp_attrs.items():
                            ds.attrs[attr] = val
                        break
                # Update bone_atlas
                if "bone_atlas" in atl:
                    sp_attrs = {}
                    for attr in ["spacing", "origin", "direction"]:
                        if attr in atl["bone_atlas"].attrs:
                            sp_attrs[attr] = atl["bone_atlas"].attrs[attr]
                    del atl["bone_atlas"]
                    ds = atl.create_dataset("bone_atlas", data=bone_atlas_f, compression="gzip", compression_opts=4, shuffle=True)
                    for attr, val in sp_attrs.items():
                        ds.attrs[attr] = val
                # Update skellytour
                if "skellytour" in atl:
                    sp_attrs = {}
                    for attr in ["spacing", "origin", "direction"]:
                        if attr in atl["skellytour"].attrs:
                            sp_attrs[attr] = atl["skellytour"].attrs[attr]
                    del atl["skellytour"]
                    ds = atl.create_dataset("skellytour", data=skellytour_f, compression="gzip", compression_opts=4, shuffle=True)
                    for attr, val in sp_attrs.items():
                        ds.attrs[attr] = val
            
            # Update BASELINE/skellytour.nii.gz
            if "skellytour.nii.gz" in bl:
                sp_attrs = {}
                for attr in ["spacing", "origin", "direction"]:
                    if attr in bl["skellytour.nii.gz"].attrs:
                        sp_attrs[attr] = bl["skellytour.nii.gz"].attrs[attr]
                del bl["skellytour.nii.gz"]
                ds = bl.create_dataset("skellytour.nii.gz", data=skellytour_f, compression="gzip", compression_opts=4, shuffle=True)
                for attr, val in sp_attrs.items():
                    ds.attrs[attr] = val
            
            # Update _meta_/max_anatomy_labels.json
            if "_meta_" in f:
                meta = f["_meta_"]
                if "max_anatomy_labels.json" in meta:
                    del meta["max_anatomy_labels.json"]
                meta.create_dataset("max_anatomy_labels.json", data=json.dumps(labels_dict))
                
                # Update bone_label_ids
                if "bone_label_ids" in meta:
                    del meta["bone_label_ids"]
                meta.create_dataset("bone_label_ids", data=np.array(bone_ids, dtype=np.int32))
    except Exception as e:
        return f"WRITE_ERROR: {e}"

    # Sync local xnat_cache copies atomically when requested (after optional organ_mapping sync in main)
    if sync_cache:
        sync_xnat_cache_for_case(case_name)

    return f"OK (labels={n_labels}, lymph_stations={n_lymph}, lymph_voxels={lymph_voxels:,})"


def _fallback_organ_from_seg_name(sname: str) -> str:
    sn_l = (sname or "").lower()
    if "prostate" in sn_l or "seminal" in sn_l:
        return "Prostate"
    if "lacrimal" in sn_l:
        return "lacrimal_gland"
    if any(bk in sn_l for bk in ("hip", "femur", "vertebra", "rib")):
        return "Bone"
    if "lung" in sn_l:
        return "Lung"
    if "liver" in sn_l:
        return "Liver"
    return "Unknown"


def sync_organ_mapping_and_semantic_filter_h5(h5_path: str, dry_run: bool = False) -> dict:
    """Reconcile `_meta_/organ_mapping["0"]` and `_meta_/semantic_filter.json["allowed_lesion_ids_by_tp"]["0"]`
    against the current `ATLAS/max_anatomy` and `BASELINE/PET_Lesions_0.nii.gz`.
    """
    with h5py.File(h5_path, "r") as f:
        if "ATLAS/max_anatomy" not in f or "BASELINE/PET_Lesions_0.nii.gz" not in f or "_meta_/max_anatomy_labels.json" not in f:
            return {"status": "SKIP_MISSING", "om_changed": False, "sf_changed": False}
        ma = f["ATLAS/max_anatomy"][:]
        les0 = f["BASELINE/PET_Lesions_0.nii.gz"][:]
        raw_al = f["_meta_/max_anatomy_labels.json"][()]
        lbls = json.loads(raw_al.decode() if isinstance(raw_al, bytes) else raw_al)
        raw_sn = f["_meta_/segment_names.json"][()] if "_meta_/segment_names.json" in f else "{}"
        sn = json.loads(raw_sn.decode() if isinstance(raw_sn, bytes) else raw_sn)
        raw_om = f["_meta_/organ_mapping"][()] if "_meta_/organ_mapping" in f else "{}"
        om = json.loads(raw_om.decode() if isinstance(raw_om, bytes) else raw_om)
        sf = None
        if "_meta_/semantic_filter.json" in f:
            raw_sf = f["_meta_/semantic_filter.json"][()]
            sf = json.loads(raw_sf.decode() if isinstance(raw_sf, bytes) else raw_sf)

    sn0 = sn.get("0", {}) if isinstance(sn.get("0"), dict) else {}
    old_om0 = om.get("0", {}) if isinstance(om.get("0"), dict) else {}
    new_om0 = {}
    for lid in sorted(int(x) for x in np.unique(les0) if int(x) > 0):
        vals = ma[les0 == lid]
        vals = vals[vals > 0]
        counts = {}
        if len(vals) > 0:
            u, c = np.unique(vals, return_counts=True)
            counts = {int(uv): int(uc) for uv, uc in zip(u, c)}
        best = pick_best_organ(counts, lbls)
        if best == "Unknown":
            best = _fallback_organ_from_seg_name(sn0.get(str(lid), ""))
        new_om0[str(lid)] = best

    om_changed = (new_om0 != old_om0)
    sf_changed = False
    if sf is not None:
        mentioned = sf.get("mentioned_max_anatomy", [])
        allow_map = sf.get("allowed_lesion_ids_by_tp", {})
        old_allow0 = sorted(int(x) for x in allow_map.get("0", [])) if isinstance(allow_map.get("0", []), list) else []
        if mentioned:
            new_allow0 = sorted(int(lid_s) for lid_s, org in new_om0.items() if organ_matches_mentioned(str(org), mentioned))
        else:
            new_allow0 = []
        if new_allow0 != old_allow0:
            sf_changed = True
            allow_map["0"] = new_allow0
            sf["allowed_lesion_ids_by_tp"] = allow_map

    if not dry_run and (om_changed or sf_changed):
        with h5py.File(h5_path, "r+") as f:
            mg = f["_meta_"]
            if om_changed:
                om["0"] = new_om0
                if "organ_mapping" in mg:
                    del mg["organ_mapping"]
                mg.create_dataset("organ_mapping", data=json.dumps(om))
            if sf_changed and sf is not None:
                if "semantic_filter.json" in mg:
                    del mg["semantic_filter.json"]
                mg.create_dataset("semantic_filter.json", data=json.dumps(sf, ensure_ascii=False))

    return {"status": "OK", "om_changed": om_changed, "sf_changed": sf_changed}


def sync_xnat_cache_for_case(case_name: str, subj_label: str = "", proj_id: str = "Prostata_bimodal_PIPELINE") -> list:
    """Atomically seed/update local xnat_cache copies from `preprocessed_volumes.h5` and clear `.xnat_meta.json`."""
    h5_path = os.path.join(CASES_DIR, case_name, "preprocessed_volumes.h5")
    if not os.path.isfile(h5_path):
        return []
    targets = set()
    if subj_label:
        targets.add(os.path.join(CACHE_ROOT, proj_id, subj_label, f"{subj_label}_preprocessed.h5"))
    if os.path.isdir(CACHE_ROOT):
        for cand in glob.glob(os.path.join(CACHE_ROOT, "**", f"*__{case_name}_preprocessed*.h5"), recursive=True):
            if os.path.isfile(cand):
                targets.add(cand)
    updated = []
    src_stat = os.stat(h5_path)
    for dst in sorted(targets):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        needs_copy = not os.path.isfile(dst)
        if not needs_copy:
            dst_stat = os.stat(dst)
            if dst_stat.st_size != src_stat.st_size or int(dst_stat.st_mtime) < int(src_stat.st_mtime):
                needs_copy = True
            else:
                try:
                    with open(dst, "rb") as bf:
                        hdr = bf.read(16)
                    if len(hdr) >= 12 and hdr[:8] == b"\x89HDF\r\n\x1a\n" and hdr[8] in (2, 3) and hdr[11] != 0:
                        needs_copy = True
                except Exception:
                    needs_copy = True
        if needs_copy:
            tmp_dst = f"{dst}.sync.{os.getpid()}.tmp"
            try:
                shutil.copy2(h5_path, tmp_dst)
                os.replace(tmp_dst, dst)
                updated.append(dst)
            finally:
                if os.path.isfile(tmp_dst):
                    os.remove(tmp_dst)
        meta_p = dst + ".xnat_meta.json"
        if os.path.isfile(meta_p):
            try:
                os.remove(meta_p)
            except Exception:
                pass
    return updated


def _upload_case_to_xnat(cn, h5_p, proj_id, sinfo, skip_synced, xnat_mgr=None):
    import tempfile
    from batch_process_cohort_dual_gpu import XnatManager
    xm = xnat_mgr or XnatManager()
    subj_id = sinfo.get("subj_id", "")
    subj_label = sinfo.get("subj_label", "")
    if not (subj_id and subj_label and os.path.isfile(h5_p)):
        return "SKIP", False
    loc_sz = os.path.getsize(h5_p)
    if skip_synced:
        rf = (xm.get_json(f"/data/projects/{proj_id}/subjects/{subj_id}/resources/MEDEYE3D/files?format=json") or {}).get("ResultSet", {}).get("Result", [])
        rem_sz = next((int(x.get("Size", -1)) for x in rf if x.get("Name") == f"{subj_label}_preprocessed.h5"), -1)
        if rem_sz == loc_sz:
            st_r = xm.request("GET", f"/data/projects/{proj_id}/subjects/{subj_id}/resources/ANNOTATIONS/files/status.json", timeout=15)
            if st_r and st_r.status_code == 200:
                try:
                    sj = st_r.json()
                    with h5py.File(h5_p, "r") as hf:
                        ms = json.loads(hf["_meta_/modification_status.json"][()]) if "_meta_/modification_status.json" in hf else {}
                    if bool(sj.get("manually_modified", False)) == bool(ms.get("manually_modified", False)) and str(sj.get("modified_by", "")) == str(ms.get("modified_by", "")):
                        print(f"  [SKIP-SYNCED] {cn}: already matches XNAT ({loc_sz} bytes)", flush=True)
                        return "OK (skip-synced)", False
                except Exception:
                    pass
    xm.request("PUT", f"/data/projects/{proj_id}/subjects/{subj_id}/resources/MEDEYE3D")
    h5_uri = f"/data/projects/{proj_id}/subjects/{subj_id}/resources/MEDEYE3D/files/{subj_label}_preprocessed.h5?overwrite=true"
    if not xm.upload_file_streaming(h5_uri, h5_p):
        return "FAIL_XNAT_UPLOAD", False
    try:
        with h5py.File(h5_p, "r") as hf:
            ms = json.loads(hf["_meta_/modification_status.json"][()]) if "_meta_/modification_status.json" in hf else {}
        is_mod = bool(ms.get("manually_modified", False))
        mod_by = str(ms.get("modified_by", ""))
        last_m = str(ms.get("last_modified", ""))
        st_payload = {
            "project_id": proj_id,
            "subject_id": subj_label,
            "status": "PROCESSED" if is_mod else "PREPROCESSED",
            "manually_modified": is_mod,
            "modified_by": mod_by if is_mod else "",
            "assigned_user": mod_by if is_mod else "",
            "last_modified": last_m,
            "summary": {"manually_modified": is_mod, "modified_by": mod_by if is_mod else ""},
        }
        xm.request("PUT", f"/data/projects/{proj_id}/subjects/{subj_id}/resources/ANNOTATIONS")
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump(st_payload, tf, indent=2)
            tmp_st = tf.name
        try:
            st_uri = f"/data/projects/{proj_id}/subjects/{subj_id}/resources/ANNOTATIONS/files/status.json?overwrite=true"
            xm.upload_file_streaming(st_uri, tmp_st)
        finally:
            if os.path.isfile(tmp_st):
                os.remove(tmp_st)
    except Exception:
        pass
    return "OK (uploaded)", True


def _run_local_case_step(task_args):
    cn, dry_run, organ_mapping_only, sync_organ_mapping, sync_cache, slbl, proj_id = task_args
    h5_p = os.path.join(CASES_DIR, cn, "preprocessed_volumes.h5")
    if organ_mapping_only:
        res_om = sync_organ_mapping_and_semantic_filter_h5(h5_p, dry_run=dry_run)
        result = f"OK (om_changed={res_om['om_changed']}, sf_changed={res_om['sf_changed']})" if res_om["status"] == "OK" else res_om["status"]
    else:
        result = repair_case(cn, dry_run=dry_run, sync_cache=not sync_cache)
        if result.startswith("OK") and sync_organ_mapping and not dry_run:
            res_om = sync_organ_mapping_and_semantic_filter_h5(h5_p, dry_run=False)
            result += f" [om={res_om['om_changed']}, sf={res_om['sf_changed']}]"
    if sync_cache and not dry_run and result.startswith("OK"):
        sync_xnat_cache_for_case(cn, subj_label=slbl, proj_id=proj_id)
    return cn, result


def main():
    parser = argparse.ArgumentParser(description="Repair max_anatomy in all preprocessed_volumes.h5")
    parser.add_argument("--cases", type=str, help="Comma-separated list of cases")
    parser.add_argument("--exclude-cases", type=str, default="", help="Comma-separated list of cases to exclude (e.g. live open Pat51)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--sync-organ-mapping", action="store_true", help="Reconcile _meta_/organ_mapping and _meta_/semantic_filter.json against ATLAS/max_anatomy")
    parser.add_argument("--organ-mapping-only", action="store_true", help="Skip max_anatomy rebuild and only reconcile _meta_/organ_mapping and _meta_/semantic_filter.json")
    parser.add_argument("--sync-cache", action="store_true", help="Atomically sync ~/.medeye3d/xnat_cache copies from local preprocessed_volumes.h5")
    parser.add_argument("--upload-xnat", action="store_true", help="Upload repaired HDF5s to XNAT MEDEYE3D resource")
    parser.add_argument("--upload-only", action="store_true", help="Skip local rebuild and only upload existing preprocessed_volumes.h5 to XNAT")
    parser.add_argument("--skip-synced", action="store_true", help="With --upload-only/--upload-xnat, skip cases whose remote XNAT HDF5 size and status.json already match")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes for local HDF5 rebuild/sync")
    parser.add_argument("--upload-workers", type=int, default=1, help="Parallel threads for XNAT streaming uploads")
    args = parser.parse_args()
    
    if args.cases:
        case_names = [c.strip() for c in args.cases.split(",") if c.strip()]
    else:
        case_names = sorted([
            d for d in os.listdir(CASES_DIR)
            if d.startswith("Pat") and os.path.isdir(os.path.join(CASES_DIR, d))
            and "_PETCT_" not in d and "_student" not in d
            and os.path.isfile(os.path.join(CASES_DIR, d, "preprocessed_volumes.h5"))
        ], key=lambda x: (0 if x == "Pat23" else 1, int(''.join(filter(str.isdigit, x)) or 0), x))
    if args.exclude_cases:
        excl = {c.strip() for c in args.exclude_cases.split(",") if c.strip()}
        case_names = [c for c in case_names if c not in excl]
    
    xnat_mgr = None
    xnat_subjs = {}
    proj_id = "Prostata_bimodal_PIPELINE"
    if args.sync_cache or args.upload_xnat or args.upload_only:
        from batch_process_cohort_dual_gpu import CENSUS_PATH
        with open(CENSUS_PATH, "r") as cf:
            xnat_subjs = json.load(cf)
    if (args.upload_xnat or args.upload_only) and not args.dry_run:
        from batch_process_cohort_dual_gpu import XnatManager
        xnat_mgr = XnatManager()
        print(f"XNAT upload enabled ({len(xnat_subjs)} subjects indexed from census)")

    print(f"Processing {len(case_names)} cases...")
    print("=" * 80)
    
    ok = 0
    fail = 0
    skip = 0
    uploaded = 0
    t0 = time.time()

    if args.upload_only and args.upload_workers > 1 and not args.dry_run and xnat_mgr is not None:
        import concurrent.futures
        # Ensure Pat23 runs first if included, then parallel pool for the remaining cases
        upload_cands = [cn for cn in case_names if cn in xnat_subjs and os.path.isfile(os.path.join(CASES_DIR, cn, "preprocessed_volumes.h5"))]
        def _up_one(cn):
            h5_p = os.path.join(CASES_DIR, cn, "preprocessed_volumes.h5")
            res_u, did_up = _upload_case_to_xnat(cn, h5_p, proj_id, xnat_subjs[cn], args.skip_synced, xnat_mgr=xnat_mgr)
            return cn, res_u, did_up
        if upload_cands and upload_cands[0] == "Pat23" and len(upload_cands) > 1:
            cn, res_u, did_up = _up_one(upload_cands[0])
            ok += res_u.startswith("OK"); fail += res_u.startswith("FAIL"); uploaded += int(did_up)
            print(f"  {'✓' if res_u.startswith('OK') else '✗'} {cn}: {res_u}", flush=True)
            upload_cands = upload_cands[1:]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.upload_workers) as ex:
            for cn, res_u, did_up in ex.map(_up_one, upload_cands):
                if res_u.startswith("OK"):
                    ok += 1
                elif res_u == "SKIP":
                    skip += 1
                else:
                    fail += 1
                uploaded += int(did_up)
                print(f"  {'✓' if res_u.startswith('OK') else ('⊘' if res_u=='SKIP' else '✗')} {cn}: {res_u}", flush=True)
        elapsed = time.time() - t0
        print("=" * 80)
        print(f"OK: {ok}  SKIP: {skip}  FAIL: {fail}  UPLOADED: {uploaded}  ({elapsed:.1f}s)")
        return

    if args.workers > 1 and not args.upload_xnat and not args.upload_only:
        import concurrent.futures
        job_list = [
            (cn, args.dry_run, args.organ_mapping_only, args.sync_organ_mapping, args.sync_cache, xnat_subjs.get(cn, {}).get("subj_label", ""), proj_id)
            for cn in case_names
        ]
        # Keep Pat23 strictly first when present before parallel batch
        if job_list and job_list[0][0] == "Pat23" and len(job_list) > 1:
            cn, result = _run_local_case_step(job_list[0])
            status = "OK" if result.startswith("OK") else ("SKIP" if result in ("NO_H5", "NO_ANAT", "NO_BASELINE", "NO_CT_DATASET", "SKIP_MISSING") else "FAIL")
            ok += status == "OK"; skip += status == "SKIP"; fail += status == "FAIL"
            icon = "✓" if status == "OK" else ("⊘" if status == "SKIP" else "✗")
            print(f"  {icon} {cn}: {result}", flush=True)
            job_list = job_list[1:]
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for cn, result in ex.map(_run_local_case_step, job_list):
                status = "OK" if result.startswith("OK") else ("SKIP" if result in ("NO_H5", "NO_ANAT", "NO_BASELINE", "NO_CT_DATASET", "SKIP_MISSING") else "FAIL")
                if status == "OK":
                    ok += 1
                elif status == "SKIP":
                    skip += 1
                else:
                    fail += 1
                icon = "✓" if status == "OK" else ("⊘" if status == "SKIP" else "✗")
                print(f"  {icon} {cn}: {result}", flush=True)
        elapsed = time.time() - t0
        print("=" * 80)
        print(f"OK: {ok}  SKIP: {skip}  FAIL: {fail}  UPLOADED: {uploaded}  ({elapsed:.1f}s)")
        return

    for cn in case_names:
        h5_p = os.path.join(CASES_DIR, cn, "preprocessed_volumes.h5")
        if args.upload_only:
            result = "OK (upload-only)" if os.path.isfile(h5_p) else "NO_H5"
            if result.startswith("OK") and (args.sync_organ_mapping or args.organ_mapping_only) and not args.dry_run:
                res_om = sync_organ_mapping_and_semantic_filter_h5(h5_p, dry_run=False)
                result += f" [om={res_om['om_changed']}, sf={res_om['sf_changed']}]"
        elif args.organ_mapping_only:
            res_om = sync_organ_mapping_and_semantic_filter_h5(h5_p, dry_run=args.dry_run)
            result = f"OK (om_changed={res_om['om_changed']}, sf_changed={res_om['sf_changed']})" if res_om["status"] == "OK" else res_om["status"]
        else:
            result = repair_case(cn, dry_run=args.dry_run, sync_cache=not args.sync_cache)
            if result.startswith("OK") and args.sync_organ_mapping and not args.dry_run:
                res_om = sync_organ_mapping_and_semantic_filter_h5(h5_p, dry_run=False)
                result += f" [om={res_om['om_changed']}, sf={res_om['sf_changed']}]"
        if args.sync_cache and not args.dry_run and result.startswith("OK"):
            slbl = xnat_subjs.get(cn, {}).get("subj_label", "")
            sync_xnat_cache_for_case(cn, subj_label=slbl, proj_id=proj_id)
        status = "OK" if result.startswith("OK") else ("SKIP" if result in ("NO_H5", "NO_ANAT", "NO_BASELINE", "NO_CT_DATASET", "SKIP_MISSING") else "FAIL")
        if status == "OK":
            ok += 1
            if xnat_mgr is not None and cn in xnat_subjs:
                sinfo = xnat_subjs[cn]
                subj_id = sinfo.get("subj_id", "")
                subj_label = sinfo.get("subj_label", "")
                h5_p = os.path.join(CASES_DIR, cn, "preprocessed_volumes.h5")
                if subj_id and subj_label:
                    loc_sz = os.path.getsize(h5_p)
                    already_synced = False
                    if args.skip_synced:
                        rf = (xnat_mgr.get_json(f"/data/projects/{proj_id}/subjects/{subj_id}/resources/MEDEYE3D/files?format=json") or {}).get("ResultSet", {}).get("Result", [])
                        rem_sz = next((int(x.get("Size", -1)) for x in rf if x.get("Name") == f"{subj_label}_preprocessed.h5"), -1)
                        if rem_sz == loc_sz:
                            st_r = xnat_mgr.request("GET", f"/data/projects/{proj_id}/subjects/{subj_id}/resources/ANNOTATIONS/files/status.json", timeout=15)
                            if st_r and st_r.status_code == 200:
                                try:
                                    sj = st_r.json()
                                    if sj.get("manually_modified") is False and sj.get("modified_by", "") == "":
                                        already_synced = True
                                except Exception:
                                    pass
                    if already_synced:
                        print(f"  [SKIP-SYNCED] {cn}: already matches XNAT ({loc_sz} bytes)", flush=True)
                    else:
                        xnat_mgr.request("PUT", f"/data/projects/{proj_id}/subjects/{subj_id}/resources/MEDEYE3D")
                        h5_uri = f"/data/projects/{proj_id}/subjects/{subj_id}/resources/MEDEYE3D/files/{subj_label}_preprocessed.h5?overwrite=true"
                        if not xnat_mgr.upload_file_streaming(h5_uri, h5_p):
                            result = "FAIL_XNAT_UPLOAD"
                            status = "FAIL"
                            ok -= 1
                            fail += 1
                        else:
                            uploaded += 1
                if subj_id and subj_label and status == "OK" and not already_synced:
                    # Sync XNAT ANNOTATIONS/status.json from HDF5 _meta_/modification_status.json
                    try:
                        import tempfile
                        with h5py.File(h5_p, "r") as hf:
                            ms = json.loads(hf["_meta_/modification_status.json"][()]) if "_meta_/modification_status.json" in hf else {}
                        is_mod = bool(ms.get("manually_modified", False))
                        mod_by = str(ms.get("modified_by", ""))
                        last_m = str(ms.get("last_modified", ""))
                        st_payload = {
                            "project_id": proj_id,
                            "subject_id": subj_label,
                            "status": "PROCESSED" if is_mod else "PREPROCESSED",
                            "manually_modified": is_mod,
                            "modified_by": mod_by if is_mod else "",
                            "assigned_user": mod_by if is_mod else "",
                            "last_modified": last_m,
                            "summary": {"manually_modified": is_mod, "modified_by": mod_by if is_mod else ""},
                        }
                        xnat_mgr.request("PUT", f"/data/projects/{proj_id}/subjects/{subj_id}/resources/ANNOTATIONS")
                        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
                            json.dump(st_payload, tf, indent=2)
                            tmp_st = tf.name
                        try:
                            st_uri = f"/data/projects/{proj_id}/subjects/{subj_id}/resources/ANNOTATIONS/files/status.json?overwrite=true"
                            xnat_mgr.upload_file_streaming(st_uri, tmp_st)
                        finally:
                            if os.path.isfile(tmp_st):
                                os.remove(tmp_st)
                    except Exception:
                        pass
        elif status == "SKIP":
            skip += 1
        else:
            fail += 1
        
        icon = "✓" if status == "OK" else ("⊘" if status == "SKIP" else "✗")
        print(f"  {icon} {cn}: {result}", flush=True)
    
    elapsed = time.time() - t0
    print("=" * 80)
    print(f"OK: {ok}  SKIP: {skip}  FAIL: {fail}  UPLOADED: {uploaded}  ({elapsed:.1f}s)")


if __name__ == "__main__":
    main()
