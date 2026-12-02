#!/usr/bin/env python3
"""
Registration-Aware Unbalanced Optimal Transport (UOT) and Sliding-Laplacian
Lesion Tracking — Stage 1 Python Reference Baseline for MedEye3d.jl.

Implements the complete 7-step mathematical pipeline from
`docs/lesion_tracking_ubalanced_OT.md`:
  1. HDF5 Study & Geometry Loader (`load_hdf5_studies`, `extract_lesion_instances`)
     preserving `(Z, Y, X)` NumPy voxel order with explicit physical millimeter
     spacing `(dz, dy, dx) = (sp[2], sp[1], sp[0])`, `scene_hierarchy.json`
     modality/dataset resolution, MRI 8-zone vs CT/SPECT `max_anatomy` organ
     mapping, and physiological uptake organ exclusion.
  2. Dense 3D Displacement Estimation (`compute_mind_ssc`, `estimate_displacement_field`)
     via multiscale GPU/CPU PyTorch MIND-SSC stationary velocity fields (`torch_svf`,
     integrated by 6-step scaling-and-squaring for inverse-consistent diffeomorphic
     `u_fwd_mm`, `u_inv_mm`), `SimpleITK` Demons fallback (`sitk`), external field
     loader (`external`), or zero displacement (`none`).
  3. Physical-Coordinate Kinematics & Pace et al. Sliding-Aware Anisotropic
     Laplacian (`compute_kinematics_and_sliding_trust`) computing `J(x)`,
     `|log J_tilde(x)|`, isotropic `Delta u`, lung/liver EDT boundary distance
     `d(x)` (or 3D structure-tensor eigenvector fallback), `P(x)`, `L_slide(u)`,
     and bounded trust `tau_slide(x)`.
  4. Ground Cost Builders:
     - Formulation 4A (`build_cost_matrix_4a`): Warped centroid + mask containment
       residual weighted by bidirectional `tau_slide` and ZNCC/SUV or MIND/Dice
       appearance similarity.
     - Formulation 4B (`build_cost_matrix_4b`): Registration-weighted anisotropic
       conductivity `K(x)` + tangential shear barrier `b_pq` sparse 6-connected
       graph Laplacian `L_K`, solved via backward-Euler Varadhan heat kernel.
     - Hybrid (`build_cost_matrix_hybrid`) & FUGW (`solve_fugw_plan`).
  5. Asymmetric Marginal Calibration & Log-Domain Stabilized Generalized Sinkhorn
     (`calibrate_asymmetric_marginals`, `solve_uot_sinkhorn_log`).
  6. Relative Row/Col + Mass-Floor Lineage Graph Pruning (`prune_transport_plan_to_lineage`)
     into `CONT`, `DIS`, `APP`, `SPLIT`, `MERGE`, multi-TP & cross-modality chaining,
     `_meta_/uot_lesion_tracking.json` export, and opt-in `--write-matches` export
     compatible with `MedEye3d.LesionAssociation`.
  7. Worked 2D Diaphragm Excursion Phantom (`run_diaphragm_phantom_verification`).
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import h5py
import nibabel as nib
import numpy as np
import scipy.ndimage as ndi
import scipy.sparse as sp_sparse
import scipy.sparse.linalg as sp_linalg
from scipy.special import logsumexp
import SimpleITK as sitk
import torch
import torch.nn.functional as F


MRI_MODALITIES = {"T2", "ADC", "DWI", "T1", "DCE", "MRI", "FLAIR"}
FUNCTIONAL_MODALITIES = {"PET", "SPECT", "NM"}
STRUCTURAL_MODALITIES = {"CT", "T2", "ADC", "DWI", "T1", "DCE", "MRI", "FLAIR"}


# =============================================================================
# Configuration & Core Data Structures
# =============================================================================

@dataclass
class UOTTrackingConfig:
    """Hyperparameters and execution switches for UOT lesion tracking."""

    instance_level: str = "component"  # "component" (26-CC per segment_int) | "label"
    mass_mode: str = "surface"  # "surface" ((vol_cm3)**(2/3)) | "cm3" (vol_cm3)
    prefer_expert: bool = False
    filter_physiological: bool = True
    physio_overlap_threshold: float = 0.15
    min_voxels: int = 1

    # Registration backend
    reg_backend: str = "auto"  # "auto" | "torch_svf" | "sitk" | "external" | "none"
    disp_field_path: Optional[str] = None
    device: str = "auto"  # "auto" | "cuda" | "cuda:0" | "cpu"
    svf_coarse_mm: float = 4.5
    svf_fine_mm: float = 2.5
    svf_iters_coarse: int = 45
    svf_iters_fine: int = 30
    svf_lr: float = 0.35
    svf_reg_weight: float = 1.25
    svf_steps: int = 6

    # Sliding-Laplacian & kinematic trust (Steps 2-3)
    l_w_mm: float = 4.0
    beta_L: float = 2.0
    beta_J: float = 1.0
    eps_J: float = 1e-4

    # Ground cost formulation (Step 4)
    cost_mode: str = "hybrid"  # "4a" | "4b" | "hybrid" | "fugw"
    l_0_mm: float = 18.0
    w_R: float = 2.0
    w_S: float = 0.35
    eta: float = 2.0
    organ_mismatch_penalty: float = 2.5

    # Formulation 4B Varadhan anisotropic heat-kernel geodesics
    l_ref_mm: float = 6.0
    gamma_cond: float = 1.2
    sigma_shear_mm: float = 13.0
    varadhan_grid_mm: float = 4.5
    varadhan_pad_mm: float = 36.0
    varadhan_max_nodes: int = 75000
    hybrid_alpha_4b: float = 0.25

    # FUGW parameters
    alpha_fugw: float = 0.45
    fugw_outer_iters: int = 25

    # UOT Sinkhorn & asymmetric marginals (Step 5)
    rho_base: float = 2.5
    lam_override: Optional[float] = None
    mu_override: Optional[float] = None
    eps_sinkhorn: float = 0.1
    max_sinkhorn_iter: int = 500
    sinkhorn_tol: float = 1e-7

    # Lineage pruning (Step 6)
    tau_row: float = 0.25
    tau_col: float = 0.25
    tau_min: float = 0.04


@dataclass
class LesionInstance:
    """Discrete 2D/3D lesion segmentation instance."""

    instance_id: str
    study_idx: int
    tp: int
    modality: str
    lesion_node_name: str
    segment_int: int
    cc_idx: int
    display_name: str
    voxel_count: int
    volume_mm3: float
    radius_mm: float
    mass: float
    centroid_zyx_mm: Tuple[float, ...]
    centroid_vox_zyx: Tuple[float, ...]
    bbox_zyx: Tuple[int, ...]  # (z0, z1, y0, y1, x0, x1) exclusive upper bounds
    primary_organ: str = "unknown"
    organ_category: str = "unknown"
    suv_max: float = 0.0
    suv_mean: float = 0.0
    local_mask: Optional[np.ndarray] = field(default=None, repr=False)


@dataclass
class StudyVolumeData:
    """Loaded metadata, geometry, and lazy/in-memory arrays for one HDF5 study."""

    study_idx: int
    tp: int
    group_name: str
    family: str  # "PET_CT" | "SPECT_CT" | "MRI"
    modality: str  # "CT" | "PET" | "SPECT" | "T2" | "ADC" | "DWI" | "T1" | "DCE"
    structural_ds_name: Optional[str]
    functional_ds_name: Optional[str]
    lesion_ds_name: Optional[str]
    lesion_node_name: str
    anatomy_ds_name: Optional[str]
    shape_zyx: Tuple[int, int, int]
    spacing_zyx_mm: Tuple[float, float, float]
    origin_zyx_mm: Tuple[float, float, float]
    anatomy_labels: Dict[int, str] = field(default_factory=dict)
    segment_names: Dict[int, str] = field(default_factory=dict)
    excluded_physiological_lids: List[int] = field(default_factory=list)
    instances: List[LesionInstance] = field(default_factory=list)
    structural_vol: Optional[np.ndarray] = field(default=None, repr=False)
    functional_vol: Optional[np.ndarray] = field(default=None, repr=False)
    lesion_mask: Optional[np.ndarray] = field(default=None, repr=False)
    anatomy_mask: Optional[np.ndarray] = field(default=None, repr=False)


@dataclass
class DisplacementFieldData:
    """Dense forward and inverse displacement fields on a physical working grid."""

    u_fwd_mm: np.ndarray  # (D, Zc, [Yc,] Xc) in mm
    u_inv_mm: np.ndarray  # (D, Zc, [Yc,] Xc) in mm
    grid_spacing_mm: Tuple[float, ...]
    grid_origin_mm: Tuple[float, ...]
    backend_used: str
    elapsed_s: float = 0.0
    valid_overlap_fraction: float = 1.0


@dataclass
class KinematicsTrustData:
    """Physical differential invariants and Pace et al. sliding trust field."""

    jacobian_det: np.ndarray
    abs_log_jacobian: np.ndarray
    laplacian_iso_norm: np.ndarray
    laplacian_slide_norm: np.ndarray
    sliding_distance_mm: np.ndarray
    sliding_weight: np.ndarray
    tau_slide: np.ndarray
    grid_spacing_mm: Tuple[float, ...]
    grid_origin_mm: Tuple[float, ...]
    normal_source: str = "organ_mask"


@dataclass
class LineageEdge:
    """Pruned directed lesion evolution edge."""

    src_idx: int
    dst_idx: int
    src_instance_id: str
    dst_instance_id: str
    src_segment_int: int
    dst_segment_int: int
    event: str  # "CONT" | "SPLIT" | "MERGE"
    transported_mass: float
    cost: float
    tau_slide: float
    d_pull_mm: float
    d_varadhan_mm: Optional[float]
    similarity: float
    delta_vol_pct: float
    delta_suv_max_pct: Optional[float]


@dataclass
class PairTrackingResult:
    """Full tracking result between a source study and destination study."""

    pair_id: str
    pair_category: str  # "longitudinal" | "cross_modality_spect" | "cross_modality_mri" | "mri_companion_mirror"
    src_study_idx: int
    dst_study_idx: int
    src_tp: int
    dst_tp: int
    src_modality: str
    dst_modality: str
    src_lesion_node: str
    dst_lesion_node: str
    cost_mode_used: str
    reg_backend_used: str
    reg_elapsed_s: float
    lam: float
    mu: float
    rho_vol: float
    mean_jacobian: float
    folding_fraction: float
    mean_tau_slide: float
    cost_matrix: np.ndarray
    gamma_matrix: np.ndarray
    edges: List[LineageEdge]
    disappearing_ids: List[str]
    appearing_ids: List[str]
    src_events: Dict[str, str]
    dst_events: Dict[str, str]


# =============================================================================
# Step 1: HDF5 Schema Parsing, Organ Filtering & Instance Extraction
# =============================================================================

def _decode_h5_json(grp: h5py.Group, name: str) -> Optional[Any]:
    if name not in grp:
        return None
    raw = grp[name][()]
    if isinstance(raw, bytes):
        txt = raw.decode("utf-8", errors="replace")
    elif isinstance(raw, np.ndarray):
        if raw.ndim == 0:
            item = raw.item()
            txt = item.decode("utf-8", errors="replace") if isinstance(item, bytes) else str(item)
        else:
            txt = raw.tobytes().decode("utf-8", errors="replace")
    elif hasattr(raw, "tobytes"):
        txt = raw.tobytes().decode("utf-8", errors="replace")
    else:
        txt = str(raw)
    txt = txt.strip("\x00 \t\r\n")
    if not txt:
        return None
    return json.loads(txt)


def _write_h5_json(grp: h5py.Group, name: str, payload: Any, indent: Optional[int] = 2) -> None:
    json_str = json.dumps(payload, indent=indent, ensure_ascii=False)
    if name in grp:
        del grp[name]
    dt = h5py.string_dtype(encoding="utf-8")
    grp.create_dataset(name, data=json_str, dtype=dt)


def _extract_tp_suffix(name: str, default: int = 0) -> int:
    clean = re.sub(r"(\.nii\.gz|\.nii|\.tfm|_expert)+$", "", name)
    m = re.search(r"_(\d+)$", clean)
    if m:
        return int(m.group(1))
    return default


def _strip_lesion_node_name(ds_name: str) -> str:
    s = ds_name
    if s.endswith("_expert"):
        s = s[: -len("_expert")]
    if s.endswith(".nii.gz"):
        s = s[: -len(".nii.gz")]
    elif s.endswith(".nii"):
        s = s[: -len(".nii")]
    return s


def is_physiological_organ_name(name: str) -> bool:
    """
    Identify physiological radiotracer uptake / excretion structures
    (parotid, submandibular gland, lacrimal gland, urinary bladder)
    while explicitly preserving gallbladder, seminal vesicles, and
    neck lymph node stations (e.g. `Neck_Level_Ib_Submandibular_*`).
    """
    lname = name.strip().lower()
    if not lname or "_class_" in lname:
        return False
    # Never exclude lymph node stations or levels
    if "level_" in lname or "station" in lname or "lymph" in lname:
        return False
    if "parotid" in lname:
        return True
    if "submandibular_gland" in lname or ("mandibul" in lname and "gland" in lname):
        return True
    if "lacrimal" in lname:
        return True
    if "urinary_bladder" in lname or lname == "nvseg_bladder":
        return True
    if "bladder" in lname and "gall" not in lname and "seminal" not in lname:
        return True
    return False


def get_physiological_exclusion_ids(anatomy_labels: Dict[int, str], is_mri_prostate: bool = False) -> set:
    """Return integer label IDs corresponding to physiological uptake organs."""
    if is_mri_prostate:
        return set()
    return {int(k) for k, v in anatomy_labels.items() if is_physiological_organ_name(v)}


def is_lung_sliding_organ_name(name: str) -> bool:
    lname = name.strip().lower()
    if "lung" not in lname:
        return False
    for bad in ("trache", "bronch", "airway", "vessel", "station", "lymph", "hilum"):
        if bad in lname:
            return False
    return True


def is_liver_sliding_organ_name(name: str) -> bool:
    lname = name.strip().lower()
    if "liver" not in lname:
        return False
    for bad in ("vessel", "gall", "portal", "vein", "artery", "ligament", "station", "lymph"):
        if bad in lname:
            return False
    return True


def canonical_organ_category(organ_name: str) -> str:
    """Map fine-grained organ strings to broad compatible anatomical compartments."""
    lname = organ_name.strip().lower()
    if not lname or lname in ("unknown", "?", "background", "none"):
        return "unknown"
    prostate_terms = (
        "prostate",
        "peripheral_zone",
        "peripheral zone",
        "transition_zone",
        "transition zone",
        "central_zone",
        "central zone",
        "fibromuscular",
        "periurethral",
        "seminal_vesicle",
        "seminal vesicle",
    )
    if any(t in lname for t in prostate_terms):
        return "prostate"
    bone_terms = (
        "vertebra",
        "rib_",
        "nvseg_left_rib",
        "nvseg_right_rib",
        "sacrum",
        "hip_",
        "pelvis",
        "innominate",
        "femur",
        "humerus",
        "scapula",
        "clavicle",
        "sternum",
        "skull",
        "mandible",
        "disc",
        "bone",
    )
    if any(t in lname for t in bone_terms):
        return "bone"
    if is_lung_sliding_organ_name(lname):
        return "lung"
    if is_liver_sliding_organ_name(lname):
        return "liver"
    ln_terms = (
        "obturator",
        "iliac",
        "inguinal",
        "axillar",
        "pararectal",
        "mesenteric",
        "paraaortic",
        "jugular",
        "neck_level",
        "thoracic_station",
        "retroperitoneal",
        "mediastin",
    )
    if any(t in lname for t in ln_terms):
        return "lymph_vascular"
    return "soft_tissue"


def filter_physiological_lesions(
    mask: np.ndarray,
    anatomy_mask: Optional[np.ndarray],
    excl_ids: set,
    overlap_threshold: float = 0.15,
) -> Tuple[np.ndarray, List[int]]:
    """
    Non-destructively filter physiological uptake lesions (parotid, submandibular
    gland, lacrimal gland, urinary bladder) on an in-memory copy of `mask`,
    mirroring `OrganHeatLesionTracker.filter_exclusion_lesions!`.
    """
    out = mask.copy()
    if anatomy_mask is None or not excl_ids or out.shape != anatomy_mask.shape:
        return out, []

    excl_list = np.array(sorted(excl_ids), dtype=anatomy_mask.dtype)
    in_excl_full = np.isin(anatomy_mask, excl_list)
    if not np.any(in_excl_full):
        return out, []

    # Precompute total voxels per exclusion organ for small-gland engulfment check
    excl_vals, excl_cnts = np.unique(anatomy_mask[in_excl_full], return_counts=True)
    excl_totals = {int(v): int(c) for v, c in zip(excl_vals, excl_cnts)}

    removed_lids: List[int] = []
    unique_lids = [int(x) for x in np.unique(out) if x > 0]
    shape = out.shape

    for lid in unique_lids:
        l_mask = out == lid
        n_vox = int(np.count_nonzero(l_mask))
        if n_vox == 0:
            continue
        ov_mask = l_mask & in_excl_full
        n_excl = int(np.count_nonzero(ov_mask))

        coords = np.argwhere(l_mask)
        c_idx = np.round(coords.mean(axis=0)).astype(int)
        c_idx = np.clip(c_idx, 0, np.array(shape) - 1)
        centroid_in_excl = int(anatomy_mask[tuple(c_idx)]) in excl_ids

        frac = n_excl / float(n_vox)
        small_gland_engulfed = False
        if n_excl >= 5:
            ov_u, ov_c = np.unique(anatomy_mask[ov_mask], return_counts=True)
            for aid, ov_cnt in zip(ov_u, ov_c):
                tot = excl_totals.get(int(aid), 0)
                if 0 < tot < 500 and (int(ov_cnt) / float(tot)) >= 0.20:
                    small_gland_engulfed = True
                    break

        if centroid_in_excl or frac > overlap_threshold or small_gland_engulfed:
            out[l_mask] = 0
            removed_lids.append(lid)
        elif n_excl > 0:
            out[ov_mask] = 0

    return out, removed_lids


def compute_lesion_mass(volume_mm3: float, mass_mode: str = "surface") -> float:
    vol_cm3 = max(float(volume_mm3) / 1000.0, 1e-6)
    if mass_mode == "cm3":
        return float(vol_cm3)
    return float(vol_cm3 ** (2.0 / 3.0))


def extract_lesion_instances(
    mask: np.ndarray,
    spacing_zyx_mm: Sequence[float],
    origin_zyx_mm: Optional[Sequence[float]] = None,
    study_idx: int = 0,
    tp: int = 0,
    modality: str = "PET",
    lesion_node_name: str = "PET_Lesions_0",
    instance_level: str = "component",
    mass_mode: str = "surface",
    min_voxels: int = 1,
    functional_vol: Optional[np.ndarray] = None,
    anatomy_mask: Optional[np.ndarray] = None,
    anatomy_labels: Optional[Dict[int, str]] = None,
    segment_names: Optional[Dict[int, str]] = None,
    store_local_mask: bool = True,
) -> List[LesionInstance]:
    """
    Extract discrete `LesionInstance` objects from a 2D or 3D integer label mask.
    Supports `instance_level="component"` (26-connected in 3D / 8-connected in 2D
    per integer label) and `instance_level="label"`.
    """
    ndim = mask.ndim
    sp = np.asarray(spacing_zyx_mm, dtype=np.float64)
    orig = np.zeros(ndim, dtype=np.float64) if origin_zyx_mm is None else np.asarray(origin_zyx_mm, dtype=np.float64)
    vox_vol_mm3 = float(np.prod(sp))
    anatomy_labels = anatomy_labels or {}
    segment_names = segment_names or {}

    unique_lids = [int(x) for x in np.unique(mask) if x > 0]
    if not unique_lids:
        return []

    conn_struct = np.ones((3,) * ndim, dtype=np.int8)
    instances: List[LesionInstance] = []

    # Use scipy.ndimage.find_objects for fast O(N) bounding-box slicing
    max_lid = max(unique_lids)
    slices_by_lid = ndi.find_objects(mask, max_label=max_lid)

    for lid in unique_lids:
        sl = slices_by_lid[lid - 1]
        if sl is None:
            continue
        sub_mask = mask[sl] == lid
        if int(np.count_nonzero(sub_mask)) < min_voxels:
            continue

        if instance_level == "component":
            cc_arr, n_cc = ndi.label(sub_mask, structure=conn_struct)
            cc_slices = ndi.find_objects(cc_arr, max_label=n_cc)
            comp_specs = []
            for cc_i in range(1, n_cc + 1):
                c_sl = cc_slices[cc_i - 1]
                if c_sl is None:
                    continue
                comp_sub = cc_arr[c_sl] == cc_i
                nv = int(np.count_nonzero(comp_sub))
                if nv < min_voxels:
                    continue
                global_sl = tuple(
                    slice(sl[d].start + c_sl[d].start, sl[d].start + c_sl[d].stop)
                    for d in range(ndim)
                )
                comp_specs.append((nv, global_sl, comp_sub))
            # Sort components deterministically from largest to smallest
            comp_specs.sort(key=lambda t: (-t[0], tuple(s.start for s in t[1])))
        else:
            nv = int(np.count_nonzero(sub_mask))
            comp_specs = [(nv, sl, sub_mask)]

        base_disp = segment_names.get(lid, f"unknown_{lid}_{modality}_{tp}")

        for cc_zero_idx, (nv, g_sl, local_bin) in enumerate(comp_specs):
            cc_idx = cc_zero_idx + 1
            local_coords = np.argwhere(local_bin).astype(np.float64)
            offsets = np.array([g_sl[d].start for d in range(ndim)], dtype=np.float64)
            centroid_vox = offsets + local_coords.mean(axis=0)
            centroid_mm = orig + centroid_vox * sp

            vol_mm3 = float(nv) * vox_vol_mm3
            if ndim == 3:
                radius_mm = float(((3.0 * vol_mm3) / (4.0 * math.pi)) ** (1.0 / 3.0))
            else:
                radius_mm = float(math.sqrt(vol_mm3 / math.pi))
            mass = compute_lesion_mass(vol_mm3, mass_mode=mass_mode)

            primary_organ = "unknown"
            if anatomy_mask is not None and anatomy_mask.shape == mask.shape:
                anat_vals = anatomy_mask[g_sl][local_bin]
                nz_anat = anat_vals[anat_vals > 0]
                if nz_anat.size > 0:
                    u_a, c_a = np.unique(nz_anat, return_counts=True)
                    best_aid = int(u_a[int(np.argmax(c_a))])
                    primary_organ = anatomy_labels.get(best_aid, "unknown")

            organ_cat = canonical_organ_category(primary_organ)
            if organ_cat == "unknown" and base_disp:
                organ_cat = canonical_organ_category(base_disp)

            suv_max = 0.0
            suv_mean = 0.0
            if functional_vol is not None and functional_vol.shape == mask.shape:
                f_vals = functional_vol[g_sl][local_bin]
                if f_vals.size > 0:
                    suv_max = float(np.max(f_vals))
                    suv_mean = float(np.mean(f_vals))

            bbox_tuple: List[int] = []
            for d in range(ndim):
                bbox_tuple.extend([int(g_sl[d].start), int(g_sl[d].stop)])

            inst_id = (
                f"s{study_idx}_tp{tp}_{modality}_seg{lid}_cc{cc_idx}"
                if instance_level == "component"
                else f"s{study_idx}_tp{tp}_{modality}_seg{lid}"
            )
            disp = base_disp if len(comp_specs) == 1 else f"{base_disp} [CC{cc_idx}]"

            instances.append(
                LesionInstance(
                    instance_id=inst_id,
                    study_idx=study_idx,
                    tp=tp,
                    modality=modality,
                    lesion_node_name=lesion_node_name,
                    segment_int=lid,
                    cc_idx=cc_idx,
                    display_name=disp,
                    voxel_count=nv,
                    volume_mm3=vol_mm3,
                    radius_mm=radius_mm,
                    mass=mass,
                    centroid_zyx_mm=tuple(float(v) for v in centroid_mm),
                    centroid_vox_zyx=tuple(float(v) for v in centroid_vox),
                    bbox_zyx=tuple(bbox_tuple),
                    primary_organ=primary_organ,
                    organ_category=organ_cat,
                    suv_max=suv_max,
                    suv_mean=suv_mean,
                    local_mask=local_bin.copy() if store_local_mask else None,
                )
            )

    return instances


def _resolve_spacing_and_origin_zyx(
    grp: h5py.Group,
    primary_ds_names: Sequence[Optional[str]],
    fallback_grp: Optional[h5py.Group] = None,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """
    Resolve `(dz, dy, dx)` and `(oz, oy, ox)` in physical millimeters from HDF5
    `(sx, sy, sz)` / `(ox, oy, oz)` attributes with structural/group/BASELINE fallback.
    """
    sp_xyz: Optional[np.ndarray] = None
    orig_xyz: Optional[np.ndarray] = None

    candidates: List[Tuple[h5py.Group, Optional[str]]] = [(grp, dn) for dn in primary_ds_names if dn]
    for dn in sorted(grp.keys()):
        candidates.append((grp, dn))
    candidates.append((grp, None))
    if fallback_grp is not None:
        for dn in sorted(fallback_grp.keys()):
            candidates.append((fallback_grp, dn))
        candidates.append((fallback_grp, None))

    for g, dn in candidates:
        attrs = g[dn].attrs if (dn is not None and dn in g) else g.attrs
        if sp_xyz is None and "spacing" in attrs:
            arr = np.asarray(attrs["spacing"], dtype=np.float64).ravel()
            if arr.size >= 3 and np.all(arr[:3] > 0):
                sp_xyz = arr[:3]
        if orig_xyz is None and "origin" in attrs:
            arr = np.asarray(attrs["origin"], dtype=np.float64).ravel()
            if arr.size >= 3 and np.all(np.isfinite(arr[:3])):
                orig_xyz = arr[:3]
        if sp_xyz is not None and orig_xyz is not None:
            break

    if sp_xyz is None:
        sp_xyz = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    if orig_xyz is None:
        orig_xyz = np.array([0.0, 0.0, 0.0], dtype=np.float64)

    spacing_zyx = (float(sp_xyz[2]), float(sp_xyz[1]), float(sp_xyz[0]))
    origin_zyx = (float(orig_xyz[2]), float(orig_xyz[1]), float(orig_xyz[0]))
    return spacing_zyx, origin_zyx


def _resolve_dataset_name(
    grp: h5py.Group,
    candidates: Sequence[str],
    prefer_expert: bool = False,
) -> Optional[str]:
    keys = set(grp.keys())
    for base in candidates:
        if not base:
            continue
        variants = []
        if base.endswith(".nii.gz"):
            stem = base[: -len(".nii.gz")]
            variants = [base, stem]
        else:
            variants = [f"{base}.nii.gz", base]
        for v in variants:
            if prefer_expert and f"{v}_expert" in keys:
                return f"{v}_expert"
            if v in keys:
                return v
    return None


def load_hdf5_studies(
    h5_path: str,
    config: Optional[UOTTrackingConfig] = None,
    load_volumes: bool = True,
) -> List[StudyVolumeData]:
    """
    Parse `_meta_/scene_hierarchy.json`, organ label dictionaries, segment names,
    and study groups (`BASELINE` + `TFM_*`) from a MedEye3d `preprocessed_volumes.h5`.
    """
    cfg = config or UOTTrackingConfig()
    if not os.path.isfile(h5_path):
        raise FileNotFoundError(f"HDF5 file not found: {h5_path}")

    studies: List[StudyVolumeData] = []
    with h5py.File(h5_path, "r") as f:
        meta = f["_meta_"] if "_meta_" in f else None
        scene_hierarchy = _decode_h5_json(meta, "scene_hierarchy.json") if meta is not None else None
        max_anat_raw = (_decode_h5_json(meta, "max_anatomy_labels.json") if meta is not None else None) or {}
        prostate_anat_raw = (_decode_h5_json(meta, "prostate_anatomy_labels.json") if meta is not None else None) or {}
        seg_names_all = (_decode_h5_json(meta, "segment_names.json") if meta is not None else None) or {}

        max_anat_dict = {int(k): str(v) for k, v in max_anat_raw.items() if str(k).lstrip("-").isdigit()}
        prostate_anat_dict = {int(k): str(v) for k, v in prostate_anat_raw.items() if str(k).lstrip("-").isdigit()}

        # Build ordered study descriptors: BASELINE (study_idx=0) + scene_hierarchy TFM nodes
        raw_specs: List[Dict[str, Any]] = []
        baseline_children = []
        tfm_nodes = []
        if isinstance(scene_hierarchy, list):
            for node in scene_hierarchy:
                if not isinstance(node, dict):
                    continue
                if node.get("type") == "vtkMRMLLinearTransformNode":
                    tfm_nodes.append(node)
                else:
                    baseline_children.append(node)

        if "BASELINE" in f:
            raw_specs.append(
                {
                    "study_idx": 0,
                    "group_name": "BASELINE",
                    "tp": 0,
                    "node_modality": None,
                    "children": baseline_children,
                }
            )

        seen_groups = {"BASELINE"}
        for idx_offset, tnode in enumerate(tfm_nodes, start=1):
            tname = str(tnode.get("name", ""))
            g_cand1 = f"TFM_{tname}.tfm" if not tname.endswith(".tfm") else f"TFM_{tname}"
            g_cand2 = tname if tname in f else g_cand1
            gname = g_cand2 if g_cand2 in f else None
            if gname is None:
                continue
            seen_groups.add(gname)
            raw_specs.append(
                {
                    "study_idx": idx_offset,
                    "group_name": gname,
                    "tp": _extract_tp_suffix(tname, default=idx_offset),
                    "node_modality": tnode.get("modality"),
                    "children": tnode.get("children", []) or [],
                }
            )

        # Fallback: include any TFM_* groups present in HDF5 but absent from scene_hierarchy
        next_idx = (max((s["study_idx"] for s in raw_specs), default=-1)) + 1
        for k in sorted(f.keys()):
            if k.startswith("TFM_") and isinstance(f[k], h5py.Group) and k not in seen_groups:
                raw_specs.append(
                    {
                        "study_idx": next_idx,
                        "group_name": k,
                        "tp": _extract_tp_suffix(k, default=next_idx),
                        "node_modality": None,
                        "children": [],
                    }
                )
                next_idx += 1

        baseline_grp = f["BASELINE"] if "BASELINE" in f else None

        for spec in raw_specs:
            s_idx = int(spec["study_idx"])
            gname = str(spec["group_name"])
            tp = int(spec["tp"])
            grp = f[gname]
            ds_keys = sorted(grp.keys())
            children = spec["children"]

            # Inspect scene_hierarchy children for scalar volumes and lesion segmentations
            sh_lesion_candidates: List[str] = []
            sh_segments_list: List[str] = []
            sh_struct_candidates: List[str] = []
            sh_func_candidates: List[str] = []
            child_modalities: List[str] = []

            for ch in children:
                if not isinstance(ch, dict):
                    continue
                cname = str(ch.get("name", ""))
                ctype = str(ch.get("type", ""))
                cmod = str(ch.get("modality", "") or "").upper()
                if cmod:
                    child_modalities.append(cmod)
                if ctype == "vtkMRMLSegmentationNode":
                    clow = cname.lower()
                    if "lesion" in clow and "anatomy" not in clow and "skelly" not in clow:
                        sh_lesion_candidates.append(cname)
                        if isinstance(ch.get("segments"), list):
                            sh_segments_list = [str(x) for x in ch["segments"]]
                elif ctype == "vtkMRMLScalarVolumeNode":
                    if any(tag in cname for tag in ("Fixed_CT", "SPECT_CT")):
                        sh_struct_candidates.append(cname)
                    elif any(tag in cname for tag in ("SUV_PET", "SPECT_NM")):
                        sh_func_candidates.append(cname)

            # Determine family & modality
            node_mod = str(spec.get("node_modality") or "").upper()
            is_spect = ("SPECT" in gname.upper()) or any("SPECT" in k.upper() for k in ds_keys)
            if is_spect:
                family = "SPECT_CT"
                modality = "SPECT"
            elif node_mod in MRI_MODALITIES or (child_modalities and child_modalities[0] in MRI_MODALITIES):
                family = "MRI"
                modality = node_mod if node_mod in MRI_MODALITIES else child_modalities[0]
            else:
                family = "PET_CT"
                has_pet = any("SUV_PET" in k or "PET" in k for k in ds_keys) or ("PET" in child_modalities)
                modality = "PET" if has_pet else (node_mod or "CT")

            # Resolve structural, functional, lesion, and anatomy dataset names
            struct_cands = sh_struct_candidates + [
                f"SPECT_CT_Volume_{tp}.nii.gz",
                f"Fixed_CT_Volume_{tp}.nii.gz",
            ] + [k for k in ds_keys if k.startswith(("Fixed_CT_Volume_", "SPECT_CT_Volume_"))]
            structural_ds = _resolve_dataset_name(grp, struct_cands, prefer_expert=False)

            func_cands = sh_func_candidates + [
                f"SPECT_NM_Vendor_Volume_{tp}.nii.gz",
                f"SUV_PET_Image_{tp}.nii.gz",
            ] + [k for k in ds_keys if k.startswith(("SUV_PET_Image_", "SPECT_NM_"))]
            functional_ds = _resolve_dataset_name(grp, func_cands, prefer_expert=False)

            lesion_cands = sh_lesion_candidates + [
                f"SPECT_Lesions_{tp}.nii.gz" if is_spect else f"PET_Lesions_{tp}.nii.gz",
                f"PET_Lesions_{tp}.nii.gz",
                f"SPECT_Lesions_{tp}.nii.gz",
            ] + [k for k in ds_keys if "Lesions" in k and not k.endswith("_expert")]
            lesion_ds = _resolve_dataset_name(grp, lesion_cands, prefer_expert=cfg.prefer_expert)

            if sh_lesion_candidates:
                lesion_node = _strip_lesion_node_name(sh_lesion_candidates[0])
            elif lesion_ds:
                lesion_node = _strip_lesion_node_name(lesion_ds)
            else:
                lesion_node = f"SPECT_Lesions_{tp}" if is_spect else f"PET_Lesions_{tp}"

            anatomy_ds = _resolve_dataset_name(
                grp, ["max_anatomy.nii.gz", "max_anatomy"], prefer_expert=cfg.prefer_expert
            )

            spacing_zyx, origin_zyx = _resolve_spacing_and_origin_zyx(
                grp,
                [lesion_ds, structural_ds, functional_ds, anatomy_ds],
                fallback_grp=baseline_grp,
            )

            ref_ds = structural_ds or lesion_ds or functional_ds or anatomy_ds
            if ref_ds is None:
                continue
            shape_zyx = tuple(int(x) for x in grp[ref_ds].shape[:3])

            # Resolve organ label dictionary (NEVER apply CT max_anatomy_labels to 8-zone MRI!)
            anat_labels: Dict[int, str] = {}
            tp_lbl_name = f"anatomy_labels_tp_{s_idx}.json"
            tp_lbl_raw = _decode_h5_json(meta, tp_lbl_name) if meta is not None else None
            if family == "MRI":
                if prostate_anat_dict:
                    anat_labels = dict(prostate_anat_dict)
                elif isinstance(tp_lbl_raw, dict) and len(tp_lbl_raw) <= 16:
                    anat_labels = {int(k): str(v) for k, v in tp_lbl_raw.items() if str(k).lstrip("-").isdigit()}
            else:
                if isinstance(tp_lbl_raw, dict) and tp_lbl_raw:
                    anat_labels = {int(k): str(v) for k, v in tp_lbl_raw.items() if str(k).lstrip("-").isdigit()}
                elif max_anat_dict:
                    anat_labels = dict(max_anat_dict)

            # Resolve segment display names
            seg_map: Dict[int, str] = {}
            # Check both study_idx key and lesion_node suffix key in segment_names.json
            node_tp_key = str(_extract_tp_suffix(lesion_node, default=tp))
            for sk in (node_tp_key, str(s_idx), str(tp)):
                if sk in seg_names_all and isinstance(seg_names_all[sk], dict):
                    for k_lid, v_nm in seg_names_all[sk].items():
                        if str(k_lid).lstrip("-").isdigit():
                            seg_map[int(k_lid)] = str(v_nm)
                    if seg_map:
                        break
            if not seg_map and sh_segments_list:
                for idx1, s_nm in enumerate(sh_segments_list, start=1):
                    seg_map[idx1] = s_nm

            s_data = StudyVolumeData(
                study_idx=s_idx,
                tp=tp,
                group_name=gname,
                family=family,
                modality=modality,
                structural_ds_name=structural_ds,
                functional_ds_name=functional_ds,
                lesion_ds_name=lesion_ds,
                lesion_node_name=lesion_node,
                anatomy_ds_name=anatomy_ds,
                shape_zyx=shape_zyx,
                spacing_zyx_mm=spacing_zyx,
                origin_zyx_mm=origin_zyx,
                anatomy_labels=anat_labels,
                segment_names=seg_map,
            )

            if load_volumes:
                if structural_ds and structural_ds in grp:
                    s_data.structural_vol = np.asarray(grp[structural_ds][()], dtype=np.float32)
                if functional_ds and functional_ds in grp:
                    s_data.functional_vol = np.asarray(grp[functional_ds][()], dtype=np.float32)
                if anatomy_ds and anatomy_ds in grp:
                    s_data.anatomy_mask = np.asarray(grp[anatomy_ds][()])
                if lesion_ds and lesion_ds in grp:
                    raw_mask = np.asarray(grp[lesion_ds][()])
                    if cfg.filter_physiological and family != "MRI" and s_data.anatomy_mask is not None:
                        excl_ids = get_physiological_exclusion_ids(anat_labels, is_mri_prostate=False)
                        clean_mask, rem_lids = filter_physiological_lesions(
                            raw_mask,
                            s_data.anatomy_mask,
                            excl_ids,
                            overlap_threshold=cfg.physio_overlap_threshold,
                        )
                        s_data.excluded_physiological_lids = rem_lids
                    else:
                        clean_mask = raw_mask.copy()
                    s_data.lesion_mask = clean_mask
                    s_data.instances = extract_lesion_instances(
                        clean_mask,
                        spacing_zyx_mm=spacing_zyx,
                        origin_zyx_mm=origin_zyx,
                        study_idx=s_idx,
                        tp=tp,
                        modality=modality,
                        lesion_node_name=lesion_node,
                        instance_level=cfg.instance_level,
                        mass_mode=cfg.mass_mode,
                        min_voxels=cfg.min_voxels,
                        functional_vol=s_data.functional_vol if family != "MRI" else s_data.structural_vol,
                        anatomy_mask=s_data.anatomy_mask,
                        anatomy_labels=anat_labels,
                        segment_names=seg_map,
                        store_local_mask=True,
                    )

            studies.append(s_data)

    return studies


# =============================================================================
# Step 2: Dense 3D MIND-SSC & Inverse-Consistent SVF / SimpleITK Registration
# =============================================================================

def _resolve_torch_device(device_spec: str = "auto") -> torch.device:
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_spec.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_spec)


def _robust_normalize_3d(vol: np.ndarray, is_ct: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """
    Normalize 3D structural volume to `[0, 1]` and return a foreground validity mask
    so zero-padded truncated FOVs (e.g. pelvic MRI inside whole-body CT grid) are
    tracked cleanly without boundary artifacts.
    """
    v = np.asarray(vol, dtype=np.float32)
    # Detect explicit zero-padding slices/background
    valid = np.isfinite(v) & (np.abs(v) > 1e-6)
    if is_ct:
        # Air in CT is ~ -1000 HU; body/table > -850 HU
        if float(np.min(v)) < -500.0:
            valid = np.isfinite(v) & (v > -950.0)
            v_clip = np.clip(v, -300.0, 500.0)
            return ((v_clip + 300.0) / 800.0).astype(np.float32), valid

    if int(np.count_nonzero(valid)) < 64:
        vmin, vmax = float(np.min(v)), float(np.max(v))
        if vmax - vmin < 1e-6:
            return np.zeros_like(v, dtype=np.float32), np.ones_like(v, dtype=bool)
        return ((v - vmin) / (vmax - vmin)).astype(np.float32), np.ones_like(v, dtype=bool)

    fg_vals = v[valid]
    p1, p99 = np.percentile(fg_vals, [1.0, 99.5])
    if p99 - p1 < 1e-6:
        p1, p99 = float(np.min(fg_vals)), float(np.max(fg_vals))
    denom = max(float(p99 - p1), 1e-6)
    normed = np.clip((v - float(p1)) / denom, 0.0, 1.0).astype(np.float32)
    normed[~valid] = 0.0
    return normed, valid


def compute_mind_ssc(
    vol_t: torch.Tensor,
    radius: int = 1,
    dilation: int = 2,
    eps: float = 1e-5,
) -> torch.Tensor:
    """
    Compute 6-channel 3D Modality Independent Neighbourhood Descriptors with
    Self-Similarity Context (MIND-SSC; Heinrich et al., MedIA 2013) on a
    `(B, 1, Z, Y, X)` tensor. Returns `(B, 6, Z, Y, X)` normalized descriptors.
    """
    if vol_t.ndim != 5 or vol_t.shape[1] != 1:
        raise ValueError(f"Expected (B, 1, Z, Y, X) tensor, got {tuple(vol_t.shape)}")

    # 6 symmetric 6-connected spatial stencil pairs separated by `dilation`
    # Pairs: (+z,-z), (+y,-y), (+x,-x), (+z,+y), (+z,+x), (+y,+x) around 6-neighborhood
    d = max(1, int(dilation))
    pair_shifts = [
        ((d, 0, 0), (0, d, 0)),
        ((d, 0, 0), (0, -d, 0)),
        ((d, 0, 0), (0, 0, d)),
        ((d, 0, 0), (0, 0, -d)),
        ((0, d, 0), (0, 0, d)),
        ((0, d, 0), (0, 0, -d)),
    ]

    pad_s = d
    v_pad = F.pad(vol_t, (pad_s, pad_s, pad_s, pad_s, pad_s, pad_s), mode="replicate")
    _, _, Zp, Yp, Xp = v_pad.shape
    Z, Y, X = vol_t.shape[2:]

    diffs = []
    ksize = 2 * radius + 1
    for (dz1, dy1, dx1), (dz2, dy2, dx2) in pair_shifts:
        t1 = v_pad[
            :, :,
            pad_s + dz1 : pad_s + dz1 + Z,
            pad_s + dy1 : pad_s + dy1 + Y,
            pad_s + dx1 : pad_s + dx1 + X,
        ]
        t2 = v_pad[
            :, :,
            pad_s + dz2 : pad_s + dz2 + Z,
            pad_s + dy2 : pad_s + dy2 + Y,
            pad_s + dx2 : pad_s + dx2 + X,
        ]
        sq = (t1 - t2) ** 2
        if radius > 0:
            sq = F.avg_pool3d(
                F.pad(sq, (radius,) * 6, mode="replicate"),
                kernel_size=ksize,
                stride=1,
            )
        diffs.append(sq)

    ssd = torch.cat(diffs, dim=1)  # (B, 6, Z, Y, X)
    ssd_min = torch.amin(ssd, dim=1, keepdim=True)
    ssd_shifted = ssd - ssd_min
    var = torch.clamp(torch.mean(ssd, dim=1, keepdim=True), min=eps)
    mind = torch.exp(-torch.clamp(ssd_shifted / var, min=0.0, max=20.0))
    norm = torch.clamp(torch.linalg.vector_norm(mind, ord=2, dim=1, keepdim=True), min=1e-6)
    return mind / norm


def _make_identity_grid_3d(shape_zyx: Tuple[int, int, int], device: torch.device) -> torch.Tensor:
    """Create normalized `[-1, 1]` `(1, Z, Y, X, 3)` grid in `(x, y, z)` order for `align_corners=True`."""
    Z, Y, X = shape_zyx
    zz = torch.linspace(-1.0, 1.0, Z, device=device, dtype=torch.float32) if Z > 1 else torch.zeros(1, device=device)
    yy = torch.linspace(-1.0, 1.0, Y, device=device, dtype=torch.float32) if Y > 1 else torch.zeros(1, device=device)
    xx = torch.linspace(-1.0, 1.0, X, device=device, dtype=torch.float32) if X > 1 else torch.zeros(1, device=device)
    gz, gy, gx = torch.meshgrid(zz, yy, xx, indexing="ij")
    return torch.stack([gx, gy, gz], dim=-1).unsqueeze(0)


def _disp_mm_to_norm_grid_offset(
    u_mm: torch.Tensor,
    spacing_zyx_mm: Tuple[float, float, float],
) -> torch.Tensor:
    """
    Convert `(1, 3, Z, Y, X)` physical mm displacement `(u_z, u_y, u_x)` into
    `(1, Z, Y, X, 3)` normalized `grid_sample` offsets `(du_x_norm, du_y_norm, du_z_norm)`.
    """
    _, _, Z, Y, X = u_mm.shape
    dz, dy, dx = spacing_zyx_mm
    sz = 2.0 / (max(Z - 1, 1) * dz) if Z > 1 else 0.0
    sy = 2.0 / (max(Y - 1, 1) * dy) if Y > 1 else 0.0
    sx = 2.0 / (max(X - 1, 1) * dx) if X > 1 else 0.0
    du_z = u_mm[:, 0] * sz
    du_y = u_mm[:, 1] * sy
    du_x = u_mm[:, 2] * sx
    return torch.stack([du_x, du_y, du_z], dim=-1)


def _warp_tensor_3d(
    feat: torch.Tensor,
    u_mm: torch.Tensor,
    id_grid: torch.Tensor,
    spacing_zyx_mm: Tuple[float, float, float],
) -> torch.Tensor:
    grid = id_grid + _disp_mm_to_norm_grid_offset(u_mm, spacing_zyx_mm)
    return F.grid_sample(feat, grid, mode="bilinear", padding_mode="border", align_corners=True)


def _integrate_svf_3d(
    v_mm: torch.Tensor,
    id_grid: torch.Tensor,
    spacing_zyx_mm: Tuple[float, float, float],
    n_steps: int = 6,
) -> torch.Tensor:
    """6-step scaling-and-squaring integration of stationary velocity `v_mm` (in mm)."""
    u = v_mm / float(2 ** n_steps)
    for _ in range(n_steps):
        u = u + _warp_tensor_3d(u, u, id_grid, spacing_zyx_mm)
    return u


def _diffusion_reg_loss_mm(v_mm: torch.Tensor, spacing_zyx_mm: Tuple[float, float, float]) -> torch.Tensor:
    dz, dy, dx = spacing_zyx_mm
    loss = torch.tensor(0.0, device=v_mm.device, dtype=v_mm.dtype)
    if v_mm.shape[2] > 1:
        loss = loss + torch.mean(((v_mm[:, :, 1:, :, :] - v_mm[:, :, :-1, :, :]) / dz) ** 2)
    if v_mm.shape[3] > 1:
        loss = loss + torch.mean(((v_mm[:, :, :, 1:, :] - v_mm[:, :, :, :-1, :]) / dy) ** 2)
    if v_mm.shape[4] > 1:
        loss = loss + torch.mean(((v_mm[:, :, :, :, 1:] - v_mm[:, :, :, :, :-1]) / dx) ** 2)
    return loss


def _estimate_svf_torch(
    vol0_norm: np.ndarray,
    vol1_norm: np.ndarray,
    valid_overlap: np.ndarray,
    spacing_zyx_mm: Tuple[float, float, float],
    origin_zyx_mm: Tuple[float, float, float],
    config: UOTTrackingConfig,
) -> DisplacementFieldData:
    """
    Multiscale (coarse -> fine) GPU/CPU MIND-SSC + diffusion-regularized stationary
    velocity field registration operating on the shared valid FOV bounding box.
    """
    t0 = time.perf_counter()
    dev = _resolve_torch_device(config.device)
    Z, Y, X = vol0_norm.shape
    dz, dy, dx = spacing_zyx_mm
    oz, oy, ox = origin_zyx_mm

    # Determine shared valid foreground crop so truncated MRI FOVs do not deform zero-padding
    ov_count = int(np.count_nonzero(valid_overlap))
    total_vox = Z * Y * X
    ov_frac = ov_count / float(max(1, total_vox))

    if ov_count >= 125:
        nz_z = np.where(np.any(valid_overlap, axis=(1, 2)))[0]
        nz_y = np.where(np.any(valid_overlap, axis=(0, 2)))[0]
        nz_x = np.where(np.any(valid_overlap, axis=(0, 1)))[0]
        pad_z = max(2, int(round(12.0 / dz)))
        pad_y = max(2, int(round(12.0 / dy)))
        pad_x = max(2, int(round(12.0 / dx)))
        z0, z1 = max(0, int(nz_z[0]) - pad_z), min(Z, int(nz_z[-1]) + 1 + pad_z)
        y0, y1 = max(0, int(nz_y[0]) - pad_y), min(Y, int(nz_y[-1]) + 1 + pad_y)
        x0, x1 = max(0, int(nz_x[0]) - pad_x), min(X, int(nz_x[-1]) + 1 + pad_x)
    else:
        z0, z1, y0, y1, x0, x1 = 0, Z, 0, Y, 0, X

    sub0 = vol0_norm[z0:z1, y0:y1, x0:x1]
    sub1 = vol1_norm[z0:z1, y0:y1, x0:x1]
    sub_valid = valid_overlap[z0:z1, y0:y1, x0:x1].astype(np.float32)

    sub_orig_mm = (oz + z0 * dz, oy + y0 * dy, ox + x0 * dx)
    phys_ext_mm = ((z1 - z0 - 1) * dz, (y1 - y0 - 1) * dy, (x1 - x0 - 1) * dx)

    def _grid_for_target_mm(target_mm: float, max_dim: int = 176) -> Tuple[Tuple[int, int, int], Tuple[float, float, float]]:
        dims = []
        eff_sp = []
        for d_idx, ext in enumerate(phys_ext_mm):
            native_n = (z1 - z0, y1 - y0, x1 - x0)[d_idx]
            native_s = (dz, dy, dx)[d_idx]
            if native_n <= 8 or ext <= 0:
                dims.append(native_n)
                eff_sp.append(native_s)
            else:
                n_est = max(8, min(max_dim, int(round(ext / max(target_mm, native_s))) + 1))
                dims.append(n_est)
                eff_sp.append(ext / float(max(n_est - 1, 1)))
        return (dims[0], dims[1], dims[2]), (eff_sp[0], eff_sp[1], eff_sp[2])

    coarse_shape, coarse_sp = _grid_for_target_mm(config.svf_coarse_mm, max_dim=112)
    fine_shape, fine_sp = _grid_for_target_mm(config.svf_fine_mm, max_dim=168)

    t_sub0 = torch.from_numpy(sub0[None, None]).to(dev)
    t_sub1 = torch.from_numpy(sub1[None, None]).to(dev)
    t_valid = torch.from_numpy(sub_valid[None, None]).to(dev)

    v_fine: Optional[torch.Tensor] = None
    levels = [
        (coarse_shape, coarse_sp, config.svf_iters_coarse, config.svf_lr, 1),
        (fine_shape, fine_sp, config.svf_iters_fine, config.svf_lr * 0.65, 2),
    ]

    for lvl_shape, lvl_sp, n_iters, lr, dil in levels:
        i0 = F.interpolate(t_sub0, size=lvl_shape, mode="trilinear", align_corners=True)
        i1 = F.interpolate(t_sub1, size=lvl_shape, mode="trilinear", align_corners=True)
        w_mask = F.interpolate(t_valid, size=lvl_shape, mode="trilinear", align_corners=True)
        # Erode mask boundary slightly so FOV truncation step edges carry zero data force
        if min(lvl_shape) >= 7:
            w_mask = -F.max_pool3d(-w_mask, kernel_size=3, stride=1, padding=1)

        with torch.no_grad():
            mind0 = compute_mind_ssc(i0, radius=1, dilation=dil)
            mind1 = compute_mind_ssc(i1, radius=1, dilation=dil)

        if v_fine is None:
            v_param = torch.zeros((1, 3, *lvl_shape), device=dev, dtype=torch.float32, requires_grad=True)
        else:
            v_init = F.interpolate(v_fine.detach(), size=lvl_shape, mode="trilinear", align_corners=True)
            v_param = v_init.clone().detach().requires_grad_(True)

        id_grid = _make_identity_grid_3d(lvl_shape, dev)
        optimizer = torch.optim.Adam([v_param], lr=lr)

        w_denom = torch.clamp(torch.sum(w_mask) * 6.0, min=1.0)
        for _ in range(n_iters):
            optimizer.zero_grad(set_to_none=True)
            # Smooth velocity kernel (fluid-like Gaussian/box pre-smoothing for diffeomorphic stability)
            v_smooth = F.avg_pool3d(F.pad(v_param, (1,) * 6, mode="replicate"), kernel_size=3, stride=1) * w_mask
            u_fwd = _integrate_svf_3d(v_smooth, id_grid, lvl_sp, n_steps=config.svf_steps)
            u_inv = _integrate_svf_3d(-v_smooth, id_grid, lvl_sp, n_steps=config.svf_steps)

            m1_warped = _warp_tensor_3d(mind1, u_fwd, id_grid, lvl_sp)
            m0_warped = _warp_tensor_3d(mind0, u_inv, id_grid, lvl_sp)

            sim_fwd = torch.sum(((mind0 - m1_warped) ** 2) * w_mask) / w_denom
            sim_inv = torch.sum(((mind1 - m0_warped) ** 2) * w_mask) / w_denom
            reg = _diffusion_reg_loss_mm(v_smooth, lvl_sp)
            loss = 0.5 * (sim_fwd + sim_inv) + config.svf_reg_weight * reg
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            v_fine = F.avg_pool3d(F.pad(v_param, (1,) * 6, mode="replicate"), kernel_size=3, stride=1) * w_mask

    with torch.no_grad():
        assert v_fine is not None
        id_grid_fine = _make_identity_grid_3d(fine_shape, dev)
        u_fwd_sub = _integrate_svf_3d(v_fine, id_grid_fine, fine_sp, n_steps=config.svf_steps)[0].cpu().numpy()
        u_inv_sub = _integrate_svf_3d(-v_fine, id_grid_fine, fine_sp, n_steps=config.svf_steps)[0].cpu().numpy()

    # Embed into a full-FOV working grid (~svf_fine_mm across the full volume) if cropped
    full_phys_ext = ((Z - 1) * dz, (Y - 1) * dy, (X - 1) * dx)
    if (z0, z1, y0, y1, x0, x1) == (0, Z, 0, Y, 0, X):
        u_fwd_out = u_fwd_sub.astype(np.float32)
        u_inv_out = u_inv_sub.astype(np.float32)
        out_sp = fine_sp
        out_orig = sub_orig_mm
    else:
        full_shape = tuple(
            max(8, min(168, int(round(full_phys_ext[d] / max(config.svf_fine_mm, (dz, dy, dx)[d]))) + 1))
            if (Z, Y, X)[d] > 8
            else (Z, Y, X)[d]
            for d in range(3)
        )
        out_sp = tuple(
            full_phys_ext[d] / float(max(full_shape[d] - 1, 1)) if full_shape[d] > 1 else (dz, dy, dx)[d]
            for d in range(3)
        )
        out_orig = origin_zyx_mm
        u_fwd_out = np.zeros((3, *full_shape), dtype=np.float32)
        u_inv_out = np.zeros((3, *full_shape), dtype=np.float32)
        # Map full_shape grid coordinates that fall inside [sub_orig_mm, sub_orig_mm + phys_ext_mm]
        zz = out_orig[0] + np.arange(full_shape[0], dtype=np.float64) * out_sp[0]
        yy = out_orig[1] + np.arange(full_shape[1], dtype=np.float64) * out_sp[1]
        xx = out_orig[2] + np.arange(full_shape[2], dtype=np.float64) * out_sp[2]
        iz_mask = (zz >= sub_orig_mm[0]) & (zz <= sub_orig_mm[0] + phys_ext_mm[0] + 1e-4)
        iy_mask = (yy >= sub_orig_mm[1]) & (yy <= sub_orig_mm[1] + phys_ext_mm[1] + 1e-4)
        ix_mask = (xx >= sub_orig_mm[2]) & (xx <= sub_orig_mm[2] + phys_ext_mm[2] + 1e-4)
        if np.any(iz_mask) and np.any(iy_mask) and np.any(ix_mask):
            iz_idx = np.where(iz_mask)[0]
            iy_idx = np.where(iy_mask)[0]
            ix_idx = np.where(ix_mask)[0]
            cz = (zz[iz_idx] - sub_orig_mm[0]) / max(fine_sp[0], 1e-6)
            cy = (yy[iy_idx] - sub_orig_mm[1]) / max(fine_sp[1], 1e-6)
            cx = (xx[ix_idx] - sub_orig_mm[2]) / max(fine_sp[2], 1e-6)
            gz, gy, gx = np.meshgrid(cz, cy, cx, indexing="ij")
            coords = np.stack([gz, gy, gx], axis=0)
            sl_z = slice(int(iz_idx[0]), int(iz_idx[-1]) + 1)
            sl_y = slice(int(iy_idx[0]), int(iy_idx[-1]) + 1)
            sl_x = slice(int(ix_idx[0]), int(ix_idx[-1]) + 1)
            for c in range(3):
                u_fwd_out[c, sl_z, sl_y, sl_x] = ndi.map_coordinates(u_fwd_sub[c], coords, order=1, mode="nearest")
                u_inv_out[c, sl_z, sl_y, sl_x] = ndi.map_coordinates(u_inv_sub[c], coords, order=1, mode="nearest")

    return DisplacementFieldData(
        u_fwd_mm=u_fwd_out,
        u_inv_mm=u_inv_out,
        grid_spacing_mm=out_sp,
        grid_origin_mm=out_orig,
        backend_used=f"torch_svf({dev.type})",
        elapsed_s=time.perf_counter() - t0,
        valid_overlap_fraction=ov_frac,
    )


def _estimate_sitk_demons(
    vol0_norm: np.ndarray,
    vol1_norm: np.ndarray,
    valid_overlap: np.ndarray,
    spacing_zyx_mm: Tuple[float, float, float],
    origin_zyx_mm: Tuple[float, float, float],
    config: UOTTrackingConfig,
) -> DisplacementFieldData:
    """
    Multi-resolution `SimpleITK` Diffeomorphic Demons CPU fallback producing
    `(u_fwd_mm, u_inv_mm)` in `(u_z, u_y, u_x)` physical millimeters.
    """
    t0 = time.perf_counter()
    Z, Y, X = vol0_norm.shape
    dz, dy, dx = spacing_zyx_mm
    oz, oy, ox = origin_zyx_mm

    # Resample to ~3.5 mm working grid so SimpleITK runs in ~1-2 seconds on CPU
    phys_ext = ((Z - 1) * dz, (Y - 1) * dy, (X - 1) * dx)
    w_shape = tuple(
        max(8, min(128, int(round(phys_ext[d] / max(3.5, (dz, dy, dx)[d]))) + 1)) if (Z, Y, X)[d] > 8 else (Z, Y, X)[d]
        for d in range(3)
    )
    w_sp_zyx = tuple(
        phys_ext[d] / float(max(w_shape[d] - 1, 1)) if w_shape[d] > 1 else (dz, dy, dx)[d]
        for d in range(3)
    )
    zoom_f = tuple(w_shape[d] / float((Z, Y, X)[d]) for d in range(3))
    v0_w = (ndi.zoom(vol0_norm * valid_overlap, zoom_f, order=1)).astype(np.float32)
    v1_w = (ndi.zoom(vol1_norm * valid_overlap, zoom_f, order=1)).astype(np.float32)

    # Compute scalar MIND norm summary so cross-modal volumes match under Demons
    with torch.no_grad():
        m0 = compute_mind_ssc(torch.from_numpy(v0_w[None, None]), radius=1, dilation=1)[0]
        m1 = compute_mind_ssc(torch.from_numpy(v1_w[None, None]), radius=1, dilation=1)[0]
        # Project 6-channel MIND onto a smooth contrast-invariant structural scalar
        weights = torch.tensor([0.25, 0.20, 0.18, 0.15, 0.12, 0.10], dtype=torch.float32)[:, None, None, None]
        s0_np = torch.sum(m0 * weights, dim=0).numpy()
        s1_np = torch.sum(m1 * weights, dim=0).numpy()

    img0 = sitk.GetImageFromArray(s0_np)  # SimpleITK takes (Z, Y, X) and spacing (sx, sy, sz)
    img1 = sitk.GetImageFromArray(s1_np)
    sp_xyz = (float(w_sp_zyx[2]), float(w_sp_zyx[1]), float(w_sp_zyx[0]))
    orig_xyz = (float(ox), float(oy), float(oz))
    img0.SetSpacing(sp_xyz)
    img1.SetSpacing(sp_xyz)
    img0.SetOrigin(orig_xyz)
    img1.SetOrigin(orig_xyz)
    img0 = sitk.HistogramMatching(img0, img1, 64, 7, True)

    demons_fwd = sitk.SymmetricForcesDemonsRegistrationFilter()
    demons_fwd.SetNumberOfIterations(25)
    demons_fwd.SetStandardDeviations(1.5)
    # Note: registering fixed=img0, moving=img1 produces displacement u(x) such that img1(x + u(x)) ~ img0(x),
    # i.e. x_hat = x + u_fwd(x) maps src(img0) coordinates into dst(img1)!
    disp_fwd_sitk = demons_fwd.Execute(sitk.Cast(img0, sitk.sitkFloat32), sitk.Cast(img1, sitk.sitkFloat32))
    arr_fwd_xyz = sitk.GetArrayFromImage(disp_fwd_sitk).astype(np.float32)  # (Zc, Yc, Xc, 3) in (ux, uy, uz)

    demons_inv = sitk.SymmetricForcesDemonsRegistrationFilter()
    demons_inv.SetNumberOfIterations(25)
    demons_inv.SetStandardDeviations(1.5)
    disp_inv_sitk = demons_inv.Execute(sitk.Cast(img1, sitk.sitkFloat32), sitk.Cast(img0, sitk.sitkFloat32))
    arr_inv_xyz = sitk.GetArrayFromImage(disp_inv_sitk).astype(np.float32)

    # Convert (Zc, Yc, Xc, 3)[ux, uy, uz] -> (3, Zc, Yc, Xc)[uz, uy, ux]
    u_fwd_mm = np.stack([arr_fwd_xyz[..., 2], arr_fwd_xyz[..., 1], arr_fwd_xyz[..., 0]], axis=0)
    u_inv_mm = np.stack([arr_inv_xyz[..., 2], arr_inv_xyz[..., 1], arr_inv_xyz[..., 0]], axis=0)

    ov_w = ndi.zoom(valid_overlap.astype(np.float32), zoom_f, order=0) > 0.5
    u_fwd_mm *= ov_w[None]
    u_inv_mm *= ov_w[None]

    return DisplacementFieldData(
        u_fwd_mm=u_fwd_mm,
        u_inv_mm=u_inv_mm,
        grid_spacing_mm=w_sp_zyx,
        grid_origin_mm=origin_zyx_mm,
        backend_used="sitk_demons",
        elapsed_s=time.perf_counter() - t0,
        valid_overlap_fraction=float(np.mean(valid_overlap)),
    )


def _load_external_displacement(
    disp_path: str,
    fallback_spacing_zyx: Tuple[float, float, float],
    fallback_origin_zyx: Tuple[float, float, float],
) -> DisplacementFieldData:
    t0 = time.perf_counter()
    if not os.path.isfile(disp_path):
        raise FileNotFoundError(f"External displacement field not found: {disp_path}")

    if disp_path.endswith((".h5", ".hdf5")):
        with h5py.File(disp_path, "r") as f:
            u_fwd = np.asarray(f["u_fwd_mm"][()], dtype=np.float32)
            u_inv = np.asarray(f["u_inv_mm"][()], dtype=np.float32) if "u_inv_mm" in f else -u_fwd
            sp = tuple(float(x) for x in f.attrs.get("grid_spacing_mm", fallback_spacing_zyx))
            orig = tuple(float(x) for x in f.attrs.get("grid_origin_mm", fallback_origin_zyx))
    else:
        nii = nib.load(disp_path)
        arr = np.asarray(nii.get_fdata(), dtype=np.float32)
        zooms = nii.header.get_zooms()[:3]
        sp = (float(zooms[2]), float(zooms[1]), float(zooms[0]))
        # NIfTI array has shape (X, Y, Z, 3) or (X, Y, Z, 1, 3) in (ux, uy, uz)
        if arr.ndim == 5 and arr.shape[3] == 1:
            arr = arr[:, :, :, 0, :]
        if arr.ndim == 4 and arr.shape[-1] == 3:
            # Transpose (X, Y, Z, 3)[ux, uy, uz] -> (3, Z, Y, X)[uz, uy, ux]
            arr_zyx = np.transpose(arr, (3, 2, 1, 0))
            u_fwd = np.stack([arr_zyx[2], arr_zyx[1], arr_zyx[0]], axis=0).astype(np.float32)
        elif arr.ndim == 4 and arr.shape[0] == 3:
            u_fwd = arr.astype(np.float32)
        else:
            raise ValueError(f"Unsupported NIfTI displacement shape: {arr.shape}")
        u_inv = -u_fwd
        orig = fallback_origin_zyx

    return DisplacementFieldData(
        u_fwd_mm=u_fwd,
        u_inv_mm=u_inv,
        grid_spacing_mm=sp,
        grid_origin_mm=orig,
        backend_used="external",
        elapsed_s=time.perf_counter() - t0,
        valid_overlap_fraction=1.0,
    )


def estimate_displacement_field(
    vol0: Optional[np.ndarray],
    vol1: Optional[np.ndarray],
    spacing_zyx_mm: Tuple[float, float, float],
    origin_zyx_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    src_modality: str = "CT",
    dst_modality: str = "CT",
    config: Optional[UOTTrackingConfig] = None,
) -> DisplacementFieldData:
    """
    Estimate inverse-consistent 3D physical-millimeter displacement fields
    `(u_fwd_mm, u_inv_mm)` mapping `src -> dst` and `dst -> src`.
    """
    cfg = config or UOTTrackingConfig()
    backend = cfg.reg_backend.lower()

    if backend == "external":
        if not cfg.disp_field_path:
            raise ValueError("reg_backend='external' requires disp_field_path")
        return _load_external_displacement(cfg.disp_field_path, spacing_zyx_mm, origin_zyx_mm)

    if backend == "none" or vol0 is None or vol1 is None:
        shape_ref = vol0.shape if vol0 is not None else (vol1.shape if vol1 is not None else (16, 16, 16))
        Z, Y, X = shape_ref
        dz, dy, dx = spacing_zyx_mm
        phys_ext = ((Z - 1) * dz, (Y - 1) * dy, (X - 1) * dx)
        w_shape = tuple(
            max(8, min(128, int(round(phys_ext[d] / max(cfg.svf_fine_mm, (dz, dy, dx)[d]))) + 1))
            if (Z, Y, X)[d] > 64
            else (Z, Y, X)[d]
            for d in range(3)
        )
        w_sp = tuple(
            phys_ext[d] / float(max(w_shape[d] - 1, 1)) if w_shape[d] > 1 else (dz, dy, dx)[d]
            for d in range(3)
        )
        zeros = np.zeros((3, *w_shape), dtype=np.float32)
        return DisplacementFieldData(
            u_fwd_mm=zeros,
            u_inv_mm=zeros.copy(),
            grid_spacing_mm=w_sp,
            grid_origin_mm=origin_zyx_mm,
            backend_used="none",
            elapsed_s=0.0,
            valid_overlap_fraction=1.0,
        )

    # Resample vol1 onto vol0's grid if shapes differ
    if vol1.shape != vol0.shape:
        zoom_f = tuple(vol0.shape[d] / float(vol1.shape[d]) for d in range(3))
        vol1_aligned = ndi.zoom(vol1.astype(np.float32), zoom_f, order=1)
    else:
        vol1_aligned = vol1

    v0_norm, val0 = _robust_normalize_3d(vol0, is_ct=(src_modality in ("CT", "PET", "SPECT")))
    v1_norm, val1 = _robust_normalize_3d(vol1_aligned, is_ct=(dst_modality in ("CT", "PET", "SPECT")))
    valid_overlap = val0 & val1

    if backend in ("auto", "torch_svf"):
        return _estimate_svf_torch(v0_norm, v1_norm, valid_overlap, spacing_zyx_mm, origin_zyx_mm, cfg)
    if backend == "sitk":
        return _estimate_sitk_demons(v0_norm, v1_norm, valid_overlap, spacing_zyx_mm, origin_zyx_mm, cfg)
    raise ValueError(f"Unknown reg_backend: {cfg.reg_backend}")


# =============================================================================
# Step 3: Physical-Coordinate Kinematics & Sliding-Aware Anisotropic Laplacian
# =============================================================================

def _resample_mask_nearest_to_grid(
    mask: np.ndarray,
    mask_spacing_mm: Sequence[float],
    mask_origin_mm: Sequence[float],
    target_shape: Tuple[int, ...],
    target_spacing_mm: Sequence[float],
    target_origin_mm: Sequence[float],
) -> np.ndarray:
    if mask.shape == target_shape and np.allclose(mask_spacing_mm, target_spacing_mm) and np.allclose(mask_origin_mm, target_origin_mm):
        return mask
    ndim = len(target_shape)
    axes = [
        (target_origin_mm[d] + np.arange(target_shape[d], dtype=np.float64) * target_spacing_mm[d] - mask_origin_mm[d])
        / max(float(mask_spacing_mm[d]), 1e-6)
        for d in range(ndim)
    ]
    idx = [np.clip(np.round(axes[d]).astype(np.intp), 0, mask.shape[d] - 1) for d in range(ndim)]
    if ndim == 3:
        return mask[idx[0][:, None, None], idx[1][None, :, None], idx[2][None, None, :]]
    return mask[idx[0][:, None], idx[1][None, :]]


def _sliding_distance_and_normals_from_organs(
    organ_masks: Sequence[np.ndarray],
    spacing_mm: Tuple[float, ...],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute unsigned physical distance `d(x)` (in mm) and smooth unit normal `n(x)`
    from one or more binary sliding cavity masks (`lung`, `liver`).
    """
    ndim = len(spacing_mm)
    shape = organ_masks[0].shape
    d_best = np.full(shape, np.inf, dtype=np.float64)
    n_best = np.zeros((ndim, *shape), dtype=np.float64)

    for m_raw in organ_masks:
        m = np.asarray(m_raw, dtype=bool)
        if not np.any(m) or np.all(m):
            continue
        eroded = ndi.binary_erosion(m)
        shell = m & ~eroded
        if not np.any(shell):
            continue
        d_c = ndi.distance_transform_edt(~shell, sampling=spacing_mm)
        phi_c = ndi.distance_transform_edt(m, sampling=spacing_mm) - ndi.distance_transform_edt(~m, sampling=spacing_mm)
        grads = [np.gradient(phi_c, spacing_mm[ax], axis=ax) for ax in range(ndim)]
        g_norm = np.maximum(np.sqrt(sum(g * g for g in grads)), 1e-8)
        n_c = np.stack([g / g_norm for g in grads], axis=0)

        closer = d_c < d_best
        d_best = np.where(closer, d_c, d_best)
        for ax in range(ndim):
            n_best[ax] = np.where(closer, n_c[ax], n_best[ax])

    return d_best, n_best


def _sliding_distance_and_normals_from_structure_tensor(
    fixed_vol: np.ndarray,
    spacing_mm: Tuple[float, ...],
    l_w_mm: float = 4.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fallback when CT lung/liver masks are absent: extract high-gradient tissue
    interfaces and principal eigenvector normals of the smoothed structure tensor
    `S_sigma = G_sigma * (grad I_0 grad I_0^T)` (Pace et al.).
    """
    ndim = len(spacing_mm)
    v = np.asarray(fixed_vol, dtype=np.float64)
    vmin, vmax = float(np.min(v)), float(np.max(v))
    if vmax - vmin < 1e-6:
        return np.full(v.shape, 1e6, dtype=np.float64), np.zeros((ndim, *v.shape), dtype=np.float64)

    v = (v - vmin) / (vmax - vmin)
    grads = [np.gradient(v, spacing_mm[ax], axis=ax) for ax in range(ndim)]
    g_mag = np.sqrt(sum(g * g for g in grads))
    pos_g = g_mag[g_mag > 1e-5]
    if pos_g.size < 16:
        return np.full(v.shape, 1e6, dtype=np.float64), np.zeros((ndim, *v.shape), dtype=np.float64)

    thresh = float(np.percentile(pos_g, 90.0))
    interface = g_mag >= max(thresh, 1e-4)
    if not np.any(interface) or np.all(interface):
        return np.full(v.shape, 1e6, dtype=np.float64), np.zeros((ndim, *v.shape), dtype=np.float64)

    d_mm = ndi.distance_transform_edt(~interface, sampling=spacing_mm)
    # Build smoothed structure tensor S_sigma and evaluate principal eigenvector near interfaces
    sigma_vox = tuple(max(0.8, 2.5 / max(float(s), 0.5)) for s in spacing_mm)
    S = np.empty((*v.shape, ndim, ndim), dtype=np.float64)
    for a in range(ndim):
        for b in range(a, ndim):
            comp = ndi.gaussian_filter(grads[a] * grads[b], sigma=sigma_vox)
            S[..., a, b] = comp
            if a != b:
                S[..., b, a] = comp

    n_field = np.zeros((ndim, *v.shape), dtype=np.float64)
    near_mask = d_mm <= (5.0 * l_w_mm)
    if np.any(near_mask):
        S_sub = S[near_mask]  # (K, ndim, ndim)
        _, eigvecs = np.linalg.eigh(S_sub)
        principal = eigvecs[:, :, -1]  # largest eigenvalue eigenvector (K, ndim)
        for a in range(ndim):
            buf = np.zeros(v.shape, dtype=np.float64)
            buf[near_mask] = principal[:, a]
            n_field[a] = buf

    return d_mm, n_field


def compute_kinematics_and_sliding_trust(
    u_mm: np.ndarray,
    spacing_mm: Sequence[float],
    origin_mm: Optional[Sequence[float]] = None,
    anatomy_mask: Optional[np.ndarray] = None,
    anatomy_labels: Optional[Dict[int, str]] = None,
    anatomy_spacing_mm: Optional[Sequence[float]] = None,
    anatomy_origin_mm: Optional[Sequence[float]] = None,
    sliding_cavity_masks: Optional[Sequence[np.ndarray]] = None,
    fixed_image: Optional[np.ndarray] = None,
    fixed_spacing_mm: Optional[Sequence[float]] = None,
    fixed_origin_mm: Optional[Sequence[float]] = None,
    l_w_mm: float = 4.0,
    beta_L: float = 2.0,
    beta_J: float = 1.0,
    eps_J: float = 1e-4,
    use_isotropic_laplacian_in_trust: bool = False,
) -> KinematicsTrustData:
    """
    Evaluate physical-millimeter Jacobian determinant `J(x)`, `|log J_tilde(x)|`,
    isotropic vector Laplacian `Delta u(x)`, Pace et al.'s sliding-aware
    anisotropic divergence operator `L_slide(u)(x)`, and bounded kinematic trust
    `tau_slide(x) = exp(-beta_L ||L_slide(u)||_2 - beta_J |log J_tilde|)` in 2D or 3D.
    """
    u = np.asarray(u_mm, dtype=np.float64)
    ndim = u.shape[0]
    spatial_shape = u.shape[1:]
    if ndim not in (2, 3) or len(spatial_shape) != ndim:
        raise ValueError(f"Expected (D, *spatial_D) array with D in (2, 3), got {u.shape}")

    sp = tuple(float(x) for x in spacing_mm)
    orig = tuple(0.0 for _ in range(ndim)) if origin_mm is None else tuple(float(x) for x in origin_mm)

    # 1. Deformation gradient I + grad(u) and Jacobian determinant J(x)
    grad_u = [[np.gradient(u[a], sp[b], axis=b) for b in range(ndim)] for a in range(ndim)]
    if ndim == 2:
        j00 = 1.0 + grad_u[0][0]
        j01 = grad_u[0][1]
        j10 = grad_u[1][0]
        j11 = 1.0 + grad_u[1][1]
        det_J = j00 * j11 - j01 * j10
    else:
        j00, j01, j02 = 1.0 + grad_u[0][0], grad_u[0][1], grad_u[0][2]
        j10, j11, j12 = grad_u[1][0], 1.0 + grad_u[1][1], grad_u[1][2]
        j20, j21, j22 = grad_u[2][0], grad_u[2][1], 1.0 + grad_u[2][2]
        det_J = (
            j00 * (j11 * j22 - j12 * j21)
            - j01 * (j10 * j22 - j12 * j20)
            + j02 * (j10 * j21 - j11 * j20)
        )

    abs_log_J = np.abs(np.log(np.maximum(det_J, eps_J)))

    # 2. Isotropic spatial vector Laplacian Delta u = div(grad u) in physical mm^-1
    lap_iso = np.zeros_like(u)
    for l_idx in range(ndim):
        acc = np.zeros(spatial_shape, dtype=np.float64)
        for d_idx in range(ndim):
            acc += np.gradient(grad_u[l_idx][d_idx], sp[d_idx], axis=d_idx)
        lap_iso[l_idx] = acc
    lap_iso_norm = np.sqrt(np.sum(lap_iso * lap_iso, axis=0))

    # 3. Sliding interface distance d(x) (mm) and unit boundary normal n(x)
    cavities: List[np.ndarray] = []
    normal_source = "none"
    if sliding_cavity_masks:
        for cm in sliding_cavity_masks:
            cavities.append(np.asarray(cm, dtype=bool))
        normal_source = "explicit_cavity_mask"
    elif anatomy_mask is not None and anatomy_labels:
        anat_grid = _resample_mask_nearest_to_grid(
            anatomy_mask,
            anatomy_spacing_mm or sp,
            anatomy_origin_mm or orig,
            spatial_shape,
            sp,
            orig,
        )
        lung_ids = [int(k) for k, v in anatomy_labels.items() if is_lung_sliding_organ_name(v)]
        liver_ids = [int(k) for k, v in anatomy_labels.items() if is_liver_sliding_organ_name(v)]
        if lung_ids:
            m_lung = np.isin(anat_grid, lung_ids)
            if np.any(m_lung):
                cavities.append(m_lung)
        if liver_ids:
            m_liver = np.isin(anat_grid, liver_ids)
            if np.any(m_liver):
                cavities.append(m_liver)
        if cavities:
            normal_source = "organ_mask"

    if cavities:
        d_mm, n_vec = _sliding_distance_and_normals_from_organs(cavities, sp)
    elif fixed_image is not None:
        if fixed_image.shape != spatial_shape:
            zoom_f = tuple(spatial_shape[d] / float(fixed_image.shape[d]) for d in range(ndim))
            fixed_res = ndi.zoom(fixed_image.astype(np.float32), zoom_f, order=1)
        else:
            fixed_res = fixed_image
        d_mm, n_vec = _sliding_distance_and_normals_from_structure_tensor(fixed_res, sp, l_w_mm=l_w_mm)
        normal_source = "structure_tensor"
    else:
        d_mm = np.full(spatial_shape, 1e6, dtype=np.float64)
        n_vec = np.zeros((ndim, *spatial_shape), dtype=np.float64)

    if not np.any(np.isfinite(d_mm)) or float(np.min(d_mm)) > 1e5:
        w = np.zeros(spatial_shape, dtype=np.float64)
        lap_slide_norm = lap_iso_norm.copy()
    else:
        w = np.exp(-np.clip(d_mm / max(l_w_mm, 1e-6), 0.0, 50.0))
        # Normal displacement vector u^perp = (n^T u) n
        n_dot_u = np.sum(n_vec * u, axis=0)
        u_perp = n_vec * n_dot_u[None]

        # Pace et al. Euler-Lagrange operator:
        # L_slide(u)_l = div((I - w n n^T) grad u_l) + n_l div(w (n^T grad u_l^perp) n)
        lap_slide = np.zeros_like(u)
        for l_idx in range(ndim):
            gu_l = grad_u[l_idx]
            n_dot_gu = sum(n_vec[d_idx] * gu_l[d_idx] for d_idx in range(ndim))
            div_tan = np.zeros(spatial_shape, dtype=np.float64)
            for d_idx in range(ndim):
                q_d = gu_l[d_idx] - w * n_dot_gu * n_vec[d_idx]
                div_tan += np.gradient(q_d, sp[d_idx], axis=d_idx)

            gp_l = [np.gradient(u_perp[l_idx], sp[d_idx], axis=d_idx) for d_idx in range(ndim)]
            n_dot_gp = sum(n_vec[d_idx] * gp_l[d_idx] for d_idx in range(ndim))
            div_norm = np.zeros(spatial_shape, dtype=np.float64)
            for d_idx in range(ndim):
                f_d = w * n_dot_gp * n_vec[d_idx]
                div_norm += np.gradient(f_d, sp[d_idx], axis=d_idx)

            lap_slide[l_idx] = div_tan + n_vec[l_idx] * div_norm

        lap_slide_norm = np.sqrt(np.sum(lap_slide * lap_slide, axis=0))

    eff_lap = lap_iso_norm if use_isotropic_laplacian_in_trust else lap_slide_norm
    tau_slide = np.exp(-np.clip(beta_L * eff_lap + beta_J * abs_log_J, 0.0, 50.0))

    return KinematicsTrustData(
        jacobian_det=det_J.astype(np.float32),
        abs_log_jacobian=abs_log_J.astype(np.float32),
        laplacian_iso_norm=lap_iso_norm.astype(np.float32),
        laplacian_slide_norm=lap_slide_norm.astype(np.float32),
        sliding_distance_mm=d_mm.astype(np.float32),
        sliding_weight=w.astype(np.float32),
        tau_slide=tau_slide.astype(np.float32),
        grid_spacing_mm=sp,
        grid_origin_mm=orig,
        normal_source=normal_source,
    )


# =============================================================================
# Step 4: Ground Cost Builders (Formulations 4A, 4B, Hybrid, & FUGW)
# =============================================================================

def _sample_field_at_points_mm(
    field_arr: np.ndarray,
    points_mm: np.ndarray,
    grid_spacing_mm: Sequence[float],
    grid_origin_mm: Sequence[float],
) -> np.ndarray:
    """
    Trilinear/bilinear interpolation of scalar `(*spatial)` or vector `(D, *spatial)`
    field at physical coordinates `points_mm` of shape `(K, D)`.
    """
    if points_mm.shape[0] == 0:
        return np.zeros((0,) if field_arr.ndim == points_mm.shape[1] else (0, field_arr.shape[0]), dtype=np.float64)
    sp = np.asarray(grid_spacing_mm, dtype=np.float64)
    orig = np.asarray(grid_origin_mm, dtype=np.float64)
    vox = (points_mm - orig[None, :]) / np.maximum(sp[None, :], 1e-6)
    coords = vox.T  # (D, K)

    if field_arr.ndim == points_mm.shape[1]:
        return ndi.map_coordinates(field_arr.astype(np.float64), coords, order=1, mode="nearest")
    out = np.empty((points_mm.shape[0], field_arr.shape[0]), dtype=np.float64)
    for c in range(field_arr.shape[0]):
        out[:, c] = ndi.map_coordinates(field_arr[c].astype(np.float64), coords, order=1, mode="nearest")
    return out


def _advected_mask_overlap(
    inst0: LesionInstance,
    inst1: LesionInstance,
    disp_mm: np.ndarray,
    src_spacing_mm: Sequence[float],
    src_origin_mm: Sequence[float],
    dst_spacing_mm: Sequence[float],
    dst_origin_mm: Sequence[float],
) -> Tuple[float, float]:
    """
    Fast bounding-box intersection computing `(containment_ratio, dice_score)`
    between `inst0` shifted by `disp_mm` and `inst1`.
    """
    if inst0.local_mask is None or inst1.local_mask is None:
        return 0.0, 0.0
    ndim = inst0.local_mask.ndim
    if inst1.local_mask.ndim != ndim:
        return 0.0, 0.0
    if not np.allclose(src_spacing_mm, dst_spacing_mm, rtol=0.05):
        return 0.0, 0.0

    sp = np.asarray(dst_spacing_mm, dtype=np.float64)
    orig_shift_mm = np.asarray(src_origin_mm, dtype=np.float64) + disp_mm - np.asarray(dst_origin_mm, dtype=np.float64)
    shift_vox = np.round(orig_shift_mm / np.maximum(sp, 1e-6)).astype(int)

    # Shifted bounding box of inst0 in dst voxel coordinates
    b0_start = [inst0.bbox_zyx[2 * d] + int(shift_vox[d]) for d in range(ndim)]
    b0_stop = [inst0.bbox_zyx[2 * d + 1] + int(shift_vox[d]) for d in range(ndim)]
    b1_start = [inst1.bbox_zyx[2 * d] for d in range(ndim)]
    b1_stop = [inst1.bbox_zyx[2 * d + 1] for d in range(ndim)]

    inter_start = [max(b0_start[d], b1_start[d]) for d in range(ndim)]
    inter_stop = [min(b0_stop[d], b1_stop[d]) for d in range(ndim)]
    if any(inter_stop[d] <= inter_start[d] for d in range(ndim)):
        return 0.0, 0.0

    sl0 = tuple(slice(inter_start[d] - b0_start[d], inter_stop[d] - b0_start[d]) for d in range(ndim))
    sl1 = tuple(slice(inter_start[d] - b1_start[d], inter_stop[d] - b1_start[d]) for d in range(ndim))
    ov_vox = int(np.count_nonzero(inst0.local_mask[sl0] & inst1.local_mask[sl1]))
    if ov_vox == 0:
        return 0.0, 0.0

    min_v = float(max(1, min(inst0.voxel_count, inst1.voxel_count)))
    sum_v = float(max(1, inst0.voxel_count + inst1.voxel_count))
    return float(ov_vox / min_v), float(2.0 * ov_vox / sum_v)


def _extract_patch_zncc(
    vol0: np.ndarray,
    vol1: np.ndarray,
    pt0_mm: np.ndarray,
    pt1_mm: np.ndarray,
    sp0_mm: Sequence[float],
    orig0_mm: Sequence[float],
    sp1_mm: Sequence[float],
    orig1_mm: Sequence[float],
    half_width_vox: int = 4,
) -> float:
    """Zero-mean normalized cross-correlation in `[0, 1]` around `(pt0_mm, pt1_mm)`."""
    ndim = vol0.ndim
    c0 = np.round((pt0_mm - np.asarray(orig0_mm)) / np.maximum(sp0_mm, 1e-6)).astype(int)
    c1 = np.round((pt1_mm - np.asarray(orig1_mm)) / np.maximum(sp1_mm, 1e-6)).astype(int)
    hw = half_width_vox
    if any(c0[d] - hw < 0 or c0[d] + hw >= vol0.shape[d] for d in range(ndim)):
        return 0.5
    if any(c1[d] - hw < 0 or c1[d] + hw >= vol1.shape[d] for d in range(ndim)):
        return 0.5
    sl0 = tuple(slice(int(c0[d] - hw), int(c0[d] + hw + 1)) for d in range(ndim))
    sl1 = tuple(slice(int(c1[d] - hw), int(c1[d] + hw + 1)) for d in range(ndim))
    p0 = vol0[sl0].astype(np.float64).ravel()
    p1 = vol1[sl1].astype(np.float64).ravel()
    p0 = p0 - np.mean(p0)
    p1 = p1 - np.mean(p1)
    denom = float(np.linalg.norm(p0) * np.linalg.norm(p1))
    if denom < 1e-6:
        return 0.5
    zncc = float(np.dot(p0, p1) / denom)
    return float(np.clip(0.5 * (zncc + 1.0), 0.0, 1.0))


def compute_appearance_similarity_matrix(
    src_instances: Sequence[LesionInstance],
    dst_instances: Sequence[LesionInstance],
    u_fwd_at_src_mm: np.ndarray,
    src_study: Optional[StudyVolumeData] = None,
    dst_study: Optional[StudyVolumeData] = None,
    device: str = "auto",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute `(s_bar_matrix, containment_matrix)` in `[0, 1]^(M x N)`:
    - Mono-modal pairs: blends 3D ZNCC around `(x_i, y_j)`, SUV consistency, and
      advected mask overlap.
    - Cross-modal pairs (`CT/PET <-> MRI`, `PET <-> SPECT`): blends 6-channel MIND
      cosine similarity at `(x_i, y_j)` with advected mask containment & Dice.
    """
    M, N = len(src_instances), len(dst_instances)
    s_bar = np.zeros((M, N), dtype=np.float64)
    containment = np.zeros((M, N), dtype=np.float64)
    if M == 0 or N == 0 or src_study is None or dst_study is None:
        return s_bar, containment

    same_family = src_study.family == dst_study.family
    v0 = src_study.structural_vol
    v1 = dst_study.structural_vol

    # Precompute coarse MIND feature maps when cross-modal structural volumes exist
    mind0_np: Optional[np.ndarray] = None
    mind1_np: Optional[np.ndarray] = None
    mind_sp0 = src_study.spacing_zyx_mm
    mind_sp1 = dst_study.spacing_zyx_mm

    if not same_family and v0 is not None and v1 is not None and v0.ndim == 3 and v1.ndim == 3:
        dev = _resolve_torch_device(device)
        n0, _ = _robust_normalize_3d(v0, is_ct=(src_study.family != "MRI"))
        n1, _ = _robust_normalize_3d(v1, is_ct=(dst_study.family != "MRI"))
        # Compute MIND on ~3.0 mm grid for fast O(1) point sampling
        def _prep_mind(arr_norm: np.ndarray, sp_zyx: Tuple[float, float, float]) -> Tuple[np.ndarray, Tuple[float, float, float]]:
            Z, Y, X = arr_norm.shape
            ext = ((Z - 1) * sp_zyx[0], (Y - 1) * sp_zyx[1], (X - 1) * sp_zyx[2])
            sh = tuple(max(8, min(144, int(round(ext[d] / 3.0)) + 1)) for d in range(3))
            sp_out = tuple(ext[d] / float(max(sh[d] - 1, 1)) for d in range(3))
            with torch.no_grad():
                t_in = F.interpolate(torch.from_numpy(arr_norm[None, None]).to(dev), size=sh, mode="trilinear", align_corners=True)
                m_out = compute_mind_ssc(t_in, radius=1, dilation=2)[0].cpu().numpy()
            return m_out, sp_out

        mind0_np, mind_sp0 = _prep_mind(n0, src_study.spacing_zyx_mm)
        mind1_np, mind_sp1 = _prep_mind(n1, dst_study.spacing_zyx_mm)

    pts0 = np.array([inst.centroid_zyx_mm for inst in src_instances], dtype=np.float64)
    pts1 = np.array([inst.centroid_zyx_mm for inst in dst_instances], dtype=np.float64)

    f0_mind = (
        _sample_field_at_points_mm(mind0_np, pts0, mind_sp0, src_study.origin_zyx_mm)
        if mind0_np is not None
        else None
    )
    f1_mind = (
        _sample_field_at_points_mm(mind1_np, pts1, mind_sp1, dst_study.origin_zyx_mm)
        if mind1_np is not None
        else None
    )

    # Pre-extract normalized local patches once per study for O(M*N) BLAS ZNCC
    zncc_mat: Optional[np.ndarray] = None
    if same_family and v0 is not None and v1 is not None and v0.ndim == v1.ndim:
        ndim_v = v0.ndim
        hw = 4
        patch_len = (2 * hw + 1) ** ndim_v

        def _extract_norm_patches(vol: np.ndarray, pts: np.ndarray, sp: Sequence[float], orig: Sequence[float]):
            K = pts.shape[0]
            P = np.zeros((K, patch_len), dtype=np.float64)
            valid_p = np.zeros(K, dtype=bool)
            centers = np.round((pts[:, :ndim_v] - np.asarray(orig[:ndim_v])) / np.maximum(sp[:ndim_v], 1e-6)).astype(int)
            for k in range(K):
                ck = centers[k]
                if any(ck[d] - hw < 0 or ck[d] + hw >= vol.shape[d] for d in range(ndim_v)):
                    continue
                sl = tuple(slice(int(ck[d] - hw), int(ck[d] + hw + 1)) for d in range(ndim_v))
                vec = vol[sl].astype(np.float64).ravel()
                vec = vec - np.mean(vec)
                nrm = float(np.linalg.norm(vec))
                if nrm >= 1e-6:
                    P[k] = vec / nrm
                    valid_p[k] = True
            return P, valid_p

        P0, val_p0 = _extract_norm_patches(v0, pts0, src_study.spacing_zyx_mm, src_study.origin_zyx_mm)
        P1, val_p1 = _extract_norm_patches(v1, pts1, dst_study.spacing_zyx_mm, dst_study.origin_zyx_mm)
        zncc_raw = np.clip(0.5 * (P0 @ P1.T + 1.0), 0.0, 1.0)
        both_val = val_p0[:, None] & val_p1[None, :]
        zncc_mat = np.where(both_val, zncc_raw, 0.5)

    for i, inst0 in enumerate(src_instances):
        disp_i = u_fwd_at_src_mm[i]
        for j, inst1 in enumerate(dst_instances):
            cont_ij, dice_ij = _advected_mask_overlap(
                inst0,
                inst1,
                disp_i,
                src_study.spacing_zyx_mm,
                src_study.origin_zyx_mm,
                dst_study.spacing_zyx_mm,
                dst_study.origin_zyx_mm,
            )
            containment[i, j] = cont_ij
            ov_score = 0.65 * cont_ij + 0.35 * dice_ij

            if same_family:
                zncc_ij = float(zncc_mat[i, j]) if zncc_mat is not None else 0.5
                if inst0.suv_max > 0 and inst1.suv_max > 0:
                    suv_sim = math.exp(-abs(math.log((inst0.suv_max + 1.0) / (inst1.suv_max + 1.0))) / 1.5)
                    s_bar[i, j] = float(np.clip(0.45 * zncc_ij + 0.25 * suv_sim + 0.30 * ov_score, 0.0, 1.0))
                else:
                    s_bar[i, j] = float(np.clip(0.65 * zncc_ij + 0.35 * ov_score, 0.0, 1.0))
            else:
                mind_cos = 0.5
                if f0_mind is not None and f1_mind is not None:
                    n_a = float(np.linalg.norm(f0_mind[i]))
                    n_b = float(np.linalg.norm(f1_mind[j]))
                    if n_a > 1e-6 and n_b > 1e-6:
                        mind_cos = float(np.clip(np.dot(f0_mind[i], f1_mind[j]) / (n_a * n_b), 0.0, 1.0))
                s_bar[i, j] = float(np.clip(0.40 * mind_cos + 0.60 * ov_score, 0.0, 1.0))

    return s_bar, containment


def build_cost_matrix_4a(
    src_instances: Sequence[LesionInstance],
    dst_instances: Sequence[LesionInstance],
    u_fwd_mm: np.ndarray,
    grid_spacing_mm: Sequence[float],
    grid_origin_mm: Optional[Sequence[float]] = None,
    tau_fwd: Optional[np.ndarray] = None,
    tau_inv: Optional[np.ndarray] = None,
    s_bar_matrix: Optional[np.ndarray] = None,
    containment_matrix: Optional[np.ndarray] = None,
    config: Optional[UOTTrackingConfig] = None,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Formulation 4A: Instance-level warped residual ground cost with bidirectional
    sliding-Laplacian kinematic trust `tau_ij`, patch/MIND/overlap similarity
    `s_bar_ij`, and compatible organ-compartment check:
      `C_inst_ij = d_pull(i, j) * (1 + w_R*(1 - tau_ij)) / max(1e-3, 1 - w_S*s_bar_ij) + eta*(1 - tau_ij)`
    """
    cfg = config or UOTTrackingConfig()
    M, N = len(src_instances), len(dst_instances)
    ndim = u_fwd_mm.shape[0]
    orig = tuple(0.0 for _ in range(ndim)) if grid_origin_mm is None else tuple(float(x) for x in grid_origin_mm)

    if M == 0 or N == 0:
        empty = np.zeros((M, N), dtype=np.float64)
        return empty, {"d_pull_mm": empty, "tau_ij": empty, "s_bar": empty}

    pts0 = np.array([inst.centroid_zyx_mm[:ndim] for inst in src_instances], dtype=np.float64)
    pts1 = np.array([inst.centroid_zyx_mm[:ndim] for inst in dst_instances], dtype=np.float64)

    u_at_src = _sample_field_at_points_mm(u_fwd_mm, pts0, grid_spacing_mm, orig)
    x_hat = pts0 + u_at_src  # (M, D)

    if tau_fwd is not None:
        t0 = np.clip(_sample_field_at_points_mm(tau_fwd, pts0, grid_spacing_mm, orig), 0.0, 1.0)
    else:
        t0 = np.ones(M, dtype=np.float64)

    if tau_inv is not None:
        t1 = np.clip(_sample_field_at_points_mm(tau_inv, pts1, grid_spacing_mm, orig), 0.0, 1.0)
        tau_ij = 0.5 * (t0[:, None] + t1[None, :])
    elif tau_fwd is not None:
        # When only forward kinematics are given (e.g. 2D analytical phantom), evaluate at src
        tau_ij = np.broadcast_to(t0[:, None], (M, N)).copy()
    else:
        tau_ij = np.ones((M, N), dtype=np.float64)

    s_bar = np.zeros((M, N), dtype=np.float64) if s_bar_matrix is None else np.clip(s_bar_matrix, 0.0, 1.0)
    cont = np.zeros((M, N), dtype=np.float64) if containment_matrix is None else np.clip(containment_matrix, 0.0, 1.0)

    diff = x_hat[:, None, :] - pts1[None, :, :]
    d_cent_mm = np.linalg.norm(diff, axis=-1)
    # When one lesion's advected mask is physically contained inside a broader target ROI
    # (e.g. focal PSMA-avid core inside whole-prostate MRI tumor), discount centroid offset smoothly
    d_eff_mm = d_cent_mm * (1.0 - 0.85 * cont)
    d_pull = (d_eff_mm / max(cfg.l_0_mm, 1e-6)) ** 2

    denom_sim = np.maximum(1e-3, 1.0 - cfg.w_S * s_bar)
    cost = d_pull * (1.0 + cfg.w_R * (1.0 - tau_ij)) / denom_sim + cfg.eta * (1.0 - tau_ij)

    if cfg.organ_mismatch_penalty > 0.0:
        for i, inst0 in enumerate(src_instances):
            c0 = inst0.organ_category
            if c0 == "unknown":
                continue
            for j, inst1 in enumerate(dst_instances):
                c1 = inst1.organ_category
                if c1 != "unknown" and c0 != c1 and cont[i, j] == 0.0:
                    cost[i, j] += cfg.organ_mismatch_penalty

    return cost, {"d_pull_mm": d_eff_mm, "tau_ij": tau_ij, "s_bar": s_bar, "u_at_src_mm": u_at_src}


def build_varadhan_laplacian_matrix(
    u_mm: np.ndarray,
    tau_slide: np.ndarray,
    spacing_mm: Sequence[float],
    l_ref_mm: float = 6.0,
    gamma_cond: float = 1.2,
    sigma_shear_mm: float = 13.0,
) -> sp_sparse.csc_matrix:
    """
    Construct the sparse symmetric positive-semidefinite Registration-Weighted
    Graph Laplacian `L_K` on a 2D (4-connected) or 3D (6-connected) grid with
    anisotropic conductivity `K_dd(x) = 1 + gamma * tau_slide(x) * u_d(x)^2 / l_ref^2`
    and tangential shear barrier `b_pq = exp(-||u_p - u_q||_2^2 / sigma_shear^2)`.
    """
    u = np.asarray(u_mm, dtype=np.float64)
    tau = np.asarray(tau_slide, dtype=np.float64)
    ndim = u.shape[0]
    shape = u.shape[1:]
    n_nodes = int(np.prod(shape))
    sp = [float(s) for s in spacing_mm]
    inv_lref2 = 1.0 / max(l_ref_mm * l_ref_mm, 1e-8)
    use_barrier = sigma_shear_mm is not None and sigma_shear_mm < 1e6
    inv_shear2 = 1.0 / max(sigma_shear_mm * sigma_shear_mm, 1e-8) if use_barrier else 0.0

    node_ids = np.arange(n_nodes, dtype=np.int32).reshape(shape)
    rows_list = []
    cols_list = []
    vals_list = []
    diag = np.zeros(n_nodes, dtype=np.float64)

    for ax in range(ndim):
        k_dd = 1.0 + gamma_cond * tau * (u[ax] * u[ax]) * inv_lref2
        sl_p = [slice(None)] * ndim
        sl_q = [slice(None)] * ndim
        sl_p[ax] = slice(0, shape[ax] - 1)
        sl_q[ax] = slice(1, shape[ax])
        sl_p_t = tuple(sl_p)
        sl_q_t = tuple(sl_q)

        p = node_ids[sl_p_t].ravel()
        q = node_ids[sl_q_t].ravel()

        if use_barrier:
            du2 = np.zeros(p.shape, dtype=np.float64)
            for c in range(ndim):
                diff_c = (u[c][sl_p_t] - u[c][sl_q_t]).ravel()
                du2 += diff_c * diff_c
            b_pq = np.exp(-np.clip(du2 * inv_shear2, 0.0, 50.0))
        else:
            b_pq = 1.0

        w_pq = b_pq * 0.5 * (k_dd[sl_p_t].ravel() + k_dd[sl_q_t].ravel()) / max(sp[ax] * sp[ax], 1e-8)
        rows_list.extend([p, q])
        cols_list.extend([q, p])
        vals_list.extend([-w_pq, -w_pq])
        np.add.at(diag, p, w_pq)
        np.add.at(diag, q, w_pq)

    all_idx = np.arange(n_nodes, dtype=np.int32)
    rows = np.concatenate(rows_list + [all_idx])
    cols = np.concatenate(cols_list + [all_idx])
    vals = np.concatenate(vals_list + [diag])
    return sp_sparse.coo_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes)).tocsc()


def _solve_spd_multi_rhs_pcg(
    A_csr: sp_sparse.csr_matrix,
    src_nodes: Sequence[int],
    rtol: float = 1e-11,
    max_iter: int = 180,
) -> np.ndarray:
    """
    Solve symmetric positive-definite system `A X = E_{src_nodes}` simultaneously
    for all `K = len(src_nodes)` point-impulse columns via vectorized Jacobi-PCG,
    avoiding O(N^6) 3D sparse LU fill-in while converging to machine accuracy in ~35 SpMMs.
    """
    n_nodes = A_csr.shape[0]
    K = len(src_nodes)
    X = np.zeros((n_nodes, K), dtype=np.float64)
    if K == 0:
        return X

    R = np.zeros((n_nodes, K), dtype=np.float64)
    for col_i, s_node in enumerate(src_nodes):
        R[int(s_node), col_i] = 1.0

    inv_diag = 1.0 / np.maximum(A_csr.diagonal(), 1e-12)
    Z = inv_diag[:, None] * R
    P = Z.copy()
    rz_old = np.sum(R * Z, axis=0)  # (K,)
    b_norm = np.ones(K, dtype=np.float64)

    for _ in range(max_iter):
        AP = A_csr.dot(P)
        denom = np.maximum(np.sum(P * AP, axis=0), 1e-300)
        alpha = rz_old / denom
        X += P * alpha[None, :]
        R -= AP * alpha[None, :]
        res_norm = np.linalg.norm(R, axis=0)
        if float(np.max(res_norm / b_norm)) <= rtol:
            break
        Z = inv_diag[:, None] * R
        rz_new = np.sum(R * Z, axis=0)
        beta = rz_new / np.maximum(rz_old, 1e-300)
        P = Z + P * beta[None, :]
        rz_old = rz_new

    return X


def build_cost_matrix_4b(
    src_points_mm: np.ndarray,
    dst_points_mm: np.ndarray,
    u_fwd_mm: np.ndarray,
    tau_slide: np.ndarray,
    grid_spacing_mm: Sequence[float],
    grid_origin_mm: Optional[Sequence[float]] = None,
    config: Optional[UOTTrackingConfig] = None,
    diffusion_time_mm2: Optional[float] = None,
    exact_grid: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Formulation 4B: Manifold geodesic ground cost via Registration-Weighted Graph
    Laplacian `L_K` and Varadhan's short-time heat-kernel relation:
      `(I + t L_K) h^(i) = delta_{x_i}`,
      `d_K(x_i, y_j) = sqrt(max(0, -4 t log(h^(i)(y_j) / h^(i)(x_i))))`.
    Returns `(cost_4b, d_varadhan_mm)` of shape `(M, N)`.
    """
    cfg = config or UOTTrackingConfig()
    M = src_points_mm.shape[0]
    N = dst_points_mm.shape[0]
    if M == 0 or N == 0:
        empty = np.zeros((M, N), dtype=np.float64)
        return empty, empty

    ndim = u_fwd_mm.shape[0]
    sp_in = np.asarray(grid_spacing_mm, dtype=np.float64)
    orig_in = np.zeros(ndim, dtype=np.float64) if grid_origin_mm is None else np.asarray(grid_origin_mm, dtype=np.float64)
    in_shape = u_fwd_mm.shape[1:]

    # Crop & coarsen on large 3D grids so SuperLU factorization takes < 0.3 s
    if exact_grid or int(np.prod(in_shape)) <= cfg.varadhan_max_nodes:
        u_work = u_fwd_mm.astype(np.float64)
        tau_work = tau_slide.astype(np.float64)
        sp_work = tuple(float(x) for x in sp_in)
        orig_work = orig_in.copy()
    else:
        all_pts = np.vstack([src_points_mm[:, :ndim], dst_points_mm[:, :ndim]])
        p_min = np.min(all_pts, axis=0) - cfg.varadhan_pad_mm
        p_max = np.max(all_pts, axis=0) + cfg.varadhan_pad_mm
        grid_max = orig_in + (np.array(in_shape, dtype=np.float64) - 1.0) * sp_in
        p_min = np.maximum(orig_in, p_min)
        p_max = np.minimum(grid_max, p_max)
        ext = np.maximum(p_max - p_min, sp_in * 4.0)

        target_sp = max(cfg.varadhan_grid_mm, float(np.min(sp_in)))
        # Ensure node count stays <= varadhan_max_nodes
        est_nodes = float(np.prod(np.maximum(4.0, ext / target_sp + 1.0)))
        if est_nodes > cfg.varadhan_max_nodes:
            target_sp *= (est_nodes / float(cfg.varadhan_max_nodes)) ** (1.0 / float(ndim))

        w_shape = tuple(max(6, int(round(ext[d] / target_sp)) + 1) for d in range(ndim))
        sp_work = tuple(float(ext[d] / max(w_shape[d] - 1, 1)) for d in range(ndim))
        orig_work = p_min.copy()

        axes = [
            (orig_work[d] + np.arange(w_shape[d], dtype=np.float64) * sp_work[d] - orig_in[d]) / max(sp_in[d], 1e-6)
            for d in range(ndim)
        ]
        grids = np.meshgrid(*axes, indexing="ij")
        coords = np.stack(grids, axis=0)
        u_work = np.stack(
            [ndi.map_coordinates(u_fwd_mm[c].astype(np.float64), coords, order=1, mode="nearest") for c in range(ndim)],
            axis=0,
        )
        tau_work = np.clip(
            ndi.map_coordinates(tau_slide.astype(np.float64), coords, order=1, mode="nearest"),
            0.0,
            1.0,
        )

    w_shape = u_work.shape[1:]
    n_nodes = int(np.prod(w_shape))
    t_diff = (
        float(diffusion_time_mm2)
        if diffusion_time_mm2 is not None
        else float((2.5 * max(sp_work)) ** 2)
    )

    L_K = build_varadhan_laplacian_matrix(
        u_work,
        tau_work,
        sp_work,
        l_ref_mm=cfg.l_ref_mm,
        gamma_cond=cfg.gamma_cond,
        sigma_shear_mm=cfg.sigma_shear_mm,
    )
    A = sp_sparse.eye(n_nodes, format="csc", dtype=np.float64) + t_diff * L_K

    def _pt_to_flat_idx(pts: np.ndarray) -> np.ndarray:
        idx_per_dim = [
            np.clip(
                np.round((pts[:, d] - orig_work[d]) / max(sp_work[d], 1e-6)).astype(np.int64),
                0,
                w_shape[d] - 1,
            )
            for d in range(ndim)
        ]
        return np.ravel_multi_index(tuple(idx_per_dim), w_shape)

    src_flat = _pt_to_flat_idx(src_points_mm[:, :ndim])
    dst_flat = _pt_to_flat_idx(dst_points_mm[:, :ndim])

    # Deduplicate source grid nodes when two lesions map to the same coarse node
    unique_src_nodes = sorted(set(int(x) for x in src_flat))
    h_cache: Dict[int, np.ndarray] = {}
    if n_nodes <= 6000:
        solve_A = sp_linalg.factorized(A)
        rhs = np.zeros(n_nodes, dtype=np.float64)
        for s_node in unique_src_nodes:
            rhs[s_node] = 1.0
            h_sol = solve_A(rhs)
            rhs[s_node] = 0.0
            h_cache[s_node] = np.maximum(h_sol, 1e-300)
    else:
        H_mat = _solve_spd_multi_rhs_pcg(A.tocsr(), unique_src_nodes)
        for col_i, s_node in enumerate(unique_src_nodes):
            h_cache[s_node] = np.maximum(H_mat[:, col_i], 1e-300)

    d_varadhan = np.zeros((M, N), dtype=np.float64)
    for i in range(M):
        s_node = int(src_flat[i])
        h_vec = h_cache[s_node]
        h_self = max(float(h_vec[s_node]), 1e-300)
        ratios = np.clip(h_vec[dst_flat] / h_self, 1e-300, 1.0)
        d_varadhan[i, :] = np.sqrt(np.maximum(0.0, -4.0 * t_diff * np.log(ratios)))

    cost_4b = (d_varadhan / max(cfg.l_0_mm, 1e-6)) ** 2
    return cost_4b, d_varadhan


def build_cost_matrix_hybrid(
    cost_4a: np.ndarray,
    cost_4b: np.ndarray,
    alpha_4b: float = 0.25,
) -> np.ndarray:
    """
    Blend Formulation 4A (advected residual + appearance/overlap + trust) with
    Formulation 4B (anisotropic Varadhan geodesic pullback absorbing under-registered
    stream motion). Uses `min(cost_4a, (1 - alpha)*cost_4a + alpha*cost_4b)` when
    4B discovers a cheaper stream-aligned corridor while respecting 4B shear barriers.
    """
    a = float(np.clip(alpha_4b, 0.0, 1.0))
    return (1.0 - a) * cost_4a + a * cost_4b


# =============================================================================
# Step 5: Asymmetric Marginal Calibration, Log-Sinkhorn & FUGW Solvers
# =============================================================================

def calibrate_asymmetric_marginals(
    src_instances: Sequence[LesionInstance],
    dst_instances: Sequence[LesionInstance],
    src_modality: str = "PET",
    dst_modality: str = "PET",
    config: Optional[UOTTrackingConfig] = None,
) -> Tuple[float, float, float]:
    """
    Calibrate KL marginal relaxation weights `(lam, mu, rho_vol)` from global
    tumor burden ratio `rho_vol = sum(vol_1) / sum(vol_0)` and structural-vs-functional
    modality asymmetry (`CT/MRI` vs `PET/SPECT`).
    """
    cfg = config or UOTTrackingConfig()
    v0 = float(sum(inst.volume_mm3 for inst in src_instances))
    v1 = float(sum(inst.volume_mm3 for inst in dst_instances))
    rho_vol = (v1 / max(v0, 1e-3)) if (v0 > 0 and v1 > 0) else 1.0

    if cfg.lam_override is not None and cfg.mu_override is not None:
        return float(cfg.lam_override), float(cfg.mu_override), float(rho_vol)

    lam = float(cfg.rho_base)
    mu = float(cfg.rho_base)

    # Burden adaptation (Qahqaie et al.): progression (rho_vol > 1) lowers mu so new
    # metastases enter without forcing artificial splits; response (rho_vol < 1) lowers lam
    if len(src_instances) > 0 and len(dst_instances) > 0:
        clamped_ratio = float(np.clip(rho_vol, 0.25, 4.0))
        burden_scale = clamped_ratio ** 0.20
        lam *= burden_scale
        mu /= burden_scale

    # Cross-modal structural vs functional asymmetry
    s_mod = src_modality.upper()
    d_mod = dst_modality.upper()
    if s_mod == "CT" and d_mod in FUNCTIONAL_MODALITIES:
        # Treated necrotic CT masses can persist without PET uptake -> lam_CT < mu_PET
        lam *= 0.70
        mu *= 1.30
    elif s_mod in FUNCTIONAL_MODALITIES and d_mod == "CT":
        lam *= 1.30
        mu *= 0.70
    elif s_mod in ("PET", "CT", "SPECT") and d_mod in MRI_MODALITIES:
        # Whole-body PET/CT vs focal pelvic MRI: extraprostatic PET lesions outside MRI
        # target go unmatched at low cost while MRI target links strongly
        lam *= 0.80
        mu *= 1.30
    elif s_mod in MRI_MODALITIES and d_mod in ("PET", "CT", "SPECT"):
        lam *= 1.30
        mu *= 0.80

    if cfg.lam_override is not None:
        lam = float(cfg.lam_override)
    if cfg.mu_override is not None:
        mu = float(cfg.mu_override)

    return float(lam), float(mu), float(rho_vol)


def solve_uot_sinkhorn_log(
    a: np.ndarray,
    b: np.ndarray,
    cost_matrix: np.ndarray,
    lam: float = 2.0,
    mu: float = 2.0,
    eps: float = 0.1,
    max_iter: int = 500,
    tol: float = 1e-7,
) -> np.ndarray:
    """
    Exact log-domain stabilized generalized Sinkhorn solver for entropic KL-UOT:
      `min_{Gamma >= 0} <Gamma, C> + lam KL(Gamma 1 || a) + mu KL(Gamma^T 1 || b) - eps H(Gamma)`
    Handles `M = 0`, `N = 0`, and arbitrarily large costs without NaN/underflow.
    """
    a_vec = np.asarray(a, dtype=np.float64).ravel()
    b_vec = np.asarray(b, dtype=np.float64).ravel()
    M, N = a_vec.size, b_vec.size
    if M == 0 or N == 0:
        return np.zeros((M, N), dtype=np.float64)

    C = np.asarray(cost_matrix, dtype=np.float64)
    if C.shape != (M, N):
        raise ValueError(f"Cost shape {C.shape} does not match marginals ({M}, {N})")

    eps_safe = max(float(eps), 1e-6)
    f1 = float(lam) / (float(lam) + eps_safe)
    f2 = float(mu) / (float(mu) + eps_safe)

    log_a = np.log(np.maximum(a_vec, 1e-30))
    log_b = np.log(np.maximum(b_vec, 1e-30))
    log_K = -np.clip(C, -1e6, 1e6) / eps_safe

    log_u = np.zeros(M, dtype=np.float64)
    log_v = np.zeros(N, dtype=np.float64)

    for _ in range(max_iter):
        prev_u = log_u.copy()
        log_Kv = logsumexp(log_K + log_v[None, :], axis=1)
        log_u = f1 * (log_a - log_Kv)
        log_KTu = logsumexp(log_K.T + log_u[None, :], axis=1)
        log_v = f2 * (log_b - log_KTu)
        if float(np.max(np.abs(log_u - prev_u))) < tol:
            break

    log_gamma = np.clip(log_u[:, None] + log_K + log_v[None, :], -700.0, 70.0)
    gamma = np.exp(log_gamma)
    gamma[~np.isfinite(gamma)] = 0.0
    return gamma


def solve_fugw_plan(
    src_instances: Sequence[LesionInstance],
    dst_instances: Sequence[LesionInstance],
    lam: float = 2.0,
    mu: float = 2.0,
    eps: float = 0.1,
    alpha_fugw: float = 0.45,
    s_bar_matrix: Optional[np.ndarray] = None,
    config: Optional[UOTTrackingConfig] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fused Unbalanced Gromov-Wasserstein (FUGW) solver (Séjourné et al. / Thual et al.)
    combining intra-domain pairwise distance matrices `(D^(0), D^(1))` with a
    cross-domain feature dissimilarity matrix `F` via damped alternating log-Sinkhorn.
    Returns `(gamma, effective_cost)`.
    """
    cfg = config or UOTTrackingConfig()
    M, N = len(src_instances), len(dst_instances)
    if M == 0 or N == 0:
        empty = np.zeros((M, N), dtype=np.float64)
        return empty, empty

    a = np.array([inst.mass for inst in src_instances], dtype=np.float64)
    b = np.array([inst.mass for inst in dst_instances], dtype=np.float64)
    pts0 = np.array([inst.centroid_zyx_mm for inst in src_instances], dtype=np.float64)
    pts1 = np.array([inst.centroid_zyx_mm for inst in dst_instances], dtype=np.float64)

    D0_raw = np.linalg.norm(pts0[:, None, :] - pts0[None, :, :], axis=-1)
    D1_raw = np.linalg.norm(pts1[:, None, :] - pts1[None, :, :], axis=-1)
    nz_dists = np.concatenate([D0_raw[D0_raw > 0], D1_raw[D1_raw > 0]])
    d_scale = max(float(np.median(nz_dists)) if nz_dists.size > 0 else cfg.l_0_mm, cfg.l_0_mm, 10.0)
    D0 = D0_raw / d_scale
    D1 = D1_raw / d_scale

    # Relative cranio-caudal normalized position within each constellation (or shared frame)
    z0 = pts0[:, 0]
    z1 = pts1[:, 0]
    z_span = max(float(max(np.ptp(z0), np.ptp(z1))), 50.0)
    z0_rel = (z0 - float(np.mean(z0))) / z_span if M > 1 else np.zeros(M)
    z1_rel = (z1 - float(np.mean(z1))) / z_span if N > 1 else np.zeros(N)

    F_mat = np.zeros((M, N), dtype=np.float64)
    for i, inst0 in enumerate(src_instances):
        for j, inst1 in enumerate(dst_instances):
            rad_diff = abs(inst0.radius_mm - inst1.radius_mm) / max(inst0.radius_mm + inst1.radius_mm, 1e-3)
            vol_diff = 0.25 * abs(math.log((inst0.volume_mm3 + 1.0) / (inst1.volume_mm3 + 1.0)))
            z_diff = abs(float(z0_rel[i] - z1_rel[j])) if (M > 1 and N > 1) else 0.0
            org_pen = (
                1.5
                if (
                    inst0.organ_category != "unknown"
                    and inst1.organ_category != "unknown"
                    and inst0.organ_category != inst1.organ_category
                )
                else 0.0
            )
            sim_term = (1.0 - float(s_bar_matrix[i, j])) if s_bar_matrix is not None else 0.5
            F_mat[i, j] = 1.2 * rad_diff + vol_diff + 0.8 * z_diff + 0.8 * sim_term + org_pen

    gamma = solve_uot_sinkhorn_log(a, b, F_mat, lam=lam, mu=mu, eps=eps, max_iter=cfg.max_sinkhorn_iter, tol=cfg.sinkhorn_tol)
    alpha = float(np.clip(alpha_fugw, 0.0, 1.0)) if (M > 1 and N > 1) else 0.0
    C_eff = F_mat.copy()

    D0_sq = D0 * D0
    D1_sq = D1 * D1
    for _ in range(cfg.fugw_outer_iters):
        m_pi = float(np.sum(gamma))
        if m_pi < 1e-10 or alpha == 0.0:
            break
        row_marg = np.sum(gamma, axis=1)  # (M,)
        col_marg = np.sum(gamma, axis=0)  # (N,)
        L_gw = (D0_sq @ row_marg)[:, None] + (D1_sq @ col_marg)[None, :] - 2.0 * (D0 @ gamma @ D1.T)
        L_gw = np.maximum(0.0, L_gw) / m_pi
        C_eff = (1.0 - alpha) * F_mat + alpha * L_gw
        gamma_next = solve_uot_sinkhorn_log(
            a,
            b,
            C_eff,
            lam=lam,
            mu=mu,
            eps=eps,
            max_iter=cfg.max_sinkhorn_iter,
            tol=cfg.sinkhorn_tol,
        )
        diff_inf = float(np.max(np.abs(gamma_next - gamma)))
        gamma = 0.5 * gamma + 0.5 * gamma_next
        if diff_inf < 1e-6:
            break

    return gamma, C_eff


# =============================================================================
# Step 6: Lineage Pruning, Longitudinal/Cross-Modality Chaining & JSON Export
# =============================================================================

def prune_transport_plan_to_lineage(
    gamma: np.ndarray,
    cost_matrix: np.ndarray,
    src_instances: Sequence[LesionInstance],
    dst_instances: Sequence[LesionInstance],
    tau_row: float = 0.25,
    tau_col: float = 0.25,
    tau_min: float = 0.04,
    tau_ij_matrix: Optional[np.ndarray] = None,
    d_pull_mm_matrix: Optional[np.ndarray] = None,
    d_varadhan_mm_matrix: Optional[np.ndarray] = None,
    s_bar_matrix: Optional[np.ndarray] = None,
) -> Tuple[List[LineageEdge], Dict[str, str], Dict[str, str]]:
    """
    Prune continuous transport coupling `Gamma^*` via row-relative (`tau_row`),
    column-relative (`tau_col`), and minimum mass floor (`tau_min`) thresholds
    into discrete directed events (`CONT`, `DIS`, `APP`, `SPLIT`, `MERGE`).
    """
    M, N = len(src_instances), len(dst_instances)
    src_events: Dict[str, str] = {}
    dst_events: Dict[str, str] = {}

    if M == 0 or N == 0:
        for inst0 in src_instances:
            src_events[inst0.instance_id] = "DIS"
        for inst1 in dst_instances:
            dst_events[inst1.instance_id] = "APP"
        return [], src_events, dst_events

    row_max = np.max(gamma, axis=1, keepdims=True)
    col_max = np.max(gamma, axis=0, keepdims=True)
    a_masses = np.array([inst.mass for inst in src_instances], dtype=np.float64)[:, None]
    b_masses = np.array([inst.mass for inst in dst_instances], dtype=np.float64)[None, :]
    min_pair_mass = np.minimum(a_masses, b_masses)
    base_floor = np.minimum(tau_min, 0.35 * min_pair_mass)
    eff_floor = np.maximum(base_floor, 0.22 * min_pair_mass)

    adj = (
        (gamma >= tau_row * row_max)
        & (gamma >= tau_col * col_max)
        & (gamma >= np.maximum(eff_floor, 1e-8))
    )

    out_deg = np.sum(adj, axis=1)
    in_deg = np.sum(adj, axis=0)

    for i, inst0 in enumerate(src_instances):
        if out_deg[i] == 0:
            src_events[inst0.instance_id] = "DIS"
        elif out_deg[i] >= 2:
            src_events[inst0.instance_id] = "SPLIT"
        else:
            j_only = int(np.argmax(adj[i]))
            src_events[inst0.instance_id] = "MERGE" if in_deg[j_only] >= 2 else "CONT"

    for j, inst1 in enumerate(dst_instances):
        if in_deg[j] == 0:
            dst_events[inst1.instance_id] = "APP"
        elif in_deg[j] >= 2:
            dst_events[inst1.instance_id] = "MERGE"
        else:
            i_only = int(np.argmax(adj[:, j]))
            dst_events[inst1.instance_id] = "SPLIT" if out_deg[i_only] >= 2 else "CONT"

    edges: List[LineageEdge] = []
    for i, inst0 in enumerate(src_instances):
        for j, inst1 in enumerate(dst_instances):
            if not adj[i, j]:
                continue
            if out_deg[i] >= 2:
                ev = "SPLIT"
            elif in_deg[j] >= 2:
                ev = "MERGE"
            else:
                ev = "CONT"
            d_vol_pct = 100.0 * (inst1.volume_mm3 - inst0.volume_mm3) / max(inst0.volume_mm3, 1e-6)
            d_suv_pct = (
                100.0 * (inst1.suv_max - inst0.suv_max) / max(inst0.suv_max, 1e-6)
                if (inst0.suv_max > 0 and inst1.suv_max > 0)
                else None
            )
            edges.append(
                LineageEdge(
                    src_idx=i,
                    dst_idx=j,
                    src_instance_id=inst0.instance_id,
                    dst_instance_id=inst1.instance_id,
                    src_segment_int=inst0.segment_int,
                    dst_segment_int=inst1.segment_int,
                    event=ev,
                    transported_mass=float(gamma[i, j]),
                    cost=float(cost_matrix[i, j]),
                    tau_slide=float(tau_ij_matrix[i, j]) if tau_ij_matrix is not None else 1.0,
                    d_pull_mm=float(d_pull_mm_matrix[i, j]) if d_pull_mm_matrix is not None else 0.0,
                    d_varadhan_mm=float(d_varadhan_mm_matrix[i, j]) if d_varadhan_mm_matrix is not None else None,
                    similarity=float(s_bar_matrix[i, j]) if s_bar_matrix is not None else 0.0,
                    delta_vol_pct=float(d_vol_pct),
                    delta_suv_max_pct=float(d_suv_pct) if d_suv_pct is not None else None,
                )
            )

    return edges, src_events, dst_events


def track_pair_uot(
    src_study: StudyVolumeData,
    dst_study: StudyVolumeData,
    config: Optional[UOTTrackingConfig] = None,
    pair_category: str = "longitudinal",
    fallback_anatomy_study: Optional[StudyVolumeData] = None,
) -> PairTrackingResult:
    """Run full registration + sliding-Laplacian kinematics + UOT/FUGW tracking on a study pair."""
    cfg = config or UOTTrackingConfig()
    src_insts = src_study.instances
    dst_insts = dst_study.instances
    M, N = len(src_insts), len(dst_insts)

    pair_id = f"s{src_study.study_idx}({src_study.modality}_tp{src_study.tp})->s{dst_study.study_idx}({dst_study.modality}_tp{dst_study.tp})"
    lam, mu, rho_vol = calibrate_asymmetric_marginals(
        src_insts,
        dst_insts,
        src_modality=src_study.modality,
        dst_modality=dst_study.modality,
        config=cfg,
    )

    # Short-circuit empty scans cleanly without wasting GPU registration cycles
    if M == 0 or N == 0:
        empty = np.zeros((M, N), dtype=np.float64)
        edges, src_ev, dst_ev = prune_transport_plan_to_lineage(
            empty,
            empty,
            src_insts,
            dst_insts,
            tau_row=cfg.tau_row,
            tau_col=cfg.tau_col,
            tau_min=cfg.tau_min,
        )
        return PairTrackingResult(
            pair_id=pair_id,
            pair_category=pair_category,
            src_study_idx=src_study.study_idx,
            dst_study_idx=dst_study.study_idx,
            src_tp=src_study.tp,
            dst_tp=dst_study.tp,
            src_modality=src_study.modality,
            dst_modality=dst_study.modality,
            src_lesion_node=src_study.lesion_node_name,
            dst_lesion_node=dst_study.lesion_node_name,
            cost_mode_used=cfg.cost_mode,
            reg_backend_used="skipped_empty",
            reg_elapsed_s=0.0,
            lam=lam,
            mu=mu,
            rho_vol=rho_vol,
            mean_jacobian=1.0,
            folding_fraction=0.0,
            mean_tau_slide=1.0,
            cost_matrix=empty,
            gamma_matrix=empty,
            edges=edges,
            disappearing_ids=[inst.instance_id for inst in src_insts if src_ev.get(inst.instance_id) == "DIS"],
            appearing_ids=[inst.instance_id for inst in dst_insts if dst_ev.get(inst.instance_id) == "APP"],
            src_events=src_ev,
            dst_events=dst_ev,
        )

    cost_mode = cfg.cost_mode.lower()
    if cost_mode == "fugw":
        zeros_u = np.zeros((M, 3), dtype=np.float64)
        s_bar, _ = compute_appearance_similarity_matrix(
            src_insts, dst_insts, zeros_u, src_study=src_study, dst_study=dst_study, device=cfg.device
        )
        gamma, cost_mat = solve_fugw_plan(
            src_insts,
            dst_insts,
            lam=lam,
            mu=mu,
            eps=cfg.eps_sinkhorn,
            alpha_fugw=cfg.alpha_fugw,
            s_bar_matrix=s_bar,
            config=cfg,
        )
        edges, src_ev, dst_ev = prune_transport_plan_to_lineage(
            gamma,
            cost_mat,
            src_insts,
            dst_insts,
            tau_row=cfg.tau_row,
            tau_col=cfg.tau_col,
            tau_min=cfg.tau_min,
            s_bar_matrix=s_bar,
        )
        return PairTrackingResult(
            pair_id=pair_id,
            pair_category=pair_category,
            src_study_idx=src_study.study_idx,
            dst_study_idx=dst_study.study_idx,
            src_tp=src_study.tp,
            dst_tp=dst_study.tp,
            src_modality=src_study.modality,
            dst_modality=dst_study.modality,
            src_lesion_node=src_study.lesion_node_name,
            dst_lesion_node=dst_study.lesion_node_name,
            cost_mode_used="fugw",
            reg_backend_used="none(fugw)",
            reg_elapsed_s=0.0,
            lam=lam,
            mu=mu,
            rho_vol=rho_vol,
            mean_jacobian=1.0,
            folding_fraction=0.0,
            mean_tau_slide=1.0,
            cost_matrix=cost_mat,
            gamma_matrix=gamma,
            edges=edges,
            disappearing_ids=[inst.instance_id for inst in src_insts if src_ev.get(inst.instance_id) == "DIS"],
            appearing_ids=[inst.instance_id for inst in dst_insts if dst_ev.get(inst.instance_id) == "APP"],
            src_events=src_ev,
            dst_events=dst_ev,
        )

    # 1. Estimate dense 3D forward & inverse displacements
    disp_data = estimate_displacement_field(
        src_study.structural_vol,
        dst_study.structural_vol,
        spacing_zyx_mm=src_study.spacing_zyx_mm,
        origin_zyx_mm=src_study.origin_zyx_mm,
        src_modality=src_study.modality,
        dst_modality=dst_study.modality,
        config=cfg,
    )

    # 2. Forward & inverse physical kinematics + sliding trust
    src_anat_study = src_study if (src_study.anatomy_mask is not None and src_study.family != "MRI") else fallback_anatomy_study
    dst_anat_study = dst_study if (dst_study.anatomy_mask is not None and dst_study.family != "MRI") else src_anat_study

    kin_fwd = compute_kinematics_and_sliding_trust(
        disp_data.u_fwd_mm,
        spacing_mm=disp_data.grid_spacing_mm,
        origin_mm=disp_data.grid_origin_mm,
        anatomy_mask=src_anat_study.anatomy_mask if src_anat_study else None,
        anatomy_labels=src_anat_study.anatomy_labels if src_anat_study else None,
        anatomy_spacing_mm=src_anat_study.spacing_zyx_mm if src_anat_study else None,
        anatomy_origin_mm=src_anat_study.origin_zyx_mm if src_anat_study else None,
        fixed_image=src_study.structural_vol,
        fixed_spacing_mm=src_study.spacing_zyx_mm,
        fixed_origin_mm=src_study.origin_zyx_mm,
        l_w_mm=cfg.l_w_mm,
        beta_L=cfg.beta_L,
        beta_J=cfg.beta_J,
        eps_J=cfg.eps_J,
    )
    kin_inv = compute_kinematics_and_sliding_trust(
        disp_data.u_inv_mm,
        spacing_mm=disp_data.grid_spacing_mm,
        origin_mm=disp_data.grid_origin_mm,
        anatomy_mask=dst_anat_study.anatomy_mask if dst_anat_study else None,
        anatomy_labels=dst_anat_study.anatomy_labels if dst_anat_study else None,
        anatomy_spacing_mm=dst_anat_study.spacing_zyx_mm if dst_anat_study else None,
        anatomy_origin_mm=dst_anat_study.origin_zyx_mm if dst_anat_study else None,
        fixed_image=dst_study.structural_vol,
        fixed_spacing_mm=dst_study.spacing_zyx_mm,
        fixed_origin_mm=dst_study.origin_zyx_mm,
        l_w_mm=cfg.l_w_mm,
        beta_L=cfg.beta_L,
        beta_J=cfg.beta_J,
        eps_J=cfg.eps_J,
    )

    folding_frac = float(np.mean(kin_fwd.jacobian_det <= 0.0))
    mean_jac = float(np.mean(kin_fwd.jacobian_det))
    mean_tau = float(np.mean(kin_fwd.tau_slide))

    # Automatic FUGW fallback if registration catastrophically folded (>25% negative Jacobian)
    if folding_frac > 0.25 or not np.all(np.isfinite(disp_data.u_fwd_mm)):
        zeros_u = np.zeros((M, 3), dtype=np.float64)
        s_bar, _ = compute_appearance_similarity_matrix(
            src_insts, dst_insts, zeros_u, src_study=src_study, dst_study=dst_study, device=cfg.device
        )
        gamma, cost_mat = solve_fugw_plan(
            src_insts,
            dst_insts,
            lam=lam,
            mu=mu,
            eps=cfg.eps_sinkhorn,
            alpha_fugw=cfg.alpha_fugw,
            s_bar_matrix=s_bar,
            config=cfg,
        )
        edges, src_ev, dst_ev = prune_transport_plan_to_lineage(
            gamma,
            cost_mat,
            src_insts,
            dst_insts,
            tau_row=cfg.tau_row,
            tau_col=cfg.tau_col,
            tau_min=cfg.tau_min,
            s_bar_matrix=s_bar,
        )
        return PairTrackingResult(
            pair_id=pair_id,
            pair_category=pair_category,
            src_study_idx=src_study.study_idx,
            dst_study_idx=dst_study.study_idx,
            src_tp=src_study.tp,
            dst_tp=dst_study.tp,
            src_modality=src_study.modality,
            dst_modality=dst_study.modality,
            src_lesion_node=src_study.lesion_node_name,
            dst_lesion_node=dst_study.lesion_node_name,
            cost_mode_used="fugw_fallback",
            reg_backend_used=disp_data.backend_used,
            reg_elapsed_s=disp_data.elapsed_s,
            lam=lam,
            mu=mu,
            rho_vol=rho_vol,
            mean_jacobian=mean_jac,
            folding_fraction=folding_frac,
            mean_tau_slide=mean_tau,
            cost_matrix=cost_mat,
            gamma_matrix=gamma,
            edges=edges,
            disappearing_ids=[inst.instance_id for inst in src_insts if src_ev.get(inst.instance_id) == "DIS"],
            appearing_ids=[inst.instance_id for inst in dst_insts if dst_ev.get(inst.instance_id) == "APP"],
            src_events=src_ev,
            dst_events=dst_ev,
        )

    # 3. Compute appearance/overlap similarity & Formulation 4A / 4B / Hybrid cost
    pts0 = np.array([inst.centroid_zyx_mm for inst in src_insts], dtype=np.float64)
    pts1 = np.array([inst.centroid_zyx_mm for inst in dst_insts], dtype=np.float64)
    u_at_src = _sample_field_at_points_mm(disp_data.u_fwd_mm, pts0, disp_data.grid_spacing_mm, disp_data.grid_origin_mm)

    s_bar, containment = compute_appearance_similarity_matrix(
        src_insts,
        dst_insts,
        u_at_src,
        src_study=src_study,
        dst_study=dst_study,
        device=cfg.device,
    )

    cost_4a, diag_4a = build_cost_matrix_4a(
        src_insts,
        dst_insts,
        disp_data.u_fwd_mm,
        grid_spacing_mm=disp_data.grid_spacing_mm,
        grid_origin_mm=disp_data.grid_origin_mm,
        tau_fwd=kin_fwd.tau_slide,
        tau_inv=kin_inv.tau_slide,
        s_bar_matrix=s_bar,
        containment_matrix=containment,
        config=cfg,
    )

    d_varadhan: Optional[np.ndarray] = None
    if cost_mode in ("4b", "hybrid"):
        cost_4b, d_varadhan = build_cost_matrix_4b(
            pts0,
            pts1,
            disp_data.u_fwd_mm,
            kin_fwd.tau_slide,
            grid_spacing_mm=disp_data.grid_spacing_mm,
            grid_origin_mm=disp_data.grid_origin_mm,
            config=cfg,
        )
        # Discount Varadhan geodesic when direct voxel containment overlap exists
        cost_4b_adj = cost_4b * ((1.0 - 0.85 * containment) ** 2)
        if cost_mode == "4b":
            denom_sim = np.maximum(1e-3, 1.0 - cfg.w_S * s_bar)
            cost_mat = cost_4b_adj * (1.0 + cfg.w_R * (1.0 - diag_4a["tau_ij"])) / denom_sim + cfg.eta * (1.0 - diag_4a["tau_ij"])
        else:
            cost_mat = build_cost_matrix_hybrid(cost_4a, cost_4b_adj, alpha_4b=cfg.hybrid_alpha_4b)
    else:
        cost_mat = cost_4a

    # 4. Solve log-stabilized unbalanced Sinkhorn & prune lineage graph
    a_masses = np.array([inst.mass for inst in src_insts], dtype=np.float64)
    b_masses = np.array([inst.mass for inst in dst_insts], dtype=np.float64)
    gamma = solve_uot_sinkhorn_log(
        a_masses,
        b_masses,
        cost_mat,
        lam=lam,
        mu=mu,
        eps=cfg.eps_sinkhorn,
        max_iter=cfg.max_sinkhorn_iter,
        tol=cfg.sinkhorn_tol,
    )

    edges, src_ev, dst_ev = prune_transport_plan_to_lineage(
        gamma,
        cost_mat,
        src_insts,
        dst_insts,
        tau_row=cfg.tau_row,
        tau_col=cfg.tau_col,
        tau_min=cfg.tau_min,
        tau_ij_matrix=diag_4a["tau_ij"],
        d_pull_mm_matrix=diag_4a["d_pull_mm"],
        d_varadhan_mm_matrix=d_varadhan,
        s_bar_matrix=s_bar,
    )

    return PairTrackingResult(
        pair_id=pair_id,
        pair_category=pair_category,
        src_study_idx=src_study.study_idx,
        dst_study_idx=dst_study.study_idx,
        src_tp=src_study.tp,
        dst_tp=dst_study.tp,
        src_modality=src_study.modality,
        dst_modality=dst_study.modality,
        src_lesion_node=src_study.lesion_node_name,
        dst_lesion_node=dst_study.lesion_node_name,
        cost_mode_used=cost_mode,
        reg_backend_used=disp_data.backend_used,
        reg_elapsed_s=disp_data.elapsed_s,
        lam=lam,
        mu=mu,
        rho_vol=rho_vol,
        mean_jacobian=mean_jac,
        folding_fraction=folding_frac,
        mean_tau_slide=mean_tau,
        cost_matrix=cost_mat,
        gamma_matrix=gamma,
        edges=edges,
        disappearing_ids=[inst.instance_id for inst in src_insts if src_ev.get(inst.instance_id) == "DIS"],
        appearing_ids=[inst.instance_id for inst in dst_insts if dst_ev.get(inst.instance_id) == "APP"],
        src_events=src_ev,
        dst_events=dst_ev,
    )


def _mirror_mri_companion_result(
    ref_res: PairTrackingResult,
    src_study: StudyVolumeData,
    comp_study: StudyVolumeData,
) -> PairTrackingResult:
    """
    Mirror a primary `PET/CT -> T2 MRI` coupling onto co-registered companion MRI
    sequences (`ADC`, `DWI`, `T1`, `DCE`) sharing the same MRI exam segmentation.
    """
    pair_id = f"s{src_study.study_idx}({src_study.modality}_tp{src_study.tp})->s{comp_study.study_idx}({comp_study.modality}_tp{comp_study.tp})"
    comp_by_seg_cc = {(inst.segment_int, inst.cc_idx): (idx, inst) for idx, inst in enumerate(comp_study.instances)}
    mirrored_edges: List[LineageEdge] = []
    dst_events: Dict[str, str] = {}

    for e in ref_res.edges:
        ref_dst_inst_key = None
        for idx_c, inst_c in enumerate(comp_study.instances):
            if inst_c.segment_int == e.dst_segment_int and idx_c == e.dst_idx:
                ref_dst_inst_key = (idx_c, inst_c)
                break
        if ref_dst_inst_key is None:
            ref_dst_inst_key = comp_by_seg_cc.get((e.dst_segment_int, 1))
        if ref_dst_inst_key is None:
            continue
        dst_idx_new, dst_inst_new = ref_dst_inst_key
        mirrored_edges.append(
            dataclasses.replace(
                e,
                dst_idx=dst_idx_new,
                dst_instance_id=dst_inst_new.instance_id,
                dst_segment_int=dst_inst_new.segment_int,
            )
        )
        dst_events[dst_inst_new.instance_id] = e.event

    for inst_c in comp_study.instances:
        if inst_c.instance_id not in dst_events:
            dst_events[inst_c.instance_id] = "APP"

    return PairTrackingResult(
        pair_id=pair_id,
        pair_category="mri_companion_mirror",
        src_study_idx=src_study.study_idx,
        dst_study_idx=comp_study.study_idx,
        src_tp=src_study.tp,
        dst_tp=comp_study.tp,
        src_modality=src_study.modality,
        dst_modality=comp_study.modality,
        src_lesion_node=src_study.lesion_node_name,
        dst_lesion_node=comp_study.lesion_node_name,
        cost_mode_used=ref_res.cost_mode_used,
        reg_backend_used="mirrored_from_T2",
        reg_elapsed_s=0.0,
        lam=ref_res.lam,
        mu=ref_res.mu,
        rho_vol=ref_res.rho_vol,
        mean_jacobian=ref_res.mean_jacobian,
        folding_fraction=ref_res.folding_fraction,
        mean_tau_slide=ref_res.mean_tau_slide,
        cost_matrix=ref_res.cost_matrix.copy(),
        gamma_matrix=ref_res.gamma_matrix.copy(),
        edges=mirrored_edges,
        disappearing_ids=list(ref_res.disappearing_ids),
        appearing_ids=[inst.instance_id for inst in comp_study.instances if dst_events.get(inst.instance_id) == "APP"],
        src_events=dict(ref_res.src_events),
        dst_events=dst_events,
    )


def build_matches_json_from_lineage(
    studies: Sequence[StudyVolumeData],
    pair_results: Sequence[PairTrackingResult],
) -> List[Dict[str, Any]]:
    """
    Group connected lesion constellations across timepoints and modalities into
    `_meta_/matches.json` strictly matching `MedEye3d.LesionAssociation`'s schema:
      `[{name, raw_lesion: "Segment_<int>", node: "parent", group_id, lesion, volume_mm3, children: [...]}]`
    """
    # Collect unique segment-level entries keyed by (lesion_node_name, segment_int)
    KeyT = Tuple[str, int]
    seg_meta: Dict[KeyT, Dict[str, Any]] = {}
    for st in sorted(studies, key=lambda s: (s.tp, s.study_idx)):
        # Sum volume across CCs of the same integer segment
        vol_by_seg: Dict[int, float] = {}
        name_by_seg: Dict[int, str] = {}
        for inst in st.instances:
            vol_by_seg[inst.segment_int] = vol_by_seg.get(inst.segment_int, 0.0) + inst.volume_mm3
            if inst.segment_int not in name_by_seg:
                # Strip [CCk] suffix for segment-level display name
                name_by_seg[inst.segment_int] = re.sub(r"\s*\[CC\d+\]$", "", inst.display_name)
        for seg_int, vol_mm3 in sorted(vol_by_seg.items()):
            key = (st.lesion_node_name, int(seg_int))
            if key not in seg_meta:
                seg_meta[key] = {
                    "name": st.lesion_node_name,
                    "segment_int": int(seg_int),
                    "lesion": name_by_seg[seg_int],
                    "volume_mm3": round(float(vol_mm3), 2),
                    "order": (st.tp, 0 if st.family == "PET_CT" else (1 if st.family == "SPECT_CT" else 2), st.study_idx, int(seg_int)),
                }

    # Union-Find across all pruned edges
    parent_uf: Dict[KeyT, KeyT] = {k: k for k in seg_meta}

    def _find(x: KeyT) -> KeyT:
        while parent_uf[x] != x:
            parent_uf[x] = parent_uf[parent_uf[x]]
            x = parent_uf[x]
        return x

    def _union(a: KeyT, b: KeyT) -> None:
        ra, rb = _find(a), _find(b)
        if ra == rb:
            return
        if seg_meta[ra]["order"] <= seg_meta[rb]["order"]:
            parent_uf[rb] = ra
        else:
            parent_uf[ra] = rb

    edge_info_by_dst: Dict[KeyT, Dict[str, Any]] = {}
    for pres in pair_results:
        for e in pres.edges:
            k_src = (pres.src_lesion_node, int(e.src_segment_int))
            k_dst = (pres.dst_lesion_node, int(e.dst_segment_int))
            if k_src == k_dst or k_src not in seg_meta or k_dst not in seg_meta:
                continue
            _union(k_src, k_dst)
            mtype = f"UOT_{e.event}"
            prev = edge_info_by_dst.get(k_dst)
            if prev is None or e.transported_mass > prev["transported_mass"]:
                edge_info_by_dst[k_dst] = {
                    "match_type": mtype,
                    "transported_mass": round(float(e.transported_mass), 4),
                    "tau_slide": round(float(e.tau_slide), 4),
                }

    clusters: Dict[KeyT, List[KeyT]] = {}
    for k in seg_meta:
        root_k = _find(k)
        clusters.setdefault(root_k, []).append(k)

    ordered_roots = sorted(clusters.keys(), key=lambda rk: seg_meta[rk]["order"])
    matches_out: List[Dict[str, Any]] = []
    for gid, rk in enumerate(ordered_roots, start=1):
        members = sorted(clusters[rk], key=lambda mk: seg_meta[mk]["order"])
        p_key = members[0]
        p_info = seg_meta[p_key]
        children_out: List[Dict[str, Any]] = []
        for c_key in members[1:]:
            c_info = seg_meta[c_key]
            e_meta = edge_info_by_dst.get(c_key, {"match_type": "UOT_CONT", "transported_mass": 0.0, "tau_slide": 1.0})
            children_out.append(
                {
                    "name": c_info["name"],
                    "raw_lesion": f"Segment_{c_info['segment_int']}",
                    "node": "child",
                    "lesion": c_info["lesion"],
                    "volume_mm3": c_info["volume_mm3"],
                    "match_type": e_meta["match_type"],
                    "transported_mass": e_meta["transported_mass"],
                    "tau_slide": e_meta["tau_slide"],
                    "group_id": gid,
                }
            )
        matches_out.append(
            {
                "name": p_info["name"],
                "raw_lesion": f"Segment_{p_info['segment_int']}",
                "node": "parent",
                "lesion": p_info["lesion"],
                "volume_mm3": p_info["volume_mm3"],
                "group_id": gid,
                "children": children_out,
            }
        )

    return matches_out


def _serialize_tracking_report(
    h5_path: str,
    config: UOTTrackingConfig,
    studies: Sequence[StudyVolumeData],
    pair_results: Sequence[PairTrackingResult],
    matches_preview: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    event_totals = {"CONT": 0, "SPLIT": 0, "MERGE": 0, "DIS": 0, "APP": 0}
    for pr in pair_results:
        if pr.pair_category == "mri_companion_mirror":
            continue
        for ev in pr.src_events.values():
            if ev == "DIS":
                event_totals["DIS"] += 1
        for ev in pr.dst_events.values():
            if ev == "APP":
                event_totals["APP"] += 1
        for e in pr.edges:
            event_totals[e.event] = event_totals.get(e.event, 0) + 1

    return {
        "schema_version": "1.0",
        "tracker": "MedEye3d.UOTLesionTracker.PythonBaseline",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "h5_path": os.path.abspath(h5_path),
        "config": dataclasses.asdict(config),
        "summary_event_counts": event_totals,
        "match_groups_count": len(matches_preview),
        "studies": [
            {
                "study_idx": st.study_idx,
                "tp": st.tp,
                "group_name": st.group_name,
                "family": st.family,
                "modality": st.modality,
                "lesion_ds_name": st.lesion_ds_name,
                "lesion_node_name": st.lesion_node_name,
                "shape_zyx": list(st.shape_zyx),
                "spacing_zyx_mm": list(st.spacing_zyx_mm),
                "origin_zyx_mm": list(st.origin_zyx_mm),
                "excluded_physiological_lids": st.excluded_physiological_lids,
                "instance_count": len(st.instances),
                "instances": [
                    {
                        "instance_id": inst.instance_id,
                        "segment_int": inst.segment_int,
                        "cc_idx": inst.cc_idx,
                        "display_name": inst.display_name,
                        "voxel_count": inst.voxel_count,
                        "volume_mm3": round(inst.volume_mm3, 3),
                        "radius_mm": round(inst.radius_mm, 3),
                        "mass": round(inst.mass, 5),
                        "centroid_zyx_mm": [round(c, 3) for c in inst.centroid_zyx_mm],
                        "primary_organ": inst.primary_organ,
                        "organ_category": inst.organ_category,
                        "suv_max": round(inst.suv_max, 3),
                        "suv_mean": round(inst.suv_mean, 3),
                    }
                    for inst in st.instances
                ],
            }
            for st in studies
        ],
        "pairs": [
            {
                "pair_id": pr.pair_id,
                "pair_category": pr.pair_category,
                "src_study_idx": pr.src_study_idx,
                "dst_study_idx": pr.dst_study_idx,
                "src_tp": pr.src_tp,
                "dst_tp": pr.dst_tp,
                "src_modality": pr.src_modality,
                "dst_modality": pr.dst_modality,
                "src_lesion_node": pr.src_lesion_node,
                "dst_lesion_node": pr.dst_lesion_node,
                "cost_mode_used": pr.cost_mode_used,
                "reg_backend_used": pr.reg_backend_used,
                "reg_elapsed_s": round(pr.reg_elapsed_s, 4),
                "lam": round(pr.lam, 4),
                "mu": round(pr.mu, 4),
                "rho_vol": round(pr.rho_vol, 4),
                "mean_jacobian": round(pr.mean_jacobian, 4),
                "folding_fraction": round(pr.folding_fraction, 6),
                "mean_tau_slide": round(pr.mean_tau_slide, 4),
                "disappearing_ids": pr.disappearing_ids,
                "appearing_ids": pr.appearing_ids,
                "src_events": pr.src_events,
                "dst_events": pr.dst_events,
                "edges": [dataclasses.asdict(e) for e in pr.edges],
                "gamma_matrix": [[round(float(v), 6) for v in row] for row in pr.gamma_matrix],
                "cost_matrix": [[round(float(v), 5) for v in row] for row in pr.cost_matrix],
            }
            for pr in pair_results
        ],
    }


def track_hdf5_case(
    h5_path: str,
    config: Optional[UOTTrackingConfig] = None,
    dry_run: bool = False,
    write_matches: bool = False,
    output_json_path: Optional[str] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    End-to-end longitudinal and cross-modality UOT lesion tracking on an HDF5 archive:
      1. Chains consecutive `PET_CT` timepoints (`TP0 -> TP1 -> ...`, recording `DIS`
         at empty follow-up scans and bridging across empty scans if later active
         `PET_CT` scans exist).
      2. Chains consecutive `SPECT_CT` timepoints (`SPECT_0 -> SPECT_1 -> ...`) and
         cross-modal `PET_CT -> SPECT_CT` pairs at matched/nearest preceding TPs.
      3. Tracks cross-modal `PET_CT -> primary MRI (T2)` and mirrors couplings to
         co-registered companion MRI sequences (`ADC`, `DWI`, `T1`, `DCE`).
      4. Exports `_meta_/uot_lesion_tracking.json` (when not `dry_run`), optional
         `--output-json`, and optional `--write-matches` with automatic backup to
         `_meta_/matches_pre_uot_backup.json`.
    """
    cfg = config or UOTTrackingConfig()
    studies = load_hdf5_studies(h5_path, config=cfg, load_volumes=True)
    baseline_study = next((s for s in studies if s.study_idx == 0), studies[0] if studies else None)

    if verbose:
        print(f"[UOT] Loaded {len(studies)} studies from {h5_path}")
        for st in studies:
            excl_note = f" (filtered physio lids={st.excluded_physiological_lids})" if st.excluded_physiological_lids else ""
            print(
                f"  [Study {st.study_idx}] grp={st.group_name} tp={st.tp} family={st.family} "
                f"mod={st.modality} node={st.lesion_node_name} sp_zyx={tuple(round(x,3) for x in st.spacing_zyx_mm)} "
                f"instances={len(st.instances)}{excl_note}"
            )

    pet_studies = sorted([s for s in studies if s.family == "PET_CT"], key=lambda s: (s.tp, s.study_idx))
    spect_studies = sorted([s for s in studies if s.family == "SPECT_CT"], key=lambda s: (s.tp, s.study_idx))
    mri_studies = sorted([s for s in studies if s.family == "MRI"], key=lambda s: (s.tp, s.study_idx))

    pair_results: List[PairTrackingResult] = []

    # 1. Longitudinal PET_CT chain
    last_nonempty_pet: Optional[StudyVolumeData] = None
    for idx in range(len(pet_studies)):
        cur_s = pet_studies[idx]
        if idx > 0:
            prev_s = pet_studies[idx - 1]
            res = track_pair_uot(
                prev_s,
                cur_s,
                config=cfg,
                pair_category="longitudinal",
                fallback_anatomy_study=baseline_study,
            )
            pair_results.append(res)
            # If prev_s was an empty intermediate scan, also bridge from last_nonempty_pet
            if len(prev_s.instances) == 0 and len(cur_s.instances) > 0 and last_nonempty_pet is not None:
                bridge_res = track_pair_uot(
                    last_nonempty_pet,
                    cur_s,
                    config=cfg,
                    pair_category="longitudinal_bridge",
                    fallback_anatomy_study=baseline_study,
                )
                pair_results.append(bridge_res)
        if len(cur_s.instances) > 0:
            last_nonempty_pet = cur_s

    # 2. Longitudinal SPECT_CT chain
    for idx in range(1, len(spect_studies)):
        res = track_pair_uot(
            spect_studies[idx - 1],
            spect_studies[idx],
            config=cfg,
            pair_category="longitudinal_spect",
            fallback_anatomy_study=baseline_study,
        )
        pair_results.append(res)

    # 3. Cross-modality PET_CT -> SPECT_CT pairs at matched / nearest preceding TP
    if pet_studies and spect_studies:
        for sp_s in spect_studies:
            exact = [p for p in pet_studies if p.tp == sp_s.tp]
            if exact:
                pet_ref = exact[0]
            else:
                preceding = [p for p in pet_studies if p.tp <= sp_s.tp]
                pet_ref = preceding[-1] if preceding else pet_studies[0]
            res = track_pair_uot(
                pet_ref,
                sp_s,
                config=cfg,
                pair_category="cross_modality_spect",
                fallback_anatomy_study=baseline_study,
            )
            pair_results.append(res)

    # 4. Cross-modality PET_CT -> MRI (primary T2 + companion sequences ADC/DWI/T1/DCE)
    if pet_studies and mri_studies:
        nonempty_pet = [p for p in pet_studies if len(p.instances) > 0]
        pet_for_mri = nonempty_pet[-1] if nonempty_pet else pet_studies[0]
        t2_cands = [m for m in mri_studies if m.modality == "T2"]
        primary_mri = t2_cands[0] if t2_cands else mri_studies[0]

        mri_res = track_pair_uot(
            pet_for_mri,
            primary_mri,
            config=cfg,
            pair_category="cross_modality_mri",
            fallback_anatomy_study=baseline_study,
        )
        pair_results.append(mri_res)

        for comp_mri in mri_studies:
            if comp_mri.study_idx == primary_mri.study_idx:
                continue
            pair_results.append(_mirror_mri_companion_result(mri_res, pet_for_mri, comp_mri))

    matches_json = build_matches_json_from_lineage(studies, pair_results)
    report = _serialize_tracking_report(h5_path, cfg, studies, pair_results, matches_json)
    report["matches_preview"] = matches_json

    if verbose:
        for pr in pair_results:
            print(
                f"  [Pair {pr.pair_id}] cat={pr.pair_category} reg={pr.reg_backend_used} ({pr.reg_elapsed_s:.2f}s) "
                f"cost={pr.cost_mode_used} lam={pr.lam:.2f} mu={pr.mu:.2f} J_mean={pr.mean_jacobian:.3f} "
                f"tau_mean={pr.mean_tau_slide:.3f} edges={len(pr.edges)} DIS={len(pr.disappearing_ids)} APP={len(pr.appearing_ids)}"
            )
            for e in pr.edges:
                print(
                    f"    {e.event}: seg {e.src_segment_int} -> seg {e.dst_segment_int} "
                    f"(gamma={e.transported_mass:.3f}, C={e.cost:.3f}, d_pull={e.d_pull_mm:.1f}mm, "
                    f"tau={e.tau_slide:.3f}, sim={e.similarity:.3f})"
                )

    if output_json_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_json_path)), exist_ok=True)
        with open(output_json_path, "w", encoding="utf-8") as fp:
            json.dump(report, fp, indent=2, ensure_ascii=False)
        if verbose:
            print(f"[UOT] Wrote external JSON report: {output_json_path}")

    if not dry_run:
        with h5py.File(h5_path, "r+") as f:
            meta = f.require_group("_meta_")
            report_to_store = {k: v for k, v in report.items() if k != "matches_preview"}
            _write_h5_json(meta, "uot_lesion_tracking.json", report_to_store, indent=2)
            if verbose:
                print(f"[UOT] Saved _meta_/uot_lesion_tracking.json in {h5_path}")

            if write_matches:
                if "matches.json" in meta:
                    prior_matches = _decode_h5_json(meta, "matches.json")
                    if prior_matches is not None:
                        _write_h5_json(meta, "matches_pre_uot_backup.json", prior_matches, indent=2)
                        if verbose:
                            print("[UOT] Backed up existing _meta_/matches.json -> _meta_/matches_pre_uot_backup.json")
                _write_h5_json(meta, "matches.json", matches_json, indent=2)
                if verbose:
                    print(f"[UOT] Wrote {len(matches_json)} match groups to _meta_/matches.json")

    return report


# =============================================================================
# Step 7: Worked 2D Diaphragm Excursion Phantom Verification
# =============================================================================

def run_diaphragm_phantom_verification(verbose: bool = False) -> Dict[str, Any]:
    """
    Execute Step 7 of `docs/lesion_tracking_ubalanced_OT.md` on the 51x41 (2.0 mm)
    2D diaphragm excursion phantom and verify all differential, UOT, and Varadhan
    geodesic invariants quantitatively.
    """
    Nz, Nx = 51, 41
    dz, dx = 2.0, 2.0
    z_grid = np.linspace(0.0, 100.0, Nz)[:, None]
    x_grid = np.linspace(0.0, 80.0, Nx)[None, :]

    x_slide = 24.0
    uz = np.where(x_grid < x_slide, 0.5, 26.0 - 0.04 * (z_grid - 50.0))
    ux = np.where(x_grid < x_slide, 0.0, 1.5 * np.sin(np.pi * z_grid / 100.0))
    u_2d = np.stack([uz, ux], axis=0)  # (2, 51, 41)
    organ_mask = (x_grid >= x_slide) * np.ones((Nz, Nx), dtype=bool)

    kin_slide = compute_kinematics_and_sliding_trust(
        u_2d,
        spacing_mm=(dz, dx),
        origin_mm=(0.0, 0.0),
        sliding_cavity_masks=[organ_mask],
        l_w_mm=4.0,
        beta_L=2.0,
        beta_J=1.0,
        use_isotropic_laplacian_in_trust=False,
    )
    kin_iso = compute_kinematics_and_sliding_trust(
        u_2d,
        spacing_mm=(dz, dx),
        origin_mm=(0.0, 0.0),
        sliding_cavity_masks=[organ_mask],
        l_w_mm=4.0,
        beta_L=2.0,
        beta_J=1.0,
        use_isotropic_laplacian_in_trust=True,
    )

    # Grid indices: (50, 50) -> [25, 25], (50, 24) -> [25, 12], (50, 26) -> [25, 13]
    j_interior = float(kin_slide.jacobian_det[25, 25])
    lap_interior = float(kin_slide.laplacian_iso_norm[25, 25])
    lap_pleura_iso = float(kin_slide.laplacian_iso_norm[25, 12])
    lap_pleura_slide = float(kin_slide.laplacian_slide_norm[25, 12])
    lap_subpleura_iso = float(kin_slide.laplacian_iso_norm[25, 13])
    lap_subpleura_slide = float(kin_slide.laplacian_slide_norm[25, 13])

    # Baseline L0 and Follow-up T1 phantom lesions
    src_specs = [
        ("L0_0", 1, (40.0, 50.0), 1.00),
        ("L0_1", 2, (50.0, 26.0), 0.80),
        ("L0_2", 3, (45.0, 14.0), 0.60),
    ]
    dst_specs = [
        ("T1_0", 1, (66.4, 51.4), 1.35),
        ("T1_1", 2, (74.0, 27.0), 0.45),
        ("T1_2", 3, (78.0, 28.0), 0.40),
        ("T1_3", 4, (70.0, 14.0), 0.50),
    ]

    def _mk_insts(specs: List[Tuple[str, int, Tuple[float, float], float]], tp_i: int) -> List[LesionInstance]:
        out = []
        for nm, sid, c_zx, m_val in specs:
            vol_mm3 = (m_val ** 1.5) * 1000.0
            comp_cat = "liver" if c_zx[1] >= x_slide else "soft_tissue"
            out.append(
                LesionInstance(
                    instance_id=nm,
                    study_idx=tp_i,
                    tp=tp_i,
                    modality="CT",
                    lesion_node_name=f"Phantom_{tp_i}",
                    segment_int=sid,
                    cc_idx=1,
                    display_name=nm,
                    voxel_count=10,
                    volume_mm3=vol_mm3,
                    radius_mm=float(math.sqrt(vol_mm3 / math.pi)),
                    mass=m_val,
                    centroid_zyx_mm=c_zx,
                    centroid_vox_zyx=(c_zx[0] / dz, c_zx[1] / dx),
                    bbox_zyx=(0, 1, 0, 1),
                    primary_organ=comp_cat,
                    organ_category=comp_cat,
                    local_mask=None,
                )
            )
        return out

    src_insts = _mk_insts(src_specs, 0)
    dst_insts = _mk_insts(dst_specs, 1)
    a = np.array([inst.mass for inst in src_insts], dtype=np.float64)
    b = np.array([inst.mass for inst in dst_insts], dtype=np.float64)

    phantom_cfg = UOTTrackingConfig(
        l_0_mm=10.0,
        w_R=2.0,
        w_S=0.0,
        eta=2.0,
        organ_mismatch_penalty=2.5,
        rho_base=2.0,
        lam_override=2.0,
        mu_override=2.0,
        eps_sinkhorn=0.1,
        tau_row=0.25,
        tau_col=0.25,
        tau_min=0.15,
        l_ref_mm=6.0,
        gamma_cond=1.2,
        sigma_shear_mm=13.0,
    )

    # 1. Naive Euclidean UOT (u = 0, tau = 1, pure Euclidean without compartment barrier)
    naive_cfg = dataclasses.replace(phantom_cfg, organ_mismatch_penalty=0.0)
    C_naive, _ = build_cost_matrix_4a(
        src_insts,
        dst_insts,
        np.zeros_like(u_2d),
        grid_spacing_mm=(dz, dx),
        tau_fwd=np.ones((Nz, Nx)),
        config=naive_cfg,
    )
    G_naive = solve_uot_sinkhorn_log(a, b, C_naive, lam=2.0, mu=2.0, eps=0.1)
    _, naive_src_ev, naive_dst_ev = prune_transport_plan_to_lineage(
        G_naive, C_naive, src_insts, dst_insts, tau_row=0.25, tau_col=0.25, tau_min=0.15
    )

    # 2. Isotropic-Laplacian Warped UOT
    C_iso, _ = build_cost_matrix_4a(
        src_insts,
        dst_insts,
        u_2d,
        grid_spacing_mm=(dz, dx),
        tau_fwd=kin_iso.tau_slide,
        config=phantom_cfg,
    )
    G_iso = solve_uot_sinkhorn_log(a, b, C_iso, lam=2.0, mu=2.0, eps=0.1)

    # 3. Sliding-Laplacian Warped UOT (Formulation 4A)
    C_slide, diag_slide = build_cost_matrix_4a(
        src_insts,
        dst_insts,
        u_2d,
        grid_spacing_mm=(dz, dx),
        tau_fwd=kin_slide.tau_slide,
        config=phantom_cfg,
    )
    G_slide = solve_uot_sinkhorn_log(a, b, C_slide, lam=2.0, mu=2.0, eps=0.1)
    edges_slide, slide_src_ev, slide_dst_ev = prune_transport_plan_to_lineage(
        G_slide,
        C_slide,
        src_insts,
        dst_insts,
        tau_row=0.25,
        tau_col=0.25,
        tau_min=0.15,
        tau_ij_matrix=diag_slide["tau_ij"],
        d_pull_mm_matrix=diag_slide["d_pull_mm"],
    )

    # 4. Formulation 4B Varadhan anisotropic heat-kernel geodesics (t = 16.0 mm^2)
    probe_src = np.array([[40.0, 50.0], [45.0, 14.0], [50.0, 16.0]], dtype=np.float64)
    probe_dst = np.array([[66.0, 52.0], [70.0, 14.0], [50.0, 32.0]], dtype=np.float64)

    iso_cfg = dataclasses.replace(phantom_cfg, gamma_cond=0.0, sigma_shear_mm=1e9)
    _, d_var_iso = build_cost_matrix_4b(
        probe_src,
        probe_dst,
        np.zeros_like(u_2d),
        np.ones((Nz, Nx), dtype=np.float32),
        grid_spacing_mm=(dz, dx),
        config=iso_cfg,
        diffusion_time_mm2=16.0,
        exact_grid=True,
    )
    _, d_var_aniso = build_cost_matrix_4b(
        probe_src,
        probe_dst,
        u_2d,
        kin_slide.tau_slide,
        grid_spacing_mm=(dz, dx),
        config=phantom_cfg,
        diffusion_time_mm2=16.0,
        exact_grid=True,
    )

    d_liver_iso = float(d_var_iso[0, 0])
    d_liver_aniso = float(d_var_aniso[0, 0])
    d_chest_aniso = float(d_var_aniso[1, 1])
    d_pleura_iso = float(d_var_iso[2, 2])
    d_pleura_aniso = float(d_var_aniso[2, 2])

    edge_pairs = {(e.src_instance_id, e.dst_instance_id): e.event for e in edges_slide}
    checks = {
        "interior_laplacian_near_zero": lap_interior < 0.01,
        "pleura_isotropic_spike": lap_pleura_iso > 1.0,
        "sliding_suppresses_pleura_spike": lap_pleura_slide < 0.5 * lap_pleura_iso,
        "sliding_suppresses_subpleura_cost": float(C_slide[1, 1]) < 0.35 * float(C_iso[1, 1]),
        "naive_loses_liver_dome": float(G_naive[0, 0]) < 0.35,
        "sliding_recovers_liver_cont": edge_pairs.get(("L0_0", "T1_0")) == "CONT" and slide_src_ev["L0_0"] == "CONT",
        "sliding_recovers_subpleural_split": (
            edge_pairs.get(("L0_1", "T1_1")) == "SPLIT"
            and edge_pairs.get(("L0_1", "T1_2")) == "SPLIT"
            and slide_src_ev["L0_1"] == "SPLIT"
        ),
        "sliding_zero_cross_pleura_leakage": float(G_slide[1, 3]) < 1e-3 and ("L0_1", "T1_3") not in edge_pairs,
        "sliding_recovers_chest_dis_and_app": slide_src_ev["L0_2"] == "DIS" and slide_dst_ev["T1_3"] == "APP",
        "varadhan_pulls_diaphragm_cheaper": d_liver_aniso < 0.65 * d_liver_iso and d_liver_aniso < d_chest_aniso - 6.0,
        "varadhan_penalizes_cross_pleura": d_pleura_aniso > d_pleura_iso + 3.0,
    }
    passed_all = all(checks.values())

    result = {
        "passed": passed_all,
        "checks": checks,
        "diagnostics": {
            "J_interior_50_50": round(j_interior, 6),
            "lap_interior_50_50_mm_inv": round(lap_interior, 6),
            "lap_pleura_iso_50_24_mm_inv": round(lap_pleura_iso, 6),
            "lap_pleura_slide_50_24_mm_inv": round(lap_pleura_slide, 6),
            "lap_subpleura_iso_50_26_mm_inv": round(lap_subpleura_iso, 6),
            "lap_subpleura_slide_50_26_mm_inv": round(lap_subpleura_slide, 6),
            "C_naive_0_0": round(float(C_naive[0, 0]), 4),
            "Gamma_naive_0_0": round(float(G_naive[0, 0]), 4),
            "Gamma_naive_1_3_leak": round(float(G_naive[1, 3]), 4),
            "C_iso_1_1": round(float(C_iso[1, 1]), 4),
            "C_slide_1_1": round(float(C_slide[1, 1]), 4),
            "C_slide_2_3": round(float(C_slide[2, 3]), 4),
            "Gamma_slide_0_0": round(float(G_slide[0, 0]), 4),
            "Gamma_slide_1_1": round(float(G_slide[1, 1]), 4),
            "Gamma_slide_1_2": round(float(G_slide[1, 2]), 4),
            "Gamma_slide_1_3_leak": round(float(G_slide[1, 3]), 6),
            "Gamma_slide_2_3": round(float(G_slide[2, 3]), 4),
            "varadhan_liver_iso_mm": round(d_liver_iso, 4),
            "varadhan_liver_aniso_mm": round(d_liver_aniso, 4),
            "varadhan_chest_aniso_mm": round(d_chest_aniso, 4),
            "varadhan_pleura_iso_mm": round(d_pleura_iso, 4),
            "varadhan_pleura_aniso_mm": round(d_pleura_aniso, 4),
        },
        "naive_events": {"src": naive_src_ev, "dst": naive_dst_ev},
        "sliding_events": {"src": slide_src_ev, "dst": slide_dst_ev},
    }

    if verbose:
        print("=== Step 7: 2D Diaphragm Excursion Phantom Verification ===")
        for k, v in result["diagnostics"].items():
            print(f"  {k}: {v}")
        print("  Sliding src events:", slide_src_ev)
        print("  Sliding dst events:", slide_dst_ev)
        print("  All checks passed:", passed_all)
        if not passed_all:
            failed = [k for k, ok in checks.items() if not ok]
            print("  FAILED checks:", failed)

    return result


# =============================================================================
# CLI Entry Point
# =============================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Registration-Aware Unbalanced Optimal Transport (UOT) Lesion Tracker for MedEye3d.jl"
    )
    p.add_argument("--h5", type=str, default=None, help="Path to preprocessed_volumes.h5")
    p.add_argument("--self-test-phantom", action="store_true", help="Run Step 7 2D diaphragm phantom verification")
    p.add_argument("--dry-run", action="store_true", help="Do not modify the HDF5 file on disk")
    p.add_argument(
        "--write-matches",
        action="store_true",
        help="Write _meta_/matches.json (backing up existing matches.json to _meta_/matches_pre_uot_backup.json)",
    )
    p.add_argument("--output-json", type=str, default=None, help="Optional path to export JSON tracking report")
    p.add_argument(
        "--reg-backend",
        type=str,
        default="auto",
        choices=["auto", "torch_svf", "sitk", "external", "none"],
        help="Dense 3D registration backend",
    )
    p.add_argument("--disp-field", type=str, default=None, help="External 4D displacement NIfTI/HDF5 path")
    p.add_argument(
        "--cost-mode",
        type=str,
        default="hybrid",
        choices=["hybrid", "4a", "4b", "fugw"],
        help="UOT ground cost formulation",
    )
    p.add_argument(
        "--instance-level",
        type=str,
        default="component",
        choices=["component", "label"],
        help="Extract 26-connected components per segment_int or aggregate per label",
    )
    p.add_argument(
        "--mass-mode",
        type=str,
        default="surface",
        choices=["surface", "cm3"],
        help="Unnormalized lesion measure: surface=(vol_cm3)^(2/3) or cm3=vol_cm3",
    )
    p.add_argument("--prefer-expert", action="store_true", help="Prefer *_expert segmentation datasets when present")
    p.add_argument(
        "--no-filter-physiological",
        action="store_true",
        help="Disable parotid/submandibular/lacrimal/urinary-bladder exclusion",
    )
    p.add_argument("--device", type=str, default="auto", help="PyTorch device (auto, cuda, cuda:0, cpu)")
    p.add_argument("--rho-base", type=float, default=2.5, help="Baseline KL marginal relaxation parameter")
    p.add_argument("--eps", type=float, default=0.1, help="Entropic Sinkhorn regularization epsilon")
    p.add_argument("--verbose", action="store_true", help="Print detailed per-study and per-pair diagnostics")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test_phantom:
        res = run_diaphragm_phantom_verification(verbose=True)
        if not res["passed"]:
            return 1
        if not args.h5:
            return 0

    if not args.h5:
        parser.error("Must specify --h5 <preprocessed_volumes.h5> or --self-test-phantom")

    cfg = UOTTrackingConfig(
        instance_level=args.instance_level,
        mass_mode=args.mass_mode,
        prefer_expert=args.prefer_expert,
        filter_physiological=not args.no_filter_physiological,
        reg_backend=args.reg_backend,
        disp_field_path=args.disp_field,
        device=args.device,
        cost_mode=args.cost_mode,
        rho_base=args.rho_base,
        eps_sinkhorn=args.eps,
    )

    track_hdf5_case(
        args.h5,
        config=cfg,
        dry_run=args.dry_run,
        write_matches=args.write_matches,
        output_json_path=args.output_json,
        verbose=args.verbose,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
