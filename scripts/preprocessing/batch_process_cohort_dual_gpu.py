#!/usr/bin/env python3
"""
batch_process_cohort_dual_gpu.py

End-to-End Dual-GPU Cohort Processor for Prostata_bimodal_PIPELINE.
Processes all 133 patient cases across GPU 0 and GPU 1 concurrently:
  1. Calibrated AC PET SUV access and conversion (Scan 3 DICOM verification & suvs.py)
  2. Two-stage Arun SVD + prostate SWD registration (Transform_FollowUp_to_Baseline_1.tfm)
  3. Resampling moving MRI sequences + dedicated 8-zone prostate sub-segmentation
  4. Authoritative lymph node stations consumed from `<case_dir>/lymph_nodes/`,
     external `lymph_node_rules` cache, or XNAT `LYMPH_NODE_RESULTS` (separate repo)
  5. Whole-body CT anatomy layering & sanitation (purging 'temp' & helper masks)
  6. Modality ground truth lesions (Label 9 -> 1 on MRI; zero mapped CT lesions on MRI)
  7. Champion TotalSegEdgePDE 3D neural edges (CT+PET, CT, PET) & diffusivities on GPU
  8. Transverse axis-1 pre-flip (preflipped=1) and 1-based centroids
  9. Lossless HDF5 packaging (libver="v110", gzip-1)
 10. Headless Julia verification and asynchronous streaming upload to XNAT MEDEYE3D
"""

import os
import sys

# Disable HDF5 file locking across concurrent threads and processes
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
import io
import json
import time
import re
import glob
import shutil
import zipfile
import tempfile
import threading
import queue
import subprocess
import argparse
import requests
import torch
import numpy as np
import h5py
import SimpleITK as sitk
from scipy.ndimage import gaussian_filter, label

# Paths & Settings
WORKSPACE_DIR = "/workspaces/MedEye3d.jl"
CENSUS_PATH = os.path.join(WORKSPACE_DIR, "data/xnat_bimodal_census.json")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cads_anatomy_wiring import (
    merge_cads_structures,
    load_resampled_cads_arrays,
    filter_lacrimal_lesions,
    remove_edge_slice_lesions,
    resample_mr_lesions_nrrd,
)
from apply_edge_slices_and_semantic_filter import (
    compute_and_store_semantic_filter,
    get_llm_config,
)
OUT_BASE_DIR = os.path.join(WORKSPACE_DIR, "data/cases/Prostata_bimodal")
PROGRESS_JSON = os.path.join(WORKSPACE_DIR, "data/cohort_dual_gpu_progress.json")
LOCAL_XNAT_CACHE = "/mnt/big/project_ssd/data/xnat"
LOCAL_RESTORED_CACHE = "/mnt/big/project_ssd/lymph_node_rules/data/processed_cases_restored"

def _load_dotenv_vars(dotenv_path):
    if os.path.isfile(dotenv_path):
        with open(dotenv_path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v


_load_dotenv_vars(os.path.join(WORKSPACE_DIR, ".env"))

# XNAT Credentials & Endpoints (loaded from environment / .env)
ALIAS = os.environ.get("XNAT_ALIAS", os.environ.get("alias", ""))
SECRET = os.environ.get("XNAT_SECRET", os.environ.get("secret", ""))
SERVER = os.environ.get("XNAT_SERVER", "https://imaging-platform.diz-ag.med.ovgu.de")
PROJ_ID = "Prostata_bimodal_PIPELINE"
RAW_PROJ_ID = "Prostata_bimodal"

# Champion PDE Parameters
CHAMPION_GAMMA = 10.095886
CHAMPION_EPS_D = 1.0e-5

# 8-Zone Prostate Labels (MRI Only)
PROSTATE_ZONE_LABELS = {
    "1": "Peripheral Zone (PZ)",
    "2": "Transition Zone (TZ)",
    "3": "Central Zone (CZ)",
    "4": "Anterior Fibromuscular Stroma (AFS)",
    "5": "Urethra (UR)",
    "6": "Periurethral Glands (PG)",
    "7": "Seminal Vesicle Left (SV_L)",
    "8": "Seminal Vesicle Right (SV_R)"
}


def safe_read_image(path):
    """Safely reads NIfTI / NRRD images, auto-detecting and converting NRRD format if mismatched."""
    try:
        return sitk.ReadImage(path)
    except Exception:
        try:
            with open(path, "rb") as f:
                magic = f.read(4)
            if magic == b"NRRD":
                reader = sitk.ImageFileReader()
                reader.SetImageIO("NrrdImageIO")
                reader.SetFileName(path)
                img = reader.Execute()
                sitk.WriteImage(img, path)
                return img
        except Exception:
            pass
        raise


def classify_mri_modality(fname):
    """Classifies an MRI filename into modality (T2, ADC, DWI, T1, DCE) and plane (ax, cor, sag)."""
    fl = fname.lower()
    if any(fl.endswith(ext) for ext in [".seg.nrrd", ".nrrd", ".fcsv", ".mrb", ".json", ".tfm"]):
        return None
    if any(bad in fl for bad in ["lesion", "mask", "totalseg", "segmentation", "seg", "prostate", "mri_registered", "pareawip", "prewip", "pttpwip"]):
        return None
    if not (fl.endswith(".nii.gz") or fl.endswith(".nii")):
        return None
    if "ct" in fl and not any(k in fl for k in ["registered_to_ct", "to_ct"]):
        return None
    if "suv" in fl or "pet" in fl:
        return None

    if any(k in fl for k in ["adc", "ddadc", "eadc", "isoadc", "ddwi", "dwip"]) or fl.startswith(("s)_", "s):")):
        mod = "ADC"
    elif any(k in fl for k in ["dwi", "dw_", "isodwi", "b1400", "b1500", "b1200", "b-50", "b50", "bval", "diff_", "trace"]):
        mod = "DWI"
    elif any(k in fl for k in ["dce", "dyn", "dynamik", "lava", "water", "perfusion", "sub."]):
        mod = "DCE"
    elif any(k in fl for k in ["t1", "t1w", "fl2d", "vibe"]):
        mod = "T1"
    elif any(k in fl for k in ["t2", "t2w", "haste", "space", "prop"]):
        mod = "T2"
    else:
        mod = "MRI"

    if any(k in fl for k in ["cor", "coronal", "__701", "__901"]):
        plane = "cor"
    elif any(k in fl for k in ["sag", "sagittal", "_fh"]):
        plane = "sag"
    else:
        plane = "ax"

    return mod, plane


def select_ranked_mri_sequences(all_files_map):
    """
    Ranks available MRI sequences for multi-modal quad comparison:
    Rank 1: T2 (Axial)
    Rank 2: ADC (Axial)
    Rank 3: DWI (Axial)
    Rank 4: T1 (Axial)
    Rank 5: DCE (Axial)
    Followed by remaining axial, then coronal/sagittal planes.
    """
    parsed = []
    for fn, item in all_files_map.items():
        res = classify_mri_modality(fn)
        if res:
            mod, plane = res
            is_orig = "original" in fn.lower()
            is_swd = "swd" in fn.lower()
            is_reg = "registered" in fn.lower()
            parsed.append({"mod": mod, "plane": plane, "fn": fn, "item": item, "is_orig": is_orig, "is_swd": is_swd, "is_reg": is_reg})

    unique_groups = {}
    for p in parsed:
        key = (p["mod"], p["plane"])
        if key not in unique_groups:
            unique_groups[key] = p
        else:
            curr = unique_groups[key]
            def _score(x):
                s = 0
                fl_n = x["fn"].lower()
                if x.get("is_reg", False): s += 20
                if x.get("is_orig", False): s += 10
                if x.get("is_swd", False): s += 5
                if "eadc" in fl_n or "edwi" in fl_n: s -= 50
                return s
            if _score(p) > _score(curr):
                unique_groups[key] = p

    ordered = []
    if ("T2", "ax") in unique_groups:
        ordered.append(unique_groups.pop(("T2", "ax")))
    elif any(k[0] in ("T2", "MRI") and k[1] == "ax" for k in unique_groups):
        k = [k for k in unique_groups if k[0] in ("T2", "MRI") and k[1] == "ax"][0]
        ordered.append(unique_groups.pop(k))

    if ("ADC", "ax") in unique_groups:
        ordered.append(unique_groups.pop(("ADC", "ax")))
    if ("DWI", "ax") in unique_groups:
        ordered.append(unique_groups.pop(("DWI", "ax")))
    if ("T1", "ax") in unique_groups:
        ordered.append(unique_groups.pop(("T1", "ax")))
    if ("DCE", "ax") in unique_groups:
        ordered.append(unique_groups.pop(("DCE", "ax")))

    for k in sorted(unique_groups.keys(), key=lambda x: (x[1] != "ax", x[0])):
        ordered.append(unique_groups[k])

    return ordered


def unpack_stacked_mri_volume(im: sitk.Image, mod: str, fn: str, ref_t2: sitk.Image = None, ref_adc: sitk.Image = None) -> sitk.Image:
    """Unpacks 4D/multi-b-value MRI volumes stacked along Z (with shrunk sp_z) into a single 3D volume."""
    sz = im.GetSize()
    sp = im.GetSpacing()
    tot_z, sp_z = int(sz[2]), float(sp[2])
    mod_u = (mod or "").upper()
    fn_l = (fn or "").lower()

    # 1a. Interleaved multi-b-value DWI (e.g. 90 slices alternating even=b0, odd=b800/b1200 at half sp_z)
    if mod_u == "DWI" and tot_z >= 40 and tot_z % 2 == 0:
        raw_arr = sitk.GetArrayFromImage(im)
        mean_even = float(raw_arr[0::2].mean())
        mean_odd = float(raw_arr[1::2].mean())
        hi, lo = max(mean_even, mean_odd), min(mean_even, mean_odd)
        if lo > 0 and (hi / lo) >= 1.5:
            high_b_arr = raw_arr[0::2] if mean_even < mean_odd else raw_arr[1::2]
            dwi_3d = sitk.GetImageFromArray(high_b_arr)
            dwi_3d.SetSpacing((sp[0], sp[1], sp_z * 2.0))
            dwi_3d.SetOrigin(im.GetOrigin())
            dwi_3d.SetDirection(im.GetDirection())
            return dwi_3d

    # 1b. Stacked multi-b-value DWI (e.g. 4 x 20 slices with sp_z=0.96mm instead of 4.0mm)
    if mod_u == "DWI":
        adc_z = int(ref_adc.GetSize()[2]) if ref_adc is not None else 0
        if adc_z < 15 and tot_z >= 60 and sp_z < 1.5:
            t2_z_ref = int(ref_t2.GetSize()[2]) if ref_t2 is not None else 0
            if 15 <= t2_z_ref <= 45 and tot_z > t2_z_ref and tot_z % t2_z_ref == 0:
                adc_z = t2_z_ref
            else:
                cands = [s for s in range(16, 46) if tot_z % s == 0 and tot_z > s]
                if cands:
                    target_z = max(2, int(round(3.5 / max(sp_z, 0.2))))
                    adc_z = min(cands, key=lambda s: abs((tot_z / s) - target_z))
        if adc_z >= 15 and tot_z > adc_z and tot_z % adc_z == 0 and sp_z < 1.5:
            n_vols = tot_z // adc_z
            raw_4d = sitk.GetArrayFromImage(im)
            vol_idx = 1 if n_vols >= 2 else 0  # b=800 standard prostate DWI
            dwi_3d = sitk.GetImageFromArray(raw_4d[vol_idx * adc_z : (vol_idx + 1) * adc_z])
            if ref_adc is not None:
                dwi_3d.CopyInformation(ref_adc)
            else:
                dwi_3d.SetSpacing((sp[0], sp[1], sp_z * n_vols))
                dwi_3d.SetOrigin(im.GetOrigin())
                dwi_3d.SetDirection(im.GetDirection())
            return dwi_3d

    # 2. Stacked 4D DCE / LAVA / Dynamik (e.g. 780 slices at sp_z=0.1mm, or 414 at 0.16mm)
    is_dce = mod_u in ("DCE", "DYNAMIC") or any(k in fn_l for k in ("dyn", "lava", "dce"))
    if is_dce and tot_z > 100 and (sp_z < 1.0 or tot_z > 250):
        raw_4d = sitk.GetArrayFromImage(im)
        t2_z = int(ref_t2.GetSize()[2]) if ref_t2 is not None else 0
        slices_p = None
        if 16 <= t2_z <= 45 and tot_z % t2_z == 0:
            slices_p = t2_z
        else:
            # Find slice count in [16..45] dividing tot_z such that n_phases * sp_z is ~3.0mm
            cands = [s for s in range(16, 46) if tot_z % s == 0]
            if cands:
                target_n_ph = max(2.0, 3.0 / max(sp_z, 0.05))
                slices_p = min(cands, key=lambda s: abs((tot_z / s) - target_n_ph))
            else:
                slices_p = 23 if tot_z % 23 == 0 else (18 if tot_z % 18 == 0 else 23)
        n_ph = max(1, tot_z // slices_p)
        tgt_ph = min(3, n_ph - 1)
        dce_c = sitk.GetImageFromArray(raw_4d[tgt_ph * slices_p : (tgt_ph + 1) * slices_p])
        true_sp_z = float(ref_t2.GetSpacing()[2]) if (ref_t2 is not None and 2.0 <= float(ref_t2.GetSpacing()[2]) <= 5.0 and slices_p == t2_z) else (sp_z * n_ph if sp_z < 1.0 else 3.0)
        new_sp = (sp[0], sp[1], true_sp_z)
        dce_c.SetSpacing(new_sp)
        dce_c.SetDirection(im.GetDirection())
        orig = np.array(im.GetOrigin(), dtype=np.float64)
        if ref_t2 is not None:
            d_mat = np.array(im.GetDirection(), dtype=np.float64).reshape(3, 3)
            n_vec = d_mat[:, 2]
            t2_c = np.array(ref_t2.TransformContinuousIndexToPhysicalPoint((ref_t2.GetSize()[0] / 2.0, ref_t2.GetSize()[1] / 2.0, ref_t2.GetSize()[2] / 2.0)))
            dce_c_pt = orig + d_mat @ (np.array(dce_c.GetSize(), dtype=np.float64) * 0.5 * np.array(new_sp))
            shift_n = float(np.dot(t2_c - dce_c_pt, n_vec))
            if abs(shift_n) > 25.0:
                orig = orig + shift_n * n_vec
        dce_c.SetOrigin(orig.tolist())
        return dce_c

    return im


def compute_mri_diffusivity(mri_arr, mri_anatomy=None, exclusion_mask=None):
    """
    Computes 3D boundary edge and diffusivity for MRI modalities.
    User instruction: treat MRI as pure CT.
    Boundary comes from MRI gradient + dedicated 8-zone prostate capsule.
    """
    pos = mri_arr[mri_arr > 0]
    p99 = float(np.percentile(pos, 99)) if len(pos) > 0 else 1000.0
    mri_norm = np.clip(mri_arr / max(p99, 1.0), 0.0, 1.0)

    gz, gy, gx = np.gradient(mri_norm)
    mag_mri = gaussian_filter(np.sqrt(gz**2 + gy**2 + gx**2), sigma=0.8)
    e_raw = 1.0 / (1.0 + np.exp(-6.0 * (mag_mri - 0.15)))
    e_zero = 1.0 / (1.0 + np.exp(-6.0 * (-0.15)))
    edge_mri = np.clip((e_raw - e_zero) / (1.0 - e_zero), 0.0, 1.0).astype(np.float32)

    if mri_anatomy is not None and (mri_anatomy > 0).any():
        p_bin = (mri_anatomy > 0).astype(np.float32)
        gz_p, gy_p, gx_p = np.gradient(p_bin)
        capsule = np.sqrt(gz_p**2 + gy_p**2 + gx_p**2)
        edge_mri = np.maximum(edge_mri, np.clip(capsule * 2.0, 0.0, 1.0))

    diff_mri = CHAMPION_EPS_D + (1.0 - CHAMPION_EPS_D) * np.exp(-CHAMPION_GAMMA * edge_mri)
    diff_mri = np.clip(diff_mri, CHAMPION_EPS_D, 1.0).astype(np.float32)
    if exclusion_mask is not None:
        diff_mri[exclusion_mask > 0] = 0.0

    return diff_mri


class XnatManager:
    """Thread-safe XNAT manager for REST queries, downloads, and streaming uploads."""
    def __init__(self):
        self.lock = threading.Lock()
        self.session = requests.Session()
        self.server = SERVER
        self.alias = ALIAS
        self.secret = SECRET
        creds_path = os.path.expanduser("~/.medeye3d/xnat_credentials.json")
        if os.path.isfile(creds_path):
            try:
                with open(creds_path, "r") as cf:
                    c = json.load(cf)
                if c.get("alias") and c.get("secret"):
                    self.alias = c["alias"]
                    self.secret = c["secret"]
                if c.get("server_url"):
                    self.server = c["server_url"].rstrip("/")
            except Exception:
                pass
        self._authenticate()

    def _authenticate(self):
        with self.lock:
            self.session.cookies.clear()
            r = self.session.get(f"{self.server}/data/JSESSION", auth=(self.alias, self.secret), timeout=30)
            r.raise_for_status()
            jsess = r.text.strip()
            self._jsessionid = jsess
            self.session.cookies.clear()
            self.session.cookies.set("JSESSIONID", jsess)

    def request(self, method, url, **kwargs):
        if not url.startswith("http"):
            url = f"{self.server}{url}"
        kwargs.setdefault("timeout", 30)
        for attempt in range(4):
            try:
                r = self.session.request(method, url, **kwargs)
                if r.status_code == 401:
                    self._authenticate()
                    r = self.session.request(method, url, **kwargs)
                return r
            except Exception as e:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        return None

    def get_json(self, url):
        r = self.request("GET", url, timeout=30)
        if r is not None and r.status_code == 200:
            try:
                return r.json()
            except Exception:
                return {}
        return {}

    def get_files_map(self, url):
        data = self.get_json(url)
        res = data.get("ResultSet", {}).get("Result", [])
        return {f["Name"]: f["URI"] for f in res}

    def download_file(self, uri_or_url, dest_path, min_size=512):
        if os.path.isfile(dest_path) and os.path.getsize(dest_path) >= min_size:
            return True
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        tmp_path = f"{dest_path}.tmp.{threading.get_ident()}"
        try:
            r = self.request("GET", uri_or_url, stream=True, timeout=180)
            if r is None or r.status_code != 200:
                return False
            with open(tmp_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
            if os.path.getsize(tmp_path) < min_size:
                os.remove(tmp_path)
                return False
            os.replace(tmp_path, dest_path)
            return True
        except Exception as e:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            return False

    def upload_file_streaming(self, uri, local_path, retry_auth=True):
        """Uploads via curl -T reusing the cached JSESSIONID cookie to avoid spawning Tomcat sessions."""
        if not os.path.isfile(local_path):
            return False
        full_url = uri if uri.startswith("http") else f"{self.server}{uri}"
        if "inbody=true" not in full_url:
            sep = "&" if "?" in full_url else "?"
            full_url = f"{full_url}{sep}inbody=true"

        jsess = getattr(self, "_jsessionid", None)
        auth_args = ["-b", f"JSESSIONID={jsess}"] if jsess else ["-u", f"{self.alias}:{self.secret}"]
        cmd = [
            "curl", "-k", "-s", "-w", "%{http_code}",
            *auth_args,
            "-H", "Expect:",
            "--connect-timeout", "30",
            "--speed-time", "60",
            "--speed-limit", "1000",
            "--retry", "2",
            "--retry-delay", "5",
            "-T", local_path,
            full_url
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=7200)
        code = res.stdout.strip()[-3:] if res.stdout else ""

        if code == "401" and retry_auth:
            print(f"  [WARN] Got 401, refreshing XNAT JSESSIONID once before retry...", flush=True)
            self._authenticate()
            return self.upload_file_streaming(uri, local_path, retry_auth=False)

        if code not in ("200", "201"):
            print(f"  [WARN] Streaming upload failed for {os.path.basename(local_path)}: HTTP {code!r} {res.stderr[-200:]}")
            return False
        return True


def get_scan_list_for_subject(xnat, subj_label):
    """Finds raw experiments and scans for a patient."""
    exps = xnat.get_json(f"/data/projects/{RAW_PROJ_ID}/experiments?format=json").get("ResultSet", {}).get("Result", [])
    matching_exps = [e for e in exps if subj_label in e.get("label", "")]
    if not matching_exps:
        # Fallback to search by Pat ID
        m = re.search(r"Pat(\d+)", subj_label)
        if m:
            pid = m.group(1)
            matching_exps = [e for e in exps if f"Pat{pid}" in e.get("label", "")]
    return matching_exps


def download_ac_pet_dicom(xnat, exp_id, out_dcm_dir, pat_id=None, subj_label=None):
    """
    Step 1: Locates the true Attenuation-Corrected (AC) PET scan in raw XNAT session.
    Verifies modality PT, series_description containing PET/WB and NOT Uncorrected.
    Downloads and extracts DICOM files.
    """
    if os.path.isdir(out_dcm_dir):
        valid_files = [f for f in os.listdir(out_dcm_dir) if os.path.exists(os.path.join(out_dcm_dir, f)) and not f.endswith(".zip")]
        if len(valid_files) > 50:
            return True
        # Purge broken symlinks
        for f in os.listdir(out_dcm_dir):
            fp = os.path.join(out_dcm_dir, f)
            if os.path.islink(fp) and not os.path.exists(fp):
                os.remove(fp)
    os.makedirs(out_dcm_dir, exist_ok=True)

    # Check local SSD cache first — ONLY match exact subj_label (never wildcard across Lu177_PSMA)!
    if subj_label:
        local_cands = glob.glob(f"/mnt/big/project_ssd/data/xnat/{subj_label}/scans/*/resources/DICOM/files")
        for lc in local_cands:
            scan_dir_name = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(lc)))).upper()
            if "PET_WB" in scan_dir_name and "UNCORRECTED" not in scan_dir_name and "NAC" not in scan_dir_name:
                if os.path.isdir(lc) and len(os.listdir(lc)) > 50:
                    print(f"    Found local AC PET DICOM files in {lc} ({len(os.listdir(lc))} files)")
                    for f in os.listdir(lc):
                        src_f = os.path.join(lc, f)
                        dst_f = os.path.join(out_dcm_dir, f)
                        if not os.path.exists(dst_f):
                            try:
                                os.symlink(src_f, dst_f)
                            except Exception:
                                shutil.copyfile(src_f, dst_f)
                    return True

    scans_data = xnat.get_json(f"/data/experiments/{exp_id}/scans?format=json")
    scans = scans_data.get("ResultSet", {}).get("Result", [])

    ac_scan_id = None
    for s in scans:
        desc = s.get("series_description", "").upper()
        mod = s.get("modality", "").upper()
        sid = s.get("ID")
        if (mod == "PT" or "PET" in desc) and "UNCORRECTED" not in desc and "NAC" not in desc:
            ac_scan_id = sid
            print(f"    Found AC PET scan: Scan {sid} ({desc})")
            break

    if not ac_scan_id:
        # Fallback: scan 3 is typically the AC scan
        for s in scans:
            if s.get("ID") == "3":
                ac_scan_id = "3"
                break

    if not ac_scan_id:
        return False

    zip_path = os.path.join(out_dcm_dir, "PET_DICOM.zip")
    dcm_uri = f"/data/experiments/{exp_id}/scans/{ac_scan_id}/resources/DICOM/files?format=zip"
    print(f"    Downloading Scan {ac_scan_id} DICOM archive from XNAT...")
    ok = xnat.download_file(dcm_uri, zip_path, min_size=100000)
    if not ok or not os.path.isfile(zip_path):
        return False

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(out_dcm_dir)
        os.remove(zip_path)
        # Flatten directory: collect all extracted files
        extracted_files = []
        for root, dirs, files in os.walk(out_dcm_dir):
            for f in files:
                if not f.endswith(".zip"):
                    extracted_files.append(os.path.join(root, f))
        for p in extracted_files:
            dest = os.path.join(out_dcm_dir, os.path.basename(p))
            if p != dest:
                shutil.move(p, dest)
        # Cleanup any subdirectories
        for item in os.listdir(out_dcm_dir):
            sub = os.path.join(out_dcm_dir, item)
            if os.path.isdir(sub):
                shutil.rmtree(sub, ignore_errors=True)
        return len([f for f in os.listdir(out_dcm_dir) if os.path.isfile(os.path.join(out_dcm_dir, f))]) > 30
    except Exception as e:
        print(f"    [WARN] Failed to unpack DICOM zip: {e}")
        return False


def calibrate_suv_image(dcm_dir, ct_img, uncorr_pet_path, out_suv_path):
    """
    Step 1.2 & 1.3: Verifies ATTN+SCAT DICOM tags and converts to genuine SUV [g/mL].
    Harmonizes coordinates with CT grid.
    """
    if os.path.isfile(out_suv_path) and os.path.getsize(out_suv_path) > 1000000:
        im = sitk.ReadImage(out_suv_path)
        if im.GetSize() == ct_img.GetSize():
            return im

    sys.path.insert(0, os.path.join(WORKSPACE_DIR, "scripts"))
    import suvs

    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(dcm_dir) if os.path.isdir(dcm_dir) else []

    if series_ids:
        import pydicom
        dcm_series_files = reader.GetGDCMSeriesFileNames(dcm_dir, series_ids[0])
        reader.SetFileNames(dcm_series_files)
        base_pet_img = reader.Execute()
        dicom_files = [{'file_path': p, 'ds': pydicom.dcmread(p)} for p in dcm_series_files]
        suvs.validate_pet_dicom_tags(dicom_files)
        suv_img = suvs.apply_suv_correction(dicom_files, base_pet_img)
        if os.path.isfile(uncorr_pet_path):
            try:
                uncorr_img = sitk.ReadImage(uncorr_pet_path)
                if uncorr_img.GetSize() == suv_img.GetSize():
                    suv_img.CopyInformation(uncorr_img)
            except Exception:
                pass
    elif os.path.isfile(uncorr_pet_path):
        suv_img = sitk.ReadImage(uncorr_pet_path)
    else:
        raise RuntimeError(f"No PET DICOM series or fallback NIfTI available in {dcm_dir}")

    # Resample to CT grid (Linear interpolation)
    res_suv = sitk.Resample(suv_img, ct_img, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    sitk.WriteImage(res_suv, out_suv_path)
    return res_suv


def compute_two_stage_registration(ct_img, raw_dir, device="cuda:0", xnat=None, exp_id=None):
    """
    Step 2: Two-stage pelvis & prostate registration:
      Stage 1: Closed-form Arun SVD on pelvic landmarks (medial femurs & hip bones)
      Stage 2: SWD PyTorch GPU optimization strictly on the prostate volume
    """
    tfm_path = os.path.join(raw_dir, "Transform_FollowUp_to_Baseline_1.tfm")
    if os.path.isfile(tfm_path) and os.path.getsize(tfm_path) > 100:
        print(f"    Reusing existing transform: {os.path.basename(tfm_path)}")
        return tfm_path

    if xnat and exp_id:
        reg_map = xnat.get_files_map(f"/data/experiments/{exp_id}/resources/CT_MRI_REGISTRATION/files?format=json")
        for cand_name in ["Transform_Landmark_SWD.h5", "Transform_FollowUp_to_Baseline_1.tfm", "Transform_Landmark_Init.h5"]:
            if cand_name in reg_map:
                cand_dest = os.path.join(raw_dir, cand_name)
                if xnat.download_file(reg_map[cand_name], cand_dest):
                    try:
                        tfm_read = sitk.ReadTransform(cand_dest)
                        sitk.WriteTransform(tfm_read, tfm_path)
                        print(f"    Downloaded & verified {cand_name} -> {os.path.basename(tfm_path)}")
                        return tfm_path
                    except Exception as e_tfm:
                        print(f"    [WARN] Failed to convert downloaded {cand_name}: {e_tfm}")

    docs_dir = os.path.join(WORKSPACE_DIR, "docs")
    if docs_dir not in sys.path:
        sys.path.insert(0, docs_dir)
    import register_ct_mri as reg_mod

    print("    Computing 4-Medial-Bone-Landmark (Whole CT, No Bladder) + Centered Prostate SWD Registration...")

    def _pts_from_mask(img, mask):
        z, y, x = np.where(mask)
        if len(z) == 0:
            return np.empty((0, 3), dtype=np.float64)
        ijk = np.stack([x, y, z], axis=1).astype(np.float64)
        sp = np.array(img.GetSpacing(), dtype=np.float64)
        orig = np.array(img.GetOrigin(), dtype=np.float64)
        d = np.array(img.GetDirection(), dtype=np.float64).reshape(3, 3)
        return (ijk * sp) @ d.T + orig

    def _medial_centroid(pts, pct=0.02):
        k = max(10, int(len(pts) * pct))
        return pts[np.argsort(np.abs(pts[:, 0]))[:k]].mean(axis=0)

    # Load CT pelvic bones (ONLY femur_left, femur_right, hip_left, hip_right) and CT prostate
    ct_bones = {}
    ct_prostate_img = None
    seg_dir = os.path.join(raw_dir, "segmentations")
    for bname in ["femur_left", "femur_right", "hip_left", "hip_right"]:
        bp = os.path.join(seg_dir, f"{bname}.nii.gz")
        if os.path.isfile(bp):
            c = reg_mod.extract_medial_bone_centroid(bp)
            if c is not None:
                ct_bones[bname] = c
    pros_ct_path = os.path.join(seg_dir, "prostate.nii.gz")
    if os.path.isfile(pros_ct_path):
        ct_prostate_img = sitk.ReadImage(pros_ct_path)

    anat_h5 = os.path.join(raw_dir, "packed_anatomical_tensor.h5")
    reg_path = os.path.join(raw_dir, "packed_anatomical_tensor_registry.json")
    if (len(ct_bones) < 4 or ct_prostate_img is None) and os.path.isfile(anat_h5) and os.path.isfile(reg_path):
        with open(reg_path, "r") as rf:
            reg_doc = json.load(rf)
        masks_meta = reg_doc.get("masks", reg_doc)
        with h5py.File(anat_h5, "r") as af:
            pt = af["packed_tensor"][:]
            for bname in ["femur_left", "femur_right", "hip_left", "hip_right"]:
                if bname not in ct_bones and bname in masks_meta:
                    m = masks_meta[bname]
                    arr_b = (pt[m["channel"] - 1] == m["id"])
                    pts_b = _pts_from_mask(ct_img, arr_b)
                    if len(pts_b) > 0:
                        ct_bones[bname] = _medial_centroid(pts_b)
            if ct_prostate_img is None:
                for pname in ["prostate", "nvseg_prostate"]:
                    if pname in masks_meta:
                        m = masks_meta[pname]
                        arr_p = (pt[m["channel"] - 1] == m["id"]).astype(np.uint8)
                        if arr_p.any():
                            ct_prostate_img = sitk.GetImageFromArray(arr_p)
                            ct_prostate_img.CopyInformation(ct_img)
                            break

    # Load moving MRI prostate/bones from totalseg_mr_ml.nii.gz and/or prostate_segmentation.nii.gz
    ts_mr_path = os.path.join(raw_dir, "totalseg_mr_ml.nii.gz")
    if not os.path.isfile(ts_mr_path):
        mri_map = {
            f: os.path.join(raw_dir, f)
            for f in os.listdir(raw_dir)
            if f.endswith(".nii.gz") and not f.startswith(("Fixed_CT", "SUV", "CT", "totalseg"))
            and classify_mri_modality(f)
        }
        ranked = select_ranked_mri_sequences(mri_map)
        t2_path = next((s["item"] for s in ranked if s["mod"] == "T2"), ranked[0]["item"] if ranked else None)
        if t2_path and os.path.isfile(t2_path):
            ts_bin = next(
                (p for p in (
                    os.path.join(os.environ.get("LN_RULES_DIR", "/mnt/big/project_ssd/lymph_node_rules"), "for_joanna/.local/conda/envs/seg/bin/TotalSegmentator"),
                    "/mnt/big/project_ssd/lymph_node_rules/for_joanna/.local/conda/envs/seg/bin/TotalSegmentator",
                    "/mnt/big/project_ssd/project_ssd/lymph_node_rules/for_joanna/.local/conda/envs/seg/bin/TotalSegmentator",
                    "/usr/local/bin/TotalSegmentator",
                ) if os.path.isfile(p)),
                None,
            ) or shutil.which("TotalSegmentator") or "TotalSegmentator"
            try:
                env_ts = os.environ.copy()
                if "cuda:" in str(device):
                    env_ts["CUDA_VISIBLE_DEVICES"] = str(device).split(":")[-1]
                subprocess.run([ts_bin, "-i", t2_path, "-o", ts_mr_path, "-ta", "total_mr", "--ml", "--fast", "--quiet"], env=env_ts, check=True)
            except Exception as e_ts:
                print(f"    [WARN] TotalSegmentator MR failed: {e_ts}")

    mr_bones = {}
    mr_prostate_img = None
    if os.path.isfile(ts_mr_path):
        moving_img = sitk.ReadImage(ts_mr_path)
        mr_arr = sitk.GetArrayFromImage(moving_img)
        for lbl_id, bname in [(36, "femur_left"), (37, "femur_right"), (38, "hip_left"), (39, "hip_right")]:
            pts_m = _pts_from_mask(moving_img, mr_arr == lbl_id)
            if len(pts_m) > 0:
                mr_bones[bname] = _medial_centroid(pts_m)
        p_m = (mr_arr == 17).astype(np.uint8)
        if p_m.any():
            mr_prostate_img = sitk.GetImageFromArray(p_m)
            mr_prostate_img.CopyInformation(moving_img)

    # Fallback: if small-FOV axial T2 missed >= 3 pelvic bones, segment larger-FOV axial T1 for Stage 1 bone landmarks
    if len(mr_bones) < 3:
        mri_map = {
            f: os.path.join(raw_dir, f)
            for f in os.listdir(raw_dir)
            if f.endswith(".nii.gz") and not f.startswith(("Fixed_CT", "SUV", "CT", "totalseg"))
            and classify_mri_modality(f)
        }
        ranked = select_ranked_mri_sequences(mri_map)
        t1_cands = [s["item"] for s in ranked if s["mod"] == "T1" and s["plane"] == "ax"]
        if t1_cands and os.path.isfile(t1_cands[0]):
            ts_t1_path = os.path.join(raw_dir, "totalseg_mr_t1_ml.nii.gz")
            if not os.path.isfile(ts_t1_path):
                ts_bin = next(
                    (p for p in (
                        os.path.join(os.environ.get("LN_RULES_DIR", "/mnt/big/project_ssd/lymph_node_rules"), "for_joanna/.local/conda/envs/seg/bin/TotalSegmentator"),
                        "/mnt/big/project_ssd/lymph_node_rules/for_joanna/.local/conda/envs/seg/bin/TotalSegmentator",
                        "/mnt/big/project_ssd/project_ssd/lymph_node_rules/for_joanna/.local/conda/envs/seg/bin/TotalSegmentator",
                        "/usr/local/bin/TotalSegmentator",
                    ) if os.path.isfile(p)),
                    None,
                ) or shutil.which("TotalSegmentator") or "TotalSegmentator"
                try:
                    env_ts = os.environ.copy()
                    if "cuda:" in str(device):
                        env_ts["CUDA_VISIBLE_DEVICES"] = str(device).split(":")[-1]
                    subprocess.run([ts_bin, "-i", t1_cands[0], "-o", ts_t1_path, "-ta", "total_mr", "--ml", "--fast", "--quiet"], env=env_ts, check=True)
                except Exception as e_ts:
                    print(f"    [WARN] TotalSegmentator MR T1 fallback failed: {e_ts}")
            if os.path.isfile(ts_t1_path):
                t1_im = sitk.ReadImage(ts_t1_path)
                t1_arr = sitk.GetArrayFromImage(t1_im)
                for lbl_id, bname in [(36, "femur_left"), (37, "femur_right"), (38, "hip_left"), (39, "hip_right")]:
                    if bname not in mr_bones:
                        pts_m = _pts_from_mask(t1_im, t1_arr == lbl_id)
                        if len(pts_m) > 0:
                            mr_bones[bname] = _medial_centroid(pts_m)

    pros_nii = os.path.join(raw_dir, "prostate_segmentation.nii.gz")
    if os.path.isfile(pros_nii):
        p_img = sitk.ReadImage(pros_nii)
        p_arr = sitk.GetArrayFromImage(p_img)
        p_bin = np.isin(p_arr, [1, 2, 3, 4, 5, 6, 9]).astype(np.uint8)
        if p_bin.sum() < 100:
            p_bin = (p_arr > 0).astype(np.uint8)
        if p_bin.any():
            p_vol = float(p_bin.sum()) * float(np.prod(p_img.GetSpacing()))
            ts_vol = (
                float((sitk.GetArrayViewFromImage(mr_prostate_img) > 0).sum()) * float(np.prod(mr_prostate_img.GetSpacing()))
                if mr_prostate_img is not None
                else 0.0
            )
            if mr_prostate_img is None or (ts_vol > 0 and p_vol >= 0.5 * ts_vol):
                mr_prostate_img = sitk.GetImageFromArray(p_bin)
                mr_prostate_img.CopyInformation(p_img)

    # Stage 1: ONLY most medial points of hip & femur bones (Arun SVD Procrustes CT -> MRI)
    common_bones = [k for k in ["femur_left", "femur_right", "hip_left", "hip_right"] if k in ct_bones and k in mr_bones]
    if len(common_bones) >= 3:
        lm_tfm, _, _, _ = reg_mod.compute_landmark_rigid_transform(
            [ct_bones[k] for k in common_bones],
            [mr_bones[k] for k in common_bones],
            common_bones
        )
    elif ct_prostate_img is not None and mr_prostate_img is not None:
        ct_kps = reg_mod.extract_prostate_keypoints(ct_prostate_img)
        mr_kps = reg_mod.extract_prostate_keypoints(mr_prostate_img)
        kps = sorted(set(ct_kps.keys()) & set(mr_kps.keys()))
        lm_tfm, _, _, _ = reg_mod.compute_landmark_rigid_transform(
            [ct_kps[k] for k in kps], [mr_kps[k] for k in kps], kps
        )
    else:
        lm_tfm = sitk.AffineTransform(3)

    # Stage 2: Centered SWD on prostate surface
    final_tfm = lm_tfm
    if ct_prostate_img is not None and mr_prostate_img is not None:
        ct_pts = reg_mod.extract_surface_points(ct_prostate_img, num_points=800, seed=42)
        mr_pts = reg_mod.extract_surface_points(mr_prostate_img, num_points=800, seed=42)
        if len(ct_pts) > 10 and len(mr_pts) > 10:
            min_n = min(len(ct_pts), len(mr_pts))
            rng = np.random.RandomState(42)
            ct_eq = ct_pts[rng.choice(len(ct_pts), min_n, replace=False)]
            mr_eq = mr_pts[rng.choice(len(mr_pts), min_n, replace=False)]
            final_tfm, _, _, _, _ = reg_mod.swd_optimization_torch(ct_eq, mr_eq, lm_tfm, max_epochs=500, seed=42)
            res_mr_p = reg_mod.resample_mri(mr_prostate_img, ct_img, final_tfm, sitk.sitkNearestNeighbor)
            dice = reg_mod.compute_dice(ct_prostate_img, res_mr_p)
            print(f"    [REGISTRATION] Prostate Dice = {dice:.4f}")

    sitk.WriteTransform(final_tfm, tfm_path)
    return tfm_path


def verify_external_lymph_node_results(case_dir, out_ln_path):
    """
    Step 4: Validates precomputed clinical lymph node stations supplied by the separate
    `lymph_node_rules` repository (`<case_dir>/lymph_nodes/`, XNAT `LYMPH_NODE_RESULTS`,
    or `raw/final_results_gpu.h5`). Local DagVm LN worker execution is no longer embedded
    in MedEye3d.jl.
    """
    ln_dir = os.path.join(case_dir, "lymph_nodes")
    if os.path.isfile(os.path.join(ln_dir, "all_lymph_nodes.nii.gz")):
        return True
    if os.path.isfile(out_ln_path) and os.path.getsize(out_ln_path) > 50000:
        try:
            with h5py.File(out_ln_path, "r") as test_f:
                num_k = len(test_f.keys())
            print(f"    Reusing external clinical lymph nodes ({num_k} stations): {out_ln_path}")
            return True
        except Exception:
            print(f"    [WARN] Cached {out_ln_path} is unreadable/corrupted; removing stale file.")
            os.remove(out_ln_path)
    ln_repo = os.environ.get("LN_RULES_DIR", "/mnt/big/project_ssd/lymph_node_rules")
    print(f"    [WARN] Missing precomputed lymph nodes ({ln_dir} or {out_ln_path}). Run separate repo: {ln_repo}")
    return False


from cads_anatomy_wiring import (
    is_excluded_non_organ_mask as _is_excluded_non_organ_mask,
    is_lung_label_name as _is_lung_label_name,
    is_lymph_label_name as _is_lymph_station_name,
    iter_authoritative_lymph_node_masks,
)


def layer_and_sanitize_ct_anatomy(ct_shape, raw_dir):
    """
    Step 5: Multi-layer stacking of viscera, vessels, freshly recomputed lymph nodes, and bones.
    Strictly purges 'temp', helper masks, and dilation buffers.
    When fresh LN results exist (final_results_gpu.h5), old LN stations from the packed
    tensor are skipped entirely to avoid dead label IDs and label collisions.
    """
    Z, Y, X = ct_shape
    max_anatomy = np.zeros(ct_shape, dtype=np.uint16)
    labels_dict = {}
    bone_ids = []
    lbl_idx = 1
    exclusion_mask = np.zeros(ct_shape, dtype=np.uint8)

    anat_h5 = os.path.join(raw_dir, "packed_anatomical_tensor.h5")
    reg_path = os.path.join(raw_dir, "packed_anatomical_tensor_registry.json")

    # Check if authoritative LN results exist — if so, skip old LN from packed tensor
    case_dir = os.path.dirname(os.path.abspath(raw_dir))
    ln_dir_exists = os.path.isdir(os.path.join(case_dir, "lymph_nodes")) or os.path.isdir(os.path.join(raw_dir, "lymph_nodes"))
    ln_h5 = os.path.join(raw_dir, "final_results_gpu.h5")
    has_fresh_ln = ln_dir_exists or os.path.isfile(ln_h5)
    skipped_old_ln = 0

    # Layer 0 & 1: VISTA Viscera & Vessels (skip old LN stations when fresh ones available; defer lungs to Layer 2)
    deferred_lungs = []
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
                pt = af["packed_tensor"][:]
                masks_dict = reg.get("masks", reg)
                lower_names = {k.lower() for k, v in masks_dict.items() if isinstance(v, dict)}

                # Paint coarse unsided masks before bilateral/segmental fine structures so
                # synthesized union masks (`femur`, `hip`, `kidney`, `liver`) never clobber `_left`/`_right` or segments.
                def _mask_priority(kv):
                    ln = kv[0].lower()
                    is_coarse = (
                        f"{ln}_left" in lower_names
                        or f"{ln}_right" in lower_names
                        or (ln == "liver" and "liver_segment_1" in lower_names)
                        or (ln == "colon" and "sigmoid_colon" in lower_names)
                    )
                    return (0 if is_coarse else 1, ln)

                for name, meta in sorted(
                    ((k, v) for k, v in masks_dict.items() if isinstance(v, dict)),
                    key=_mask_priority,
                ):
                    clean = name.lower()
                    if _is_excluded_non_organ_mask(clean):
                        continue
                    # Skip old LN stations from packed tensor when fresh results exist
                    if has_fresh_ln and _is_lymph_station_name(clean):
                        skipped_old_ln += 1
                        continue
                    ch = meta.get("channel", 1) - 1
                    mid = meta.get("id", 1)
                    if 0 <= ch < pt.shape[0]:
                        mask = (pt[ch] == mid)
                        if mask.shape == ct_shape and mask.any():
                            if _is_lung_label_name(clean):
                                deferred_lungs.append((clean, mask))
                                continue
                            max_anatomy[mask] = lbl_idx
                            labels_dict[str(lbl_idx)] = clean
                            if any(b in clean for b in ["bone", "femur", "hip", "sacrum", "vertebra", "rib", "sternum", "ilium", "ischium"]):
                                bone_ids.append(lbl_idx)
                            if any(u in clean for u in ["bladder", "kidney", "lacrimal", "parotid", "submandibular"]):
                                exclusion_mask[mask] = 1
                            lbl_idx += 1
        if skipped_old_ln > 0:
            print(f"    Skipped {skipped_old_ln} old LN stations from packed tensor (fresh LN results available)")
    else:
        seg_dir = os.path.join(raw_dir, "segmentations")
        if os.path.isdir(seg_dir):
            print(f"    [Fallback] No packed_anatomical_tensor.h5; layering base NIfTIs from {seg_dir}...")
            for fn in sorted(os.listdir(seg_dir)):
                if not fn.endswith(".nii.gz"):
                    continue
                clean = fn[:-7].lower()
                if _is_excluded_non_organ_mask(clean):
                    continue
                if has_fresh_ln and _is_lymph_station_name(clean):
                    continue
                try:
                    m_im = sitk.ReadImage(os.path.join(seg_dir, fn))
                    mask = sitk.GetArrayFromImage(m_im) > 0
                    if mask.shape == ct_shape and mask.any():
                        if _is_lung_label_name(clean):
                            deferred_lungs.append((clean, mask))
                            continue
                        max_anat_val = lbl_idx
                        max_anatomy[mask] = max_anat_val
                        labels_dict[str(lbl_idx)] = clean
                        if any(b in clean for b in ["bone", "femur", "hip", "sacrum", "vertebra", "rib", "sternum", "ilium", "ischium", "skull", "mandible"]):
                            bone_ids.append(lbl_idx)
                        if any(u in clean for u in ["bladder", "kidney", "lacrimal", "parotid", "submandibular"]):
                            exclusion_mask[mask] = 1
                        lbl_idx += 1
                except Exception as exc:
                    print(f"    [WARN] Skipping {fn}: {exc}")

    # Layer 1.5: Authoritative Lymph Node Stations (`lymph_nodes/` preferred, fallback `final_results_gpu.h5`)
    fresh_ln_count = 0
    ln_sources = set()
    if has_fresh_ln:
        for clean, m_ln, src_tag in iter_authoritative_lymph_node_masks(ct_shape, raw_dir):
            max_anatomy[m_ln] = lbl_idx
            labels_dict[str(lbl_idx)] = clean
            fresh_ln_count += 1
            ln_sources.add(src_tag.split("/")[0])
            lbl_idx += 1
        print(f"    Integrated {fresh_ln_count} authoritative LN stations (source={sorted(ln_sources)})")

    # Layer 2: Lungs ONLY — only anatomy allowed to override lymph node areas
    for clean, mask in deferred_lungs:
        max_anatomy[mask] = lbl_idx
        labels_dict[str(lbl_idx)] = clean
        lbl_idx += 1

    # Purge any dead labels (IDs that no longer appear in the max_anatomy array)
    live_ids = set(np.unique(max_anatomy))
    dead_keys = [k for k in labels_dict if int(k) not in live_ids]
    for k in dead_keys:
        del labels_dict[k]
    if dead_keys:
        print(f"    Purged {len(dead_keys)} dead label IDs from labels_dict")

    bone_atlas = np.isin(max_anatomy, bone_ids).astype(np.float32)
    skellytour = bone_atlas.copy()
    return max_anatomy, labels_dict, bone_ids, bone_atlas, skellytour, exclusion_mask


def compute_neural_edges(ct_arr, pet_arr, exclusion_mask, device="cuda:0"):
    """
    Step 7: Recomputes 3D neural edge probability maps and diffusivities using champion TotalSegEdgePDE models.
    """
    _script_dir = os.path.dirname(os.path.abspath(__file__))
    _model_dir = _script_dir if os.path.isfile(os.path.join(_script_dir, "totalseg_edge_pde_model.py")) else "/mnt/big/project_ssd/semiautomatic"
    if _model_dir not in sys.path:
        sys.path.insert(0, _model_dir)
    import torch
    from totalseg_edge_pde_model import TotalSegEdgePDE
    from totalseg_edge_pde_pet_model import TotalSegEdgePDE_PET

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"    Running TotalSegEdgePDE inference on {dev}...")

    # Load models (prefer self-contained repo assets, fallback to semiautomatic dir)
    repo_dual = os.path.join(WORKSPACE_DIR, "assets/models/totalseg_edge_pde/best_model.pth")
    ckpt_dual = repo_dual if os.path.isfile(repo_dual) else "/mnt/big/project_ssd/semiautomatic/checkpoints/totalseg_edge_pde/best_model.pth"
    m_dual = TotalSegEdgePDE().to(dev)
    d_st = torch.load(ckpt_dual, map_location=dev)
    m_dual.load_state_dict(d_st.get("model_state_dict", d_st))
    m_dual.eval()

    repo_pet = os.path.join(WORKSPACE_DIR, "assets/models/totalseg_edge_pde_pet/best_model.pth")
    ckpt_pet = repo_pet if os.path.isfile(repo_pet) else "/mnt/big/project_ssd/semiautomatic/checkpoints/totalseg_edge_pde_pet/best_model.pth"
    m_pet = TotalSegEdgePDE_PET().to(dev)
    p_st = torch.load(ckpt_pet, map_location=dev)
    m_pet.load_state_dict(p_st.get("model_state_dict", p_st))
    m_pet.eval()

    ct_norm = (np.clip(ct_arr, -1024.0, 1500.0) - (-200.0)) / 400.0
    pet_norm = np.clip(pet_arr, 0.0, 20.0) / 20.0

    def run_batched_sliding_window(model, inp_tensor, patch_size=64, step=48, batch_size=8):
        _, _, D, H, W = inp_tensor.shape
        out_edge = torch.zeros((D, H, W), dtype=torch.float32, device=dev)
        weight_map = torch.zeros((D, H, W), dtype=torch.float32, device=dev)

        z = np.sin(np.linspace(0, np.pi, patch_size))
        y = np.sin(np.linspace(0, np.pi, patch_size))
        x = np.sin(np.linspace(0, np.pi, patch_size))
        w3d = torch.from_numpy((z[:, None, None] * y[None, :, None] * x[None, None, :]).astype(np.float32)).to(dev)
        w3d = torch.clamp(w3d, min=1e-4)

        d_steps = list(range(0, D - patch_size + 1, step))
        if not d_steps or d_steps[-1] != D - patch_size: d_steps.append(max(0, D - patch_size))
        h_steps = list(range(0, H - patch_size + 1, step))
        if not h_steps or h_steps[-1] != H - patch_size: h_steps.append(max(0, H - patch_size))
        w_steps = list(range(0, W - patch_size + 1, step))
        if not w_steps or w_steps[-1] != W - patch_size: w_steps.append(max(0, W - patch_size))

        patches = [(d, h, w) for d in d_steps for h in h_steps for w in w_steps]

        with torch.no_grad():
            for i in range(0, len(patches), batch_size):
                b_coords = patches[i:i+batch_size]
                B = len(b_coords)
                C = inp_tensor.shape[1]
                b_inp = torch.empty((B, C, patch_size, patch_size, patch_size), dtype=torch.float32, device=dev)
                for j, (d, h, w) in enumerate(b_coords):
                    b_inp[j] = inp_tensor[0, :, d:d+patch_size, h:h+patch_size, w:w+patch_size]
                e_batch, _, _ = model.forward_edge(b_inp)
                for j, (d, h, w) in enumerate(b_coords):
                    out_edge[d:d+patch_size, h:h+patch_size, w:w+patch_size] += e_batch[j] * w3d
                    weight_map[d:d+patch_size, h:h+patch_size, w:w+patch_size] += w3d
        out_edge /= torch.clamp(weight_map, min=1e-6)
        res = torch.clamp(out_edge, 0.0, 1.0).cpu().numpy().astype(np.float32)
        del out_edge, weight_map, w3d
        torch.cuda.empty_cache()
        return res

    # 1. Combined (PET+CT) — keep existing dual model
    inp_dual = torch.from_numpy(np.stack([ct_norm, pet_norm], axis=0)).unsqueeze(0).to(dev)
    edge_comb = run_batched_sliding_window(m_dual, inp_dual, batch_size=8)
    del inp_dual, m_dual
    torch.cuda.empty_cache()

    # 2. Pure CT — default TotalSegEdgeNet v1 (High LR) model stored in repo
    from totalseg_edge_v1_model import infer_ct_edge_and_diffusivity_v1
    edge_ct, diff_ct = infer_ct_edge_and_diffusivity_v1(
        ct_arr, dev, exclusion_mask=exclusion_mask, patch_size=64, step=48, batch_size=8
    )

    # 3. Pure PET — keep existing PET model
    inp_pet = torch.from_numpy(pet_norm).unsqueeze(0).unsqueeze(0).to(dev)
    edge_pet = run_batched_sliding_window(m_pet, inp_pet, batch_size=8)
    del inp_pet, m_pet
    torch.cuda.empty_cache()

    diff_comb = np.clip(CHAMPION_EPS_D + (1.0 - CHAMPION_EPS_D) * np.exp(-CHAMPION_GAMMA * edge_comb), CHAMPION_EPS_D, 1.0).astype(np.float32)
    diff_pet = np.clip(CHAMPION_EPS_D + (1.0 - CHAMPION_EPS_D) * np.exp(-9.4069 * edge_pet), CHAMPION_EPS_D, 1.0).astype(np.float32)

    if exclusion_mask is not None:
        diff_comb[exclusion_mask > 0] = 0.0

    return edge_comb, edge_ct, edge_pet, diff_comb, diff_ct, diff_pet


def process_case(pat_id, gpu_id, xnat):
    """
    Executes the full 10-stage processing pipeline on the assigned GPU.
    """
    case_dir = os.path.join(OUT_BASE_DIR, pat_id)
    raw_dir = os.path.join(case_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    out_h5 = os.path.join(case_dir, "preprocessed_volumes.h5")

    print(f"\n================================================================================")
    print(f" [GPU {gpu_id}] Processing Case: {pat_id}")
    print(f"================================================================================")
    t_start = time.time()

    # Load Census info
    with open(CENSUS_PATH, "r") as cf:
        census = json.load(cf)
    pat_info = census.get(pat_id, {})
    subj_label = pat_info.get("subj_label", f"FDM_DPI-2024-7-KRN_Prostata_bimodal__PETPSMA_0__{pat_id}")
    subj_id = pat_info.get("subj_id")
    exp_id = pat_info.get("exp_id")

    # Step 1: Raw data acquisition & staging
    ct_dest = os.path.join(raw_dir, "Fixed_CT_Volume.nii.gz")
    local_cands = [
        os.path.join(LOCAL_RESTORED_CACHE, subj_label),
        os.path.join(LOCAL_XNAT_CACHE, subj_label),
        os.path.join(LOCAL_XNAT_CACHE, f"prostata_{pat_id}"),
    ]
    local_cache_dir = None
    for cand in local_cands:
        if os.path.isdir(cand):
            local_cache_dir = cand
            break
    if not local_cache_dir:
        local_cache_dir = os.path.join(LOCAL_XNAT_CACHE, f"prostata_{pat_id}")

    # Step 1.1: Fetch Fixed_CT_Volume.nii.gz
    # Always prioritize slicer_final from XNAT for exact cohort coordinate alignment
    if not os.path.isfile(ct_dest):
        sf_map = xnat.get_files_map(f"/data/projects/{PROJ_ID}/subjects/{subj_id}/resources/slicer_final/files?format=json")
        for k in ["Fixed_CT_Volume.nii.gz", "CT.nii.gz", "Fixed_CT_Volume.nii"]:
            if k in sf_map:
                xnat.download_file(sf_map[k], ct_dest)
                break
        if not os.path.isfile(ct_dest):
            # Check local restored cache strictly with full subj_label
            restored_cand = os.path.join(LOCAL_RESTORED_CACHE, subj_label, "Fixed_CT_Volume.nii.gz")
            if os.path.isfile(restored_cand) and os.path.getsize(restored_cand) > 100000:
                shutil.copyfile(restored_cand, ct_dest)
        if not os.path.isfile(ct_dest):
            # Fallback to slicer_2.2 / slicer / verification_scene.mrb
            for res_name in ["slicer_2.2", "slicer"]:
                res_map = xnat.get_files_map(f"/data/projects/{PROJ_ID}/subjects/{subj_id}/resources/{res_name}/files?format=json")
                for k in ["Fixed_CT_Volume.nii.gz", "CT.nii.gz", "Fixed_CT_Volume.nii"]:
                    if k in res_map:
                        xnat.download_file(res_map[k], ct_dest)
                        break
                if os.path.isfile(ct_dest):
                    break
                if "verification_scene.mrb" in res_map:
                    tmp_mrb = os.path.join(raw_dir, "verification_scene.mrb")
                    xnat.download_file(res_map["verification_scene.mrb"], tmp_mrb)
                    if os.path.isfile(tmp_mrb):
                        try:
                            with zipfile.ZipFile(tmp_mrb, "r") as z:
                                for zf in z.namelist():
                                    if "Fixed_CT" in zf or "CT.nii" in zf:
                                        with z.open(zf) as zsrc, open(ct_dest, "wb") as zdst:
                                            shutil.copyfileobj(zsrc, zdst)
                                        break
                        except Exception:
                            pass
                if os.path.isfile(ct_dest):
                    break

    if not os.path.isfile(ct_dest):
        raise RuntimeError(f"Missing Fixed_CT_Volume.nii.gz for {pat_id}")

    ct_img = safe_read_image(ct_dest)
    ct_arr = sitk.GetArrayFromImage(ct_img)
    ct_shape = ct_arr.shape

    # Download VISTA packed tensor & registry
    anat_h5 = os.path.join(raw_dir, "packed_anatomical_tensor.h5")
    anat_reg = os.path.join(raw_dir, "packed_anatomical_tensor_registry.json")
    if not os.path.isfile(anat_h5):
        for c in local_cands:
            cand_h5 = os.path.join(c, "packed_anatomical_tensor.h5")
            cand_reg = os.path.join(c, "packed_anatomical_tensor_registry.json")
            if os.path.isfile(cand_h5) and os.path.getsize(cand_h5) > 1000000:
                print(f"    Reusing local packed_anatomical_tensor.h5 from {c}")
                shutil.copyfile(cand_h5, anat_h5)
                if os.path.isfile(cand_reg):
                    shutil.copyfile(cand_reg, anat_reg)
                break
        if not os.path.isfile(anat_h5):
            af_map = xnat.get_files_map(f"/data/experiments/{exp_id}/resources/ANATOMICAL_TENSOR/files?format=json")
            if "packed_anatomical_tensor.h5" in af_map:
                xnat.download_file(af_map["packed_anatomical_tensor.h5"], anat_h5)
            if "packed_anatomical_tensor_registry.json" in af_map:
                xnat.download_file(af_map["packed_anatomical_tensor_registry.json"], anat_reg)

    # Download prostate segmentation & CT lesions
    pros_nii = os.path.join(raw_dir, "prostate_segmentation.nii.gz")
    if not os.path.isfile(pros_nii):
        for c in local_cands:
            cand_pros = os.path.join(c, "prostate_segmentation.nii.gz")
            if os.path.isfile(cand_pros) and os.path.getsize(cand_pros) > 10000:
                shutil.copyfile(cand_pros, pros_nii)
                break
        if not os.path.isfile(pros_nii):
            pf_map = xnat.get_files_map(f"/data/experiments/{exp_id}/resources/PROSTATE_SEGMENTATION/files?format=json")
            if "prostate_segmentation.nii.gz" in pf_map:
                xnat.download_file(pf_map["prostate_segmentation.nii.gz"], pros_nii)

    ct_lesions_dest = os.path.join(raw_dir, "NNUNET_OR_Processed_Lesions_CT.seg.nrrd")
    if not os.path.isfile(ct_lesions_dest):
        sf_map = xnat.get_files_map(f"/data/projects/{PROJ_ID}/subjects/{subj_id}/resources/slicer_final/files?format=json")
        for lk in ["NNUNET_OR_Processed_Lesions_CT.seg.nrrd", "Processed_Lesions_CT.seg.nrrd"]:
            if lk in sf_map:
                xnat.download_file(sf_map[lk], ct_lesions_dest)
                break

    # Download raw AC PET DICOM & Calibrate SUV
    pet_dcm_dir = os.path.join(raw_dir, "PET_AC_DICOM")
    uncorr_pet = os.path.join(local_cache_dir, "SUV.nii.gz")
    out_suv_dest = os.path.join(raw_dir, "SUV_PET_Image_0.nii.gz")
    download_ac_pet_dicom(xnat, exp_id, pet_dcm_dir, pat_id=pat_id, subj_label=subj_label)
    suv_img = calibrate_suv_image(pet_dcm_dir, ct_img, uncorr_pet, out_suv_dest)
    pet_arr = sitk.GetArrayFromImage(suv_img)

    # Step 2: Two-Stage Registration (Arun SVD + SWD Prostate)
    tfm_path = compute_two_stage_registration(ct_img, raw_dir, device=f"cuda:{gpu_id}", xnat=xnat, exp_id=exp_id)

    # Step 4: Julia GPU Lymph Node rules
    final_ln_h5 = os.path.join(raw_dir, "final_results_gpu.h5")
    if not os.path.isfile(final_ln_h5):
        for c in local_cands:
            cand_ln = os.path.join(c, "final_results_gpu.h5")
            if os.path.isfile(cand_ln) and os.path.getsize(cand_ln) > 1000000:
                print(f"    Reusing local final_results_gpu.h5 from {c}")
                shutil.copyfile(cand_ln, final_ln_h5)
                break
        if not os.path.isfile(final_ln_h5):
            ln_map = xnat.get_files_map(f"/data/experiments/{exp_id}/resources/LYMPH_NODE_RESULTS/files?format=json")
            for lk in ["final_results_gpu.h5", "lymph_node_results.h5", "lymph_nodes.h5"]:
                if lk in ln_map:
                    xnat.download_file(ln_map[lk], final_ln_h5)
                    break
    verify_external_lymph_node_results(case_dir, final_ln_h5)

    # Step 5: Anatomy Layering & Sanitation (purging temp)
    max_anat, anat_labels, bone_ids, bone_atlas, skellytour, excl_mask = layer_and_sanitize_ct_anatomy(ct_shape, raw_dir)

    # Merge CADS Task 556 (seminal_vesicle, sigmoid_colon, spinal_canal) and Task 558 (lacrimal glands, etc.)
    cads_556_arr, cads_558_arr = load_resampled_cads_arrays(case_dir, ref_img=ct_img)
    if cads_556_arr is not None or cads_558_arr is not None:
        max_anat, anat_labels = merge_cads_structures(
            max_anat,
            cads_556_arr=cads_556_arr,
            cads_558_arr=cads_558_arr,
            labels_dict=anat_labels,
            flip_y_cads=False
        )
        for lac_val in (533, 534):
            excl_mask[max_anat == lac_val] = 1

    # Step 6: Ground Truth Lesions & Overlap Matches
    ct_lesion_arr = np.zeros(ct_shape, dtype=np.int16)
    ct_seg_names = {}
    if os.path.isfile(ct_lesions_dest):
        try:
            cl_img = sitk.ReadImage(ct_lesions_dest)
            # Extract segment names from NRRD header metadata
            for k in cl_img.GetMetaDataKeys():
                if k.startswith("Segment") and k.endswith("_Name"):
                    prefix = k[:-5]
                    val_k = f"{prefix}_LabelValue"
                    if cl_img.HasMetaDataKey(val_k):
                        lv = str(int(cl_img.GetMetaData(val_k)))
                        ct_seg_names[lv] = cl_img.GetMetaData(k)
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
            if cl_img.GetSize() == ct_img.GetSize() and np.allclose(cl_img.GetSpacing(), ct_img.GetSpacing(), atol=1e-2) and np.allclose(cl_img.GetOrigin(), ct_img.GetOrigin(), atol=1e-1):
                ct_lesion_arr = sitk.GetArrayFromImage(cl_img).astype(np.int16)
            else:
                res_cl = sitk.Resample(cl_img, ct_img, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkInt16)
                ct_lesion_arr = sitk.GetArrayFromImage(res_cl).astype(np.int16)
            print(f"    [CT LESIONS] Loaded {len(np.unique(ct_lesion_arr)) - 1} segments ({(ct_lesion_arr > 0).sum()} voxels) from {os.path.basename(ct_lesions_dest)}")
        except Exception as e_cl:
            print(f"    [WARN] Failed to load/resample CT lesions: {e_cl}")

    # Step 3: Resample Moving MRI Sequences and Dedicated 8-Zone Prostate Anatomy
    sf_map = xnat.get_files_map(f"/data/projects/{PROJ_ID}/subjects/{subj_id}/resources/slicer_final/files?format=json")

    combined_mri_map = {}
    for fn, furi in sf_map.items():
        if classify_mri_modality(fn):
            combined_mri_map[fn] = furi

    for fname in os.listdir(raw_dir):
        if fname.endswith(".nii.gz") and not fname.startswith("Fixed_CT"):
            if classify_mri_modality(fname):
                combined_mri_map[fname] = os.path.join(raw_dir, fname)

    # Rank sequences before downloading to fetch only top-5 relevant axial series
    ranked_mri = select_ranked_mri_sequences(combined_mri_map)[:5]
    for seq in ranked_mri:
        loc_p = os.path.join(raw_dir, seq["fn"])
        if not os.path.isfile(loc_p):
            if seq["item"].startswith("/") or seq["item"].startswith("http"):
                xnat.download_file(seq["item"], loc_p)
        if os.path.isfile(loc_p):
            seq["item"] = loc_p

    tfm_obj = sitk.ReadTransform(tfm_path)

    # Dedicated 8-zone prostate anatomy + Gold Standard MRI lesion
    mri_anatomy_arr = np.zeros(ct_shape, dtype=np.uint16)
    mr_gold_arr = np.zeros(ct_shape, dtype=np.int16)

    if os.path.isfile(pros_nii):
        try:
            p_img = sitk.ReadImage(pros_nii)
            p_arr = sitk.GetArrayFromImage(p_img)

            # Label 9: Expert Gold Standard Lesion
            mr_l9 = (p_arr == 9).astype(np.uint8)
            if mr_l9.any():
                l9_img = sitk.GetImageFromArray(mr_l9)
                l9_img.CopyInformation(p_img)
                res_l9 = sitk.Resample(l9_img, ct_img, tfm_obj, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
                mr_gold_arr = sitk.GetArrayFromImage(res_l9).astype(np.int16)
                print(f"    [GOLD MR LESION] Found {mr_gold_arr.sum()} voxels of prostate lesion (Label 9) on MRI")

            # Labels 1..8: 8-zone prostate sub-segmentation
            p8_mask = (np.isin(p_arr, list(range(1, 9)))).astype(np.uint16) * p_arr
            if p8_mask.any():
                p8_img = sitk.GetImageFromArray(p8_mask)
                p8_img.CopyInformation(p_img)
                res_p8 = sitk.Resample(p8_img, ct_img, tfm_obj, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt16)
                mri_anatomy_arr = sitk.GetArrayFromImage(res_p8).astype(np.uint16)
                print(f"    [PROSTATE ANATOMY] Resampled 8-zone prostate anatomy (non-zero={(mri_anatomy_arr > 0).sum()} voxels)")
        except Exception as e:
            print(f"    [WARN] Prostate segmentation extraction error: {e}")

    # Native MRI lesion source is strictly Label 9 of prostate_segmentation.nii.gz
    # (Dataset501_ProstateZonesLesions). Do NOT fall back to NNUNET_OR_Processed_Lesions_MR.seg.nrrd,
    # which is PET nnUNet projected into CT space rather than native MRI lesion segmentation.
    mr_seg_names_raw = {}

    # Resample Primary T2 (TP 1)
    t2_arr = None
    if ranked_mri and ranked_mri[0]["mod"] == "T2":
        t2_info = ranked_mri[0]
        try:
            t2_im = sitk.ReadImage(t2_info["item"])
            already_on_ct_grid_t2 = (
                t2_im.GetSize() == ct_img.GetSize()
                and np.allclose(t2_im.GetSpacing(), ct_img.GetSpacing(), atol=1e-2)
                and np.allclose(t2_im.GetOrigin(), ct_img.GetOrigin(), atol=1.0)
            )
            res_t2 = sitk.Resample(t2_im, ct_img, sitk.Transform() if already_on_ct_grid_t2 else tfm_obj, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
            t2_arr = sitk.GetArrayFromImage(res_t2).astype(np.float32)
            if np.max(t2_arr) == 0.0 and already_on_ct_grid_t2:
                res_t2 = sitk.Resample(t2_im, ct_img, tfm_obj, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
                t2_arr = sitk.GetArrayFromImage(res_t2).astype(np.float32)
            t2_arr = np.maximum(0.0, t2_arr)
            pos = t2_arr[t2_arr > 0]
            if len(pos) > 0:
                p99 = float(np.percentile(pos, 99))
                if p99 > 0:
                    t2_arr = t2_arr * (1000.0 / p99)
        except Exception as e_t2:
            print(f"    [WARN] Failed to resample T2: {e_t2}")

    if t2_arr is None:
        t2_arr = ct_arr.copy()

    # Resample Additional MRI Sequences (ADC, DWI, T1, DCE)
    extra_mri_series = []
    tp_idx_counter = 2
    ref_t2_im = sitk.ReadImage(ranked_mri[0]["item"]) if (ranked_mri and ranked_mri[0]["mod"] == "T2") else None
    ref_adc_im = next((sitk.ReadImage(s["item"]) for s in ranked_mri if s["mod"] == "ADC"), None)
    for seq in (ranked_mri[1:] if (ranked_mri and ranked_mri[0]["mod"] == "T2") else ranked_mri):
        try:
            im = sitk.ReadImage(seq["item"])
            im = unpack_stacked_mri_volume(im, seq["mod"], seq["fn"], ref_t2=ref_t2_im, ref_adc=ref_adc_im)

            already_on_ct_grid = (
                im.GetSize() == ct_img.GetSize()
                and np.allclose(im.GetSpacing(), ct_img.GetSpacing(), atol=1e-2)
                and np.allclose(im.GetOrigin(), ct_img.GetOrigin(), atol=1.0)
            )
            res_im = sitk.Resample(im, ct_img, sitk.Transform() if already_on_ct_grid else tfm_obj, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
            arr = sitk.GetArrayFromImage(res_im).astype(np.float32)
            if np.max(arr) == 0.0 and already_on_ct_grid:
                res_im = sitk.Resample(im, ct_img, tfm_obj, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
                arr = sitk.GetArrayFromImage(res_im).astype(np.float32)
            arr = np.maximum(0.0, arr)
            pos = arr[arr > 0]
            if len(pos) > 0:
                p99 = float(np.percentile(pos, 99))
                scale = 1500.0 / max(p99, 1.0) if seq["mod"] == "ADC" else 1000.0 / max(p99, 1.0)
                arr = arr * scale

            diff_seq = compute_mri_diffusivity(arr, mri_anatomy=mri_anatomy_arr, exclusion_mask=excl_mask)
            extra_mri_series.append({
                "tp_idx": tp_idx_counter,
                "mod": seq["mod"],
                "fn": seq["fn"],
                "desc": f"{seq['mod']} MRI Registered",
                "arr": arr,
                "diff": diff_seq
            })
            tp_idx_counter += 1
        except Exception as e_seq:
            print(f"    [WARN] Failed to resample {seq['fn']}: {e_seq}")

    diff_mri = compute_mri_diffusivity(t2_arr, mri_anatomy=mri_anatomy_arr, exclusion_mask=excl_mask)

    # Compute matches.json
    matches = []
    if mr_gold_arr.any() and ct_lesion_arr.any():
        for cid in np.unique(ct_lesion_arr):
            if cid == 0:
                continue
            ov = int(np.sum((mr_gold_arr == 1) & (ct_lesion_arr == cid)))
            if ov > 0:
                matches.append({
                    "group_id": int(cid),
                    "lesion_type": "Prostate Primary Lesion",
                    "tp0_lid": int(cid),
                    "tp1_lid": 1,
                    "overlap_voxels": ov
                })

    # Step 7: Neural 3D Edges & Diffusivities on GPU
    edge_comb, edge_ct, edge_pet, diff_comb, diff_ct, diff_pet = compute_neural_edges(
        ct_arr, pet_arr, excl_mask, device=f"cuda:{gpu_id}"
    )

    # Step 8: Transverse Axis-1 Pre-flip & Centroids
    def flip_y(a):
        return np.flip(a, axis=1)

    ct_arr_f = flip_y(ct_arr)
    pet_arr_f = flip_y(pet_arr)
    ct_les_f = flip_y(ct_lesion_arr)
    mr_gold_f = flip_y(mr_gold_arr)
    max_anat_f = flip_y(max_anat)
    bone_atlas_f = flip_y(bone_atlas)
    skellytour_f = flip_y(skellytour)
    edge_comb_f = flip_y(edge_comb)
    edge_ct_f = flip_y(edge_ct)
    edge_pet_f = flip_y(edge_pet)
    diff_comb_f = flip_y(diff_comb)
    diff_ct_f = flip_y(diff_ct)
    diff_pet_f = flip_y(diff_pet)
    t2_arr_f = flip_y(t2_arr)
    diff_mri_f = flip_y(diff_mri)
    # MRI timepoints own their max_anatomy (8-zone prostate). Never fall back to the CT
    # atlas: CT max_anatomy must not be displayed over MRI (empty if no prostate seg).
    mri_anat_f = flip_y(mri_anatomy_arr)

    for s in extra_mri_series:
        s["arr_f"] = flip_y(s["arr"])
        s["diff_f"] = flip_y(s["diff"])

    # Unconditionally remove edge-slice technical artifact lesions (first 2 and last 2 Z slices)
    for i in [int(x) for x in np.unique(ct_les_f) if x > 0]:
        if str(i) not in ct_seg_names:
            ct_seg_names[str(i)] = f"Lesion {i}"
    rm_edge_ct = remove_edge_slice_lesions(ct_les_f, edge_slices=2)
    if rm_edge_ct:
        print(f"    [EDGE SLICE FILTER] Removed {len(rm_edge_ct)} edge-slice CT lesions (first/last 2 Z): {rm_edge_ct}")
        for r_lid in rm_edge_ct:
            ct_seg_names.pop(str(r_lid), None)
    mr_seg_names = (
        {str(lid): mr_seg_names_raw.get(str(lid), "Prostate Primary Lesion" if lid == 1 else f"Lesion {lid}")
         for lid in [int(x) for x in np.unique(mr_gold_f) if x > 0]}
        if mr_gold_f.any() else {}
    )
    if mr_gold_f.any():
        rm_edge_mr = remove_edge_slice_lesions(mr_gold_f, edge_slices=2)
        for r_mlid in rm_edge_mr:
            mr_seg_names.pop(str(r_mlid), None)
        rm_lac_mr, mr_labels, mr_organs = filter_lacrimal_lesions(
            mr_gold_f, max_anat_f, anat_labels, seg_names=mr_seg_names
        )
        for r_mlid in rm_lac_mr:
            mr_seg_names.pop(str(r_mlid), None)
        if not mr_seg_names_raw and mr_labels == [1]:
            mr_organs = {"1": "Prostate"}
            mr_seg_names = {"1": "Prostate Primary Lesion"}
    else:
        mr_labels, mr_organs, mr_seg_names = [], {}, {}

    # 1-based centroids
    centroids = {}
    for lid in ct_labels:
        zc, yc, xc = np.mean(np.argwhere(ct_les_f == lid), axis=0)
        centroids[f"tp0_lid{lid}"] = np.array([round(xc) + 1, round(yc) + 1, round(zc) + 1], dtype=np.int32)

    for mlid in mr_labels:
        zc, yc, xc = np.mean(np.argwhere(mr_gold_f == mlid), axis=0)
        centroids[f"tp1_lid{mlid}"] = np.array([round(xc) + 1, round(yc) + 1, round(zc) + 1], dtype=np.int32)

    all_mr_tps = [1] + [s["tp_idx"] for s in extra_mri_series]
    organ_mapping = {"0": ct_organs}
    segment_names_dict = {"0": ct_seg_names}
    for tp_i in all_mr_tps:
        organ_mapping[str(tp_i)] = dict(mr_organs) if mr_labels else {}
        segment_names_dict[str(tp_i)] = dict(mr_seg_names) if mr_labels else {}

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
            {
                "name": "PET_Lesions_1",
                "raw_lesion": f"Segment_{mlid}",
                "node": "child",
                "group_id": int(lid),
                "lesion": mr_seg_names.get(str(mlid), "Prostate Primary Lesion"),
            }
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

    scene_hierarchy = [
        {"name": "Fixed_CT_Volume_0", "type": "vtkMRMLScalarVolumeNode", "modality": "CT"},
        {"name": "SUV_PET_Image_0", "type": "vtkMRMLScalarVolumeNode", "modality": "PET"},
        {"name": "PET_Lesions_0", "type": "vtkMRMLSegmentationNode", "segments": [ct_seg_names.get(str(i)) for i in ct_labels]},
        {"name": "max_anatomy_fixed_ct_0", "source": "max_anatomy.nii.gz", "type": "vtkMRMLSegmentationNode"},
        {"name": "skellytour_fixed_ct_0", "source": "skellytour.nii.gz", "type": "vtkMRMLSegmentationNode"},
        {
            "name": "Transform_FollowUp_to_Baseline_1",
            "type": "vtkMRMLLinearTransformNode",
            "transform_type": "Rigid/Affine (Linear)",
            "modality": "T2",
            "children": [
                {"name": "Fixed_CT_Volume_1", "type": "vtkMRMLScalarVolumeNode", "modality": "T2", "series_description": "T2 MRI Registered"},
                {"name": "SUV_PET_Image_1", "type": "vtkMRMLScalarVolumeNode", "modality": "PET"},
                {"name": "PET_Lesions_1", "type": "vtkMRMLSegmentationNode", "segments": list(mr_seg_names.values())},
                {"name": "max_anatomy_fixed_ct_1", "source": "max_anatomy.nii.gz", "type": "vtkMRMLSegmentationNode"}
            ]
        }
    ]

    for s in extra_mri_series:
        scene_hierarchy.append({
            "name": f"Transform_FollowUp_to_Baseline_{s['tp_idx']}",
            "type": "vtkMRMLLinearTransformNode",
            "transform_type": "Rigid/Affine (Linear)",
            "modality": s["mod"],
            "children": [
                {"name": f"Fixed_CT_Volume_{s['tp_idx']}", "type": "vtkMRMLScalarVolumeNode", "modality": s["mod"], "series_description": s["desc"]},
                {"name": f"SUV_PET_Image_{s['tp_idx']}", "type": "vtkMRMLScalarVolumeNode", "modality": "PET"},
                {"name": f"PET_Lesions_{s['tp_idx']}", "type": "vtkMRMLSegmentationNode", "segments": list(mr_seg_names.values())},
                {"name": f"max_anatomy_fixed_ct_{s['tp_idx']}", "source": "max_anatomy.nii.gz", "type": "vtkMRMLSegmentationNode"}
            ]
        })

    # Step 9: Lossless HDF5 Packaging (libver="v110", gzip-4 + shuffle filter)
    print(f"    Writing lossless preprocessed_volumes.h5 (libver='v110', gzip-4 + shuffle)...")
    tmp_h5 = out_h5 + ".tmp"
    if os.path.isfile(tmp_h5):
        os.remove(tmp_h5)
    with h5py.File(tmp_h5, "w", libver="v110") as h5:
        sp_arr = np.array(ct_img.GetSpacing(), dtype=np.float64)
        orig_arr = np.array(ct_img.GetOrigin(), dtype=np.float64)
        dir_arr = np.array(ct_img.GetDirection(), dtype=np.float64)

        def _set_spatial_attrs(ds):
            ds.attrs["spacing"] = sp_arr
            ds.attrs["origin"] = orig_arr
            ds.attrs["direction"] = dir_arr

        # BASELINE Group
        b = h5.create_group("BASELINE")
        _set_spatial_attrs(b)
        _set_spatial_attrs(b.create_dataset("Fixed_CT_Volume_0.nii.gz", data=ct_arr_f, compression="gzip", compression_opts=4, shuffle=True))
        _set_spatial_attrs(b.create_dataset("SUV_PET_Image_0.nii.gz", data=pet_arr_f, compression="gzip", compression_opts=4, shuffle=True))
        _set_spatial_attrs(b.create_dataset("PET_Lesions_0.nii.gz", data=ct_les_f, compression="gzip", compression_opts=4, shuffle=True))
        _set_spatial_attrs(b.create_dataset("max_anatomy.nii.gz", data=max_anat_f, compression="gzip", compression_opts=4, shuffle=True))
        _set_spatial_attrs(b.create_dataset("skellytour.nii.gz", data=skellytour_f, compression="gzip", compression_opts=4, shuffle=True))
        _set_spatial_attrs(b.create_dataset("diffusivity", data=diff_comb_f, compression="gzip", compression_opts=4, shuffle=True))
        _set_spatial_attrs(b.create_dataset("edge_ct", data=edge_ct_f, compression="gzip", compression_opts=4, shuffle=True))
        _set_spatial_attrs(b.create_dataset("diffusivity_ct", data=diff_ct_f, compression="gzip", compression_opts=4, shuffle=True))
        _set_spatial_attrs(b.create_dataset("edge_pet", data=edge_pet_f, compression="gzip", compression_opts=4, shuffle=True))
        _set_spatial_attrs(b.create_dataset("diffusivity_pet", data=diff_pet_f, compression="gzip", compression_opts=4, shuffle=True))

        # ATLAS Group
        a = h5.create_group("ATLAS")
        _set_spatial_attrs(a.create_dataset("max_anatomy", data=max_anat_f, compression="gzip", compression_opts=4, shuffle=True))
        _set_spatial_attrs(a.create_dataset("bone_atlas", data=bone_atlas_f, compression="gzip", compression_opts=4, shuffle=True))
        _set_spatial_attrs(a.create_dataset("skellytour", data=skellytour_f, compression="gzip", compression_opts=4, shuffle=True))

        # Timepoint 1: Moving MRI T2
        mri_grp = h5.create_group("TFM_Transform_FollowUp_to_Baseline_1.tfm")
        _set_spatial_attrs(mri_grp.create_dataset("Fixed_CT_Volume_1.nii.gz", data=t2_arr_f, compression="gzip", compression_opts=4, shuffle=True))
        _set_spatial_attrs(mri_grp.create_dataset("SUV_PET_Image_1.nii.gz", data=pet_arr_f, compression="gzip", compression_opts=4, shuffle=True))
        _set_spatial_attrs(mri_grp.create_dataset("PET_Lesions_1.nii.gz", data=mr_gold_f, compression="gzip", compression_opts=4, shuffle=True))
        _set_spatial_attrs(mri_grp.create_dataset("max_anatomy.nii.gz", data=mri_anat_f, compression="gzip", compression_opts=4, shuffle=True))
        _set_spatial_attrs(mri_grp.create_dataset("diffusivity", data=diff_mri_f, compression="gzip", compression_opts=4, shuffle=True))

        # Additional MRI timepoints (2..N)
        for s in extra_mri_series:
            tp_i = s["tp_idx"]
            tp_grp = h5.create_group(f"TFM_Transform_FollowUp_to_Baseline_{tp_i}.tfm")
            _set_spatial_attrs(tp_grp.create_dataset(f"Fixed_CT_Volume_{tp_i}.nii.gz", data=s["arr_f"], compression="gzip", compression_opts=4, shuffle=True))
            _set_spatial_attrs(tp_grp.create_dataset(f"SUV_PET_Image_{tp_i}.nii.gz", data=pet_arr_f, compression="gzip", compression_opts=4, shuffle=True))
            _set_spatial_attrs(tp_grp.create_dataset(f"PET_Lesions_{tp_i}.nii.gz", data=mr_gold_f, compression="gzip", compression_opts=4, shuffle=True))
            _set_spatial_attrs(tp_grp.create_dataset("max_anatomy.nii.gz", data=mri_anat_f, compression="gzip", compression_opts=4, shuffle=True))
            _set_spatial_attrs(tp_grp.create_dataset("diffusivity", data=s["diff_f"], compression="gzip", compression_opts=4, shuffle=True))

        # CENTROIDS Group
        c_grp = h5.create_group("CENTROIDS")
        for ck, cv in centroids.items():
            c_grp.create_dataset(ck, data=cv)

        # _meta_ Group
        m_grp = h5.create_group("_meta_")
        m_grp.create_dataset("preflipped", data=np.int64(1))
        m_grp.create_dataset("bone_label_ids", data=np.array(bone_ids, dtype=np.int32))
        m_grp.create_dataset("matches.json", data=json.dumps(matches))
        m_grp.create_dataset("max_anatomy_labels.json", data=json.dumps(anat_labels))
        m_grp.create_dataset("prostate_anatomy_labels.json", data=json.dumps(PROSTATE_ZONE_LABELS))
        m_grp.create_dataset("custom_options.json", data=json.dumps({"metadata_version": "2.0"}))
        meta_payload = {"patient_id": pat_id, "case_id": pat_id}
        try:
            from populate_radiological_reports import EXCEL_PATH as _RPT_XLSX, load_excel_reports as _load_rpt, build_metadata_dict as _build_rpt
            _pid_m = re.search(r"\d+", pat_id)
            if _pid_m and os.path.isfile(_RPT_XLSX):
                _recs = _load_rpt(_RPT_XLSX)
                _pid = int(_pid_m.group())
                if _pid in _recs:
                    meta_payload = _build_rpt(meta_payload, pat_id, _recs[_pid], {})
        except Exception as _re:
            print(f" [GPU {gpu_id}] Note: radiological report metadata skipped for {pat_id}: {_re}")
        m_grp.create_dataset("metadata.json", data=json.dumps(meta_payload, ensure_ascii=False))
        m_grp.create_dataset("modification_status.json", data=json.dumps({"manually_modified": False, "modified_by": "", "last_modified": ""}))
        m_grp.create_dataset("scene_hierarchy.json", data=json.dumps(scene_hierarchy))
        m_grp.create_dataset("organ_mapping", data=json.dumps(organ_mapping))
        m_grp.create_dataset("segment_names.json", data=json.dumps(segment_names_dict))

    try:
        api_base, api_key, llm_model = get_llm_config()
        if api_key:
            compute_and_store_semantic_filter(tmp_h5, api_base, api_key, model=llm_model, force=True)
    except Exception as _sfe:
        print(f" [GPU {gpu_id}] Note: semantic_filter skipped for {pat_id}: {_sfe}")

    os.replace(tmp_h5, out_h5)

    try:
        cache_dir = os.path.join(os.path.expanduser("~/.medeye3d/xnat_cache/Prostata_bimodal_PIPELINE"), subj_label)
        os.makedirs(cache_dir, exist_ok=True)
        shutil.copyfile(out_h5, os.path.join(cache_dir, f"{subj_label}_preprocessed.h5"))
    except Exception as _ce:
        print(f"    [WARN] Failed to sync xnat_cache for {pat_id}: {_ce}")

    # Step 10: Headless Verification
    with h5py.File(out_h5, "r") as test_h5:
        assert "_meta_" in test_h5
        assert test_h5["_meta_"]["preflipped"][()] == 1
        assert "BASELINE" in test_h5

    elapsed = time.time() - t_start
    size_mb = os.path.getsize(out_h5) / (1024 * 1024)
    print(f" [GPU {gpu_id}] ✅ Successfully processed {pat_id} in {elapsed:.1f}s ({size_mb:.1f} MB)!")
    return out_h5, tfm_path, elapsed


def upload_case_worker(upload_q, xnat, progress, progress_lock):
    """Asynchronous background worker that streams finished HDF5 packages to XNAT."""
    while True:
        item = upload_q.get()
        if item is None:
            break
        pat_id, subj_id, exp_id, subj_label, h5_path, tfm_path = item
        remote_h5 = f"{subj_label}_preprocessed.h5"

        print(f"  [UPLOAD] Streaming {pat_id} ({os.path.getsize(h5_path)/(1024*1024):.1f} MB) to XNAT Subject MEDEYE3D...")
        t0 = time.time()
        # Ensure resources exist
        xnat.request("PUT", f"/data/projects/{PROJ_ID}/subjects/{subj_id}/resources/MEDEYE3D")
        xnat.request("PUT", f"/data/projects/{PROJ_ID}/subjects/{subj_id}/resources/ANNOTATIONS")

        # Upload HDF5 to Subject MEDEYE3D
        subj_h5_uri = f"/data/projects/{PROJ_ID}/subjects/{subj_id}/resources/MEDEYE3D/files/{remote_h5}?overwrite=true"
        ok1 = xnat.upload_file_streaming(subj_h5_uri, h5_path)

        # Upload Transform to Subject & Experiment MEDEYE3D
        if os.path.isfile(tfm_path):
            tfm_uri = f"/data/projects/{PROJ_ID}/subjects/{subj_id}/resources/MEDEYE3D/files/Transform_FollowUp_to_Baseline_1.tfm?overwrite=true"
            xnat.upload_file_streaming(tfm_uri, tfm_path)
            if exp_id:
                xnat.request("PUT", f"/data/experiments/{exp_id}/resources/MEDEYE3D")
                exp_tfm_uri = f"/data/experiments/{exp_id}/resources/MEDEYE3D/files/Transform_FollowUp_to_Baseline_1.tfm?overwrite=true"
                xnat.upload_file_streaming(exp_tfm_uri, tfm_path)

        # Upload status.json
        status_payload = json.dumps({
            "status": "PREPROCESSED",
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "patient_id": pat_id,
            "subject_id": subj_id,
            "manually_modified": False,
            "modified_by": "",
            "last_modified": ""
        })
        xnat.request("PUT", f"/data/projects/{PROJ_ID}/subjects/{subj_id}/resources/ANNOTATIONS/files/status.json?overwrite=true&inbody=true",
                     data=status_payload, headers={"Content-Type": "application/json"})

        if ok1:
            print(f"  [UPLOAD] ✓ Successfully uploaded {pat_id} in {time.time()-t0:.1f}s!")
            with progress_lock:
                uploaded = set(progress.get("uploaded", []))
                uploaded.add(pat_id)
                progress["uploaded"] = sorted(list(uploaded), key=lambda x: int(re.search(r"\d+", x).group()))
                progress["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
                with open(PROGRESS_JSON, "w") as pf:
                    json.dump(progress, pf, indent=2)
        else:
            print(f"  [UPLOAD] ⚠ Warning: Upload for {pat_id} returned non-200.")
        upload_q.task_done()


def main():
    parser = argparse.ArgumentParser(description="Dual-GPU Cohort Processor for Prostata_bimodal_PIPELINE")
    parser.add_argument("--gpus", nargs="*", type=int, default=[0, 1], help="GPU IDs to use (default: [0, 1])")
    parser.add_argument("--cases", nargs="*", help="Specific case IDs to process (e.g. Pat1 Pat2 Pat51)")
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of cases to process")
    parser.add_argument("--force", action="store_true", help="Force re-processing even if preprocessed_volumes.h5 exists")
    args = parser.parse_args()

    xnat = XnatManager()

    with open(CENSUS_PATH, "r") as cf:
        census = json.load(cf)

    # Sort all cases Pat1 ... Pat133
    all_pids = sorted(census.keys(), key=lambda x: int(re.search(r"\d+", x).group()) if re.search(r"\d+", x) else 9999)
    if args.cases:
        all_pids = [p for p in all_pids if p in args.cases]
    if args.limit:
        all_pids = all_pids[:args.limit]

    # Load progress
    progress = {}
    if os.path.isfile(PROGRESS_JSON):
        try:
            with open(PROGRESS_JSON, "r") as pf:
                progress = json.load(pf)
        except Exception:
            pass

    completed = set(progress.get("completed", []))
    uploaded = set(progress.get("uploaded", []))
    queue_cases = [p for p in all_pids if p not in uploaded or args.force]

    print("=" * 80)
    print(f" DUAL-GPU PROSTATA BIMODAL COHORT PROCESSOR")
    print(f" Total Cohort: {len(all_pids)} | Pending Queue: {len(queue_cases)} | Already Uploaded: {len(uploaded)}")
    print(f" Active GPUs: {args.gpus}")
    print("=" * 80)

    # Launch background upload threads
    upload_q = queue.Queue()
    progress_lock = threading.Lock()
    upload_threads = []
    for _ in range(3):
        up_t = threading.Thread(target=upload_case_worker, args=(upload_q, xnat, progress, progress_lock), daemon=True)
        up_t.start()
        upload_threads.append(up_t)

    # Case dispatch queue
    case_q = queue.Queue()
    for p in queue_cases:
        case_q.put(p)

    def worker_loop(gpu_id):
        if torch.cuda.is_available():
            torch.cuda.set_device(gpu_id)
        while not case_q.empty():
            try:
                pid = case_q.get_nowait()
            except queue.Empty:
                break

            try:
                h5_p, tfm_p, duration = process_case(pid, gpu_id, xnat)
                info = census[pid]
                upload_q.put((pid, info["subj_id"], info["exp_id"], info["subj_label"], h5_p, tfm_p))

                with progress_lock:
                    completed.add(pid)
                    progress["completed"] = sorted(list(completed), key=lambda x: int(re.search(r"\d+", x).group()))
                    progress["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
                    with open(PROGRESS_JSON, "w") as pf:
                        json.dump(progress, pf, indent=2)

                print(f"[COHORT PROGRESS] Done {len(completed)}/{len(all_pids)} cases | Remaining in queue: {case_q.qsize()}")
            except Exception as e:
                import traceback
                print(f"[GPU {gpu_id}] ❌ Error on {pid}: {e}\n{traceback.format_exc()}")
            finally:
                case_q.task_done()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    threads = []
    for gid in args.gpus:
        t = threading.Thread(target=worker_loop, args=(gid,), daemon=True)
        t.start()
        threads.append(t)

    for t in threads:
        t.join()

    # Wait for uploads to complete
    upload_q.join()
    print("\n" + "=" * 80)
    print(f" COHORT PROCESSING COMPLETE! Successfully processed & uploaded {len(completed)}/{len(all_pids)} cases.")
    print("=" * 80)


if __name__ == "__main__":
    main()
