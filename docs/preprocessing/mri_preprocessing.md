# MRI Preprocessing Guide (`Prostata_bimodal_PIPELINE` & Multimodal MRI)

This guide covers the complete MRI preprocessing workflow used in **MedEye3d.jl** to select, repair, segment, register, resample, and extract boundary diffusivities from multiparametric prostate MRI (**`T2`**, **`ADC`**, **`DWI`**, **`T1`**, **`DCE`**) into baseline CT space (`TFM_Transform_FollowUp_to_Baseline_<k>.tfm`), as well as notes on the companion Head & Neck MRI multi-model stack.

---

## 1. MRI Modality Selection, Ranking & Quantitative Cleanup

Clinical DICOM-to-NIfTI conversions from XNAT `*_MRI_*` experiments often contain multiple sagittal/coronal/axial scans, mixed $b$-value stacks, truncated series names, exponential ADC maps (`eADC`), and RGB fused perfusion overlays that would degrade registration and segmentation if ingested naively.

[`batch_process_cohort_dual_gpu.py`](../../scripts/preprocessing/batch_process_cohort_dual_gpu.py) and [`repair_cohort_adc_and_dwi.py`](../../scripts/preprocessing/repair_cohort_adc_and_dwi.py) enforce the following deterministic selection and cleanup rules:

### 1.1. Modality Classification (`classify_mri_modality` & `select_ranked_mri_sequences`)
1. **Axial T2W Priority**: Prefers axial `T2_TSE_RL` over sagittal `T2_TSE_FH` or coronal `T2` (`MOD_PRIORITY`), ensuring crisp isotropic/axial pelvic plane geometry for `TP 1` (MRI Quad Top-Left / T2 anchor).
2. **Quantitative `ADC` Recovery (`_is_quant_adc_fn`)**:
   - Recovers misnamed/truncated quantitative ADC series (`dDWI`, `dWIP`, `IsoADC`, `ddADC`, truncated `s)_*` / `s):*`, and `DWI` volumes whose DICOM `ImageType` header reports `ADC`).
   - Explicitly deprioritizes exponential ADC (`eADC`) so quantitative apparent diffusion coefficients are loaded into the `ADC` panel.
3. **RGB Overlay Exclusion**: Multi-component RGB perfusion/kinetic maps (`SamplesPerPixel == 3` / vector pixels) are automatically skipped so scalar `DCE` / `T1` channels remain strictly single-channel floats.
4. **DCE Physical Slice Centering Fallback**: When a dynamic contrast series header origin drifts by $>25\,\text{mm}$ along the slice normal relative to reference T2, its physical Z origin is re-centered to the T2 midpoint before resampling.

### 1.2. Stacked & Interleaved DWI Unpacking (`unpack_stacked_mri_volume`)
Many vendor DWI exports pack multiple $b$-values into a single 3D array:
- **Interleaved alternating slices** ($b=0$ and $b_{\text{high}}$ alternating even/odd, detected via even/odd slice mean ratio $\ge 1.5$ or $\le 1/1.5$): Unpacks only the high-$b$-value sub-stack and doubles `sp_z` (`2 * spacing[2]`) so physical slice spacing matches `ref_t2` / `ref_adc`.
- **Contiguous multi-$b$ blocks**: Splits equal-sized $Z$ blocks matching `ref_t2` slice count and selects the highest-$b$ block.

```bash
# Repair / backfill quantitative ADC and unpacked DWI across cases
python3 scripts/preprocessing/repair_cohort_adc_and_dwi.py --upload-xnat --skip-synced
```

---

## 2. Native MRI Prostate Zonal & Tumor AI Segmentation (`Dataset501`)

Prostate regional zones and intraprostatic lesions are segmented natively on MRI **before** CT resampling using **`Dataset501_ProstateZonesLesions`** (nnU-Net v2 3D full-res, 5-fold ensemble in [`models/Dataset501_ProstateZonesLesions`](../../models/Dataset501_ProstateZonesLesions)):

### 2.1. Three-Channel Input Preparation
In [`run_prostate_seg_missing.py`](../../scripts/preprocessing/run_prostate_seg_missing.py):
- **Channel 0 (`_0000`)**: Axial `T2W` (`Float32`, reference MRI grid).
- **Channel 1 (`_0001`)**: Quantitative `ADC` resampled onto `T2W` (`sitkLinear`).
- **Channel 2 (`_0002`)**: Unpacked high-$b$-value `DWI` resampled onto `T2W` (`sitkLinear`).

### 2.2. Output Labels & Viewer Invariants
- **Labels `1..8` (`TFM_*/max_anatomy.nii.gz`)**:
  - `1`: `PZ` (Peripheral Zone)
  - `2`: `TZ` (Transition Zone)
  - `3`: `CZ` (Central Zone)
  - `4`: `AFS` (Anterior Fibromuscular Stroma)
  - `5`: `UR` (Urethra)
  - `6`: `PG` (Prostate Gland aggregate)
  - `7`: `SV_L` (Left Seminal Vesicle)
  - `8`: `SV_R` (Right Seminal Vesicle)
- **Label `9` -> MRI Lesion Mask (`TFM_*/PET_Lesions_<k>.nii.gz`)**:
  - `(prostate_segmentation == 9)` is extracted and mapped to discrete lesion ID `1` on MRI timepoints.
  - Cases with no MRI tumor (`Label 9` empty) cleanly contain `0` MRI lesion voxels.
  - **Strict Invariant**: `NNUNET_OR_Processed_Lesions_MR.seg.nrrd` is **never** used as an MRI lesion source (it stores PSMA PET nnU-Net predictions).

```bash
# Generate missing Dataset501 prostate segmentations and inject into HDF5 + XNAT
CUDA_VISIBLE_DEVICES=1 python3 scripts/preprocessing/run_prostate_seg_missing.py --upload-xnat
```

### 2.3. Companion Prostate & Multimodal MRI Models
- **`Prostate158`** ([`scripts/ai/run_prostate158_inference.py`](../../scripts/ai/run_prostate158_inference.py)): MONAI 3D UNet weights (`models/prostate158/{anatomy,tumor}.pt`, 0.5 mm isotropic RAS) from [Zenodo 7040585](https://zenodo.org/records/7040585).
- **`MedSAM2`** ([`scripts/ai/run_medsam2_inference.py`](../../scripts/ai/run_medsam2_inference.py)): 3D slice-propagated bounding-box segmentation using `models/medsam2/MedSAM2_latest.pt` from [`wanglab/MedSAM2`](https://huggingface.co/wanglab/MedSAM2).
- **Whole-Body / Head & Neck MRI Ensemble** (via `lymph_node_rules` [`scripts/assemble_mri_real_models.py`](https://github.com/jakubMitura14/lymph_node_rules)): Combines **TotalSegmentator MR** (`total_mr`, `vertebrae_mr`), **VIBESegmentator**, **MuscleMap MRI**, and **VoxTell** when segmenting H&N or whole-body MRI cohorts.

---

## 3. Two-Stage CT–MRI Registration

Rigid image intensity registration between whole-body CT and dedicated high-resolution pelvic mpMRI fails due to large field-of-view asymmetry, patient couch posture, and bladder/rectum filling. [`docs/register_ct_mri.py`](../register_ct_mri.py) and [`scripts/preprocessing/repair_cohort_mri_registration.py`](../../scripts/preprocessing/repair_cohort_mri_registration.py) perform a two-stage geometric alignment:

1. **Stage 1 — Medial Bone Landmark Procrustes Alignment (`Arun SVD`)**:
   - Extracts pelvic bone surfaces from CT (`TotalSegmentator` `femur_left`, `femur_right`, `hip_left`, `hip_right`) and MRI (`TotalSegmentator --task total_mr`, cached at `raw/totalseg_mr_ml.nii.gz`).
   - Samples the most medial landmarks (`_medial_centroid`) per bilateral bone pair to compute an exact rigid/Procrustes initialization robust to bladder filling differences (`urinary_bladder` is intentionally excluded).
2. **Stage 2 — Differentiable Sliced Wasserstein Distance (SWD) Prostate Surface Refinement (GPU)**:
   - Samples 3D surface point clouds from the CT `prostate` mask and MRI prostate zone union (`Labels 1..6` of `prostate_segmentation.nii.gz`).
   - Optimizes the 6-DoF transform on GPU by minimizing Sliced Wasserstein Distance + center-of-mass regularization.
   - Outputs `raw/Transform_Landmark_SWD.h5` (and `.tfm`), uploaded to XNAT `CT_MRI_REGISTRATION`.
3. **Resampling & Verification**:
   - All selected MRI modalities (`T2`, `ADC`, `DWI`, `T1`, `DCE`), the 8-zone `max_anatomy`, and `Label 9` lesion mask are resampled onto `BASELINE/Fixed_CT_Volume_0.nii.gz` (`sitkLinear` for intensities, `sitkNearestNeighbor` for labels) and stored under `TFM_Transform_FollowUp_to_Baseline_<k>.tfm/`.
   - **Invariant**: Whole-body CT `max_anatomy` is **never** written into `TFM_*` MRI groups.
   - [`audit_full_cohort.py`](../../scripts/preprocessing/audit_full_cohort.py) verifies registered CT–MRI prostate Dice (`audit_full_cohort.py` without `--no-dice`).

```bash
# Recompute CT-MRI registrations & resample all MRI timepoints
python3 scripts/preprocessing/repair_cohort_mri_registration.py --upload-xnat --skip-synced
```

---

## 4. MRI Boundary Extraction & Heat-GDT Diffusivity (`compute_mri_diffusivity`)

Because PET+CT neural edge models are trained on Hounsfield Units + SUV rather than uncalibrated MRI signal intensities, MRI timepoints compute dedicated intensity-gradient + prostate-capsule diffusivities (`compute_mri_diffusivity()` in [`batch_process_cohort_dual_gpu.py`](../../scripts/preprocessing/batch_process_cohort_dual_gpu.py)):

1. **Percentile Normalization**:
   $$\text{MRI}_{\text{norm}} = \text{clip}\!\left(\frac{\text{MRI}}{P_{99}(\text{MRI} > 0)},\; 0,\; 1\right)$$
2. **3D Gradient Sigmoid Edge Probability**:
   - Computes 3D central finite differences $(\nabla_z, \nabla_y, \nabla_x)$ smoothed with $\sigma = 0.8$ Gaussian filter and maps through a shifted logistic edge curve ($E_{\text{mri}} \in [0, 1]$).
3. **Prostate Capsule Boundary Reinforcement**:
   - Whenever 8-zone `mri_anatomy` (`TFM_*/max_anatomy.nii.gz`) is present, extracts the prostate capsule gradient $\min(1, 2\|\nabla \mathbb{1}_{\text{prostate}}\|)$ and sets $E_{\text{mri}} = \max(E_{\text{mri}}, E_{\text{capsule}})$.
4. **Exponential Diffusivity Mapping**:
   $$D_{\text{mri}}(x) = \epsilon_D + (1 - \epsilon_D)\exp\!\bigl(-\gamma E_{\text{mri}}(x)\bigr), \qquad \gamma = 10.095886,\; \epsilon_D = 10^{-5}$$
   Stored at `TFM_Transform_FollowUp_to_Baseline_<k>.tfm/diffusivity` for every MRI sequence (`T2`, `ADC`, `DWI`, `T1`, `DCE`), masking `exclusion_mask` voxels to `0.0` so interactive Heat-GDT works seamlessly in **MRI Quad View (`Y` / `Shift+Y`)**.

---

## 5. End-to-End Turnkey Run from Base PET/CT + MRI + Lesions Only

Starting purely from baseline CT, AC PET (or DICOM dir), CT lesion mask, and raw MRI NIfTIs (`T2`, `ADC`, `DWI`, `T1`, `DCE`) with no precomputed masks or transforms:
```bash
CUDA_VISIBLE_DEVICES=1 python3 scripts/preprocessing/preprocess_from_raw.py \
  --case-dir /path/to/case_dir \
  --mode bimodal \
  --ct /path/to/Fixed_CT_Volume.nii.gz \
  --pet /path/to/SUV_PET_Image_0.nii.gz \
  --ct-lesions /path/to/NNUNET_OR_Processed_Lesions_CT.seg.nrrd \
  --mri-dir /path/to/raw_mri_niftis \
  --gpu 1 --fast-ts
```
