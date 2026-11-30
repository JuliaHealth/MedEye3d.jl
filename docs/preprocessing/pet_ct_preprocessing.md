# PET/CT Preprocessing Guide (`preprocessed_volumes.h5`)

This guide documents every stage required to convert raw **PET/CT** acquisitions (whole-body $^{68}\text{Ga}$-PSMA, $^{18}\text{F}$-PSMA, or $^{18}\text{F}$-FDG PET/CT) into a fully populated, display-ready **`preprocessed_volumes.h5`** file with anatomical atlases, authoritative lymph node stations, CADS refinements, semi-supervised Heat-GDT edge/diffusivity fields, clean lesion labels, semantic filters, and radiological reports.

---

## 1. Required Base Inputs (From-Scratch Execution)

Starting strictly from **base images + lesion segmentations only** (with no precomputed TotalSegmentator, MuscleMap, NV-Segment, SlicerDental, Skellytour, `lymph_node_rules`, or CADS files), the pipeline requires only:

1. **Baseline CT (`Fixed_CT_Volume_0.nii.gz` or `Fixed_CT_Volume.nii.gz`)**: Whole-body CT in Hounsfield Units (HU). Defines the canonical `(Z, Y, X)` spatial grid (`spacing`, `origin`, `direction`).
2. **Quantitative SUV PET (`SUV_PET_Image_0.nii.gz` or raw AC PET DICOM directory)**: Resampled onto the baseline CT grid with true SUV `[g/mL]` intensities (auto-calibrated from AC DICOM via [`scripts/suvs.py`](../../scripts/suvs.py) when `--pet-dicom-dir` is supplied).
3. **Baseline Lesion Segmentation (`NNUNET_OR_Processed_Lesions_CT.seg.nrrd` or `PET_Lesions_0.nii.gz`)**: Discrete `Int16` label mask (`0` = background, `1..N` = distinct lesions).

All downstream components — whole-body anatomy, `lymph_node_rules` GPU DAG station masks, CADS `531..539` structures, optional `Dataset501` + CT–MRI registration, neural edge/diffusivity volumes, and pre-flipped `preprocessed_volumes.h5` — are generated end-to-end by [`preprocess_from_raw.py`](../../scripts/preprocessing/preprocess_from_raw.py):

```bash
CUDA_VISIBLE_DEVICES=1 python3 scripts/preprocessing/preprocess_from_raw.py \
  --case-dir /path/to/case_dir \
  --mode petct \
  --ct /path/to/Fixed_CT_Volume.nii.gz \
  --pet /path/to/SUV_PET_Image_0.nii.gz \
  --ct-lesions /path/to/NNUNET_OR_Processed_Lesions_CT.seg.nrrd \
  --gpu 1 --fast-ts
```
*(Pass `--mode bimodal --mri-dir /path/to/mri_niftis` whenever multiparametric prostate MRI series also exist; see [MRI Preprocessing](mri_preprocessing.md)).*

---

## 2. Step-by-Step PET/CT Pipeline

### Step 1 — Multi-Model Whole-Body CT Segmentation (Upstream Anatomy)
Generate the per-organ binary NIfTI masks on baseline CT using the external foundation-model ensemble (documented in [External Models & Tokens](external_models_and_tokens.md)):
- **TotalSegmentator v2**: All configured CT tasks (`total` run **last** so full aorta overwrites truncated cardiac aorta).
- **MuscleMap (`mm_segment`)**: Muscular landmarks for neck, thorax, abdomen, and pelvis.
- **NVIDIA NV-Segment-CTMR / VISTA-3D**: High-precision iliac vessels (`iliac_artery_left/right`, `iliac_vena_left/right`, indices `58..61`) plus `rectum`, `celiac_trunk`, `pulmonary_artery`.
- **SlicerDentalSegmentator (`Dataset111_453CT`)**: Skull-cropped mandible extraction (`mandible.nii.gz`).
- **Skellytour (`--subseg`)**: Cortical vs trabecular skeletal segmentation (`skellytour.nii.gz` / `BONE_SUBSEG`).

Pack these masks into `raw/packed_anatomical_tensor.h5` (or `segmentations/`) and run the external [`lymph_node_rules`](https://github.com/jakubMitura14/lymph_node_rules) Julia GPU engine to generate `<case_dir>/lymph_nodes/`.

### Step 2 — CADS Task 556 & 558 Inference
Run CADS (submodule in [`third_party/CADS`](../../third_party/CADS)) on `Fixed_CT_Volume.nii.gz` to extract fine structures omitted or coarser in TotalSegmentator:

```bash
export CADS_WEIGHTS_PATH="/path/to/cads/weights"
python3 third_party/CADS/cads/scripts/predict_images.py \
  -in /path/to/case/Fixed_CT_Volume_folder \
  -out /path/to/case/cads \
  -task 556 -license research

python3 third_party/CADS/cads/scripts/predict_images.py \
  -in /path/to/case/Fixed_CT_Volume_folder \
  -out /path/to/case/cads \
  -task 558 -license research
```

### Step 3 — Layering & Sanitizing `max_anatomy`
[`cads_anatomy_wiring.py`](../../scripts/preprocessing/cads_anatomy_wiring.py) and [`repair_max_anatomy_all.py`](../../scripts/preprocessing/repair_max_anatomy_all.py) assemble the integer-labeled `BASELINE/max_anatomy.nii.gz` (`UInt16`, IDs up to `539+`):

1. **Unpack primary organs** from `raw/packed_anatomical_tensor.h5`.
2. **Purge non-organ envelope/helper masks** via `is_excluded_non_organ_mask()` (`body`, `body_trunc`, `body_extremities`, `torso_fat`, `subcutaneous_fat`, `skin`, `skeletal_muscle`, `abdominal_cavity`, `thoracic_cavity`, `thorax_wall`, `nasal_cavity_*`, `lung_airways_wall`, `oblique_hyoid_plane`, `digastric_plane_*`, etc.).
3. **Layer authoritative Lymph Node stations**:
   - Strictly prioritizes `<case_dir>/lymph_nodes/` (`all_lymph_nodes.nii.gz` + `lymph_node_labels.json`), falling back to `raw/final_results_gpu.h5`.
   - Any older LN masks embedded in `packed_anatomical_tensor.h5` are skipped when authoritative LN masks exist.
   - **Protection invariant**: Only lung masks (`is_lung_label_name()`) and CADS structures `531..539` may overwrite lymph node voxels.
4. **Merge CADS structures (`531..539`)** (`merge_cads_structures()`, resolving free IDs if needed):
   - `531`: `seminal_vesicle` (Task 556 idx 8)
   - `532`: `sigmoid_colon` (Task 556 idx 5; replaces overlapping colon or empty voxels)
   - `533 / 534`: `lacrimal_gland_left` / `lacrimal_gland_right` (Task 558 idx 16 / 17)
   - `535 / 536 / 537`: `optic_chiasm` / `optic_nerve_left` / `optic_nerve_right` (Task 558 idx 24 / 25 / 26)
   - `538`: `spinal_canal` (Task 556 idx 1)
   - `539`: `pituitary_gland` (Task 558 idx 29)
   - If CADS volumes came from flipped orientation relative to baseline CT, `repair_max_anatomy_all.py` checks centroid overlap and applies `flip_y_cads` automatically.

### Step 4 — Running Semi-Supervised 3D Neural Edge Models (`semiautomatic`)
Interactive **Heat-GDT** diffusion on GPU (`VulkanHeatDiffusion.jl`) relies on 3 precomputed 3D boundary diffusivity fields stored inside `BASELINE/`:

| HDF5 Dataset(s) | Edge Modality Button | Model Architecture (`semiautomatic`) | Checkpoint Path | Normalization & Diffusivity Formula |
|---|---|---|---|---|
| `BASELINE/diffusivity` | **Both (CT+PET)** | `TotalSegEdgePDE` (`totalseg_edge_pde_model.py`) | `assets/models/totalseg_edge_pde/best_model.pth` | $\text{CT}_{\text{norm}} = \frac{\text{clip}(\text{CT}, -1024, 1500) + 200}{400}$, $\text{PET}_{\text{norm}} = \frac{\text{clip}(\text{PET}, 0, 20)}{20}$; $\gamma = 10.095886$, $\epsilon_D = 10^{-5}$ |
| `BASELINE/edge_ct`, `BASELINE/diffusivity_ct` | **CT only** *(Default)* | `TotalSegEdgeNet v1` (`totalseg_edge_v1_model.py`) | `assets/models/totalseg_edge_v1_high_lr/best_model.pth` | CT channel only (64³ sliding window, step 48, sine-weighted blending) -> `apply_totalseg_edge_v1.py` |
| `BASELINE/edge_pet`, `BASELINE/diffusivity_pet` | **PET only** | `TotalSegEdgePDE_PET` (`totalseg_edge_pde_pet_model.py`) | `assets/models/totalseg_edge_pde_pet/best_model.pth` | $\text{PET}_{\text{norm}} = \frac{\text{clip}(\text{PET}, 0, 20)}{20}$; $\gamma = 9.4069$, $\epsilon_D = 10^{-5}$ -> `add_pet_diffusivity.py` |

Non-anatomical exclusion voxels (`Diff == 0.0`, e.g., outside body/air regions) are preserved across all three diffusivity volumes so Heat-GDT growth never leaks outside valid tissue.

**Standalone Commands (PyTorch GPU Edge Generation / Backfill):**
```bash
# Recompute CT-only edges & diffusivity (TotalSegEdgeNet v1) across cohort or single HDF5:
CUDA_VISIBLE_DEVICES=1 python3 scripts/preprocessing/apply_totalseg_edge_v1.py \
  --h5 /path/to/Pat1/preprocessed_volumes.h5

# Recompute PET-only edges & diffusivity (TotalSegEdgePDE_PET):
CUDA_VISIBLE_DEVICES=1 python3 scripts/preprocessing/add_pet_diffusivity.py \
  --h5 /path/to/Pat1/preprocessed_volumes.h5
```
If the checkpoints in `assets/models/` are not present locally, download them from the XNAT `temp` resource `SEMISUPERVISED_EDGE_MODELS` as documented in [External Models & Tokens](external_models_and_tokens.md#8-semi-supervised-edge--heat-gdt-models-semiautomatic).

### Step 5 — Lesion Cleanup, Organ Mapping, Semantic Filter & Reports
1. **Unconditional Z-edge slice trim**: `remove_edge_slice_lesions()` removes spurious wrap/FOV-border voxels in `z in {0, 1, Z-2, Z-1}`.
2. **Lacrimal gland physiological filter**: `filter_lacrimal_lesions()` removes PSMA-avid benign tear-gland uptake overlapping `533/534` from `BASELINE/PET_Lesions_0.nii.gz`.
3. **Lesion-to-organ mapping & centroids**: Computes `_meta_/organ_mapping` (volume overlap with bone/seminal vesicle priority), `CENTROIDS/tp0_lid*`, `CENTROIDS/tp0_ln*`, and `_meta_/segment_names.json`.
4. **Radiology reports & semantic filter**:
   - [`populate_radiological_reports.py`](../../scripts/preprocessing/populate_radiological_reports.py) embeds structured clinical reports (`Description` + translated `EnglishDescription`) in `_meta_/metadata.json`.
   - `compute_and_store_semantic_filter()` populates `_meta_/semantic_filter.json` (`mentioned_max_anatomy`, `allowed_lesion_ids_by_tp`).

### Step 6 — HDF5 Writing (`_meta_/preflipped = 1`) & Audit
All volumes are axis-1 pre-flipped, written via atomic temp replace (`preprocessed_volumes.h5.tmp` -> `preprocessed_volumes.h5`), synced to `~/.medeye3d/xnat_cache/`, and uploaded to XNAT (`MEDEYE3D` + clean `ANNOTATIONS/status.json`).

**Run Full PET/CT (+ MRI) Batch Pipeline:**
```bash
# Dual-GPU full build (GPU 0 & GPU 1)
python3 scripts/preprocessing/batch_process_cohort_dual_gpu.py --upload-xnat

# Rebuild max_anatomy + authoritative LN + CADS only and sync to XNAT
python3 scripts/preprocessing/repair_max_anatomy_all.py --upload-xnat --skip-synced

# Audit invariants across all HDF5s (+ optional XNAT check)
python3 scripts/preprocessing/audit_full_cohort.py --no-dice --check-xnat
```
