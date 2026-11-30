# SPECT/CT Preprocessing Guide (`Lu177_PSMA_PIPELINE`)

This guide documents how multi-timepoint radionuclide therapy studies—typically combining a **baseline whole-body $^{68}\text{Ga}$-PSMA PET/CT (`TP 0`)** with sequential **post-therapy $^{177}\text{Lu}$-PSMA SPECT/CT acquisitions (`TP 1..N`, e.g., 4h, 24h, 72h post-injection)**—are registered, normalized, bone-subsegmented, and packed into `preprocessed_volumes.h5`.

---

## 1. Key Differences Between SPECT/CT and PET/CT Preprocessing

| Property | PET/CT Baseline (`TP 0`) | Longitudinal SPECT/CT (`TP 1..N`) |
|---|---|---|
| **Image Units** | Calibrated SUV (`BQML`/`GML` -> `g/mL`) | Raw non-SUV SPECT counts (`NM` / `SPECT`) |
| **Intensity Scaling** | Quantitative SUV `[0, 100]` (`F7/F8/F9` presets, `S+Scroll` up to `100.0`) | Dynamic **$P_{99}$ scaling** ($\text{Scale} = 8.0 / \max(P_{99}, 1.0)$) into `[0, 15]` display units (`DEFAULT_WINDOWING["SPECT"] = [0, 10]`) |
| **Window Isolation** | Updates `PET` texturespecs (`current_windowing["PET"]`) | Strictly isolated to `SPECT` texturespecs (`current_windowing["SPECT"]`, verified by `test_windowing_isolation.jl`) |
| **Spatial Alignment** | Defines canonical CT reference grid | ITK `.tfm` affine transform per follow-up timepoint (`Transform_FollowUp_to_Baseline_<k>.tfm` / `Transform_SPECT_to_Baseline_<k>.tfm`) |
| **Bone Compartments** | Baseline Skellytour -> cortical (`surf`) & marrow (`marr`) | Per-timepoint Skellytour transformed & resampled onto baseline grid -> `BONE_SUBSEG` |

---

## 2. Expected Input Folder Layout

Before running `preprocess_dataset.jl` or `xnat_preprocess_patient.sh`, each case folder (e.g., `data/pat_6_files/`) contains:

```text
<case_dir>/
├── scene_hierarchy.json                   # Slicer hierarchy connecting scans & .tfm transforms
├── metadata.json                          # Optional case & radiological descriptions (DE/EN)
├── matches.json                           # Optional cross-timepoint lesion match links
├── Fixed_CT_Volume_0.nii.gz               # Baseline CT (or SPECT_CT_Volume_0.nii.gz)
├── SUV_PET_Image_0.nii.gz                 # Baseline quantitative PET (or baseline SPECT)
├── PET_Lesions_0.nii.gz                   # Baseline lesion mask (.nii.gz / .seg.nrrd)
├── Skellytour_0.nii.gz                    # Baseline Skellytour mask (auto-generated if absent)
├── Fixed_CT_Volume_1.nii.gz               # Follow-up SPECT CT (or SPECT_CT_Volume_1.nii.gz)
├── SPECT_NM_Vendor_Volume_1.nii.gz        # Follow-up SPECT emission volume (or SUV_PET_Image_1.nii.gz)
├── SPECT_Lesions_1.nii.gz                 # Follow-up SPECT lesion mask
├── Transform_FollowUp_to_Baseline_1.tfm   # ITK linear transform TP 1 -> Baseline CT
└── anatomy_out_fixed_ct_<idx>/            # Per-TP max_anatomy + labels.json (auto/precomputed)
```

---

## 3. Step-by-Step SPECT/CT Pipeline

### Step 1 — XNAT Download (`xnat_preproc_worker.jl download`)
If fetching raw data from XNAT (`FDM_DPI-2024-7-KRN_Lu177_PSMA_PIPELINE` / `Lu177_PSMA`):
- [`scripts/xnat/xnat_preproc_worker.jl`](../../scripts/xnat/xnat_preproc_worker.jl) queries experiments & scans or subject-level `slicer_*` / `scans_SUV_CT_PET` archives, extracts zips, and flattens volume files into `<work_dir>/`.

### Step 2 — Per-Timepoint Anatomy & Skellytour Bone Subsegmentation
- `xnat_preproc_worker.jl process` and [`scripts/preprocessing/preprocess_dataset.jl`](../../scripts/preprocessing/preprocess_dataset.jl) inspect every `SPECT_CT_Volume_*.nii.gz` and `Fixed_CT_Volume_*.nii.gz`:
  - Runs **Skellytour** (`Skellytour_0.nii.gz`) if missing via `AIInference.run_skellytour_segmentation()`.
  - If `max_anatomy.nii.gz` for a CT timepoint is missing, invokes `python_worker.py` (`run_anatomy`) or [`scripts/preprocessing/preprocess_from_raw.py`](../../scripts/preprocessing/preprocess_from_raw.py) (`--mode spectct`) with a clean-`PYTHONPATH` MuscleMap pass + `lymph_node_rules` segmentation.
  - Invokes external [`lymph_node_rules`](https://github.com/jakubMitura14/lymph_node_rules) (`Coordinator` + GPU `DagVm` + `pack_lymph_nodes_nifti.py`) via [`scripts/preprocessing/run_lymph_node_rules.jl`](../../scripts/preprocessing/run_lymph_node_rules.jl) and `ln_julia_env` when available (`LN_RULES_DIR`).

### Step 3 — ITK Transform Resampling & Axis-2 Pre-Flip (`preprocess_dataset.jl`)
For each study in `scene_hierarchy.json` parsed via [`scripts/lib/SceneHierarchy.jl`](../../scripts/lib/SceneHierarchy.jl):
1. Loads CT as `"CT"`, PET as `"PET"`, and NM/SPECT volumes as `"NM"` (`MedImages.load_image`).
2. Parses the ITK linear transform `T_ITK = parse_tfm(tfm_path)` and applies it (`apply_transform_to_medimage`).
3. Resamples moving volumes onto `baseline_ct` using:
   - `MedImages.Linear_en` for CT, PET, and SPECT intensity images,
   - `MedImages.Nearest_neighbour_en` for discrete `Int16` lesion masks and `UInt16` `max_anatomy`.
4. Applies single-pass anterior–posterior flip (`reverse(vox, dims=2)` in Julia) and saves under `BASELINE/` (`tfm_fname == ""`) or `TFM_<tfm_fname>/`, setting `_meta_/preflipped = 1`.
5. Stores `.tfm` transform metadata in `_meta_/transforms/`, embeds `scene_hierarchy.json`, `metadata.json` (translating German descriptions to `EnglishDescription` via `translate_reports.jl` when configured), `matches.json`, `segment_names.json`, `ATLAS/bone_atlas`, `_meta_/organ_mapping`, and `CENTROIDS/`.

### Step 4 — SPECT Intensity Normalization ($P_{99}$ Scaling)
Because $^{177}\text{Lu}$ SPECT acquisitions contain raw photon counts rather than standardized uptake values:
- The positive voxels of each SPECT volume are inspected to compute the **99th percentile ($P_{99}$)** intensity.
- Volumes are rescaled dynamically during preprocessing/loading using:
  $$\text{Scale Factor} = \frac{8.0}{\max(P_{99}, 1.0)}, \qquad \text{SPECT}_{\text{scaled}} = \max\left(0,\, \text{SPECT} \times \text{Scale Factor}\right)$$
- This maps focal physiological/tumor uptake cleanly into the `[0, 15]` intensity band while keeping SPECT windowing strictly decoupled from PET windowing (`DEFAULT_WINDOWING["SPECT"] = [0.0, 10.0]` vs `DEFAULT_WINDOWING["PET"] = [0.0, 10.0]`, slider `0.0:0.1:100.0`).

### Step 5 — Cortical vs Trabecular Bone Subsegmentation (`BONE_SUBSEG`)
[`preprocess_dataset.jl`](../../scripts/preprocessing/preprocess_dataset.jl) (Phase 3) and standalone [`scripts/preprocessing/recompute_bones.jl`](../../scripts/preprocessing/recompute_bones.jl):
1. Transforms and resamples each timepoint's Skellytour & CT `max_anatomy` onto the baseline CT grid.
2. Iterates over all lesion IDs overlapping `>= max(5, 5%)` voxels of the skeleton.
3. Calls [`scripts/ai/bone_subsegmentation.py`](../../scripts/ai/bone_subsegmentation.py) (`AIInference.run_bone_subsegmentation`) to split each bone metastasis into:
   - Cortical bone **surface** linear voxel indices -> `BONE_SUBSEG/tp_<t>_lesion_<id>_surf` (plus `<node>_lesion_<id>_surf`)
   - Trabecular bone **marrow** linear voxel indices -> `BONE_SUBSEG/tp_<t>_lesion_<id>_marr` (plus `<node>_lesion_<id>_marr`)

### Step 6 — 3D Neural Edges & Diffusivities for SPECT/CT
[`preprocess_dataset.jl`](../../scripts/preprocessing/preprocess_dataset.jl) (Phase 4) automatically calls:
- [`scripts/preprocessing/compute_diffusivity.jl`](../../scripts/preprocessing/compute_diffusivity.jl) — Loads `champion_pretrained_hed3d_ultra.jld2` (`HEATGDT_DIR`), pairs CT (`Fixed_CT` / `SPECT_CT`) + PET/SPECT (`SUV_PET` / `SPECT_NM`) per timepoint group (`BASELINE` and every `TFM_*`), and writes `diffusivity` datasets ($D(x) = \epsilon_D + (1-\epsilon_D)\exp(-\gamma E(x))$).
- Optional CT-only (`diffusivity_ct`) and PET/SPECT-only (`diffusivity_pet`) generation via [`scripts/preprocessing/generate_modality_diffusivities.jl`](../../scripts/preprocessing/generate_modality_diffusivities.jl):
  ```bash
  CUDA_VISIBLE_DEVICES=1 julia --project=/path/to/JuliaHELPNet \
    scripts/preprocessing/generate_modality_diffusivities.jl \
    data/pat_6_files/preprocessed_volumes.h5 --both
  ```

### Step 7 — 5-Organ Cross-Timepoint Tracking (`OrganHeatLesionTracker`)
Phase 5 in `preprocess_dataset.jl` invokes `MedEye3d.OrganHeatLesionTracker.propagate_all_timepoints!(h5_path)` to propagate and match lesions across PET/CT and serial SPECT/CT timepoints using anatomical organ anchors and anisotropic Heat-GDT growth.

---

## 4. Execution Commands

### From Base CT + SPECT/PET + Lesion Masks Only (End-to-End Turnkey)
Runs per-timepoint `lymph_node_rules` CT segmentation + `DagVm` + Skellytour `--subseg`, Julia `.tfm` resampling & `BONE_SUBSEG` (`preprocess_dataset.jl --skip-diffusivity`), and computes all 3 champion PyTorch diffusivity fields (`TotalSegEdgePDE`, `TotalSegEdgePDE_PET`, `TotalSegEdgeNet v1`) with $P_{99}$ SPECT scaling:
```bash
CUDA_VISIBLE_DEVICES=1 python3 scripts/preprocessing/preprocess_from_raw.py \
  --case-dir data/cases/psma_patient_all_tp \
  --mode spectct \
  --gpu 1 --fast-ts
```

### Single Case (Julia Pipeline Only)
```bash
# Full Julia SPECT/CT + PET/CT pipeline for one directory (e.g., data/pat_6_files)
julia --project=. scripts/preprocessing/preprocess_dataset.jl data/pat_6_files

# Batch all patient folders containing scene_hierarchy.json under <master_data_dir>
./scripts/preprocessing/preprocess_all_cases.sh data
```

### XNAT-Backed Single Case or Full Project (`Lu177_PSMA_PIPELINE`)
```bash
export XNAT_SERVER="https://imaging-platform.diz-ag.med.ovgu.de"
export XNAT_ALIAS="<your_xnat_alias>"
export XNAT_SECRET="<your_xnat_secret>"

# Single Lutetium patient: download -> process -> upload to XNAT MEDEYE3D + status=PREPROCESSED
./scripts/xnat/xnat_preprocess_patient.sh \
  --project "FDM_DPI-2024-7-KRN_Lu177_PSMA_PIPELINE" \
  --subject "pat6" \
  --overwrite

# Re-upload / standalone worker steps
julia --project=. scripts/xnat/xnat_preproc_worker.jl full \
  --project "FDM_DPI-2024-7-KRN_Lu177_PSMA_PIPELINE" \
  --subject "pat6" \
  --work-dir /tmp/medeye3d_xnat_preproc/pat6
```
