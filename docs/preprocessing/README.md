# MedEye3D Preprocessing Documentation

This directory documents the complete offline and XNAT-backed preprocessing pipelines that construct unified `preprocessed_volumes.h5` HDF5 containers for **MedEye3d.jl** across **PET/CT**, **SPECT/CT**, and **MRI**, together with anatomical foundation models, the external [`lymph_node_rules`](https://github.com/jakubMitura14/lymph_node_rules) station engine, and the semi-supervised 3D edge models from [`semiautomatic`](https://github.com/jakubMitura14/semiautomatic).

---

## Documentation Index

| Guide | Scope |
|---|---|
| **[PET/CT Preprocessing](pet_ct_preprocessing.md)** | Whole-body AC PET SUV calibration, multi-model CT anatomy + `lymph_node_rules` + CADS (`531..539`), Skellytour bone atlas, semi-supervised Heat-GDT edge/diffusivity generation, lesion cleanup, semantic filtering, and radiology reports. |
| **[SPECT/CT Preprocessing (`Lu177_PSMA_PIPELINE`)](spect_ct_preprocessing.md)** | Multi-timepoint $^{68}\text{Ga}$-PSMA PET/CT + $^{177}\text{Lu}$-PSMA SPECT/CT (`4h`/`24h`/`72h`), `scene_hierarchy.json` ITK `.tfm` resampling, $P_{99}$ SPECT normalization, cortical/marrow `BONE_SUBSEG`, and XNAT worker orchestration. |
| **[MRI Preprocessing (`Prostata_bimodal_PIPELINE`)](mri_preprocessing.md)** | Multiparametric prostate MRI (`T2`, quantitative `ADC`, stacked/interleaved `DWI`, `T1`, `DCE`), `Dataset501_ProstateZonesLesions` / `Prostate158` / `MedSAM2`, two-stage bone-landmark + SWD CT–MRI registration, `TFM_*` resampling, and MRI boundary diffusivity. |
| **[External Models, Checkpoints & API Tokens](external_models_and_tokens.md)** | Step-by-step download, authentication, and usage instructions for **TotalSegmentator** (including academic license token), **MuscleMap**, **NVIDIA NV-Segment-CTMR / VISTA-3D** (HuggingFace token), **CADS**, **Skellytour**, **SlicerDentalSegmentator**, MRI models, and **semisupervised edge checkpoints on XNAT (`temp`)**. |
| **[Lymph Node Rules Repository Integration](lymph_node_rules_integration.md)** | Linking and running `https://github.com/jakubMitura14/lymph_node_rules` end-to-end, anatomical prerequisites, Julia GPU DAG execution, authoritative LN station precedence, ontology mappings, and validation tests. |
| **[Prostata Bimodal Pipeline & Cohort Status](prostata_bimodal_pipeline.md)** | Cohort-level audit summary (`Pat1`–`Pat133`) and verification metrics. |

---

## Related Repository Guides

- [General Preprocessing & XNAT Integration Guide](../preprocessing_and_xnat_guide.md)
- [Lutetium Workflows Overview](../preprocessing_lutetium_workflows.md)
- [Anatomic Segmentation Pipeline](../anatomy_segmentation_pipeline.md)
- [Heat-GDT GPU Pipeline](../heat_gdt_gpu_pipeline.md) and [Heat-Kernel Technical Guide](../heat_kernel_guide.md)
- [UOT & Sliding-Laplacian Lesion Tracking Design](../lesion_tracking_ubalanced_OT.md)
- [Running the GUI with `preprocessed_volumes.h5`](../running_gui_with_preprocessed_hdf5.md)

---

## Canonical HDF5 Layout (`preprocessed_volumes.h5`)

To keep viewer startup and Vulkan slice scrolling sub-second, every preprocessed case consolidates resampled volumes, segmentation atlases, neural diffusivity fields, centroids, transforms, and clinical metadata into a single `preprocessed_volumes.h5` (`libver="v110"`, `gzip` level 4 + `shuffle`):

### 1. Spatial Orientation & Grid Convention
- **Reference Grid**: `BASELINE/Fixed_CT_Volume_0.nii.gz` sets the canonical `(Z, Y, X)` NumPy/HDF5 array dimensions (loaded as `(X, Y, Z)` in Julia/Vulkan), voxel spacing, origin, and direction cosines stored as HDF5 dataset attributes (`spacing`, `origin`, `direction`).
- **Pre-Flipped Axis (`_meta_/preflipped = 1`)**: All 3D image and label volumes are pre-flipped along transverse anterior–posterior axis (`axis=1` in NumPy, `dims=2` in Julia) during preprocessing so the viewer uploads slices without runtime array reversal.

### 2. Group & Dataset Comparison by Modality

| HDF5 Path | PET/CT Baseline | SPECT/CT (`Lu177_PSMA`) | Bimodal MRI (`Prostata_bimodal`) | Notes |
|---|---|---|---|---|
| `BASELINE/Fixed_CT_Volume_0.nii.gz` | Whole-body CT (HU) | Baseline PET/CT or SPECT CT | Whole-body CT (HU) | `Float32`, canonical grid |
| `BASELINE/SPECT_CT_Volume_0.nii.gz` | — | Baseline SPECT CT (if present) | — | Stored alongside PET baseline |
| `BASELINE/SUV_PET_Image_0.nii.gz` | Calibrated SUV | Calibrated PET or $P_{99}$-scaled SPECT | Calibrated AC PET SUV (`g/mL`) | `Float32` |
| `BASELINE/PET_Lesions_0.nii.gz` | Baseline lesion IDs | Baseline PET/SPECT lesion IDs | Edge-trimmed, lacrimal-filtered CT/PET lesions | `Int16` (`0` = background) |
| `BASELINE/max_anatomy.nii.gz` | 1–539 whole-body CT + LN + CADS | Per-TP CT `max_anatomy` | Whole-body CT + authoritative `lymph_nodes/` + CADS `531..539` | `UInt16` |
| `BASELINE/skellytour.nii.gz` | Skellytour bone mask | Per-TP Skellytour bone mask | Derived bone atlas / Skellytour | `Float32` / `Int16` |
| `BASELINE/diffusivity` | Both CT+PET (`TotalSegEdgePDE`) | HED3D-Ultra (`compute_diffusivity.jl`) | Both CT+PET (`TotalSegEdgePDE`, $\gamma=10.10$) | `Float32` $\in [\epsilon_D, 1.0]$ |
| `BASELINE/edge_ct`, `BASELINE/diffusivity_ct` | `TotalSegEdgeNet v1` CT-only | Optional via `generate_modality_diffusivities.jl` | `TotalSegEdgeNet v1` CT-only | Default CT edge source |
| `BASELINE/edge_pet`, `BASELINE/diffusivity_pet` | `TotalSegEdgePDE_PET` PET-only | Optional via `generate_modality_diffusivities.jl` | `TotalSegEdgePDE_PET` PET-only | Pure metabolic boundary |
| `TFM_Transform_FollowUp_to_Baseline_<k>.tfm/` | Follow-up registered PET/CT | Registered TP $k$ SPECT/CT (`4h`/`24h`/`72h`, $P_{99}$-scaled) | Registered MRI modality ($k=1$: T2, $k=2..N$: ADC, DWI, T1, DCE) | Shares baseline CT voxel grid |
| `TFM_*/max_anatomy.nii.gz` | Resampled follow-up anatomy | Resampled follow-up anatomy | 8-zone prostate MRI labels (`1..8` only; never whole-body CT!) | `UInt16` |
| `TFM_*/PET_Lesions_<k>.nii.gz` | Resampled follow-up lesions | Resampled SPECT/PET lesions | Native MRI lesion mask (`Dataset501` Label 9 -> ID `1`) | `Int16` |
| `TFM_*/diffusivity` | Follow-up CT+PET diffusivity | Follow-up CT+SPECT diffusivity | MRI intensity gradient + prostate capsule diffusivity | `Float32` |
| `ATLAS/` | `max_anatomy`, `bone_atlas`, `skellytour` | Same | Same | Canonical lookup masks |
| `BONE_SUBSEG/` | Cortical vs marrow indices | Linear indices (`surf` / `marr`) for bone metastases | Computed on demand / via `recompute_bones.jl` | Indexed in canonical grid |
| `CENTROIDS/` | `tp<t>_lid<id>`, `tp<t>_ln<id>` | `tp<t>_lid<id>` | `tp<t>_lid<id>`, `tp<t>_ln<id>` | 1-based voxel centers |
| `_meta_/` | `preflipped`, `max_anatomy_labels.json`, `bone_label_ids`, `organ_mapping`, `segment_names.json`, `matches.json`, `metadata.json`, `semantic_filter.json`, `scene_hierarchy.json`, `modification_status.json`, `custom_options.json`, `transforms/` | Same (`+ SPECT` defaults) | Same (`+ prostate_anatomy_labels.json`) | Single metadata store |

---

## Core Linked Repositories & Assets

- **Viewer & Preprocessing Orchestrators**: [`https://github.com/JuliaHealth/MedEye3d.jl`](https://github.com/JuliaHealth/MedEye3d.jl) (`scripts/preprocessing/`, `scripts/xnat/`, `scripts/ai/`)
- **Lymph Node Rules Engine & Anatomical Wrappers**: [`https://github.com/jakubMitura14/lymph_node_rules`](https://github.com/jakubMitura14/lymph_node_rules) (configured via `LN_RULES_DIR`)
- **Semi-Supervised Heat-GDT Edge Networks**: [`https://github.com/jakubMitura14/semiautomatic`](https://github.com/jakubMitura14/semiautomatic)
- **Hosted Edge Model Checkpoints on XNAT**: `https://imaging-platform.diz-ag.med.ovgu.de/data/projects/temp/resources/SEMISUPERVISED_EDGE_MODELS` (see [External Models & Tokens](external_models_and_tokens.md#8-semi-supervised-edge--heat-gdt-models-semiautomatic))
- **Whole-Body CADS Module**: [`https://github.com/murong-xu/CADS`](https://github.com/murong-xu/CADS) (submodule at `third_party/CADS`)

---

## Scripts Inventory (`scripts/preprocessing/` & `scripts/xnat/`)

| Script | Modalities | Role |
|---|---|---|
| [`preprocess_from_raw.py`](../../scripts/preprocessing/preprocess_from_raw.py) | All (`bimodal`, `petct`, `spectct`) | **Turnkey from-scratch CLI entrypoint** starting strictly from base CT/PET/SPECT/MRI images + lesion segmentations (`lymph_node_rules` CT + `DagVm`, CADS `556`/`558`, optional `Dataset501` + CT–MRI registration, best XNAT edge models, pre-flipped HDF5, invariant audit) |
| [`run_lymph_node_rules.jl`](../../scripts/preprocessing/run_lymph_node_rules.jl) | Whole-body CT | Executes `lymph_node_rules` `Coordinator` + `DagVm` via [`ln_julia_env`](../../scripts/preprocessing/ln_julia_env/Project.toml) and `pack_lymph_nodes_nifti.py` without external repo edits |
| [`batch_process_cohort_dual_gpu.py`](../../scripts/preprocessing/batch_process_cohort_dual_gpu.py) | PET/CT + MRI | End-to-end dual-GPU cohort HDF5 builder (SUV, registration, LN+CADS, 3 edge models, MRI unpacking, reports, semantic filter, XNAT sync) |
| [`cads_anatomy_wiring.py`](../../scripts/preprocessing/cads_anatomy_wiring.py) | PET/CT (+LN+CADS) | Authoritative `lymph_nodes/` precedence, non-organ purging, lung-only LN override, CADS `531..539` merging |
| [`repair_max_anatomy_all.py`](../../scripts/preprocessing/repair_max_anatomy_all.py) | PET/CT | Rebuilds `BASELINE/max_anatomy.nii.gz` & `ATLAS/max_anatomy` without altering lesion edits/registrations, syncs `xnat_cache` & XNAT |
| [`apply_totalseg_edge_v1.py`](../../scripts/preprocessing/apply_totalseg_edge_v1.py) | CT / PET/CT | Computes CT-only `BASELINE/edge_ct` + `BASELINE/diffusivity_ct` (`TotalSegEdgeNet v1`) |
| [`add_pet_diffusivity.py`](../../scripts/preprocessing/add_pet_diffusivity.py) | PET / PET/CT | Computes PET-only `BASELINE/edge_pet` + `BASELINE/diffusivity_pet` (`TotalSegEdgePDE_PET`) |
| [`apply_edge_slices_and_semantic_filter.py`](../../scripts/preprocessing/apply_edge_slices_and_semantic_filter.py) | PET/CT + MRI | Edge-slice Z trim (`z in {0,1,Z-2,Z-1}`), lacrimal false-positive removal, report LLM semantic filter |
| [`populate_radiological_reports.py`](../../scripts/preprocessing/populate_radiological_reports.py) | PET/CT + MRI | Embeds PSMA PET + MRI reports + `EnglishDescription` into `_meta_/metadata.json` |
| [`repair_cohort_adc_and_dwi.py`](../../scripts/preprocessing/repair_cohort_adc_and_dwi.py) | MRI | Recovers quantitative `ADC`, filters RGB/eADC maps, de-interleaves stacked DWI acquisitions |
| [`repair_cohort_mri_registration.py`](../../scripts/preprocessing/repair_cohort_mri_registration.py) | MRI -> CT | Recomputes Procrustes bone-landmark + SWD prostate registration and resamples MRI volumes |
| [`run_prostate_seg_missing.py`](../../scripts/preprocessing/run_prostate_seg_missing.py) | MRI | Runs `Dataset501_ProstateZonesLesions` (`T2W + ADC + DWI`) for 8 prostate zones + Label 9 MRI lesions |
| [`audit_full_cohort.py`](../../scripts/preprocessing/audit_full_cohort.py) | PET/CT + MRI | Verifies HDF5 invariants, CT–MRI prostate Dice, `xnat_cache`, and XNAT consistency |
| [`preprocess_dataset.jl`](../../scripts/preprocessing/preprocess_dataset.jl) | SPECT/CT + PET/CT | Julia ITK resampling, `scene_hierarchy.json` parsing, SPECT scaling, `BONE_SUBSEG`, `compute_diffusivity.jl` dispatch, and optional `--uot-tracking` / `--uot-write-matches` Phase 5b hook |
| [`uot_lesion_tracking.py`](../../scripts/preprocessing/uot_lesion_tracking.py) | All (`PET/CT`, `SPECT/CT`, `MRI`) | Stage 1 Python UOT + Pace sliding-Laplacian + MIND-SVF + Varadhan geodesic lesion tracker (`CONT`/`DIS`/`APP`/`SPLIT`/`MERGE`); opt-in via `--run-uot-tracking` in `preprocess_from_raw.py` |
| [`run_uot_lesion_tracking.jl`](../../scripts/preprocessing/run_uot_lesion_tracking.jl) | All (`PET/CT`, `SPECT/CT`, `MRI`) | Stage 2 native Julia CLI wrapping [`MedEye3d.UOTLesionTracker`](../../src/preprocessing/UOTLesionTracker.jl) (GPU/CPU `KernelAbstractions` MIND-SVF, matrix-free PCG Varadhan geodesics, FUGW, HDF5 `_meta_/matches.json` export) |
| [`recompute_bones.jl`](../../scripts/preprocessing/recompute_bones.jl) | SPECT/CT + PET/CT | Extracts cortical surface vs trabecular marrow (`BONE_SUBSEG`, `Bone_Subsegments_0.h5`) |
| [`generate_modality_diffusivities.jl`](../../scripts/preprocessing/generate_modality_diffusivities.jl) | SPECT/CT + PET/CT | Pure-Julia HED3D-Ultra CT-only and PET/SPECT-only diffusivity computation |
| [`xnat_preprocess_patient.sh`](../../scripts/xnat/xnat_preprocess_patient.sh) & [`xnat_preproc_worker.jl`](../../scripts/xnat/xnat_preproc_worker.jl) | SPECT/CT + PET/CT | XNAT download -> Skellytour -> LN rules -> HDF5 package -> XNAT upload orchestrator |
