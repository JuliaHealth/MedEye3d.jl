# Lymph Node Rules Repository Integration (`lymph_node_rules`)

Whole-body anatomical landmark derivation and rule-based 3D lymph node station segmentation are maintained in the companion repository:

- **Repository**: **[https://github.com/jakubMitura14/lymph_node_rules](https://github.com/jakubMitura14/lymph_node_rules)**

**MedEye3d.jl** treats `lymph_node_rules` as a clean external producer: `lymph_node_rules` generates the station masks and anatomical tensors offline (or via XNAT), and `MedEye3d.jl` consumes and merges them read-only into `preprocessed_volumes.h5`.

---

## 1. Repository Architecture & Data Flow

```text
[Raw CT]
   │
   ▼  (1) External Multi-Model Segmentation (lymph_node_rules/src/anatomy_segmentation/)
      TotalSegmentator (14+ CT tasks) + SlicerDental + MuscleMap + NV-Segment-CTMR + Skellytour
   │
   ▼  (2) MedImages HDF5 + Landmarks (lymph_node_rules/src/julia_gpu/preprocessing/preprocess_single.sh)
      Builds primary_masks.h5 & Landmarks.jl (Carina, Aortic Arch Apex, Aortic Bifurcation, Internal Iliac Origin)
   │
   ▼  (3) Julia GPU DAG Engine (lymph_node_rules/src/julia_gpu/main/run_gpu_single.sh)
      Evaluates 60+ JSON rules on GPU 1 via KernelAbstractions mega-kernels + overlap precedence
   │
   ├──▶ <case_dir>/lymph_nodes/all_lymph_nodes.nii.gz + lymph_node_labels.json + <station>.nii.gz
   └──▶ <case_dir>/raw/final_results_gpu.h5  (also XNAT LYMPH_NODE_RESULTS)
   │
   ▼  (4) MedEye3d.jl Ingestion (scripts/preprocessing/cads_anatomy_wiring.py)
      Merges primary organs + authoritative LN stations + CADS 531..539 -> BASELINE/max_anatomy.nii.gz
```

---

## 2. Step-by-Step Setup & Execution

### Step 1 — Clone & Point `LN_RULES_DIR`
```bash
git clone https://github.com/jakubMitura14/lymph_node_rules.git /opt/lymph_node_rules
export LN_RULES_DIR="/opt/lymph_node_rules"
```
Both `scripts/preprocessing/preprocess_dataset.jl` and `scripts/xnat/xnat_preproc_worker.jl` read `ENV["LN_RULES_DIR"]` (defaulting to `/mnt/big/project_ssd/lymph_node_rules` on local workstation setups).

### Step 2 — Run Anatomical Prerequisites on CT
Use either the wrapper in `lymph_node_rules` or `MedEye3d.jl`'s multi-timepoint script (see [External Models & Tokens](external_models_and_tokens.md) for model setup & tokens):
```bash
# Inside lymph_node_rules:
./src/anatomy_segmentation/segment_single_ct.sh /path/to/case/Fixed_CT_Volume.nii.gz /path/to/case/segmentations

# Or from MedEye3d.jl across all CT/SPECT timepoints:
bash scripts/ai/run_all_timepoints.sh /path/to/case_dir
```

### Step 3 — Build `primary_masks.h5` & Run the Julia GPU DAG Engine

Inside **`MedEye3d.jl`**, use [`scripts/preprocessing/run_lymph_node_rules.jl`](../../scripts/preprocessing/run_lymph_node_rules.jl) paired with the pre-resolved [`scripts/preprocessing/ln_julia_env/`](../../scripts/preprocessing/ln_julia_env/Project.toml) environment. This runs `Coordinator.coordinate_case_pipeline`, `synthesize_missing_segmentations.py`, `PrimaryHDF5`, `DagVm.run_pipeline`, and `pack_lymph_nodes_nifti.py` without hitting Julia depot `Manifest.toml` version mismatches or mutating `$LN_RULES_DIR`:

```bash
export LN_RULES_DIR="/mnt/big/project_ssd/lymph_node_rules"
export LN_SEG_PYTHON="$LN_RULES_DIR/for_joanna/.local/conda/envs/seg/bin/python"

# End-to-end from raw/Fixed_CT_Volume.nii.gz + raw/segmentations/ -> primary_masks.h5,
# final_results_gpu.h5, packed_anatomical_tensor.h5, and <case_dir>/lymph_nodes/all_lymph_nodes.nii.gz
CUDA_VISIBLE_DEVICES=1 julia --project=scripts/preprocessing/ln_julia_env \
  scripts/preprocessing/run_lymph_node_rules.jl /path/to/case/raw \
  --ln-root "$LN_RULES_DIR" \
  --out-ln-dir /path/to/case/lymph_nodes
```

If invoking scripts inside `$LN_RULES_DIR` manually:
```bash
cd "$LN_RULES_DIR"

# 1. Run MuscleMap WITHOUT LN_RULES_DIR on PYTHONPATH (prevents `lymph_node_rules/scripts`
#    from shadowing MuscleMap's `from scripts.mm_segment import main` package!)
env -u PYTHONPATH "$LN_SEG_PYTHON" -m scripts.mm_segment -i /path/to/case/raw/Fixed_CT_Volume.nii.gz -o /path/to/case/raw/segmentations

# 2. Run remaining CT segmentation models (TotalSegmentator with `total` LAST, SlicerDental, NV-Segment, Skellytour)
PYTHONPATH="$LN_RULES_DIR" CUDA_VISIBLE_DEVICES=1 "$LN_SEG_PYTHON" \
  "$LN_RULES_DIR/src/anatomy_segmentation/run_segmentation.py" \
  /path/to/case/raw/Fixed_CT_Volume.nii.gz /path/to/case/raw/segmentations --fast

# 3. Synthesize derived masks + build primary_masks.h5 + execute GPU DagVm + pack LN NIfTIs
CUDA_VISIBLE_DEVICES=1 julia --project=src/julia_gpu src/julia_gpu/main/run_gpu_single.jl /path/to/case/raw
"$LN_SEG_PYTHON" "$LN_RULES_DIR/scripts/pack_lymph_nodes_nifti.py" /path/to/case/raw /path/to/case/lymph_nodes
```
> [!NOTE]
> `pack_lymph_nodes_nifti.py` expects **positional** arguments `<case_dir> <out_dir>` (do not pass `--output_dir`). Similarly, `preprocess_dataset.jl` and `orchestrate_prostata_ln_reprocess.py` in `MedEye3d.jl` automatically invoke `run_lymph_node_rules.jl` + `ln_julia_env`.

Expected key outputs inside `/path/to/case_dir`:
- `primary_masks.h5` — Packed multi-channel uint8/uint16 anatomical masks and landmark scalars (`Carina`, `Aortic Arch Apex`, `Aortic Bifurcation`, `Internal Iliac Origin`, `Digastric / Mandible`).
- `lymph_nodes/all_lymph_nodes.nii.gz` & `lymph_nodes/lymph_node_labels.json` — Composite discrete integer volume and ID-to-station-name dictionary.
- Individual `<Station_Name>.nii.gz` masks (e.g., `Abdominal_Paraaortic.nii.gz`, `Abdominal_Obturator_Left.nii.gz`, `Neck_Level_IIa_Upper_Jugular_Right.nii.gz`).

> [!IMPORTANT]
> Never edit the station definition rules under `$LN_RULES_DIR/jsons/` unless intentionally updating the gold-standard clinical ruleset. Keep `CUDA_VISIBLE_DEVICES=1` when launching heavy GPU kernels alongside an active MedEye3D Vulkan GUI on GPU 0.

---

## 3. Authoritative Integration Rules Inside `MedEye3d.jl`

In [`scripts/preprocessing/cads_anatomy_wiring.py`](../../scripts/preprocessing/cads_anatomy_wiring.py), `MedEye3d.jl` enforces four strict invariants when merging `lymph_node_rules` outputs with whole-body anatomy:

1. **Strict LN Source Precedence (`iter_authoritative_lymph_node_masks`)**:
   - First reads `<case_dir>/lymph_nodes/` (`all_lymph_nodes.nii.gz` + `lymph_node_labels.json` plus any standalone `<station>.nii.gz`),
   - Falls back to `raw/final_results_gpu.h5` if `<case_dir>/lymph_nodes/` is absent.
   - Any older lymph node labels baked inside `raw/packed_anatomical_tensor.h5` are ignored whenever authoritative LN masks exist.
2. **Non-Organ Envelope Purging (`is_excluded_non_organ_mask`)**:
   - Strips generic helper masks (`body`, `torso_fat`, `subcutaneous_fat`, `skin`, `skeletal_muscle`, `abdominal_cavity`, `thoracic_cavity`, planes) before layering organs and LN stations.
3. **Lung-Only Override Protection (`is_lung_label_name`)**:
   - Once lymph node voxels are written into `max_anatomy`, no unrelated soft tissue or muscle overwrites an LN voxel; only lung parenchyma labels and CADS structures (`531..539`) may override overlapping boundary voxels.
4. **Wide Viewer ID Range (`[1, 10000]`)**:
   - Whole-body organs (`1..200+`), authoritative LN stations (`428..496+`), and CADS structures (`531..539`) coexist cleanly in `UInt16`. Both [`AppMain.jl`](../../src/packaging/AppMain.jl) and [`MakieEventHandlers.jl`](../../src/display/GLFW/MakieEventHandlers.jl) configure `"Anatomy"` textures with `minAndMaxValue = [1, 10000]`.

---

## 4. Required Data & Ontology Assets Verified in `MedEye3d.jl`

The following tracked assets in `MedEye3d.jl` wire `lymph_node_rules` station names cleanly into the clinical dashboard, e-PSMA / PROMISE categorization, and interactive **LN Validation Mode** (`L` toggle in GUI):

| File | Role |
|---|---|
| [`assets/canonical_max_anatomy_labels.json`](../../assets/canonical_max_anatomy_labels.json) | Canonical integer ID -> anatomy & LN station label table |
| [`assets/max_anatomy_to_ontology.json`](../../assets/max_anatomy_to_ontology.json) | 516+ anatomy & LN station strings mapped to clinical ontology / RadLex / UBERON concepts |
| [`assets/FoundationalAnatomy.csv`](../../assets/FoundationalAnatomy.csv) & [`assets/RadLex.csv`](../../assets/RadLex.csv) | Full FTS5 anatomical autocomplete dictionaries |
| `data/lymph_node_validation.json` | Schema and fixture mappings used by viewer LN validation workflows & automated tests |

---

## 5. Verification Tests

Run the cross-repo integration & invariant checks to confirm both repositories and data assets work properly:

```bash
# 1. MedEye3d Python preprocessing invariants (LN precedence, CADS merge, lung-only override)
python3 test/test_preprocessing_invariants.py

# 2. MedEye3d Julia LN integration, validation mode, and UI enhancements
JULIA_NUM_THREADS=1 julia --project=. --threads=1 -e '
include("test/test_lymph_node_integration.jl")
include("test/test_lymph_node_validation_mode.jl")
include("test/test_lymph_node_mode_enhancements.jl")
'

# 3. lymph_node_rules native test suite & anatomy wrapper check (from inside LN_RULES_DIR)
cd "$LN_RULES_DIR"
python3 -m unittest tests.test_async_scheduler_logic tests.test_utils -v
python3 -c "import src.anatomy_segmentation.wrappers.totalsegmentator, src.anatomy_segmentation.wrappers.nv_segment, src.anatomy_segmentation.wrappers.slicer_dental"
```
