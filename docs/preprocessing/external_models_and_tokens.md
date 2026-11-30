# External Foundation Models, Semisupervised Checkpoints & API Tokens

This manual gives step-by-step installation, license/token acquisition, weight download, and inference instructions for every external anatomical model, prostate MRI segmentation model, and semi-supervised 3D Heat-GDT edge model used in the **MedEye3d.jl** preprocessing pipeline.

---

## 1. Obtaining Required API Tokens & Licenses

### 1.1. TotalSegmentator Academic / Research License Token
Several granular CT tasks used by the preprocessing and `lymph_node_rules` pipeline (including muscle compartments, vertebrae/ribs sub-tasks, appendicular structures, and `total_mr` high-res options) require a license token:

1. **Apply for a free non-commercial academic license**:
   - Visit the official TotalSegmentator academic license page:  
     **[https://backend.totalsegmentator.com/license-academic/](https://backend.totalsegmentator.com/license-academic/)**  
     (also linked in [`https://github.com/wasserth/TotalSegmentator`](https://github.com/wasserth/TotalSegmentator)).
   - Enter your institutional/academic email address and institution name. You will receive an 18-character academic key (prefixed with `aca_...`).
2. **Register the license locally (one-time per environment)**:
   ```bash
   totalseg_set_license -l "<YOUR_TOTALSEG_LICENSE_KEY>"
   ```
   Or silently in automated/Docker scripts (`-sv` saves and validates without prompts):
   ```bash
   export TOTALSEG_LICENSE_NUMBER="<YOUR_TOTALSEG_LICENSE_KEY>"
   totalseg_set_license -l "$TOTALSEG_LICENSE_NUMBER" -sv
   ```
   TotalSegmentator stores the key in `~/.totalsegmentator/config.json`.

---

### 1.2. Hugging Face Access Token (`HF_TOKEN`)
Gated NVIDIA models (`nvidia/NV-Segment-CTMR`) and high-throughput Hub weight downloads (`zshojaei/prostate_seg_weights`, `wanglab/MedSAM2`, `wasserth/TotalSegmentator`) require a Hugging Face User Access Token:

1. **Create or sign in to Hugging Face**: Go to [https://huggingface.co/](https://huggingface.co/).
2. **Accept gated model terms** *(required before downloading NVIDIA foundation models)*:
   - Open **[https://huggingface.co/nvidia/NV-Segment-CTMR](https://huggingface.co/nvidia/NV-Segment-CTMR)**.
   - Click **Agree and access repository** under the **NVIDIA OneWay Non-Commercial License**.
3. **Create an Access Token**:
   - Open **[https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)**.
   - Click **+ Create new token**, select **Read** permission, give it a label (e.g., `medeye3d-preproc`), and copy the `hf_...` token.
4. **Configure locally or inside Docker**:
   ```bash
   pip install -U huggingface_hub
   export HF_TOKEN="<YOUR_HF_TOKEN>"
   export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
   huggingface-cli login --token "$HF_TOKEN"
   ```

---

### 1.3. XNAT Credentials (Alias / Secret Tokens)
Preprocessed HDF5 cohorts and our hosted semi-supervised 3D edge checkpoints reside on the XNAT instance **`https://imaging-platform.diz-ag.med.ovgu.de`**:

1. Log in through the MedEye3D XNAT login UI or web portal, or obtain a 24-hour rotating **Alias** and **Secret** pair (XNAT REST `/data/services/tokens/issue` or MedEye3d's `XnatAuth.issue_token_from_userpass`).
2. Export credentials cleanly in your shell (or place them in `~/.medeye3d/xnat_credentials.json`):
   ```bash
   export XNAT_SERVER="https://imaging-platform.diz-ag.med.ovgu.de"
   export XNAT_ALIAS="<YOUR_XNAT_ALIAS>"
   export XNAT_SECRET="<YOUR_XNAT_SECRET>"
   ```
   > Never commit personal XNAT secrets, Hugging Face tokens, or `.env` files to Git.

---

## 2. TotalSegmentator (CT Organs, Vessels, Bones & MRI)

- **Repository**: [https://github.com/wasserth/TotalSegmentator](https://github.com/wasserth/TotalSegmentator)
- **Role in MedEye3d**: Core whole-body CT segmentation (`~150` structures across 14–16 CT tasks) + MRI landmark registration (`total_mr`).

### Installation & Weight Setup
```bash
pip install TotalSegmentator
totalseg_set_license -l "<YOUR_TOTALSEG_LICENSE_KEY>" -sv
```
Weights automatically download on first task invocation to `~/.totalsegmentator/nnunet/results` (via Zenodo / Hugging Face `wasserth/TotalSegmentator`).

### Usage (CT & MRI)
```bash
# Limit OpenMP threads on multi-core hosts before calling nnU-Net/TotalSegmentator
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# Run full CT anatomy (note: run 'total' LAST so full aorta is preserved)
for TASK in thigh_shoulder_muscles abdominal_muscles headneck_muscles head_muscles \
            headneck_bones_vessels head_glands_cavities heartchambers_highres \
            lung_vessels renal_arteries tissue_types vertebrae_body trunk_cavities \
            body liver_segments liver_vessels total; do
  TotalSegmentator -i Fixed_CT_Volume_0.nii.gz -o segmentations/ --task "$TASK"
done

# Run MRI segmentation (used for Stage 1 bone-landmark CT-MRI registration)
TotalSegmentator -i t2_axial.nii.gz -o mri_seg/ --task total_mr --fast
```
*Troubleshooting headless Linux servers*: On servers without X11/Wayland, TotalSegmentator's VTK preview renderer can return non-zero even after writing all NIfTI masks; the wrapper in [`lymph_node_rules`](https://github.com/jakubMitura14/lymph_node_rules) validates output NIfTI files directly so preview failures never abort a run.

---

## 3. MuscleMap (Whole-Body & Neck/Pelvis Muscles)

- **Repository**: [https://github.com/MuscleMap/MuscleMap](https://github.com/MuscleMap/MuscleMap)
- **Role in MedEye3d**: Contrast-agnostic 58–99 muscle/bone segmentation (`mm_segment`) supporting neck and pelvic lymph node anatomical constraints and MRI multi-model assembly (`scripts/assemble_mri_real_models.py` in `lymph_node_rules`).

### Installation (Weights Included in Repository)
MuscleMap bundles its `scripts/models/{wholebody,abdomen,pelvis,thigh,leg,forearm}/*.pth` checkpoints directly inside the repository:
```bash
git clone https://github.com/MuscleMap/MuscleMap.git
cd MuscleMap
pip install -e .
# Verify GPU-enabled PyTorch + mm_segment CLI
which mm_segment
```

### Usage
> [!NOTE]
> When running alongside `lymph_node_rules`, **do not** include `$LN_RULES_DIR` on `PYTHONPATH` when calling `mm_segment`: `lymph_node_rules/scripts/` shadows MuscleMap's `from scripts.mm_segment import main` entrypoint unless invoked cleanly (automated automatically by [`preprocess_from_raw.py`](../../scripts/preprocessing/preprocess_from_raw.py) and [`python_worker.py`](../../scripts/ai/python_worker.py)).

```bash
# Whole-body contrast-agnostic segmentation (50% overlap, chunk size 8 avoids 24 GB OOM on large CTs)
env -u PYTHONPATH mm_segment -i Fixed_CT_Volume_0.nii.gz -o segmentations/ -s 50 -c 8

# Lower-VRAM mode or targeted pelvic/abdominal regions:
env -u PYTHONPATH mm_segment -i mri_volume.nii.gz -r pelvis -s 50 -c 8 -o mri_muscles/
```
Key neck/pelvic IDs used downstream include bilateral levator scapulae (`1101/1102`), semispinalis (`1111–1122`), splenius capitis (`1131/1132`), sternocleidomastoid (`1141/1142`), longus colli (`1151/1152`), trapezius (`1161/1162`), psoas major (`5121/5122`), gluteal muscles (`6101–6122`), and iliacus (`6141/6142`).

---

## 4. NVIDIA NV-Segment-CTMR / VISTA-3D

- **GitHub (NV-Segment-CTMR)**: [https://github.com/NVIDIA-Medtech/NV-Segment-CTMR](https://github.com/NVIDIA-Medtech/NV-Segment-CTMR)
- **Hugging Face Checkpoints (Gated)**: [https://huggingface.co/nvidia/NV-Segment-CTMR](https://huggingface.co/nvidia/NV-Segment-CTMR)
- **Interactive MONAI VISTA3D**: [https://github.com/Project-MONAI/VISTA](https://github.com/Project-MONAI/VISTA) · NVIDIA NGC: [monai_vista3d](https://catalog.ngc.nvidia.com/orgs/nvidia/monaitoolkit/models/monai_vista3d)
- **Role in MedEye3d**: 345-class CT & MRI foundation model used primarily for high-accuracy **iliac vessels** (`58: iliac_artery_left`, `59: iliac_artery_right`, `60: iliac_vena_left`, `61: iliac_vena_right`) plus fine abdominal/thoracic organs (`rectum`, `celiac_trunk`, `pulmonary_artery`).

### Installation & Model Download
> [!NOTE]
> You **must** accept the NVIDIA license on Hugging Face (Step 1.2 above). Both **`transformers==4.44.2`** and the tested `lymph_node_rules` Conda `seg` environment (**`transformers 5.24.0` + `monai 1.6.1`**) run `NV-Segment-CTMR` cleanly via `lymph_node_rules/src/anatomy_segmentation/wrappers/nv_segment.py`; if hitting a tied-weights error in another stack, pin `transformers==4.44.2`.

```bash
pip install "monai>=1.3.0" "transformers==4.44.2" huggingface_hub nibabel SimpleITK
export HF_TOKEN="<YOUR_HF_TOKEN>"

# Download NV-Segment-CTMR code + vista3d_pretrained_model/model.pt (832 MB)
huggingface-cli download nvidia/NV-Segment-CTMR \
  --local-dir "$LN_RULES_DIR/data/vox_models/NV-Segment-CTMR"
```

### Usage via `lymph_node_rules` Wrapper
[`src/anatomy_segmentation/wrappers/nv_segment.py`](https://github.com/jakubMitura14/lymph_node_rules) loads `vista3d_pretrained_model/model.pt`, automatically adds the `network.` state-dict prefix required by the Hugging Face checkpoint, backs up any TotalSegmentator iliac masks as `ts_<name>.nii.gz`, and writes NV-Segment iliac and fallback masks:
```bash
PYTHONPATH="$LN_RULES_DIR" python3 -c '
from src.anatomy_segmentation.wrappers.nv_segment import run_nv_segmentator
run_nv_segmentator("Fixed_CT_Volume_0.nii.gz", "segmentations/")
'
```

---

## 5. CADS (Comprehensive Anatomical Dataset and Segmentation)

- **Repository**: [https://github.com/murong-xu/CADS](https://github.com/murong-xu/CADS) (tracked submodule at [`third_party/CADS`](../../third_party/CADS))
- **Model Releases**: [https://github.com/murong-xu/CADS/releases](https://github.com/murong-xu/CADS/releases)
- **Dataset**: [https://huggingface.co/datasets/mrmrx/CADS-dataset](https://huggingface.co/datasets/mrmrx/CADS-dataset)
- **Role in MedEye3d**: Supplies Tasks `556` and `558` injected as labels `531..539` (`seminal_vesicle`, `sigmoid_colon`, `lacrimal_gland_left/right`, `optic_chiasm`, `optic_nerve_left/right`, `spinal_canal`, `pituitary_gland`).

### Setup & Inference
```bash
cd third_party/CADS
pip install -e .

# Download Tasks 556 and 558 weights from GitHub Releases into $CADS_WEIGHTS_PATH
export CADS_WEIGHTS_PATH="/path/to/cads_weights"

python3 cads/scripts/predict_images.py \
  -in /path/to/case/Fixed_CT_Volume_dir \
  -out /path/to/case/cads \
  -task 556 -license research

python3 cads/scripts/predict_images.py \
  -in /path/to/case/Fixed_CT_Volume_dir \
  -out /path/to/case/cads \
  -task 558 -license research
```
`scripts/preprocessing/cads_anatomy_wiring.py` handles priority layering and orientation checks automatically when assembling `BASELINE/max_anatomy.nii.gz`.

---

## 6. Skellytour & SlicerDentalSegmentator

### 6.1. Skellytour (Bone Segmentation & Cortical/Trabecular Subsegmentation)
- **Repository**: [https://github.com/cpwardell/Skellytour](https://github.com/cpwardell/Skellytour) (also documented via [specialized-medical/skellytour](https://github.com/specialized-medical/skellytour))
- **Install & Run**:
  ```bash
  pip install git+https://github.com/cpwardell/Skellytour.git py-cpuinfo gputil
  skellytour -i Fixed_CT_Volume_0.nii.gz -o skelly_out/ -m medium --subseg
  ```
  On first run, Skellytour automatically downloads nnU-Net v2 weights (`Dataset812`/`Dataset815` + `Dataset850` for `--subseg`) into `~/.skellytour`. Ensure `py-cpuinfo` and `gputil` are present in the Python environment (`mainmethod.py` imports both at startup).

### 6.2. SlicerDentalSegmentator (Mandible)
- **Repository**: [https://github.com/gaudot/SlicerDentalSegmentator](https://github.com/gaudot/SlicerDentalSegmentator)
- **Setup**: Uses nnU-Net `Dataset111_453CT` (`fold_0`) or TotalSegmentator licensed `Dataset115_mandible` inside `lymph_node_rules` (`wrappers/slicer_dental.py`), cropped to the `skull.nii.gz` bounding box + 20-voxel margin to avoid OOM.

---

## 7. Prostate MRI & Head/Neck MRI Models

| Model | Source / Repository | Local Path / Wrapper | Purpose |
|---|---|---|---|
| **Dataset501_ProstateZonesLesions** | [huggingface.co/zshojaei/prostate_seg_weights](https://huggingface.co/zshojaei/prostate_seg_weights) | `models/Dataset501_ProstateZonesLesions/` (`scripts/ai/download_prostate_seg_weights.py`) | 8 prostate zones (`1..8`) + MRI lesion (`Label 9`) from `T2W + ADC + DWI` |
| **Prostate158** | [Zenodo Record 7040585](https://zenodo.org/records/7040585) | `models/prostate158/{anatomy,tumor}.pt` (`scripts/ai/run_prostate158_inference.py`) | Community MONAI 3D UNet comparison model |
| **MedSAM2** | [github.com/bowang-lab/MedSAM2](https://github.com/bowang-lab/MedSAM2) · [HF wanglab/MedSAM2](https://huggingface.co/wanglab/MedSAM2) | `models/medsam2/{MedSAM2_latest,MedSAM2_MRI_LiverLesion}.pt` (`scripts/ai/run_medsam2_inference.py`) | BBox-prompted 3D slice propagation |
| **VIBESegmentator** *(optional MRI)* | [github.com/robert-graf/VIBESegmentator](https://github.com/robert-graf/VIBESegmentator) | Used in `lymph_node_rules/scripts/assemble_mri_real_models.py` | Whole-body Dixon/VIBE MRI organs & vessels |
| **VoxTell** *(optional MRI)* | [github.com/MIC-DKFZ/VoxTell](https://github.com/MIC-DKFZ/VoxTell) | `lymph_node_rules/src/anatomy_segmentation/wrappers/voxtell.py` | Text-prompted 3D MRI/CT organ segmentation |

Download `Dataset501_ProstateZonesLesions` weights directly:
```bash
export HF_TOKEN="<YOUR_HF_TOKEN>"
python3 scripts/ai/download_prostate_seg_weights.py
```

---

## 8. Semi-Supervised Edge & Heat-GDT Models (`semiautomatic`)

- **Training & Evaluation Repository**: **[https://github.com/jakubMitura14/semiautomatic](https://github.com/jakubMitura14/semiautomatic)**
- **Hosted XNAT Checkpoint Resource (Best Models Only)**:
  `https://imaging-platform.diz-ag.med.ovgu.de/data/projects/temp/resources/SEMISUPERVISED_EDGE_MODELS`

Based on benchmark evaluation across the local `semiautomatic` repository (Protocol B `N=793` multi-tracer lesions, external `data/pure_ct_lesions/`, and the pure-CT TotalSegmentator hyperparameter sweep), the XNAT resource links documented here point **only to the best model for each modality** (**PET+CT**, **PET**, and **CT**).

### 8.1. Best Models per Modality & Exact XNAT Paths

| Modality | Best Model & Source Checkpoint (`semiautomatic`) | Selection Metrics (Verified) | XNAT Path (`.../temp/resources/SEMISUPERVISED_EDGE_MODELS/files/...`) | Size / MD5 | Local Destination in `MedEye3d.jl` |
|---|---|---|---|---:|---|
| **PET + CT** *(Dual)* | `TotalSegEdgePDE` (`checkpoints/totalseg_edge_pde/best_model.pth`, Epoch 105) | **0.5274** Val DSC at `K=200` (**0.5306** at `K=240`, `N=793`), beating `HED3D-Wide` (`0.5059`), `HED3D-Ultra` (`0.4190`), and Epoch 149 (`0.5251`); also **0.5724** DSC in zero-PET standalone CT lesion fallback | [`totalseg_edge_pde_best_model.pth`](https://imaging-platform.diz-ag.med.ovgu.de/data/projects/temp/resources/SEMISUPERVISED_EDGE_MODELS/files/totalseg_edge_pde_best_model.pth)<br>Code: `totalseg_edge_pde_model.py` | 252.8 MB<br>`67f3607e9b956af6dd809b4058b6e92b` | `assets/models/totalseg_edge_pde/best_model.pth`<br>`scripts/preprocessing/totalseg_edge_pde_model.py` |
| **PET** *(PET-Only)* | `TotalSegEdgePDE_PET` (`checkpoints/totalseg_edge_pde_pet/best_model.pth`, Epoch 29) | **0.5255** pure-PET Val DSC (`N=793`), `+0.138` small/medium gain without CT organ leak, outperforms Zero-CT `TotalSegEdgePDE` (`0.3439` vs `0.2815` on 200-patch check) | [`totalseg_edge_pde_pet_best_model.pth`](https://imaging-platform.diz-ag.med.ovgu.de/data/projects/temp/resources/SEMISUPERVISED_EDGE_MODELS/files/totalseg_edge_pde_pet_best_model.pth)<br>Code: `totalseg_edge_pde_pet_model.py` | 252.7 MB<br>`458c7e8623bae350b27ef2521eaa9a05` | `assets/models/totalseg_edge_pde_pet/best_model.pth`<br>`scripts/preprocessing/totalseg_edge_pde_pet_model.py` |
| **CT** *(CT-Only)* | `TotalSegEdgeNet v1 (High LR)` (`checkpoints/totalseg_edge_v1_high_lr/best_model.pth`, Epoch 26) | **#1** in CT TotalSeg sweep (`val_loss = 0.5633`) and **#1** in 200-patch CT-only benchmark (**0.6222** organ-edge Dice, **0.3334** lesion Heat-GDT DSC vs v0 `0.5955`/`0.3292`, v2 `0.6055`/`0.3299`, v3 `0.6106`/`0.3251`, Zero-PET PDE `0.4710`/`0.2950`) | [`totalseg_edge_v1_high_lr_best_model.pth`](https://imaging-platform.diz-ag.med.ovgu.de/data/projects/temp/resources/SEMISUPERVISED_EDGE_MODELS/files/totalseg_edge_v1_high_lr_best_model.pth)<br>Code: `totalseg_edge_v1_model.py` | 189.5 MB<br>`a9bdb3d80f1b7f6190c3c44d83c01ecc` | `assets/models/totalseg_edge_v1_high_lr/best_model.pth`<br>`scripts/preprocessing/totalseg_edge_v1_model.py` |
| **Manifest** | JSON catalog of the 3 champion models | Exact byte sizes, MD5, SHA-256 sums, and XNAT URLs | [`SEMISUPERVISED_MODELS_MANIFEST.json`](https://imaging-platform.diz-ag.med.ovgu.de/data/projects/temp/resources/SEMISUPERVISED_EDGE_MODELS/files/SEMISUPERVISED_MODELS_MANIFEST.json) | 4.8 KB | — |

### 8.2. Downloading & Installing the Best Checkpoints from XNAT `temp`
```bash
export XNAT_SERVER="https://imaging-platform.diz-ag.med.ovgu.de"
export XNAT_ALIAS="<YOUR_XNAT_ALIAS>"
export XNAT_SECRET="<YOUR_XNAT_SECRET>"
BASE_URL="${XNAT_SERVER}/data/projects/temp/resources/SEMISUPERVISED_EDGE_MODELS/files"

# Download manifest for the 3 champion models (PET+CT, PET, CT)
curl -k -u "${XNAT_ALIAS}:${XNAT_SECRET}" -L \
  "${BASE_URL}/SEMISUPERVISED_MODELS_MANIFEST.json" -o SEMISUPERVISED_MODELS_MANIFEST.json

# Create MedEye3d.jl target directories
mkdir -p assets/models/totalseg_edge_pde \
         assets/models/totalseg_edge_pde_pet \
         assets/models/totalseg_edge_v1_high_lr

# 1. Best PET+CT model (TotalSegEdgePDE)
curl -k -u "${XNAT_ALIAS}:${XNAT_SECRET}" -L \
  "${BASE_URL}/totalseg_edge_pde_best_model.pth" \
  -o assets/models/totalseg_edge_pde/best_model.pth

# 2. Best PET-only model (TotalSegEdgePDE_PET)
curl -k -u "${XNAT_ALIAS}:${XNAT_SECRET}" -L \
  "${BASE_URL}/totalseg_edge_pde_pet_best_model.pth" \
  -o assets/models/totalseg_edge_pde_pet/best_model.pth

# 3. Best CT-only model (TotalSegEdgeNet v1 High LR)
curl -k -u "${XNAT_ALIAS}:${XNAT_SECRET}" -L \
  "${BASE_URL}/totalseg_edge_v1_high_lr_best_model.pth" \
  -o assets/models/totalseg_edge_v1_high_lr/best_model.pth

# (Optional) Companion PyTorch model definitions -> scripts/preprocessing/
for PYFILE in totalseg_edge_pde_model.py totalseg_edge_pde_pet_model.py totalseg_edge_v1_model.py; do
  curl -k -u "${XNAT_ALIAS}:${XNAT_SECRET}" -L \
    "${BASE_URL}/${PYFILE}" -o "scripts/preprocessing/${PYFILE}"
done
```

### 8.3. Interactive In-App Docker Worker (`HELPNet` & `nnInteractive`)
For interactive point/scribble inference inside the GUI (`InferenceClient.jl` -> port `5005`), build and launch [`scripts/ai/Dockerfile`](../../scripts/ai/Dockerfile):
```bash
docker build -t medeye3d-ai:latest -f scripts/ai/Dockerfile scripts/ai/
./scripts/ai/start_docker_worker.sh
```
See [`docs/src/manual/ai_inference_pipeline.md`](../src/manual/ai_inference_pipeline.md) and [`docs/ai_docker_setup.md`](../ai_docker_setup.md) for TCP protocol details.
