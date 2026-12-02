<p align="center">
  <img src="docs/banner.svg" alt="PathoAI-Cancer-Detection Banner" width="100%"/>
</p>

<h1 align="center">PathoAI-Cancer-Detection</h1>

<p align="center">
  <strong>An explainable, multi-cancer computational pathology research platform featuring automated dataset acquisition, leakage-aware validation, deep learning benchmarking, and digital pathology analysis.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white" alt="FastAPI"/>
  <img src="https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/License-MIT-green" alt="License"/>
</p>

---

> [!CAUTION]
> **MEDICAL RESEARCH DISCLAIMER:** PathoAI-Cancer-Detection is strictly an **experimental computational pathology research and clinical decision-support prototype**. It is **NOT** an autonomous cancer diagnosis system, has **NOT** received regulatory approval (FDA/CE/CDSCO), and must **NOT** be used to guide patient treatment. All predictions, morphometry proxies, and explainability heatmaps require verification by a qualified pathologist alongside appropriate clinical investigations.

---

## Problem Statement

Computational pathology research frequently suffers from fragmented dataset pipelines, mixed imaging modalities (combining cytology smears with H&E tissue sections or radiology), missing duplicate/quality controls, and patient-level data leakage that inflates validation metrics.

## Proposed Solution

**PathoAI-Cancer-Detection** implements an end-to-end, reproducible, modality-isolated digital pathology platform:
- **Automated Dataset Acquisition:** Resumable downloaders for Zenodo REST API, Hugging Face Datasets, Kaggle API, and NCI GDC API with SHA-256 checksum verification, Zip-Slip extraction guards, and storage budget enforcement.
- **Centralized Provenance Registry:** Synchronized JSON and CSV dataset registries tracking DOIs, licenses, citations, actual verified image counts, annotation quality, and commercial restrictions.
- **Automated Cleaning & Quarantine:** Detects corrupted files, low-resolution/blurry/blank images, suspicious EXIF metadata, exact SHA-256 duplicates, and perceptual hash (pHash) near-duplicates across datasets, quarantining flagged items safely.
- **4-Level Hierarchical Label Taxonomy:** Isolates Modality (`cytology`, `histopathology`) -> Organ -> Research Class (`normal`, `benign`, `atypical`, `suspicious`, `malignant`, `insufficient`, `indeterminate`) -> Subtype / Yokohama C1–C5 reporting categories without ever auto-mapping `atypical` or `suspicious` to `malignant`.
- **Leakage-Aware Splitting:** Patient/group-stratified splits per `(organ, modality)` cohort with automated zero-overlap verification (`verify_no_group_leakage`) and explicit leakage-risk reporting.
- **Multi-Architecture Training & Calibration:** Compares Baseline CNN, DenseNet-121, EfficientNet-B0, ResNet-50, ConvNeXt-Tiny, ViT-Tiny, Swin-Tiny, and Attention-MIL with focal/class-weighted loss, temperature scaling, and energy-based OOD detection.
- **Explainable AI & Guarded Deployment:** Side-by-side Grad-CAM, Grad-CAM++, and Integrated Gradients heatmaps served via FastAPI + SQLite + Streamlit, rejecting unsupported modalities and low-quality/OOD inputs.

---

## Architecture Diagram

```mermaid
flowchart LR
    A["Dataset Discovery & APIs<br/>(Zenodo, HF, Kaggle, GDC)"] --> B["Resumable Downloader<br/>(SHA-256, Budget & Zip-Slip Guard)"]
    B --> C["Harmonizer & Cleaner<br/>(4-Level Labels, pHash Dedup, Quarantine)"]
    C --> D["Leakage-Aware Splitter<br/>(Patient/Group Stratified Splits)"]
    D --> E["Modality-Specific Preprocessing<br/>(Reinhard/Macenko H&E, Cytology RGB)"]
    E --> F["Training & Calibration<br/>(CNN, ViT, Swin, AttentionMIL)"]
    F --> G["Evaluation & XAI<br/>(ROC/PR-AUC, ECE, Grad-CAM, IG)"]
    G --> H["FastAPI + SQLite + Streamlit<br/>(Quality/OOD Guards & Reports)"]
```

---

## Supported Cancer Types & Dataset Provenance

All 14 cataloged datasets are tracked in [dataset_registry.json](datasets/registry/dataset_registry.json) and [dataset_registry.csv](datasets/registry/dataset_registry.csv). Currently verified & integrated cohorts in this workspace:

| Dataset ID | Organ & Modality | Provider & License | Status in Workspace | Verified Images |
|---|---|---|---|---|
| `zenodo_20763900_breast_fnac` | Breast Cytology (FNAC C1–C5) | Zenodo (`CC-BY-4.0`) | Metadata, WSI manifest & 470 GeoJSON ROIs acquired (`patches.zip` 9.2 GB gated by budget) | Metadata verified (`0` patches auto-downloaded) |
| `zenodo_7890874_breast_cytology` | Breast Cytology (40x) | Zenodo (`CC-BY-4.0`) | Downloaded, checksum-verified & validated | **73** (`57` benign, `16` malignant) |
| `hf_sipakmed` | Cervical Cytology (Pap) | Hugging Face (Academic) | Representative subset validated (`1` blurry/low-res quarantined) | **299** (`120` normal, `60` benign, `60` atypical, `59` suspicious) |
| `hf_lc25000` | Lung Histopathology (H&E) | Hugging Face (`CC-BY-4.0` / `Apache-2.0`) | Representative subset validated | **120** (`40` normal, `80` malignant) |
| `gdc_tcga_brca` | Breast Histopathology (WSI) | NCI GDC API (Open metadata) | Slide manifest queried (`gdc_slide_manifest.json`) | Multi-TB WSIs excluded from auto-download |

Additional cataloged datasets ready for acquisition when storage/credentials permit: `zenodo_7890874_breast_histology`, `hf_sci_breast_fnac`, `hf_breakhis`, `hf_bach`, `kaggle_idc_breast`, `portal_bracs`, `portal_camelyon16`, `zenodo_1214456_crc`, and `kaggle_panda_prostate`.

---

## Actual Evaluation Results (Internal Research Benchmarks)

All metrics below are measured directly from [model_comparison.csv](reports/model_comparison.csv) after 6-epoch training with temperature-scaled validation calibration and validation-selected operating thresholds.

### 1. Breast Cytology (`breast_cytology`, `internal_test` n = 14)

| Architecture | Accuracy | Balanced Acc | Macro-F1 | Sensitivity | Specificity | ROC-AUC | PR-AUC | ECE | Brier |
|---|---|---|---|---|---|---|---|---|---|
| `baseline_cnn` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.2602 | 0.1448 |
| `densenet121` | 0.9286 | 0.9545 | 0.9048 | 1.0000 | 0.9091 | 1.0000 | 1.0000 | **0.0195** | **0.0046** |
| `efficientnet_b0` | 0.9286 | 0.8333 | 0.8783 | 0.6667 | 1.0000 | 0.9697 | 0.9167 | 0.0594 | 0.0645 |
| `resnet50` | 0.8571 | 0.6667 | 0.7083 | 0.3333 | 1.0000 | 0.9697 | 0.9167 | 0.3326 | 0.2692 |
| `vit_tiny_patch16_224` | 0.6429 | 0.7727 | 0.6257 | 1.0000 | 0.5455 | 1.0000 | 1.0000 | 0.1093 | 0.0806 |

### 2. Cervical Cytology (`cervix_cytology`, `internal_test` n = 60, 4 classes)

| Architecture | Accuracy | Balanced Acc | Macro-F1 | ROC-AUC | PR-AUC | ECE | Brier |
|---|---|---|---|---|---|---|---|
| `densenet121` | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **0.0084** | **0.0009** |
| `vit_tiny_patch16_224` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0907 | 0.0115 |
| `efficientnet_b0` | 0.9000 | 0.8958 | 0.8942 | 0.9828 | 0.9635 | 0.0612 | 0.0438 |
| `baseline_cnn` | 0.8333 | 0.8958 | 0.8560 | 0.9954 | 0.9871 | 0.1430 | 0.0677 |
| `resnet50` | 0.7167 | 0.8021 | 0.7449 | 0.9805 | 0.9686 | 0.1871 | 0.1040 |

### 3. Lung Histopathology (`lung_histopathology`, `internal_test` n = 24)

| Architecture | Accuracy | Balanced Acc | Macro-F1 | Sensitivity | Specificity | ROC-AUC | PR-AUC | ECE | Brier |
|---|---|---|---|---|---|---|---|---|---|
| `efficientnet_b0` | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **0.0001** | **0.0000** |
| `densenet121` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0003 | 0.0000 |
| `vit_tiny_patch16_224` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.2346 | 0.2036 |
| `baseline_cnn` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.3660 | 0.2169 |
| `resnet50` | 0.9583 | 0.9688 | 0.9545 | 0.9375 | 1.0000 | 0.9922 | 0.9963 | 0.0329 | 0.2436 |

> [!IMPORTANT]
> Small internal test splits and lack of explicit patient IDs in the downloaded Zenodo 7890874, HF SIPaKMeD, and HF LC25000 mirrors mean these numbers reflect internal benchmark performance only (`leakage_risk = high`). External multi-center patient-grouped validation (such as full Zenodo 20763900 `patches.zip` or BreaKHis) is required before generalizing claims.

---

## Explainable AI Examples

Generated side-by-side panels (Original 224x224, Grad-CAM, Grad-CAM++, Integrated Gradients):

![Breast Cytology XAI](docs/examples/breast_cytology_xai.png)
![Cervical Cytology XAI](docs/examples/cervix_cytology_xai.png)
![Lung Histopathology XAI](docs/examples/lung_histopathology_xai.png)

---

## Quick-Start Instructions

### 1. Environment Setup

```bash
git clone https://github.com/Saketh1966/PathoAI-Cancer-Detection.git
cd PathoAI-Cancer-Detection
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### 2. Automated Dataset & Training CLI

```bash
# Discover datasets & sync JSON/CSV registry
python -m datasets discover

# Dry-run or run priority acquisition (Breast FNAC)
python -m datasets download --priority breast-fnac --dry-run
python -m datasets download --dataset-id zenodo_7890874_breast_cytology

# Validate, deduplicate, preprocess & create leakage-aware splits
python -m datasets validate
python -m datasets deduplicate
python -m datasets preprocess
python -m datasets split

# Train, evaluate, and generate Explainable AI panels
python -m src.training.train --models baseline_cnn efficientnet_b0 densenet121 resnet50 vit_tiny_patch16_224 --epochs 6
python -m src.evaluation.evaluate
python -m src.explainability.explainer --max-samples 3

# Run automated test suite
python -m pytest
```

### 3. Launch Backend API & Digital Pathology Dashboard

```bash
# Terminal 1: FastAPI backend
uvicorn backend.app:app --host 127.0.0.1 --port 8000

# Terminal 2: Streamlit dashboard
streamlit run frontend/app.py --server.port 8501
```

Or with Docker Compose:

```bash
docker compose up --build
```

---

## Documentation

- [Architecture Overview](docs/ARCHITECTURE.md)
- [Model Cards](docs/MODEL_CARDS.md)
- [Data Cards](docs/DATA_CARDS.md)
- [Research Ethics, Privacy & Limitations](docs/ETHICS_AND_LIMITATIONS.md)
- [Contributing Guide](CONTRIBUTING.md)

## Roadmap

- Acquire and benchmark full C1–C5 `patches.zip` (9.2 GB) from Zenodo `20763900` on GPU hardware with patient-level splits.
- Integrate pathology foundation model encoders (e.g., UNI / CONCH / Virchow) subject to Hugging Face credential approval and VRAM capacity.
- Add Attention-MIL training pipeline for multi-patch WSI bags using `wsi-manifest.zip` and GeoJSON ROIs.
- Expand external validation cohorts across BreaKHis, CRC-VAL-HE-7K, and independent multi-center cytology sets.
