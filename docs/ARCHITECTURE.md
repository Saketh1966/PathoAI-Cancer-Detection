# System Architecture

PathoAI is structured as a modular, modality-isolated computational pathology pipeline:

```mermaid
flowchart LR
    A["Dataset Discovery & APIs<br/>(Zenodo, HF, Kaggle, GDC)"] --> B["Resumable Downloader<br/>(SHA-256, Budget & Zip-Slip Guard)"]
    B --> C["Harmonizer & Cleaner<br/>(4-Level Labels, pHash Dedup, Quarantine)"]
    C --> D["Leakage-Aware Splitter<br/>(Patient/Group Stratified Splits)"]
    D --> E["Modality-Specific Preprocessing<br/>(Reinhard/Macenko H&E, CytologyRGB)"]
    E --> F["Training & Calibration<br/>(Baseline CNN, ResNet50, EfficientNet, DenseNet, ConvNeXt, ViT, Swin, AttentionMIL)"]
    F --> G["Evaluation & XAI<br/>(ROC/PR-AUC, ECE, CIs, Grad-CAM, Grad-CAM++, IG)"]
    G --> H["FastAPI + SQLite + Streamlit Dashboard<br/>(OOD/Quality Rejection & Report Export)"]
```

## Core Design Principles
- **Strict Modality Isolation:** Cytology (`breast_cytology`, `cervix_cytology`) and histopathology (`lung_histopathology`, `breast_histopathology`, etc.) are never pooled into a single classifier.
- **4-Level Label Taxonomy:** Level 1 (Modality) -> Level 2 (Organ) -> Level 3 (Research Class: `normal`, `benign`, `atypical`, `suspicious`, `malignant`, `insufficient`, `indeterminate`) -> Level 4 (Subtype / Yokohama C1-C5).
- **Guardrails at Inference:** Unsupported modalities, blank/blurry/corrupted images, and high-energy OOD inputs are rejected rather than forcing a prediction.
