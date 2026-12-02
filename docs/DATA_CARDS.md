# Data Cards — PathoAI-Cancer-Detection

All dataset metadata, licenses, DOIs, citations, and verified image counts are tracked automatically in:
- [dataset_registry.json](../datasets/registry/dataset_registry.json)
- [dataset_registry.csv](../datasets/registry/dataset_registry.csv)

## Key Priority Datasets

### 1. Multi-Center Breast FNAC Cytology Dataset (Zenodo 20763900)
- **Organ / Modality:** Breast / Cytology (PAP & MGG stains)
- **Labels:** Yokohama C1–C5 (`C1` Insufficient, `C2` Benign, `C3` Atypical, `C4` Suspicious, `C5` Malignant)
- **License:** CC-BY-4.0 (`DOI: 10.5281/zenodo.20763900`)
- **Patient Grouping:** Verified `patient_id` and `slide_number` metadata in `metadata.zip`.
- **Note:** Full `patches.zip` is ~9.2 GB; metadata/manifest/geojson are acquired by default, with full patch download gated behind `--include-large-patches --allow-over-budget`.

### 2. Breast Cancer Cytological & Histological Images (Zenodo 7890874)
- **Organ / Modality:** Breast Cytology (40x, 3264x2448) & Breast Histopathology/IHC (2048x1536) — strictly separated into distinct cohorts.
- **License:** CC-BY-4.0 (`DOI: 10.5281/zenodo.7890874`)

### 3. LC25000 (Lung & Colon Histopathology)
- **Organ / Modality:** Lung & Colon / Histopathology (H&E, 768x768)
- **License:** CC-BY-4.0 / Apache-2.0 (`arXiv:1912.12142`)
- **Known Limitation:** Source authors generated 25,000 images via augmentation from 1,250 originals; representative subset downloading and leakage-risk flagging are enforced.

### 4. SIPaKMeD (Cervical Cytology)
- **Organ / Modality:** Cervix / Cytology (Pap smear)
- **Classes:** 5 categories mapped conservatively (`Superficial-Intermediate` / `Parabasal` -> `normal`, `Metaplastic` -> `benign`, `Koilocytotic` -> `atypical`, `Dyskeratotic` -> `suspicious`).

### 5. TCGA-BRCA (NCI GDC)
- **Organ / Modality:** Breast / Histopathology WSI
- **Acquisition:** Open diagnostic slide manifest metadata queried via official GDC API (`api.gdc.cancer.gov`); multi-terabyte `.svs` binaries are not auto-downloaded.
