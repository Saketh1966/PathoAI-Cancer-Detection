# Research Ethics, Privacy, and Clinical Limitations

## Intended Use & Medical Safety Disclaimer
PathoAI-Cancer-Detection is strictly an **experimental medical AI research and clinical decision-support prototype**.
- It is **NOT** cleared or approved by the FDA, CE, CDSCO, or any regulatory authority.
- It must **NOT** be used as an autonomous cancer diagnosis system or to recommend patient treatment.
- Every prediction and explainability heatmap requires verification by a qualified pathologist alongside full clinical, radiological, and histological correlation.

## Privacy & Metadata Protection
- Raw datasets, patient identifiers, and restricted clinical archives are excluded via `.gitignore` and never committed to GitHub.
- `datasets/validators/cleaner.py` inspects image EXIF metadata for potentially identifying fields (`Artist`, `ImageDescription`, `GPSInfo`, `UserComment`) and flags them.
- `backend/database.py` persists anonymized prediction telemetry (`sample_label` basename only, no patient IDs, MRNs, or demographics).

## Known Limitations
1. **Patient-Grouping Availability:** Some public mirrors (e.g., Zenodo 7890874, HF SIPaKMeD, LC25000) lack explicit patient IDs or contain pre-augmented samples; splits on those cohorts are flagged with `leakage_risk = high` and must NOT be used to claim patient-independent clinical generalization.
2. **Explainability Caveat:** Grad-CAM, Grad-CAM++, and Integrated Gradients highlight regions influencing model logits; they do not establish diagnostic causality or guarantee biologically sound reasoning.
3. **Morphometry Proxies:** Nuclear area, circularity, N/C ratio, and GLCM texture metrics in `src/features/morphology.py` are heuristic automated proxies, not expert-verified pathology measurements.
