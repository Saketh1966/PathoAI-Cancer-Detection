# Contributing to PathoAI-Cancer-Detection

Thank you for contributing to PathoAI. Please review these scientific and engineering standards before opening a pull request:

1. **Medical Data & Privacy:** Never commit raw medical images, restricted datasets, patient identifiers, or API keys/tokens (`.env`, `kaggle.json`).
2. **Modality Separation:** Keep cytology, histopathology, dermoscopy, and radiology pipelines strictly isolated.
3. **Label Integrity:** Never auto-map `atypical` (e.g., C3) or `suspicious` (e.g., C4) categories to `malignant` (C5). Preserve original expert labels alongside harmonized taxonomy mappings.
4. **Leakage Prevention:** All dataset splits must verify zero patient/group overlap via `verify_no_group_leakage()`.
5. **Testing:** Run `pytest` and verify CI passes before submitting changes.
