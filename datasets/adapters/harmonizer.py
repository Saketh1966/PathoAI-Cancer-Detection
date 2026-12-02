"""Dataset-specific adapters and 4-level hierarchical label harmonization."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from datasets.registry.catalog import DatasetSpec, get_dataset_spec
from src.config import PROJECT_ROOT, get_label_taxonomy, get_logger

logger = get_logger("datasets.harmonizer")

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def map_label(mapping_key: str, raw_label: str) -> tuple[str, str]:
    """Map an original label to (Level 3 research_class, Level 4 subtype).

    Never auto-maps atypical/suspicious labels to malignant.
    """
    taxonomy = get_label_taxonomy().get("label_mappings", {})
    table = taxonomy.get(mapping_key, {})

    norm = raw_label.strip()
    if norm in table:
        entry = table[norm]
        return entry["research_class"], entry["subtype"]

    lower = norm.lower().replace("-", "_").replace(" ", "_")
    for key, entry in table.items():
        if key.lower() == lower or key.lower() in lower:
            return entry["research_class"], entry["subtype"]

    # Conservative keyword fallback without escalating atypical/suspicious
    if "insufficient" in lower or "inadequate" in lower or lower == "c1":
        return "insufficient", norm
    if "suspicious" in lower or "dyskeratotic" in lower or lower == "c4":
        return "suspicious", norm
    if "atypical" in lower or "koilocytotic" in lower or lower == "c3":
        return "atypical", norm
    if any(k in lower for k in ("malignant", "carcinoma", "cancer", "tumor", "aca", "scc", "invasive", "insitu", "c5")):
        return "malignant", norm
    if any(k in lower for k in ("benign", "fibroadenoma", "adenosis", "metaplastic", "c2")):
        return "benign", norm
    if any(k in lower for k in ("normal", "healthy", "superficial", "parabasal")):
        return "normal", norm
    return "indeterminate", norm


def _infer_label_from_path(img_path: Path, dataset_root: Path) -> str:
    rel_parts = img_path.relative_to(dataset_root).parts
    # Look through parent directories for diagnostic names
    ignore = {"extracted", "cytological_images", "histological_images", "images", "patches", "train", "val", "test"}
    for part in rel_parts[:-1]:
        if part.lower() not in ignore:
            return part
    return img_path.stem.split("_")[0]


def _infer_patient_group(dataset_id: str, img_path: Path, raw_label: str) -> tuple[str | None, str, str]:
    """Extract (patient_id, slide_id, grouping_basis) from metadata/filenames when available."""
    stem = img_path.stem
    # BreaKHis pattern: SOB_B_A-14-22549AB-40-001
    m_breakhis = re.search(r"-\d{2}-(\d+[A-Z]*)-", stem)
    if "breakhis" in dataset_id and m_breakhis:
        pid = m_breakhis.group(1)
        return pid, f"{pid}_{stem}", "patient_id"

    # Zenodo 20763900 slide prefix if present in filename (e.g. 02B2059241M_patch_001)
    m_slide = re.match(r"^([0-9]{2}[A-Z][0-9]+[PM])_", stem)
    if m_slide:
        slide_id = m_slide.group(1)
        return None, slide_id, "slide_id"

    # Generic fallback: folder + prefix
    return None, f"{dataset_id}:{raw_label}:{stem}", "image_only_high_leakage_risk"


def build_dataset_manifest(dataset_id: str, raw_dir: Path) -> pd.DataFrame:
    """Scan extracted dataset files and construct a harmonized manifest DataFrame."""
    spec: DatasetSpec = get_dataset_spec(dataset_id)
    extracted_dir = raw_dir / "extracted"
    if not extracted_dir.exists():
        logger.warning("Extracted directory missing for %s: %s", dataset_id, extracted_dir)
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for path in sorted(extracted_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        # For Zenodo 7890874 histology folders containing both H&E and IHC, tag stain properly
        stain = spec.staining
        lower_name = path.name.lower()
        if "7890874" in dataset_id and spec.modality == "histopathology":
            if "ihc" in lower_name or "igx" in lower_name:
                stain = "IHC"
            else:
                stain = "H&E"

        raw_label = _infer_label_from_path(path, extracted_dir)
        research_class, subtype = map_label(spec.label_mapping_key, raw_label)
        patient_id, group_id, grouping_basis = _infer_patient_group(dataset_id, path, raw_label)

        organ = spec.organ
        if "lc25000" in dataset_id:
            if "colon" in raw_label.lower() or "colon" in path.name.lower():
                organ = "colon"
            elif "lung" in raw_label.lower() or "lung" in path.name.lower():
                organ = "lung"

        rows.append(
            {
                "dataset_id": dataset_id,
                "image_path": str(path.resolve()),
                "rel_path": path.relative_to(PROJECT_ROOT).as_posix(),
                "modality": spec.modality,
                "organ": organ,
                "cancer_type": spec.cancer_type,
                "staining": stain,
                "magnification": spec.magnification,
                "original_label": raw_label,
                "research_class": research_class,
                "subtype": subtype,
                "patient_id": patient_id or "",
                "group_id": patient_id or group_id,
                "grouping_basis": grouping_basis,
                "leakage_risk": "low" if patient_id else ("medium" if grouping_basis == "slide_id" else "high"),
            }
        )

    df = pd.DataFrame(rows)
    logger.info("Built manifest for %s: %d images", dataset_id, len(df))
    return df


def build_all_manifests(
    raw_root: Path | None = None,
    manifests_dir: Path | None = None,
) -> pd.DataFrame:
    raw_root = raw_root or (PROJECT_ROOT / "data" / "raw")
    manifests_dir = manifests_dir or (PROJECT_ROOT / "data" / "manifests")
    manifests_dir.mkdir(parents=True, exist_ok=True)

    frames: list[pd.DataFrame] = []
    if raw_root.exists():
        for ds_dir in sorted(raw_root.iterdir()):
            if not ds_dir.is_dir():
                continue
            try:
                get_dataset_spec(ds_dir.name)
            except KeyError:
                continue
            df = build_dataset_manifest(ds_dir.name, ds_dir)
            if not df.empty:
                df.to_csv(manifests_dir / f"{ds_dir.name}_manifest.csv", index=False)
                frames.append(df)

    master = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    master.to_csv(manifests_dir / "master_manifest.csv", index=False)
    return master
