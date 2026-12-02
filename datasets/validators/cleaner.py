"""Image validation, quality analysis, metadata privacy checks, deduplication, and quarantine."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import imagehash
import numpy as np
import pandas as pd
from PIL import ExifTags, Image

from datasets.downloaders.base import compute_file_hash
from src.config import PROJECT_ROOT, get_config, get_logger

logger = get_logger("datasets.cleaner")

SUSPICIOUS_EXIF_TAGS = {"Artist", "Copyright", "ImageDescription", "UserComment", "GPSInfo", "Make", "Model"}


def inspect_image_quality(path: Path, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run integrity, resolution, blur, exposure, tissue fraction, and EXIF privacy checks."""
    cfg = cfg or get_config().get("cleaning", {})
    min_w = int(cfg.get("min_width", 64))
    min_h = int(cfg.get("min_height", 64))
    max_ar = float(cfg.get("max_aspect_ratio", 6.0))
    blur_thresh = float(cfg.get("blur_laplacian_threshold", 18.0))
    min_bright = float(cfg.get("min_brightness", 15.0))
    max_bright = float(cfg.get("max_brightness", 248.0))
    min_contrast = float(cfg.get("min_contrast_std", 8.0))
    min_tissue = float(cfg.get("min_tissue_fraction", 0.08))

    issues: list[str] = []
    metadata_flags: list[str] = []

    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            exif = img.getexif()
            if exif:
                for tag_id, val in exif.items():
                    tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                    if tag_name in SUSPICIOUS_EXIF_TAGS and str(val).strip():
                        metadata_flags.append(f"{tag_name}:{str(val)[:40]}")
            rgb = img.convert("RGB")
            width, height = rgb.size
            phash = str(imagehash.phash(rgb))
            arr = np.asarray(rgb, dtype=np.uint8)
    except Exception as exc:
        return {
            "valid": False,
            "corrupted": True,
            "issues": [f"unreadable_image:{type(exc).__name__}"],
            "metadata_flags": [],
            "width": 0,
            "height": 0,
            "blur_score": 0.0,
            "brightness": 0.0,
            "contrast": 0.0,
            "tissue_fraction": 0.0,
            "phash": "",
            "sha256": "",
        }

    if width < min_w or height < min_h:
        issues.append(f"low_resolution:{width}x{height}")
    ar = max(width, height) / max(1, min(width, height))
    if ar > max_ar:
        issues.append(f"extreme_aspect_ratio:{ar:.2f}")

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    contrast = float(gray.std())

    # Tissue / foreground fraction: non-near-white and non-near-black pixels
    tissue_mask = (gray < 235) & (gray > 12)
    tissue_fraction = float(tissue_mask.mean())

    if blur_score < blur_thresh:
        issues.append(f"blurry:{blur_score:.1f}")
    if brightness < min_bright or brightness > max_bright:
        issues.append(f"exposure_out_of_range:{brightness:.1f}")
    if contrast < min_contrast:
        issues.append(f"low_contrast:{contrast:.1f}")
    if tissue_fraction < min_tissue:
        issues.append(f"low_tissue_fraction:{tissue_fraction:.3f}")

    sha256 = compute_file_hash(path, "sha256")
    # Corrupted = unreadable; quality warning != hard corruption unless unreadable/tiny/blank
    hard_fail = any(
        i.startswith(("unreadable", "low_resolution", "low_contrast", "low_tissue_fraction"))
        for i in issues
    )
    return {
        "valid": not hard_fail,
        "corrupted": False,
        "issues": issues,
        "metadata_flags": metadata_flags,
        "width": width,
        "height": height,
        "blur_score": round(blur_score, 2),
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "tissue_fraction": round(tissue_fraction, 4),
        "phash": phash,
        "sha256": sha256,
    }


def _quarantine_file(src: Path, dataset_id: str, reason: str, quarantine_root: Path) -> Path:
    dest = quarantine_root / dataset_id / src.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if src.exists() and not dest.exists():
        shutil.move(str(src), str(dest))
    logger.warning("Quarantined %s (%s) -> %s", src.name, reason, dest)
    return dest


def validate_and_clean_manifest(
    manifest_df: pd.DataFrame,
    quarantine_root: Path | None = None,
    quarantine_on_failure: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate all manifest rows, quarantine hard failures, and return cleaned DataFrame + report."""
    if manifest_df.empty:
        return manifest_df, {"total_checked": 0, "valid_count": 0, "quarantined_count": 0}

    cfg = get_config().get("cleaning", {})
    quarantine_root = quarantine_root or (PROJECT_ROOT / "data" / "quarantine")
    quarantine_root.mkdir(parents=True, exist_ok=True)

    records = []
    quarantined = []

    for row in manifest_df.to_dict(orient="records"):
        path = Path(row["image_path"])
        if not path.exists():
            quarantined.append({**row, "quarantine_reason": "missing_file"})
            continue
        if not str(row.get("research_class", "")).strip() or row.get("research_class") == "indeterminate":
            if quarantine_on_failure:
                _quarantine_file(path, row["dataset_id"], "missing_or_indeterminate_label", quarantine_root)
            quarantined.append({**row, "quarantine_reason": "missing_or_indeterminate_label"})
            continue

        metrics = inspect_image_quality(path, cfg)
        enriched = {**row, **metrics}
        if not metrics["valid"]:
            reason = ";".join(metrics["issues"])
            if quarantine_on_failure:
                _quarantine_file(path, row["dataset_id"], reason, quarantine_root)
            quarantined.append({**enriched, "quarantine_reason": reason})
        else:
            records.append(enriched)

    clean_df = pd.DataFrame(records)
    quarantine_df = pd.DataFrame(quarantined)
    if not quarantine_df.empty:
        quarantine_df.to_csv(quarantine_root / "quarantine_log.csv", index=False)

    report = {
        "total_checked": len(manifest_df),
        "valid_count": len(clean_df),
        "quarantined_count": len(quarantine_df),
        "class_distribution": clean_df["research_class"].value_counts().to_dict() if not clean_df.empty else {},
        "modality_distribution": clean_df["modality"].value_counts().to_dict() if not clean_df.empty else {},
        "metadata_flagged_count": int(sum(1 for r in records if r.get("metadata_flags"))),
    }
    return clean_df, report


def deduplicate_manifest(
    manifest_df: pd.DataFrame,
    quarantine_root: Path | None = None,
    phash_threshold: int = 4,
    quarantine_duplicates: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Detect exact (SHA-256) and near-duplicate (pHash) images within and across datasets."""
    if manifest_df.empty:
        return manifest_df, {"exact_duplicates": 0, "near_duplicates": 0, "cross_dataset_duplicates": 0}

    quarantine_root = quarantine_root or (PROJECT_ROOT / "data" / "quarantine")
    seen_sha: dict[str, str] = {}
    seen_phash: list[tuple[imagehash.ImageHash, str, str]] = []

    kept = []
    exact_dups = []
    near_dups = []
    cross_dataset_dups = 0

    for row in manifest_df.to_dict(orient="records"):
        sha = row.get("sha256") or compute_file_hash(Path(row["image_path"]), "sha256")
        row["sha256"] = sha
        ds_id = row["dataset_id"]

        if sha in seen_sha:
            if seen_sha[sha] != ds_id:
                cross_dataset_dups += 1
            if quarantine_duplicates:
                _quarantine_file(Path(row["image_path"]), ds_id, "exact_duplicate", quarantine_root)
            exact_dups.append(row)
            continue

        ph_str = row.get("phash") or ""
        is_near_dup = False
        if ph_str:
            ph_obj = imagehash.hex_to_hash(ph_str)
            for prev_hash, prev_ds, _ in seen_phash:
                if (ph_obj - prev_hash) <= phash_threshold:
                    is_near_dup = True
                    if prev_ds != ds_id:
                        cross_dataset_dups += 1
                    break
            if not is_near_dup:
                seen_phash.append((ph_obj, ds_id, row["image_path"]))

        if is_near_dup:
            if quarantine_duplicates:
                _quarantine_file(Path(row["image_path"]), ds_id, "near_duplicate", quarantine_root)
            near_dups.append(row)
            continue

        seen_sha[sha] = ds_id
        kept.append(row)

    dedup_df = pd.DataFrame(kept)
    summary = {
        "input_count": len(manifest_df),
        "kept_count": len(dedup_df),
        "exact_duplicates": len(exact_dups),
        "near_duplicates": len(near_dups),
        "cross_dataset_duplicates": cross_dataset_dups,
    }
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    with open(reports_dir / "cleaning_dedup_report.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return dedup_df, summary
