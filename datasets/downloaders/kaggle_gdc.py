"""Kaggle API and NCI GDC API adapters (credential & budget aware)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import requests

from datasets.downloaders.base import check_storage_budget, safe_extract_archive
from datasets.registry.catalog import DatasetSpec
from src.config import get_logger

logger = get_logger("datasets.kaggle_gdc")

GDC_PROJECTS_URL = "https://api.gdc.cancer.gov/projects"
GDC_FILES_URL = "https://api.gdc.cancer.gov/files"


def has_kaggle_credentials() -> bool:
    if os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY"):
        return True
    return (Path.home() / ".kaggle" / "kaggle.json").exists()


def download_kaggle_dataset(
    spec: DatasetSpec,
    raw_root: Path,
    allow_over_budget: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    if not has_kaggle_credentials():
        raise PermissionError(
            "Kaggle credentials not configured. Set KAGGLE_USERNAME and KAGGLE_KEY in .env "
            "or place ~/.kaggle/kaggle.json before downloading Kaggle datasets."
        )
    check_storage_budget(int(spec.estimated_size_gb * (1024**3)), allow_over_budget=allow_over_budget)
    ds_dir = raw_root / spec.dataset_id
    if dry_run:
        return {"status": "dry_run", "dataset_id": spec.dataset_id, "provider": "kaggle", "dest": str(ds_dir)}

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    archives_dir = ds_dir / "archives"
    archives_dir.mkdir(parents=True, exist_ok=True)
    api.dataset_download_files(spec.source_id, path=str(archives_dir), unzip=False, quiet=False)
    for z in archives_dir.glob("*.zip"):
        safe_extract_archive(z, ds_dir / "extracted" / z.stem)
    return {"status": "downloaded", "dataset_id": spec.dataset_id, "raw_dir": str(ds_dir)}


def fetch_gdc_slide_manifest(
    project_id: str,
    raw_root: Path,
    size: int = 25,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Query NCI GDC API for open-access Diagnostic Slide metadata without downloading multi-TB WSIs."""
    proj_resp = requests.get(f"{GDC_PROJECTS_URL}/{project_id}", timeout=30)
    proj_resp.raise_for_status()
    proj_data = proj_resp.json().get("data", {})

    filters = {
        "op": "and",
        "content": [
            {"op": "in", "content": {"field": "cases.project.project_id", "value": [project_id]}},
            {"op": "in", "content": {"field": "data_type", "value": ["Slide Image"]}},
            {"op": "in", "content": {"field": "access", "value": ["open"]}},
        ],
    }
    params = {
        "filters": json.dumps(filters),
        "fields": "file_id,file_name,file_size,md5sum,data_format,experimental_strategy,cases.submitter_id",
        "size": size,
        "format": "JSON",
    }
    files_resp = requests.get(GDC_FILES_URL, params=params, timeout=30)
    files_resp.raise_for_status()
    hits = files_resp.json().get("data", {}).get("hits", [])

    manifest_path = raw_root / f"gdc_{project_id.lower()}" / "gdc_slide_manifest.json"
    if not dry_run:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump({"project": proj_data, "slide_count_sampled": len(hits), "slides": hits}, fh, indent=2)

    return {
        "project_id": project_id,
        "name": proj_data.get("name"),
        "primary_site": proj_data.get("primary_site"),
        "sampled_open_slides": len(hits),
        "manifest_path": str(manifest_path),
        "note": "WSI binaries are not auto-downloaded due to multi-terabyte storage size.",
    }
