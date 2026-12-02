"""Hugging Face Datasets discovery and representative subset acquisition."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import requests

from datasets.downloaders.base import (
    check_storage_budget,
    download_file_resumable,
    safe_extract_archive,
)
from datasets.registry.catalog import DatasetSpec
from src.config import get_logger

logger = get_logger("datasets.huggingface")

HF_API_DATASETS = "https://huggingface.co/api/datasets"


def search_huggingface_datasets(query: str, limit: int = 5) -> list[dict[str, Any]]:
    resp = requests.get(
        HF_API_DATASETS,
        params={"search": query, "limit": limit, "sort": "downloads", "direction": -1},
        timeout=30,
    )
    resp.raise_for_status()
    return [
        {
            "id": item.get("id"),
            "downloads": item.get("downloads", 0),
            "likes": item.get("likes", 0),
            "url": f"https://huggingface.co/datasets/{item.get('id')}",
        }
        for item in resp.json()
    ]


def download_hf_representative_subset(
    spec: DatasetSpec,
    raw_root: Path,
    max_files_per_class: int = 40,
    extensions: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"),
    dry_run: bool = False,
) -> dict[str, Any]:
    """Download a balanced per-class subset of image files directly from a HF dataset repo."""
    headers = {}
    token = os.getenv("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    meta_resp = requests.get(f"{HF_API_DATASETS}/{spec.source_id}", headers=headers, timeout=30)
    meta_resp.raise_for_status()
    siblings = meta_resp.json().get("siblings", [])

    # Group image files by parent folder (which encodes class in LC25000 / SIPaKMeD)
    by_folder: dict[str, list[str]] = {}
    archive_files: list[str] = []
    for s in siblings:
        rf = s.get("rfilename", "")
        lower = rf.lower()
        if lower.endswith(extensions):
            folder = Path(rf).parent.as_posix()
            by_folder.setdefault(folder, []).append(rf)
        elif lower.endswith((".zip", ".tar", ".tar.gz")):
            archive_files.append(rf)

    ds_dir = raw_root / spec.dataset_id
    downloaded: list[dict[str, Any]] = []

    if by_folder:
        selected_paths: list[str] = []
        for folder in sorted(by_folder):
            selected_paths.extend(sorted(by_folder[folder])[:max_files_per_class])

        # Rough safety budget check assuming <= 2MB/image max
        check_storage_budget(len(selected_paths) * 2 * 1024 * 1024, allow_over_budget=False)

        for rf in selected_paths:
            url = f"https://huggingface.co/datasets/{spec.source_id}/resolve/main/{rf}"
            dest = ds_dir / "extracted" / rf
            res = download_file_resumable(url, dest, headers=headers, dry_run=dry_run)
            downloaded.append(res)
    elif archive_files:
        # Single archive repo (e.g., BreaKHis or SCI FNAC)
        rf = archive_files[0]
        url = f"https://huggingface.co/datasets/{spec.source_id}/resolve/main/{rf}"
        head = requests.head(url, headers=headers, allow_redirects=True, timeout=20)
        size = int(head.headers.get("Content-Length", 0))
        check_storage_budget(size, allow_over_budget=False)
        dest = ds_dir / "archives" / Path(rf).name
        res = download_file_resumable(url, dest, headers=headers, dry_run=dry_run)
        downloaded.append(res)
        if not dry_run and dest.exists():
            safe_extract_archive(dest, ds_dir / "extracted" / dest.stem)
    else:
        raise FileNotFoundError(f"No downloadable image files or archives found in HF dataset {spec.source_id}")

    return {
        "dataset_id": spec.dataset_id,
        "provider": "huggingface",
        "source_id": spec.source_id,
        "files_processed": len(downloaded),
        "raw_dir": str(ds_dir),
    }
