"""Zenodo REST API dataset discovery and acquisition."""

from __future__ import annotations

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

logger = get_logger("datasets.zenodo")

ZENODO_API_URL = "https://zenodo.org/api/records"


def fetch_zenodo_record(record_id: str, timeout: int = 30) -> dict[str, Any]:
    resp = requests.get(f"{ZENODO_API_URL}/{record_id}", timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def search_zenodo_datasets(query: str, size: int = 5) -> list[dict[str, Any]]:
    resp = requests.get(
        ZENODO_API_URL,
        params={"q": query, "type": "dataset", "size": size},
        timeout=30,
    )
    resp.raise_for_status()
    hits = resp.json().get("hits", {}).get("hits", [])
    results = []
    for h in hits:
        meta = h.get("metadata", {})
        results.append(
            {
                "record_id": str(h.get("id")),
                "title": meta.get("title"),
                "doi": h.get("doi"),
                "license": (meta.get("license") or {}).get("id"),
                "access_right": meta.get("access_right"),
                "file_count": len(h.get("files", [])),
                "total_size_bytes": sum(f.get("size", 0) for f in h.get("files", [])),
                "url": f"https://zenodo.org/records/{h.get('id')}",
            }
        )
    return results


def download_zenodo_dataset(
    spec: DatasetSpec,
    raw_root: Path,
    target_files: list[str] | None = None,
    allow_over_budget: bool = False,
    dry_run: bool = False,
    extract: bool = True,
) -> dict[str, Any]:
    """Download specified (or catalog target) files from a Zenodo record."""
    record = fetch_zenodo_record(spec.source_id)
    files = record.get("files", [])
    wanted = set(target_files or spec.target_files or [f["key"] for f in files])
    selected = [f for f in files if f["key"] in wanted]
    if not selected:
        raise FileNotFoundError(f"No matching files {wanted} in Zenodo record {spec.source_id}")

    total_bytes = sum(int(f.get("size", 0)) for f in selected)
    check_storage_budget(total_bytes, allow_over_budget=allow_over_budget)

    ds_dir = raw_root / spec.dataset_id
    archives_dir = ds_dir / "archives"
    extracted_dir = ds_dir / "extracted"
    downloaded_results = []
    extracted_files_count = 0

    for f in selected:
        key = f["key"]
        url = f.get("links", {}).get("self") or f"https://zenodo.org/api/records/{spec.source_id}/files/{key}/content"
        checksum = f.get("checksum")
        dest = archives_dir / key
        res = download_file_resumable(url, dest, expected_checksum=checksum, dry_run=dry_run)
        downloaded_results.append(res)

        if extract and not dry_run and dest.exists() and dest.suffix.lower() in {".zip", ".tar", ".gz", ".tgz"}:
            sub_extract = extracted_dir / dest.stem
            if not sub_extract.exists() or not any(sub_extract.iterdir()):
                logger.info("Extracting %s -> %s", dest.name, sub_extract)
                extracted = safe_extract_archive(dest, sub_extract)
                extracted_files_count += len(extracted)
            else:
                extracted_files_count += sum(1 for p in sub_extract.rglob("*") if p.is_file())

    return {
        "dataset_id": spec.dataset_id,
        "provider": "zenodo",
        "record_id": spec.source_id,
        "doi": record.get("doi"),
        "license": (record.get("metadata") or {}).get("license", {}).get("id"),
        "selected_files": [f["key"] for f in selected],
        "total_bytes": total_bytes,
        "downloads": downloaded_results,
        "extracted_files_count": extracted_files_count,
        "raw_dir": str(ds_dir),
    }
