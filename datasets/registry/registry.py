"""Centralized dataset provenance registry (JSON + CSV) without fabricated metrics."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from datasets.registry.catalog import DatasetSpec, get_catalog
from src.config import PROJECT_ROOT

REGISTRY_DIR = PROJECT_ROOT / "datasets" / "registry"
REGISTRY_JSON = REGISTRY_DIR / "dataset_registry.json"
REGISTRY_CSV = REGISTRY_DIR / "dataset_registry.csv"


REGISTRY_FIELDNAMES = [
    "dataset_id",
    "name",
    "version",
    "priority_group",
    "provider",
    "source_url",
    "doi",
    "citation",
    "license",
    "cancer_type",
    "organ",
    "modality",
    "staining",
    "magnification",
    "patient_count",
    "image_count",
    "original_labels",
    "harmonized_labels",
    "download_size_bytes",
    "download_status",
    "annotation_quality",
    "known_limitations",
    "commercial_use_restrictions",
    "patient_grouping_available",
    "last_verified_utc",
]


class DatasetRegistry:
    """Maintains verified provenance and actual extracted counts for all datasets."""

    def __init__(self, json_path: Path = REGISTRY_JSON, csv_path: Path = REGISTRY_CSV):
        self.json_path = json_path
        self.csv_path = csv_path
        self.json_path.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> dict[str, dict[str, Any]]:
        if not self.json_path.exists():
            return self.sync_from_catalog()
        with open(self.json_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return {entry["dataset_id"]: entry for entry in data.get("datasets", [])}

    def sync_from_catalog(self) -> dict[str, dict[str, Any]]:
        existing = {}
        if self.json_path.exists():
            with open(self.json_path, "r", encoding="utf-8") as fh:
                existing = {d["dataset_id"]: d for d in json.load(fh).get("datasets", [])}

        records: dict[str, dict[str, Any]] = {}
        for spec in get_catalog():
            prev = existing.get(spec.dataset_id, {})
            records[spec.dataset_id] = self._build_record(spec, prev)
        self.save(records)
        return records

    def _build_record(self, spec: DatasetSpec, prev: dict[str, Any]) -> dict[str, Any]:
        return {
            "dataset_id": spec.dataset_id,
            "name": spec.name,
            "version": spec.version,
            "priority_group": spec.priority_group,
            "provider": spec.provider,
            "source_url": spec.source_url,
            "doi": spec.doi,
            "citation": spec.citation,
            "license": spec.license,
            "cancer_type": spec.cancer_type,
            "organ": spec.organ,
            "modality": spec.modality,
            "staining": spec.staining,
            "magnification": spec.magnification,
            "patient_count": prev.get("patient_count"),
            "image_count": prev.get("image_count", 0),
            "original_labels": spec.original_labels,
            "harmonized_labels": spec.harmonized_labels,
            "download_size_bytes": prev.get("download_size_bytes", 0),
            "download_status": prev.get("download_status", "discovered_not_downloaded"),
            "annotation_quality": spec.annotation_quality,
            "known_limitations": spec.known_limitations,
            "commercial_use_restrictions": spec.commercial_use_restrictions,
            "patient_grouping_available": spec.patient_grouping_available,
            "last_verified_utc": prev.get("last_verified_utc"),
        }

    def update_entry(self, dataset_id: str, **updates: Any) -> dict[str, Any]:
        records = self.load()
        if dataset_id not in records:
            records = self.sync_from_catalog()
        if dataset_id not in records:
            raise KeyError(f"Dataset {dataset_id} not in registry")
        records[dataset_id].update(updates)
        records[dataset_id]["last_verified_utc"] = datetime.now(timezone.utc).isoformat()
        self.save(records)
        return records[dataset_id]

    def save(self, records: dict[str, dict[str, Any]]) -> None:
        ordered = list(records.values())
        payload = {
            "schema_version": "1.0",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_count": len(ordered),
            "datasets": ordered,
        }
        with open(self.json_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

        with open(self.csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=REGISTRY_FIELDNAMES)
            writer.writeheader()
            for row in ordered:
                flat = dict(row)
                flat["original_labels"] = "; ".join(row.get("original_labels") or [])
                flat["harmonized_labels"] = "; ".join(row.get("harmonized_labels") or [])
                writer.writerow({k: flat.get(k) for k in REGISTRY_FIELDNAMES})
