"""Unified CLI for dataset discovery, acquisition, validation, deduplication, preprocessing, and splitting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from datasets.adapters.harmonizer import build_all_manifests
from datasets.downloaders.huggingface import download_hf_representative_subset
from datasets.downloaders.kaggle_gdc import download_kaggle_dataset, fetch_gdc_slide_manifest
from datasets.downloaders.zenodo import download_zenodo_dataset, fetch_zenodo_record
from datasets.registry.catalog import get_catalog, get_dataset_spec
from datasets.registry.registry import DatasetRegistry
from datasets.validators.cleaner import deduplicate_manifest, validate_and_clean_manifest
from src.config import PROJECT_ROOT, get_logger
from src.preprocessing.splitter import create_cohort_splits
from src.preprocessing.transforms import preprocess_image_tensor

logger = get_logger("datasets.cli")

RAW_ROOT = PROJECT_ROOT / "data" / "raw"
MANIFESTS_DIR = PROJECT_ROOT / "data" / "manifests"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"


def cmd_discover(verify_live: bool = False) -> dict[str, Any]:
    registry = DatasetRegistry()
    records = registry.sync_from_catalog()
    if verify_live:
        for spec in get_catalog():
            if spec.provider == "zenodo":
                try:
                    rec = fetch_zenodo_record(spec.source_id, timeout=15)
                    total_bytes = sum(f.get("size", 0) for f in rec.get("files", []))
                    registry.update_entry(
                        spec.dataset_id,
                        download_size_bytes=total_bytes,
                        doi=rec.get("doi") or spec.doi,
                    )
                except Exception as exc:
                    logger.warning("Live Zenodo check failed for %s: %s", spec.dataset_id, exc)
        records = registry.load()

    summary = [
        {
            "dataset_id": r["dataset_id"],
            "organ": r["organ"],
            "modality": r["modality"],
            "provider": r["provider"],
            "license": r["license"],
            "status": r["download_status"],
        }
        for r in records.values()
    ]
    print(json.dumps({"discovered_datasets": len(summary), "datasets": summary}, indent=2))
    return {"discovered_datasets": len(summary), "datasets": summary}


def cmd_download(
    priority: str | None = None,
    dataset_id: str | None = None,
    allow_over_budget: bool = False,
    dry_run: bool = False,
    max_per_class: int = 40,
    include_large_patches: bool = False,
) -> list[dict[str, Any]]:
    registry = DatasetRegistry()
    registry.sync_from_catalog()

    targets = []
    for spec in get_catalog():
        if dataset_id and spec.dataset_id != dataset_id:
            continue
        if priority and spec.priority_group != priority:
            continue
        if not dataset_id and not priority and spec.requires_explicit_approval and not allow_over_budget:
            continue
        targets.append(spec)

    results = []
    for spec in targets:
        try:
            if spec.provider == "zenodo":
                files = list(spec.target_files)
                if spec.dataset_id == "zenodo_20763900_breast_fnac" and include_large_patches:
                    files = ["metadata.zip", "wsi-manifest.zip", "geojson.zip", "patches.zip"]
                res = download_zenodo_dataset(
                    spec,
                    RAW_ROOT,
                    target_files=files or None,
                    allow_over_budget=allow_over_budget,
                    dry_run=dry_run,
                )
            elif spec.provider == "huggingface":
                if spec.requires_explicit_approval and not allow_over_budget:
                    res = {"dataset_id": spec.dataset_id, "status": "skipped_requires_explicit_approval"}
                else:
                    res = download_hf_representative_subset(
                        spec,
                        RAW_ROOT,
                        max_files_per_class=max_per_class,
                        dry_run=dry_run,
                    )
            elif spec.provider == "kaggle":
                res = download_kaggle_dataset(
                    spec, RAW_ROOT, allow_over_budget=allow_over_budget, dry_run=dry_run
                )
            elif spec.provider == "gdc":
                res = fetch_gdc_slide_manifest(spec.source_id, RAW_ROOT, dry_run=dry_run)
            else:
                res = {
                    "dataset_id": spec.dataset_id,
                    "status": "manual_portal_registration_required",
                    "url": spec.source_url,
                }

            if not dry_run and "skipped" not in str(res.get("status", "")) and "manual" not in str(res.get("status", "")):
                status_label = "downloaded_metadata_only" if (
                    spec.dataset_id == "zenodo_20763900_breast_fnac" and not include_large_patches
                ) else "downloaded"
                registry.update_entry(
                    spec.dataset_id,
                    download_status=status_label,
                    download_size_bytes=res.get("total_bytes", 0),
                )
            results.append(res)
        except Exception as exc:
            logger.error("Download failed for %s: %s", spec.dataset_id, exc)
            registry.update_entry(spec.dataset_id, download_status=f"error:{type(exc).__name__}")
            results.append({"dataset_id": spec.dataset_id, "status": "error", "error": str(exc)})

    print(json.dumps(results, indent=2, default=str))
    return results


def cmd_validate() -> dict[str, Any]:
    master = build_all_manifests(RAW_ROOT, MANIFESTS_DIR)
    clean_df, report = validate_and_clean_manifest(master, quarantine_on_failure=True)
    clean_df.to_csv(MANIFESTS_DIR / "clean_manifest.csv", index=False)

    # Update registry with verified actual counts
    registry = DatasetRegistry()
    registry.sync_from_catalog()
    if not clean_df.empty:
        for ds_id, grp in clean_df.groupby("dataset_id"):
            patient_cnt = grp["patient_id"].replace("", pd.NA).dropna().nunique()
            registry.update_entry(
                str(ds_id),
                image_count=int(len(grp)),
                patient_count=int(patient_cnt) if patient_cnt > 0 else None,
                download_status="validated",
            )

    print(json.dumps(report, indent=2))
    return report


def cmd_deduplicate() -> dict[str, Any]:
    clean_path = MANIFESTS_DIR / "clean_manifest.csv"
    df = pd.read_csv(clean_path) if clean_path.exists() else build_all_manifests(RAW_ROOT, MANIFESTS_DIR)
    dedup_df, summary = deduplicate_manifest(df, quarantine_duplicates=True)
    dedup_df.to_csv(MANIFESTS_DIR / "deduplicated_manifest.csv", index=False)
    print(json.dumps(summary, indent=2))
    return summary


def cmd_preprocess(dry_run: bool = False) -> dict[str, Any]:
    src_path = MANIFESTS_DIR / "deduplicated_manifest.csv"
    if not src_path.exists():
        src_path = MANIFESTS_DIR / "clean_manifest.csv"
    if not src_path.exists():
        raise FileNotFoundError("No clean or deduplicated manifest found. Run validate first.")
    df = pd.read_csv(src_path)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    if dry_run:
        res = {"status": "dry_run", "images_to_verify_preprocess": len(df)}
        print(json.dumps(res, indent=2))
        return res

    # Verify tensor preprocessing shape/finite values across manifest and save metadata index
    verified = 0
    for row in df.to_dict(orient="records"):
        tensor = preprocess_image_tensor(Path(row["image_path"]), modality=row["modality"], is_train=False)
        if tuple(tensor.shape) == (3, 224, 224):
            verified += 1
    df.to_csv(PROCESSED_DIR / "preprocessed_index.csv", index=False)
    res = {"status": "completed", "preprocessed_verified": verified, "index_path": str(PROCESSED_DIR / "preprocessed_index.csv")}
    print(json.dumps(res, indent=2))
    return res


def cmd_split() -> dict[str, Any]:
    src_path = MANIFESTS_DIR / "deduplicated_manifest.csv"
    if not src_path.exists():
        src_path = MANIFESTS_DIR / "clean_manifest.csv"
    df = pd.read_csv(src_path)
    summary = create_cohort_splits(df, SPLITS_DIR)
    print(json.dumps(summary, indent=2))
    return summary


def cmd_setup(priority: str = "breast-fnac", dry_run: bool = False) -> None:
    cmd_discover(verify_live=False)
    cmd_download(priority=priority, dry_run=dry_run)
    if not dry_run:
        cmd_validate()
        cmd_deduplicate()
        cmd_preprocess()
        cmd_split()


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m datasets", description="PathoAI Dataset Acquisition & Validation CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_disc = sub.add_parser("discover", help="Discover and sync dataset catalog & registry")
    p_disc.add_argument("--verify-live", action="store_true", help="Query live Zenodo APIs for size/DOI verification")

    p_dl = sub.add_parser("download", help="Download datasets by priority or dataset-id")
    p_dl.add_argument("--priority", type=str, default=None)
    p_dl.add_argument("--dataset-id", type=str, default=None)
    p_dl.add_argument("--allow-over-budget", action="store_true")
    p_dl.add_argument("--dry-run", action="store_true")
    p_dl.add_argument("--max-per-class", type=int, default=40)
    p_dl.add_argument("--include-large-patches", action="store_true")

    sub.add_parser("validate", help="Build manifests, validate image quality, and quarantine invalid files")
    sub.add_parser("deduplicate", help="Run exact SHA-256 and perceptual hash deduplication")

    p_prep = sub.add_parser("preprocess", help="Verify modality-specific preprocessing pipelines")
    p_prep.add_argument("--dry-run", action="store_true")

    sub.add_parser("split", help="Generate leakage-aware, group-stratified cohort splits")

    p_setup = sub.add_parser("setup", help="Run full dataset pipeline end-to-end")
    p_setup.add_argument("--priority", type=str, default="breast-fnac")
    p_setup.add_argument("--dry-run", action="store_true")

    args = parser.parse_args()
    if args.command == "discover":
        cmd_discover(verify_live=args.verify_live)
    elif args.command == "download":
        cmd_download(
            priority=args.priority,
            dataset_id=args.dataset_id,
            allow_over_budget=args.allow_over_budget,
            dry_run=args.dry_run,
            max_per_class=args.max_per_class,
            include_large_patches=args.include_large_patches,
        )
    elif args.command == "validate":
        cmd_validate()
    elif args.command == "deduplicate":
        cmd_deduplicate()
    elif args.command == "preprocess":
        cmd_preprocess(dry_run=args.dry_run)
    elif args.command == "split":
        cmd_split()
    elif args.command == "setup":
        cmd_setup(priority=args.priority, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
