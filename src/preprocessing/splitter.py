"""Leakage-aware, group-stratified data splitting by organ and imaging modality."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from src.config import PROJECT_ROOT, get_config, get_logger

logger = get_logger("preprocessing.splitter")


class LeakageDetectedError(RuntimeError):
    """Raised when the same group/patient appears across multiple splits."""


def verify_no_group_leakage(split_df: pd.DataFrame) -> dict[str, Any]:
    """Assert zero group_id overlap across train, val, internal_test, and external_test."""
    splits = {}
    for split_name, grp in split_df.groupby("split"):
        splits[split_name] = set(grp["group_id"].astype(str))

    overlaps = []
    names = sorted(splits.keys())
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            inter = splits[a].intersection(splits[b])
            if inter:
                overlaps.append({"pair": f"{a}<->{b}", "shared_groups": len(inter)})

    if overlaps:
        raise LeakageDetectedError(f"Group leakage detected across splits: {overlaps}")

    return {"leakage_free": True, "split_group_counts": {k: len(v) for k, v in splits.items()}}


def _assign_group_splits(
    df: pd.DataFrame,
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> pd.Series:
    """Assign train / val / internal_test preserving group isolation and class stratification."""
    n = len(df)
    if n < 6:
        raise ValueError(f"Insufficient samples ({n}) to split into train/val/internal_test.")

    y = df["research_class"].astype(str).to_numpy()
    groups = df["group_id"].astype(str).to_numpy()
    unique_groups = len(set(groups))
    min_class_count = int(pd.Series(y).value_counts().min())

    # Use StratifiedGroupKFold when enough groups and per-class samples exist
    n_splits = min(5, unique_groups, max(2, min_class_count))
    if unique_groups >= 3 and n_splits >= 3:
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        folds = list(sgkf.split(np.zeros(n), y, groups))
        assigned = np.array(["train"] * n, dtype=object)
        # Last fold -> internal_test, second-to-last -> val
        val_idx = folds[-2][1]
        test_idx = folds[-1][1]
        assigned[val_idx] = "val"
        assigned[test_idx] = "internal_test"
        return pd.Series(assigned, index=df.index)

    # Fallback: group-level random assignment without splitting groups across partitions
    rng = np.random.default_rng(seed)
    group_list = sorted(set(groups))
    rng.shuffle(group_list)
    n_g = len(group_list)
    n_train = max(1, int(round(n_g * train_ratio)))
    n_val = max(1, int(round(n_g * val_ratio)))
    if n_train + n_val >= n_g:
        n_train = max(1, n_g - 2)
        n_val = 1

    train_groups = set(group_list[:n_train])
    val_groups = set(group_list[n_train : n_train + n_val])

    def _pick(g: str) -> str:
        if g in train_groups:
            return "train"
        if g in val_groups:
            return "val"
        return "internal_test"

    return df["group_id"].astype(str).map(_pick)


def create_cohort_splits(
    manifest_df: pd.DataFrame,
    splits_dir: Path | None = None,
    external_dataset_ids: dict[tuple[str, str], str] | None = None,
) -> dict[str, Any]:
    """Split manifest independently per (organ, modality) cohort, preserving external test sets."""
    cfg = get_config().get("splitting", {})
    seed = int(cfg.get("random_seed", 42))
    train_ratio = float(cfg.get("train_ratio", 0.70))
    val_ratio = float(cfg.get("val_ratio", 0.15))
    splits_dir = splits_dir or (PROJECT_ROOT / "data" / "splits")
    splits_dir.mkdir(parents=True, exist_ok=True)

    if manifest_df.empty:
        return {"cohorts": {}, "warning": "Empty manifest; no splits generated."}

    cohort_summaries: dict[str, Any] = {}
    external_dataset_ids = external_dataset_ids or {}

    for (organ, modality), cohort_df in manifest_df.groupby(["organ", "modality"]):
        if modality == "unsupported_modality":
            continue
        cohort_key = f"{organ}_{modality}"
        cohort_df = cohort_df.copy().reset_index(drop=True)

        # Keep an independent dataset as external_test if multiple datasets cover same (organ, modality)
        ds_counts = cohort_df["dataset_id"].value_counts()
        ext_ds = external_dataset_ids.get((organ, modality))
        if ext_ds is None and len(ds_counts) > 1:
            # Hold out the smaller distinct dataset that still covers >=2 classes as external_test
            for candidate in ds_counts.index[::-1]:
                if cohort_df[cohort_df["dataset_id"] == candidate]["research_class"].nunique() >= 2:
                    ext_ds = str(candidate)
                    break

        if ext_ds and ext_ds in set(cohort_df["dataset_id"]):
            ext_mask = cohort_df["dataset_id"] == ext_ds
            int_df = cohort_df[~ext_mask].copy()
            ext_df = cohort_df[ext_mask].copy()
            ext_df["split"] = "external_test"
        else:
            int_df = cohort_df
            ext_df = pd.DataFrame()

        if len(int_df) >= 6:
            int_df["split"] = _assign_group_splits(int_df, seed=seed, train_ratio=train_ratio, val_ratio=val_ratio)
        else:
            int_df["split"] = "train"

        combined = pd.concat([int_df, ext_df], ignore_index=True)
        leakage_check = verify_no_group_leakage(combined)

        out_csv = splits_dir / f"{cohort_key}_splits.csv"
        combined.to_csv(out_csv, index=False)

        risk_counts = combined["leakage_risk"].value_counts().to_dict()
        cohort_summaries[cohort_key] = {
            "organ": organ,
            "modality": modality,
            "total_images": len(combined),
            "split_counts": combined["split"].value_counts().to_dict(),
            "class_by_split": combined.groupby(["split", "research_class"]).size().unstack(fill_value=0).to_dict(),
            "external_dataset": ext_ds,
            "leakage_check": leakage_check,
            "leakage_risk_counts": risk_counts,
            "split_file": str(out_csv),
        }

    with open(splits_dir / "split_summary.json", "w", encoding="utf-8") as fh:
        json.dump(cohort_summaries, fh, indent=2)
    return {"cohorts": cohort_summaries}
