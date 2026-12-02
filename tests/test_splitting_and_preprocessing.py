"""Tests for preprocessing, stain normalization, patient-level splitting, and leakage prevention."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.features.morphology import estimate_pathology_features
from src.preprocessing.splitter import (
    LeakageDetectedError,
    create_cohort_splits,
    verify_no_group_leakage,
)
from src.preprocessing.transforms import (
    MacenkoNormalizer,
    ReinhardNormalizer,
    build_modality_transforms,
    extract_tissue_patches,
    letterbox_rgb,
)


def test_letterbox_and_stain_normalization() -> None:
    rng = np.random.default_rng(7)
    arr = rng.integers(30, 220, size=(120, 240, 3), dtype=np.uint8)
    padded = letterbox_rgb(arr, size=224)
    assert padded.size == (224, 224)

    reinhard = ReinhardNormalizer().transform(arr)
    assert reinhard.shape == arr.shape and reinhard.dtype == np.uint8

    macenko = MacenkoNormalizer().transform(arr)
    assert macenko.shape == arr.shape and macenko.dtype == np.uint8

    pipe_cyto = build_modality_transforms("cytology", is_train=False)
    pipe_histo = build_modality_transforms("histopathology", is_train=True)
    assert tuple(pipe_cyto(padded).shape) == (3, 224, 224)
    assert tuple(pipe_histo(padded).shape) == (3, 224, 224)


def test_patch_extraction_and_morphology() -> None:
    arr = np.full((512, 512, 3), 140, dtype=np.uint8)
    arr[100:140, 100:140] = 40  # synthetic dark nucleus-like region
    patches = extract_tissue_patches(arr, patch_size=224, stride=224, min_tissue_fraction=0.1)
    assert len(patches) >= 1
    feats = estimate_pathology_features(arr[:224, :224])
    assert "disclaimer" in feats
    assert feats["estimated_nuclei_count"] >= 1


def test_patient_level_splitting_and_leakage_detection(tmp_path: Path) -> None:
    rows = []
    for p in range(12):
        cls = "benign" if p % 2 == 0 else "malignant"
        for k in range(3):
            rows.append(
                {
                    "dataset_id": "ds_a",
                    "image_path": str(tmp_path / f"p{p}_{k}.png"),
                    "rel_path": f"p{p}_{k}.png",
                    "organ": "breast",
                    "modality": "cytology",
                    "research_class": cls,
                    "group_id": f"patient_{p}",
                    "leakage_risk": "low",
                }
            )
    # External independent dataset
    for p in range(4):
        cls = "benign" if p % 2 == 0 else "malignant"
        rows.append(
            {
                "dataset_id": "ds_ext",
                "image_path": str(tmp_path / f"ext_{p}.png"),
                "rel_path": f"ext_{p}.png",
                "organ": "breast",
                "modality": "cytology",
                "research_class": cls,
                "group_id": f"ext_patient_{p}",
                "leakage_risk": "low",
            }
        )

    df = pd.DataFrame(rows)
    res = create_cohort_splits(df, splits_dir=tmp_path / "splits")
    assert "breast_cytology" in res["cohorts"]
    split_df = pd.read_csv(tmp_path / "splits" / "breast_cytology_splits.csv")
    assert set(split_df["split"].unique()) == {"train", "val", "internal_test", "external_test"}
    assert verify_no_group_leakage(split_df)["leakage_free"] is True

    # Deliberately introduce group leakage and assert failure
    leaked = split_df.copy()
    leaked.loc[0, "split"] = "val"
    leaked.loc[1, "split"] = "train"
    leaked.loc[0, "group_id"] = "shared_patient"
    leaked.loc[1, "group_id"] = "shared_patient"
    with pytest.raises(LeakageDetectedError):
        verify_no_group_leakage(leaked)
