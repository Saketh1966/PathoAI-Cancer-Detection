"""Tests for dataset downloading, archive safety, label mapping, cleaning, and deduplication."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from datasets.adapters.harmonizer import map_label
from datasets.downloaders.base import (
    StorageBudgetExceededError,
    UnsafeArchiveError,
    check_storage_budget,
    compute_file_hash,
    safe_extract_archive,
    verify_checksum,
)
from datasets.validators.cleaner import (
    deduplicate_manifest,
    inspect_image_quality,
    validate_and_clean_manifest,
)


def _make_tissue_image(path: Path, size: tuple[int, int] = (128, 128), seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    arr = rng.integers(60, 210, size=(size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(arr).save(path)
    return path


def test_checksum_and_budget(tmp_path: Path) -> None:
    f = tmp_path / "sample.bin"
    f.write_bytes(b"pathoai-test-payload")
    sha = compute_file_hash(f, "sha256")
    assert verify_checksum(f, f"sha256:{sha}")
    assert not verify_checksum(f, "sha256:" + "0" * 64)

    with pytest.raises(StorageBudgetExceededError):
        check_storage_budget(estimated_bytes=20 * (1024**3), allow_over_budget=False)


def test_safe_extract_blocks_zip_slip(tmp_path: Path) -> None:
    zpath = tmp_path / "evil.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("../../outside.txt", "evil")
    with pytest.raises(UnsafeArchiveError):
        safe_extract_archive(zpath, tmp_path / "out")


def test_label_mapping_preserves_yokohama_never_escalates_atypical() -> None:
    assert map_label("yokohama_fnac", "C1") == ("insufficient", "C1_Insufficient_Inadequate")
    assert map_label("yokohama_fnac", "C2") == ("benign", "C2_Benign")
    assert map_label("yokohama_fnac", "C3") == ("atypical", "C3_Atypical")
    assert map_label("yokohama_fnac", "C4") == ("suspicious", "C4_Suspicious_for_Malignancy")
    assert map_label("yokohama_fnac", "C5") == ("malignant", "C5_Malignant")
    # Never map atypical/suspicious to malignant
    assert map_label("sipakmed", "im_Koilocytotic")[0] == "atypical"
    assert map_label("sipakmed", "im_Dyskeratotic")[0] == "suspicious"


def test_image_validation_and_quarantine(tmp_path: Path) -> None:
    good = _make_tissue_image(tmp_path / "good.png", size=(128, 128), seed=1)
    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"not-an-image")
    blank = tmp_path / "blank.png"
    Image.new("RGB", (128, 128), (255, 255, 255)).save(blank)

    assert inspect_image_quality(good)["valid"] is True
    assert inspect_image_quality(corrupt)["corrupted"] is True
    assert inspect_image_quality(blank)["valid"] is False

    df = pd.DataFrame(
        [
            {"dataset_id": "ds1", "image_path": str(good), "research_class": "benign", "modality": "cytology"},
            {"dataset_id": "ds1", "image_path": str(corrupt), "research_class": "malignant", "modality": "cytology"},
            {"dataset_id": "ds1", "image_path": str(blank), "research_class": "benign", "modality": "cytology"},
        ]
    )
    clean_df, report = validate_and_clean_manifest(df, quarantine_root=tmp_path / "quarantine", quarantine_on_failure=True)
    assert len(clean_df) == 1
    assert report["quarantined_count"] == 2
    assert (tmp_path / "quarantine" / "ds1" / "corrupt.png").exists()


def test_exact_and_cross_dataset_deduplication(tmp_path: Path) -> None:
    img1 = _make_tissue_image(tmp_path / "a.png", seed=10)
    img2 = tmp_path / "b.png"
    img2.write_bytes(img1.read_bytes())  # exact duplicate across datasets
    img3 = _make_tissue_image(tmp_path / "c.png", seed=99)

    df = pd.DataFrame(
        [
            {"dataset_id": "ds1", "image_path": str(img1), "research_class": "benign", "modality": "cytology"},
            {"dataset_id": "ds2", "image_path": str(img2), "research_class": "benign", "modality": "cytology"},
            {"dataset_id": "ds2", "image_path": str(img3), "research_class": "malignant", "modality": "cytology"},
        ]
    )
    clean_df, _ = validate_and_clean_manifest(df, quarantine_root=tmp_path / "q", quarantine_on_failure=False)
    dedup_df, summary = deduplicate_manifest(clean_df, quarantine_root=tmp_path / "q", quarantine_duplicates=True)
    assert len(dedup_df) == 2
    assert summary["exact_duplicates"] == 1
    assert summary["cross_dataset_duplicates"] == 1
