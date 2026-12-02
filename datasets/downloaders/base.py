"""Base downloader utilities: retries, resume, checksums, budget checks, and safe extraction."""

from __future__ import annotations

import hashlib
import shutil
import tarfile
import time
import zipfile
from pathlib import Path
from typing import Any

import requests
from tqdm import tqdm

from src.config import PROJECT_ROOT, get_config, get_logger

logger = get_logger("datasets.downloader")


class StorageBudgetExceededError(RuntimeError):
    """Raised when a download exceeds the configured storage budget without approval."""


class UnsafeArchiveError(RuntimeError):
    """Raised when an archive attempts path traversal (Zip Slip)."""


def compute_file_hash(path: Path, algorithm: str = "sha256") -> str:
    h = hashlib.new(algorithm)
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checksum(path: Path, expected: str) -> bool:
    """Verify checksum in either '<algo>:<hex>' or raw sha256/md5 hex format."""
    if not expected:
        return True
    if ":" in expected:
        algo, digest = expected.split(":", 1)
    else:
        algo = "md5" if len(expected) == 32 else "sha256"
        digest = expected
    actual = compute_file_hash(path, algorithm=algo.lower())
    return actual.lower() == digest.lower()


def check_storage_budget(estimated_bytes: int, allow_over_budget: bool = False) -> None:
    cfg = get_config().get("acquisition", {})
    budget_gb = float(cfg.get("storage_budget_gb", 5.0))
    budget_bytes = int(budget_gb * (1024**3))
    free_bytes = shutil.disk_usage(PROJECT_ROOT).free

    if estimated_bytes > free_bytes * 0.9:
        raise StorageBudgetExceededError(
            f"Estimated size ({estimated_bytes / 1e9:.2f} GB) exceeds 90% of free disk ({free_bytes / 1e9:.2f} GB)."
        )
    if estimated_bytes > budget_bytes and not allow_over_budget:
        raise StorageBudgetExceededError(
            f"Estimated size ({estimated_bytes / 1e9:.2f} GB) exceeds configured budget ({budget_gb:.2f} GB). "
            "Pass --allow-over-budget or download a representative subset."
        )


def download_file_resumable(
    url: str,
    dest_path: Path,
    expected_checksum: str | None = None,
    headers: dict[str, str] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Download a file with resume (.part), exponential backoff retries, and checksum check."""
    cfg = get_config().get("acquisition", {})
    max_retries = int(cfg.get("max_retries", 4))
    backoff_base = float(cfg.get("backoff_base_seconds", 2.0))
    timeout_s = int(cfg.get("request_timeout_seconds", 60))
    chunk_size = int(cfg.get("chunk_size_bytes", 262144))

    dest_path.parent.mkdir(parents=True, exist_ok=True)

    # Duplicate download prevention
    if dest_path.exists():
        if expected_checksum and verify_checksum(dest_path, expected_checksum):
            logger.info("Skipping already verified file: %s", dest_path)
            return {"status": "cached_verified", "path": str(dest_path), "bytes": dest_path.stat().st_size}
        if not expected_checksum and dest_path.stat().st_size > 0:
            logger.info("Skipping existing file (no remote checksum): %s", dest_path)
            return {"status": "cached_unverified", "path": str(dest_path), "bytes": dest_path.stat().st_size}

    if dry_run:
        return {"status": "dry_run", "url": url, "dest": str(dest_path)}

    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    req_headers = dict(headers or {})

    for attempt in range(1, max_retries + 1):
        try:
            existing_bytes = part_path.stat().st_size if part_path.exists() else 0
            attempt_headers = dict(req_headers)
            if existing_bytes > 0:
                attempt_headers["Range"] = f"bytes={existing_bytes}-"

            with requests.get(url, headers=attempt_headers, stream=True, timeout=timeout_s) as resp:
                if resp.status_code == 416:
                    # Range unsatisfiable; restart cleanly
                    part_path.unlink(missing_ok=True)
                    existing_bytes = 0
                    continue
                resp.raise_for_status()

                is_resumed = resp.status_code == 206 and existing_bytes > 0
                mode = "ab" if is_resumed else "wb"
                total = int(resp.headers.get("Content-Length", 0))
                if is_resumed and total:
                    total += existing_bytes

                desc = dest_path.name
                with open(part_path, mode) as fh, tqdm(
                    total=total or None,
                    initial=existing_bytes if is_resumed else 0,
                    unit="B",
                    unit_scale=True,
                    desc=desc,
                    leave=False,
                ) as pbar:
                    for chunk in resp.iter_content(chunk_size=chunk_size):
                        if chunk:
                            fh.write(chunk)
                            pbar.update(len(chunk))

            if expected_checksum and not verify_checksum(part_path, expected_checksum):
                part_path.unlink(missing_ok=True)
                raise ValueError(f"Checksum mismatch for {dest_path.name}")

            part_path.replace(dest_path)
            sha256 = compute_file_hash(dest_path, "sha256")
            logger.info("Downloaded & verified %s (sha256=%s)", dest_path.name, sha256[:12])
            return {
                "status": "downloaded",
                "path": str(dest_path),
                "bytes": dest_path.stat().st_size,
                "sha256": sha256,
            }
        except Exception as exc:
            wait = backoff_base ** attempt
            logger.warning("Attempt %d/%d failed for %s: %s (retrying in %.1fs)", attempt, max_retries, url, exc, wait)
            if attempt == max_retries:
                raise
            time.sleep(wait)

    raise RuntimeError(f"Failed to download {url}")


def safe_extract_archive(archive_path: Path, extract_dir: Path) -> list[Path]:
    """Safely extract .zip or .tar* archives, preventing Zip Slip path traversal."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    root_resolved = extract_dir.resolve()
    extracted: list[Path] = []

    if archive_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(archive_path, "r") as zf:
            for member in zf.infolist():
                target = (extract_dir / member.filename).resolve()
                if not str(target).startswith(str(root_resolved)):
                    raise UnsafeArchiveError(f"Blocked unsafe zip entry: {member.filename}")
            zf.extractall(extract_dir)
            for member in zf.infolist():
                if not member.is_dir():
                    extracted.append(extract_dir / member.filename)
    elif archive_path.suffix.lower() in {".tar", ".gz", ".tgz", ".bz2"} or archive_path.name.endswith(".tar.gz"):
        with tarfile.open(archive_path, "r:*") as tf:
            for member in tf.getmembers():
                target = (extract_dir / member.name).resolve()
                if not str(target).startswith(str(root_resolved)):
                    raise UnsafeArchiveError(f"Blocked unsafe tar entry: {member.name}")
            tf.extractall(extract_dir, filter="data")
            for member in tf.getmembers():
                if member.isfile():
                    extracted.append(extract_dir / member.name)
    else:
        raise ValueError(f"Unsupported archive format: {archive_path}")

    return extracted
