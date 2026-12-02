"""Central configuration, environment loading, logging, and hardware detection."""

from __future__ import annotations

import ctypes
import logging
import os
import platform
import shutil
from pathlib import Path
from typing import Any

import torch
import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
LABELS_PATH = PROJECT_ROOT / "configs" / "labels.yaml"

load_dotenv(PROJECT_ROOT / ".env")


def load_yaml(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def get_config() -> dict[str, Any]:
    return load_yaml(CONFIG_PATH)


def get_label_taxonomy() -> dict[str, Any]:
    return load_yaml(LABELS_PATH)


def get_logger(name: str, log_file: Path | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    level_name = os.getenv("PATHOAI_LOG_LEVEL", "INFO").upper()
    logger.setLevel(getattr(logging, level_name, logging.INFO))
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)

    target_log = log_file or (PROJECT_ROOT / "logs" / "pathoai.log")
    target_log.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(target_log, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def _get_ram_gb() -> tuple[float, float]:
    if platform.system() == "Windows":
        class MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_uint32),
                ("dwMemoryLoad", ctypes.c_uint32),
                ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64),
            ]

        status = MemoryStatusEx(dwLength=ctypes.sizeof(MemoryStatusEx))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return round(status.ullTotalPhys / (1024**3), 2), round(
                status.ullAvailPhys / (1024**3), 2
            )
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        total = pages * page_size / (1024**3)
        return round(total, 2), round(total * 0.5, 2)
    except Exception:
        return 8.0, 4.0


def detect_hardware() -> dict[str, Any]:
    """Inspect CPU, RAM, disk, and PyTorch CUDA availability."""
    ram_total_gb, ram_avail_gb = _get_ram_gb()
    disk = shutil.disk_usage(PROJECT_ROOT)
    cuda_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else None
    gpu_vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if cuda_available
        else 0.0
    )

    if cuda_available and gpu_vram_gb >= 6.0:
        recommended_batch_size = 16
        use_amp = True
    elif cuda_available:
        recommended_batch_size = 8
        use_amp = True
    else:
        recommended_batch_size = 8 if ram_avail_gb >= 3.0 else 4
        use_amp = False

    return {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_cores": os.cpu_count() or 1,
        "ram_total_gb": ram_total_gb,
        "ram_available_gb": ram_avail_gb,
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "cuda_available": cuda_available,
        "torch_version": torch.__version__,
        "device": "cuda" if cuda_available else "cpu",
        "gpu_name": gpu_name,
        "gpu_vram_gb": gpu_vram_gb,
        "recommended_batch_size": recommended_batch_size,
        "recommended_amp": use_amp,
    }
