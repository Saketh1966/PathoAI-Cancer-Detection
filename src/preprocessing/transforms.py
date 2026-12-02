"""Modality-specific medical image preprocessing, stain normalization, and patch extraction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from src.config import get_config


def letterbox_rgb(image: Image.Image | np.ndarray, size: int = 224, fill_rgb: tuple[int, int, int] = (245, 245, 245)) -> Image.Image:
    """Resize preserving aspect ratio and pad symmetrically to (size, size)."""
    if isinstance(image, np.ndarray):
        pil = Image.fromarray(image).convert("RGB")
    else:
        pil = image.convert("RGB")

    w, h = pil.size
    if w == size and h == size:
        return pil

    scale = size / max(w, h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = pil.resize((new_w, new_h), Image.Resampling.BILINEAR)

    canvas = Image.new("RGB", (size, size), fill_rgb)
    paste_x = (size - new_w) // 2
    paste_y = (size - new_h) // 2
    canvas.paste(resized, (paste_x, paste_y))
    return canvas


def compute_tissue_mask(rgb: np.ndarray, bg_gray_thresh: int = 235) -> np.ndarray:
    """Return boolean mask of foreground tissue/cellular regions."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return (gray < bg_gray_thresh) & (gray > 10)


class ReinhardNormalizer:
    """Reinhard Lab-space color normalization for H&E histopathology images."""

    # Standard H&E reference statistics in OpenCV Lab space
    TARGET_MEANS = np.array([148.60, 149.42, 118.25], dtype=np.float32)
    TARGET_STDS = np.array([41.56, 13.80, 9.75], dtype=np.float32)

    def fit(self, target_rgb: np.ndarray) -> "ReinhardNormalizer":
        lab = cv2.cvtColor(target_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        self.TARGET_MEANS = lab.mean(axis=(0, 1))
        self.TARGET_STDS = np.maximum(lab.std(axis=(0, 1)), 1e-5)
        return self

    def transform(self, rgb: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        src_means = lab.mean(axis=(0, 1))
        src_stds = np.maximum(lab.std(axis=(0, 1)), 1e-5)
        norm = ((lab - src_means) / src_stds) * self.TARGET_STDS + self.TARGET_MEANS
        norm = np.clip(norm, 0, 255).astype(np.uint8)
        return cv2.cvtColor(norm, cv2.COLOR_LAB2RGB)


class MacenkoNormalizer:
    """Optical-density SVD Macenko stain normalizer for H&E histopathology."""

    HERef = np.array([[0.5626, 0.2159], [0.7201, 0.8012], [0.4062, 0.5581]], dtype=np.float32)
    maxCRef = np.array([1.9705, 1.0308], dtype=np.float32)

    def transform(self, rgb: np.ndarray, Io: float = 240.0, alpha: float = 1.0, beta: float = 0.15) -> np.ndarray:
        h, w, _ = rgb.shape
        img = rgb.reshape((-1, 3)).astype(np.float32)
        od = -np.log((img + 1.0) / Io)
        od_hat = od[~np.any(od < beta, axis=1)]
        if len(od_hat) < 16:
            return rgb

        _, eigvecs = np.linalg.eigh(np.cov(od_hat.T))
        that = od_hat.dot(eigvecs[:, 1:3])
        phi = np.arctan2(that[:, 1], that[:, 0])
        min_phi = np.percentile(phi, alpha)
        max_phi = np.percentile(phi, 100 - alpha)
        v_min = eigvecs[:, 1:3].dot(np.array([np.cos(min_phi), np.sin(min_phi)]))
        v_max = eigvecs[:, 1:3].dot(np.array([np.cos(max_phi), np.sin(max_phi)]))

        if v_min[0] > v_max[0]:
            he = np.array([v_min, v_max]).T
        else:
            he = np.array([v_max, v_min]).T

        y = np.reshape(od, (-1, 3)).T
        c = np.linalg.lstsq(he, y, rcond=None)[0]
        max_c = np.percentile(c, 99, axis=1)
        max_c = np.maximum(max_c, 1e-5)
        c_norm = c / max_c[:, None] * self.maxCRef[:, None]

        inorm = np.multiply(Io, np.exp(-self.HERef.dot(c_norm)))
        inorm = np.clip(inorm, 0, 255).T.reshape(h, w, 3).astype(np.uint8)
        return inorm


def extract_tissue_patches(
    rgb: np.ndarray,
    patch_size: int = 224,
    stride: int = 224,
    min_tissue_fraction: float = 0.20,
    max_patches: int = 32,
) -> list[dict[str, Any]]:
    """Extract foreground tissue patches from large microscopy or WSI region images."""
    h, w, _ = rgb.shape
    if h <= patch_size and w <= patch_size:
        padded = np.asarray(letterbox_rgb(rgb, size=patch_size))
        return [{"patch": padded, "x": 0, "y": 0, "tissue_fraction": float(compute_tissue_mask(padded).mean())}]

    mask = compute_tissue_mask(rgb)
    patches: list[dict[str, Any]] = []
    for y in range(0, max(1, h - patch_size + 1), stride):
        for x in range(0, max(1, w - patch_size + 1), stride):
            patch_mask = mask[y : y + patch_size, x : x + patch_size]
            frac = float(patch_mask.mean())
            if frac >= min_tissue_fraction:
                patches.append(
                    {
                        "patch": rgb[y : y + patch_size, x : x + patch_size],
                        "x": x,
                        "y": y,
                        "tissue_fraction": round(frac, 4),
                    }
                )
    patches.sort(key=lambda p: p["tissue_fraction"], reverse=True)
    return patches[:max_patches]


def build_modality_transforms(
    modality: str,
    is_train: bool = False,
    image_size: int | None = None,
    stain_method: str | None = None,
) -> transforms.Compose:
    """Build deterministic or train-augmented preprocessing pipeline per modality."""
    cfg = get_config().get("preprocessing", {})
    size = image_size or int(cfg.get("image_size", 224))
    mean = cfg.get("imagenet_mean", [0.485, 0.456, 0.406])
    std = cfg.get("imagenet_std", [0.229, 0.224, 0.225])
    pad_rgb = tuple(cfg.get("pad_fill_rgb", [245, 245, 245]))
    stain_cfg = cfg.get("stain_normalization", {})
    chosen_stain = stain_method or stain_cfg.get(modality, "none")

    ops: list[Any] = []

    if modality == "histopathology" and chosen_stain in {"reinhard", "macenko"}:
        normalizer = ReinhardNormalizer() if chosen_stain == "reinhard" else MacenkoNormalizer()

        def _apply_stain(img: Image.Image) -> Image.Image:
            arr = np.asarray(img.convert("RGB"))
            return Image.fromarray(normalizer.transform(arr))

        ops.append(transforms.Lambda(_apply_stain))

    ops.append(transforms.Lambda(lambda im: letterbox_rgb(im, size=size, fill_rgb=pad_rgb)))

    if is_train:
        aug = cfg.get("augmentation", {})
        ops.extend(
            [
                transforms.RandomHorizontalFlip(p=float(aug.get("horizontal_flip_p", 0.5))),
                transforms.RandomVerticalFlip(p=float(aug.get("vertical_flip_p", 0.5))),
                transforms.RandomRotation(degrees=float(aug.get("rotation_degrees", 15)), fill=pad_rgb),
                transforms.ColorJitter(
                    brightness=float(aug.get("brightness_jitter", 0.10)),
                    contrast=float(aug.get("contrast_jitter", 0.10)),
                ),
            ]
        )

    ops.extend([transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])
    return transforms.Compose(ops)


def preprocess_image_tensor(
    image_path: Path | Image.Image,
    modality: str,
    is_train: bool = False,
    image_size: int = 224,
) -> torch.Tensor:
    pipe = build_modality_transforms(modality=modality, is_train=is_train, image_size=image_size)
    if isinstance(image_path, Image.Image):
        img = image_path.convert("RGB")
    else:
        with Image.open(image_path) as raw:
            img = raw.convert("RGB")
    return pipe(img)
