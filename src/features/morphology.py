"""Automated computational morphometry feature estimation (research-only proxies)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops


def estimate_pathology_features(rgb: np.ndarray) -> dict[str, Any]:
    """Estimate cellular/nuclear morphological proxies from a microscopy image.

    Note: Automatically estimated features are heuristic research indicators and
    do NOT constitute expert-verified histopathological or cytological findings.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    tissue_mask = (gray < 235) & (gray > 8)
    tissue_area = max(1, int(tissue_mask.sum()))

    # Nuclei appear darker in H&E / PAP / MGG stains; isolate dark chromatin structures
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, dark_mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    nuclei_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    nuclei_mask = nuclei_mask & (tissue_mask.astype(np.uint8) * 255)

    contours, _ = cv2.findContours(nuclei_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    areas: list[float] = []
    circularities: list[float] = []
    centroids: list[tuple[float, float]] = []

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < 12.0 or area > (rgb.shape[0] * rgb.shape[1] * 0.25):
            continue
        perim = float(cv2.arcLength(cnt, True))
        circ = (4.0 * np.pi * area / (perim**2)) if perim > 1e-5 else 0.0
        areas.append(area)
        circularities.append(min(1.0, max(0.0, circ)))
        m = cv2.moments(cnt)
        if m["m00"] > 0:
            centroids.append((m["m10"] / m["m00"], m["m01"] / m["m00"]))

    mean_area = float(np.mean(areas)) if areas else 0.0
    std_area = float(np.std(areas)) if areas else 0.0
    pleomorphism_cv = float(std_area / mean_area) if mean_area > 1e-5 else 0.0
    mean_circ = float(np.mean(circularities)) if circularities else 0.0
    irregularity = float(1.0 - mean_circ) if circularities else 0.0

    nc_ratio_proxy = float(min(1.0, sum(areas) / tissue_area))

    # Nearest-neighbor clustering proxy
    nn_dist = 0.0
    if len(centroids) >= 2:
        pts = np.array(centroids, dtype=np.float32)
        dists = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
        np.fill_diagonal(dists, np.inf)
        nn_dist = float(np.mean(np.min(dists, axis=1)))

    # Chromatin texture proxy using quantized GLCM on grayscale
    quant = (gray // 16).astype(np.uint8)
    glcm = graycomatrix(quant, distances=[1, 2], angles=[0, np.pi / 2], levels=16, symmetric=True, normed=True)
    chromatin_contrast = float(graycoprops(glcm, "contrast").mean())
    chromatin_homogeneity = float(graycoprops(glcm, "homogeneity").mean())

    return {
        "disclaimer": "Automatically estimated computational image proxies; not expert-verified pathology findings.",
        "estimated_nuclei_count": len(areas),
        "mean_nuclear_area_px": round(mean_area, 2),
        "nuclear_size_pleomorphism_cv": round(pleomorphism_cv, 4),
        "mean_nuclear_circularity": round(mean_circ, 4),
        "nuclear_irregularity_proxy": round(irregularity, 4),
        "nc_area_ratio_proxy": round(nc_ratio_proxy, 4),
        "mean_nearest_neighbor_dist_px": round(nn_dist, 2),
        "chromatin_texture_contrast": round(chromatin_contrast, 4),
        "chromatin_texture_homogeneity": round(chromatin_homogeneity, 4),
        "tissue_foreground_fraction": round(tissue_area / float(gray.size), 4),
    }
