"""Calibrated pathology inference with quality gating, OOD detection, uncertainty, and XAI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from datasets.validators.cleaner import inspect_image_quality
from src.config import PROJECT_ROOT, get_config
from src.explainability.explainer import (
    EXPLAINABILITY_DISCLAIMER,
    compute_gradcam,
    compute_integrated_gradients,
    render_explanation_panel_base64,
)
from src.features.morphology import estimate_pathology_features
from src.models.architectures import create_model
from src.preprocessing.transforms import build_modality_transforms, letterbox_rgb

SUPPORTED_MODALITIES = {"cytology", "histopathology"}


class PathologyPredictor:
    """Loads best cohort checkpoints and performs guarded research-grade inference."""

    def __init__(self, checkpoints_root: Path | None = None) -> None:
        self.checkpoints_root = checkpoints_root or (PROJECT_ROOT / "checkpoints")
        self._cache: dict[tuple[str, str], dict[str, Any]] = {}

    def list_available_models(self) -> list[dict[str, Any]]:
        models = []
        if not self.checkpoints_root.exists():
            return models
        for cohort_dir in sorted(self.checkpoints_root.iterdir()):
            if not cohort_dir.is_dir():
                continue
            for ckpt in sorted(cohort_dir.glob("*_best.pt")):
                payload = torch.load(ckpt, map_location="cpu", weights_only=False)
                models.append(
                    {
                        "cohort": payload["cohort"],
                        "organ": payload["organ"],
                        "modality": payload["modality"],
                        "architecture": payload["architecture"],
                        "classes": payload["classes"],
                        "val_macro_f1": payload.get("best_val_macro_f1"),
                        "val_balanced_acc": payload.get("best_val_balanced_acc"),
                        "checkpoint_path": str(ckpt),
                    }
                )
        return models

    def _load_model(self, cohort: str, architecture: str | None = None) -> dict[str, Any]:
        cohort_dir = self.checkpoints_root / cohort
        if not cohort_dir.exists():
            raise FileNotFoundError(f"No trained models found for cohort '{cohort}'.")

        if architecture:
            ckpt_path = cohort_dir / f"{architecture}_best.pt"
        else:
            candidates = sorted(cohort_dir.glob("*_best.pt"))
            if not candidates:
                raise FileNotFoundError(f"No checkpoints inside {cohort_dir}")
            # Pick highest validation macro F1
            best_ckpt, best_f1 = candidates[0], -1.0
            for c in candidates:
                meta = torch.load(c, map_location="cpu", weights_only=False)
                if float(meta.get("best_val_macro_f1", 0.0)) >= best_f1:
                    best_f1 = float(meta.get("best_val_macro_f1", 0.0))
                    best_ckpt = c
            ckpt_path = best_ckpt

        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        cache_key = (cohort, ckpt_path.name)
        if cache_key not in self._cache:
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model = create_model(payload["architecture"], num_classes=len(payload["classes"]), pretrained=False)
            model.load_state_dict(payload["model_state_dict"])
            model.eval()
            self._cache[cache_key] = {"model": model, "meta": payload}
        return self._cache[cache_key]

    def predict_image(
        self,
        image_path: Path,
        organ: str,
        modality: str,
        architecture: str | None = None,
        include_xai: bool = True,
    ) -> dict[str, Any]:
        cfg = get_config()
        if modality not in SUPPORTED_MODALITIES:
            return {
                "status": "rejected",
                "reason": f"Unsupported imaging modality '{modality}'. Supported: {sorted(SUPPORTED_MODALITIES)}.",
                "disclaimer": "Experimental research prototype only; requires qualified pathologist verification.",
            }

        quality = inspect_image_quality(image_path, cfg.get("cleaning", {}))
        if not quality["valid"]:
            return {
                "status": "rejected",
                "reason": f"Image failed quality control: {', '.join(quality['issues'])}",
                "quality_assessment": quality,
                "disclaimer": "Experimental research prototype only; low-quality inputs are rejected rather than forced.",
            }

        cohort = f"{organ}_{modality}"
        loaded = self._load_model(cohort, architecture=architecture)
        model = loaded["model"]
        meta = loaded["meta"]
        classes: list[str] = meta["classes"]
        temperature = float(meta.get("temperature", 1.0))
        ood_threshold = float(meta.get("ood_energy_p95", 0.0))

        with Image.open(image_path) as img:
            rgb = img.convert("RGB")
        orig_224 = np.asarray(letterbox_rgb(rgb, size=224))
        morph_features = estimate_pathology_features(orig_224)

        transform = build_modality_transforms(modality=modality, is_train=False)
        x = transform(rgb).unsqueeze(0)

        with torch.no_grad():
            raw_logits = model(x)
            scaled_logits = raw_logits / max(0.1, temperature)
            probs = torch.softmax(scaled_logits, dim=1).squeeze(0).numpy()
            energy = float((-torch.logsumexp(raw_logits, dim=1)).item())

        pred_idx = int(np.argmax(probs))
        pred_class = classes[pred_idx]
        confidence = float(probs[pred_idx])

        # Normalized Shannon entropy in [0, 1]
        entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-8, 1.0))) / max(np.log(len(classes)), 1e-8))
        ent_thresh = float(cfg.get("evaluation", {}).get("entropy_uncertainty_threshold", 0.65))
        is_ood = bool(ood_threshold != 0.0 and energy > (ood_threshold + 1.5))
        high_uncertainty = bool(entropy > ent_thresh or confidence < 0.55)

        warnings: list[str] = list(quality.get("issues", []))
        if is_ood:
            warnings.append("Out-of-distribution input detected (high energy score); prediction unreliable.")
        if high_uncertainty:
            warnings.append(f"High predictive uncertainty (entropy={entropy:.3f}); pathologist review essential.")

        xai_payload: dict[str, Any] = {"disclaimer": EXPLAINABILITY_DISCLAIMER}
        if include_xai:
            gc = compute_gradcam(model, meta["architecture"], x, pred_idx, plus_plus=False)
            gcpp = compute_gradcam(model, meta["architecture"], x, pred_idx, plus_plus=True)
            ig = compute_integrated_gradients(model, x, pred_idx, n_steps=10)
            panel_b64, overlay_b64 = render_explanation_panel_base64(orig_224, gc, gcpp, ig)
            xai_payload["panel_png_base64"] = panel_b64
            xai_payload["gradcam_overlay_png_base64"] = overlay_b64

        return {
            "status": "rejected_ood" if is_ood else "completed",
            "cohort": cohort,
            "organ": organ,
            "modality": modality,
            "architecture": meta["architecture"],
            "predicted_research_class": pred_class,
            "calibrated_confidence": round(confidence, 4),
            "class_probabilities": {c: round(float(p), 4) for c, p in zip(classes, probs)},
            "uncertainty": {
                "normalized_entropy": round(entropy, 4),
                "high_uncertainty": high_uncertainty,
                "energy_score": round(energy, 4),
                "ood_detected": is_ood,
            },
            "warnings": warnings,
            "quality_assessment": quality,
            "pathology_features_estimated": morph_features,
            "explainability": xai_payload,
            "disclaimer": (
                "Experimental computational pathology research prototype only. Not an autonomous cancer "
                "diagnosis system. Requires qualified pathologist verification and clinical correlation."
            ),
        }
