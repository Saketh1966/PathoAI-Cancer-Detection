"""Explainable AI: Grad-CAM, Grad-CAM++, Integrated Gradients, Saliency, SHAP, and Uncertainty/OOD."""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from captum.attr import IntegratedGradients, Saliency
from PIL import Image

from src.config import PROJECT_ROOT
from src.models.architectures import create_model, get_target_cam_layer
from src.preprocessing.transforms import build_modality_transforms, letterbox_rgb

EXPLAINABILITY_DISCLAIMER = (
    "Attention heatmaps highlight model-salient regions only. They do NOT establish a cancer "
    "diagnosis or prove medically valid reasoning."
)


class _CamHook:
    def __init__(self, target_layer: nn.Module) -> None:
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._fwd = target_layer.register_forward_hook(self._save_act)

    def _save_act(self, _module: nn.Module, _inp: Any, out: torch.Tensor) -> None:
        self.activations = out.detach()
        if out.requires_grad:
            out.register_hook(self._save_grad)

    def _save_grad(self, grad: torch.Tensor) -> None:
        self.gradients = grad.detach()

    def close(self) -> None:
        self._fwd.remove()


def _to_spatial_map(tensor: torch.Tensor) -> torch.Tensor:
    """Convert 4D (B,C,H,W) or 3D ViT/Swin (B,N,C) feature maps to 4D (B,C,H,W)."""
    if tensor.ndim == 4:
        return tensor
    if tensor.ndim == 3:
        b, n, c = tensor.shape
        # Drop CLS token if present (e.g., 197 -> 196 = 14x14)
        side = int(np.sqrt(n))
        if side * side != n and int(np.sqrt(n - 1)) ** 2 == (n - 1):
            tensor = tensor[:, 1:, :]
            n = n - 1
            side = int(np.sqrt(n))
        if side * side == n:
            return tensor.transpose(1, 2).reshape(b, c, side, side)
    raise ValueError(f"Unsupported activation shape for CAM: {tuple(tensor.shape)}")


def compute_gradcam(
    model: nn.Module,
    architecture: str,
    input_tensor: torch.Tensor,
    target_class: int,
    plus_plus: bool = False,
) -> np.ndarray:
    """Compute normalized [0, 1] Grad-CAM or Grad-CAM++ heatmap."""
    model.eval()
    target_layer = get_target_cam_layer(model, architecture)
    hook = _CamHook(target_layer)
    try:
        x = input_tensor.clone().detach().requires_grad_(True)
        logits = model(x)
        score = logits[0, target_class]
        model.zero_grad()
        score.backward()

        act = _to_spatial_map(hook.activations)[0]
        grad = _to_spatial_map(hook.gradients)[0]

        if plus_plus:
            grad_sq = grad.pow(2)
            grad_cu = grad.pow(3)
            denom = 2.0 * grad_sq + (act * grad_cu).sum(dim=(1, 2), keepdim=True) + 1e-8
            alpha = grad_sq / denom
            weights = (alpha * F.relu(grad)).sum(dim=(1, 2))
        else:
            weights = grad.mean(dim=(1, 2))

        cam = torch.sum(weights[:, None, None] * act, dim=0)
        cam = F.relu(cam).cpu().numpy()
        cam = cv2.resize(cam, (input_tensor.shape[-1], input_tensor.shape[-2]))
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)
        return cam.astype(np.float32)
    finally:
        hook.close()


def compute_integrated_gradients(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int,
    n_steps: int = 16,
) -> np.ndarray:
    model.eval()
    ig = IntegratedGradients(model)
    attr = ig.attribute(input_tensor, target=target_class, n_steps=n_steps)
    heat = attr.squeeze(0).abs().mean(dim=0).detach().cpu().numpy()
    if heat.max() > heat.min():
        heat = (heat - heat.min()) / (heat.max() - heat.min())
    return heat.astype(np.float32)


def compute_saliency_map(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int,
) -> np.ndarray:
    model.eval()
    sal = Saliency(model)
    attr = sal.attribute(input_tensor.clone().detach().requires_grad_(True), target=target_class)
    heat = attr.squeeze(0).abs().mean(dim=0).detach().cpu().numpy()
    if heat.max() > heat.min():
        heat = (heat - heat.min()) / (heat.max() - heat.min())
    return heat.astype(np.float32)


def overlay_heatmap(rgb_224: np.ndarray, heatmap: np.ndarray, alpha: float = 0.42) -> np.ndarray:
    colored = cv2.applyColorMap(np.uint8(255 * np.clip(heatmap, 0, 1)), cv2.COLORMAP_JET)
    colored_rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(rgb_224, 1.0 - alpha, colored_rgb, alpha, 0)
    return blended


def render_explanation_panel_base64(
    original_rgb: np.ndarray,
    gradcam_map: np.ndarray,
    gradcam_pp_map: np.ndarray,
    ig_map: np.ndarray,
) -> tuple[str, str]:
    """Return (side_by_side_panel_b64, gradcam_overlay_b64)."""
    overlay_gc = overlay_heatmap(original_rgb, gradcam_map)
    overlay_gcpp = overlay_heatmap(original_rgb, gradcam_pp_map)

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), dpi=120)
    titles = ["Original (224x224)", "Grad-CAM", "Grad-CAM++", "Integrated Gradients"]
    imgs = [original_rgb, overlay_gc, overlay_gcpp, overlay_heatmap(original_rgb, ig_map)]
    for ax, title, im in zip(axes, titles, imgs):
        ax.imshow(im)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle(EXPLAINABILITY_DISCLAIMER, fontsize=8, y=0.02)
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    panel_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    pil_ov = Image.fromarray(overlay_gc)
    ov_buf = io.BytesIO()
    pil_ov.save(ov_buf, format="PNG")
    ov_b64 = base64.b64encode(ov_buf.getvalue()).decode("ascii")
    return panel_b64, ov_b64


def generate_explanations_for_cohort(cohort: str, max_samples: int = 4) -> list[dict[str, Any]]:
    ckpt_dir = PROJECT_ROOT / "checkpoints" / cohort
    ckpts = sorted(ckpt_dir.glob("*_best.pt"))
    if not ckpts:
        return []
    # Prefer resnet50 or efficientnet_b0 or baseline_cnn
    ckpt_path = ckpts[0]
    for candidate in ckpts:
        if "resnet50" in candidate.name or "efficientnet" in candidate.name:
            ckpt_path = candidate
            break

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = payload["architecture"]
    classes = payload["classes"]
    modality = payload["modality"]
    model = create_model(arch, num_classes=len(classes), pretrained=False)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    splits_csv = PROJECT_ROOT / "data" / "splits" / f"{cohort}_splits.csv"
    import pandas as pd

    df = pd.read_csv(splits_csv)
    test_df = df[df["split"].isin(["internal_test", "external_test", "val"])].head(max_samples)
    transform = build_modality_transforms(modality=modality, is_train=False)

    out_dir = PROJECT_ROOT / "reports" / "explainability" / cohort
    out_dir.mkdir(parents=True, exist_ok=True)
    generated = []

    for idx, row in test_df.iterrows():
        with Image.open(row["image_path"]) as img:
            rgb = img.convert("RGB")
        x = transform(rgb).unsqueeze(0)
        with torch.no_grad():
            logits = model(x)
            pred_idx = int(logits.argmax(dim=1).item())

        gc = compute_gradcam(model, arch, x, pred_idx, plus_plus=False)
        gcpp = compute_gradcam(model, arch, x, pred_idx, plus_plus=True)
        ig = compute_integrated_gradients(model, x, pred_idx, n_steps=12)
        orig_224 = np.asarray(letterbox_rgb(rgb, size=224))
        panel_b64, _ = render_explanation_panel_base64(orig_224, gc, gcpp, ig)

        out_png = out_dir / f"sample_{idx}_{arch}.png"
        with open(out_png, "wb") as fh:
            fh.write(base64.b64decode(panel_b64))
        generated.append(
            {
                "image_path": row["rel_path"],
                "true_class": row["research_class"],
                "predicted_class": classes[pred_idx],
                "architecture": arch,
                "panel_path": str(out_png),
            }
        )
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate XAI panels for trained cohorts")
    parser.add_argument("--cohort", type=str, default=None)
    parser.add_argument("--max-samples", type=int, default=4)
    args = parser.parse_args()

    ckpt_root = PROJECT_ROOT / "checkpoints"
    all_gen = []
    for cdir in sorted(ckpt_root.iterdir()):
        if not cdir.is_dir():
            continue
        if args.cohort and cdir.name != args.cohort:
            continue
        all_gen.extend(generate_explanations_for_cohort(cdir.name, max_samples=args.max_samples))
    print(json.dumps({"generated_panels": len(all_gen), "items": all_gen}, indent=2))


if __name__ == "__main__":
    main()
