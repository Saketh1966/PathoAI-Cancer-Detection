"""Tests for model inference, explainability, FastAPI endpoints, unsupported rejection, and frontend."""

from __future__ import annotations

import io
import py_compile
from pathlib import Path

import numpy as np
import torch
from fastapi.testclient import TestClient
from PIL import Image

from backend.app import app
from src.config import PROJECT_ROOT
from src.explainability.explainer import compute_gradcam, compute_integrated_gradients
from src.models.architectures import AttentionMIL, create_model


def _png_bytes(color_mode: str = "tissue") -> bytes:
    if color_mode == "blank":
        img = Image.new("RGB", (224, 224), (255, 255, 255))
    else:
        rng = np.random.default_rng(123)
        arr = rng.integers(50, 210, size=(224, 224, 3), dtype=np.uint8)
        img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_model_architectures_and_xai() -> None:
    model = create_model("baseline_cnn", num_classes=2, pretrained=False)
    x = torch.randn(1, 3, 224, 224)
    out = model(x)
    assert out.shape == (1, 2)

    gc = compute_gradcam(model, "baseline_cnn", x, target_class=1, plus_plus=False)
    gcpp = compute_gradcam(model, "baseline_cnn", x, target_class=1, plus_plus=True)
    ig = compute_integrated_gradients(model, x, target_class=1, n_steps=4)
    assert gc.shape == (224, 224)
    assert gcpp.shape == (224, 224)
    assert ig.shape == (224, 224)

    mil = AttentionMIL(model, feature_dim=256, num_classes=2)
    bag = torch.randn(5, 3, 224, 224)
    logits, weights = mil(bag)
    assert logits.shape == (1, 2)
    assert abs(float(weights.detach().sum()) - 1.0) < 1e-4


def test_api_endpoints_and_unsupported_rejection(tmp_path: Path, monkeypatch) -> None:
    # Create a temporary baseline checkpoint for isolated API inference testing
    ckpt_dir = tmp_path / "checkpoints" / "breast_cytology"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model = create_model("baseline_cnn", num_classes=2, pretrained=False)
    torch.save(
        {
            "architecture": "baseline_cnn",
            "cohort": "breast_cytology",
            "organ": "breast",
            "modality": "cytology",
            "classes": ["benign", "malignant"],
            "class_to_idx": {"benign": 0, "malignant": 1},
            "model_state_dict": model.state_dict(),
            "best_val_macro_f1": 0.75,
            "best_val_balanced_acc": 0.75,
            "ood_energy_p95": 5.0,
            "temperature": 1.0,
        },
        ckpt_dir / "baseline_cnn_best.pt",
    )

    from backend import app as backend_app
    from src.inference.predictor import PathologyPredictor

    monkeypatch.setattr(backend_app, "predictor", PathologyPredictor(checkpoints_root=ckpt_dir.parent))
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["available_models_count"] == 1

    r_ds = client.get("/datasets")
    assert r_ds.status_code == 200
    assert r_ds.json()["dataset_count"] >= 10

    # Unsupported modality must be rejected with 422
    r_bad_mod = client.post(
        "/predict",
        files={"file": ("scan.png", _png_bytes("tissue"), "image/png")},
        data={"organ": "breast", "modality": "radiology", "include_xai": "false"},
    )
    assert r_bad_mod.status_code == 422

    # Blank / low-tissue image must be rejected cleanly
    r_blank = client.post(
        "/predict",
        files={"file": ("blank.png", _png_bytes("blank"), "image/png")},
        data={"organ": "breast", "modality": "cytology", "include_xai": "false"},
    )
    assert r_blank.status_code == 200
    assert r_blank.json()["status"] == "rejected"

    # Valid tissue image succeeds with calibrated prediction + XAI
    r_ok = client.post(
        "/predict",
        files={"file": ("smear.png", _png_bytes("tissue"), "image/png")},
        data={"organ": "breast", "modality": "cytology", "include_xai": "true"},
    )
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["predicted_research_class"] in {"benign", "malignant"}
    assert "panel_png_base64" in body["explainability"]

    r_rep = client.post("/export-report", json=body)
    assert r_rep.status_code == 200
    assert "PathoAI Experimental Pathology Research Report" in r_rep.text


def test_frontend_compiles_cleanly() -> None:
    py_compile.compile(str(PROJECT_ROOT / "frontend" / "app.py"), doraise=True)
