"""FastAPI application for PathoAI computational pathology research platform."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse

from backend.database import init_db, list_prediction_history, save_prediction_history
from backend.schemas import HealthResponse
from datasets.registry.registry import DatasetRegistry
from src.config import PROJECT_ROOT, detect_hardware, get_config
from src.inference.predictor import SUPPORTED_MODALITIES, PathologyPredictor


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="PathoAI-Cancer-Detection API",
    version="0.1.0",
    description=(
        "Experimental computational pathology research API for multi-organ cytology and "
        "histopathology analysis, explainable AI, and dataset provenance tracking."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor = PathologyPredictor()


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        prototype_notice="Experimental medical AI research prototype only; not for clinical diagnosis.",
        hardware=detect_hardware(),
        available_models_count=len(predictor.list_available_models()),
    )


@app.get("/datasets")
def get_datasets() -> dict[str, Any]:
    reg = DatasetRegistry()
    records = reg.load()
    return {"dataset_count": len(records), "datasets": list(records.values())}


@app.get("/models")
def get_models() -> dict[str, Any]:
    available = predictor.list_available_models()
    comp_csv = PROJECT_ROOT / "reports" / "model_comparison.csv"
    comparison = pd.read_csv(comp_csv).to_dict(orient="records") if comp_csv.exists() else []
    return {"available_checkpoints": available, "evaluation_comparison": comparison}


@app.get("/training-status")
def get_training_status() -> dict[str, Any]:
    train_json = PROJECT_ROOT / "reports" / "training_summary.json"
    eval_json = PROJECT_ROOT / "reports" / "evaluation_results.json"
    split_json = PROJECT_ROOT / "data" / "splits" / "split_summary.json"
    return {
        "training_runs": json.loads(train_json.read_text(encoding="utf-8")) if train_json.exists() else [],
        "evaluation_runs": json.loads(eval_json.read_text(encoding="utf-8")) if eval_json.exists() else [],
        "splits": json.loads(split_json.read_text(encoding="utf-8")) if split_json.exists() else {},
    }


@app.get("/history")
def get_history(limit: int = 50) -> dict[str, Any]:
    return {"items": list_prediction_history(limit=limit)}


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    organ: str = Form(...),
    modality: str = Form(...),
    architecture: str | None = Form(None),
    include_xai: bool = Form(True),
) -> dict[str, Any]:
    organ = organ.strip().lower()
    modality = modality.strip().lower()

    if modality not in SUPPORTED_MODALITIES:
        payload = {
            "status": "rejected",
            "organ": organ,
            "modality": modality,
            "reason": f"Unsupported modality '{modality}'. Only {sorted(SUPPORTED_MODALITIES)} are supported.",
            "disclaimer": "Experimental research prototype only; unsupported modalities are rejected.",
        }
        save_prediction_history(payload, file.filename or "upload")
        raise HTTPException(status_code=422, detail=payload)

    max_bytes = int(get_config().get("backend", {}).get("max_upload_mb", 25)) * 1024 * 1024
    content = await file.read()
    if len(content) > max_bytes:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds max allowed size.")

    suffix = Path(file.filename or "image.png").suffix or ".png"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        try:
            result = predictor.predict_image(
                tmp_path,
                organ=organ,
                modality=modality,
                architecture=architecture or None,
                include_xai=include_xai,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

        hist_id = save_prediction_history(result, file.filename or "upload")
        result["history_id"] = hist_id
        return result
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/export-report", response_class=PlainTextResponse)
def export_report(payload: dict[str, Any]) -> str:
    lines = [
        "# PathoAI Experimental Pathology Research Report",
        "",
        "> **DISCLAIMER:** Experimental research prototype only. Not an autonomous cancer diagnosis system. Requires qualified pathologist verification.",
        "",
        f"- **Organ / Modality:** {payload.get('organ')} / {payload.get('modality')}",
        f"- **Model Architecture:** {payload.get('architecture')}",
        f"- **Status:** {payload.get('status')}",
        f"- **Predicted Research Class:** {payload.get('predicted_research_class')}",
        f"- **Calibrated Confidence:** {payload.get('calibrated_confidence')}",
        f"- **Warnings:** {', '.join(payload.get('warnings', [])) or 'None'}",
        "",
        "## Class Probabilities",
    ]
    for k, v in (payload.get("class_probabilities") or {}).items():
        lines.append(f"- `{k}`: {v:.4f}")
    lines.append("")
    lines.append("## Estimated Computational Morphometry (Research Proxies Only)")
    for k, v in (payload.get("pathology_features_estimated") or {}).items():
        if k != "disclaimer":
            lines.append(f"- `{k}`: {v}")
    return "\n".join(lines)
