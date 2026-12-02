"""PathoAI Digital Pathology Research Dashboard (Streamlit)."""

from __future__ import annotations

import base64
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import streamlit as st

from backend.database import list_prediction_history, save_prediction_history
from datasets.registry.registry import DatasetRegistry
from src.config import PROJECT_ROOT, detect_hardware
from src.inference.predictor import PathologyPredictor

st.set_page_config(
    page_title="PathoAI — Computational Pathology Research Platform",
    page_icon="🔬",
    layout="wide",
)

API_URL = os.getenv("PATHOAI_API_URL", "http://127.0.0.1:8000")

st.error(
    "**MEDICAL RESEARCH DISCLAIMER:** PathoAI is an experimental computational pathology research "
    "and clinical decision-support prototype only. It is NOT an autonomous cancer diagnosis system, "
    "has NOT received clinical regulatory approval, and MUST NOT be used to guide patient treatment. "
    "All findings require qualified pathologist verification."
)

st.title("🔬 PathoAI — Explainable Digital Pathology Research Platform")


def _api_reachable() -> bool:
    try:
        r = requests.get(f"{API_URL}/health", timeout=1.5)
        return r.ok
    except Exception:
        return False


use_api = st.sidebar.toggle("Connect via FastAPI Backend", value=_api_reachable())
st.sidebar.caption(f"Backend target: `{API_URL}`")

hw = detect_hardware()
st.sidebar.markdown("### Hardware Environment")
st.sidebar.json(
    {
        "device": hw["device"],
        "gpu": hw["gpu_name"] or "CPU fallback",
        "ram_gb": f"{hw['ram_available_gb']} / {hw['ram_total_gb']} GB",
        "cpu_cores": hw["cpu_cores"],
    }
)

predictor = PathologyPredictor()
available_models = predictor.list_available_models()

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "🔍 Microscopy Inference & XAI",
        "📊 Model Comparison",
        "🗂️ Dataset Registry & Splits",
        "⚙️ Training Telemetry",
        "🧾 Prediction History",
    ]
)

with tab1:
    st.subheader("Microscopic Image Analysis & Explainable AI")
    col_left, col_right = st.columns([1, 1.4])

    with col_left:
        organ = st.selectbox("Organ", ["breast", "lung", "colon", "cervix", "prostate", "other"])
        modality = st.selectbox("Imaging Modality", ["cytology", "histopathology", "radiology (unsupported)", "dermoscopy (unsupported)"])
        clean_modality = modality.split(" ")[0]

        cohort_key = f"{organ}_{clean_modality}"
        cohort_archs = [m["architecture"] for m in available_models if m["cohort"] == cohort_key]
        arch_choice = st.selectbox("Model Architecture", ["auto (best val F1)"] + cohort_archs)
        include_xai = st.checkbox("Generate Grad-CAM / Grad-CAM++ / Integrated Gradients", value=True)
        uploaded = st.file_uploader("Upload Microscopy Image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
        run_btn = st.button("Run Pathology Analysis", type="primary", disabled=uploaded is None)

    if run_btn and uploaded is not None:
        arch_arg = None if arch_choice.startswith("auto") else arch_choice
        if use_api:
            files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type or "image/png")}
            data = {
                "organ": organ,
                "modality": clean_modality,
                "architecture": arch_arg or "",
                "include_xai": str(include_xai).lower(),
            }
            resp = requests.post(f"{API_URL}/predict", files=files, data=data, timeout=60)
            result = resp.json() if resp.ok else resp.json().get("detail", {"status": "rejected", "reason": resp.text})
        else:
            suffix = Path(uploaded.name).suffix or ".png"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(uploaded.getvalue())
                tmp_path = Path(tmp.name)
            try:
                try:
                    result = predictor.predict_image(
                        tmp_path,
                        organ=organ,
                        modality=clean_modality,
                        architecture=arch_arg,
                        include_xai=include_xai,
                    )
                except FileNotFoundError as exc:
                    result = {"status": "error", "reason": str(exc), "organ": organ, "modality": clean_modality}
                save_prediction_history(result, uploaded.name)
            finally:
                tmp_path.unlink(missing_ok=True)

        with col_right:
            status = result.get("status")
            if status in {"rejected", "rejected_ood", "error"}:
                st.error(f"**Analysis Guarded / Rejected ({status}):** {result.get('reason') or ', '.join(result.get('warnings', []))}")
            else:
                st.success(
                    f"**Predicted Research Class:** `{result.get('predicted_research_class')}` "
                    f"(Calibrated Score: **{result.get('calibrated_confidence', 0.0):.2%}**, "
                    f"Model: `{result.get('architecture')}`)"
                )

            if result.get("warnings"):
                st.warning("Warnings: " + " | ".join(result["warnings"]))

            probs = result.get("class_probabilities") or {}
            if probs:
                st.markdown("**Calibrated Class Probabilities**")
                st.bar_chart(pd.Series(probs))

            unc = result.get("uncertainty") or {}
            qual = result.get("quality_assessment") or {}
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Normalized Entropy", f"{unc.get('normalized_entropy', 0.0):.3f}")
            m2.metric("Energy OOD Score", f"{unc.get('energy_score', 0.0):.2f}")
            m3.metric("Blur Score", f"{qual.get('blur_score', 0.0):.1f}")
            m4.metric("Tissue Fraction", f"{qual.get('tissue_fraction', 0.0):.2%}")

            xai = result.get("explainability") or {}
            if xai.get("panel_png_base64"):
                st.markdown("**Explainable AI Heatmaps** — *" + xai.get("disclaimer", "") + "*")
                st.image(base64.b64decode(xai["panel_png_base64"]), use_container_width=True)

            morph = result.get("pathology_features_estimated") or {}
            if morph:
                with st.expander("Automatically Estimated Morphometry Proxies (Unverified)"):
                    st.json(morph)

            md_report = "\n".join(
                [
                    "# PathoAI Research Report",
                    f"- Organ/Modality: {organ}/{clean_modality}",
                    f"- Status: {status}",
                    f"- Predicted Class: {result.get('predicted_research_class')}",
                    f"- Confidence: {result.get('calibrated_confidence')}",
                    f"- Probabilities: {json.dumps(probs)}",
                    "- Disclaimer: Experimental research prototype only; pathologist verification required.",
                ]
            )
            st.download_button("Export Research Report (.md)", data=md_report, file_name="pathoai_report.md", mime="text/markdown")

with tab2:
    st.subheader("Model Comparison & Calibration Metrics")
    comp_csv = PROJECT_ROOT / "reports" / "model_comparison.csv"
    if comp_csv.exists():
        cdf = pd.read_csv(comp_csv)
        st.dataframe(cdf, use_container_width=True)
        if not cdf.empty and "macro_f1" in cdf.columns:
            st.bar_chart(cdf.set_index("architecture")[["accuracy", "balanced_accuracy", "macro_f1"]])
    else:
        st.info("No evaluation comparison CSV generated yet. Run `python -m src.evaluation.evaluate`.")

    eval_json = PROJECT_ROOT / "reports" / "evaluation_results.json"
    if eval_json.exists():
        with st.expander("Detailed Evaluation JSON (Confusion Matrices & Confidence Intervals)"):
            st.json(json.loads(eval_json.read_text(encoding="utf-8")))

with tab3:
    st.subheader("Centralized Dataset Provenance Registry")
    reg = DatasetRegistry()
    reg.load()
    if reg.csv_path.exists():
        rdf = pd.read_csv(reg.csv_path)
        st.dataframe(rdf, use_container_width=True)
    split_json = PROJECT_ROOT / "data" / "splits" / "split_summary.json"
    if split_json.exists():
        st.markdown("### Leakage-Aware Cohort Splits")
        st.json(json.loads(split_json.read_text(encoding="utf-8")))

with tab4:
    st.subheader("Training Runs & Progress")
    train_json = PROJECT_ROOT / "reports" / "training_summary.json"
    if train_json.exists():
        runs = json.loads(train_json.read_text(encoding="utf-8"))
        for run in runs:
            with st.expander(f"{run['cohort']} — {run['architecture']} (best score: {run['best_val_score']})"):
                hdf = pd.DataFrame(run.get("history", []))
                if not hdf.empty:
                    st.line_chart(hdf.set_index("epoch")[["train_loss", "val_loss", "val_macro_f1"]])
                    st.dataframe(hdf, use_container_width=True)
    else:
        st.info("No training summary available yet.")

with tab5:
    st.subheader("Anonymized Prediction History")
    hist = list_prediction_history(limit=100)
    if hist:
        st.dataframe(pd.DataFrame(hist), use_container_width=True)
    else:
        st.info("No predictions recorded yet.")
