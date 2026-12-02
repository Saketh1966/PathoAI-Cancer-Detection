"""SQLite persistence for anonymized pathology prediction history (no PII)."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from src.config import PROJECT_ROOT, get_config


def _get_db_url() -> str:
    default_path = (PROJECT_ROOT / "data" / "pathoai.db").as_posix()
    return os.getenv("PATHOAI_DB_URL", get_config().get("backend", {}).get("db_url", f"sqlite:///{default_path}"))


class Base(DeclarativeBase):
    pass


class PredictionRecord(Base):
    __tablename__ = "prediction_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    sample_label: Mapped[str] = mapped_column(String(128))
    organ: Mapped[str] = mapped_column(String(64))
    modality: Mapped[str] = mapped_column(String(64))
    architecture: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(32))
    predicted_class: Mapped[str] = mapped_column(String(64))
    calibrated_confidence: Mapped[float] = mapped_column(Float)
    normalized_entropy: Mapped[float] = mapped_column(Float)
    ood_detected: Mapped[bool] = mapped_column(Boolean, default=False)
    quality_valid: Mapped[bool] = mapped_column(Boolean, default=True)
    warnings_json: Mapped[str] = mapped_column(Text, default="[]")
    features_json: Mapped[str] = mapped_column(Text, default="{}")


def get_engine():
    url = _get_db_url()
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    if url.startswith("sqlite:///./"):
        rel = url.replace("sqlite:///./", "")
        abs_path = (PROJECT_ROOT / rel).resolve()
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        url = f"sqlite:///{abs_path.as_posix()}"
    return create_engine(url, connect_args=connect_args)


engine = get_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


def init_db() -> None:
    Base.metadata.create_all(bind=engine)


def save_prediction_history(payload: dict[str, Any], filename: str) -> int:
    init_db()
    safe_name = os.path.basename(filename)[:64]
    unc = payload.get("uncertainty", {})
    qual = payload.get("quality_assessment", {})
    row = PredictionRecord(
        sample_label=safe_name,
        organ=str(payload.get("organ", "unknown")),
        modality=str(payload.get("modality", "unknown")),
        architecture=str(payload.get("architecture", "none")),
        status=str(payload.get("status", "unknown")),
        predicted_class=str(payload.get("predicted_research_class", "rejected")),
        calibrated_confidence=float(payload.get("calibrated_confidence", 0.0)),
        normalized_entropy=float(unc.get("normalized_entropy", 1.0)),
        ood_detected=bool(unc.get("ood_detected", False)),
        quality_valid=bool(qual.get("valid", False)),
        warnings_json=json.dumps(payload.get("warnings", [])),
        features_json=json.dumps(payload.get("pathology_features_estimated", {})),
    )
    with SessionLocal() as db:
        db.add(row)
        db.commit()
        db.refresh(row)
        return row.id


def list_prediction_history(limit: int = 50) -> list[dict[str, Any]]:
    init_db()
    with SessionLocal() as db:
        rows = db.query(PredictionRecord).order_by(PredictionRecord.id.desc()).limit(limit).all()
        return [
            {
                "id": r.id,
                "created_utc": r.created_utc.isoformat() if r.created_utc else None,
                "sample_label": r.sample_label,
                "organ": r.organ,
                "modality": r.modality,
                "architecture": r.architecture,
                "status": r.status,
                "predicted_class": r.predicted_class,
                "calibrated_confidence": r.calibrated_confidence,
                "normalized_entropy": r.normalized_entropy,
                "ood_detected": r.ood_detected,
                "quality_valid": r.quality_valid,
                "warnings": json.loads(r.warnings_json or "[]"),
            }
            for r in rows
        ]
