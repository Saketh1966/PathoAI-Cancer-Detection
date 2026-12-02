"""Pydantic schemas for FastAPI endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    prototype_notice: str
    hardware: dict[str, Any]
    available_models_count: int


class PredictionResponse(BaseModel):
    history_id: int | None = None
    status: str
    cohort: str | None = None
    organ: str
    modality: str
    architecture: str | None = None
    predicted_research_class: str | None = None
    calibrated_confidence: float | None = None
    class_probabilities: dict[str, float] = Field(default_factory=dict)
    uncertainty: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    quality_assessment: dict[str, Any] = Field(default_factory=dict)
    pathology_features_estimated: dict[str, Any] = Field(default_factory=dict)
    explainability: dict[str, Any] = Field(default_factory=dict)
    reason: str | None = None
    disclaimer: str
