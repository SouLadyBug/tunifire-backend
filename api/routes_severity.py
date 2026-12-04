"""Burn-severity routes (RF / XGBoost models)."""
from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from burn_severity import SeverityModels, event_summary, held_out_scores, metadata, samples_geojson
from fire_events import resolve_event


class Predictors(BaseModel):
    """The six Sentinel-2 predictors the models were trained on (differences are pre - post, unscaled)."""
    dBAIS2: float
    dTAI: float
    NDVI_pre: float
    NDMI_pre: float
    dNDVI: float
    dNDMI: float


class PredictRequest(BaseModel):
    samples: list[Predictors] = Field(..., min_length=1, max_length=10000)
    models: list[Literal["RandomForest", "XGBoost"]] = ["RandomForest", "XGBoost"]


def build_router(cfg, models: SeverityModels):
    r = APIRouter(prefix="/severity", tags=["2. burn severity"])

    @r.get("/meta")
    def meta():
        """Predictors, class thresholds, Leave-One-Event-Out metrics and feature importance."""
        return metadata(cfg)

    @r.get("/samples")
    def samples(event: str | None = None, model: Literal["RandomForest", "XGBoost"] = "RandomForest",
                severity_class: str | None = None, limit: int | None = Query(None, ge=1)):
        """Sample pixels (GeoJSON) with observed dNBR/class and the chosen model's prediction."""
        if severity_class and severity_class not in cfg["severity"]["classes"]:
            raise HTTPException(422, f"severity_class must be one of {cfg['severity']['classes']}")
        return samples_geojson(cfg, resolve_event(cfg, event) if event else None, model, severity_class, limit)

    @r.get("/held-out")
    def held_out(event: str | None = None):
        """Leave-One-Event-Out scores; with `event`, the scores of the fold that held that event out."""
        return held_out_scores(cfg, resolve_event(cfg, event) if event else None)

    @r.get("/events/{event}")
    def summary(event: str):
        return event_summary(cfg, resolve_event(cfg, event))

    @r.post("/predict")
    def predict(req: PredictRequest):
        """Predict dNBR and severity class for new samples with the trained models."""
        try:
            preds = models.predict([s.model_dump() for s in req.samples], families=tuple(req.models))
        except ValueError as e:
            raise HTTPException(422, str(e))
        return {"n": len(preds), "predictions": preds}

    return r
