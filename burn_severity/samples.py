"""Serves the burn-severity team's stored outputs: per-pixel predictions (GeoJSON), Leave-One-Event-Out
held-out predictions, metrics and feature importance."""
import json
from functools import lru_cache

import numpy as np
import pandas as pd

from fire_engine.config import p


@lru_cache(maxsize=4)
def _predictions(path):
    gj = json.loads(open(path, encoding="utf-8").read())
    rows = [{**f["properties"], "lon": f["geometry"]["coordinates"][0], "lat": f["geometry"]["coordinates"][1]}
            for f in gj["features"]]
    return pd.DataFrame(rows)


@lru_cache(maxsize=4)
def _held_out(path):
    return pd.read_csv(path)


def predictions_frame(cfg):
    return _predictions(str(p(cfg, cfg["severity"]["predictions_geojson"])))


def samples_geojson(cfg, event=None, model="RandomForest", severity_class=None, limit=None):
    """Sample pixels with observed dNBR/class and the selected model's prediction.
    The predictions are in-sample (fitted on all events); see held_out_scores() for honest accuracy."""
    df = predictions_frame(cfg)
    if event:
        df = df[df["event_name"] == event]
    if severity_class:
        df = df[df["severity_class"] == severity_class]
    if limit:
        df = df.head(int(limit))
    preds = cfg["severity"]["predictors"]
    feats = []
    for r in df.itertuples(index=False):
        d = r._asdict()
        feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [d["lon"], d["lat"]]},
                      "properties": {"event_name": d["event_name"],
                                     "observed_dnbr": round(d["dNBR"], 2), "observed_class": d["severity_class"],
                                     "predicted_dnbr": round(d[f"{model}_pred_dNBR"], 2),
                                     "predicted_class": d[f"{model}_pred_class"],
                                     "predictors": {k: round(d[k], 5) for k in preds}}})
    return {"type": "FeatureCollection", "model": model, "features": feats}


def _scores(obs_dnbr, pred_dnbr, obs_cls, pred_cls):
    err = pred_dnbr - obs_dnbr
    ss_res, ss_tot = float((err ** 2).sum()), float(((obs_dnbr - obs_dnbr.mean()) ** 2).sum())
    return {"n": int(len(obs_dnbr)), "r2": round(1 - ss_res / ss_tot, 4) if ss_tot else None,
            "rmse": round(float(np.sqrt((err ** 2).mean())), 2), "mae": round(float(np.abs(err).mean()), 2),
            "accuracy": round(float((obs_cls == pred_cls).mean()), 4)}


def held_out_scores(cfg, event=None):
    """Leave-One-Event-Out scores (each event predicted by models trained on the other four)."""
    df = _held_out(str(p(cfg, cfg["severity"]["held_out_csv"])))
    if event:
        df = df[df["event_name"] == event]
    return {fam: _scores(df["dNBR"], df[f"{fam}_OOF_pred_dNBR"], df["severity_class"], df[f"{fam}_OOF_pred_class"])
            for fam in ("RandomForest", "XGBoost")}


def event_summary(cfg, event):
    df = predictions_frame(cfg)
    df = df[df["event_name"] == event]
    classes = cfg["severity"]["classes"]
    n = max(len(df), 1)
    count = lambda s: {c: {"n": int((s == c).sum()), "share": round(float((s == c).sum()) / n, 4)} for c in classes}
    return {"event": event, "n_samples": int(len(df)),
            "observed": {"dnbr_mean": round(float(df["dNBR"].mean()), 1),
                         "dnbr_median": round(float(df["dNBR"].median()), 1), "classes": count(df["severity_class"])},
            "predicted": {fam: {"dnbr_mean": round(float(df[f"{fam}_pred_dNBR"].mean()), 1),
                                "classes": count(df[f"{fam}_pred_class"])} for fam in ("RandomForest", "XGBoost")},
            "held_out_scores": held_out_scores(cfg, event)}


def metadata(cfg):
    sc = cfg["severity"]
    metrics = json.loads(p(cfg, sc["metrics_json"]).read_text(encoding="utf-8"))
    fi = pd.read_csv(p(cfg, sc["feature_importance_csv"]))
    importance = {m: dict(zip(g["feature"], g["importance"].round(4))) for m, g in fi.groupby("model")}
    return {"predictors": sc["predictors"], "classes": sc["classes"], "dnbr_breaks": sc["dnbr_breaks"],
            "models": ["RandomForest", "XGBoost"], "metrics": metrics, "feature_importance": importance}
