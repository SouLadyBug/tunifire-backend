"""Reads the clustering outputs of the post-fire recovery team (events_selected.csv, clusters_all.csv,
firms_selected_points.csv). No clustering is recomputed here: the CSVs are the source of truth."""
import datetime as dt
from functools import lru_cache

import pandas as pd

from fire_engine.config import p


class EventNotFound(KeyError):
    pass


def _clean(v):
    """pandas/numpy scalar -> JSON-safe python value (NaN -> None)."""
    if v is None or (isinstance(v, float) and v != v):
        return None
    return v.item() if hasattr(v, "item") else v


@lru_cache(maxsize=8)
def _selected(path):
    df = pd.read_csv(path)
    df["rank"] = df["rank"].astype(int)
    df["event_id"] = df["event_id"].astype(int)
    return df.sort_values("rank").reset_index(drop=True)


@lru_cache(maxsize=8)
def _csv(path):
    return pd.read_csv(path)


def _row_to_event(r):
    start = dt.date.fromisoformat(r["start_date"])
    return {
        "name": r["event_name"],
        "rank": int(r["rank"]),
        "cluster_id": int(r["event_id"]),
        "start_date": r["start_date"],
        "end_date": r["end_date"],
        "fire_year": start.year,
        "duration_days": int(r["duration_days"]),
        "n_hotspots": int(r["n_pts"]),
        "total_frp_mw": round(float(r["total_frp"]), 2),
        "max_frp_mw": round(float(r["max_frp"]), 2),
        "significance_score": round(float(r["sig_score"]), 4),
        "center": {"lon": float(r["center_lon"]), "lat": float(r["center_lat"])},
        "bbox": [float(r["min_lon"]), float(r["min_lat"]), float(r["max_lon"]), float(r["max_lat"])],
    }


def list_events(cfg):
    df = _selected(str(p(cfg, cfg["events"]["selected_csv"])))
    return [_row_to_event(r) for _, r in df.iterrows()]


def resolve_event(cfg, key):
    """Accept the full name ('Event01_20170729'), the short form ('Event01', 'event01') or the rank ('1')."""
    k = str(key).strip().lower()
    for e in list_events(cfg):
        name = e["name"].lower()
        if k in (name, name.split("_")[0], str(e["rank"])):
            return e["name"]
    raise EventNotFound(key)


def get_event(cfg, key):
    name = resolve_event(cfg, key)
    return next(e for e in list_events(cfg) if e["name"] == name)


def _point_feature(lon, lat, props):
    return {"type": "Feature", "geometry": {"type": "Point", "coordinates": [float(lon), float(lat)]},
            "properties": {k: _clean(v) for k, v in props.items()}}


def event_points_geojson(cfg, key):
    """FIRMS detections that ST-DBSCAN assigned to this event."""
    name = resolve_event(cfg, key)
    df = _csv(str(p(cfg, cfg["events"]["points_csv"])))
    df = df[df["event_name"] == name]
    keep = ["acq_date", "acq_time", "satellite", "confidence", "frp", "daynight", "bright_ti4"]
    feats = [_point_feature(r["longitude"], r["latitude"], {k: r[k] for k in keep if k in r}) for _, r in df.iterrows()]
    return {"type": "FeatureCollection", "name": name, "features": feats}


def clusters_geojson(cfg, status=None):
    """Every ST-DBSCAN cluster as a point at its centre. `status`: 'selected' or None (all)."""
    df = _csv(str(p(cfg, cfg["events"]["clusters_csv"])))
    if status:
        df = df[df["status"] == status]
    cols = ["event_id", "event_name", "status", "rank", "n_pts", "start_date", "end_date",
            "duration_days", "total_frp", "max_frp", "sig_score"]
    feats = [_point_feature(r["center_lon"], r["center_lat"], {c: r[c] for c in cols}) for _, r in df.iterrows()]
    return {"type": "FeatureCollection", "features": feats}
