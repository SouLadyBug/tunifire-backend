"""FIRMS hotspots -> per-date fire events (the 'calendar')."""
import geopandas as gpd
import pandas as pd

from .config import p
from .static import load_vectors

_VIIRS = {"l": 20, "n": 60, "h": 90, "low": 20, "nominal": 60, "high": 90}


def load_hotspots(cfg, admin=None):
    """Read a FIRMS CSV, keep confident detections inside the governorate. Columns used:
    latitude, longitude, acq_date, confidence (MODIS number or VIIRS l/n/h)."""
    path = p(cfg, cfg["firms_csv"])
    df = pd.read_csv(path)
    conf = df["confidence"].map(lambda v: _VIIRS.get(str(v).lower(), None) if not str(v).isdigit() else int(v))
    df = df[conf.fillna(0) >= cfg["firms_min_confidence"]].copy()
    df["date"] = pd.to_datetime(df["acq_date"]).dt.date
    g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["longitude"], df["latitude"]), crs="EPSG:4326")
    admin = admin if admin is not None else load_vectors(cfg)[0]
    g = g[g.within(admin.to_crs("EPSG:4326").union_all())]
    g = g.rename(columns={"longitude": "lon", "latitude": "lat"})
    return pd.DataFrame(g[["date", "lon", "lat"]])


def fire_dates(hot, season_start, season_end):
    """Dates with >=1 hotspot that fall inside the weather season window (MM-DD strings)."""
    lo, hi = season_start, season_end
    keep = hot["date"].map(lambda d: lo <= d.strftime("%m-%d") <= hi)
    return hot[keep]
