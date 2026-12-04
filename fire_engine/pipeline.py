"""Orchestration: static build -> weather/FWI -> one risk map per fire date -> calendar.json."""
import json

from .config import p
from .dynamic import build_day
from .events import fire_dates, load_hotspots
from .grid import read_raster
from .static import load_vectors, make_grid
from .weather import build_fwi_store


def load_static(cfg):
    out = p(cfg, "outputs/static")
    admin = load_vectors(cfg)[0]
    grid = make_grid(cfg, admin)
    return grid, read_raster(out / "susceptibility.tif", grid), json.loads((out / "static_meta.json").read_text())


def build_calendar(cfg, years=None, max_dates=None, force=False):
    grid, S, meta = load_static(cfg)
    hot = load_hotspots(cfg)
    w = cfg["weather"]
    hot = fire_dates(hot, w["season_start"], w["season_end"])
    if years:
        hot = hot[hot["date"].map(lambda d: d.year in years)]
    store = build_fwi_store(cfg, grid, sorted({d.year for d in hot["date"]}))
    entries = []
    dates = sorted(hot["date"].unique())
    if max_dates:
        dates = dates[:max_dates]
    for d in dates:
        pts = hot[hot["date"] == d]
        try:
            st = build_day(cfg, grid, S, store, d, hotspots=pts, force=force)
        except KeyError:
            continue
        entries.append({"date": d.isoformat(), "hotspots": st["hotspots"]["total"], "fwi_mean": st["fwi_mean"],
                        "share_high_or_very_high": st["hotspots"]["share_high_or_very_high"]})
    out = p(cfg, "outputs/calendar.json")
    out.write_text(json.dumps(entries, indent=1))
    return entries
