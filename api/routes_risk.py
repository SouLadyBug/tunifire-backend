"""Pre-fire risk routes (fire-risk-engine). Paths, parameters and responses are unchanged from the original
api/main.py; only the shared state moved into RiskService so other routers can reuse it."""
import datetime as dt
import json

import numpy as np
import rasterio
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from fire_engine.config import p
from fire_engine.dynamic import COLORS, classify, day_dir, hotspot_hits, render_png
from fire_engine.grid import read_raster


def build_router(cfg, risk):
    r = APIRouter(tags=["1. pre-fire risk"])

    @r.get("/meta")
    def meta():
        s = risk.state()
        return {"classes": [{"code": k, "name": v, "rgb": list(COLORS[k])} for k, v in cfg["classes"].items()],
                "class_breaks": cfg["class_breaks"], "fwi_ref": cfg["fwi_ref"], "dyn_floor": cfg["dyn_floor"],
                "weights": s["meta"]["weights"], "consistency_ratio": s["meta"]["consistency_ratio"],
                "grid": s["meta"]["grid"],
                "note": "risk = static susceptibility x weather multiplier from the Fire Weather Index. "
                        "Susceptibility map, not a fire-spread forecast."}

    @r.get("/dates")
    def dates(year: int | None = None):
        f = p(cfg, "outputs/calendar.json")
        if not f.exists():
            raise HTTPException(503, "calendar not built yet: run scripts/run_all.py")
        cal = json.loads(f.read_text())
        years = sorted({int(e["date"][:4]) for e in cal})
        return {"years": years, "dates": [e for e in cal if year is None or e["date"].startswith(str(year))]}

    @r.get("/risk/{date}/stats")
    def stats(date: dt.date):
        return risk.day_stats(date)

    @r.get("/risk/{date}/map.png")
    def map_png(date: dt.date):
        risk.day_stats(date)
        return FileResponse(day_dir(cfg, date) / "map.png", media_type="image/png")

    @r.get("/risk/{date}/risk.tif")
    def risk_tif(date: dt.date, kind: str = Query("class", pattern="^(index|class)$")):
        risk.day_stats(date)
        return FileResponse(day_dir(cfg, date) / ("risk.tif" if kind == "index" else "risk_class.tif"),
                            media_type="image/tiff", filename=f"risk_{kind}_{date}.tif")

    @r.get("/risk/{date}/hotspots")
    def hotspots(date: dt.date):
        risk.day_stats(date)
        s = risk.state()
        h = risk.hotspots_of(date)
        with rasterio.open(day_dir(cfg, date) / "risk_class.tif") as src:
            cls = src.read(1)
        hit = hotspot_hits(cls, s["grid"], h["lon"].to_numpy(), h["lat"].to_numpy())
        feats = [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [float(lo), float(la)]},
                  "properties": {"risk_class": int(c), "risk_name": cfg["classes"].get(int(c), "outside modelled area")}}
                 for lo, la, c in zip(h["lon"], h["lat"], hit)]
        return {"type": "FeatureCollection", "features": feats}

    @r.get("/static/map.png")
    def static_map():
        s = risk.state()
        out = p(cfg, "outputs/static/map.png")
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            render_png(classify(s["S"], cfg["class_breaks"]), s["grid"], out)
        return FileResponse(out, media_type="image/png")

    @r.get("/point")
    def point(date: dt.date, lat: float, lon: float):
        risk.day_stats(date)
        s = risk.state()
        rr, cc = s["grid"].lonlat_to_rc(np.array([lon]), np.array([lat]))
        rr, cc = int(rr[0]), int(cc[0])
        if not (0 <= rr < s["grid"].height and 0 <= cc < s["grid"].width):
            raise HTTPException(404, "point outside the study area")
        d = day_dir(cfg, date)
        cls = int(read_raster(d / "risk_class.tif")[rr, cc])
        val = float(read_raster(d / "risk.tif")[rr, cc])
        return {"date": date.isoformat(), "risk_class": cls, "risk_name": cfg["classes"].get(cls, "not modelled"),
                "risk_index": None if np.isnan(val) else round(val, 3),
                "susceptibility": None if np.isnan(s["S"][rr, cc]) else round(float(s["S"][rr, cc]), 3)}

    return r
