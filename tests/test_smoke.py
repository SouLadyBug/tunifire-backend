"""End-to-end smoke test on SYNTHETIC rasters at 300 m (fast). Run: pytest -q"""
import datetime as dt
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fire_engine.ahp import ahp_weights, parse_matrix
from fire_engine.config import load_config, p
from fire_engine.fwi import fwi_series
from fire_engine.pipeline import build_calendar
from fire_engine.static import build_static, slope_aspect
from scripts.make_fixtures import make


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    wd = tmp_path_factory.mktemp("work")
    shutil.copytree(ROOT / "data/raw/JENDOUBADATA", wd / "data/raw/JENDOUBADATA")
    cfg = load_config(workdir=wd)
    cfg["resolution_m"] = 300
    cfg["weather"]["provider"] = "synthetic"
    make(cfg, n_fire_dates=8)
    build_static(cfg)
    build_calendar(cfg)
    return cfg


def test_ahp_consistent():
    w, cr = ahp_weights(parse_matrix(load_config()["ahp"]["matrix"]))
    assert abs(w.sum() - 1) < 1e-9 and cr < 0.1


def test_slope_aspect_orientation():
    dem = np.tile(np.arange(10, dtype="float32")[None, :] * 3.0, (10, 1))   # rises toward the east
    slope, aspect = slope_aspect(dem, 30.0)
    assert 4 < slope[5, 5] < 7 and abs(aspect[5, 5] - 270) < 1             # east-rising slope faces west


def test_fwi_behaviour():
    d = 90
    hot = fwi_series(np.full(d, 7), *[np.full((d, 1), v) for v in (33.0, 15.0, 25.0, 0.0)])
    wet = fwi_series(np.full(d, 1), *[np.full((d, 1), v) for v in (8.0, 90.0, 5.0, 8.0)])
    assert hot[-1, 0] > 30 > wet[-1, 0] and wet[-1, 0] < 1


def test_static_outputs_and_alignment(cfg):
    out = p(cfg, "outputs/static")
    with rasterio.open(out / "susceptibility.tif") as s, rasterio.open(out / "score_fuel.tif") as f:
        S = s.read(1)
        assert s.shape == f.shape and s.transform == f.transform
    assert np.nanmin(S) >= 0 and np.nanmax(S) <= 1 and np.isfinite(S).sum() > 0


def test_calendar_and_daily_maps(cfg):
    import json
    cal = json.loads(p(cfg, "outputs/calendar.json").read_text())
    assert len(cal) >= 5
    d = dt.date.fromisoformat(cal[0]["date"])
    day = p(cfg, f"outputs/dates/{d}")
    for f in ("risk.tif", "risk_class.tif", "map.png", "stats.json"):
        assert (day / f).exists()
    with rasterio.open(day / "risk_class.tif") as s:
        c = s.read(1)
    assert set(np.unique(c)) <= {0, 1, 2, 3, 4, 5}


def test_hotter_day_means_higher_risk(cfg):
    import json
    cal = sorted(json.loads(p(cfg, "outputs/calendar.json").read_text()), key=lambda e: e["fwi_mean"])
    lo, hi = cal[0], cal[-1]
    mean = lambda e: float(np.nanmean(rasterio.open(p(cfg, f"outputs/dates/{e['date']}/risk.tif")).read(1)))
    assert mean(hi) > mean(lo)


def test_api(cfg):
    from fastapi.testclient import TestClient
    from api.main import create_app
    c = TestClient(create_app(cfg))
    assert c.get("/health").json() == {"status": "ok"}
    assert len(c.get("/meta").json()["classes"]) == 5
    dates = c.get("/dates").json()["dates"]
    d = dates[0]["date"]
    r = c.get(f"/risk/{d}/map.png")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    s = c.get(f"/risk/{d}/stats").json()
    assert len(s["bounds"]) == 2 and "classes" in s
    assert c.get(f"/risk/{d}/hotspots").json()["type"] == "FeatureCollection"
    assert c.get(f"/risk/{d}/risk.tif?kind=index").status_code == 200
    assert c.get("/static/map.png").status_code == 200
    lon, lat = c.get(f"/risk/{d}/hotspots").json()["features"][0]["geometry"]["coordinates"]
    pt = c.get(f"/point?date={d}&lat={lat}&lon={lon}")
    assert pt.status_code == 200 and pt.json()["risk_class"] in (1, 2, 3, 4, 5)
    assert c.get("/risk/2022-01-05/stats").status_code in (404, 502)       # outside the season window
