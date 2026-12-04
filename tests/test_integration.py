"""Integration tests on the REAL teammates' data (events, severity models, recovery rasters) and the real
DEM / land cover / shapefiles of the risk engine. Weather is synthetic so the tests run offline.
Builds the 30 m static susceptibility in a temporary workdir (~10 s). Run: pytest -q"""
import datetime as dt
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fire_engine.config import load_config
from fire_engine.static import build_static

EVENTS = ["Event01_20170729", "Event02_20170802", "Event03_20210811", "Event04_20210811", "Event05_20170730"]
INSIDE = "Event04_20210811"            # the one event fully inside the Jendouba study area


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    wd = tmp_path_factory.mktemp("real")
    for d in ("data/raw", "data/processed", "data/events", "data/severity", "data/recovery", "data/external"):
        shutil.copytree(ROOT / d, wd / d, ignore=shutil.ignore_patterns("fwi_store.npz"))
    cfg = load_config(workdir=wd)
    cfg["weather"]["provider"] = "synthetic"
    build_static(cfg)
    return cfg


@pytest.fixture(scope="module")
def client(cfg):
    from fastapi.testclient import TestClient
    from api.main import create_app
    return TestClient(create_app(cfg))


def test_event_catalog_is_the_shared_key(cfg):
    from fire_events import list_events, resolve_event
    from burn_severity.samples import predictions_frame
    import pandas as pd
    names = [e["name"] for e in list_events(cfg)]
    assert names == EVENTS
    assert resolve_event(cfg, "event04") == resolve_event(cfg, "4") == INSIDE
    assert set(predictions_frame(cfg)["event_name"]) == set(names)                       # severity <-> events
    rec = pd.read_csv(cfg["workdir"] / cfg["recovery"]["indices_csv"])
    assert set(rec["event_name"]) == set(names)                                          # recovery <-> events


def test_severity_models_reproduce_stored_predictions(cfg):
    from burn_severity import SeverityModels
    from burn_severity.samples import predictions_frame
    df = predictions_frame(cfg).groupby("event_name").head(20)
    out = SeverityModels(cfg).predict(df[cfg["severity"]["predictors"]].to_dict("records"))
    for fam in ("RandomForest", "XGBoost"):
        pred = np.array([o[fam]["dnbr"] for o in out])
        assert np.allclose(pred, df[f"{fam}_pred_dNBR"].round(2), atol=0.01)
        assert [o[fam]["severity_class"] for o in out] == list(df[f"{fam}_pred_class"])


def test_recovery_rasters_share_the_risk_grid_lattice(cfg):
    from fire_engine.static import make_grid
    from post_fire_recovery import layer_array
    grid = make_grid(cfg)
    for e in EVENTS:
        _, tr, crs = layer_array(cfg, e, "dnbr_postfire")
        assert str(crs) == grid.crs and tr.a == grid.res
        assert ((tr.c - grid.minx) / grid.res).is_integer() and ((grid.maxy - tr.f) / grid.res).is_integer()


def test_burn_scar_is_plausible(cfg):
    from integration.lifecycle import _scar
    from post_fire_recovery import recovery_summary
    for e in EVENTS:
        props = _scar(cfg, e)[0]["properties"]
        official = recovery_summary(cfg, e)["area_ha"]
        assert 0.8 * official < props["area_ha"] < 2.0 * official          # derived polygon near the official area


def test_study_area_coverage_flags_events_outside_jendouba(client):
    inside = client.get(f"/events/{INSIDE}").json()["study_area_coverage"]
    assert inside["fully_inside"] and inside["hotspots_inside"] == 1.0
    outside = client.get("/events/Event03_20210811").json()["study_area_coverage"]
    assert not outside["fully_inside"] and outside["hotspots_inside"] == 0.0 and "note" in outside


def test_lifecycle_links_all_three_modules(client):
    L = client.get(f"/events/{INSIDE}/lifecycle").json()
    pre = L["1_prefire_risk"]
    assert pre["static_susceptibility"]["burn_scar"]["n_pixels"] > 1000
    assert pre["static_susceptibility"]["burn_scar"]["mean"] > pre["static_susceptibility"]["governorate_mean"]
    assert pre["fire_day_risk"]["available"] and pre["fire_day_risk"]["date"] == "2021-08-11"
    assert L["2_burn_severity"]["n_samples"] == 1200
    assert L["3_recovery"]["latest_year"] == 2026 and 0 < L["3_recovery"]["latest_ri"] <= 1.2
    for link in ("/events/4/hotspots", f"/risk/{L['event']['start_date']}/map.png",
                 f"/recovery/{INSIDE}/trajectory", f"/severity/samples?event={INSIDE}&limit=3"):
        assert client.get(link).status_code == 200, link


def test_lifecycle_degrades_without_weather(client):
    risk = client.app.state.risk
    risk._weather_failed[2017] = (__import__("time").time(), "offline")              # simulate no internet
    L = client.get("/events/1/lifecycle").json()
    assert L["1_prefire_risk"]["fire_day_risk"]["available"] is False
    assert L["1_prefire_risk"]["fire_day_risk"]["status_code"] == 502
    assert L["3_recovery"]["latest_ri"] is not None                                   # other modules unaffected


def test_risk_vs_severity(client):
    r = client.get(f"/events/{INSIDE}/risk-vs-severity").json()
    assert r["n_samples"] > 1000 and set(r["by_observed_severity"]) <= {"Unburned_or_very_low", "Low", "Moderate", "High"}
    assert -1 <= r["spearman_susceptibility_vs_dnbr"]["rho"] <= 1


def test_severity_routes(client):
    m = client.get("/severity/meta").json()
    assert m["predictors"] == ["dBAIS2", "dTAI", "NDVI_pre", "NDMI_pre", "dNDVI", "dNDMI"]
    gj = client.get("/severity/samples?event=2&model=XGBoost&limit=5").json()
    assert len(gj["features"]) == 5 and gj["model"] == "XGBoost"
    s = gj["features"][0]["properties"]["predictors"]
    r = client.post("/severity/predict", json={"samples": [s], "models": ["RandomForest"]})
    assert r.status_code == 200 and "RandomForest" in r.json()["predictions"][0]
    assert client.post("/severity/predict", json={"samples": [{"dTAI": 1}]}).status_code == 422
    assert client.get("/severity/held-out").json()["RandomForest"]["n"] == 6000


def test_recovery_routes(client):
    lay = client.get("/recovery/5/layers").json()
    assert {l["layer"] for l in lay["layers"]} == {"prefire", "postfire", "latest", "dnbr_postfire", "dnbr_latest"}
    for l in lay["layers"]:
        assert client.get(l["png"]).headers["content-type"] == "image/png"
    assert client.get("/recovery/5/dnbr_postfire.tif").headers["content-type"] == "image/tiff"
    t = client.get("/recovery/Event05_20170730/trajectory").json()["series"]
    assert t[0]["period"] == "baseline" and t[-1]["year"] == 2026
    pt = client.get("/recovery/5/point?lat=36.77&lon=8.437").json()
    assert pt["inside_event_extent"] and pt["values"]["dnbr_postfire"] > 270


def test_errors(client):
    assert client.get("/events/Event99").status_code == 404
    assert client.get("/recovery/1/bogus.png").status_code == 422
    assert client.get("/severity/samples?severity_class=Huge").status_code == 422
