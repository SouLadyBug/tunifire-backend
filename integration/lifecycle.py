"""Fire lifecycle of one event: risk before it burned -> how badly it burned -> how it recovered.

`risk` is anything exposing state() and day_stats(date) (api.risk_service.RiskService). day_stats may need
Open-Meteo for years not in the FWI cache; a failure there degrades to {"available": False, "reason": ...}
instead of failing the whole response, because static susceptibility, severity and recovery do not need it.
"""
import datetime as dt

import numpy as np
import rasterio
from scipy.stats import spearmanr

from burn_severity import event_summary
from burn_severity.samples import predictions_frame
from fire_engine.config import p
from fire_engine.dynamic import classify
from fire_events import event_points_geojson, get_event
from post_fire_recovery import burn_scar, list_layers, recovery_summary


def _class_name(cfg, k):
    return cfg["classes"].get(int(k), "not modelled")


def _values_at(grid, arr, lon, lat):
    """Sample a reference-grid array at lon/lat points (NaN outside the grid)."""
    r, c = grid.lonlat_to_rc(np.asarray(lon, float), np.asarray(lat, float))
    ok = (r >= 0) & (r < grid.height) & (c >= 0) & (c < grid.width)
    out = np.full(len(r), np.nan, dtype="float32")
    out[ok] = arr[r[ok], c[ok]]
    return out


def _mask_to_grid(mask, tr, grid):
    """Place a recovery-raster mask onto the reference grid. Both are EPSG:32632 / 30 m on the same 30 m lattice,
    so this is an integer offset (checked); returns (rows, cols) of the masked pixels in grid coordinates."""
    co, ro = (tr.c - grid.minx) / grid.res, (grid.maxy - tr.f) / grid.res
    if abs(tr.a - grid.res) > 1e-6 or abs(co - round(co)) > 1e-6 or abs(ro - round(ro)) > 1e-6:
        raise ValueError("recovery raster is not on the reference 30 m lattice")
    rr, cc = np.nonzero(mask)
    rr, cc = rr + int(round(ro)), cc + int(round(co))
    ok = (rr >= 0) & (rr < grid.height) & (cc >= 0) & (cc < grid.width)
    return rr[ok], cc[ok]


def _class_shares(cfg, cls):
    cls = cls[cls > 0]
    n = max(len(cls), 1)
    return {_class_name(cfg, k): round(float((cls == k).sum()) / n, 4) for k in cfg["classes"]}


def _event_hotspots(cfg, name):
    f = event_points_geojson(cfg, name)["features"]
    return (np.array([x["geometry"]["coordinates"][0] for x in f]), np.array([x["geometry"]["coordinates"][1] for x in f]))


_SCARS = {}
_AOI = {}


def _aoi(cfg, grid):
    """Study-area mask (Jendouba administrative polygon) on the reference grid, as used by the risk engine."""
    from fire_engine.static import _rasterize, load_vectors
    key = str(cfg["workdir"])
    if key not in _AOI:
        _AOI[key] = _rasterize(load_vectors(cfg)[0].geometry, grid, all_touched=False)
    return _AOI[key]


def study_area_coverage(cfg, risk, event_name):
    """Share of the event lying inside the risk engine's study area (Jendouba governorate polygon).
    Events found by clustering are not clipped to the governorate, so some fall partly or fully outside it;
    there the risk engine has no susceptibility/risk values."""
    grid = risk.state()["grid"]
    aoi = _aoi(cfg, grid).astype("float32")
    lon, lat = _event_hotspots(cfg, event_name)
    hot = _values_at(grid, aoi, lon, lat)
    _, mask, tr, _ = _scar(cfg, event_name)
    rr, cc = _mask_to_grid(mask, tr, grid)
    df = predictions_frame(cfg)
    df = df[df["event_name"] == event_name]
    smp = _values_at(grid, aoi, df["lon"].to_numpy(), df["lat"].to_numpy())
    share = lambda v: round(float(np.nan_to_num(v).mean()), 3) if len(v) else None
    out = {"hotspots_inside": share(hot), "burn_scar_inside": share(aoi[rr, cc]), "severity_samples_inside": share(smp)}
    out["fully_inside"] = all(v == 1.0 for v in out.values() if v is not None)
    if not out["fully_inside"]:
        out["note"] = ("All or part of this event lies outside the Jendouba study area of the risk engine "
                       "(data/raw/JENDOUBADATA/administration.shp); pre-fire risk statistics cover only the inside part.")
    return out


def _scar(cfg, name):
    """Burn scar of an event, filtered by its own hotspots; memoised (the rasters are static)."""
    key = (str(cfg["workdir"]), name, cfg["recovery"]["burn_dnbr_threshold"])
    if key not in _SCARS:
        _SCARS[key] = burn_scar(cfg, name, hotspots=_event_hotspots(cfg, name))
    return _SCARS[key]


def _daily(risk, date):
    """Fire-day risk stats from the engine, or the reason it is unavailable."""
    try:
        return {"available": True, "stats": risk.day_stats(date)}
    except Exception as e:                                   # HTTPException(502/404) when weather is missing
        return {"available": False, "status_code": getattr(e, "status_code", 500),
                "reason": getattr(e, "detail", str(e))}


def prefire_risk(cfg, risk, event_name, include_daily=True):
    """Static susceptibility over the burn scar and at the event's hotspots (always available) and the
    weather-driven daily risk on the first fire day (needs FWI for that date)."""
    s = risk.state()
    grid, S = s["grid"], s["S"]
    ev = get_event(cfg, event_name)
    lon, lat = _event_hotspots(cfg, event_name)
    scar, mask, tr, _ = _scar(cfg, event_name)
    rr, cc = _mask_to_grid(mask, tr, grid)
    s_scar = S[rr, cc]
    s_scar = s_scar[np.isfinite(s_scar)]
    s_hot = _values_at(grid, S, lon, lat)
    s_hot = s_hot[np.isfinite(s_hot)]
    breaks = cfg["class_breaks"]
    out = {"study_area_coverage": study_area_coverage(cfg, risk, event_name), "static_susceptibility": {
        "burn_scar": {"n_pixels": int(len(s_scar)), "mean": round(float(s_scar.mean()), 3) if len(s_scar) else None,
                      "class_shares": _class_shares(cfg, classify(s_scar, breaks))},
        "event_hotspots": {"n": int(len(s_hot)), "mean": round(float(s_hot.mean()), 3) if len(s_hot) else None,
                           "class_shares": _class_shares(cfg, classify(s_hot, breaks))},
        "governorate_mean": round(float(np.nanmean(S)), 3)}}
    if include_daily:
        d = dt.date.fromisoformat(ev["start_date"])
        daily = _daily(risk, d)
        if daily["available"]:
            st = daily["stats"]
            with rasterio.open(p(cfg, f"outputs/dates/{d.isoformat()}/risk_class.tif")) as src:
                rc = src.read(1)
            hit = _values_at(grid, rc.astype("float32"), lon, lat)
            hit = hit[np.isfinite(hit)].astype("uint8")
            daily = {"available": True, "date": d.isoformat(), "fwi_mean": st["fwi_mean"], "fwi_max": st["fwi_max"],
                     "event_hotspots_class_shares": _class_shares(cfg, hit),
                     "governorate_classes": st["classes"]}
        else:
            daily["date"] = d.isoformat()
        out["fire_day_risk"] = daily
    return out


def risk_vs_severity(cfg, risk, event_name=None):
    """Exploratory check of the risk model against observed burn severity: static susceptibility (S) sampled at
    the burn-severity team's sample pixels, grouped by observed severity class, plus Spearman rho(S, dNBR)."""
    grid, S = risk.state()["grid"], risk.state()["S"]
    df = predictions_frame(cfg)
    if event_name:
        df = df[df["event_name"] == event_name]
    sv = _values_at(grid, S, df["lon"].to_numpy(), df["lat"].to_numpy())
    ok = np.isfinite(sv)
    df, sv = df[ok], sv[ok]
    by_class = {}
    for c in cfg["severity"]["classes"]:
        m = (df["severity_class"] == c).to_numpy()
        if m.any():
            by_class[c] = {"n": int(m.sum()), "mean_susceptibility": round(float(sv[m].mean()), 3),
                           "share_high_or_very_high_susceptibility": round(float((sv[m] >= cfg["class_breaks"][2]).mean()), 3)}
    rho, pval = spearmanr(sv, df["dNBR"]) if len(sv) > 2 else (np.nan, np.nan)
    return {"event": event_name or "all", "n_samples": int(len(sv)),
            "dropped_outside_modelled_area": int((~ok).sum()),
            "by_observed_severity": by_class,
            "spearman_susceptibility_vs_dnbr": {"rho": None if np.isnan(rho) else round(float(rho), 3),
                                                "p_value": None if np.isnan(pval) else float(f"{pval:.3g}")},
            "note": "Exploratory: susceptibility describes where fire is likely, severity how hard an area burned. "
                    "A positive rho means the risk map also ranks burn severity; it is not a validation of fire "
                    "occurrence."}


def event_lifecycle(cfg, risk, event_name, include_daily=True):
    ev = get_event(cfg, event_name)
    name = ev["name"]
    scar = _scar(cfg, name)[0]["properties"]
    return {"event": ev,
            "1_prefire_risk": prefire_risk(cfg, risk, name, include_daily=include_daily),
            "2_burn_severity": event_summary(cfg, name),
            "3_recovery": {**recovery_summary(cfg, name), "derived_scar_area_ha": scar["area_ha"],
                           "layers": [l["layer"] for l in list_layers(cfg, name)]},
            "links": {"hotspots": f"/events/{name}/hotspots", "burn_scar": f"/events/{name}/burn-scar",
                      "severity_samples": f"/severity/samples?event={name}",
                      "recovery_trajectory": f"/recovery/{name}/trajectory",
                      "recovery_layers": f"/recovery/{name}/layers",
                      "fire_day_risk_map": f"/risk/{ev['start_date']}/map.png"}}
