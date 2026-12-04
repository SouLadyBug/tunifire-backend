"""Weather -> FWI on a small lattice of points over the AOI, cached to one .npz file.
Provider 'openmeteo' needs internet (free, no key). Provider 'synthetic' is for offline tests only."""
import datetime as dt
import time
import numpy as np
import pandas as pd
import requests
from pyproj import Transformer

from .config import p
from .fwi import fwi_series

ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"


def lattice_points(grid, n):
    """n x n cell-centre points in grid CRS and lon/lat. Returned row-major from north to south."""
    xs = grid.minx + (np.arange(n) + 0.5) * grid.width * grid.res / n
    ys = grid.maxy - (np.arange(n) + 0.5) * grid.height * grid.res / n
    X, Y = np.meshgrid(xs, ys)
    lon, lat = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True).transform(X.ravel(), Y.ravel())
    return np.asarray(lon), np.asarray(lat)


def _fetch_openmeteo(lon, lat, start, end):
    r = requests.get(ARCHIVE, timeout=120, params={
        "latitude": ",".join(f"{v:.4f}" for v in lat), "longitude": ",".join(f"{v:.4f}" for v in lon),
        "start_date": start, "end_date": end, "timezone": "Africa/Tunis",
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation"})
    r.raise_for_status()
    js = r.json()
    js = js if isinstance(js, list) else [js]
    cols = []
    for item in js:
        h = pd.DataFrame(item["hourly"])
        h["time"] = pd.to_datetime(h["time"])
        h["date"] = h["time"].dt.date
        rain = h.groupby("date")["precipitation"].sum()
        noon = h[h["time"].dt.hour == 12].set_index("date")
        cols.append(pd.DataFrame({"T": noon["temperature_2m"], "H": noon["relative_humidity_2m"],
                                  "W": noon["wind_speed_10m"], "R": rain}).dropna())
    idx = cols[0].index
    for c in cols[1:]:
        idx = idx.intersection(c.index)
    stack = lambda k: np.stack([c.loc[idx, k].to_numpy() for c in cols], axis=1)
    return list(idx), stack("T"), stack("H"), stack("W"), stack("R")


def _fetch_with_retries(lon, lat, start, end, tries=5):
    """Open-Meteo can rate-limit (HTTP 429) or the connection can drop: wait and retry before giving up."""
    for i in range(tries):
        try:
            return _fetch_openmeteo(lon, lat, start, end)
        except requests.exceptions.RequestException as e:
            if i == tries - 1:
                raise RuntimeError(f"Open-Meteo unreachable for {start}..{end} after {tries} tries ({e.__class__.__name__}). "
                                   "Years already fetched are saved: fix the connection and rerun the same command.") from e
            wait = 5 * 2 ** i
            print(f"  weather fetch failed ({e.__class__.__name__}), retry {i + 1}/{tries - 1} in {wait}s ...")
            time.sleep(wait)


def _synthetic(lon, lat, start, end, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, end)
    doy = days.day_of_year.to_numpy()[:, None]
    season = np.exp(-((doy - 205) / 55.0) ** 2)                      # hot dry peak in late July
    n = len(lon)
    T = 12 + 22 * season + rng.normal(0, 2, (len(days), n))
    H = 75 - 45 * season + rng.normal(0, 8, (len(days), n))
    W = 8 + 14 * season * rng.random((len(days), n))
    R = np.where(rng.random((len(days), n)) < (0.25 - 0.2 * season), rng.gamma(2, 4, (len(days), n)), 0)
    return [d.date() for d in days], T, H, W, R


def build_fwi_store(cfg, grid, years):
    """Compute daily FWI on the lattice for the season of every year in `years`; merge into the cache."""
    w = cfg["weather"]
    n = w["lattice"]
    lon, lat = lattice_points(grid, n)
    store_path = p(cfg, w["cache"])
    store = load_fwi_store(cfg)
    for y in sorted(set(years)):
        if any(d.year == y for d in store["dates"]):
            continue
        start, end = f"{y}-{w['season_start']}", f"{y}-{w['season_end']}"
        if w["provider"] == "synthetic":
            dates, T, H, W, R = _synthetic(lon, lat, start, end, seed=y)
        else:
            print(f"  fetching weather {y} ...")
            dates, T, H, W, R = _fetch_with_retries(lon, lat, start, end)
        months = np.array([d.month for d in dates])
        fwi = fwi_series(months, T, H, W, R).reshape(len(dates), n, n)
        store["dates"] += list(dates)
        store["fwi"] = fwi if store["fwi"] is None else np.concatenate([store["fwi"], fwi])
        _save(store_path, store, n)              # checkpoint: a failed later year never loses earlier ones
    _save(store_path, store, n)
    return store


def _save(store_path, store, n):
    order = np.argsort(np.array([d.toordinal() for d in store["dates"]]))
    store["dates"] = [store["dates"][i] for i in order]
    store["fwi"] = store["fwi"][order]
    store_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(store_path, dates=np.array([d.toordinal() for d in store["dates"]]),
                        fwi=store["fwi"], n=n)


def load_fwi_store(cfg):
    path = p(cfg, cfg["weather"]["cache"])
    if not path.exists():
        return {"dates": [], "fwi": None}
    z = np.load(path)
    return {"dates": [dt.date.fromordinal(int(o)) for o in z["dates"]], "fwi": z["fwi"]}


def fwi_lattice_for(store, date):
    if date not in store["dates"]:
        return None
    return store["fwi"][store["dates"].index(date)]


def interp_matrix(n_out, n_in):
    """Linear interpolation weights (n_out x n_in) from n_in cell-centre samples to n_out pixels."""
    pos = np.clip((np.arange(n_out) + 0.5) / n_out * n_in - 0.5, 0, n_in - 1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, n_in - 1)
    f = pos - lo
    M = np.zeros((n_out, n_in), dtype="float32")
    M[np.arange(n_out), lo] += 1 - f
    M[np.arange(n_out), hi] += f
    return M


def upsample_lattice(L, grid):
    """(n,n) lattice, north->south rows -> (H,W) field on the reference grid, bilinear."""
    n = L.shape[0]
    return interp_matrix(grid.height, n) @ L.astype("float32") @ interp_matrix(grid.width, n).T
