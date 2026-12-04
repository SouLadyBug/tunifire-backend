"""Daily risk = static susceptibility x weather multiplier (FWI). Exports GeoTIFF, PNG, stats."""
import json
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling, calculate_default_transform, transform_bounds
from PIL import Image

from .config import p
from .grid import write_raster
from .weather import fwi_lattice_for, upsample_lattice

COLORS = {1: (26, 152, 80), 2: (145, 207, 96), 3: (254, 224, 139), 4: (252, 141, 89), 5: (215, 48, 39)}


def classify(R, breaks):
    cls = np.digitize(R, breaks) + 1            # 1..5
    cls = np.where(np.isnan(R), 0, cls)
    return cls.astype("uint8")


def risk_field(S, fwi_field, cfg):
    floor = cfg["dyn_floor"]
    mult = floor + (1 - floor) * np.clip(fwi_field / cfg["fwi_ref"], 0, 1)
    return (S * mult).astype("float32")


def render_png(cls, grid, path):
    """Colourise the class raster, warp to Web Mercator (so it overlays correctly on Leaflet/folium)."""
    dst_crs = "EPSG:3857"
    tr, w, h = calculate_default_transform(grid.crs, dst_crs, grid.width, grid.height, *grid.bounds)
    out = np.zeros((h, w), dtype="uint8")
    reproject(cls, out, src_transform=grid.transform, src_crs=grid.crs, dst_transform=tr,
              dst_crs=dst_crs, resampling=Resampling.nearest, src_nodata=0, dst_nodata=0)
    rgba = np.zeros((h, w, 4), dtype="uint8")
    for k, c in COLORS.items():
        rgba[out == k] = (*c, 200)
    Image.fromarray(rgba, "RGBA").save(path, optimize=True)
    left, bottom, right, top = rasterio.transform.array_bounds(h, w, tr)
    west, south, east, north = transform_bounds(dst_crs, "EPSG:4326", left, bottom, right, top)
    return [[south, west], [north, east]]         # [[south, west], [north, east]] for Leaflet


def class_stats(cls, grid, cfg):
    ha = grid.res ** 2 / 1e4
    counts = {int(k): int((cls == k).sum()) for k in cfg["classes"]}
    total = max(sum(counts.values()), 1)
    return {cfg["classes"][k]: {"area_ha": round(v * ha, 1), "share": round(v / total, 4)}
            for k, v in counts.items()}


def hotspot_hits(cls, grid, lon, lat):
    """Class (0..5) under every hotspot. 0 = outside AOI / not burnable."""
    if len(lon) == 0:
        return np.array([], dtype="uint8")
    r, c = grid.lonlat_to_rc(lon, lat)
    ok = (r >= 0) & (r < grid.height) & (c >= 0) & (c < grid.width)
    out = np.zeros(len(lon), dtype="uint8")
    out[ok] = cls[r[ok], c[ok]]
    return out


def day_dir(cfg, date):
    d = p(cfg, f"outputs/dates/{date.isoformat()}")
    d.mkdir(parents=True, exist_ok=True)
    return d


def build_day(cfg, grid, S, store, date, hotspots=None, force=False):
    """Compute (or reuse) the risk maps of one date. `hotspots` = DataFrame(lon, lat) for that date."""
    d = day_dir(cfg, date)
    if (d / "stats.json").exists() and not force:
        return json.loads((d / "stats.json").read_text())
    L = fwi_lattice_for(store, date)
    if L is None:
        raise KeyError(f"no weather/FWI available for {date}")
    fwi_f = upsample_lattice(L, grid)
    R = risk_field(S, fwi_f, cfg)
    cls = classify(R, cfg["class_breaks"])
    write_raster(d / "risk.tif", R, grid, nodata=np.nan)
    write_raster(d / "risk_class.tif", cls, grid, nodata=0)
    bounds = render_png(cls, grid, d / "map.png")
    hits = hotspot_hits(cls, grid, hotspots["lon"].to_numpy(), hotspots["lat"].to_numpy()) \
        if hotspots is not None else np.array([], dtype="uint8")
    n_in_burnable = int((hits > 0).sum())
    n_high = int((hits >= 4).sum())
    stats = {"date": date.isoformat(), "fwi_mean": round(float(L.mean()), 1), "fwi_max": round(float(L.max()), 1),
             "classes": class_stats(cls, grid, cfg), "bounds": bounds,
             "hotspots": {"total": int(len(hits)), "on_modelled_area": n_in_burnable, "in_high_or_very_high": n_high,
                          "share_high_or_very_high": round(n_high / n_in_burnable, 3) if n_in_burnable else None,
                          "by_class": {cfg["classes"][k]: int((hits == k).sum()) for k in cfg["classes"]}}}
    (d / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats
