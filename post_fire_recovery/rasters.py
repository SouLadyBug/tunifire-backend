"""NBR rasters per event (files named <event>_NBR_<suffix>.tif, EPSG:32632, 30 m, nodata -9999).

Layers exposed by the API:
    prefire        NBR, pre-fire baseline composite          (<event>_NBR_prefire_baseline.tif)
    postfire       NBR, first post-fire composite            (<event>_NBR_postfire_<year>.tif)
    latest         NBR, most recent year available (2026)    (<event>_NBR_year_<year>.tif)
    dnbr_postfire  derived: (prefire - postfire) x 1000  = initial burn severity
    dnbr_latest    derived: (prefire - latest)   x 1000  = residual departure (-> 0 when recovered)
"""
import re
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio import features
from rasterio.warp import Resampling, calculate_default_transform, reproject, transform_bounds, transform_geom
from shapely.geometry import mapping, shape
from shapely.ops import unary_union

from fire_engine.config import p

LAYERS = ("prefire", "postfire", "latest", "dnbr_postfire", "dnbr_latest")
NBR_LAYERS = ("prefire", "postfire", "latest")
_PATTERN = re.compile(r"^(?P<event>.+)_NBR_(?P<suffix>prefire_baseline|postfire_(?P<py>\d{4})|year_(?P<ly>\d{4}))\.tif$")

# Colour ramps: NBR (-0.5 brown -> 0.8 green) and dNBR classes (USGS-style, same breaks as burn_severity)
_NBR_STOPS = [(-0.5, (103, 0, 13)), (-0.1, (215, 48, 39)), (0.1, (254, 224, 139)), (0.4, (145, 207, 96)),
              (0.8, (0, 104, 55))]
_DNBR_COLORS = [(26, 152, 80), (254, 224, 139), (252, 141, 89), (215, 48, 39)]   # unburned, low, moderate, high


class LayerNotFound(KeyError):
    pass


def _dir(cfg):
    return p(cfg, cfg["recovery"]["rasters_dir"])


def _files(cfg, event):
    """{'prefire': (path, None), 'postfire': (path, year), 'latest': (path, year)} for one event."""
    found = {}
    for f in sorted(_dir(cfg).glob(f"{event}_NBR_*.tif")):
        m = _PATTERN.match(f.name)
        if not m or m["event"] != event:
            continue
        if m["suffix"] == "prefire_baseline":
            found["prefire"] = (f, None)
        elif m["py"]:
            found["postfire"] = (f, int(m["py"]))
        elif m["ly"] and (int(m["ly"]) > found.get("latest", (None, 0))[1]):
            found["latest"] = (f, int(m["ly"]))
    return found


def list_layers(cfg, event):
    f = _files(cfg, event)
    out = [{"layer": k, "kind": "NBR", "year": y, "source_file": path.name} for k, (path, y) in f.items()]
    if "prefire" in f and "postfire" in f:
        out.append({"layer": "dnbr_postfire", "kind": "dNBR", "year": f["postfire"][1], "source_file": None})
    if "prefire" in f and "latest" in f:
        out.append({"layer": "dnbr_latest", "kind": "dNBR", "year": f["latest"][1], "source_file": None})
    return out


def _read(path):
    with rasterio.open(path) as src:
        a = src.read(1).astype("float32")
        if src.nodata is not None:
            a[a == src.nodata] = np.nan
        return a, src.transform, src.crs


def layer_array(cfg, event, layer):
    """Return (array float32 with NaN nodata, transform, crs) for an NBR or derived dNBR layer."""
    f = _files(cfg, event)
    if layer in NBR_LAYERS:
        if layer not in f:
            raise LayerNotFound(f"{event}/{layer}")
        return _read(f[layer][0])
    if layer in ("dnbr_postfire", "dnbr_latest"):
        other = "postfire" if layer == "dnbr_postfire" else "latest"
        if "prefire" not in f or other not in f:
            raise LayerNotFound(f"{event}/{layer}")
        pre, tr, crs = _read(f["prefire"][0])
        post, tr2, _ = _read(f[other][0])
        if pre.shape != post.shape or not np.allclose(tr.to_gdal(), tr2.to_gdal()):
            raise ValueError(f"{event}: prefire and {other} rasters are not aligned")
        return ((pre - post) * 1000.0).astype("float32"), tr, crs
    raise LayerNotFound(f"{event}/{layer}")


def layer_bounds(cfg, event):
    a, tr, crs = layer_array(cfg, event, "prefire")
    left, bottom, right, top = rasterio.transform.array_bounds(a.shape[0], a.shape[1], tr)
    west, south, east, north = transform_bounds(crs, "EPSG:4326", left, bottom, right, top)
    return [[south, west], [north, east]]


def _colorize(a, layer, cfg):
    rgba = np.zeros((*a.shape, 4), dtype="uint8")
    ok = np.isfinite(a)
    if layer.startswith("dnbr"):
        cls = np.digitize(np.where(ok, a, 0), cfg["severity"]["dnbr_breaks"])
        for i, c in enumerate(_DNBR_COLORS):
            sel = ok & (cls == i)
            rgba[sel] = (*c, 0 if i == 0 else 210)           # unburned is transparent on the overlay
    else:
        xs = [s[0] for s in _NBR_STOPS]
        for ch in range(3):
            rgba[..., ch] = np.interp(np.where(ok, a, 0), xs, [s[1][ch] for s in _NBR_STOPS]).astype("uint8")
        rgba[..., 3] = np.where(ok, 210, 0)
    return rgba


def render_layer_png(cfg, event, layer):
    """PNG in Web Mercator (for Leaflet ImageOverlay); cached under outputs/recovery/<event>/."""
    out = p(cfg, cfg["recovery"]["cache_dir"]) / event / f"{layer}.png"
    a, tr, crs = layer_array(cfg, event, layer)
    if out.exists():
        return out, layer_bounds(cfg, event)
    out.parent.mkdir(parents=True, exist_ok=True)
    h, w = a.shape
    left, bottom, right, top = rasterio.transform.array_bounds(h, w, tr)
    dtr, dw, dh = calculate_default_transform(crs, "EPSG:3857", w, h, left, bottom, right, top)
    warped = np.full((dh, dw), np.nan, dtype="float32")
    reproject(a, warped, src_transform=tr, src_crs=crs, dst_transform=dtr, dst_crs="EPSG:3857",
              resampling=Resampling.nearest, src_nodata=np.nan, dst_nodata=np.nan)
    Image.fromarray(_colorize(warped, layer, cfg), "RGBA").save(out, optimize=True)
    l2, b2, r2, t2 = rasterio.transform.array_bounds(dh, dw, dtr)
    west, south, east, north = transform_bounds("EPSG:3857", "EPSG:4326", l2, b2, r2, t2)
    return out, [[south, west], [north, east]]


def write_layer_tif(cfg, event, layer):
    """GeoTIFF of any layer (derived ones are written once to the cache)."""
    f = _files(cfg, event)
    if layer in NBR_LAYERS and layer in f:
        return f[layer][0]
    out = p(cfg, cfg["recovery"]["cache_dir"]) / event / f"{layer}.tif"
    if not out.exists():
        a, tr, crs = layer_array(cfg, event, layer)
        out.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(out, "w", driver="GTiff", height=a.shape[0], width=a.shape[1], count=1, dtype="float32",
                           crs=crs, transform=tr, nodata=np.nan, compress="deflate") as dst:
            dst.write(a, 1)
    return out


def sample_point(cfg, event, lon, lat):
    """Value of every layer at a lon/lat; None outside the event rasters."""
    from pyproj import Transformer
    vals, inside = {}, False
    for layer in [l["layer"] for l in list_layers(cfg, event)]:
        a, tr, crs = layer_array(cfg, event, layer)
        x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)
        r, c = rasterio.transform.rowcol(tr, x, y)
        v = a[r, c] if 0 <= r < a.shape[0] and 0 <= c < a.shape[1] else np.nan
        inside = inside or (0 <= r < a.shape[0] and 0 <= c < a.shape[1])
        vals[layer] = None if not np.isfinite(v) else round(float(v), 4)
    return {"event": event, "lon": lon, "lat": lat, "inside_event_extent": bool(inside), "values": vals}


def burn_scar(cfg, event, threshold=None, min_area_ha=5.0, hotspots=None, hotspot_buffer_m=375.0):
    """Approximate burned-area polygon(s): dNBR_postfire >= threshold, patches >= min_area_ha, and (when the
    event's FIRMS hotspots are given as (lon, lat) arrays) only patches within one VIIRS pixel of a hotspot.
    The recovery team's official scar area is indices_evolution.csv:area_ha; this polygon is a map aid."""
    from pyproj import Transformer
    from shapely.geometry import MultiPoint
    threshold = cfg["recovery"]["burn_dnbr_threshold"] if threshold is None else threshold
    a, tr, crs = layer_array(cfg, event, "dnbr_postfire")
    mask = np.isfinite(a) & (a >= threshold)
    polys = [shape(g) for g, v in features.shapes(mask.astype("uint8"), mask=mask, transform=tr) if v == 1]
    polys = [g for g in polys if g.area / 1e4 >= min_area_ha]
    if hotspots is not None and len(hotspots[0]):
        x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(*hotspots)
        near = MultiPoint(list(zip(x, y))).buffer(hotspot_buffer_m)
        polys = [g for g in polys if g.intersects(near)]
    geom = unary_union(polys) if polys else None
    keep = features.rasterize([(geom, 1)], out_shape=a.shape, transform=tr, fill=0).astype(bool) & mask \
        if geom is not None else np.zeros_like(mask)
    feat = {"type": "Feature", "geometry": transform_geom(crs, "EPSG:4326", mapping(geom)) if geom else None,
            "properties": {"event": event, "dnbr_threshold": threshold, "min_patch_ha": min_area_ha,
                           "hotspot_filter": hotspots is not None, "n_patches": len(polys),
                           "area_ha": round(float(keep.sum()) * abs(tr.a * tr.e) / 1e4, 1),
                           "method": "derived approximation: dNBR(prefire - postfire) x1000 >= threshold, "
                                     "small patches dropped, patches away from the event's hotspots dropped"}}
    return feat, keep, tr, crs
