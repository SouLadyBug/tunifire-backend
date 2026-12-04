"""Static susceptibility: fuel + terrain + human-ignition proxies -> S in [0,1] on the reference grid."""
import json
import geopandas as gpd
import numpy as np
from rasterio import features
from scipy import ndimage as ndi

from .ahp import ahp_weights, parse_matrix
from .config import p
from .grid import Grid, read_raster, write_raster


def load_vectors(cfg):
    d = p(cfg, cfg["shapefiles"]["dir"])
    sh = cfg["shapefiles"]
    admin = gpd.read_file(d / sh["admin"])
    if admin.crs is None:                       # administration.shp ships without a .prj
        admin = admin.set_crs(sh["admin_crs_if_missing"])
    crs = cfg["crs"]
    return (admin.to_crs(crs), gpd.read_file(d / sh["roads"]).to_crs(crs),
            gpd.read_file(d / sh["villages"]).to_crs(crs))


def make_grid(cfg, admin=None):
    admin = admin if admin is not None else load_vectors(cfg)[0]
    return Grid.from_bounds(admin.total_bounds, cfg["resolution_m"], cfg["crs"], pad=cfg["resolution_m"])


def _rasterize(geoms, grid, all_touched=True):
    shapes = [(g, 1) for g in geoms if g is not None and not g.is_empty]
    return features.rasterize(shapes, out_shape=grid.shape, transform=grid.transform,
                              fill=0, dtype="uint8", all_touched=all_touched).astype(bool)


def distance_m(mask, res):
    """Euclidean distance (m) from every pixel to the nearest True pixel."""
    if not mask.any():
        return np.full(mask.shape, 1e6, dtype="float32")
    return (ndi.distance_transform_edt(~mask) * res).astype("float32")


def slope_aspect(dem, res):
    gy, gx = np.gradient(dem.astype("float32"), res)        # rows go south, cols go east
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    aspect = (np.degrees(np.arctan2(-gx, gy)) + 360.0) % 360.0   # compass bearing the slope faces
    return slope.astype("float32"), aspect.astype("float32")


def reclass(x, edges, scores):
    return np.asarray(scores, dtype="float32")[np.digitize(x, edges)]


def build_static(cfg, out_dir=None):
    out_dir = out_dir or p(cfg, "outputs/static")
    out_dir.mkdir(parents=True, exist_ok=True)
    admin, roads, villages = load_vectors(cfg)
    grid = make_grid(cfg, admin)
    res = grid.res

    aoi = _rasterize(admin.geometry, grid, all_touched=False)
    dem = read_raster(p(cfg, cfg["rasters"]["dem"]), grid)
    lc = read_raster(p(cfg, cfg["rasters"]["landcover"]), grid)

    slope, aspect = slope_aspect(dem, res)
    asp = 1 + 4 * (1 + np.cos(np.radians(aspect - 225.0))) / 2      # SW facing = 5, NE facing = 1
    asp = np.where(slope < 3, 3.0, asp).astype("float32")           # flat ground: neutral

    fuel = np.zeros(grid.shape, dtype="float32")
    for cls, score in cfg["fuel_scores"].items():
        fuel[lc == int(cls)] = score

    b = cfg["bins"]
    rb = b["road_density_km_km2"]
    road_frac = ndi.uniform_filter(_rasterize(roads.geometry, grid).astype("float32"),
                                   size=max(int(rb["window_m"] / res), 3), mode="constant")
    road_density = road_frac * 1000.0 / res                  # ~km of road per km2 in a 1 km window
    d_vill = distance_m(_rasterize(villages.geometry.buffer(res), grid), res)
    d_agri = distance_m(lc == 40, res)

    scores = {
        "fuel": fuel,
        "slope": reclass(slope, b["slope_deg"]["edges"], b["slope_deg"]["scores"]),
        "aspect": asp,
        "roads": reclass(road_density, rb["edges"], rb["scores"]),
        "villages": reclass(d_vill, b["dist_village_m"]["edges"], b["dist_village_m"]["scores"]),
        "agri": reclass(d_agri, b["dist_agri_m"]["edges"], b["dist_agri_m"]["scores"]),
    }
    names = cfg["ahp"]["factors"]
    w, cr = ahp_weights(parse_matrix(cfg["ahp"]["matrix"]))
    weights = dict(zip(names, map(float, w)))

    raw = sum(weights[n] * scores[n] for n in names)                  # 1..5
    burnable = aoi & (fuel > 0)
    vals = raw[burnable]
    p1, p99 = np.percentile(vals, [1, 99])
    S = np.clip((raw - p1) / max(p99 - p1, 1e-6), 0, 1).astype("float32")
    S[~burnable] = np.nan

    write_raster(out_dir / "susceptibility.tif", S, grid, nodata=np.nan)
    for n in names:                                                   # keep factor layers for debugging / display
        write_raster(out_dir / f"score_{n}.tif", np.where(aoi, scores[n], np.nan).astype("float32"),
                     grid, nodata=np.nan)
    meta = {"weights": weights, "consistency_ratio": cr, "norm_p1": float(p1), "norm_p99": float(p99),
            "burnable_share_of_aoi": float(burnable.sum() / aoi.sum()),
            "grid": {"crs": grid.crs, "res": grid.res, "width": grid.width, "height": grid.height,
                     "lonlat_bounds": list(grid.lonlat_bounds())}}
    (out_dir / "static_meta.json").write_text(json.dumps(meta, indent=2))
    return grid, S, meta
