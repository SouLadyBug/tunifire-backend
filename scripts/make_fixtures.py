"""SYNTHETIC stand-ins for DEM, land cover and FIRMS, so the pipeline can be tested without downloads.
Never use these for results. Real data: scripts/prepare_rasters.py + scripts/download_firms.py."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from fire_engine.config import load_config, p
from fire_engine.grid import write_raster
from fire_engine.static import load_vectors, make_grid, _rasterize


def make(cfg, n_fire_dates=25, seed=0):
    rng = np.random.default_rng(seed)
    admin, roads, villages = load_vectors(cfg)
    grid = make_grid(cfg, admin)
    H, W = grid.shape
    yy, xx = np.mgrid[0:H, 0:W]
    ramp = (1 - xx / W) * 0.6 + (1 - yy / H) * 0.4                    # high in the north-west, like Khroumirie
    noise = ndi.gaussian_filter(rng.normal(size=(H, W)), max(H, W) / 25)
    dem = 150 + 1000 * ramp + 400 * noise / noise.std() * 0.3
    dem = dem.astype("float32")
    lc = np.full((H, W), 40, dtype="uint8")                           # cropland by default
    lc[dem > 450] = 20
    lc[dem > 650] = 10
    lc[(dem > 300) & (dem <= 450) & (noise > 0)] = 30
    lc[_rasterize(villages.geometry.buffer(300), grid)] = 50          # built-up (masked)
    write_raster(p(cfg, cfg["rasters"]["dem"]), dem, grid)
    write_raster(p(cfg, cfg["rasters"]["landcover"]), lc, grid, dtype="uint8", nodata=0)
    # fake FIRMS: random points on burnable pixels, on random hot-season days of 2022-2023
    rows, cols = np.where(np.isin(lc, [10, 20, 30]))
    pick = rng.choice(len(rows), 400, replace=False)
    xs, ys = grid.minx + (cols[pick] + .5) * grid.res, grid.maxy - (rows[pick] + .5) * grid.res
    from pyproj import Transformer
    lon, lat = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True).transform(xs, ys)
    days = pd.date_range("2022-06-15", "2022-09-15").append(pd.date_range("2023-06-15", "2023-09-15"))
    chosen = rng.choice(days, n_fire_dates, replace=False)
    df = pd.DataFrame({"latitude": lat, "longitude": lon,
                       "acq_date": rng.choice(chosen, len(pick)).astype("datetime64[D]").astype(str),
                       "confidence": rng.choice(["n", "h"], len(pick))})
    out = p(cfg, cfg["firms_csv"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return grid


if __name__ == "__main__":
    cfg = load_config()
    cfg["weather"]["provider"] = "synthetic"
    make(cfg)
    print("synthetic fixtures written (DEM, landcover, FIRMS). DO NOT use for results.")
