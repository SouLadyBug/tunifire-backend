"""Download Copernicus GLO-30 DEM + ESA WorldCover 2021 straight from the public AWS buckets (no account),
warp them onto the reference grid and write data/processed/dem.tif and landcover.tif.
Needs internet. Untested from the authoring sandbox (no network there): if a URL 404s, see the manual fallback in README."""
import math, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import rasterio
from rasterio.warp import Resampling

from fire_engine.config import load_config, p
from fire_engine.grid import warp_to_grid, write_raster
from fire_engine.static import make_grid

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif")


def dem_urls(west, south, east, north):
    for lat in range(math.floor(south), math.floor(north) + 1):
        for lon in range(math.floor(west), math.floor(east) + 1):
            ns, ew = ("N" if lat >= 0 else "S"), ("E" if lon >= 0 else "W")
            name = f"Copernicus_DSM_COG_10_{ns}{abs(lat):02d}_00_{ew}{abs(lon):03d}_00_DEM"
            yield f"https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif"


def worldcover_urls(west, south, east, north):
    for lat in range(math.floor(south / 3) * 3, math.floor(north / 3) * 3 + 1, 3):
        for lon in range(math.floor(west / 3) * 3, math.floor(east / 3) * 3 + 1, 3):
            ns, ew = ("N" if lat >= 0 else "S"), ("E" if lon >= 0 else "W")
            tile = f"{ns}{abs(lat):02d}{ew}{abs(lon):03d}"
            yield f"https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"


def usable(urls):
    ok = []
    for u in urls:
        try:
            rasterio.open(u).close()
            ok.append(u)
            print("  found", u.rsplit("/", 1)[-1])
        except Exception as e:
            print("  skip ", u.rsplit("/", 1)[-1], "->", str(e)[:80])
    return ok


if __name__ == "__main__":
    cfg = load_config()
    grid = make_grid(cfg)
    w, s, e, n = grid.lonlat_bounds()
    print("Grid", grid.width, "x", grid.height, "lon/lat bounds", [round(v, 3) for v in (w, s, e, n)])
    print("DEM tiles:")
    dem_src = usable(dem_urls(w, s, e, n))
    print("WorldCover tiles:")
    lc_src = usable(worldcover_urls(w, s, e, n))
    assert dem_src and lc_src, "no tiles reachable: check internet / use the manual fallback in README"
    dem = warp_to_grid(dem_src, grid, Resampling.bilinear, dst_nodata=-9999, dtype="float32")
    write_raster(p(cfg, cfg["rasters"]["dem"]), dem, grid, nodata=-9999)
    lc = warp_to_grid(lc_src, grid, Resampling.mode, dst_nodata=0, dtype="uint8")
    write_raster(p(cfg, cfg["rasters"]["landcover"]), lc, grid, dtype="uint8", nodata=0)
    print("written", cfg["rasters"]["dem"], "and", cfg["rasters"]["landcover"])
