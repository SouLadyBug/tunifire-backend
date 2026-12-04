"""The reference grid: the single contract every raster in the engine obeys."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.warp import reproject, transform_bounds
from pyproj import Transformer


@dataclass(frozen=True)
class Grid:
    crs: str
    res: float
    minx: float
    maxy: float
    width: int
    height: int

    @classmethod
    def from_bounds(cls, bounds, res, crs, pad=0.0):
        minx, miny, maxx, maxy = bounds
        minx = np.floor((minx - pad) / res) * res
        maxy = np.ceil((maxy + pad) / res) * res
        maxx = np.ceil((maxx + pad) / res) * res
        miny = np.floor((miny - pad) / res) * res
        return cls(crs, float(res), float(minx), float(maxy),
                   int(round((maxx - minx) / res)), int(round((maxy - miny) / res)))

    @property
    def transform(self):
        return Affine(self.res, 0, self.minx, 0, -self.res, self.maxy)

    @property
    def shape(self):
        return (self.height, self.width)

    @property
    def bounds(self):
        return (self.minx, self.maxy - self.height * self.res, self.minx + self.width * self.res, self.maxy)

    def lonlat_bounds(self):
        return transform_bounds(self.crs, "EPSG:4326", *self.bounds)

    def lonlat_to_rc(self, lon, lat):
        x, y = Transformer.from_crs("EPSG:4326", self.crs, always_xy=True).transform(lon, lat)
        col = np.floor((np.asarray(x) - self.minx) / self.res).astype(int)
        row = np.floor((self.maxy - np.asarray(y)) / self.res).astype(int)
        return row, col


def write_raster(path, arr, grid, nodata=None, dtype=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    path = str(path)
    dtype = dtype or arr.dtype
    with rasterio.open(path, "w", driver="GTiff", height=grid.height, width=grid.width, count=1,
                       dtype=dtype, crs=grid.crs, transform=grid.transform, nodata=nodata,
                       compress="deflate", tiled=True, blockxsize=256, blockysize=256) as dst:
        dst.write(arr.astype(dtype), 1)


def read_raster(path, grid=None):
    """Read band 1. If `grid` is given, assert the file is exactly aligned to it."""
    with rasterio.open(path) as src:
        if grid is not None:
            ok = (src.width, src.height) == (grid.width, grid.height) and \
                 np.allclose(src.transform.to_gdal(), grid.transform.to_gdal())
            if not ok:
                raise ValueError(f"{path} is not aligned to the reference grid "
                                 f"(got {src.width}x{src.height}); rerun scripts/prepare_rasters.py")
        return src.read(1)


def warp_to_grid(sources, grid, resampling, dst_nodata=0, dtype="float32"):
    """Warp one or several (possibly remote) rasters onto the grid; later sources fill earlier gaps."""
    out = np.full(grid.shape, dst_nodata, dtype=dtype)
    for s in ([sources] if isinstance(sources, str) else sources):
        tmp = np.full(grid.shape, dst_nodata, dtype=dtype)
        with rasterio.open(s) as src:
            reproject(rasterio.band(src, 1), tmp, src_transform=src.transform, src_crs=src.crs,
                      dst_transform=grid.transform, dst_crs=grid.crs, resampling=resampling,
                      dst_nodata=dst_nodata)
        fill = (out == dst_nodata) & (tmp != dst_nodata)
        out[fill] = tmp[fill]
    return out
