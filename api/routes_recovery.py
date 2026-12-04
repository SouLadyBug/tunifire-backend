"""Post-fire recovery routes (Landsat NBR rasters and yearly index trajectories)."""
from typing import Literal

from fastapi import APIRouter
from fastapi.responses import FileResponse

from fire_events import resolve_event
from post_fire_recovery import layer_bounds, list_layers, recovery_summary, render_layer_png, sample_point, trajectory
from post_fire_recovery.rasters import write_layer_tif

Layer = Literal["prefire", "postfire", "latest", "dnbr_postfire", "dnbr_latest"]


def build_router(cfg):
    r = APIRouter(prefix="/recovery", tags=["3. post-fire recovery"])

    @r.get("/{event}/trajectory")
    def traj(event: str):
        """Yearly zonal means in the burn scar: NBR, NDVI, NDMI, dNBR, RI, RI_corrected, tree_pct, ..."""
        return trajectory(cfg, resolve_event(cfg, event))

    @r.get("/{event}/summary")
    def summary(event: str, ri_target: float = 0.8):
        return recovery_summary(cfg, resolve_event(cfg, event), ri_target)

    @r.get("/{event}/layers")
    def layers(event: str):
        name = resolve_event(cfg, event)
        return {"event": name, "bounds": layer_bounds(cfg, name),
                "layers": [{**l, "png": f"/recovery/{name}/{l['layer']}.png", "tif": f"/recovery/{name}/{l['layer']}.tif"}
                           for l in list_layers(cfg, name)]}

    @r.get("/{event}/{layer}.png")
    def layer_png(event: str, layer: Layer):
        """Web-Mercator PNG overlay; place it with the bounds from /recovery/{event}/layers."""
        path, _ = render_layer_png(cfg, resolve_event(cfg, event), layer)
        return FileResponse(path, media_type="image/png")

    @r.get("/{event}/{layer}.tif")
    def layer_tif(event: str, layer: Layer):
        name = resolve_event(cfg, event)
        return FileResponse(write_layer_tif(cfg, name, layer), media_type="image/tiff",
                            filename=f"{name}_{layer}.tif")

    @r.get("/{event}/point")
    def point(event: str, lat: float, lon: float):
        """Every layer's value at a location (NBR and dNBR x1000)."""
        return sample_point(cfg, resolve_event(cfg, event), lon, lat)

    return r
