"""Fire events (ST-DBSCAN clustering) and the cross-module lifecycle view."""
from fastapi import APIRouter, Query

from fire_events import clusters_geojson, event_points_geojson, get_event, list_events, resolve_event
from integration import event_lifecycle, prefire_risk, risk_vs_severity, study_area_coverage
from integration.lifecycle import _scar


def build_router(cfg, risk):
    r = APIRouter(tags=["0. fire events + lifecycle"])

    @r.get("/events")
    def events():
        """The selected major fire events. Every event endpoint accepts the full name, 'Event01' or the rank '1'."""
        return {"events": list_events(cfg)}

    @r.get("/events/clusters")
    def clusters(status: str | None = Query(None, pattern="^(selected|significant, not selected|insignificant)$")):
        """All ST-DBSCAN clusters as centre points (GeoJSON)."""
        return clusters_geojson(cfg, status)

    @r.get("/events/risk-vs-severity")
    def risk_severity_all():
        """Static susceptibility at the burn-severity sample pixels of all events, by observed severity class."""
        return risk_vs_severity(cfg, risk)

    @r.get("/events/{event}")
    def event(event: str):
        e = get_event(cfg, event)
        return {**e, "study_area_coverage": study_area_coverage(cfg, risk, e["name"])}

    @r.get("/events/{event}/hotspots")
    def hotspots(event: str):
        """FIRMS detections that belong to this event (GeoJSON points)."""
        return event_points_geojson(cfg, event)

    @r.get("/events/{event}/burn-scar")
    def burn_scar_polygon(event: str):
        """Derived burn-scar polygon (dNBR >= threshold, filtered by the event's hotspots), EPSG:4326 GeoJSON."""
        return _scar(cfg, resolve_event(cfg, event))[0]

    @r.get("/events/{event}/lifecycle")
    def lifecycle(event: str, include_daily: bool = True):
        """Risk before the fire -> burn severity -> recovery, in one response. `include_daily=false` skips the
        fire-day weather risk (useful when the FWI for that year is not cached and there is no internet)."""
        return event_lifecycle(cfg, risk, resolve_event(cfg, event), include_daily=include_daily)

    @r.get("/events/{event}/prefire-risk")
    def prefire(event: str, include_daily: bool = True):
        return prefire_risk(cfg, risk, resolve_event(cfg, event), include_daily=include_daily)

    @r.get("/events/{event}/risk-vs-severity")
    def risk_severity(event: str):
        return risk_vs_severity(cfg, risk, resolve_event(cfg, event))

    return r
