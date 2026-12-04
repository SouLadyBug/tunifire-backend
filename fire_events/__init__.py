"""Fire-event catalog: the major wildfire events found by ST-DBSCAN clustering of FIRMS hotspots.

The event name (e.g. ``Event01_20170729``) is the key that links every module:
pre-fire risk (fire_engine), burn severity (burn_severity) and post-fire recovery (post_fire_recovery).
"""
from .catalog import EventNotFound, clusters_geojson, event_points_geojson, get_event, list_events, resolve_event

__all__ = ["EventNotFound", "clusters_geojson", "event_points_geojson", "get_event", "list_events", "resolve_event"]
