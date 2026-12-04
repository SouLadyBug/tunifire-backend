"""Shared access to the pre-fire risk engine for every router.

This is the state()/hotspots_of()/day_stats() logic that lived inside api/main.py's create_app(),
moved into a class unchanged so that the event, severity and lifecycle routers can reuse the same
lazily-loaded grid, susceptibility raster, FWI store and FIRMS hotspots."""
import threading
import time

import pandas as pd
from fastapi import HTTPException

from fire_engine.dynamic import build_day
from fire_engine.events import load_hotspots
from fire_engine.pipeline import load_static
from fire_engine.weather import build_fwi_store, fwi_lattice_for, load_fwi_store


class RiskService:
    def __init__(self, cfg):
        self.cfg = cfg
        self.st = {}
        self._lock = threading.Lock()
        self._weather_failed = {}          # year -> (time of failure, message)
        self.weather_retry_after_s = 600   # integration addition: do not re-run 5 retries on every request

    def state(self):
        if "grid" not in self.st:
            with self._lock:
                if "grid" not in self.st:
                    try:
                        grid, S, meta = load_static(self.cfg)
                    except FileNotFoundError:
                        raise HTTPException(503, "static susceptibility not built yet: run scripts/run_all.py")
                    self.st["store"] = load_fwi_store(self.cfg)
                    try:
                        self.st["hot"] = load_hotspots(self.cfg)
                    except FileNotFoundError:
                        self.st["hot"] = pd.DataFrame(columns=["date", "lon", "lat"])
                    self.st["S"], self.st["meta"] = S, meta
                    self.st["grid"] = grid          # set last: marks the state as complete
        return self.st

    def hotspots_of(self, date):
        h = self.state()["hot"]
        return h[h["date"] == date]

    def day_stats(self, date):
        s = self.state()
        cfg = self.cfg
        if fwi_lattice_for(s["store"], date) is None:           # not cached: fetch that season (needs internet)
            failed = self._weather_failed.get(date.year)
            if failed and time.time() - failed[0] < self.weather_retry_after_s:
                raise HTTPException(502, f"weather fetch failed: {failed[1]} (not retried for "
                                         f"{self.weather_retry_after_s} s after a failure)")
            try:
                s["store"] = build_fwi_store(cfg, s["grid"], [date.year])
            except Exception as e:
                self._weather_failed[date.year] = (time.time(), str(e))
                raise HTTPException(502, f"weather fetch failed: {e}")
            if fwi_lattice_for(s["store"], date) is None:
                raise HTTPException(404, f"no weather data for {date} (season window "
                                         f"{cfg['weather']['season_start']}..{cfg['weather']['season_end']})")
        return build_day(cfg, s["grid"], s["S"], s["store"], date, hotspots=self.hotspots_of(date))
