"""Unified TUNIFIRE backend: one FastAPI app over the three modules.

    0. fire events + lifecycle   /events...            (fire_events + integration)
    1. pre-fire risk             /meta /dates /risk... /static /point   (fire_engine, original routes)
    2. burn severity             /severity...          (burn_severity)
    3. post-fire recovery        /recovery...          (post_fire_recovery)

Run:  uvicorn api.main:app --reload      (docs at /docs)"""
import os
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from burn_severity import SeverityModels
from fire_engine.config import load_config
from fire_events import EventNotFound, list_events
from post_fire_recovery.rasters import LayerNotFound

from . import routes_events, routes_recovery, routes_risk, routes_severity
from .risk_service import RiskService


def create_app(cfg=None):
    cfg = cfg or load_config(workdir=os.environ.get("FIRE_WORKDIR"))
    app = FastAPI(title="TUNIFIRE - Jendouba wildfire backend", version="1.0",
                  description="Pre-fire risk, burn severity and post-fire recovery for Jendouba (Tunisia), "
                              "linked through the major fire events.")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    risk = RiskService(cfg)
    models = SeverityModels(cfg)
    app.state.cfg, app.state.risk, app.state.models = cfg, risk, models

    @app.exception_handler(EventNotFound)
    def _unknown_event(request: Request, exc: EventNotFound):
        names = [e["name"] for e in list_events(cfg)]
        return JSONResponse(status_code=404, content={"detail": f"unknown event '{exc.args[0]}'", "events": names})

    @app.exception_handler(LayerNotFound)
    def _unknown_layer(request: Request, exc: LayerNotFound):
        return JSONResponse(status_code=404, content={"detail": f"layer not available: {exc.args[0]}"})

    @app.exception_handler(FileNotFoundError)
    def _missing_data(request: Request, exc: FileNotFoundError):
        return JSONResponse(status_code=503, content={"detail": f"required data file missing: {exc}"})

    @app.get("/health", tags=["system"])
    def health():
        return {"status": "ok"}

    app.include_router(routes_events.build_router(cfg, risk))
    app.include_router(routes_risk.build_router(cfg, risk))
    app.include_router(routes_severity.build_router(cfg, models))
    app.include_router(routes_recovery.build_router(cfg))

    # Web platform: static UI in frontend/, served at /app/ ("/" redirects there). Additive; API routes unchanged.
    frontend = Path(__file__).resolve().parent.parent / "frontend"
    if frontend.is_dir():
        app.mount("/app", StaticFiles(directory=frontend, html=True), name="frontend")

        @app.get("/", include_in_schema=False)
        def home():
            return RedirectResponse("/app/")
    return app


app = create_app()
