"""python scripts/run_all.py [--years 2022 2023] [--max-dates 50]
   1) static susceptibility  2) FWI store  3) one risk map per fire date  4) outputs/calendar.json"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fire_engine.config import load_config
from fire_engine.pipeline import build_calendar
from fire_engine.static import build_static

ap = argparse.ArgumentParser()
ap.add_argument("--years", nargs="*", type=int)
ap.add_argument("--max-dates", type=int)
ap.add_argument("--skip-static", action="store_true")
ap.add_argument("--synthetic-weather", action="store_true")
a = ap.parse_args()
cfg = load_config()
if a.synthetic_weather:
    cfg["weather"]["provider"] = "synthetic"
if not a.skip_static:
    _, _, meta = build_static(cfg)
    print("static done | weights:", {k: round(v, 3) for k, v in meta["weights"].items()}, "| CR:", round(meta["consistency_ratio"], 3))
cal = build_calendar(cfg, years=a.years, max_dates=a.max_dates)
print(f"{len(cal)} dated risk maps built -> outputs/calendar.json")
