"""NASA FIRMS hotspots for the governorate -> data/external/firms.csv
Free MAP_KEY (instant, by e-mail): https://firms.modaps.eosdis.nasa.gov/api/map_key/
   python scripts/download_firms.py --map-key XXXX --start 2016-01-01 --end 2025-11-30
Untested from the authoring sandbox (no network). Manual alternative: FIRMS 'Archive Download' with a custom area,
CSV format, save as data/external/firms.csv (columns latitude, longitude, acq_date, confidence)."""
import argparse, io, sys, time
from datetime import date, timedelta
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
import requests

from fire_engine.config import load_config, p
from fire_engine.static import make_grid

ap = argparse.ArgumentParser()
ap.add_argument("--map-key", required=True)
ap.add_argument("--start", required=True)
ap.add_argument("--end", required=True)
ap.add_argument("--source", default="VIIRS_SNPP_SP", help="VIIRS_SNPP_SP (2012+), VIIRS_NOAA20_SP (2018+), MODIS_SP (2000+)")
a = ap.parse_args()
cfg = load_config()
w, s, e, n = make_grid(cfg).lonlat_bounds()
frames, d, end = [], date.fromisoformat(a.start), date.fromisoformat(a.end)
while d <= end:
    url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{a.map_key}/{a.source}/{w:.3f},{s:.3f},{e:.3f},{n:.3f}/5/{d.isoformat()}"
    r = requests.get(url, timeout=60)
    if r.ok and r.text.startswith("latitude"):
        frames.append(pd.read_csv(io.StringIO(r.text)))
    elif not r.ok:
        print("HTTP", r.status_code, "on", d, r.text[:100])
    d += timedelta(days=5)
    time.sleep(0.2)
df = pd.concat(frames, ignore_index=True).drop_duplicates() if frames else pd.DataFrame()
out = p(cfg, cfg["firms_csv"])
out.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out, index=False)
print(len(df), "hotspots ->", out)
