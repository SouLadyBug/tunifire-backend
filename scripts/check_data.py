"""python scripts/check_data.py
Checks that every module's input data is present and consistent, and reports what still needs building.
Exit code 1 if a required input is missing."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fire_engine.config import load_config, p

cfg = load_config()
ok = True


def check(label, path, required=True):
    global ok
    exists = p(cfg, path).exists()
    ok &= exists or not required
    print(f"  [{'ok' if exists else ('MISSING' if required else 'not built')}] {label}: {path}")


print("1. pre-fire risk (fire_engine)")
sh = cfg["shapefiles"]
for k in ("admin", "roads", "villages"):
    check(k, f"{sh['dir']}/{sh[k]}")
check("DEM", cfg["rasters"]["dem"])
check("land cover", cfg["rasters"]["landcover"])
check("FIRMS", cfg["firms_csv"])
check("FWI cache", cfg["weather"]["cache"], required=False)
check("static susceptibility", "outputs/static/susceptibility.tif", required=False)
check("calendar", "outputs/calendar.json", required=False)

print("0. fire events (clustering)")
for k in ("selected_csv", "clusters_csv", "points_csv"):
    check(k, cfg["events"][k])

print("2. burn severity")
for k in ("models", "predictions_geojson", "held_out_csv", "metrics_json", "feature_importance_csv"):
    check(k, cfg["severity"][k])

print("3. post-fire recovery")
check("indices", cfg["recovery"]["indices_csv"])
if ok:
    from fire_events import list_events
    from post_fire_recovery import list_layers
    for e in list_events(cfg):
        layers = [l["layer"] for l in list_layers(cfg, e["name"])]
        full = len(layers) == 5
        ok &= full
        print(f"  [{'ok' if full else 'INCOMPLETE'}] {e['name']} rasters: {layers}")

if not p(cfg, "outputs/static/susceptibility.tif").exists():
    print("\nNext: python scripts/run_all.py   (builds static susceptibility + daily risk maps)")
print("\nall required inputs present" if ok else "\nsome required inputs are missing")
sys.exit(0 if ok else 1)
