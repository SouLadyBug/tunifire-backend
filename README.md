# TUNIFIRE: Jendouba wildfire backend

One FastAPI backend that brings together the three parts of the GIS Applications project and links them through the major fire events:

| # | Module | Question it answers | Origin |
|---|---|---|---|
| 1 | `fire_engine/` | **Before**: where and when is fire likely? (static susceptibility × daily Fire Weather Index) | fire-risk-engine repository |
| 2 | `burn_severity/` | **During**: how badly did it burn? (RF / XGBoost dNBR regression + 4-class severity) | burn-severity results (`results/`) |
| 3 | `post_fire_recovery/` | **After**: how is the vegetation recovering? (Landsat NBR rasters, yearly indices, Recovery Index) | recovery results (`Recovery_Part1/`) |
| 0 | `fire_events/` + `integration/` | Which fires, and how do the three views of each fire connect? | ST-DBSCAN clustering (`jendouba_clusters/`) + new integration layer |

```text
            FIRMS hotspots (data/external/firms.csv, one shared copy)
                 │                                 │
    risk engine clips to Jendouba         ST-DBSCAN clustering ──► 5 selected events  (data/events/)
                 │                                 │  event name = join key for every module
                 ▼                                 ▼
   1. pre-fire risk  ◄──── /events/{e}/lifecycle ────►  2. burn severity  ───►  3. recovery
   30 m grid, EPSG:32632       (integration/)          6 000 sample pixels      30 m NBR rasters, EPSG:32632
   static S + daily FWI                                 RF + XGBoost models      yearly indices 2017/2021 → 2026
```

The three parts already form one pipeline: the severity models were trained on the clustering output (`firms_selected_points.csv`), and the clustering ran on the same FIRMS archive the risk engine uses. The recovery rasters sit on the **same 30 m UTM 32N lattice** as the risk grid, so risk and recovery overlay pixel for pixel with no resampling.

## Project structure

```text
api/
  main.py               create_app(): one app, four routers, shared error handling
  risk_service.py       pre-fire risk state (grid, susceptibility, FWI cache, hotspots), shared by all routers
  routes_risk.py        1. pre-fire risk routes (original paths and responses, unchanged)
  routes_events.py      0. events, lifecycle, risk-vs-severity
  routes_severity.py    2. burn severity
  routes_recovery.py    3. post-fire recovery
fire_engine/            1. risk engine (unchanged)
fire_events/            0. event catalog read from the clustering outputs
burn_severity/          2. model wrapper (models.py) + stored outputs (samples.py)
post_fire_recovery/     3. index trajectories (indices.py) + NBR/dNBR rasters, PNG overlays, burn scar (rasters.py)
integration/            cross-module logic: lifecycle, study-area coverage, risk vs severity
config/config.yaml      one config for every module (paths + parameters)
data/
  raw/JENDOUBADATA/     shapefiles (risk engine)
  processed/            DEM, land cover, FWI cache (risk engine)
  external/firms.csv    NASA FIRMS hotspots (shared)
  events/               clustering outputs: events_selected.csv, clusters_all.csv, firms_selected_points.csv
  severity/             trained_models.joblib, postfire_predictions.geojson, held-out predictions, metrics
  recovery/             indices_evolution.csv, rasters/<event>_NBR_<prefire_baseline|postfire_YYYY|year_YYYY>.tif
docs/recovery_methodology.pdf   recovery team's method write-up
scripts/                run_all.py (build risk outputs), check_data.py (verify inputs), download/prepare scripts
tests/                  test_smoke.py (synthetic, risk engine), test_integration.py (real data, all modules)
outputs/                generated (git-ignored): risk maps, calendar, recovery PNG/derived TIF cache
frontend_example/       optional Streamlit client for the risk routes (personal testing tool)
```

## Setup

Python 3.10–3.13.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python scripts/check_data.py         # every input should say [ok]
```

`scikit-learn` is pinned to **1.6.1** because `trained_models.joblib` was saved with that version. Other versions log `InconsistentVersionWarning` and are not guaranteed to give the same predictions.

`data/severity/trained_models.joblib` is 81 MB. That is under GitHub's 100 MB hard limit (it triggers a size warning above 50 MB), so it is committed as a regular file. If the models grow past 100 MB, move them to Git LFS (`git lfs track "*.joblib"`).

## Build and run

```bash
python scripts/run_all.py            # static susceptibility + one risk map per fire date (needs internet for weather)
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Interactive docs: `http://localhost:8000/docs` (routes are grouped 0–3).

- `run_all.py` is only needed for the risk calendar (`/dates`). Every other route works as soon as `outputs/static/susceptibility.tif` exists (`python scripts/run_all.py --years 2021` is a quick way to build it).
- The shipped FWI cache covers **2021–2025**. A risk request for another year (for example the 2017 events) fetches that season from Open-Meteo on first use, then caches it. Without internet that part returns `502`; the lifecycle route still answers and marks `fire_day_risk.available = false`. After a failed fetch the backend waits 10 minutes before retrying that year (`RiskService.weather_retry_after_s`).
- The burn-severity models load on the first `/severity/predict` call (~1 s).
- Recovery PNG overlays and derived dNBR GeoTIFFs are rendered on first request and cached in `outputs/recovery/`.

Tests (offline, about 10 s):

```bash
pytest -q
```

## Web platform (user interface)

Once the server is running, open **`http://localhost:8000/`**. It redirects to `/app/`, a map-based interface in `frontend/index.html` (plain HTML/JS with Leaflet, no build step). Pick a fire event to see its burn severity, burn scar and hotspots on the map, plus plain-language Before / During / After panels (pre-fire susceptibility, burn severity, vegetation recovery). Click the map for values at a point. The API docs stay at `/docs`. The same page works on a deployed instance (see "Deploy online"), and `?api=https://host` points it at another backend.

## Deploy online (Docker)

The included `Dockerfile` installs the dependencies, builds the risk outputs and starts the API.

- **Render:** New → Web Service → connect this repo → Runtime: Docker → Free plan. Open `https://<your-service>.onrender.com/docs`.
- **Local Docker:** `docker build -t tunifire . && docker run -p 8000:8000 tunifire`.

Free tiers sleep when idle (first request can take about a minute) and may have limited memory for the 81 MB model file.

## API

All event routes accept the full event name (`Event04_20210811`), the short name (`Event04`, `event04`) or the rank (`4`).

### 0. Fire events and lifecycle

| Route | Response |
|---|---|
| `GET /events` | The 5 selected events: dates, duration, hotspot count, FRP, centre, bbox |
| `GET /events/clusters?status=` | All ST-DBSCAN clusters as GeoJSON points (`selected`, `significant, not selected`, `insignificant`) |
| `GET /events/{event}` | One event + `study_area_coverage` (share inside the risk engine's Jendouba polygon) |
| `GET /events/{event}/hotspots` | GeoJSON FIRMS points of the event |
| `GET /events/{event}/burn-scar` | Derived burn-scar polygon (GeoJSON, EPSG:4326) with area |
| `GET /events/{event}/lifecycle?include_daily=true` | **Pre-fire risk → severity → recovery** in one response, with links to the map layers |
| `GET /events/{event}/prefire-risk` | Susceptibility over the scar and at the hotspots, plus fire-day weather risk |
| `GET /events/risk-vs-severity`, `GET /events/{event}/risk-vs-severity` | Susceptibility at the severity sample pixels by observed severity class + Spearman ρ(S, dNBR) |

### 1. Pre-fire risk (unchanged from fire-risk-engine)

| Route | Response |
|---|---|
| `GET /health` | `{"status": "ok"}` |
| `GET /meta` | Risk classes, colours, breaks, FWI parameters, AHP weights, CR, grid |
| `GET /dates?year=` | Calendar of fire dates with hotspot count, mean FWI, share in High/Very High |
| `GET /risk/{date}/stats` | Daily FWI, class areas, map bounds, hotspot summary |
| `GET /risk/{date}/map.png` | Web-Mercator PNG overlay |
| `GET /risk/{date}/risk.tif?kind=index\|class` | GeoTIFF |
| `GET /risk/{date}/hotspots` | GeoJSON hotspots with the risk class under each |
| `GET /static/map.png` | Weather-independent susceptibility overlay |
| `GET /point?date=&lat=&lon=` | Risk class, index and susceptibility at a point |

### 2. Burn severity

| Route | Response |
|---|---|
| `GET /severity/meta` | Predictors, class thresholds, Leave-One-Event-Out metrics, feature importance |
| `GET /severity/samples?event=&model=RandomForest\|XGBoost&severity_class=&limit=` | GeoJSON sample pixels: observed dNBR/class, predicted dNBR/class, predictor values |
| `GET /severity/held-out?event=` | LOEO R², RMSE, MAE, accuracy (overall or for one held-out event) |
| `GET /severity/events/{event}` | Observed vs predicted class distribution + held-out scores for the event |
| `POST /severity/predict` | Body `{"samples": [{dBAIS2, dTAI, NDVI_pre, NDMI_pre, dNDVI, dNDMI}, ...], "models": ["RandomForest","XGBoost"]}` → dNBR, class, class probabilities per model |

### 3. Post-fire recovery

| Route | Response |
|---|---|
| `GET /recovery/{event}/trajectory` | Yearly NBR, NDVI, NDMI, dNBR, RBR, RdNBR, RI, RI_corrected, tree_pct from baseline to 2026 |
| `GET /recovery/{event}/summary?ri_target=0.8` | Initial severity, latest RI, years to reach the RI target |
| `GET /recovery/{event}/layers` | Available layers + their PNG/TIF URLs + Leaflet bounds |
| `GET /recovery/{event}/{layer}.png` / `.tif` | `prefire`, `postfire`, `latest` (NBR) or `dnbr_postfire`, `dnbr_latest` (derived, ×1000) |
| `GET /recovery/{event}/point?lat=&lon=` | Every layer's value at a point |

### Frontend flow

1. `GET /events`: list the fires; zoom to `bbox`.
2. `GET /events/{e}/lifecycle`: dashboard numbers for the three phases.
3. Map layers: `/risk/{start_date}/map.png` (bounds from `/risk/{date}/stats`), `/recovery/{e}/dnbr_postfire.png` and `latest.png` (bounds from `/recovery/{e}/layers`), `/events/{e}/burn-scar`, `/events/{e}/hotspots`, `/severity/samples?event={e}`.
4. Charts: `/recovery/{e}/trajectory` (recovery curves), `/severity/events/{e}` (class distribution), `/events/risk-vs-severity`.
5. `/dates` + `/risk/{date}/...` for the governorate-wide daily risk calendar.

Errors: `404` unknown event, layer, date outside the weather season or point outside the grid · `422` invalid parameter or predictor body · `502` weather fetch failed · `503` required data or build output missing.

## Integration decisions

- **Event name as the join key.** It already appears unchanged in the clustering, severity and recovery outputs. `fire_events` reads the clustering CSVs and doesn't recompute anything.
- **Results integrated as delivered.** The burn-severity and recovery parts came as outputs with no source code. Their files are served as is and the trained models are loaded for live predictions. Nothing is retrained or recomputed, and a test checks that the loaded models reproduce the stored predictions exactly.
- **One FIRMS file.** The clustering input is the risk engine's `data/external/firms.csv` (5,521 of its 5,525 detections match exactly; 4 detections are absent from the clustering file, 2 of them on 2017-07-31 near Event05), so the duplicate `firms_all_points_clustered.csv` was not imported. Worth asking the recovery team whether those 4 points were filtered on purpose.
- **One config, one grid.** New settings live in `config/config.yaml` next to the risk engine's. All modules use EPSG:32632; the recovery rasters were verified to sit on the risk grid's 30 m lattice (`test_recovery_rasters_share_the_risk_grid_lattice`).
- **The risk engine itself is unchanged.** Its API logic moved from a closure in `api/main.py` into `api/risk_service.py` so the other routers can reuse it. Its 9 routes keep the same paths and responses, and the original tests pass. One addition: a failed weather fetch is remembered for 10 minutes instead of repeating 5 retries (~75 s) on every request.
- **Derived layers.** The recovery team delivered NBR rasters, so dNBR = (pre − post) × 1000 is computed on request. The burn-scar polygon uses dNBR ≥ 270 (the severity team's "Moderate" break) and keeps only patches near the event's own hotspots. It's a map aid: the official scar area remains `indices_evolution.csv: area_ha`, and the derived polygon is 1.1–1.6× larger (the original delineation also masked water and non-forest, which can't be reproduced without its code).

## Known issues and open questions

1. **Three of the five events lie mostly outside Jendouba.** Checked against the risk engine's `administration.shp`, the share of hotspots inside the governorate is: Event01 0%, Event02 0%, Event03 0%, Event04 100%, Event05 13%. The centres of Event01 and Event03 are 10–13 km west of the boundary near Ghardimaou, which points to the Algerian side of the border. The clustering wasn't clipped to the governorate, while the risk engine is. The API reports this per event (`study_area_coverage`), and pre-fire risk statistics cover only the inside part. Resolving it means either re-selecting events inside Jendouba or extending the risk engine's study area (which would need road and village data for the extra area).
2. **Weather for 2017.** The FWI cache starts in 2021. The first run with internet fetches 2017 automatically; commit the updated `data/processed/fwi_store.npz` so others don't need to.
3. **Severity metrics are very high (R² ≈ 0.997).** The target dNBR and the predictors (dNDMI, dBAIS2, …) are both pre/post differences from the same Sentinel-2 scenes, as the team's own `scientific_caveat` notes. `/severity/samples` returns in-sample predictions; `/severity/held-out` gives the Leave-One-Event-Out scores.
4. **Different sensors.** Severity dNBR comes from Sentinel-2 and recovery dNBR from Landsat 8/9, so their values are comparable in trend but not identical.
5. **The PNG previews from the recovery folder weren't imported.** The backend renders all overlays from the GeoTIFFs.

## Pre-fire risk data preparation (fire-risk-engine)

The repository includes local Jendouba raw shapefiles and generated raster/cache files. The real-data preparation workflow is:

1. Prepare the DEM and land-cover rasters.
2. Download FIRMS hotspots.
3. Build static susceptibility and daily risk maps.
4. Start FastAPI.

#### 1. Prepare real rasters

`scripts/prepare_rasters.py`:

- Reads the Jendouba administrative boundary and creates the 30 m reference grid configured in `config/config.yaml`.
- Downloads and warps Copernicus GLO-30 DEM tiles from the public Copernicus DEM AWS bucket.
- Downloads and warps ESA WorldCover 2021 v200 land-cover tiles from the ESA WorldCover AWS bucket.
- Writes aligned rasters to:
  - `data/processed/dem.tif`
  - `data/processed/landcover.tif`

Run it with internet access:

```bash
python scripts/prepare_rasters.py
```

The script requires an available internet connection and will report a missing-tile or tile-access failure if its source URLs are unavailable.

#### 2. Download FIRMS hotspots

`scripts/download_firms.py` uses a NASA FIRMS MAP_KEY and an area bounded by the Jendouba reference grid.

```bash
python scripts/download_firms.py \
  --map-key YOUR_MAP_KEY \
  --source VIIRS_SNPP_SP \
  --start 2016-01-01 \
  --end 2025-11-30
```

The default source is `VIIRS_SNPP_SP`. The script also accepts `VIIRS_NOAA20_SP` or `MODIS_SP`. It downloads data in five-day requests and writes `data/external/firms.csv` with FIRMS response columns.

Manual alternative: download an FIRMS archive export with a custom area and CSV format, and save it as `data/external/firms.csv`. It must contain `latitude`, `longitude`, `acq_date`, and `confidence`.

#### 3. Build the engine

```bash
python scripts/run_all.py
```

Useful options:

```bash
python scripts/run_all.py --years 2021 2022 2023
python scripts/run_all.py --max-dates 50
python scripts/run_all.py --skip-static
```

The build:

1. Creates static susceptibility outputs.
2. Filters FIRMS detections inside the governorate and within the configured weather season.
3. Fetches or loads Open-Meteo archive weather for each required year.
4. Computes FWI on a 3x3 lattice and builds daily raster and PNG outputs.
5. Writes `outputs/calendar.json`.

Without `--years`, the pipeline uses all years present in the filtered FIRMS dates.

#### 4. Start FastAPI (see "Build and run" above)

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Interactive documentation is available at `http://localhost:8000/docs`.

## Pre-fire risk methodology (fire-risk-engine)

### Static susceptibility

Six factors are reclassified to scores from 1 to 5:

- Fuel: ESA WorldCover 2021 classes
- Slope: calculated from the prepared DEM
- Aspect: southwest-facing slopes receive the highest score
- Road density: road raster smoothed over a 1 km window
- Distance to villages
- Distance to cropland

The AHP pairwise matrix in `config/config.yaml` derives weights. The implementation computes principal eigenvector weights and a consistency ratio using the six-factor random-index value.

For raster normalization, the weighted 1-5 raw susceptibility is clipped to the range from its 1st to 99th percentile and normalized to 0-1. Pixels outside burnable areas or the modelled area are set to `NaN`/nodata.

### Daily weather risk

The FWI is calculated from noon temperature and relative humidity, wind speed and daily precipitation. Open-Meteo archive data are requested for a 3x3 lattice over the study area.

The daily multiplier is:

```text
floor + (1 - floor) x min(FWI / fwi_ref, 1)
floor = 0.2
fwi_ref = 40
```

The FWI lattice is bilinearly interpolated onto the reference grid. The static susceptibility is multiplied by this field, then absolute `0.2`, `0.4`, `0.6`, and `0.8` thresholds classify the result into classes 1-5.

Class names are Very Low, Low, Moderate, High, and Very High.

## Pre-fire risk limitations (fire-risk-engine)

- The susceptibility model uses fixed expert-derived factor thresholds and AHP weights; these should be reported and validated with additional analysis before operational use.
- FIRMS detections indicate observed heat signatures, not confirmed wildfire perimeters or fire spread. Confidence filtering and governorate clipping do not remove every possible non-wildfire source.
- Daily weather is spatially represented by 3x3 lattice points and interpolated over the grid.
- FWI is evaluated on the dates and area covered by the configured weather provider and season.
- This implementation does not provide fire-spread modelling, damage prediction or an operational safety forecast.
- Weather and raster preparation require network access for real-data refreshes.

## Synthetic test data

`tests/test_smoke.py` and `python scripts/make_fixtures.py` use synthetic data for development only. `make_fixtures.py` **overwrites** the real DEM, land-cover and FIRMS files at the configured paths. Never use it in this project folder for results.

