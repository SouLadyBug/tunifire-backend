"""indices_evolution.csv: zonal means inside each burn scar, from the pre-fire baseline to 2026."""
from functools import lru_cache

import pandas as pd

from fire_engine.config import p

INDEX_COLUMNS = ["NBR", "NBR2", "NDMI", "NDVI", "BAIS2", "RBR", "RdNBR", "dNBR", "dNBR2", "dNDMI", "dNDVI",
                 "dBAIS2", "RI", "RI_corrected", "tree_pct", "valid_pct"]


@lru_cache(maxsize=4)
def _indices(path):
    return pd.read_csv(path)


def _num(v):
    return None if pd.isna(v) else round(float(v), 4)


def trajectory(cfg, event):
    """Ordered rows: baseline, post-fire (year 0), then one recovery row per year."""
    df = _indices(str(p(cfg, cfg["recovery"]["indices_csv"])))
    df = df[df["event_name"] == event]
    rows = []
    for _, r in df.iterrows():
        rows.append({"period": r["period"], "year": None if pd.isna(r["year"]) else int(r["year"]),
                     "years_since_fire": None if pd.isna(r["years_since_fire"]) else int(r["years_since_fire"]),
                     **{c: _num(r[c]) for c in INDEX_COLUMNS if c in r}})
    return {"event": event, "area_ha": _num(df["area_ha"].iloc[0]) if len(df) else None, "series": rows}


def recovery_summary(cfg, event, ri_target=0.8):
    """Compact numbers for dashboards: initial severity, latest Recovery Index, years to reach `ri_target`."""
    t = trajectory(cfg, event)
    s = t["series"]
    if not s:
        return None
    base = next((r for r in s if r["period"] == "baseline"), None)
    post = next((r for r in s if r["period"] == "post-fire"), None)
    rec = [r for r in s if r["period"] == "recovery"]
    latest = rec[-1] if rec else post
    reached = next((r for r in rec if r["RI"] is not None and r["RI"] >= ri_target), None)
    return {"area_ha": t["area_ha"],
            "baseline_nbr": base and base["NBR"], "baseline_ndvi": base and base["NDVI"],
            "postfire_dnbr": post and post["dNBR"], "postfire_nbr": post and post["NBR"],
            "latest_year": latest and latest["year"], "latest_ri": latest and latest["RI"],
            "latest_ri_corrected": latest and latest["RI_corrected"], "latest_dnbr": latest and latest["dNBR"],
            "latest_tree_pct": latest and latest["tree_pct"],
            "ri_target": ri_target, "years_to_ri_target": reached["years_since_fire"] if reached else None}
