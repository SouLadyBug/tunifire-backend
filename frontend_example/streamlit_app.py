"""Minimal client showing the integration contract (UNTESTED here: streamlit is not installed in the sandbox).
Run the API first:  uvicorn api.main:app --port 8000      then:  streamlit run frontend_example/streamlit_app.py"""
import requests
import streamlit as st
import folium
from streamlit_folium import st_folium

API = "http://localhost:8000"
st.set_page_config(layout="wide", page_title="Jendouba fire risk")
meta = requests.get(f"{API}/meta").json()
cal = requests.get(f"{API}/dates").json()
years = cal["years"]
year = st.sidebar.selectbox("Year", years, index=len(years) - 1)
entries = [e for e in cal["dates"] if e["date"].startswith(str(year))]
label = lambda e: f'{e["date"]}  |  {e["hotspots"]} hotspots  |  FWI {e["fwi_mean"]}'
sel = st.sidebar.selectbox("Fire date", entries, format_func=label)
date = sel["date"]

stats = requests.get(f"{API}/risk/{date}/stats").json()
(south, west), (north, east) = stats["bounds"]
m = folium.Map(location=[(south + north) / 2, (west + east) / 2], zoom_start=9, tiles="OpenStreetMap")
folium.raster_layers.ImageOverlay(image=f"{API}/risk/{date}/map.png", bounds=[[south, west], [north, east]], opacity=0.7).add_to(m)
for f in requests.get(f"{API}/risk/{date}/hotspots").json()["features"]:
    lon, lat = f["geometry"]["coordinates"]
    folium.CircleMarker([lat, lon], radius=4, color="black", fill=True, tooltip=f["properties"]["risk_name"]).add_to(m)
left, right = st.columns([3, 1])
with left:
    st_folium(m, height=650, width=None)
with right:
    st.subheader(date)
    hs = stats["hotspots"]
    st.metric("Mean FWI", stats["fwi_mean"])
    st.metric("Hotspots in High/Very High", f'{hs["in_high_or_very_high"]} / {hs["on_modelled_area"]}')
    st.table({k: f'{v["area_ha"]:.0f} ha' for k, v in stats["classes"].items()})
