"""Lightweight Streamlit dashboard for Smart Farming & Input Analytics.

Run locally with:
    streamlit run src/app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_CSV_PATH = BASE_DIR / "data" / "processed" / "smart_farming_cleaned.csv"
METRICS_JSON_PATH = BASE_DIR / "reports" / "experiment_metrics.json"

st.set_page_config(page_title="Smart Farming Analytics", layout="wide")
st.title("Smart Farming & Agricultural Input Analytics")

if not PROCESSED_CSV_PATH.exists():
    st.error("Processed dataset not found. Run `python -m src.data_cleaning` first.")
    st.stop()

df = pd.read_csv(PROCESSED_CSV_PATH)

with st.sidebar:
    st.header("Filters")
    districts = ["All"] + sorted(df["district_name"].unique().tolist())
    selected_district = st.selectbox("District", districts)
    crops = ["All"] + sorted(df["crop"].unique().tolist())
    selected_crop = st.selectbox("Crop", crops)
    exclude_outliers = st.checkbox("Exclude IQR-flagged outliers", value=False)

filtered = df.copy()
if selected_district != "All":
    filtered = filtered[filtered["district_name"] == selected_district]
if selected_crop != "All":
    filtered = filtered[filtered["crop"] == selected_crop]
if exclude_outliers:
    filtered = filtered[filtered["is_iqr_outlier"] == 0]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Observations", f"{len(filtered):,}")
col2.metric("Avg Rainfall (mm)", f"{filtered['rainfall_mm'].mean():.1f}")
col3.metric("Avg Soil pH", f"{filtered['ph'].mean():.2f}")
col4.metric("IQR Outliers", f"{int(filtered['is_iqr_outlier'].sum()):,}")

st.subheader("Crop & Fertilizer Mix")
c1, c2 = st.columns(2)
with c1:
    st.bar_chart(filtered["crop"].value_counts().head(10))
with c2:
    st.bar_chart(filtered["fertilizer"].value_counts().head(10))

if METRICS_JSON_PATH.exists():
    st.subheader("Holdout Model Benchmark (Stratified 80/20)")
    metrics = json.loads(METRICS_JSON_PATH.read_text(encoding="utf-8"))
    res_df = pd.DataFrame(metrics["results"])
    st.dataframe(res_df[res_df["split_mode"] == "stratified_80_20"], use_container_width=True)
