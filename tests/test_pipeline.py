"""Unit and integration tests for the Smart Farming analytics pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.data_cleaning import (
    RAW_DATA_PATH,
    SQLITE_DB_PATH,
    run_sql_audits,
    standardize_dataframe,
)
from src.forecasting_experiment import METRICS_JSON_PATH


def test_data_cleaning_invariants() -> None:
    raw_df = pd.read_csv(RAW_DATA_PATH)
    cleaned_df, stats = standardize_dataframe(raw_df, ingest_date="2026-12-03")

    assert stats["raw_row_count"] == 4513
    assert stats["cleaned_row_count"] == 4513
    assert stats["nulls_found"] == 0
    assert stats["duplicates_removed"] == 0
    assert stats["whitespace_standardized"] == 480

    # No leading/trailing whitespace in categorical columns
    for col in ["district_name", "soil_color", "crop", "fertilizer"]:
        assert (cleaned_df[col] == cleaned_df[col].str.strip()).all()

    # Canonical soil types reduced from 7 to 6 after stripping 'Red '
    assert cleaned_df["soil_color"].nunique() == 6

    # Derived column invariant
    assert (
        cleaned_df["npk_total"]
        == cleaned_df["nitrogen"] + cleaned_df["phosphorus"] + cleaned_df["potassium"]
    ).all()

    # Agronomic range checks
    assert cleaned_df["ph"].between(0, 14).all()
    assert (cleaned_df["rainfall_mm"] >= 0).all()
    assert (cleaned_df["nitrogen"] >= 0).all()


def test_sql_audits_pass() -> None:
    if not SQLITE_DB_PATH.exists():
        pytest.skip("SQLite DB not built yet; run python -m src.data_cleaning first.")

    results = run_sql_audits()
    expected_queries = {
        "check_standardization_whitespace",
        "check_agronomic_range_violations",
        "check_exact_duplicates",
        "outlier_summary_by_crop",
        "district_agronomic_profile",
        "district_crop_rank_window",
        "fertilizer_demand_cumulative_window",
    }
    assert expected_queries.issubset(results.keys())

    assert int(results["check_standardization_whitespace"]["non_trimmed_rows"].iloc[0]) == 0
    assert int(results["check_agronomic_range_violations"]["range_violation_rows"].iloc[0]) == 0
    assert len(results["check_exact_duplicates"]) == 0
    assert len(results["district_agronomic_profile"]) == 5
    assert len(results["fertilizer_demand_cumulative_window"]) == 19


def test_experiment_metrics_valid() -> None:
    if not METRICS_JSON_PATH.exists():
        pytest.skip("Experiment metrics not generated yet; run python -m src.forecasting_experiment first.")

    payload = json.loads(METRICS_JSON_PATH.read_text(encoding="utf-8"))
    res_df = pd.DataFrame(payload["results"])

    for target in ["crop", "fertilizer"]:
        sub = res_df[(res_df["target"] == target) & (res_df["split_mode"] == "stratified_80_20")]
        assert not sub.empty
        dummy_acc = float(sub.loc[sub["model"] == "Dummy (Most Frequent)", "accuracy"].iloc[0])
        best_acc = float(sub["accuracy"].max())
        assert best_acc > dummy_acc
