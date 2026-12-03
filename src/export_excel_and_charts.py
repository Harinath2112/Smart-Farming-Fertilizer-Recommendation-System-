"""Generate high-resolution exploratory/model charts and a formatted Excel workbook.

Outputs:
- reports/figures/district_crop_distribution.png
- reports/figures/npk_profile_by_crop.png
- reports/figures/rainfall_vs_temperature_outliers.png
- reports/figures/model_holdout_comparison.png
- reports/smart_farming_analysis.xlsx
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
import pandas as pd

from src.data_cleaning import run_sql_audits

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_CSV_PATH = BASE_DIR / "data" / "processed" / "smart_farming_cleaned.csv"
METRICS_JSON_PATH = BASE_DIR / "reports" / "experiment_metrics.json"
FIGURES_DIR = BASE_DIR / "reports" / "figures"
EXCEL_PATH = BASE_DIR / "reports" / "smart_farming_analysis.xlsx"


def generate_charts(df: pd.DataFrame, metrics_payload: dict | None = None) -> list[Path]:
    """Generate and save 4 high-resolution PNG figures."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    saved: list[Path] = []

    # 1. District x Top 8 Crops
    top_crops = df["crop"].value_counts().head(8).index.tolist()
    pivot = (
        df[df["crop"].isin(top_crops)]
        .pivot_table(index="district_name", columns="crop", values="record_id", aggfunc="count", fill_value=0)
    )
    ax = pivot.plot(kind="bar", stacked=True, figsize=(10, 5.5), colormap="tab10", edgecolor="white")
    ax.set_title("Crop Observation Mix Across Districts (Top 8 Crops)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("District", fontsize=11)
    ax.set_ylabel("Observation Count", fontsize=11)
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Crop", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
    plt.tight_layout()
    p1 = FIGURES_DIR / "district_crop_distribution.png"
    plt.savefig(p1, dpi=300)
    plt.close()
    saved.append(p1)

    # 2. Mean N-P-K Profile for Top 8 Crops
    npk_means = (
        df[df["crop"].isin(top_crops)]
        .groupby("crop")[["nitrogen", "phosphorus", "potassium"]]
        .mean()
        .loc[top_crops]
    )
    ax = npk_means.plot(kind="bar", figsize=(10, 5.5), color=["#1b4332", "#40916c", "#95d5b2"], edgecolor="black")
    ax.set_title("Mean Soil Nutrient Profile (N-P-K) by Top 8 Crops", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Crop", fontsize=11)
    ax.set_ylabel("Mean Nutrient Level", fontsize=11)
    ax.tick_params(axis="x", rotation=20)
    ax.legend(["Nitrogen (N)", "Phosphorus (P)", "Potassium (K)"], frameon=True)
    plt.tight_layout()
    p2 = FIGURES_DIR / "npk_profile_by_crop.png"
    plt.savefig(p2, dpi=300)
    plt.close()
    saved.append(p2)

    # 3. Rainfall vs Temperature with IQR Outliers Highlighted
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    normal = df[df["is_iqr_outlier"] == 0]
    outliers = df[df["is_iqr_outlier"] == 1]
    ax.scatter(
        normal["temperature_c"],
        normal["rainfall_mm"],
        alpha=0.45,
        s=24,
        color="#2b6cb0",
        label=f"Standard Observations (n={len(normal):,})",
    )
    ax.scatter(
        outliers["temperature_c"],
        outliers["rainfall_mm"],
        alpha=0.75,
        s=36,
        color="#e53e3e",
        marker="^",
        label=f"IQR-Flagged Outliers (n={len(outliers):,})",
    )
    ax.set_title("Climate Envelope: Rainfall vs. Temperature (IQR Outlier Audit)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Temperature (°C)", fontsize=11)
    ax.set_ylabel("Rainfall (mm)", fontsize=11)
    ax.legend(frameon=True)
    plt.tight_layout()
    p3 = FIGURES_DIR / "rainfall_vs_temperature_outliers.png"
    plt.savefig(p3, dpi=300)
    plt.close()
    saved.append(p3)

    # 4. Model Holdout Comparison (Stratified 80/20)
    if metrics_payload and "results" in metrics_payload:
        res_df = pd.DataFrame(metrics_payload["results"])
        strat = res_df[res_df["split_mode"] == "stratified_80_20"]
        if not strat.empty:
            fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), sharey=True)
            for ax, target, title in zip(
                axes,
                ["crop", "fertilizer"],
                ["Crop Suitability (16 Classes)", "Fertilizer Recommendation (19 Classes)"],
            ):
                sub = strat[strat["target"] == target]
                x = np.arange(len(sub))
                width = 0.36
                ax.bar(x - width / 2, sub["accuracy"], width, label="Accuracy", color="#2c5282")
                ax.bar(x + width / 2, sub["weighted_f1"], width, label="Weighted F1", color="#38a169")
                ax.set_title(title, fontsize=11.5, fontweight="bold")
                ax.set_xticks(x)
                ax.set_xticklabels(sub["model"], rotation=22, ha="right", fontsize=9)
                ax.set_ylim(0, 1.08)
                ax.legend(frameon=True, fontsize=9)
            axes[0].set_ylabel("Score (0.0 - 1.0)", fontsize=11)
            fig.suptitle("Stratified 80/20 Holdout Performance: Baseline vs. ML Models", fontsize=13, fontweight="bold")
            plt.tight_layout()
            p4 = FIGURES_DIR / "model_holdout_comparison.png"
            plt.savefig(p4, dpi=300)
            plt.close()
            saved.append(p4)

    return saved


def style_worksheet(ws: openpyxl.worksheet.worksheet.Worksheet) -> None:
    """Apply clean header styling, freeze panes, and auto-fit column widths."""
    header_fill = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=10.5)
    ws.freeze_panes = "A2"

    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")

    for col_idx, col_cells in enumerate(ws.columns, start=1):
        max_len = 0
        for cell in col_cells[:250]:
            val = "" if cell.value is None else str(cell.value)
            max_len = max(max_len, len(val))
        ws.column_dimensions[get_column_letter(col_idx)].width = min(max(max_len + 4, 12), 42)


def write_excel_workbook(
    df: pd.DataFrame,
    sql_results: dict[str, pd.DataFrame],
    excel_path: Path = EXCEL_PATH,
) -> Path:
    """Create a multi-sheet formatted Excel workbook for stakeholders."""
    excel_path.parent.mkdir(parents=True, exist_ok=True)

    exec_summary = pd.DataFrame(
        [
            {"Metric": "Total Standardized Observations", "Value": int(len(df))},
            {"Metric": "Unique Districts", "Value": int(df["district_name"].nunique())},
            {"Metric": "Canonical Soil Types", "Value": int(df["soil_color"].nunique())},
            {"Metric": "Unique Crops", "Value": int(df["crop"].nunique())},
            {"Metric": "Unique Fertilizers", "Value": int(df["fertilizer"].nunique())},
            {"Metric": "IQR-Flagged Outlier Rows", "Value": int(df["is_iqr_outlier"].sum())},
            {"Metric": "Z-Score (|z|>3) Outlier Rows", "Value": int(df["is_zscore_outlier"].sum())},
            {"Metric": "Mean Rainfall (mm)", "Value": round(float(df["rainfall_mm"].mean()), 2)},
            {"Metric": "Mean Temperature (°C)", "Value": round(float(df["temperature_c"].mean()), 2)},
            {"Metric": "Mean Soil pH", "Value": round(float(df["ph"].mean()), 2)},
        ]
    )

    district_crop_pivot = sql_results["district_crop_rank_window"]
    fert_demand = sql_results["fertilizer_demand_cumulative_window"]
    outlier_rows = df[df["is_iqr_outlier"] == 1].copy()

    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        exec_summary.to_excel(writer, sheet_name="Executive_Summary", index=False)
        district_crop_pivot.to_excel(writer, sheet_name="District_Crop_Pivot", index=False)
        fert_demand.to_excel(writer, sheet_name="Fertilizer_Demand", index=False)
        outlier_rows.to_excel(writer, sheet_name="Outlier_Flags", index=False)
        df.to_excel(writer, sheet_name="Cleaned_Data", index=False)

        for sheet_name in writer.sheets:
            style_worksheet(writer.sheets[sheet_name])

    return excel_path


def main() -> None:
    df = pd.read_csv(PROCESSED_CSV_PATH)
    metrics_payload = (
        json.loads(METRICS_JSON_PATH.read_text(encoding="utf-8"))
        if METRICS_JSON_PATH.exists()
        else None
    )
    sql_results = run_sql_audits()

    charts = generate_charts(df, metrics_payload)
    excel_file = write_excel_workbook(df, sql_results)

    print(f"Generated {len(charts)} charts in {FIGURES_DIR}")
    print(f"Generated Excel workbook: {excel_file}")


if __name__ == "__main__":
    main()
