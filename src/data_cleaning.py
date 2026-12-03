"""Data cleaning, standardization, SQLite loading, and quality auditing.

Reads the raw Smart Farming CSV, standardizes string/numeric fields,
detects duplicates and statistical outliers (IQR & Z-score), loads the
cleaned dataset into a relational SQLite database, executes SQL audit
queries, and writes `reports/data_quality_audit.md`.
"""

from __future__ import annotations

import re
import sqlite3
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "Crop and fertilizer dataset.csv"
PROCESSED_CSV_PATH = BASE_DIR / "data" / "processed" / "smart_farming_cleaned.csv"
SQLITE_DB_PATH = BASE_DIR / "data" / "processed" / "smart_farming.db"
SCHEMA_SQL_PATH = BASE_DIR / "sql" / "schema.sql"
ANALYTICS_SQL_PATH = BASE_DIR / "sql" / "analytics_queries.sql"
AUDIT_REPORT_PATH = BASE_DIR / "reports" / "data_quality_audit.md"

NUMERIC_COLS = [
    "nitrogen",
    "phosphorus",
    "potassium",
    "ph",
    "rainfall_mm",
    "temperature_c",
]

CATEGORICAL_COLS = [
    "district_name",
    "soil_color",
    "crop",
    "fertilizer",
]


def parse_named_queries(sql_text: str) -> dict[str, str]:
    """Split a SQL file with `-- name: <query_name>` markers into a dict."""
    queries: dict[str, str] = {}
    current_name: str | None = None
    buffer: list[str] = []

    for line in sql_text.splitlines():
        match = re.match(r"^\s*--\s*name:\s*([A-Za-z0-9_]+)\s*$", line)
        if match:
            if current_name and buffer:
                queries[current_name] = "\n".join(buffer).strip()
            current_name = match.group(1)
            buffer = []
        elif current_name is not None:
            buffer.append(line)

    if current_name and buffer:
        queries[current_name] = "\n".join(buffer).strip()

    return queries


def standardize_dataframe(
    raw_df: pd.DataFrame,
    ingest_date: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean, standardize, and enrich the raw Smart Farming dataframe."""
    if ingest_date is None:
        ingest_date = date.today().isoformat()

    df = raw_df.copy()
    raw_row_count = len(df)
    nulls_found = int(df.isnull().sum().sum())

    if "Link" in df.columns:
        df = df.drop(columns=["Link"])

    rename_map = {
        "District_Name": "district_name",
        "Soil_color": "soil_color",
        "Nitrogen": "nitrogen",
        "Phosphorus": "phosphorus",
        "Potassium": "potassium",
        "pH": "ph",
        "Rainfall": "rainfall_mm",
        "Temperature": "temperature_c",
        "Crop": "crop",
        "Fertilizer": "fertilizer",
    }
    df = df.rename(columns=rename_map)

    whitespace_standardized = 0
    for col in CATEGORICAL_COLS:
        series_str = df[col].astype(str)
        cleaned = series_str.str.strip().str.replace(r"\s+", " ", regex=True)
        whitespace_standardized += int((series_str != cleaned).sum())
        df[col] = cleaned

    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(float)

    df = df.dropna().reset_index(drop=True)
    before_dedup = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    duplicates_removed = before_dedup - len(df)

    # Derived agronomic features
    df["npk_total"] = df["nitrogen"] + df["phosphorus"] + df["potassium"]
    df["n_p_ratio"] = np.round(df["nitrogen"] / np.where(df["phosphorus"] == 0, 1.0, df["phosphorus"]), 4)
    df["n_k_ratio"] = np.round(df["nitrogen"] / np.where(df["potassium"] == 0, 1.0, df["potassium"]), 4)

    # Statistical outlier detection (IQR and Z-score)
    iqr_bounds: dict[str, tuple[float, float]] = {}
    iqr_mask = pd.Series(False, index=df.index)
    z_mask = pd.Series(False, index=df.index)
    outlier_cols_list: list[list[str]] = [[] for _ in range(len(df))]

    for col in NUMERIC_COLS:
        q1 = float(df[col].quantile(0.25))
        q3 = float(df[col].quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        iqr_bounds[col] = (round(lower, 4), round(upper, 4))

        col_iqr_out = (df[col] < lower) | (df[col] > upper)
        iqr_mask = iqr_mask | col_iqr_out

        std = float(df[col].std(ddof=0))
        if std > 0:
            z_scores = (df[col] - float(df[col].mean())) / std
            col_z_out = z_scores.abs() > 3.0
            z_mask = z_mask | col_z_out
        else:
            col_z_out = pd.Series(False, index=df.index)

        for idx in df.index[col_iqr_out | col_z_out]:
            outlier_cols_list[idx].append(col)

    df["is_iqr_outlier"] = iqr_mask.astype(int)
    df["is_zscore_outlier"] = z_mask.astype(int)
    df["outlier_columns"] = [", ".join(cols) if cols else "none" for cols in outlier_cols_list]

    df.insert(0, "ingest_date", ingest_date)
    df.insert(0, "record_id", range(1, len(df) + 1))

    audit_stats = {
        "audit_date": ingest_date,
        "raw_row_count": raw_row_count,
        "cleaned_row_count": len(df),
        "duplicates_removed": duplicates_removed,
        "nulls_found": nulls_found,
        "whitespace_standardized": whitespace_standardized,
        "iqr_outlier_rows": int(df["is_iqr_outlier"].sum()),
        "zscore_outlier_rows": int(df["is_zscore_outlier"].sum()),
        "iqr_bounds": iqr_bounds,
    }
    return df, audit_stats


def load_to_sqlite(
    df: pd.DataFrame,
    audit_stats: dict[str, Any],
    db_path: Path = SQLITE_DB_PATH,
    schema_path: Path = SCHEMA_SQL_PATH,
) -> None:
    """Create the SQLite database from schema.sql and populate all tables."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    schema_sql = schema_path.read_text(encoding="utf-8")

    with sqlite3.connect(db_path) as conn:
        conn.executescript(schema_sql)

        for name in sorted(df["district_name"].unique()):
            conn.execute("INSERT INTO dim_districts (district_name) VALUES (?)", (name,))
        for soil in sorted(df["soil_color"].unique()):
            conn.execute("INSERT INTO dim_soil_types (soil_color) VALUES (?)", (soil,))
        for crop in sorted(df["crop"].unique()):
            conn.execute("INSERT INTO dim_crops (crop_name) VALUES (?)", (crop,))
        for fert in sorted(df["fertilizer"].unique()):
            conn.execute("INSERT INTO dim_fertilizers (fertilizer_name) VALUES (?)", (fert,))

        df.to_sql("fact_soil_crop_observations", conn, if_exists="append", index=False)

        conn.execute(
            """
            INSERT INTO data_quality_audit_log (
                audit_date, raw_row_count, cleaned_row_count, duplicates_removed,
                nulls_found, whitespace_standardized, iqr_outlier_rows, zscore_outlier_rows
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                audit_stats["audit_date"],
                audit_stats["raw_row_count"],
                audit_stats["cleaned_row_count"],
                audit_stats["duplicates_removed"],
                audit_stats["nulls_found"],
                audit_stats["whitespace_standardized"],
                audit_stats["iqr_outlier_rows"],
                audit_stats["zscore_outlier_rows"],
            ),
        )
        conn.commit()


def run_sql_audits(
    db_path: Path = SQLITE_DB_PATH,
    queries_path: Path = ANALYTICS_SQL_PATH,
) -> dict[str, pd.DataFrame]:
    """Execute all named queries in analytics_queries.sql and return DataFrames."""
    queries = parse_named_queries(queries_path.read_text(encoding="utf-8"))
    results: dict[str, pd.DataFrame] = {}
    with sqlite3.connect(db_path) as conn:
        for name, sql in queries.items():
            results[name] = pd.read_sql_query(sql, conn)
    return results


def df_to_markdown(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub-flavored Markdown table without tabulate."""
    headers = [str(col) for col in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in df.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(val) for val in row) + " |")
    return "\n".join(lines)


def write_audit_report(
    df: pd.DataFrame,
    audit_stats: dict[str, Any],
    sql_results: dict[str, pd.DataFrame],
    report_path: Path = AUDIT_REPORT_PATH,
) -> None:
    """Write a human-readable Markdown data quality audit report."""
    report_path.parent.mkdir(parents=True, exist_ok=True)

    non_trimmed = int(sql_results["check_standardization_whitespace"]["non_trimmed_rows"].iloc[0])
    range_violations = int(sql_results["check_agronomic_range_violations"]["range_violation_rows"].iloc[0])
    dup_groups = len(sql_results["check_exact_duplicates"])
    district_df = sql_results["district_agronomic_profile"]
    outlier_df = sql_results["outlier_summary_by_crop"]

    lines = [
        "# Data Quality & Standardization Audit Report",
        "",
        f"**Audit Date (ISO):** `{audit_stats['audit_date']}`  ",
        f"**Source File:** `data/raw/Crop and fertilizer dataset.csv`  ",
        f"**Output File:** `data/processed/smart_farming_cleaned.csv`  ",
        "",
        "## 1. Summary Metrics (Before vs. After Cleaning)",
        "",
        "| Check | Observed Value | Handling / Status |",
        "| --- | ---: | --- |",
        f"| Raw row count | {audit_stats['raw_row_count']:,} | Preserved in `data/raw/` |",
        f"| Cleaned row count | {audit_stats['cleaned_row_count']:,} | Written to `data/processed/` & SQLite |",
        f"| Missing (NULL) cells | {audit_stats['nulls_found']:,} | Verified 0 nulls |",
        f"| Exact duplicate rows removed | {audit_stats['duplicates_removed']:,} | Checked after dropping `Link` |",
        f"| Whitespace values standardized | {audit_stats['whitespace_standardized']:,} | Stripped trailing spaces (`'Red '` -> `'Red'`) |",
        f"| IQR outlier rows flagged | {audit_stats['iqr_outlier_rows']:,} | Flagged (retained for agronomic validity) |",
        f"| Z-score (|z| > 3) outlier rows flagged | {audit_stats['zscore_outlier_rows']:,} | Flagged (retained for agronomic validity) |",
        "",
        "## 2. SQL Integrity Verification (`sql/analytics_queries.sql`)",
        "",
        f"- `check_standardization_whitespace`: **{non_trimmed}** non-trimmed rows remaining.",
        f"- `check_agronomic_range_violations`: **{range_violations}** range violations remaining.",
        f"- `check_exact_duplicates`: **{dup_groups}** duplicate groups remaining.",
        "",
        "## 3. IQR Outlier Fences Applied",
        "",
        "| Feature | Lower Fence | Upper Fence |",
        "| --- | ---: | ---: |",
    ]
    for col, (low, high) in audit_stats["iqr_bounds"].items():
        lines.append(f"| `{col}` | {low} | {high} |")

    lines.extend([
        "",
        "## 4. District Agronomic Profile (SQL Aggregation)",
        "",
        df_to_markdown(district_df),
        "",
        "## 5. Outlier Distribution by Crop",
        "",
        df_to_markdown(outlier_df),
        "",
    ])

    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Run the full data cleaning, SQLite loading, and SQL audit pipeline."""
    raw_df = pd.read_csv(RAW_DATA_PATH)
    cleaned_df, audit_stats = standardize_dataframe(raw_df)

    PROCESSED_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(PROCESSED_CSV_PATH, index=False)

    load_to_sqlite(cleaned_df, audit_stats)
    sql_results = run_sql_audits()
    write_audit_report(cleaned_df, audit_stats, sql_results)

    print(
        f"Cleaned {audit_stats['raw_row_count']} -> {audit_stats['cleaned_row_count']} rows | "
        f"Whitespace fixed: {audit_stats['whitespace_standardized']} | "
        f"IQR outliers flagged: {audit_stats['iqr_outlier_rows']} | "
        f"Z-score outliers flagged: {audit_stats['zscore_outlier_rows']}"
    )


if __name__ == "__main__":
    main()
