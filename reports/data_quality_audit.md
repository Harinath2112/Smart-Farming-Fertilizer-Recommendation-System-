# Data Quality & Standardization Audit Report

**Audit Date (ISO):** `2026-12-03`  
**Source File:** `data/raw/Crop and fertilizer dataset.csv`  
**Output File:** `data/processed/smart_farming_cleaned.csv`  

## 1. Summary Metrics (Before vs. After Cleaning)

| Check | Observed Value | Handling / Status |
| --- | ---: | --- |
| Raw row count | 4,513 | Preserved in `data/raw/` |
| Cleaned row count | 4,513 | Written to `data/processed/` & SQLite |
| Missing (NULL) cells | 0 | Verified 0 nulls |
| Exact duplicate rows removed | 0 | Checked after dropping `Link` |
| Whitespace values standardized | 480 | Stripped trailing spaces (`'Red '` -> `'Red'`) |
| IQR outlier rows flagged | 504 | Flagged (retained for agronomic validity) |
| Z-score (|z| > 3) outlier rows flagged | 18 | Flagged (retained for agronomic validity) |

## 2. SQL Integrity Verification (`sql/analytics_queries.sql`)

- `check_standardization_whitespace`: **0** non-trimmed rows remaining.
- `check_agronomic_range_violations`: **0** range violations remaining.
- `check_exact_duplicates`: **0** duplicate groups remaining.

## 3. IQR Outlier Fences Applied

| Feature | Lower Fence | Upper Fence |
| --- | ---: | ---: |
| `nitrogen` | -37.5 | 222.5 |
| `phosphorus` | 2.5 | 102.5 |
| `potassium` | -12.5 | 127.5 |
| `ph` | 4.5 | 8.5 |
| `rainfall_mm` | 0.0 | 1600.0 |
| `temperature_c` | 5.0 | 45.0 |

## 4. District Agronomic Profile (SQL Aggregation)

| district_name | observation_count | avg_nitrogen | avg_phosphorus | avg_potassium | avg_ph | avg_rainfall_mm | avg_temperature_c | avg_npk_total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Kolhapur | 1430 | 97.46 | 52.18 | 51.57 | 6.69 | 787.62 | 25.48 | 201.22 |
| Satara | 1000 | 93.07 | 55.67 | 78.08 | 6.53 | 903.3 | 27.13 | 226.81 |
| Sangli | 897 | 100.46 | 54.86 | 65.84 | 6.65 | 760.65 | 25.16 | 221.16 |
| Solapur | 707 | 83.93 | 54.22 | 48.98 | 7.12 | 697.88 | 25.18 | 187.14 |
| Pune | 479 | 101.65 | 57.22 | 86.62 | 6.73 | 1026.51 | 27.18 | 245.49 |

## 5. Outlier Distribution by Crop

| crop | total_rows | iqr_outlier_rows | iqr_outlier_pct | zscore_outlier_rows |
| --- | --- | --- | --- | --- |
| Sugarcane | 1010 | 420 | 41.58 | 0 |
| Grapes | 125 | 75 | 60.0 | 0 |
| Turmeric | 55 | 9 | 16.36 | 18 |
| Wheat | 859 | 0 | 0.0 | 0 |
| Cotton | 650 | 0 | 0.0 | 0 |
| Jowar | 394 | 0 | 0.0 | 0 |
| Maize | 350 | 0 | 0.0 | 0 |
| Rice | 309 | 0 | 0.0 | 0 |
| Groundnut | 177 | 0 | 0.0 | 0 |
| Tur | 126 | 0 | 0.0 | 0 |
| Ginger | 125 | 0 | 0.0 | 0 |
| Moong | 99 | 0 | 0.0 | 0 |
| Urad | 99 | 0 | 0.0 | 0 |
| Gram | 78 | 0 | 0.0 | 0 |
| Soybean | 45 | 0 | 0.0 | 0 |
| Masoor | 12 | 0 | 0.0 | 0 |
