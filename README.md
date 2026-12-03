# Smart Farming & Agricultural Input Analytics

An end-to-end **Agricultural & Commodity Supply-Chain Analytics** project covering data standardization, SQL quality auditing, leak-free holdout ML benchmarking, executive Excel & chart reporting, and AI output verification.

---

## Project Architecture

```text
smart farming recommendation system/
├── data/
│   ├── raw/
│   │   └── Crop and fertilizer dataset.csv      # Raw 4,513-row agronomic dataset
│   └── processed/
│       └── smart_farming_cleaned.csv            # Standardized CSV with derived NPK & outlier flags
├── sql/
│   ├── schema.sql                               # Star-like SQLite/ANSI schema (dims, fact, audit log)
│   └── analytics_queries.sql                    # Whitespace/range/dup audits + window functions
├── src/
│   ├── data_cleaning.py                         # Standardization, IQR/Z-score audit, SQLite loader
│   ├── forecasting_experiment.py                # Sequential vs. Stratified 80/20 holdout benchmark
│   ├── export_excel_and_charts.py               # High-res PNG charts + formatted 5-sheet Excel workbook
│   └── app.py                                   # Lightweight Streamlit dashboard
├── reports/
│   ├── data_quality_audit.md                    # Exact before/after counts & SQL audit checks
│   ├── experiment_log.md                        # Full holdout metrics, seed & leakage controls
│   ├── experiment_metrics.json                  # Machine-readable benchmark results
│   ├── weekly_market_note.md                    # Weekly Agricultural & Supply Note (CFCO-style)
│   ├── ai_verification_log.md                   # Audit log verifying every claim & flagging discrepancies
│   ├── smart_farming_analysis.xlsx              # 5-sheet formatted Excel workbook
│   └── figures/                                 # Publication-grade exploratory & model charts
├── tests/
│   └── test_pipeline.py                         # pytest invariants for cleaning, SQL, and ML metrics
├── models/                                      # Serialized best stratified pipelines (.joblib)
├── notebooks/                                   # Preserved legacy notebook
├── docs/                                        # Preserved project presentation
├── requirements.txt
└── .gitignore
```

---

## Verified Results (Directly Observed from Pipeline Runs)

### 1. Data Quality & SQL Standardization (`src/data_cleaning.py` + `sql/analytics_queries.sql`)
- **Records:** `4,513` raw rows -> `4,513` standardized rows (`0` nulls, `0` exact duplicates).
- **Whitespace Standardization:** Fixed **480** rows with trailing whitespace (`'Red '` -> `'Red'`), consolidating `soil_color` from 7 fragmented strings to **6** canonical categories.
- **Outlier Audit:** Flagged **504** IQR outlier rows (11.17%) and **18** Z-score (`|z| > 3`) outlier rows (retained as valid high-input Sugarcane/Grapes regimes).
- **SQL Window & Aggregation Insights:**
  - **Top 3 Fertilizers:** `Urea` (30.22%, n=1,364), `DAP` (14.78%, n=667), `MOP` (12.65%, n=571) = **57.66%** cumulative demand.
  - **5 Districts Covered:** `Kolhapur` (1,430), `Satara` (1,000), `Sangli` (897), `Solapur` (707), `Pune` (479).

### 2. Holdout ML Benchmark (`src/forecasting_experiment.py`, `random_state=42`, Zero Leakage)
All preprocessing (`StandardScaler` + `OneHotEncoder`) is fit **exclusively on training data** inside a `Pipeline`.

| Target | Holdout Regime | Best Model | Accuracy | Macro F1 | Weighted F1 | Baseline (`Dummy`) Acc |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **Crop Suitability** (16 classes) | Stratified 80/20 | **SVM (RBF Kernel)** | **0.9967** | **0.9916** | **0.9967** | 0.2237 |
| **Crop Suitability** (16 classes) | Sequential 80/20 (unshuffled) | **SVM (RBF Kernel)** | 0.5006 | 0.2537 | 0.4744 | 0.2713 |
| **Fertilizer** (19 classes) | Stratified 80/20 | **KNN (k=5, distance)** | **0.8361** | **0.7865** | **0.8372** | 0.3023 |
| **Fertilizer** (19 classes) | Sequential 80/20 (unshuffled) | **Logistic Regression** | 0.3998 | 0.1614 | 0.3305 | 0.3112 |

> **Key Analytical Finding:** Comparing `sequential_80_20` against `stratified_80_20` exposes strong regional/batch ordering in the raw CSV, demonstrating why unshuffled holdout checks are critical to detect out-of-distribution shift.

---

## Key Deliverables & Previews
- **Weekly Market Note:** [reports/weekly_market_note.md](reports/weekly_market_note.md)
- **Data Quality Audit:** [reports/data_quality_audit.md](reports/data_quality_audit.md)
- **Experiment Log:** [reports/experiment_log.md](reports/experiment_log.md)
- **AI Verification Log:** [reports/ai_verification_log.md](reports/ai_verification_log.md)
- **Formatted Excel Workbook:** [reports/smart_farming_analysis.xlsx](reports/smart_farming_analysis.xlsx)
- **Charts:**
  - [District Crop Distribution](reports/figures/district_crop_distribution.png)
  - [NPK Profile by Crop](reports/figures/npk_profile_by_crop.png)
  - [Rainfall vs. Temperature Outliers](reports/figures/rainfall_vs_temperature_outliers.png)
  - [Model Holdout Comparison](reports/figures/model_holdout_comparison.png)

---

## Reproduce Locally

```bash
pip install -r requirements.txt

# 1. Clean data, build SQLite DB, run SQL audits & generate data_quality_audit.md
python -m src.data_cleaning

# 2. Run leak-free holdout experiments & generate experiment_log.md
python -m src.forecasting_experiment

# 3. Export high-res charts & formatted 5-sheet Excel workbook
python -m src.export_excel_and_charts

# 4. Run unit & integration tests
python -m pytest -v

# 5. (Optional) Launch interactive Streamlit dashboard
streamlit run src/app.py
```
