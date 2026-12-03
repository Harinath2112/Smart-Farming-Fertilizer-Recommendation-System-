# AI-Assisted Research & Output Verification Log

**Project:** Smart Farming & Agricultural Input Analytics  
**Verification Date:** `2026-12-03`  
**Policy:** Every SQL query result, dataset count, cleaning adjustment, and model metric cited in documentation or reports was executed and verified directly against the local dataset (`data/raw/Crop and fertilizer dataset.csv`), SQLite database (`data/processed/smart_farming.db`), and Python scripts.

---

## 1. Verification Matrix

| Claim / Output | AI-Assisted Draft / Assumption | Primary Source & Verification Command | Verified Result | Status |
| --- | --- | --- | --- | --- |
| Raw dataset row & column count | Expected ~4,500 rows, 11 columns | `python -c "import pandas as pd; df = pd.read_csv('Crop and fertilizer dataset.csv'); print(df.shape)"` | `(4513, 11)` | **Verified** |
| Missing values & exact duplicates | Assumed possible nulls or duplicate rows | `src/data_cleaning.py` + `sql/analytics_queries.sql` (`check_exact_duplicates`) | `0` nulls, `0` exact duplicates | **Verified** |
| Categorical whitespace standardization | Initial inspection of `Soil_color` value counts | `src/data_cleaning.py` (`whitespace_standardized`) + SQL `check_standardization_whitespace` | **480** rows had `'Red '` (trailing space) -> standardized to `'Red'`, reducing `soil_color` from 7 to **6** canonical values | **Discrepancy Flagged & Fixed** |
| Outlier counts (IQR & Z-score) | Automated IQR (1.5×) & `|z| > 3` audit | `src/data_cleaning.py` + `reports/data_quality_audit.md` | **504** IQR outlier rows; **18** Z-score outlier rows (retained as valid agronomic extremes) | **Verified** |
| Legacy notebook task type (`Fertilizer`) | `notebooks/legacy_smart_farming.ipynb` logged `Task type: regression` | Inspected `jupyter.ipynb` line 130 (`df[TARGET_COL].dtype == object`) under Pandas 3.0.1 | Pandas 3 `StringDtype` caused `dtype == object` to evaluate `False`, misclassifying `Fertilizer` (19 classes) as regression | **Discrepancy Flagged & Fixed** |
| SQL window & aggregation outputs | Drafted `sql/analytics_queries.sql` | Executed via `src/data_cleaning.py::run_sql_audits()` against `smart_farming.db` | Top 3 fertilizers: Urea (30.22%), DAP (14.78%), MOP (12.65%) = 57.66% cumulative; 5 districts verified | **Verified** |
| Tree-based ensemble execution (`sklearn.tree`) | Planned `RandomForestClassifier` & `HistGradientBoostingClassifier` | `python -m src.forecasting_experiment` on Windows Python 3.14 | Local OS Application Control blocked `sklearn/tree/_criterion.pyd`; benchmarked 6 allowed families (`Dummy`, `GaussianNB`, `LogisticRegression`, `KNN`, `SVC`, `MLPClassifier`) | **Environment Constraint Documented** |
| Holdout metrics (Crop & Fertilizer) | Stratified vs. Sequential 80/20 holdout | `python -m src.forecasting_experiment` -> `reports/experiment_metrics.json` | Crop Stratified best: **SVM (RBF)** Acc `0.9967`, Weighted F1 `0.9967`; Fertilizer Stratified best: **KNN (k=5)** Acc `0.8361`, Weighted F1 `0.8372` | **Verified** |

---

## 2. Key Lessons Applied
1. **Never trust notebook metadata blindly:** Auditing `jupyter.ipynb` revealed a silent Pandas 3 string-dtype bug that turned a 19-class classification problem into regression.
2. **Always test unshuffled vs. stratified splits:** Comparing `sequential_80_20` (50.06% Crop / 39.98% Fertilizer) against `stratified_80_20` (99.67% Crop / 83.61% Fertilizer) exposed regional/batch ordering in the raw CSV that would otherwise go unnoticed.
3. **Standardize before modeling or SQL grouping:** Without stripping trailing whitespace on `Soil_color`, `'Red'` (744) and `'Red '` (480) would have remained fragmented across SQL `GROUP BY` and one-hot encodings.
