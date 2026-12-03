# Holdout Experiment & Model Comparison Log

**Run Date (ISO):** `2026-12-03`  
**Dataset:** `data/processed/smart_farming_cleaned.csv` (4,513 rows)  
**Random Seed:** `42`  
**Sequential Cutoff Index:** First `3,610` rows (80%) train / Last `903` rows (20%) holdout  

## Methodology & Leakage Controls

- **No Data Leakage:** `StandardScaler` and `OneHotEncoder(handle_unknown='ignore')` are wrapped inside a `sklearn.pipeline.Pipeline` and fit **exclusively on the training split**.
- **Legacy Bug Fixed:** The original `jupyter.ipynb` checked `dtype == object`, which misclassified `Fertilizer` as regression under Pandas 3 string dtypes. Both `crop` (16 classes) and `fertilizer` (19 classes) are now modeled as multi-class classification.
- **Two Holdout Regimes:**
  1. `sequential_80_20`: Unshuffled index-ordered holdout (tests robustness when records arrive in district/batch order).
  2. `stratified_80_20`: Stratified 80/20 split (`random_state=42`) preserving class proportions across all 16 crops and 19 fertilizers.

## Holdout Results

| target | split_mode | train_rows | test_rows | model | accuracy | macro_f1 | weighted_f1 | weighted_precision | weighted_recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| crop | sequential_80_20 | 3610 | 903 | Dummy (Most Frequent) | 0.2713 | 0.0356 | 0.1158 | 0.0736 | 0.2713 |
| crop | sequential_80_20 | 3610 | 903 | Gaussian Naive Bayes | 0.2735 | 0.0582 | 0.1973 | 0.155 | 0.2735 |
| crop | sequential_80_20 | 3610 | 903 | Logistic Regression | 0.4009 | 0.2044 | 0.3668 | 0.3931 | 0.4009 |
| crop | sequential_80_20 | 3610 | 903 | KNN (k=5, distance) | 0.4751 | 0.2395 | 0.4671 | 0.4888 | 0.4751 |
| crop | sequential_80_20 | 3610 | 903 | SVM (RBF Kernel) | 0.5006 | 0.2537 | 0.4744 | 0.4695 | 0.5006 |
| crop | sequential_80_20 | 3610 | 903 | MLP Neural Net | 0.4873 | 0.2142 | 0.4707 | 0.4807 | 0.4873 |
| crop | stratified_80_20 | 3610 | 903 | Dummy (Most Frequent) | 0.2237 | 0.0229 | 0.0818 | 0.05 | 0.2237 |
| crop | stratified_80_20 | 3610 | 903 | Gaussian Naive Bayes | 0.5969 | 0.5084 | 0.5365 | 0.7556 | 0.5969 |
| crop | stratified_80_20 | 3610 | 903 | Logistic Regression | 0.9601 | 0.9148 | 0.9583 | 0.96 | 0.9601 |
| crop | stratified_80_20 | 3610 | 903 | KNN (k=5, distance) | 0.9934 | 0.9848 | 0.9934 | 0.9936 | 0.9934 |
| crop | stratified_80_20 | 3610 | 903 | SVM (RBF Kernel) | 0.9967 | 0.9916 | 0.9967 | 0.9968 | 0.9967 |
| crop | stratified_80_20 | 3610 | 903 | MLP Neural Net | 0.9911 | 0.9792 | 0.9911 | 0.9916 | 0.9911 |
| fertilizer | sequential_80_20 | 3610 | 903 | Dummy (Most Frequent) | 0.3112 | 0.0396 | 0.1477 | 0.0968 | 0.3112 |
| fertilizer | sequential_80_20 | 3610 | 903 | Gaussian Naive Bayes | 0.3577 | 0.1454 | 0.2913 | 0.287 | 0.3577 |
| fertilizer | sequential_80_20 | 3610 | 903 | Logistic Regression | 0.3998 | 0.1614 | 0.3305 | 0.3319 | 0.3998 |
| fertilizer | sequential_80_20 | 3610 | 903 | KNN (k=5, distance) | 0.2846 | 0.1503 | 0.2894 | 0.3068 | 0.2846 |
| fertilizer | sequential_80_20 | 3610 | 903 | SVM (RBF Kernel) | 0.2824 | 0.1691 | 0.2588 | 0.3072 | 0.2824 |
| fertilizer | sequential_80_20 | 3610 | 903 | MLP Neural Net | 0.3367 | 0.1677 | 0.2923 | 0.2757 | 0.3367 |
| fertilizer | stratified_80_20 | 3610 | 903 | Dummy (Most Frequent) | 0.3023 | 0.0244 | 0.1404 | 0.0914 | 0.3023 |
| fertilizer | stratified_80_20 | 3610 | 903 | Gaussian Naive Bayes | 0.3854 | 0.3237 | 0.2617 | 0.2676 | 0.3854 |
| fertilizer | stratified_80_20 | 3610 | 903 | Logistic Regression | 0.423 | 0.2864 | 0.4045 | 0.4074 | 0.423 |
| fertilizer | stratified_80_20 | 3610 | 903 | KNN (k=5, distance) | 0.8361 | 0.7865 | 0.8372 | 0.8415 | 0.8361 |
| fertilizer | stratified_80_20 | 3610 | 903 | SVM (RBF Kernel) | 0.5637 | 0.5179 | 0.5596 | 0.5665 | 0.5637 |
| fertilizer | stratified_80_20 | 3610 | 903 | MLP Neural Net | 0.4695 | 0.4083 | 0.4547 | 0.4663 | 0.4695 |

## Saved Best Models (Stratified Holdout)

- `crop`: `models/crop_suitability_best.joblib`
- `fertilizer`: `models/fertilizer_recommendation_best.joblib`
