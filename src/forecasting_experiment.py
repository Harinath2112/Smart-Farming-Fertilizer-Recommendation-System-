"""Reproducible Baseline vs. ML Holdout Experiment Pipeline.

Evaluates Crop Suitability (16 classes) and Fertilizer Recommendation (19 classes)
on two strict no-leakage holdout regimes:
1. Deterministic Sequential Holdout (first 80% train / last 20% test, unshuffled)
2. Stratified Holdout (80/20 stratified split, random_state=42)

Fixes the legacy notebook bug where `Fertilizer` (string dtype in Pandas 3+)
was misclassified as a regression target. Logs all metrics and hyperparameters
to `reports/experiment_log.md` and `reports/experiment_metrics.json`.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from src.data_cleaning import df_to_markdown

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_CSV_PATH = BASE_DIR / "data" / "processed" / "smart_farming_cleaned.csv"
EXPERIMENT_LOG_PATH = BASE_DIR / "reports" / "experiment_log.md"
METRICS_JSON_PATH = BASE_DIR / "reports" / "experiment_metrics.json"
MODELS_DIR = BASE_DIR / "models"

SEED = 42

BASE_NUMERIC_FEATURES = [
    "nitrogen",
    "phosphorus",
    "potassium",
    "ph",
    "rainfall_mm",
    "temperature_c",
    "npk_total",
    "n_p_ratio",
    "n_k_ratio",
]


def build_preprocessor(cat_cols: list[str], num_cols: list[str]) -> ColumnTransformer:
    """Create a leak-free ColumnTransformer fit only on training data."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )


def get_candidate_models(seed: int = SEED) -> dict[str, Any]:
    """Return baseline and ML candidate classifiers."""
    return {
        "Dummy (Most Frequent)": DummyClassifier(strategy="most_frequent"),
        "Gaussian Naive Bayes": GaussianNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=seed),
        "KNN (k=5, distance)": KNeighborsClassifier(n_neighbors=5, weights="distance"),
        "SVM (RBF Kernel)": SVC(C=10.0, kernel="rbf", random_state=seed),
        "MLP Neural Net": MLPClassifier(
            hidden_layer_sizes=(128, 64),
            max_iter=300,
            early_stopping=True,
            random_state=seed,
        ),
    }


def evaluate_split(
    df: pd.DataFrame,
    target_col: str,
    cat_cols: list[str],
    num_cols: list[str],
    split_mode: str,
    seed: int = SEED,
) -> tuple[list[dict[str, Any]], Pipeline | None]:
    """Train and evaluate all candidate models on a single holdout split."""
    feature_cols = cat_cols + num_cols
    X = df[feature_cols]
    y = df[target_col]

    if split_mode == "sequential_80_20":
        cutoff = int(len(df) * 0.8)
        X_train, X_test = X.iloc[:cutoff], X.iloc[cutoff:]
        y_train, y_test = y.iloc[:cutoff], y.iloc[cutoff:]
    elif split_mode == "stratified_80_20":
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=seed, stratify=y
        )
    else:
        raise ValueError(f"Unsupported split_mode: {split_mode}")

    results: list[dict[str, Any]] = []
    best_pipe: Pipeline | None = None
    best_f1 = -1.0

    for model_name, estimator in get_candidate_models(seed=seed).items():
        pipe = Pipeline(
            steps=[
                ("prep", build_preprocessor(cat_cols, num_cols)),
                ("clf", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        acc = float(accuracy_score(y_test, y_pred))
        macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        weighted_prec = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
        weighted_rec = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))

        results.append(
            {
                "target": target_col,
                "split_mode": split_mode,
                "train_rows": len(X_train),
                "test_rows": len(X_test),
                "model": model_name,
                "accuracy": round(acc, 4),
                "macro_f1": round(macro_f1, 4),
                "weighted_f1": round(weighted_f1, 4),
                "weighted_precision": round(weighted_prec, 4),
                "weighted_recall": round(weighted_rec, 4),
            }
        )

        if weighted_f1 > best_f1:
            best_f1 = weighted_f1
            best_pipe = pipe

    return results, best_pipe


def run_experiments(csv_path: Path = PROCESSED_CSV_PATH) -> dict[str, Any]:
    """Run all holdout experiments and persist metrics, logs, and models."""
    df = pd.read_csv(csv_path)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    EXPERIMENT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    tasks = [
        {
            "target": "crop",
            "cat_cols": ["district_name", "soil_color"],
            "num_cols": BASE_NUMERIC_FEATURES,
            "model_filename": "crop_suitability_best.joblib",
        },
        {
            "target": "fertilizer",
            "cat_cols": ["district_name", "soil_color", "crop"],
            "num_cols": BASE_NUMERIC_FEATURES,
            "model_filename": "fertilizer_recommendation_best.joblib",
        },
    ]

    all_rows: list[dict[str, Any]] = []
    saved_models: dict[str, str] = {}

    for task in tasks:
        seq_rows, _ = evaluate_split(
            df,
            target_col=task["target"],
            cat_cols=task["cat_cols"],
            num_cols=task["num_cols"],
            split_mode="sequential_80_20",
        )
        all_rows.extend(seq_rows)

        strat_rows, best_pipe = evaluate_split(
            df,
            target_col=task["target"],
            cat_cols=task["cat_cols"],
            num_cols=task["num_cols"],
            split_mode="stratified_80_20",
        )
        all_rows.extend(strat_rows)

        if best_pipe is not None:
            out_path = MODELS_DIR / task["model_filename"]
            joblib.dump(best_pipe, out_path)
            saved_models[task["target"]] = str(out_path.relative_to(BASE_DIR)).replace("\\", "/")

    payload = {
        "run_date": date.today().isoformat(),
        "dataset_path": str(csv_path.relative_to(BASE_DIR)).replace("\\", "/"),
        "total_rows": len(df),
        "sequential_cutoff_index": int(len(df) * 0.8),
        "random_seed": SEED,
        "saved_models": saved_models,
        "results": all_rows,
    }
    METRICS_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    results_df = pd.DataFrame(all_rows)
    write_experiment_log(payload, results_df)
    return payload


def write_experiment_log(payload: dict[str, Any], results_df: pd.DataFrame) -> None:
    """Write a structured Markdown experiment log."""
    lines = [
        "# Holdout Experiment & Model Comparison Log",
        "",
        f"**Run Date (ISO):** `{payload['run_date']}`  ",
        f"**Dataset:** `{payload['dataset_path']}` ({payload['total_rows']:,} rows)  ",
        f"**Random Seed:** `{payload['random_seed']}`  ",
        f"**Sequential Cutoff Index:** First `{payload['sequential_cutoff_index']:,}` rows (80%) train / Last `{payload['total_rows'] - payload['sequential_cutoff_index']:,}` rows (20%) holdout  ",
        "",
        "## Methodology & Leakage Controls",
        "",
        "- **No Data Leakage:** `StandardScaler` and `OneHotEncoder(handle_unknown='ignore')` are wrapped inside a `sklearn.pipeline.Pipeline` and fit **exclusively on the training split**.",
        "- **Legacy Bug Fixed:** The original `jupyter.ipynb` checked `dtype == object`, which misclassified `Fertilizer` as regression under Pandas 3 string dtypes. Both `crop` (16 classes) and `fertilizer` (19 classes) are now modeled as multi-class classification.",
        "- **Two Holdout Regimes:**",
        "  1. `sequential_80_20`: Unshuffled index-ordered holdout (tests robustness when records arrive in district/batch order).",
        "  2. `stratified_80_20`: Stratified 80/20 split (`random_state=42`) preserving class proportions across all 16 crops and 19 fertilizers.",
        "",
        "## Holdout Results",
        "",
        df_to_markdown(results_df),
        "",
        "## Saved Best Models (Stratified Holdout)",
        "",
    ]
    for target, rel_path in payload["saved_models"].items():
        lines.append(f"- `{target}`: `{rel_path}`")
    lines.append("")

    EXPERIMENT_LOG_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    payload = run_experiments()
    df_res = pd.DataFrame(payload["results"])
    print(df_res.to_string(index=False))


if __name__ == "__main__":
    main()
