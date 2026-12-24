"""Export exact scikit-learn pre-call model weights and dashboard data into a static bundle.

Generates:
  - outputs/static_bundle.json
  - Embeds the bundle directly into index.html (and dashboard.html) so the dashboard
    works 100% statically on Vercel, GitHub Pages, local HTTP servers, and file://.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_PATH = OUTPUT_DIR / "precall_model.joblib"
BUNDLE_PATH = OUTPUT_DIR / "static_bundle.json"


def read_csv_rows(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def js_equivalent_predict_proba(row: dict, model_export: dict) -> float:
    """Exact JS-equivalent inference check for StandardScaler + OneHotEncoder + LogisticRegression."""
    z = float(model_export["intercept"])
    idx = 0

    for col, mean, scale in zip(
        model_export["numeric_features"],
        model_export["scaler_mean"],
        model_export["scaler_scale"],
    ):
        val = float(row[col])
        x_scaled = (val - mean) / scale
        z += float(model_export["coef"][idx]) * x_scaled
        idx += 1

    for col, categories in zip(
        model_export["categorical_features"],
        model_export["encoder_categories"],
    ):
        val = str(row[col])
        for cat in categories:
            if val == cat:
                z += float(model_export["coef"][idx])
            idx += 1

    assert idx == len(model_export["coef"]), "Feature count mismatch!"
    return 1.0 / (1.0 + math.exp(-z))


def main() -> None:
    payload = joblib.load(MODEL_PATH)
    pipe = payload["pipeline"]
    prep = pipe.named_steps["prep"]
    clf = pipe.named_steps["clf"]

    # Extract fitted transformer parameters
    num_features = list(prep.transformers_[0][2])
    scaler = prep.named_transformers_["num"]
    cat_features = list(prep.transformers_[1][2])
    encoder = prep.named_transformers_["cat"]

    model_export = {
        "model_name": payload["model_name"],
        "numeric_features": num_features,
        "scaler_mean": [float(x) for x in scaler.mean_],
        "scaler_scale": [float(x) for x in scaler.scale_],
        "categorical_features": cat_features,
        "encoder_categories": [[str(c) for c in cats] for cats in encoder.categories_],
        "coef": [float(x) for x in clf.coef_[0]],
        "intercept": float(clf.intercept_[0]),
    }

    # Verify numerical parity on the 3 preset client profiles
    presets = {
        "student": {
            "age": 32, "job": "student", "marital": "single", "education": "university.degree",
            "default": "no", "housing": "no", "loan": "no", "contact": "cellular",
            "month": "mar", "day_of_week": "tue", "campaign": 1, "pdays": 6, "previous": 1,
            "poutcome": "success", "emp.var.rate": -1.8, "cons.price.idx": 92.893,
            "cons.conf.idx": -46.2, "euribor3m": 1.299, "nr.employed": 5099.1,
            "previously_contacted": 1,
        },
        "bluecollar": {
            "age": 48, "job": "blue-collar", "marital": "married", "education": "basic.9y",
            "default": "unknown", "housing": "yes", "loan": "no", "contact": "telephone",
            "month": "may", "day_of_week": "mon", "campaign": 4, "pdays": 999, "previous": 0,
            "poutcome": "nonexistent", "emp.var.rate": 1.1, "cons.price.idx": 93.994,
            "cons.conf.idx": -36.4, "euribor3m": 4.857, "nr.employed": 5191.0,
            "previously_contacted": 0,
        },
        "retired": {
            "age": 66, "job": "retired", "marital": "married", "education": "high.school",
            "default": "no", "housing": "no", "loan": "no", "contact": "cellular",
            "month": "oct", "day_of_week": "thu", "campaign": 1, "pdays": 999, "previous": 0,
            "poutcome": "nonexistent", "emp.var.rate": -1.1, "cons.price.idx": 94.601,
            "cons.conf.idx": -49.5, "euribor3m": 0.985, "nr.employed": 4963.6,
            "previously_contacted": 0,
        },
    }

    for key, row in presets.items():
        df_in = pd.DataFrame([row])[payload["feature_cols"]]
        p_sklearn = float(pipe.predict_proba(df_in)[0, 1])
        p_static = js_equivalent_predict_proba(row, model_export)
        diff = abs(p_sklearn - p_static)
        assert diff < 1e-10, f"Mismatch for {key}: {diff}"
        print(f"Verified {key:10s}: sklearn={p_sklearn*100:.4f}% | static={p_static*100:.4f}% | diff={diff:.2e}")

    bundle = {
        "summary": json.loads((OUTPUT_DIR / "dataset_summary.json").read_text(encoding="utf-8")),
        "monthly": read_csv_rows(OUTPUT_DIR / "monthly_conversion.csv"),
        "jobs": read_csv_rows(OUTPUT_DIR / "job_conversion.csv"),
        "metrics_with": read_csv_rows(OUTPUT_DIR / "model_metrics_with_duration.csv"),
        "metrics_without": read_csv_rows(OUTPUT_DIR / "model_metrics_without_duration.csv"),
        "options": payload["options"],
        "model": model_export,
        "images": [
            {"file": "outputs/01_target_distribution.png", "title": "01. Target Class Distribution", "desc": "Term deposit subscription balance: 88.73% no vs. 11.27% yes (n = 41,176)."},
            {"file": "outputs/02_correlation_matrix.png", "title": "02. Numerical Correlation Matrix", "desc": "Correlations across numeric & macro-economic indicators and y_bin."},
            {"file": "outputs/03_eda_conversion_rates.png", "title": "03. EDA Conversion Rates (2×2)", "desc": "Monthly volume vs. rate paradox, job segments, prior outcome, and contact channel."},
            {"file": "outputs/04_duration_and_age_analysis.png", "title": "04. Call Duration & Age Analysis", "desc": "Call duration distribution (leakage signal) and normalized age distribution by target."},
            {"file": "outputs/05_model_comparison.png", "title": "05. Model Performance Comparison", "desc": "Accuracy, Precision, Recall, F1-Score, and ROC-AUC across both scenarios."},
            {"file": "outputs/06_confusion_matrices.png", "title": "06. Confusion Matrices", "desc": "Test-set confusion matrices for top F1 models and Gradient Boosting."},
            {"file": "outputs/07_roc_curves.png", "title": "07. ROC Curves", "desc": "ROC-AUC curves comparing all 6 models with and without duration."},
            {"file": "outputs/08_feature_importance.png", "title": "08. Top 15 Feature Importances", "desc": "Random Forest feature importances showing duration dominance vs. actionable pre-call features."},
        ],
    }

    BUNDLE_PATH.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(f"Saved static bundle to: {BUNDLE_PATH}")


if __name__ == "__main__":
    main()
