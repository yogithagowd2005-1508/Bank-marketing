"""
Bank Marketing Term Deposit Prediction Project
==============================================
End-to-end data cleaning, exploratory data analysis (EDA), preprocessing,
model training, evaluation, and feature importance analysis on `bankmarketing.csv`.

Produces two modeling benchmarks:
  - Scenario A (With `duration`): Full benchmark matching classic coursework summaries.
    Note: `duration` is only known AFTER a call ends, so it represents target leakage
    for live pre-call targeting.
  - Scenario B (Without `duration`): Realistic pre-call targeting model using only
    information available before contacting a client.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({"figure.dpi": 130, "savefig.bbox": "tight"})

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_CANDIDATES = [
    BASE_DIR.parent / "bankmarketing.csv",
    BASE_DIR / "bankmarketing.csv",
    Path("bankmarketing.csv"),
]


def find_dataset() -> Path:
    for path in DATA_CANDIDATES:
        if path.exists():
            return path.resolve()
    raise FileNotFoundError(
        "Could not locate bankmarketing.csv in parent, project, or working directory."
    )


def load_and_clean_data(csv_path: Path) -> tuple[pd.DataFrame, dict]:
    df_raw = pd.read_csv(csv_path)
    raw_shape = list(df_raw.shape)
    missing_nan = int(df_raw.isna().sum().sum())
    duplicates = int(df_raw.duplicated().sum())

    cat_cols = df_raw.select_dtypes(include=["object", "string", "str"]).columns.tolist()
    unknown_counts = {}
    for col in cat_cols:
        cnt = int((df_raw[col] == "unknown").sum())
        if cnt > 0:
            unknown_counts[col] = {
                "count": cnt,
                "pct": round(cnt / len(df_raw) * 100, 2),
            }

    # Drop exact duplicates while preserving 'unknown' as an informative category
    df = df_raw.drop_duplicates().copy()

    # Feature engineering: sentinel indicator for pdays == 999 (never previously contacted)
    df["previously_contacted"] = (df["pdays"] != 999).astype(int)
    df["y_bin"] = (df["y"] == "yes").astype(int)

    summary = {
        "source_file": str(csv_path),
        "raw_shape": raw_shape,
        "clean_shape": list(df.shape),
        "missing_nan_count": missing_nan,
        "duplicates_removed": duplicates,
        "unknown_counts": unknown_counts,
        "target_counts": {
            str(k): int(v) for k, v in df["y"].value_counts().to_dict().items()
        },
        "target_pct": {
            str(k): round(float(v) * 100, 2)
            for k, v in df["y"].value_counts(normalize=True).to_dict().items()
        },
    }
    return df, summary


def run_eda(df: pd.DataFrame) -> dict:
    # 1. Target Distribution
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    counts = df["y"].value_counts().reindex(["no", "yes"])
    bars = ax.bar(counts.index, counts.values, color=["#4C72B0", "#55A868"], width=0.55)
    for bar, val in zip(bars, counts.values):
        pct = val / len(df) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + len(df) * 0.015,
            f"{val:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("Term Deposit Subscription Distribution (Target: y)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Subscribed to Term Deposit?")
    ax.set_ylabel("Number of Clients")
    ax.set_ylim(0, counts.max() * 1.18)
    fig.savefig(OUTPUT_DIR / "01_target_distribution.png")
    plt.close(fig)

    # 2. Correlation Matrix for Numerical Features
    num_cols = [
        "age", "duration", "campaign", "pdays", "previous", "previously_contacted",
        "emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed", "y_bin",
    ]
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Correlation Matrix of Numerical Features (incl. Target y_bin)", fontsize=12, fontweight="bold")
    fig.savefig(OUTPUT_DIR / "02_correlation_matrix.png")
    plt.close(fig)

    # 3. Conversion Rates by Month, Job, poutcome, Contact
    month_order = ["mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
    monthly = (
        df.groupby("month")["y_bin"]
        .agg(total="count", subscribed="sum")
        .reindex([m for m in month_order if m in df["month"].unique()])
    )
    monthly["rate_pct"] = (monthly["subscribed"] / monthly["total"] * 100).round(2)
    monthly.to_csv(OUTPUT_DIR / "monthly_conversion.csv")

    job_stats = (
        df.groupby("job")["y_bin"]
        .agg(total="count", subscribed="sum")
        .assign(rate_pct=lambda d: (d["subscribed"] / d["total"] * 100).round(2))
        .sort_values("rate_pct", ascending=False)
    )
    job_stats.to_csv(OUTPUT_DIR / "job_conversion.csv")

    poutcome_stats = (
        df.groupby("poutcome")["y_bin"]
        .agg(total="count", subscribed="sum")
        .assign(rate_pct=lambda d: (d["subscribed"] / d["total"] * 100).round(2))
        .sort_values("rate_pct", ascending=False)
    )

    contact_stats = (
        df.groupby("contact")["y_bin"]
        .agg(total="count", subscribed="sum")
        .assign(rate_pct=lambda d: (d["subscribed"] / d["total"] * 100).round(2))
        .sort_values("rate_pct", ascending=False)
    )

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    # Month: rate bars + contact count secondary axis
    ax = axes[0, 0]
    x = np.arange(len(monthly))
    ax.bar(x, monthly["rate_pct"], color="#55A868", alpha=0.85, label="Conversion Rate (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(monthly.index, fontsize=9)
    ax.set_ylabel("Conversion Rate (%)", color="#2E7D32")
    ax.set_title("Monthly Subscription Rate vs. Contact Volume", fontweight="bold")
    ax2 = ax.twinx()
    ax2.plot(x, monthly["total"], color="#4C72B0", marker="o", linewidth=2, label="Total Calls")
    ax2.set_ylabel("Total Calls", color="#4C72B0")
    ax2.grid(False)

    # Job
    ax = axes[0, 1]
    js = job_stats.sort_values("rate_pct", ascending=True)
    ax.barh(js.index, js["rate_pct"], color="#4C72B0")
    for i, val in enumerate(js["rate_pct"]):
        ax.text(val + 0.4, i, f"{val:.1f}%", va="center", fontsize=8.5)
    ax.set_title("Subscription Rate by Job", fontweight="bold")
    ax.set_xlabel("Conversion Rate (%)")
    ax.set_xlim(0, js["rate_pct"].max() * 1.18)

    # Previous outcome
    ax = axes[1, 0]
    bars = ax.bar(poutcome_stats.index, poutcome_stats["rate_pct"], color=["#55A868", "#DD8452", "#8172B3"], width=0.55)
    for bar, val in zip(bars, poutcome_stats["rate_pct"]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", fontweight="bold")
    ax.set_title("Subscription Rate by Previous Campaign Outcome", fontweight="bold")
    ax.set_ylabel("Conversion Rate (%)")
    ax.set_ylim(0, poutcome_stats["rate_pct"].max() * 1.18)

    # Contact channel
    ax = axes[1, 1]
    bars = ax.bar(contact_stats.index, contact_stats["rate_pct"], color=["#4C72B0", "#C44E52"], width=0.45)
    for bar, val in zip(bars, contact_stats["rate_pct"]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.4, f"{val:.1f}%", ha="center", fontweight="bold")
    ax.set_title("Subscription Rate by Contact Channel", fontweight="bold")
    ax.set_ylabel("Conversion Rate (%)")
    ax.set_ylim(0, contact_stats["rate_pct"].max() * 1.25)

    plt.suptitle("Exploratory Data Analysis: Key Drivers of Term Deposit Subscription", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "03_eda_conversion_rates.png")
    plt.close(fig)

    # 4. Call Duration and Age by Target
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sns.boxplot(data=df, x="y", y="duration", order=["no", "yes"], hue="y", legend=False, palette=["#4C72B0", "#55A868"], ax=axes[0])
    axes[0].set_ylim(0, 1500)
    axes[0].set_title("Call Duration by Target (clipped at 1,500s)", fontweight="bold")
    axes[0].set_xlabel("Subscribed?")
    axes[0].set_ylabel("Duration (seconds)")

    sns.histplot(data=df, x="age", hue="y", hue_order=["no", "yes"], bins=30, stat="density", common_norm=False, palette=["#4C72B0", "#55A868"], alpha=0.5, ax=axes[1])
    axes[1].set_title("Normalized Age Distribution by Target", fontweight="bold")
    axes[1].set_xlabel("Age")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "04_duration_and_age_analysis.png")
    plt.close(fig)

    dur_stats = df.groupby("y")["duration"].agg(["mean", "median"]).round(2).to_dict("index")
    age_stats = df.groupby("y")["age"].agg(["mean", "median"]).round(2).to_dict("index")

    return {
        "duration_by_target_sec": dur_stats,
        "age_by_target_years": age_stats,
        "target_correlations": corr["y_bin"].drop("y_bin").sort_values(key=abs, ascending=False).round(4).to_dict(),
        "top_months_by_rate": monthly.sort_values("rate_pct", ascending=False).head(4).to_dict("index"),
        "top_months_by_volume": monthly.sort_values("total", ascending=False).head(3).to_dict("index"),
        "top_months_by_subscriptions": monthly.sort_values("subscribed", ascending=False).head(3).to_dict("index"),
        "poutcome_stats": poutcome_stats.to_dict("index"),
        "contact_stats": contact_stats.to_dict("index"),
    }


def build_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Logistic Regression (Balanced)": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        "Random Forest (Balanced)": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, learning_rate=0.08, max_depth=3, random_state=42),
    }


def evaluate_scenario(df: pd.DataFrame, include_duration: bool, label: str):
    drop_cols = ["y", "y_bin"]
    if not include_duration:
        drop_cols.append("duration")

    X = df.drop(columns=drop_cols)
    y = df["y_bin"]

    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "string", "str"]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
        ]
    )

    models = build_models()
    rows = []
    fitted_pipelines = {}
    roc_data = {}
    reports = []

    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_prob)
        pr_auc = average_precision_score(y_test, y_prob)

        rows.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1-Score": round(f1, 4),
            "ROC-AUC": round(roc_auc, 4),
            "PR-AUC": round(pr_auc, 4),
        })
        fitted_pipelines[name] = (pipe, y_pred, y_prob)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data[name] = (fpr, tpr, roc_auc)

        cm = confusion_matrix(y_test, y_pred)
        reports.append(
            f"=== {label} | {name} ===\n"
            f"Confusion Matrix [[TN, FP], [FN, TP]]: {cm.tolist()}\n"
            f"{classification_report(y_test, y_pred, target_names=['no', 'yes'], digits=4)}"
        )

    metrics_df = pd.DataFrame(rows).sort_values("F1-Score", ascending=False).reset_index(drop=True)

    # Extract feature importances from Random Forest (unbalanced standard)
    rf_pipe = fitted_pipelines["Random Forest"][0]
    feat_names = rf_pipe.named_steps["prep"].get_feature_names_out()
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in feat_names]
    importances = rf_pipe.named_steps["clf"].feature_importances_
    fi_df = (
        pd.DataFrame({"Feature": clean_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    fi_df["Importance"] = fi_df["Importance"].round(5)

    return metrics_df, fitted_pipelines, roc_data, fi_df, reports, y_test


def save_model_plots(
    metrics_with: pd.DataFrame,
    metrics_without: pd.DataFrame,
    fitted_with: dict,
    fitted_without: dict,
    roc_with: dict,
    roc_without: dict,
    fi_with: pd.DataFrame,
    fi_without: pd.DataFrame,
    y_test_with,
    y_test_without,
) -> None:
    # 5. Model Comparison (F1-Score, ROC-AUC, Accuracy)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), sharey=True)
    for ax, df_m, title in [
        (axes[0], metrics_with, "Scenario A: With duration (Full Benchmark)"),
        (axes[1], metrics_without, "Scenario B: Without duration (Pre-Call Realistic)"),
    ]:
        melted = df_m.melt(
            id_vars="Model",
            value_vars=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
            var_name="Metric",
            value_name="Score",
        )
        sns.barplot(data=melted, y="Model", x="Score", hue="Metric", ax=ax)
        ax.set_title(title, fontweight="bold")
        ax.set_xlim(0, 1.02)
        ax.set_ylabel("")
        ax.get_legend().remove()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=True, bbox_to_anchor=(0.54, -0.02))
    fig.suptitle("Classification Model Performance Comparison (Stratified 80/20 Test Set)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout(rect=[0, 0.04, 1, 0.98])
    fig.savefig(OUTPUT_DIR / "05_model_comparison.png")
    plt.close(fig)

    # 6. Confusion Matrices for best F1 model in each scenario + Gradient Boosting
    best_a = metrics_with.iloc[0]["Model"]
    best_b = metrics_without.iloc[0]["Model"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    panels = [
        (axes[0, 0], y_test_with, fitted_with[best_a][1], f"With duration — Best F1:\n{best_a}"),
        (axes[0, 1], y_test_with, fitted_with["Gradient Boosting"][1], "With duration:\nGradient Boosting"),
        (axes[1, 0], y_test_without, fitted_without[best_b][1], f"Without duration — Best F1:\n{best_b}"),
        (axes[1, 1], y_test_without, fitted_without["Gradient Boosting"][1], "Without duration:\nGradient Boosting"),
    ]
    for ax, yt, yp, title in panels:
        ConfusionMatrixDisplay.from_predictions(
            yt, yp, display_labels=["no", "yes"], cmap="Blues", colorbar=False, ax=ax
        )
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(False)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "06_confusion_matrices.png")
    plt.close(fig)

    # 7. ROC Curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, roc_d, title in [
        (axes[0], roc_with, "ROC Curves — Scenario A (With `duration`)"),
        (axes[1], roc_without, "ROC Curves — Scenario B (Without `duration`)"),
    ]:
        for name, (fpr, tpr, auc_val) in roc_d.items():
            ax.plot(fpr, tpr, linewidth=1.8, label=f"{name} (AUC = {auc_val:.4f})")
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random (AUC = 0.5000)")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "07_roc_curves.png")
    plt.close(fig)

    # 8. Feature Importances (Top 15)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2))
    for ax, fi_df, title in [
        (axes[0], fi_with.head(15).iloc[::-1], "Top 15 Features — With `duration`"),
        (axes[1], fi_without.head(15).iloc[::-1], "Top 15 Features — Without `duration`"),
    ]:
        ax.barh(fi_df["Feature"], fi_df["Importance"], color="#4C72B0")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Random Forest Importance")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "08_feature_importance.png")
    plt.close(fig)


def demo_predictions(df: pd.DataFrame, pipe_no_dur: Pipeline) -> list[dict]:
    """Run realistic pre-call predictions on 3 illustrative client profiles."""
    feature_cols = [c for c in df.columns if c not in ("y", "y_bin", "duration")]
    samples = pd.DataFrame(
        [
            {
                "age": 32, "job": "student", "marital": "single", "education": "university.degree",
                "default": "no", "housing": "no", "loan": "no", "contact": "cellular",
                "month": "mar", "day_of_week": "tue", "campaign": 1, "pdays": 6, "previous": 1,
                "poutcome": "success", "emp.var.rate": -1.8, "cons.price.idx": 92.893,
                "cons.conf.idx": -46.2, "euribor3m": 1.299, "nr.employed": 5099.1,
                "previously_contacted": 1,
            },
            {
                "age": 48, "job": "blue-collar", "marital": "married", "education": "basic.9y",
                "default": "unknown", "housing": "yes", "loan": "no", "contact": "telephone",
                "month": "may", "day_of_week": "mon", "campaign": 4, "pdays": 999, "previous": 0,
                "poutcome": "nonexistent", "emp.var.rate": 1.1, "cons.price.idx": 93.994,
                "cons.conf.idx": -36.4, "euribor3m": 4.857, "nr.employed": 5191.0,
                "previously_contacted": 0,
            },
            {
                "age": 66, "job": "retired", "marital": "married", "education": "high.school",
                "default": "no", "housing": "no", "loan": "no", "contact": "cellular",
                "month": "oct", "day_of_week": "thu", "campaign": 1, "pdays": 999, "previous": 0,
                "poutcome": "nonexistent", "emp.var.rate": -1.1, "cons.price.idx": 94.601,
                "cons.conf.idx": -49.5, "euribor3m": 0.985, "nr.employed": 4963.6,
                "previously_contacted": 0,
            },
        ]
    )[feature_cols]

    probs = pipe_no_dur.predict_proba(samples)[:, 1]
    preds = pipe_no_dur.predict(samples)
    labels = [
        "Student, cellular, Mar, prior success, low euribor",
        "Blue-collar, telephone, May, no prior contact, high euribor",
        "Retired, cellular, Oct, no prior contact, low euribor",
    ]
    out = []
    for lbl, p, yhat in zip(labels, probs, preds):
        out.append({
            "profile": lbl,
            "prob_subscribe_pct": round(float(p) * 100, 2),
            "predicted_class": "yes" if int(yhat) == 1 else "no",
        })
    return out


def main() -> None:
    csv_path = find_dataset()
    print(f"Loading dataset from: {csv_path}")
    df, data_summary = load_and_clean_data(csv_path)
    print(f"Raw shape: {data_summary['raw_shape']} | Clean shape: {data_summary['clean_shape']} | Duplicates removed: {data_summary['duplicates_removed']}")
    print(f"Missing NaNs: {data_summary['missing_nan_count']} | Target distribution (%): {data_summary['target_pct']}")

    print("\nRunning EDA and generating plots...")
    eda_summary = run_eda(df)

    print("\nTraining & evaluating Scenario A (WITH duration)...")
    metrics_with, fitted_with, roc_with, fi_with, reports_with, y_test_with = evaluate_scenario(
        df, include_duration=True, label="Scenario A (With duration)"
    )
    print(metrics_with.to_string(index=False))

    print("\nTraining & evaluating Scenario B (WITHOUT duration - pre-call realistic)...")
    metrics_without, fitted_without, roc_without, fi_without, reports_without, y_test_without = evaluate_scenario(
        df, include_duration=False, label="Scenario B (Without duration)"
    )
    print(metrics_without.to_string(index=False))

    metrics_with.to_csv(OUTPUT_DIR / "model_metrics_with_duration.csv", index=False)
    metrics_without.to_csv(OUTPUT_DIR / "model_metrics_without_duration.csv", index=False)
    fi_with.to_csv(OUTPUT_DIR / "top_features_with_duration.csv", index=False)
    fi_without.to_csv(OUTPUT_DIR / "top_features_without_duration.csv", index=False)

    with open(OUTPUT_DIR / "classification_reports.txt", "w", encoding="utf-8") as f:
        f.write("\n\n".join(reports_with + reports_without) + "\n")

    print("\nGenerating model evaluation plots...")
    save_model_plots(
        metrics_with, metrics_without,
        fitted_with, fitted_without,
        roc_with, roc_without,
        fi_with, fi_without,
        y_test_with, y_test_without,
    )

    best_precall_name = metrics_without.iloc[0]["Model"]
    sample_preds = demo_predictions(df, fitted_without[best_precall_name][0])
    print(f"\nSample pre-call predictions ({best_precall_name}):")
    for s in sample_preds:
        print(f"  - {s['profile']} => {s['predicted_class']} ({s['prob_subscribe_pct']:.2f}%)")

    full_summary = {
        "data_summary": data_summary,
        "eda_summary": eda_summary,
        "best_with_duration_by_f1": metrics_with.iloc[0].to_dict(),
        "best_with_duration_by_auc": metrics_with.sort_values("ROC-AUC", ascending=False).iloc[0].to_dict(),
        "best_without_duration_by_f1": metrics_without.iloc[0].to_dict(),
        "best_without_duration_by_auc": metrics_without.sort_values("ROC-AUC", ascending=False).iloc[0].to_dict(),
        "top_10_features_with_duration": fi_with.head(10).to_dict("records"),
        "top_10_features_without_duration": fi_without.head(10).to_dict("records"),
        "sample_precall_predictions": sample_preds,
    }
    with open(OUTPUT_DIR / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2)

    print(f"\nDone! All outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
