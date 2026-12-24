"""Generate the complete Bank_Marketing_Project.ipynb notebook."""

from pathlib import Path
import nbformat as nbf

BASE_DIR = Path(__file__).resolve().parent
NB_PATH = BASE_DIR / "Bank_Marketing_Project.ipynb"


def build() -> None:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.13",
        },
    }

    cells = []

    cells.append(nbf.v4.new_markdown_cell(
        """# Bank Marketing Term Deposit Prediction Project

This notebook provides a complete, reproducible end-to-end analysis of `bankmarketing.csv` to understand customer behavior and predict whether a client will subscribe to a term deposit (`y = 'yes' / 'no'`).

It completes the workflow outlined in `Bank_Marketing_Inspection_test.ipynb` and `Bank_Term_Deposit_Summary.ipynb`:
1. **Data Loading & Inspection** (shape, data types, missing values, duplicates, `"unknown"` values)
2. **Data Cleaning & Feature Engineering** (deduplication, `previously_contacted` indicator for `pdays == 999`, binary target)
3. **Exploratory Data Analysis (EDA)** (target distribution, summary statistics, correlation matrix, conversion rates by month/job/poutcome/contact, call duration & age)
4. **Leak-Free Preprocessing** (`StandardScaler`, `OneHotEncoder`, stratified 80/20 split)
5. **Model Training & Evaluation** across **two scenarios**:
   - **Scenario A (With `duration`)**: Full benchmark matching classic coursework comparisons (with an explicit warning about post-call target leakage).
   - **Scenario B (Without `duration`)**: Realistic pre-call targeting model using only information available before dialing.
6. **Feature Importance, ROC Curves, Confusion Matrices & Sample Predictions**
7. **Key Findings & Business Recommendations**"""
    ))

    cells.append(nbf.v4.new_code_cell(
        """import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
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
pd.set_option("display.max_columns", 30)

# Locate dataset relative to notebook folder
candidates = [Path("../bankmarketing.csv"), Path("bankmarketing.csv")]
csv_path = next((p for p in candidates if p.exists()), None)
assert csv_path is not None, "bankmarketing.csv not found!"
print(f"Loaded dataset path: {csv_path.resolve()}")"""
    ))

    cells.append(nbf.v4.new_markdown_cell("## 1. Load & Inspect the Dataset"))
    cells.append(nbf.v4.new_code_cell(
        """df_raw = pd.read_csv(csv_path)
print("Dataset shape:", df_raw.shape)
df_raw.head()"""
    ))

    cells.append(nbf.v4.new_code_cell(
        """print("=== Data Types & Non-Null Counts ===")
df_raw.info()

print("\\n=== Explicit Missing (NaN) Values ===")
print("Total NaN count:", int(df_raw.isna().sum().sum()))

print("\\n=== Exact Duplicate Rows ===")
print("Duplicate rows:", int(df_raw.duplicated().sum()))

print("\\n=== 'unknown' Category Counts ===")
cat_cols = df_raw.select_dtypes(include=["object", "string", "str"]).columns.tolist()
unknown_summary = []
for col in cat_cols:
    cnt = int((df_raw[col] == "unknown").sum())
    if cnt > 0:
        unknown_summary.append({"column": col, "unknown_count": cnt, "pct": round(cnt / len(df_raw) * 100, 2)})
pd.DataFrame(unknown_summary)"""
    ))

    cells.append(nbf.v4.new_code_cell(
        """print("=== Numerical Summary Statistics ===")
df_raw.describe().T[["count", "mean", "std", "min", "50%", "max"]].round(2)"""
    ))

    cells.append(nbf.v4.new_markdown_cell(
        """## 2. Data Cleaning & Feature Engineering
- Remove the **12 exact duplicate rows** (`41,188 -> 41,176`).
- Retain `"unknown"` as its own category because non-disclosure carries predictive signal (especially `default`, where 20.87% of rows are `"unknown"`).
- Add `previously_contacted = (pdays != 999).astype(int)` because `999` is a sentinel value meaning *client was not previously contacted*.
- Encode target `y` as binary `y_bin` (`yes -> 1`, `no -> 0`)."""
    ))
    cells.append(nbf.v4.new_code_cell(
        """df = df_raw.drop_duplicates().copy()
df["previously_contacted"] = (df["pdays"] != 999).astype(int)
df["y_bin"] = (df["y"] == "yes").astype(int)

print("Cleaned shape:", df.shape)
print("\\nTarget counts:")
target_df = pd.DataFrame({
    "count": df["y"].value_counts(),
    "pct": (df["y"].value_counts(normalize=True) * 100).round(2),
})
target_df"""
    ))

    cells.append(nbf.v4.new_markdown_cell("## 3. Exploratory Data Analysis (EDA)"))
    cells.append(nbf.v4.new_code_cell(
        """fig, ax = plt.subplots(figsize=(6.5, 4.2))
counts = df["y"].value_counts().reindex(["no", "yes"])
bars = ax.bar(counts.index, counts.values, color=["#4C72B0", "#55A868"], width=0.55)
for bar, val in zip(bars, counts.values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 500,
        f"{val:,}\\n({val / len(df) * 100:.2f}%)",
        ha="center",
        fontweight="bold",
    )
ax.set_title("Term Deposit Subscription Distribution (Target: y)", fontweight="bold")
ax.set_xlabel("Subscribed?")
ax.set_ylabel("Number of Clients")
ax.set_ylim(0, counts.max() * 1.18)
plt.show()"""
    ))

    cells.append(nbf.v4.new_code_cell(
        """num_cols = [
    "age", "duration", "campaign", "pdays", "previous", "previously_contacted",
    "emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed", "y_bin",
]
corr = df[num_cols].corr()
fig, ax = plt.subplots(figsize=(10, 7.5))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1, ax=ax)
ax.set_title("Correlation Matrix of Numerical Features", fontweight="bold")
plt.show()

print("Top correlations with target (y_bin):")
print(corr["y_bin"].drop("y_bin").sort_values(key=abs, ascending=False).round(4))"""
    ))

    cells.append(nbf.v4.new_code_cell(
        """month_order = ["mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
monthly = (
    df.groupby("month")["y_bin"]
    .agg(total="count", subscribed="sum")
    .reindex([m for m in month_order if m in df["month"].unique()])
)
monthly["rate_pct"] = (monthly["subscribed"] / monthly["total"] * 100).round(2)
print("=== Monthly Contact Volume & Conversion Rate ===")
display(monthly)

job_stats = (
    df.groupby("job")["y_bin"]
    .agg(total="count", subscribed="sum")
    .assign(rate_pct=lambda d: (d["subscribed"] / d["total"] * 100).round(2))
    .sort_values("rate_pct", ascending=False)
)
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

fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
ax = axes[0, 0]
x = np.arange(len(monthly))
ax.bar(x, monthly["rate_pct"], color="#55A868", alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels(monthly.index)
ax.set_ylabel("Conversion Rate (%)", color="#2E7D32")
ax.set_title("Monthly Rate vs. Contact Volume", fontweight="bold")
ax2 = ax.twinx()
ax2.plot(x, monthly["total"], color="#4C72B0", marker="o", linewidth=2)
ax2.set_ylabel("Total Calls", color="#4C72B0")
ax2.grid(False)

ax = axes[0, 1]
js = job_stats.sort_values("rate_pct", ascending=True)
ax.barh(js.index, js["rate_pct"], color="#4C72B0")
for i, val in enumerate(js["rate_pct"]):
    ax.text(val + 0.4, i, f"{val:.1f}%", va="center", fontsize=8.5)
ax.set_title("Subscription Rate by Job", fontweight="bold")
ax.set_xlim(0, js["rate_pct"].max() * 1.18)

ax = axes[1, 0]
bars = ax.bar(poutcome_stats.index, poutcome_stats["rate_pct"], color=["#55A868", "#DD8452", "#8172B3"], width=0.55)
for bar, val in zip(bars, poutcome_stats["rate_pct"]):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", fontweight="bold")
ax.set_title("Subscription Rate by Previous Outcome", fontweight="bold")
ax.set_ylim(0, poutcome_stats["rate_pct"].max() * 1.18)

ax = axes[1, 1]
bars = ax.bar(contact_stats.index, contact_stats["rate_pct"], color=["#4C72B0", "#C44E52"], width=0.45)
for bar, val in zip(bars, contact_stats["rate_pct"]):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.4, f"{val:.1f}%", ha="center", fontweight="bold")
ax.set_title("Subscription Rate by Contact Channel", fontweight="bold")
ax.set_ylim(0, contact_stats["rate_pct"].max() * 1.25)

plt.tight_layout()
plt.show()"""
    ))

    cells.append(nbf.v4.new_code_cell(
        """print("=== Call Duration (seconds) by Target ===")
display(df.groupby("y")["duration"].agg(["count", "mean", "median", "std"]).round(2))

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
sns.boxplot(data=df, x="y", y="duration", order=["no", "yes"], hue="y", legend=False, palette=["#4C72B0", "#55A868"], ax=axes[0])
axes[0].set_ylim(0, 1500)
axes[0].set_title("Call Duration by Target (clipped at 1,500s)", fontweight="bold")

sns.histplot(data=df, x="age", hue="y", hue_order=["no", "yes"], bins=30, stat="density", common_norm=False, palette=["#4C72B0", "#55A868"], alpha=0.5, ax=axes[1])
axes[1].set_title("Normalized Age Distribution by Target", fontweight="bold")
plt.tight_layout()
plt.show()"""
    ))

    cells.append(nbf.v4.new_markdown_cell(
        """## 4. Preprocessing & Model Training
We train 6 classifiers inside a **leak-free `ColumnTransformer` + `Pipeline`** (scaling numeric features and one-hot encoding categorical features strictly on the training fold) using a stratified 80/20 split (`random_state=42`):
- **Scenario A (With `duration`)**: Full benchmark matching classic coursework summaries.
- **Scenario B (Without `duration`)**: Realistic pre-call model (excludes `duration` because call length is only known after the call ends)."""
    ))

    cells.append(nbf.v4.new_code_cell(
        """def evaluate_scenario(data: pd.DataFrame, include_duration: bool):
    drop_cols = ["y", "y_bin"] + ([] if include_duration else ["duration"])
    X = data.drop(columns=drop_cols)
    y = data["y_bin"]

    num_features = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_features = X.select_dtypes(include=["object", "string", "str"]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features),
    ])

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Logistic Regression (Balanced)": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        "Random Forest (Balanced)": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, learning_rate=0.08, max_depth=3, random_state=42),
    }

    rows, fitted, roc_data = [], {}, {}
    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        rows.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
            "F1-Score": round(f1_score(y_test, y_pred, zero_division=0), 4),
            "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4),
            "PR-AUC": round(average_precision_score(y_test, y_prob), 4),
        })
        fitted[name] = (pipe, y_pred, y_prob)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data[name] = (fpr, tpr, roc_auc_score(y_test, y_prob))

    metrics_df = pd.DataFrame(rows).sort_values("F1-Score", ascending=False).reset_index(drop=True)
    rf_pipe = fitted["Random Forest"][0]
    names = [n.replace("num__", "").replace("cat__", "") for n in rf_pipe.named_steps["prep"].get_feature_names_out()]
    fi_df = (
        pd.DataFrame({"Feature": names, "Importance": rf_pipe.named_steps["clf"].feature_importances_})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    return metrics_df, fitted, roc_data, fi_df, y_test


metrics_with, fitted_with, roc_with, fi_with, y_test_a = evaluate_scenario(df, include_duration=True)
print("=== Scenario A: With `duration` (Full Benchmark) ===")
display(metrics_with)

metrics_without, fitted_without, roc_without, fi_without, y_test_b = evaluate_scenario(df, include_duration=False)
print("\\n=== Scenario B: Without `duration` (Realistic Pre-Call Targeting) ===")
display(metrics_without)"""
    ))

    cells.append(nbf.v4.new_markdown_cell("## 5. Model Diagnostics: Metric Comparison, Confusion Matrices, ROC Curves & Feature Importances"))
    cells.append(nbf.v4.new_code_cell(
        """fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), sharey=True)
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
plt.show()"""
    ))
    cells.append(nbf.v4.new_code_cell(
        """best_a = metrics_with.iloc[0]["Model"]
best_b = metrics_without.iloc[0]["Model"]

fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.5))
panels = [
    (axes[0, 0], y_test_a, fitted_with[best_a][1], f"With duration — Best F1: {best_a}"),
    (axes[0, 1], y_test_a, fitted_with["Gradient Boosting"][1], "With duration — Gradient Boosting"),
    (axes[1, 0], y_test_b, fitted_without[best_b][1], f"Without duration — Best F1: {best_b}"),
    (axes[1, 1], y_test_b, fitted_without["Gradient Boosting"][1], "Without duration — Gradient Boosting"),
]
for ax, yt, yp, title in panels:
    ConfusionMatrixDisplay.from_predictions(yt, yp, display_labels=["no", "yes"], cmap="Blues", colorbar=False, ax=ax)
    ax.set_title(title, fontsize=9.5, fontweight="bold")
    ax.grid(False)
plt.tight_layout()
plt.show()

print(f"Classification Report — Best With Duration ({best_a}):")
print(classification_report(y_test_a, fitted_with[best_a][1], target_names=["no", "yes"], digits=4))
print(f"Classification Report — Best Without Duration ({best_b}):")
print(classification_report(y_test_b, fitted_without[best_b][1], target_names=["no", "yes"], digits=4))"""
    ))

    cells.append(nbf.v4.new_code_cell(
        """fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, roc_d, title in [
    (axes[0], roc_with, "ROC Curves — With `duration`"),
    (axes[1], roc_without, "ROC Curves — Without `duration`"),
]:
    for name, (fpr, tpr, auc_val) in roc_d.items():
        ax.plot(fpr, tpr, linewidth=1.8, label=f"{name} ({auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=8)
plt.tight_layout()
plt.show()"""
    ))

    cells.append(nbf.v4.new_code_cell(
        """fig, axes = plt.subplots(1, 2, figsize=(13.5, 6))
for ax, fi_df, title in [
    (axes[0], fi_with.head(15).iloc[::-1], "Top 15 Features — With `duration`"),
    (axes[1], fi_without.head(15).iloc[::-1], "Top 15 Features — Without `duration`"),
]:
    ax.barh(fi_df["Feature"], fi_df["Importance"], color="#4C72B0")
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Random Forest Importance")
plt.tight_layout()
plt.show()"""
    ))

    cells.append(nbf.v4.new_markdown_cell("## 6. Sample Pre-Call Predictions"))
    cells.append(nbf.v4.new_code_cell(
        """feature_cols = [c for c in df.columns if c not in ("y", "y_bin", "duration")]
samples = pd.DataFrame([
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
])[feature_cols]

pipe_precall = fitted_without[best_b][0]
pd.DataFrame({
    "Profile": [
        "Student, cellular, Mar, prior success, low euribor",
        "Blue-collar, telephone, May, no prior contact, high euribor",
        "Retired, cellular, Oct, no prior contact, low euribor",
    ],
    "Predicted Class": ["yes" if p == 1 else "no" for p in pipe_precall.predict(samples)],
    "Subscription Prob (%)": (pipe_precall.predict_proba(samples)[:, 1] * 100).round(2),
})"""
    ))

    cells.append(nbf.v4.new_markdown_cell(
        """## 7. Key Takeaways & Business Recommendations

1. **Strong Class Imbalance**: Only **11.27%** of clients subscribed (`y = 'yes'`), so **F1-score, Recall, Precision, ROC-AUC, and PR-AUC** are much more informative than raw Accuracy (which is 88.7% just by predicting `"no"` every time).
2. **Volume vs. Conversion Rate Paradox by Month**: **May** has the highest raw volume of calls (`13,767`) and total subscriptions (`886`), followed by **August** (`655` subscriptions) and **July** (`648`), *yet* **May has the lowest conversion rate (`6.44%`)**. In contrast, **March (`50.55%`)**, **December (`48.90%`)**, **September (`44.91%`)**, and **October (`43.93%`)** achieve much higher conversion rates when macroeconomic conditions are favorable.
3. **Top Actionable Pre-Call Signals**: Clients with a **prior campaign success** (`65.11%` conversion), contacted via **cellular** (`14.74%` vs `5.23%` telephone), **students (`31.43%`)** and **retired clients (`25.26%`)**, and calls made during lower `euribor3m` / `nr.employed` periods convert dramatically better.
4. **Watch Out for Target Leakage (`duration`)**: Including `duration` inflates model scores dramatically because longer calls correlate heavily with `"yes"` — *but call duration is only known after a call ends*. For actual pre-call lead scoring, deploy the **Scenario B (without `duration`)** model."""
    ))

    nb.cells = cells
    with open(NB_PATH, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Created notebook: {NB_PATH}")


if __name__ == "__main__":
    build()
