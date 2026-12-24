# Bank Marketing Term Deposit Prediction

An end-to-end machine learning and interactive web dashboard project that analyzes bank marketing campaign data (`bankmarketing.csv`) to understand customer subscription behavior and predict whether a client will subscribe to a term deposit (`y = "yes" / "no"`).

---

## Key Features

- **Data Cleaning & Feature Engineering**: Removes 12 exact duplicate rows (`41,188 → 41,176`), keeps `"unknown"` as an explicit category, and engineers `previously_contacted = (pdays != 999)`.
- **Comprehensive Exploratory Data Analysis (EDA)**: Generates publication-ready charts for target distribution, numerical correlations, conversion rates by month/job/previous outcome/contact channel, and call duration & age distributions.
- **Leak-Free ML Pipeline**: Uses `scikit-learn` `ColumnTransformer` + `Pipeline` (`StandardScaler` + `OneHotEncoder`) with a stratified 80/20 train/test split (`random_state=42`).
- **Dual Evaluation Benchmarks**:
  - **Scenario A (With `duration`)**: Full benchmark matching standard coursework comparisons (highlights post-call target leakage).
  - **Scenario B (Without `duration`)**: Realistic **pre-call** lead scoring using only features known *before* contacting a client.
- **Interactive Live Dashboard**: Local Python web server (`live_app.py`) serving KPIs, EDA visuals, benchmark toggles, and real-time client prediction via `/api/predict`.
- **Executed Jupyter Notebook**: Fully executed [Bank_Marketing_Project.ipynb](Bank_Marketing_Project.ipynb) with all 14 code cells, outputs, and embedded charts.

---

## Project Structure

```text
bank_marketing_project/
├── index.html                       # Vercel-ready static dashboard (client-side live ML)
├── dashboard.html                   # Synced copy of index.html for backward compatibility
├── vercel.json                      # Vercel static deployment config
├── export_static_bundle.py          # Exports exact sklearn weights + data for static hosting
├── bank_marketing_analysis.py       # End-to-end EDA, training & evaluation pipeline
├── build_notebook.py                # Generates Bank_Marketing_Project.ipynb
├── Bank_Marketing_Project.ipynb     # Fully executed notebook (all 8 plots inline)
├── save_model.py                    # Saves pre-call model artifact (precall_model.joblib)
├── live_app.py                      # Optional local HTTP server & /api/predict endpoint
├── requirements.txt                 # Python dependencies
├── .gitignore
├── README.md                        # Project documentation
└── outputs/
    ├── 01_target_distribution.png
    ├── 02_correlation_matrix.png
    ├── 03_eda_conversion_rates.png
    ├── 04_duration_and_age_analysis.png
    ├── 05_model_comparison.png
    ├── 06_confusion_matrices.png
    ├── 07_roc_curves.png
    ├── 08_feature_importance.png
    ├── precall_model.joblib
    ├── static_bundle.json
    ├── monthly_conversion.csv
    ├── job_conversion.csv
    ├── model_metrics_with_duration.csv
    ├── model_metrics_without_duration.csv
    ├── top_features_with_duration.csv
    ├── top_features_without_duration.csv
    ├── classification_reports.txt
    └── dataset_summary.json
```

---

## Dataset Overview

- **Source**: `bankmarketing.csv` (placed in the parent directory of `bank_marketing_project/` or inside it)
- **Raw shape**: `41,188 × 21`
- **Cleaned shape**: `41,176 × 23` (12 exact duplicate rows removed; added `previously_contacted` and `y_bin`)
- **Explicit missing (`NaN`) values**: `0` (undisclosed values are encoded as `"unknown"`, largest being `default`: 8,597 rows / 20.87%)
- **Target distribution (`y`)**:
  - `no`: **36,537 (88.73%)**
  - `yes`: **4,639 (11.27%)**

---

## Key EDA Findings

- **Volume vs. Conversion Paradox by Month**: **May** has the most calls (`13,767`) and total subscriptions (`886`), followed by **August** (`655`) and **July** (`648`), *yet* May has the lowest conversion rate (**`6.44%`**). **March (`50.55%`)**, **December (`48.90%`)**, **September (`44.91%`)**, and **October (`43.93%`)** convert at dramatically higher rates.
- **Previous Campaign Outcome (`poutcome`)**: `success` converts at **`65.11%`**, vs. `failure` (`14.23%`) and `nonexistent` (`8.83%`).
- **Contact Channel**: `cellular` converts at **`14.74%`** — nearly 3× higher than `telephone` (`5.23%`).
- **Top Jobs by Conversion Rate**: `student` (**`31.43%`**), `retired` (**`25.26%`**), and `unemployed` (**`14.20%`**); lowest is `blue-collar` (`6.90%`).
- **Call Duration Leakage**: Mean call duration is **`553.26s`** (median `449s`) for `yes` vs. **`220.87s`** (median `164s`) for `no`. Because call length is only known *after* a call finishes, real-world lead scoring must exclude `duration`.

---

## Model Results

Evaluated on a stratified 80/20 test set (`random_state=42`):

### Scenario A — With `duration` (Full Benchmark; includes post-call leakage)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest (Balanced) | 0.9080 | 0.5720 | 0.7274 | **0.6404** | 0.9474 | 0.6563 |
| Gradient Boosting | 0.9179 | 0.6603 | 0.5593 | 0.6056 | **0.9500** | 0.6608 |
| Logistic Regression (Balanced) | 0.8643 | 0.4494 | 0.9084 | 0.6013 | 0.9403 | 0.5921 |
| Decision Tree | 0.9144 | 0.6509 | 0.5183 | 0.5771 | 0.9321 | 0.6120 |
| Random Forest | 0.9149 | 0.6643 | 0.4946 | 0.5670 | 0.9447 | **0.6612** |
| Logistic Regression | 0.9094 | 0.6512 | 0.4224 | 0.5124 | 0.9390 | 0.6013 |

### Scenario B — Without `duration` (Realistic Pre-Call Targeting)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression (Balanced) | 0.8305 | 0.3595 | 0.6455 | **0.4618** | 0.8003 | 0.4462 |
| Random Forest (Balanced) | 0.8746 | 0.4460 | 0.4677 | 0.4566 | 0.7873 | 0.3909 |
| Random Forest | 0.8936 | 0.5544 | 0.2856 | 0.3770 | 0.7838 | 0.4293 |
| Decision Tree | 0.9001 | 0.6567 | 0.2371 | 0.3484 | 0.7991 | 0.4388 |
| Gradient Boosting | 0.8995 | 0.6488 | 0.2349 | 0.3449 | **0.8089** | **0.4774** |
| Logistic Regression | 0.8983 | 0.6500 | 0.2101 | 0.3176 | 0.8005 | 0.4539 |

### Sample Pre-Call Predictions (`Logistic Regression (Balanced)`, without `duration`)

| Client Profile | Prediction | Probability |
|---|---|---:|
| Student, cellular, Mar, prior success, low euribor | `yes` | **97.62%** |
| Blue-collar, telephone, May, no prior contact, high euribor | `no` | **13.91%** |
| Retired, cellular, Oct, no prior contact, low euribor | `yes` | **91.56%** |

---

## Final Visual Outputs (All 8 Generated Figures)
Index :
https://github.com/yogithagowd2005-1508/Bank-marketing/blob/main/index.html
| 1. Target Distribution | 2. Numerical Correlation Matrix |
|---|---|
| https://github.com/yogithagowd2005-1508/Bank-marketing/blob/main/01_target_distribution.png | https://github.com/yogithagowd2005-1508/Bank-marketing/blob/main/02_correlation_matrix.png |

| 3. EDA Conversion Rates | 4. Call Duration & Age Analysis |
|---|---|
| https://github.com/yogithagowd2005-1508/Bank-marketing/blob/main/03_eda_conversion_rates.png|  https://github.com/yogithagowd2005-1508/Bank-marketing/blob/main/04_duration_and_age_analysis.png|

| 5. Model Performance Comparison | 6. Confusion Matrices |
|---|---|
| https://github.com/yogithagowd2005-1508/Bank-marketing/blob/main/05_model_comparison.png | https://github.com/yogithagowd2005-1508/Bank-marketing/blob/main/06_confusion_matrices.png  |

| 7. ROC Curves | 8. Top 15 Feature Importances |
|---|---|
| https://github.com/yogithagowd2005-1508/Bank-marketing/blob/main/07_roc_curves.png | https://github.com/yogithagowd2005-1508/Bank-marketing/blob/main/08_feature_importance.png |

---

## Deploying to Vercel

The dashboard (`index.html`) is **100% static** — all dataset summaries, chart references (`outputs/*.png`), and the exact fitted `Logistic Regression (Balanced)` weights (`StandardScaler` + `OneHotEncoder` + coefficients) are bundled directly into `index.html`, so **live predictions run right in the browser with no Python backend required**.

- **If deploying the repository root**: `vercel.json` sets `"outputDirectory": "bank_marketing_project"`.
- **If deploying with Root Directory = `bank_marketing_project`**: Vercel serves `index.html` and `outputs/*.png` directly (`bank_marketing_project/vercel.json`).
- **Make sure to commit** `index.html`, `vercel.json`, and the entire `outputs/` folder (including all 8 `.png` images).

---

## Tech Stack

- **Python 3.13**
- **Data & Visualization**: `pandas`, `numpy`, `matplotlib`, `seaborn`
- **Machine Learning**: `scikit-learn`, `joblib`
- **Notebooks**: `jupyter`, `nbformat`, `nbconvert`
- **Live Dashboard**: Python standard library `http.server` + vanilla HTML/CSS/JS

---

## How to Run

### 1. Install Dependencies
```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter nbformat nbconvert
```

### 2. Run the Full Analysis Pipeline
```bash
python bank_marketing_project/bank_marketing_analysis.py
```

### 3. Rebuild & Execute the Jupyter Notebook
```bash
python bank_marketing_project/build_notebook.py
python -m nbconvert --to notebook --execute --inplace bank_marketing_project/Bank_Marketing_Project.ipynb
```

### 4. Launch the Live Interactive Dashboard
```bash
python bank_marketing_project/save_model.py
python bank_marketing_project/live_app.py
```

