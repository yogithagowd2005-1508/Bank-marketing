"""Build Vercel-ready static index.html (and synced dashboard.html) with embedded data & exact ML weights."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = BASE_DIR / "outputs" / "static_bundle.json"
INDEX_PATH = BASE_DIR / "index.html"
DASHBOARD_PATH = BASE_DIR / "dashboard.html"


def main() -> None:
    bundle = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
    bundle_js = json.dumps(bundle, separators=(",", ":")).replace("</", "<\\/")

    html = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Bank Marketing — Term Deposit Prediction Dashboard</title>
  <link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='8' fill='%231d4ed8'/%3E%3Cpath d='M7 22V14h4v8H7zm7 0V10h4v12h-4zm7 0v-6h4v6h-4z' fill='white'/%3E%3C/svg%3E" />
  <style>
    :root {
      --bg: #f4f7fb;
      --surface: #ffffff;
      --border: #dfe6f0;
      --text: #152238;
      --muted: #5a6b82;
      --primary: #1d4ed8;
      --primary-light: #e8efff;
      --success: #15803d;
      --success-bg: #dcfce7;
      --warn: #b45309;
      --warn-bg: #fef3c7;
      --danger: #b91c1c;
      --danger-bg: #fee2e2;
      --shadow: 0 4px 16px rgba(21, 34, 56, 0.06);
      --radius: 14px;
    }

    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }

    header {
      background: linear-gradient(125deg, #0f2957 0%, #1d4ed8 100%);
      color: #fff;
      padding: 24px 32px;
      box-shadow: 0 4px 18px rgba(15, 41, 87, 0.22);
    }
    .header-inner {
      max-width: 1260px;
      margin: 0 auto;
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
    }
    header h1 {
      margin: 0;
      font-size: 1.5rem;
      letter-spacing: -0.02em;
    }
    header p {
      margin: 4px 0 0;
      font-size: 0.92rem;
      color: #dbeafe;
    }
    .live-pill {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      background: rgba(255, 255, 255, 0.14);
      border: 1px solid rgba(255, 255, 255, 0.28);
      border-radius: 999px;
      padding: 6px 14px;
      font-size: 0.85rem;
      font-weight: 600;
    }
    .live-dot {
      width: 9px;
      height: 9px;
      background: #4ade80;
      border-radius: 50%;
      box-shadow: 0 0 0 4px rgba(74, 222, 128, 0.25);
    }

    nav {
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      position: sticky;
      top: 0;
      z-index: 20;
    }
    .nav-inner {
      max-width: 1260px;
      margin: 0 auto;
      display: flex;
      gap: 4px;
      padding: 0 24px;
      overflow-x: auto;
    }
    .tab-btn {
      border: none;
      background: transparent;
      color: var(--muted);
      font-size: 0.93rem;
      font-weight: 600;
      padding: 15px 18px;
      cursor: pointer;
      border-bottom: 3px solid transparent;
      transition: 0.15s ease;
      white-space: nowrap;
    }
    .tab-btn:hover { color: var(--primary); }
    .tab-btn.active {
      color: var(--primary);
      border-bottom-color: var(--primary);
    }

    main {
      max-width: 1260px;
      margin: 24px auto 48px;
      padding: 0 24px;
    }
    .panel { display: none; }
    .panel.active { display: block; }

    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 16px;
      margin-bottom: 22px;
    }
    .kpi-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 18px 20px;
      box-shadow: var(--shadow);
    }
    .kpi-label {
      font-size: 0.8rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
      font-weight: 600;
    }
    .kpi-val {
      font-size: 1.75rem;
      font-weight: 800;
      margin-top: 6px;
      color: var(--text);
    }
    .kpi-sub {
      font-size: 0.82rem;
      color: var(--muted);
      margin-top: 4px;
    }

    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 20px 22px;
      box-shadow: var(--shadow);
      margin-bottom: 20px;
    }
    .card h2 {
      margin: 0 0 12px;
      font-size: 1.12rem;
    }
    .card p.desc {
      margin: 0 0 14px;
      color: var(--muted);
      font-size: 0.9rem;
    }

    .two-col {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
      gap: 20px;
    }

    .gallery-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
      gap: 20px;
    }
    @media (max-width: 600px) {
      .gallery-grid { grid-template-columns: 1fr; }
    }
    .gallery-item h3 {
      margin: 0 0 4px;
      font-size: 1rem;
    }
    .gallery-item p {
      margin: 0 0 12px;
      font-size: 0.86rem;
      color: var(--muted);
    }

    .insights-list {
      margin: 0;
      padding-left: 20px;
    }
    .insights-list li {
      margin-bottom: 10px;
      font-size: 0.94rem;
    }

    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.9rem;
    }
    th, td {
      padding: 10px 12px;
      border-bottom: 1px solid var(--border);
      text-align: left;
    }
    th {
      background: #f1f5fb;
      font-weight: 700;
      font-size: 0.82rem;
      text-transform: uppercase;
      letter-spacing: 0.03em;
      color: #334155;
    }
    td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
    tr.best-row td { background: #eff6ff; font-weight: 600; }

    .badge {
      display: inline-block;
      padding: 2px 9px;
      border-radius: 999px;
      font-size: 0.76rem;
      font-weight: 700;
    }
    .badge-high { background: var(--success-bg); color: var(--success); }
    .badge-med { background: var(--warn-bg); color: var(--warn); }
    .badge-low { background: var(--danger-bg); color: var(--danger); }

    .chart-img {
      width: 100%;
      height: auto;
      border-radius: 10px;
      border: 1px solid var(--border);
      display: block;
      background: #fff;
      cursor: zoom-in;
      transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .chart-img:hover {
      box-shadow: 0 6px 20px rgba(21, 34, 56, 0.12);
    }

    .toggle-group {
      display: inline-flex;
      background: #edf2f9;
      padding: 4px;
      border-radius: 10px;
      margin-bottom: 16px;
      gap: 4px;
      flex-wrap: wrap;
    }
    .toggle-btn {
      border: none;
      background: transparent;
      padding: 8px 16px;
      border-radius: 8px;
      font-weight: 600;
      font-size: 0.88rem;
      cursor: pointer;
      color: var(--muted);
    }
    .toggle-btn.active {
      background: #fff;
      color: var(--primary);
      box-shadow: 0 2px 6px rgba(0, 0, 0, 0.08);
    }

    .predictor-layout {
      display: grid;
      grid-template-columns: 1.55fr 1fr;
      gap: 20px;
      align-items: start;
    }
    @media (max-width: 900px) {
      .predictor-layout { grid-template-columns: 1fr; }
    }

    .form-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 14px;
    }
    label {
      display: flex;
      flex-direction: column;
      gap: 5px;
      font-size: 0.82rem;
      font-weight: 600;
      color: #334155;
    }
    select, input {
      padding: 8px 10px;
      border: 1px solid #cbd5e1;
      border-radius: 8px;
      font-size: 0.9rem;
      background: #fff;
      color: var(--text);
    }
    select:focus, input:focus {
      outline: none;
      border-color: var(--primary);
      box-shadow: 0 0 0 3px rgba(29, 78, 216, 0.14);
    }

    .preset-row {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 16px;
    }
    .preset-btn {
      border: 1px solid var(--border);
      background: #f8fafc;
      color: var(--text);
      border-radius: 8px;
      padding: 7px 12px;
      font-size: 0.82rem;
      font-weight: 600;
      cursor: pointer;
    }
    .preset-btn:hover { background: var(--primary-light); border-color: #93c5fd; color: var(--primary); }

    .predict-btn {
      margin-top: 18px;
      width: 100%;
      background: var(--primary);
      color: #fff;
      border: none;
      border-radius: 10px;
      padding: 12px 18px;
      font-size: 0.98rem;
      font-weight: 700;
      cursor: pointer;
      transition: 0.15s ease;
    }
    .predict-btn:hover { background: #1e40af; }

    .result-box {
      text-align: center;
      padding: 26px 20px;
    }
    .prob-big {
      font-size: 3.1rem;
      font-weight: 800;
      line-height: 1.05;
      margin: 12px 0 8px;
    }
    .meter-track {
      height: 14px;
      background: #e2e8f0;
      border-radius: 999px;
      overflow: hidden;
      margin: 16px 0;
    }
    .meter-fill {
      height: 100%;
      width: 0%;
      border-radius: 999px;
      transition: width 0.35s ease, background 0.35s ease;
    }
    .verdict {
      display: inline-block;
      padding: 6px 16px;
      border-radius: 999px;
      font-weight: 800;
      font-size: 0.92rem;
    }
    .verdict-yes { background: var(--success-bg); color: var(--success); }
    .verdict-no { background: var(--danger-bg); color: var(--danger); }

    .alert {
      background: #fffbeb;
      border: 1px solid #fde68a;
      color: #92400e;
      padding: 12px 16px;
      border-radius: 10px;
      font-size: 0.88rem;
      margin-bottom: 16px;
    }

    footer {
      max-width: 1260px;
      margin: 0 auto 36px;
      padding: 0 24px;
      color: var(--muted);
      font-size: 0.84rem;
      text-align: center;
    }

    /* Lightbox */
    .lightbox {
      display: none;
      position: fixed;
      inset: 0;
      background: rgba(10, 18, 32, 0.84);
      z-index: 100;
      align-items: center;
      justify-content: center;
      padding: 24px;
      cursor: zoom-out;
    }
    .lightbox.open { display: flex; }
    .lightbox img {
      max-width: 96vw;
      max-height: 90vh;
      border-radius: 10px;
      background: #fff;
      box-shadow: 0 20px 60px rgba(0, 0, 0, 0.45);
    }
  </style>
</head>
<body>
  <header>
    <div class="header-inner">
      <div>
        <h1>Bank Marketing — Term Deposit Prediction Dashboard</h1>
        <p>Interactive EDA, all 8 visual outputs, model benchmarks, and instant pre-call lead scoring (<code>bankmarketing.csv</code>)</p>
      </div>
      <div class="live-pill"><span class="live-dot"></span>Instant In-Browser ML Active</div>
    </div>
  </header>

  <nav>
    <div class="nav-inner">
      <button class="tab-btn active" data-tab="overview">Overview</button>
      <button class="tab-btn" data-tab="predictor">Live Predictor</button>
      <button class="tab-btn" data-tab="eda">EDA Charts</button>
      <button class="tab-btn" data-tab="models">Model Comparison</button>
      <button class="tab-btn" data-tab="gallery">All 8 Output Images</button>
    </div>
  </nav>

  <main>
    <!-- OVERVIEW -->
    <section id="overview" class="panel active">
      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-label">Cleaned Clients</div>
          <div class="kpi-val" id="kpi-rows">41,176</div>
          <div class="kpi-sub">12 duplicates removed from 41,188</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Subscription Rate</div>
          <div class="kpi-val" id="kpi-rate">11.27%</div>
          <div class="kpi-sub">4,639 yes / 36,537 no</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Best Benchmark F1</div>
          <div class="kpi-val" id="kpi-f1-a">0.6404</div>
          <div class="kpi-sub">Random Forest (Balanced), w/ duration</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Best Pre-Call ROC-AUC</div>
          <div class="kpi-val" id="kpi-auc-b">0.8089</div>
          <div class="kpi-sub">Gradient Boosting, no duration</div>
        </div>
      </div>

      <div class="two-col">
        <div class="card">
          <h2>Key Data-Driven Takeaways</h2>
          <ul class="insights-list">
            <li><strong>Volume vs. Conversion Paradox:</strong> <strong>May</strong> has the most calls (<code>13,767</code>) and most subscriptions (<code>886</code>), yet the <em>lowest</em> conversion rate (<strong>6.44%</strong>). <strong>March (50.55%)</strong>, <strong>December (48.90%)</strong>, <strong>September (44.91%)</strong>, and <strong>October (43.93%)</strong> convert dramatically higher.</li>
            <li><strong>Prior Campaign Success:</strong> Clients who converted previously subscribe at <strong>65.11%</strong> (vs. 8.83% for never-contacted clients).</li>
            <li><strong>Contact Channel:</strong> <code>cellular</code> calls convert at <strong>14.74%</strong> — nearly 3× higher than landline <code>telephone</code> (<strong>5.23%</strong>).</li>
            <li><strong>Top Customer Segments:</strong> <code>student</code> (<strong>31.43%</strong>) and <code>retired</code> (<strong>25.26%</strong>) lead conversion; <code>blue-collar</code> is lowest (<strong>6.90%</strong>).</li>
            <li><strong>Target Leakage Warning:</strong> Mean call duration is <strong>553.26s</strong> for <code>yes</code> vs. <strong>220.87s</strong> for <code>no</code>. Live pre-call scoring uses the <strong>no-duration</strong> model.</li>
          </ul>
        </div>
        <div class="card">
          <h2>Target Class Distribution</h2>
          <img class="chart-img" src="outputs/01_target_distribution.png" alt="Target distribution chart" />
        </div>
      </div>

      <div class="card">
        <h2>Monthly Contact Volume &amp; Conversion Rate</h2>
        <div style="overflow-x:auto;">
          <table id="monthly-table">
            <thead>
              <tr><th>Month</th><th class="num">Total Calls</th><th class="num">Subscribed</th><th class="num">Conversion Rate</th><th>Tier</th></tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- LIVE PREDICTOR -->
    <section id="predictor" class="panel">
      <div class="alert">
        <strong>Real-Time Pre-Call Inference (Works on Vercel &amp; Offline):</strong> Predictions run directly in your browser using the exact fitted <code>StandardScaler</code> + <code>OneHotEncoder</code> + <code>Logistic Regression (Balanced)</code> weights (<strong>without <code>duration</code></strong>), matching scikit-learn to <code>&lt; 1e-10</code>.
      </div>
      <div class="predictor-layout">
        <div class="card">
          <h2>Client Profile Inputs</h2>
          <div class="preset-row">
            <button type="button" class="preset-btn" data-preset="student">Preset: High-Intent Student</button>
            <button type="button" class="preset-btn" data-preset="bluecollar">Preset: Low-Intent Cold Call</button>
            <button type="button" class="preset-btn" data-preset="retired">Preset: Retired Cellular Lead</button>
          </div>
          <form id="predict-form">
            <div class="form-grid">
              <label>Age <input type="number" name="age" min="17" max="98" value="32" required /></label>
              <label>Job <select name="job"></select></label>
              <label>Marital <select name="marital"></select></label>
              <label>Education <select name="education"></select></label>
              <label>Credit Default <select name="default"></select></label>
              <label>Housing Loan <select name="housing"></select></label>
              <label>Personal Loan <select name="loan"></select></label>
              <label>Contact Channel <select name="contact"></select></label>
              <label>Month <select name="month"></select></label>
              <label>Day of Week <select name="day_of_week"></select></label>
              <label>Campaign Contacts <input type="number" name="campaign" min="1" max="56" value="1" required /></label>
              <label>Days Since Last (999=never) <input type="number" name="pdays" min="0" max="999" value="6" required /></label>
              <label>Previous Contacts <input type="number" name="previous" min="0" max="7" value="1" required /></label>
              <label>Previous Outcome <select name="poutcome"></select></label>
              <label>Emp. Var. Rate <input type="number" step="any" name="emp.var.rate" value="-1.8" required /></label>
              <label>Cons. Price Idx <input type="number" step="any" name="cons.price.idx" value="92.893" required /></label>
              <label>Cons. Conf. Idx <input type="number" step="any" name="cons.conf.idx" value="-46.2" required /></label>
              <label>Euribor 3M <input type="number" step="any" name="euribor3m" value="1.299" required /></label>
              <label>Nr. Employed <input type="number" step="any" name="nr.employed" value="5099.1" required /></label>
            </div>
            <button type="submit" class="predict-btn">Score Client Live</button>
          </form>
        </div>

        <div class="card result-box">
          <h2>Predicted Subscription Likelihood</h2>
          <div id="pred-verdict" class="verdict verdict-yes">—</div>
          <div id="pred-prob" class="prob-big">—%</div>
          <div class="meter-track"><div id="pred-meter" class="meter-fill"></div></div>
          <p id="pred-desc" class="desc">Adjust any input on the left and click <strong>Score Client Live</strong>.</p>
          <hr style="border:none;border-top:1px solid var(--border);margin:18px 0;" />
          <div style="text-align:left;font-size:0.84rem;color:var(--muted);">
            <strong>Model:</strong> <span id="pred-model-name">Logistic Regression (Balanced)</span><br />
            <strong>Inference Engine:</strong> Exact client-side JS weights (zero server latency)<br />
            <strong>Decision threshold:</strong> 50.0% (class-balanced weights optimize recall &amp; F1 on the 11.27% positive class).
          </div>
        </div>
      </div>
    </section>

    <!-- EDA CHARTS -->
    <section id="eda" class="panel">
      <div class="card">
        <h2>Conversion Rates by Month, Job, Previous Outcome &amp; Contact Channel</h2>
        <img class="chart-img" src="outputs/03_eda_conversion_rates.png" alt="EDA conversion rates" />
      </div>
      <div class="two-col">
        <div class="card">
          <h2>Correlation Matrix (Numerical Features)</h2>
          <img class="chart-img" src="outputs/02_correlation_matrix.png" alt="Correlation matrix" />
        </div>
        <div class="card">
          <h2>Call Duration &amp; Age vs. Subscription</h2>
          <img class="chart-img" src="outputs/04_duration_and_age_analysis.png" alt="Duration and age analysis" />
          <h2 style="margin-top:18px;">Job Conversion Breakdown</h2>
          <div style="overflow-x:auto;max-height:260px;">
            <table id="job-table">
              <thead><tr><th>Job</th><th class="num">Total</th><th class="num">Subscribed</th><th class="num">Rate</th></tr></thead>
              <tbody></tbody>
            </table>
          </div>
        </div>
      </div>
    </section>

    <!-- MODELS -->
    <section id="models" class="panel">
      <div class="card">
        <h2>Classification Benchmarks (Stratified 80/20 Test Set)</h2>
        <div class="toggle-group">
          <button type="button" class="toggle-btn active" data-scenario="with">Scenario A: With duration (Full Benchmark)</button>
          <button type="button" class="toggle-btn" data-scenario="without">Scenario B: Without duration (Pre-Call Realistic)</button>
        </div>
        <div style="overflow-x:auto;">
          <table id="metrics-table">
            <thead>
              <tr>
                <th>Model</th>
                <th class="num">Accuracy</th>
                <th class="num">Precision</th>
                <th class="num">Recall</th>
                <th class="num">F1-Score</th>
                <th class="num">ROC-AUC</th>
                <th class="num">PR-AUC</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <h2>Metric Comparison Across Both Scenarios</h2>
        <img class="chart-img" src="outputs/05_model_comparison.png" alt="Model comparison chart" />
      </div>

      <div class="two-col">
        <div class="card">
          <h2>ROC Curves</h2>
          <img class="chart-img" src="outputs/07_roc_curves.png" alt="ROC curves" />
        </div>
        <div class="card">
          <h2>Confusion Matrices</h2>
          <img class="chart-img" src="outputs/06_confusion_matrices.png" alt="Confusion matrices" />
        </div>
      </div>

      <div class="card">
        <h2>Top 15 Random Forest Feature Importances</h2>
        <img class="chart-img" src="outputs/08_feature_importance.png" alt="Feature importance" />
      </div>
    </section>

    <!-- ALL 8 OUTPUT IMAGES GALLERY -->
    <section id="gallery" class="panel">
      <div class="card">
        <h2>Complete Final Output Gallery (All 8 Figures)</h2>
        <p class="desc">Every visualization generated by <code>bank_marketing_analysis.py</code>. Click any chart to zoom in full screen.</p>
        <div id="gallery-grid" class="gallery-grid"></div>
      </div>
    </section>
  </main>

  <footer>
    Bank Marketing Term Deposit Prediction &bull; Static Vercel-Ready Dashboard &bull; Dataset: <code>bankmarketing.csv</code> (41,176 cleaned records)
  </footer>

  <div id="lightbox" class="lightbox" role="dialog" aria-label="Full-size chart preview">
    <img id="lightbox-img" src="" alt="Enlarged chart" />
  </div>

  <script>
    const BUNDLE = __BUNDLE_JSON__;

    const PRESETS = {
      student: {
        age: 32, job: "student", marital: "single", education: "university.degree",
        default: "no", housing: "no", loan: "no", contact: "cellular",
        month: "mar", day_of_week: "tue", campaign: 1, pdays: 6, previous: 1,
        poutcome: "success", "emp.var.rate": -1.8, "cons.price.idx": 92.893,
        "cons.conf.idx": -46.2, euribor3m: 1.299, "nr.employed": 5099.1
      },
      bluecollar: {
        age: 48, job: "blue-collar", marital: "married", education: "basic.9y",
        default: "unknown", housing: "yes", loan: "no", contact: "telephone",
        month: "may", day_of_week: "mon", campaign: 4, pdays: 999, previous: 0,
        poutcome: "nonexistent", "emp.var.rate": 1.1, "cons.price.idx": 93.994,
        "cons.conf.idx": -36.4, euribor3m: 4.857, "nr.employed": 5191.0
      },
      retired: {
        age: 66, job: "retired", marital: "married", education: "high.school",
        default: "no", housing: "no", loan: "no", contact: "cellular",
        month: "oct", day_of_week: "thu", campaign: 1, pdays: 999, previous: 0,
        poutcome: "nonexistent", "emp.var.rate": -1.1, "cons.price.idx": 94.601,
        "cons.conf.idx": -49.5, euribor3m: 0.985, "nr.employed": 4963.6
      }
    };

    // Exact scikit-learn LogisticRegression (StandardScaler + OneHotEncoder) inference in JS
    function predictClient(row) {
      const m = BUNDLE.model;
      const sample = Object.assign({}, row, {
        previously_contacted: Number(row.pdays) !== 999 ? 1 : 0,
      });

      let z = m.intercept;
      let idx = 0;

      for (let i = 0; i < m.numeric_features.length; i++) {
        const col = m.numeric_features[i];
        const x = (Number(sample[col]) - m.scaler_mean[i]) / m.scaler_scale[i];
        z += m.coef[idx++] * x;
      }

      for (let i = 0; i < m.categorical_features.length; i++) {
        const col = m.categorical_features[i];
        const val = String(sample[col]);
        const cats = m.encoder_categories[i];
        for (let j = 0; j < cats.length; j++) {
          if (val === cats[j]) {
            z += m.coef[idx];
          }
          idx++;
        }
      }

      const prob = 1 / (1 + Math.exp(-z));
      return {
        predicted_class: prob >= 0.5 ? "yes" : "no",
        prob_subscribe_pct: Math.round(prob * 10000) / 100,
      };
    }

    // Tab switching
    document.querySelectorAll(".tab-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
        document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
        btn.classList.add("active");
        document.getElementById(btn.dataset.tab).classList.add("active");
      });
    });

    // Scenario toggle
    document.querySelectorAll(".toggle-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".toggle-btn").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        renderMetrics(btn.dataset.scenario === "with" ? BUNDLE.metrics_with : BUNDLE.metrics_without);
      });
    });

    function renderMetrics(rows) {
      const tbody = document.querySelector("#metrics-table tbody");
      tbody.innerHTML = rows.map((r, i) => `
        <tr class="${i === 0 ? 'best-row' : ''}">
          <td>${r.Model}${i === 0 ? ' <span class="badge badge-high">Best F1</span>' : ''}</td>
          <td class="num">${Number(r.Accuracy).toFixed(4)}</td>
          <td class="num">${Number(r.Precision).toFixed(4)}</td>
          <td class="num">${Number(r.Recall).toFixed(4)}</td>
          <td class="num">${Number(r['F1-Score']).toFixed(4)}</td>
          <td class="num">${Number(r['ROC-AUC']).toFixed(4)}</td>
          <td class="num">${Number(r['PR-AUC']).toFixed(4)}</td>
        </tr>
      `).join("");
    }

    function applyPreset(key) {
      const form = document.getElementById("predict-form");
      Object.entries(PRESETS[key]).forEach(([k, v]) => {
        const el = form.elements[k];
        if (el) el.value = v;
      });
      runPrediction();
    }

    document.querySelectorAll(".preset-btn").forEach(btn => {
      btn.addEventListener("click", () => applyPreset(btn.dataset.preset));
    });

    function runPrediction() {
      const form = document.getElementById("predict-form");
      const payload = {};
      new FormData(form).forEach((v, k) => {
        const el = form.elements[k];
        payload[k] = (el && el.type === "number") ? Number(v) : v;
      });

      const out = predictClient(payload);
      const prob = out.prob_subscribe_pct;
      const isYes = out.predicted_class === "yes";

      const verdictEl = document.getElementById("pred-verdict");
      const probEl = document.getElementById("pred-prob");
      const meterEl = document.getElementById("pred-meter");
      const descEl = document.getElementById("pred-desc");

      verdictEl.textContent = isYes ? "LIKELY TO SUBSCRIBE (YES)" : "UNLIKELY TO SUBSCRIBE (NO)";
      verdictEl.className = "verdict " + (isYes ? "verdict-yes" : "verdict-no");
      probEl.textContent = prob.toFixed(2) + "%";
      probEl.style.color = isYes ? "var(--success)" : "var(--danger)";
      meterEl.style.width = Math.min(100, Math.max(2, prob)) + "%";
      meterEl.style.background = prob >= 65 ? "#16a34a" : (prob >= 40 ? "#d97706" : "#dc2626");
      descEl.innerHTML = isYes
        ? "<strong>Priority lead:</strong> Schedule outreach on this client profile — strong predicted conversion odds."
        : "<strong>Low priority lead:</strong> Consider deprioritizing or shifting to a better campaign window/channel.";
    }

    document.getElementById("predict-form").addEventListener("submit", e => {
      e.preventDefault();
      runPrediction();
    });

    // Lightbox zoom
    const lightbox = document.getElementById("lightbox");
    const lightboxImg = document.getElementById("lightbox-img");
    function attachZoom(root) {
      root.querySelectorAll(".chart-img").forEach(img => {
        img.addEventListener("click", () => {
          lightboxImg.src = img.src;
          lightboxImg.alt = img.alt;
          lightbox.classList.add("open");
        });
      });
    }
    lightbox.addEventListener("click", () => lightbox.classList.remove("open"));
    document.addEventListener("keydown", e => {
      if (e.key === "Escape") lightbox.classList.remove("open");
    });

    function init() {
      const ds = BUNDLE.summary.data_summary;
      document.getElementById("kpi-rows").textContent = ds.clean_shape[0].toLocaleString();
      document.getElementById("kpi-rate").textContent = ds.target_pct.yes.toFixed(2) + "%";
      document.getElementById("kpi-f1-a").textContent = BUNDLE.summary.best_with_duration_by_f1["F1-Score"].toFixed(4);
      document.getElementById("kpi-auc-b").textContent = BUNDLE.summary.best_without_duration_by_auc["ROC-AUC"].toFixed(4);
      document.getElementById("pred-model-name").textContent = BUNDLE.model.model_name;

      // Populate select options
      const form = document.getElementById("predict-form");
      Object.entries(BUNDLE.options).forEach(([col, vals]) => {
        const sel = form.elements[col];
        if (sel && sel.tagName === "SELECT") {
          sel.innerHTML = vals.map(v => `<option value="${v}">${v}</option>`).join("");
        }
      });

      // Monthly table
      document.querySelector("#monthly-table tbody").innerHTML = BUNDLE.monthly.map(m => {
        const r = Number(m.rate_pct);
        const tier = r >= 40 ? '<span class="badge badge-high">High</span>'
          : (r >= 15 ? '<span class="badge badge-med">Medium</span>' : '<span class="badge badge-low">Low</span>');
        return `<tr>
          <td><strong>${m.month.toUpperCase()}</strong></td>
          <td class="num">${Number(m.total).toLocaleString()}</td>
          <td class="num">${Number(m.subscribed).toLocaleString()}</td>
          <td class="num">${r.toFixed(2)}%</td>
          <td>${tier}</td>
        </tr>`;
      }).join("");

      // Job table
      document.querySelector("#job-table tbody").innerHTML = BUNDLE.jobs.map(j => `
        <tr>
          <td>${j.job}</td>
          <td class="num">${Number(j.total).toLocaleString()}</td>
          <td class="num">${Number(j.subscribed).toLocaleString()}</td>
          <td class="num">${Number(j.rate_pct).toFixed(2)}%</td>
        </tr>
      `).join("");

      // All 8 Output Images gallery
      document.getElementById("gallery-grid").innerHTML = BUNDLE.images.map(item => `
        <div class="gallery-item card" style="margin-bottom:0;">
          <h3>${item.title}</h3>
          <p>${item.desc}</p>
          <img class="chart-img" src="${item.file}" alt="${item.title}" loading="lazy" />
        </div>
      `).join("");

      renderMetrics(BUNDLE.metrics_with);
      applyPreset("student");
      attachZoom(document);
    }

    init();
  </script>
</body>
</html>
""".replace("__BUNDLE_JSON__", bundle_js)

    INDEX_PATH.write_text(html, encoding="utf-8")
    shutil.copyfile(INDEX_PATH, DASHBOARD_PATH)
    print(f"Built Vercel-ready static dashboard:\n  - {INDEX_PATH} ({INDEX_PATH.stat().st_size:,} bytes)\n  - {DASHBOARD_PATH} ({DASHBOARD_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
