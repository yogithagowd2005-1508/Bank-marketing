"""Lightweight local web server for the Bank Marketing Live Dashboard."""

from __future__ import annotations

import csv
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
HTML_PATH = BASE_DIR / "index.html"
MODEL_PATH = OUTPUT_DIR / "precall_model.joblib"
PORT = 8050

# Load model + precomputed data once at startup
MODEL_PAYLOAD = joblib.load(MODEL_PATH)
PIPE = MODEL_PAYLOAD["pipeline"]
FEATURE_COLS = MODEL_PAYLOAD["feature_cols"]
MODEL_NAME = MODEL_PAYLOAD["model_name"]
CAT_OPTIONS = MODEL_PAYLOAD["options"]


def read_csv_rows(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


DASHBOARD_DATA = {
    "summary": json.loads((OUTPUT_DIR / "dataset_summary.json").read_text(encoding="utf-8")),
    "monthly": read_csv_rows(OUTPUT_DIR / "monthly_conversion.csv"),
    "jobs": read_csv_rows(OUTPUT_DIR / "job_conversion.csv"),
    "metrics_with": read_csv_rows(OUTPUT_DIR / "model_metrics_with_duration.csv"),
    "metrics_without": read_csv_rows(OUTPUT_DIR / "model_metrics_without_duration.csv"),
    "options": CAT_OPTIONS,
    "model_name": MODEL_NAME,
}


class DashboardHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: dict, status: int = 200) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        if path in ("/", "/index.html", "/dashboard.html"):
            content = HTML_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return

        if path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return

        if path == "/api/dashboard":
            self._send_json(DASHBOARD_DATA)
            return

        if path.startswith("/outputs/"):
            rel = path[len("/outputs/"):]
            target = (OUTPUT_DIR / rel).resolve()
            if OUTPUT_DIR.resolve() in target.parents and target.is_file():
                ctype, _ = mimetypes.guess_type(str(target))
                data = target.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", ctype or "application/octet-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

        self.send_error(404, "Not found")

    def do_POST(self) -> None:
        if self.path.split("?")[0] != "/api/predict":
            self.send_error(404, "Not found")
            return

        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        row = dict(body)
        row["previously_contacted"] = 1 if float(row.get("pdays", 999)) != 999 else 0
        df_in = pd.DataFrame([row])[FEATURE_COLS]
        prob = float(PIPE.predict_proba(df_in)[0, 1])
        pred = "yes" if int(PIPE.predict(df_in)[0]) == 1 else "no"
        self._send_json({
            "predicted_class": pred,
            "prob_subscribe_pct": round(prob * 100, 2),
        })

    def log_message(self, format: str, *args) -> None:
        # Keep console output clean
        return


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", PORT), DashboardHandler)
    print(f"Bank Marketing Live Dashboard running at http://127.0.0.1:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
