"""Train and save the best pre-call model (without duration) for the live dashboard."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parent / "bankmarketing.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = OUTPUT_DIR / "precall_model.joblib"


def main() -> None:
    df = pd.read_csv(DATA_PATH).drop_duplicates().copy()
    df["previously_contacted"] = (df["pdays"] != 999).astype(int)
    df["y_bin"] = (df["y"] == "yes").astype(int)

    feature_cols = [c for c in df.columns if c not in ("y", "y_bin", "duration")]
    X = df[feature_cols]
    y = df["y_bin"]

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "string", "str"]).columns.tolist()

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])

    pipe = Pipeline([
        ("prep", preprocessor),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    pipe.fit(X_train, y_train)

    payload = {
        "pipeline": pipe,
        "feature_cols": feature_cols,
        "model_name": "Logistic Regression (Balanced) — Pre-Call (no duration)",
        "options": {c: sorted(df[c].astype(str).unique().tolist()) for c in cat_cols},
    }
    joblib.dump(payload, MODEL_PATH)
    print(f"Saved pre-call model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
