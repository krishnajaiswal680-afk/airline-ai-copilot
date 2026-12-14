
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"

TARGET = "high_delay_risk"
VALIDATION_MONTH = pd.Timestamp("2026-05-01")

CAT_COLS = ["carrier", "origin", "dest", "flight_number"]

NUM_COLS = [
    "flight_month",
    "month_sin",
    "month_cos",
    "lag1_route_on_time",
    "lag1_route_delay_mean",
    "lag1_route_risk",
    "lag1_origin_delay_mean",
    "lag1_origin_risk",
    "carrier_hist_risk",
    "route_hist_risk",
    "origin_hist_risk",
    "dest_hist_risk",
    
]

FEATURES = CAT_COLS + NUM_COLS


def prepare_x(df):
    X = df[FEATURES].copy()

    for col in CAT_COLS:
        X[col] = X[col].fillna("UNKNOWN").astype(str)

    return X


def make_model():
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    max_categories=254,
                ),
                CAT_COLS,
            ),
            (
                "num",
                SimpleImputer(strategy="median"),
                NUM_COLS,
            ),
        ]
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.07,
            max_leaf_nodes=63,
            min_samples_leaf=50,
            categorical_features=[0, 1, 2, 3],
            random_state=42,
        )),
    ])


# Load chronologically engineered datasets
train = pd.read_parquet(DATA / "train_features.parquet")
test = pd.read_parquet(DATA / "test_features.parquet")

# May is validation; June and July remain untouched.
fit_df = train[train["month"] < VALIDATION_MONTH].copy()
val_df = train[train["month"] == VALIDATION_MONTH].copy()

if val_df.empty:
    raise ValueError("May 2026 validation rows not found.")

if fit_df.empty:
    raise ValueError("Training rows before May not found.")

model = make_model()

print("Fitting on August 2025 - April 2026...")
model.fit(
    prepare_x(fit_df),
    fit_df[TARGET].astype(int),
)

val_y = val_df[TARGET].astype(int)
val_probs = model.predict_proba(prepare_x(val_df))[:, 1]

# Select threshold using May validation only.
thresholds = np.arange(0.20, 0.81, 0.05)

threshold_results = []

for threshold in thresholds:
    predictions = (val_probs >= threshold).astype(int)

    threshold_results.append({
        "threshold": round(float(threshold), 2),
        "precision": precision_score(
            val_y, predictions, zero_division=0
        ),
        "recall": recall_score(
            val_y, predictions, zero_division=0
        ),
        "f1": f1_score(
            val_y, predictions, zero_division=0
        ),
    })

threshold_df = pd.DataFrame(threshold_results)

# Highest F1 on May validation.
best = threshold_df.sort_values(
    ["f1", "threshold"],
    ascending=[False, False],
).iloc[0]

best_threshold = float(best["threshold"])

print("\nMay validation threshold results:")
print(threshold_df.round(4).to_string(index=False))

print("\nSelected threshold:", best_threshold)

# Refit on all available training data through May.
final_model = make_model()

final_model.fit(
    prepare_x(train),
    train[TARGET].astype(int),
)

# Evaluate June and July separately.
results = {}

for month, month_df in test.groupby("month", sort=True):

    y = month_df[TARGET].astype(int)

    probabilities = final_model.predict_proba(
        prepare_x(month_df)
    )[:, 1]

    predictions = (
        probabilities >= best_threshold
    ).astype(int)

    metrics = {
        "rows": int(len(month_df)),
        "positive_rate": round(float(y.mean()), 4),
        "roc_auc": round(float(roc_auc_score(y, probabilities)), 4),
        "pr_auc": round(float(average_precision_score(y, probabilities)), 4),
        "precision": round(float(precision_score(y, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(y, predictions, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y, predictions).tolist(),
    }

    results[str(month.date())] = metrics

    print(f"\nMonth: {month:%Y-%m}")
    print(json.dumps(metrics, indent=2))
    print(classification_report(y, predictions, zero_division=0))

# Save separate candidate model; do not overwrite original.
joblib.dump(
    final_model,
    MODELS / "delay_risk_model_tuned_candidate.joblib",
)

output = {
    "validation_month": "2026-05",
    "selected_threshold": best_threshold,
    "validation_metrics": best.to_dict(),
    "test_metrics_by_month": results,
}

with open(
    MODELS / "threshold_validation_results.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(output, f, indent=2, default=float)

print("\nSaved threshold validation results.")
