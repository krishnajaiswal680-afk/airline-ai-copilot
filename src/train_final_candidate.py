
from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder


ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "data" / "processed" / "train_features.parquet"
TEST_PATH = ROOT / "data" / "processed" / "test_features.parquet"

MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "high_delay_risk"

CAT_COLS = [
    "carrier",
    "origin",
    "dest",
    "flight_number",
]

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
    "lag1_route_on_time_missing",
    "lag1_route_delay_mean_missing",
    "lag1_route_risk_missing",
    "lag1_origin_delay_mean_missing",
    "lag1_origin_risk_missing",
]

FEATURES = CAT_COLS + NUM_COLS

print("Loading train and test feature data...")

train_df = pd.read_parquet(TRAIN_PATH)
test_df = pd.read_parquet(TEST_PATH)

# Final candidate is fitted on all available historical data.
df = pd.concat(
    [train_df, test_df],
    ignore_index=True
)

df = df.sort_values("month").reset_index(drop=True)

X = df[FEATURES]
y = df[TARGET].astype(int)

print("Training rows:", len(X))
print("Feature count:", len(FEATURES))
print("Positive target rate:", round(y.mean(), 4))

# Preprocessing
categorical_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(
            strategy="constant",
            fill_value="UNKNOWN"
        )
    ),
    (
        "encoder",
        OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            max_categories=254
        )
    ),
])

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

preprocessor = ColumnTransformer([
    ("cat", categorical_pipeline, CAT_COLS),
    ("num", numeric_pipeline, NUM_COLS),
])

# Model
classifier = RandomForestClassifier(
    n_estimators=150,
    max_depth=16,
    min_samples_leaf=20,
    max_features="sqrt",
    class_weight="balanced_subsample",
    n_jobs=-1,
    random_state=42,
)

final_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", classifier),
])

print("\nTraining final Random Forest candidate...")

final_pipeline.fit(X, y)

# Save complete pipeline
model_path = MODEL_DIR / "airline_delay_risk_rf.joblib"

joblib.dump(
    final_pipeline,
    model_path
)

# Metadata
metadata = {
    "model_name": "RandomForestClassifier",
    "model_version": "1.0.0",
    "target": TARGET,
    "target_definition": (
        "Proxy label: high_delay_risk = 1 when "
        "on_time_rate < 0.75 OR arr_delay_mean >= 15"
    ),
    "training_data_rows": int(len(df)),
    "training_start": str(df["month"].min()),
    "training_end": str(df["month"].max()),
    "feature_count": len(FEATURES),
    "features": FEATURES,
    "categorical_features": CAT_COLS,
    "numeric_features": NUM_COLS,
    "hyperparameters": {
        "n_estimators": 150,
        "max_depth": 16,
        "min_samples_leaf": 20,
        "max_features": "sqrt",
        "class_weight": "balanced_subsample",
        "random_state": 42,
    },
    "probability_calibration": "None - original probabilities",
    "threshold_policy": (
        "Not fixed. Select only after business alert-capacity "
        "requirements and future validation."
    ),
    "data_granularity": (
        "Monthly aggregated airline route/flight-number records; "
        "not individual flight-event records."
    ),
    "validation_note": (
        "June-July 2026 were used in retrospective evaluation "
        "and are included in this final refit. Independent "
        "future-period validation is still required."
    ),
}

metadata_path = MODEL_DIR / "airline_delay_risk_rf_metadata.json"

with open(metadata_path, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=4)

print("\nFinal candidate saved successfully.")
print("Model:", model_path)
print("Metadata:", metadata_path)

# Quick inference smoke test
sample = X.head(5)

probabilities = final_pipeline.predict_proba(sample)[:, 1]

print("\nSample risk probabilities:")

for i, probability in enumerate(probabilities, start=1):
    print(f"Record {i}: {probability:.4f}")

print("\nPipeline training and inference smoke test completed.")
