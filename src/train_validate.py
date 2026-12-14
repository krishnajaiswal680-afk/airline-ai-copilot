
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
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


# --------------------------------------------------
# CONFIG
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"

MODEL_DIR.mkdir(exist_ok=True)

TARGET = "high_delay_risk"
THRESHOLD = 0.45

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
]

FEATURES = CAT_COLS + NUM_COLS


# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

train = pd.read_parquet(
    DATA_DIR / "train_features.parquet"
)

test = pd.read_parquet(
    DATA_DIR / "test_features.parquet"
)

print("Train shape:", train.shape)
print("Test shape:", test.shape)

print("\nTrain target distribution:")
print(train[TARGET].value_counts(normalize=True))

print("\nTest target distribution:")
print(test[TARGET].value_counts(normalize=True))

print("\nTest month distribution:")
print(test.groupby("month")[TARGET].agg(["count", "mean"]))


# --------------------------------------------------
# 2. VALIDATE FEATURES
# --------------------------------------------------

forbidden = {
    TARGET,
    "arr_delay_mean",
    "on_time_rate",
    "cancel_rate",
    "late_30_rate",
    "flights",
}

assert not (set(FEATURES) & forbidden)

assert train["month"].max() < test["month"].min()

assert train[FEATURES].notna().all().all(), (
    "Missing values found in training features"
)

assert test[FEATURES].notna().all().all(), (
    "Missing values found in test features"
)

X_train = train[FEATURES].copy()
y_train = train[TARGET].astype(int)

X_test = test[FEATURES].copy()
y_test = test[TARGET].astype(int)

for col in CAT_COLS:
    X_train[col] = X_train[col].fillna("UNKNOWN").astype(str)
    X_test[col] = X_test[col].fillna("UNKNOWN").astype(str)


# --------------------------------------------------
# 3. PREPROCESSING
# --------------------------------------------------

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
    ],
    remainder="drop",
)

# First four transformed columns are categorical.
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            HistGradientBoostingClassifier(
                max_iter=250,
                learning_rate=0.07,
                max_leaf_nodes=63,
                min_samples_leaf=50,
                categorical_features=[0, 1, 2, 3],
                random_state=42,
            ),
        ),
    ]
)


# --------------------------------------------------
# 4. DUMMY BASELINE
# --------------------------------------------------

dummy = DummyClassifier(strategy="prior")
dummy.fit(X_train, y_train)

dummy_probs = dummy.predict_proba(X_test)[:, 1]

dummy_auc = roc_auc_score(y_test, dummy_probs)
dummy_pr_auc = average_precision_score(y_test, dummy_probs)

print("\nDummy baseline:")
print("ROC-AUC:", round(dummy_auc, 4))
print("PR-AUC:", round(dummy_pr_auc, 4))


# --------------------------------------------------
# 5. TRAIN MODEL
# --------------------------------------------------

print("\nTraining HistGradientBoostingClassifier...")

model.fit(X_train, y_train)

probs = model.predict_proba(X_test)[:, 1]
preds = (probs >= THRESHOLD).astype(int)


# --------------------------------------------------
# 6. EVALUATION
# --------------------------------------------------

cm = confusion_matrix(y_test, preds)

metrics = {
    "model_type": "HistGradientBoostingClassifier",
    "threshold": THRESHOLD,
    "train_rows": int(len(train)),
    "test_rows": int(len(test)),
    "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
    "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
    "accuracy": round(float(accuracy_score(y_test, preds)), 4),
    "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
    "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
    "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
    "dummy_roc_auc": round(float(dummy_auc), 4),
    "dummy_pr_auc": round(float(dummy_pr_auc), 4),
    "confusion_matrix": cm.tolist(),
}

print("\nCorrected model metrics:")
print(json.dumps(metrics, indent=2))

print("\nClassification report:")
print(classification_report(y_test, preds, zero_division=0))

print("\nConfusion matrix:")
print(cm)


# --------------------------------------------------
# 7. SAVE MODEL AND METRICS LOCALLY
# --------------------------------------------------

joblib.dump(
    model,
    MODEL_DIR / "delay_risk_model_corrected.joblib",
)

with open(
    MODEL_DIR / "model_metrics_corrected.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(metrics, f, indent=2)

print("\nSaved corrected model and metrics in:", MODEL_DIR)
