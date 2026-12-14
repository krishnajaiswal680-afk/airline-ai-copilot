
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "data" / "processed" / "train_features.parquet"
TEST_PATH = ROOT / "data" / "processed" / "test_features.parquet"

OUTPUT_DIR = ROOT / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "high_delay_risk"
MONTH_COL = "month"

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

VALIDATION_MONTHS = pd.period_range(
    "2025-12", "2026-07", freq="M"
)

CALIBRATION_END = "2026-05"

THRESHOLDS = np.round(
    np.arange(0.10, 0.901, 0.025), 3
)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("Loading feature datasets...")

train_df = pd.read_parquet(TRAIN_PATH)
test_df = pd.read_parquet(TEST_PATH)

df = pd.concat(
    [train_df, test_df],
    ignore_index=True
)

df[MONTH_COL] = pd.to_datetime(df[MONTH_COL])
df = df.sort_values(MONTH_COL).reset_index(drop=True)

required_cols = FEATURES + [TARGET, MONTH_COL]

missing_cols = [
    col for col in required_cols
    if col not in df.columns
]

if missing_cols:
    raise ValueError(
        f"Missing required columns: {missing_cols}"
    )

X_all = df[FEATURES]
y_all = df[TARGET].astype(int)

print("Dataset shape:", df.shape)
print("Validation months:", list(VALIDATION_MONTHS))


# --------------------------------------------------
# 3. PREPROCESSING
# --------------------------------------------------

def build_preprocessor(scale_numeric=False):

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

    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numeric_steps.append(
            ("scaler", StandardScaler())
        )

    numeric_pipeline = Pipeline(numeric_steps)

    return ColumnTransformer(
        transformers=[
            ("cat", categorical_pipeline, CAT_COLS),
            ("num", numeric_pipeline, NUM_COLS),
        ],
        remainder="drop"
    )


# --------------------------------------------------
# 4. MODEL DEFINITIONS
# --------------------------------------------------

def build_models():

    return {
        "LogisticRegression": Pipeline([
            (
                "preprocessor",
                build_preprocessor(scale_numeric=True)
            ),
            (
                "model",
                LogisticRegression(
                    max_iter=500,
                    class_weight="balanced",
                    random_state=42
                )
            ),
        ]),

        "HistGradientBoosting": Pipeline([
            (
                "preprocessor",
                build_preprocessor()
            ),
            (
                "model",
                HistGradientBoostingClassifier(
                    max_iter=250,
                    learning_rate=0.07,
                    max_leaf_nodes=63,
                    min_samples_leaf=50,
                    categorical_features=list(
                        range(len(CAT_COLS))
                    ),
                    random_state=42
                )
            ),
        ]),

        "RandomForest": Pipeline([
            (
                "preprocessor",
                build_preprocessor()
            ),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=150,
                    max_depth=16,
                    min_samples_leaf=20,
                    max_features="sqrt",
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=42
                )
            ),
        ]),
    }


# --------------------------------------------------
# 5. ROLLING OUT-OF-FOLD PREDICTIONS
# --------------------------------------------------

all_predictions = []

print("\nStarting model-specific rolling predictions...")

for month in VALIDATION_MONTHS:

    train_mask = df[MONTH_COL].dt.to_period("M") < month
    valid_mask = df[MONTH_COL].dt.to_period("M") == month

    X_train = X_all.loc[train_mask]
    y_train = y_all.loc[train_mask]

    X_valid = X_all.loc[valid_mask]
    y_valid = y_all.loc[valid_mask]

    if len(X_train) == 0 or len(X_valid) == 0:
        raise ValueError(
            f"Empty train/validation data for {month}"
        )

    print(
        f"\nMonth: {month} | "
        f"Train: {len(X_train)} | "
        f"Validation: {len(X_valid)}"
    )

    for model_name, model in build_models().items():

        start_time = time.time()

        with warnings.catch_warnings():
            warnings.simplefilter("default")
            model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_valid)[:, 1]

        elapsed = time.time() - start_time

        fold_result = pd.DataFrame({
            "month": month.to_timestamp(),
            "model": model_name,
            "actual": y_valid.to_numpy(),
            "probability": probabilities,
        })

        all_predictions.append(fold_result)

        print(
            f"{model_name} | "
            f"PR-AUC: "
            f"{average_precision_score(y_valid, probabilities):.4f} | "
            f"Time: {elapsed:.2f}s"
        )


# --------------------------------------------------
# 6. SAVE OOF PREDICTIONS
# --------------------------------------------------

oof = pd.concat(
    all_predictions,
    ignore_index=True
)

oof_path = OUTPUT_DIR / "model_threshold_oof.csv"
oof.to_csv(oof_path, index=False)

print("\nOOF predictions saved:", oof_path)


# --------------------------------------------------
# 7. CALIBRATION AND HOLDOUT SPLIT
# --------------------------------------------------

oof["month_period"] = pd.to_datetime(
    oof["month"]
).dt.to_period("M")

calibration = oof[
    oof["month_period"] <= pd.Period(CALIBRATION_END)
].copy()

holdout = oof[
    oof["month_period"] > pd.Period(CALIBRATION_END)
].copy()

print("\nCalibration rows:", len(calibration))
print("Holdout rows:", len(holdout))


# --------------------------------------------------
# 8. THRESHOLD SELECTION
# --------------------------------------------------

def calculate_metrics(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "threshold": threshold,
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "false_positive_rate": (
            fp / (fp + tn) if (fp + tn) else 0
        ),
        "alert_rate": predictions.mean(),
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
    }


threshold_results = []
selected_thresholds = {}

for model_name in oof["model"].unique():

    cal = calibration[
        calibration["model"] == model_name
    ]

    y_cal = cal["actual"].to_numpy()
    p_cal = cal["probability"].to_numpy()

    candidates = []

    for threshold in THRESHOLDS:

        metrics = calculate_metrics(
            y_cal,
            p_cal,
            threshold
        )

        metrics["model"] = model_name
        candidates.append(metrics)

    threshold_df = pd.DataFrame(candidates)

    # Balanced objective: maximize F1.
    # Tie-breaker: prefer higher precision.
    threshold_df = threshold_df.sort_values(
        ["f1", "precision"],
        ascending=[False, False]
    )

    best = threshold_df.iloc[0]

    selected_thresholds[model_name] = float(
        best["threshold"]
    )

    threshold_results.extend(
        candidates
    )

    print(
        f"\n{model_name} selected threshold: "
        f"{best['threshold']:.3f}"
    )
    print(
        f"Calibration Precision: {best['precision']:.4f} | "
        f"Recall: {best['recall']:.4f} | "
        f"F1: {best['f1']:.4f}"
    )


# --------------------------------------------------
# 9. HOLDOUT EVALUATION
# --------------------------------------------------

holdout_results = []

print("\nFINAL HOLDOUT EVALUATION")

for model_name, threshold in selected_thresholds.items():

    test = holdout[
        holdout["model"] == model_name
    ]

    y_true = test["actual"].to_numpy()
    probabilities = test["probability"].to_numpy()

    metrics = calculate_metrics(
        y_true,
        probabilities,
        threshold
    )

    metrics["model"] = model_name
    metrics["roc_auc"] = roc_auc_score(
        y_true, probabilities
    )
    metrics["pr_auc"] = average_precision_score(
        y_true, probabilities
    )

    holdout_results.append(metrics)

    print(f"\n{model_name}")
    print(f"Threshold: {threshold:.3f}")
    print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
    print(f"PR-AUC: {metrics['pr_auc']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1: {metrics['f1']:.4f}")
    print(
        f"False Positive Rate: "
        f"{metrics['false_positive_rate']:.4f}"
    )
    print(f"Alert Rate: {metrics['alert_rate']:.4f}")


# --------------------------------------------------
# 10. SAVE RESULTS
# --------------------------------------------------

threshold_df = pd.DataFrame(threshold_results)
holdout_df = pd.DataFrame(holdout_results)

threshold_df.to_csv(
    OUTPUT_DIR / "model_threshold_calibration.csv",
    index=False
)

holdout_df.to_csv(
    OUTPUT_DIR / "model_threshold_holdout.csv",
    index=False
)

print("\nAll results saved successfully.")
print("\nHOLDOUT SUMMARY")
print(
    holdout_df[
        [
            "model",
            "threshold",
            "roc_auc",
            "pr_auc",
            "precision",
            "recall",
            "f1",
            "false_positive_rate",
            "alert_rate",
        ]
    ].to_string(index=False)
)
