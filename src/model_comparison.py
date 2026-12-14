
from pathlib import Path
import json
import time

import joblib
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
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OrdinalEncoder,
    StandardScaler,
)


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"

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
    "lag1_route_on_time_missing",
    "lag1_route_delay_mean_missing",
    "lag1_route_risk_missing",
    "lag1_origin_delay_mean_missing",
    "lag1_origin_risk_missing",
]

FEATURES = CAT_COLS + NUM_COLS

VALIDATION_MONTHS = pd.date_range(
    "2025-12-01",
    "2026-07-01",
    freq="MS",
)


def prepare_x(df):
    X = df[FEATURES].copy()

    for col in CAT_COLS:
        X[col] = X[col].fillna("UNKNOWN").astype(str)

    return X


def create_preprocessor(scale_numeric=False):

    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numeric_steps.append(
            ("scaler", StandardScaler())
        )

    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                Pipeline([
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="constant",
                            fill_value="UNKNOWN",
                        ),
                    ),
                    (
                        "encoder",
                        OrdinalEncoder(
                            handle_unknown="use_encoded_value",
                            unknown_value=-1,
                            max_categories=254,
                        ),
                    ),
                ]),
                CAT_COLS,
            ),
            (
                "numerical",
                Pipeline(numeric_steps),
                NUM_COLS,
            ),
        ]
    )


def build_models():

    logistic = Pipeline([
        (
            "preprocessor",
            create_preprocessor(scale_numeric=True),
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=500,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ])

    hist_gradient = Pipeline([
        (
            "preprocessor",
            create_preprocessor(),
        ),
        (
            "classifier",
            HistGradientBoostingClassifier(
                max_iter=250,
                learning_rate=0.07,
                max_leaf_nodes=63,
                min_samples_leaf=50,
                categorical_features=list(range(len(CAT_COLS))),
                random_state=42,
            ),
        ),
    ])

    random_forest = Pipeline([
        (
            "preprocessor",
            create_preprocessor(),
        ),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=150,
                max_depth=16,
                min_samples_leaf=20,
                max_features="sqrt",
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=42,
            ),
        ),
    ])

    return {
        "LogisticRegression": logistic,
        "HistGradientBoosting": hist_gradient,
        "RandomForest": random_forest,
    }


def evaluate_model(y_true, probabilities):

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "roc_auc": roc_auc_score(
            y_true, probabilities
        ),
        "pr_auc": average_precision_score(
            y_true, probabilities
        ),
        "accuracy": accuracy_score(
            y_true, predictions
        ),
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
            fp / (fp + tn) if fp + tn else 0
        ),
    }


def main():

    train = pd.read_parquet(
        DATA_DIR / "train_features.parquet"
    )

    test = pd.read_parquet(
        DATA_DIR / "test_features.parquet"
    )

    data = pd.concat(
        [train, test],
        ignore_index=True,
    )

    data["month"] = pd.to_datetime(data["month"])

    results = []

    print("Starting model comparison...")
    print("Models: Logistic Regression, HistGradientBoosting, Random Forest")
    print("Threshold:", THRESHOLD)

    for month in VALIDATION_MONTHS:

        fit_df = data[
            data["month"] < month
        ].copy()

        val_df = data[
            data["month"] == month
        ].copy()

        if fit_df.empty or val_df.empty:
            continue

        y_train = fit_df[TARGET].astype(int)
        y_val = val_df[TARGET].astype(int)

        if y_train.nunique() < 2:
            continue

        X_train = prepare_x(fit_df)
        X_val = prepare_x(val_df)

        print(
            f"\nValidation month: {month:%Y-%m}"
        )

        for model_name, model in build_models().items():

            start = time.perf_counter()

            model.fit(X_train, y_train)

            train_seconds = (
                time.perf_counter() - start
            )

            probabilities = model.predict_proba(
                X_val
            )[:, 1]

            metrics = evaluate_model(
                y_val,
                probabilities,
            )

            row = {
                "model": model_name,
                "month": month.strftime("%Y-%m"),
                "train_rows": len(fit_df),
                "validation_rows": len(val_df),
                "train_seconds": round(train_seconds, 2),
                **metrics,
            }

            results.append(row)

            print(
                model_name,
                "| ROC-AUC:",
                round(metrics["roc_auc"], 4),
                "| PR-AUC:",
                round(metrics["pr_auc"], 4),
                "| F1:",
                round(metrics["f1"], 4),
                "| Time:",
                round(train_seconds, 2),
                "sec",
            )

    results_df = pd.DataFrame(results)

    if results_df.empty:
        raise ValueError("No model results generated.")

    output_file = (
        DATA_DIR / "model_comparison_results.csv"
    )

    results_df.to_csv(
        output_file,
        index=False,
    )

    summary = (
        results_df
        .groupby("model")
        .agg(
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
            pr_auc_mean=("pr_auc", "mean"),
            precision_mean=("precision", "mean"),
            recall_mean=("recall", "mean"),
            f1_mean=("f1", "mean"),
            fpr_mean=("false_positive_rate", "mean"),
            train_seconds_mean=("train_seconds", "mean"),
        )
        .sort_values("pr_auc_mean", ascending=False)
    )

    print("\nMODEL COMPARISON SUMMARY")
    print(summary.round(4).to_string())

    summary.to_csv(
        DATA_DIR / "model_comparison_summary.csv"
    )

    print("\nSaved:")
    print(output_file)
    print(DATA_DIR / "model_comparison_summary.csv")


if __name__ == "__main__":
    main()
