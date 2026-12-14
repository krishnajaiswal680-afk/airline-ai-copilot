
from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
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
from sklearn.preprocessing import OrdinalEncoder


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = DATA_DIR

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

FORBIDDEN = {
    TARGET,
    "arr_delay_mean",
    "on_time_rate",
    "cancel_rate",
    "late_30_rate",
    "flights",
}


def prepare_features(df):

    X = df[FEATURES].copy()

    for col in CAT_COLS:
        X[col] = X[col].fillna("UNKNOWN").astype(str)

    return X


def create_model():

    preprocessor = ColumnTransformer(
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
                Pipeline([
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="median",
                            add_indicator=False,
                        ),
                    ),
                ]),
                NUM_COLS,
            ),
        ]
    )

    classifier = HistGradientBoostingClassifier(
        max_iter=250,
        learning_rate=0.07,
        max_leaf_nodes=63,
        min_samples_leaf=50,
        categorical_features=list(range(len(CAT_COLS))),
        random_state=42,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])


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

    assert not (set(FEATURES) & FORBIDDEN)
    assert data[TARGET].notna().all()

    months = sorted(data["month"].unique())

    # December 2025 through July 2026.
    validation_months = [
        month for month in months
        if month >= pd.Timestamp("2025-12-01")
    ]

    results = []
    all_predictions = []

    print("Starting expanding-window backtesting...")

    for month in validation_months:

        fit_df = data[data["month"] < month].copy()
        validation_df = data[data["month"] == month].copy()

        if fit_df.empty or validation_df.empty:
            continue

        if fit_df[TARGET].nunique() < 2:
            print("Skipping", month, "- training has one class")
            continue

        print("\n" + "=" * 55)
        print("Validation month:", pd.Timestamp(month).strftime("%Y-%m"))
        print("Training rows:", len(fit_df))
        print("Validation rows:", len(validation_df))

        model = create_model()

        model.fit(
            prepare_features(fit_df),
            fit_df[TARGET].astype(int),
        )

        y_true = validation_df[TARGET].astype(int)

        probabilities = model.predict_proba(
            prepare_features(validation_df)
        )[:, 1]

        predictions = (
            probabilities >= THRESHOLD
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1],
        ).ravel()

        metrics = {
            "validation_month": pd.Timestamp(month).strftime("%Y-%m"),
            "train_rows": len(fit_df),
            "validation_rows": len(validation_df),
            "actual_high_risk_rate": y_true.mean(),
            "roc_auc": roc_auc_score(y_true, probabilities),
            "pr_auc": average_precision_score(y_true, probabilities),
            "accuracy": accuracy_score(y_true, predictions),
            "precision": precision_score(
                y_true, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_true, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_true, predictions, zero_division=0
            ),
            "false_positive_rate": fp / (fp + tn) if fp + tn else 0,
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
        }

        prediction_rows = pd.DataFrame({
            "month": validation_df["month"].values,
            "actual": y_true.values,
            "probability": probabilities,
        })
        prediction_rows["fold"] = pd.Timestamp(month).strftime("%Y-%m")
        all_predictions.append(prediction_rows)

        results.append(metrics)

        print("ROC-AUC:", round(metrics["roc_auc"], 4))
        print("PR-AUC:", round(metrics["pr_auc"], 4))
        print("Precision:", round(metrics["precision"], 4))
        print("Recall:", round(metrics["recall"], 4))
        print("F1:", round(metrics["f1"], 4))
        print("False positive rate:", round(metrics["false_positive_rate"], 4))

    if all_predictions:
        predictions_df = pd.concat(
            all_predictions,
            ignore_index=True,
        )
        predictions_df.to_csv(
            OUTPUT_DIR / "rolling_oof_predictions.csv",
            index=False,
        )
        print("\nSaved rolling out-of-fold predictions.")

    results_df = pd.DataFrame(results)

    if results_df.empty:
        raise ValueError("No valid backtest folds were generated.")

    output_file = OUTPUT_DIR / "rolling_backtest_results.csv"

    results_df.to_csv(output_file, index=False)

    print("\n" + "=" * 55)
    print("ROLLING BACKTEST SUMMARY")
    print("=" * 55)

    print(
        results_df[
            [
                "validation_month",
                "train_rows",
                "validation_rows",
                "roc_auc",
                "pr_auc",
                "precision",
                "recall",
                "f1",
                "false_positive_rate",
            ]
        ].round(4).to_string(index=False)
    )

    print("\nAverage metrics:")
    print(
        results_df[
            ["roc_auc", "pr_auc", "precision", "recall", "f1",
             "false_positive_rate"]
        ].mean().round(4)
    )

    print("\nSaved results:", output_file)


if __name__ == "__main__":
    main()
