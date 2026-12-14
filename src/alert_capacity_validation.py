
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data" / "processed" / "model_threshold_oof.csv"
OUTPUT = ROOT / "data" / "processed"
OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)
df["month"] = pd.to_datetime(df["month"])
df["period"] = df["month"].dt.to_period("M")

CALIBRATION_END = pd.Period("2026-05", freq="M")

calibration = df[df["period"] <= CALIBRATION_END].copy()
holdout = df[df["period"] > CALIBRATION_END].copy()

# Compare three operational alert-capacity scenarios.
ALERT_CAPACITIES = [0.10, 0.15, 0.20]

results = []

for model_name in sorted(df["model"].unique()):

    cal = calibration[
        calibration["model"] == model_name
    ]

    test = holdout[
        holdout["model"] == model_name
    ]

    y_cal = cal["actual"].to_numpy()
    p_cal = cal["probability"].to_numpy()

    y_test = test["actual"].to_numpy()
    p_test = test["probability"].to_numpy()

    print(f"\nMODEL: {model_name}")

    for capacity in ALERT_CAPACITIES:

        # Select threshold using calibration scores only.
        threshold = np.quantile(
            p_cal,
            1 - capacity,
            method="higher"
        )

        for dataset_name, y_true, probabilities in [
            ("Calibration", y_cal, p_cal),
            ("Holdout", y_test, p_test),
        ]:

            predictions = (
                probabilities >= threshold
            ).astype(int)

            tn, fp, fn, tp = confusion_matrix(
                y_true,
                predictions,
                labels=[0, 1]
            ).ravel()

            precision = precision_score(
                y_true,
                predictions,
                zero_division=0
            )

            recall = recall_score(
                y_true,
                predictions,
                zero_division=0
            )

            f1 = f1_score(
                y_true,
                predictions,
                zero_division=0
            )

            fpr = (
                fp / (fp + tn)
                if (fp + tn) > 0 else 0
            )

            results.append({
                "model": model_name,
                "capacity_target": capacity,
                "dataset": dataset_name,
                "threshold": threshold,
                "actual_alert_rate": predictions.mean(),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "false_positive_rate": fpr,
                "roc_auc": roc_auc_score(
                    y_true, probabilities
                ),
                "pr_auc": average_precision_score(
                    y_true, probabilities
                ),
                "TP": tp,
                "FP": fp,
                "TN": tn,
                "FN": fn,
            })

            print(
                f"Capacity: {capacity:.0%} | "
                f"{dataset_name} | "
                f"Threshold: {threshold:.4f} | "
                f"Alert rate: {predictions.mean():.4f} | "
                f"Precision: {precision:.4f} | "
                f"Recall: {recall:.4f} | "
                f"F1: {f1:.4f}"
            )


# Save detailed results
results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT / "alert_capacity_validation.csv",
    index=False
)

# Holdout-only comparison
holdout_summary = results_df[
    results_df["dataset"] == "Holdout"
].copy()

holdout_summary.to_csv(
    OUTPUT / "alert_capacity_holdout_summary.csv",
    index=False
)

print("\nHOLDOUT COMPARISON")
print(
    holdout_summary[
        [
            "model",
            "capacity_target",
            "threshold",
            "actual_alert_rate",
            "precision",
            "recall",
            "f1",
            "false_positive_rate",
            "pr_auc",
        ]
    ].to_string(index=False)
)

print("\nSaved:")
print(OUTPUT / "alert_capacity_validation.csv")
print(OUTPUT / "alert_capacity_holdout_summary.csv")
