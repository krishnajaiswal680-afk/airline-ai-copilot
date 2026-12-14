
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "processed" / "model_threshold_oof.csv"
OUTPUT = ROOT / "data" / "processed"

df = pd.read_csv(INPUT)
df["month"] = pd.to_datetime(df["month"])
df["period"] = df["month"].dt.to_period("M")

calibration = df[df["period"] <= pd.Period("2026-05")]
holdout = df[df["period"] > pd.Period("2026-05")]

capacities = [0.10, 0.15, 0.20]

results = []

for model_name in sorted(df["model"].unique()):

    cal = calibration[
        calibration["model"] == model_name
    ]

    for capacity in capacities:

        # Threshold determined only from calibration.
        threshold = np.quantile(
            cal["probability"],
            1 - capacity,
            method="higher"
        )

        test_model = holdout[
            holdout["model"] == model_name
        ]

        for month, group in test_model.groupby("period"):

            y_true = group["actual"].to_numpy()
            probabilities = group["probability"].to_numpy()

            predictions = (
                probabilities >= threshold
            ).astype(int)

            tn, fp, fn, tp = confusion_matrix(
                y_true,
                predictions,
                labels=[0, 1]
            ).ravel()

            results.append({
                "model": model_name,
                "capacity_target": capacity,
                "threshold": threshold,
                "month": str(month),
                "rows": len(group),
                "actual_positive_rate": y_true.mean(),
                "alert_rate": predictions.mean(),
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
                "TP": tp,
                "FP": fp,
                "TN": tn,
                "FN": fn,
            })

result_df = pd.DataFrame(results)

result_df.to_csv(
    OUTPUT / "monthly_capacity_stability.csv",
    index=False
)

print("\nMONTHLY HOLDOUT STABILITY")
print(
    result_df[
        [
            "model",
            "capacity_target",
            "month",
            "actual_positive_rate",
            "alert_rate",
            "precision",
            "recall",
            "f1",
            "false_positive_rate",
        ]
    ].to_string(index=False)
)

print("\nSaved:")
print(OUTPUT / "monthly_capacity_stability.csv")
