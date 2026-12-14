
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import brier_score_loss, log_loss


ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT
    / "data"
    / "processed"
    / "calibrated_holdout_predictions.csv"
)

OUTPUT = ROOT / "data" / "processed"

df = pd.read_csv(INPUT)
df["month"] = pd.to_datetime(df["month"]).dt.to_period("M")


def calculate_ece(y_true, probabilities, bins=10):

    data = pd.DataFrame({
        "actual": y_true,
        "probability": probabilities
    })

    data["bin"] = pd.cut(
        data["probability"],
        bins=np.linspace(0, 1, bins + 1),
        include_lowest=True
    )

    ece = 0.0

    for _, group in data.groupby("bin", observed=False):

        if group.empty:
            continue

        confidence = group["probability"].mean()
        accuracy = group["actual"].mean()

        ece += (
            len(group) / len(data)
        ) * abs(confidence - accuracy)

    return ece


results = []

for (model, month), group in df.groupby(["model", "month"]):

    y = group["actual"].to_numpy()

    for method, column in [
        ("Original", "original_probability"),
        ("PlattScaling", "calibrated_probability")
    ]:

        probabilities = group[column].to_numpy()

        results.append({
            "model": model,
            "month": str(month),
            "method": method,
            "rows": len(group),
            "actual_positive_rate": y.mean(),
            "mean_probability": probabilities.mean(),
            "brier_score": brier_score_loss(
                y, probabilities
            ),
            "log_loss": log_loss(
                y, probabilities
            ),
            "ece": calculate_ece(y, probabilities)
        })


results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT / "monthly_calibration_audit.csv",
    index=False
)

print("\nMONTHLY CALIBRATION AUDIT")

print(
    results_df[
        [
            "model",
            "month",
            "method",
            "actual_positive_rate",
            "mean_probability",
            "brier_score",
            "log_loss",
            "ece"
        ]
    ].to_string(index=False)
)

print("\nSaved:")
print(OUTPUT / "monthly_calibration_audit.csv")
