
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data" / "processed" / "model_threshold_oof.csv"
OUTPUT = ROOT / "data" / "processed"
OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)
df["month"] = pd.to_datetime(df["month"])
df["period"] = df["month"].dt.to_period("M")

# Chronological split
calibration = df[
    df["period"] <= pd.Period("2026-05")
].copy()

holdout = df[
    df["period"] > pd.Period("2026-05")
].copy()


def calculate_ece(y_true, probabilities, bins=10):
    """Expected Calibration Error using equal-width bins."""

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

    for _, group in data.groupby(
        "bin", observed=False
    ):
        if len(group) == 0:
            continue

        confidence = group["probability"].mean()
        accuracy = group["actual"].mean()

        ece += (
            len(group) / len(data)
        ) * abs(confidence - accuracy)

    return ece


results = []
calibrated_predictions = []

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

    # Convert probabilities into logits for Platt scaling.
    eps = 1e-6

    p_cal_clipped = np.clip(p_cal, eps, 1 - eps)
    p_test_clipped = np.clip(p_test, eps, 1 - eps)

    cal_logits = np.log(
        p_cal_clipped / (1 - p_cal_clipped)
    ).reshape(-1, 1)

    test_logits = np.log(
        p_test_clipped / (1 - p_test_clipped)
    ).reshape(-1, 1)

    # Fit calibrator using calibration period only.
    calibrator = LogisticRegression(
        C=1.0,
        max_iter=1000
    )

    calibrator.fit(cal_logits, y_cal)

    calibrated = calibrator.predict_proba(
        test_logits
    )[:, 1]

    # Compare original and calibrated probabilities.
    for method, probabilities in [
        ("Original", p_test),
        ("PlattScaling", calibrated),
    ]:

        metrics = {
            "model": model_name,
            "method": method,
            "brier_score": brier_score_loss(
                y_test, probabilities
            ),
            "log_loss": log_loss(
                y_test, probabilities
            ),
            "ece": calculate_ece(
                y_test, probabilities
            ),
            "mean_probability": probabilities.mean(),
            "actual_positive_rate": y_test.mean(),
        }

        results.append(metrics)

        print(
            f"{model_name} | {method} | "
            f"Brier: {metrics['brier_score']:.5f} | "
            f"Log Loss: {metrics['log_loss']:.5f} | "
            f"ECE: {metrics['ece']:.5f}"
        )

    calibrated_predictions.append(
        pd.DataFrame({
            "model": model_name,
            "month": test["month"].to_numpy(),
            "actual": y_test,
            "original_probability": p_test,
            "calibrated_probability": calibrated,
        })
    )


# Save metrics
results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT / "probability_calibration_metrics.csv",
    index=False
)

# Save calibrated holdout predictions
predictions_df = pd.concat(
    calibrated_predictions,
    ignore_index=True
)

predictions_df.to_csv(
    OUTPUT / "calibrated_holdout_predictions.csv",
    index=False
)

print("\nCALIBRATION COMPARISON")
print(results_df.to_string(index=False))

print("\nSaved:")
print(OUTPUT / "probability_calibration_metrics.csv")
print(OUTPUT / "calibrated_holdout_predictions.csv")
