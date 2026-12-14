
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    average_precision_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"

df = pd.read_csv(DATA / "rolling_oof_predictions.csv")

df["month"] = pd.to_datetime(df["month"])

# Calibration period only
calibration = df[
    df["month"] < pd.Timestamp("2026-06-01")
].copy()

# Final untouched evaluation period
holdout = df[
    df["month"] >= pd.Timestamp("2026-06-01")
].copy()

if calibration.empty or holdout.empty:
    raise ValueError("Calibration or holdout data is missing.")

print("Calibration rows:", len(calibration))
print("Holdout rows:", len(holdout))

print(
    "Holdout months:",
    sorted(holdout["fold"].unique())
)

# Threshold sweep using calibration data only
rows = []

for threshold in np.arange(0.15, 0.81, 0.05):

    y = calibration["actual"]
    pred = (
        calibration["probability"] >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    rows.append({
        "threshold": round(float(threshold), 2),
        "precision": precision_score(
            y, pred, zero_division=0
        ),
        "recall": recall_score(
            y, pred, zero_division=0
        ),
        "f1": f1_score(
            y, pred, zero_division=0
        ),
        "false_positive_rate": (
            fp / (fp + tn) if fp + tn else 0
        ),
        "alert_rate": pred.mean(),
    })

threshold_table = pd.DataFrame(rows)

print("\nCALIBRATION RESULTS")
print(threshold_table.round(4).to_string(index=False))

# Example policy: precision must be at least 0.60.
eligible = threshold_table[
    threshold_table["precision"] >= 0.60
]

if eligible.empty:
    print(
        "\nNo threshold achieved the illustrative "
        "precision target of 0.60."
    )
    selected_threshold = float(
        threshold_table.sort_values("f1", ascending=False)
        .iloc[0]["threshold"]
    )
else:
    selected_threshold = float(
        eligible.sort_values(
            ["recall", "f1"],
            ascending=False,
        ).iloc[0]["threshold"]
    )

print("\nSelected threshold:", selected_threshold)

# Evaluate once on June-July holdout
for month, part in holdout.groupby("fold"):

    y = part["actual"]
    pred = (
        part["probability"] >= selected_threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    print("\nHOLDOUT MONTH:", month)
    print("Precision:", round(
        precision_score(y, pred, zero_division=0), 4
    ))
    print("Recall:", round(
        recall_score(y, pred, zero_division=0), 4
    ))
    print("F1:", round(
        f1_score(y, pred, zero_division=0), 4
    ))
    print("False-positive rate:", round(
        fp / (fp + tn) if fp + tn else 0, 4
    ))
    print("Alert rate:", round(float(pred.mean()), 4))
    print("Confusion matrix:", [[tn, fp], [fn, tp]])

print("\nHoldout ROC-AUC:", round(
    roc_auc_score(holdout["actual"], holdout["probability"]), 4
))
print("Holdout PR-AUC:", round(
    average_precision_score(
        holdout["actual"], holdout["probability"]
    ), 4
))
