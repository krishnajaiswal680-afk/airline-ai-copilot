
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data" / "processed" / "model_threshold_oof.csv"
OUTPUT = ROOT / "data" / "processed"

df = pd.read_csv(INPUT)
df["month"] = pd.to_datetime(df["month"])
df["period"] = df["month"].dt.to_period("M").astype(str)

# Thresholds selected from calibration
selected_thresholds = {
    "LogisticRegression": 0.15,
    "HistGradientBoosting": 0.20,
    "RandomForest": 0.30,
}

# 1. Month-wise score distribution
monthly_results = []

for (model, month), group in df.groupby(["model", "period"]):

    threshold = selected_thresholds[model]
    probabilities = group["probability"]

    monthly_results.append({
        "model": model,
        "month": month,
        "rows": len(group),
        "actual_positive_rate": group["actual"].mean(),
        "probability_mean": probabilities.mean(),
        "probability_std": probabilities.std(),
        "probability_min": probabilities.min(),
        "probability_p25": probabilities.quantile(0.25),
        "probability_median": probabilities.median(),
        "probability_p75": probabilities.quantile(0.75),
        "probability_p90": probabilities.quantile(0.90),
        "probability_p95": probabilities.quantile(0.95),
        "probability_max": probabilities.max(),
        "alert_rate": (
            probabilities >= threshold
        ).mean(),
    })

monthly_df = pd.DataFrame(monthly_results)

monthly_df.to_csv(
    OUTPUT / "score_distribution_monthly.csv",
    index=False
)

# 2. Calibration vs holdout comparison
df["period_date"] = pd.to_datetime(df["month"])

df["dataset"] = df["period_date"].apply(
    lambda x: "Calibration"
    if x <= pd.Timestamp("2026-05-31")
    else "Holdout"
)

comparison = (
    df.groupby(["model", "dataset"])
    .agg(
        rows=("actual", "size"),
        actual_positive_rate=("actual", "mean"),
        probability_mean=("probability", "mean"),
        probability_std=("probability", "std"),
        probability_median=("probability", "median"),
        probability_p90=("probability", lambda x: x.quantile(0.90)),
        probability_p95=("probability", lambda x: x.quantile(0.95)),
    )
    .reset_index()
)

comparison["threshold"] = comparison["model"].map(
    selected_thresholds
)

comparison["alert_rate"] = comparison.apply(
    lambda row: (
        df.loc[
            (df["model"] == row["model"])
            & (df["dataset"] == row["dataset"]),
            "probability"
        ] >= row["threshold"]
    ).mean(),
    axis=1
)

comparison.to_csv(
    OUTPUT / "score_distribution_comparison.csv",
    index=False
)

print("\nMONTH-WISE SCORE DISTRIBUTION")
print(monthly_df.to_string(index=False))

print("\nCALIBRATION VS HOLDOUT")
print(comparison.to_string(index=False))

print("\nSaved:")
print(OUTPUT / "score_distribution_monthly.csv")
print(OUTPUT / "score_distribution_comparison.csv")
