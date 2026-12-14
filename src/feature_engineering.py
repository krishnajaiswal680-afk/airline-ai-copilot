
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GOLD_DIR = PROJECT_ROOT / "data" / "gold"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

CUTOFF_DATE = pd.Timestamp("2026-06-01")
SMOOTHING = 20.0

TARGET = "high_delay_risk"

# Only information available before prediction month.
CATEGORICAL_FEATURES = [
    "carrier",
    "origin",
    "dest",
    "flight_number",
]

NUMERICAL_FEATURES = [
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

FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES


# --------------------------------------------------
# 1. LOAD GOLD DATA
# --------------------------------------------------

def load_data():
    files = sorted(
        file
        for file in GOLD_DIR.iterdir()
        if file.is_file()
        and (
            file.suffix.lower() == ".parquet"
            or _has_parquet_signature(file)
        )
    )

    if not files:
        raise FileNotFoundError(
            f"No Parquet files found in {GOLD_DIR}"
        )

    df = pd.concat(
        [pd.read_parquet(file) for file in files],
        ignore_index=True,
    )

    required = [
        "month", "carrier", "origin", "dest",
        "flight_number", "arr_delay_mean",
        "on_time_rate", TARGET,
    ]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["month"] = pd.to_datetime(df["month"])
    df = df[df["month"].notna()].copy()
    df = df[df[TARGET].notna()].copy()

    df[TARGET] = df[TARGET].astype(int)

    df = df.sort_values(
        ["month", "carrier", "origin", "dest", "flight_number"]
    ).reset_index(drop=True)

    return df


def _has_parquet_signature(path: Path) -> bool:
    if path.stat().st_size < 8:
        return False

    with path.open("rb") as file:
        if file.read(4) != b"PAR1":
            return False
        file.seek(-4, 2)
        return file.read(4) == b"PAR1"


# --------------------------------------------------
# 2. LAG-1 ROUTE FEATURES
# --------------------------------------------------

def add_lag_features(df):

    route_keys = ["carrier", "origin", "dest"]

    route_monthly = (
        df.groupby(route_keys + ["month"], as_index=False)
        .agg(
            route_on_time=("on_time_rate", "mean"),
            route_delay=("arr_delay_mean", "mean"),
            route_risk=(TARGET, "mean"),
        )
    )

    route_monthly["month"] = (
        route_monthly["month"] + pd.DateOffset(months=1)
    )

    route_monthly = route_monthly.rename(
        columns={
            "route_on_time": "lag1_route_on_time",
            "route_delay": "lag1_route_delay_mean",
            "route_risk": "lag1_route_risk",
        }
    )

    df = df.merge(
        route_monthly,
        on=route_keys + ["month"],
        how="left",
        validate="many_to_one",
    )

    # Previous-month origin airport statistics
    origin_monthly = (
        df.groupby(["origin", "month"], as_index=False)
        .agg(
            origin_delay=("arr_delay_mean", "mean"),
            origin_risk=(TARGET, "mean"),
        )
    )

    origin_monthly["month"] = (
        origin_monthly["month"] + pd.DateOffset(months=1)
    )

    origin_monthly = origin_monthly.rename(
        columns={
            "origin_delay": "lag1_origin_delay_mean",
            "origin_risk": "lag1_origin_risk",
        }
    )

    df = df.merge(
        origin_monthly,
        on=["origin", "month"],
        how="left",
        validate="many_to_one",
    )

    return df


# --------------------------------------------------
# 3. STRICTLY PAST-ONLY HISTORICAL TARGET FEATURES
# --------------------------------------------------

def add_historical_risk_features(df):

    df = df.copy()

    # One global prior per month, based only on earlier months.
    global_monthly = (
        df.groupby("month")[TARGET]
        .agg(["sum", "count"])
        .sort_index()
    )

    global_monthly["prior_sum"] = (
        global_monthly["sum"].cumsum()
        - global_monthly["sum"]
    )

    global_monthly["prior_count"] = (
        global_monthly["count"].cumsum()
        - global_monthly["count"]
    )

    global_monthly["global_prior"] = (
        global_monthly["prior_sum"]
        / global_monthly["prior_count"].replace(0, np.nan)
    )

    global_monthly["global_prior"] = (
        global_monthly["global_prior"].fillna(0.5)
    )

    global_prior = global_monthly["global_prior"].to_dict()

    df["global_prior"] = df["month"].map(global_prior)

    # Group historical rates use only earlier months.
    group_definitions = [
        (["carrier"], "carrier_hist_risk"),
        (["carrier", "origin", "dest"], "route_hist_risk"),
        (["origin"], "origin_hist_risk"),
        (["dest"], "dest_hist_risk"),
    ]

    for group_cols, output_col in group_definitions:

        monthly = (
            df.groupby(group_cols + ["month"])[TARGET]
            .agg(["sum", "count"])
            .reset_index()
            .sort_values(group_cols + ["month"])
        )

        grouped = monthly.groupby(group_cols, sort=False)

        monthly["prior_sum"] = (
            grouped["sum"].cumsum() - monthly["sum"]
        )

        monthly["prior_count"] = (
            grouped["count"].cumsum() - monthly["count"]
        )

        monthly["global_prior"] = (
            monthly["month"].map(global_prior)
        )

        monthly[output_col] = (
            monthly["prior_sum"]
            + SMOOTHING * monthly["global_prior"]
        ) / (
            monthly["prior_count"] + SMOOTHING
        )

        df = df.merge(
            monthly[group_cols + ["month", output_col]],
            on=group_cols + ["month"],
            how="left",
            validate="many_to_one",
        )

    df = df.drop(columns=["global_prior"])

    return df


# --------------------------------------------------
# 4. BUILD FINAL DATASET
# --------------------------------------------------

def build_features(df):

    df = df[df["flights"] > 0].copy()

    df["flight_month"] = df["month"].dt.month

    df["month_sin"] = np.sin(
        2 * np.pi * df["flight_month"] / 12
    )

    df["month_cos"] = np.cos(
        2 * np.pi * df["flight_month"] / 12
    )

    df = add_lag_features(df)

    df = add_historical_risk_features(df)

    # Missing lag values mean no previous observation.
    # Use past-only neutral fallback for the initial month.
    historical_columns = [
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

# Preserve missing historical information.
# Imputation will be learned from each training fold only.
    for col in historical_columns:
        df[f"{col}_missing"] = df[col].isna().astype("int8")

    # df[historical_columns] = (
    #     df[historical_columns].fillna(0.5)
    # )

    # Explicit leakage guard.
    forbidden = {
        TARGET,
        "arr_delay_mean",
        "on_time_rate",
        "cancel_rate",
        "late_30_rate",
        "flights",
    }

    assert not forbidden.intersection(FEATURES)

    return df


# --------------------------------------------------
# 5. CHRONOLOGICAL TRAIN / TEST SPLIT
# --------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading Gold dataset...")
    df = load_data()

    print("Original shape:", df.shape)

    print("Building past-only features...")
    df = build_features(df)

    train_df = df[df["month"] < CUTOFF_DATE].copy()
    test_df = df[df["month"] >= CUTOFF_DATE].copy()

    print("\nTrain rows:", len(train_df))
    print("Test rows:", len(test_df))

    print("\nTest months:")
    print(sorted(test_df["month"].dt.strftime("%Y-%m").unique()))

    print("\nFeatures:")
    print(FEATURES)

    print("\nLeakage check:")
    print("Forbidden features present:",
          forbidden_features := (
              set(FEATURES) & {
                  TARGET, "arr_delay_mean",
                  "on_time_rate", "cancel_rate",
                  "late_30_rate", "flights",
              }
          )
    )

    assert not forbidden_features

    train_df.to_parquet(
        OUTPUT_DIR / "train_features.parquet",
        index=False,
    )

    test_df.to_parquet(
        OUTPUT_DIR / "test_features.parquet",
        index=False,
    )

    print("\nSaved:")
    print(OUTPUT_DIR / "train_features.parquet")
    print(OUTPUT_DIR / "test_features.parquet")

    print("\nFeature engineering completed successfully.")


if __name__ == "__main__":
    main()
