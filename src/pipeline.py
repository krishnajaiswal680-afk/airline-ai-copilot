from pathlib import Path
import json
import logging
import os
from dotenv import load_dotenv
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOG = logging.getLogger("airline-pipeline")

EXPECTED = [
    "month", "carrier", "flight_number", "origin", "dest", "flights",
    "cancelled", "diverted", "on_time", "late_30",
    "arr_delay_mean", "arr_delay_median"
]
COUNT_COLS = ["flights", "cancelled", "diverted", "on_time", "late_30"]
FLOAT_COLS = ["arr_delay_mean", "arr_delay_median"]

def load_monthly_csvs(raw_dir: Path) -> pd.DataFrame:
    paths = sorted(raw_dir.glob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"No CSV files found in {raw_dir.resolve()}")
    frames = []
    for path in paths:
        LOG.info("Reading %s", path.name)
        frame = pd.read_csv(path)
        frame.columns = [c.strip().lower() for c in frame.columns]
        missing = sorted(set(EXPECTED) - set(frame.columns))
        extra = sorted(set(frame.columns) - set(EXPECTED))
        if missing or extra:
            raise ValueError(f"{path.name}: schema mismatch; missing={missing}, extra={extra}")
        frame = frame[EXPECTED].copy()
        frame["source_file"] = path.name
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    LOG.info("Loaded %s rows from %s files", len(data), len(paths))
    return data

def clean_and_validate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = df.copy()
    df["month"] = pd.to_datetime(df["month"], errors="coerce")
    for col in ["carrier", "origin", "dest"]:
        df[col] = df[col].astype("string").str.strip().str.upper()
    df["flight_number"] = pd.to_numeric(df["flight_number"], errors="coerce").astype("Int64")
    for col in COUNT_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in FLOAT_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    before = len(df)
    invalid_key = df[["month", "carrier", "flight_number", "origin", "dest"]].isna().any(axis=1)
    invalid_counts = df[COUNT_COLS].isna().any(axis=1)
    invalid_negative = (df[COUNT_COLS] < 0).any(axis=1)
    invalid_components = (df[["cancelled", "diverted", "on_time", "late_30"]].sum(axis=1) > df["flights"])
    invalid = invalid_key | invalid_counts | invalid_negative | invalid_components
    rejected = df.loc[invalid].copy()
    df = df.loc[~invalid].copy()

    df[COUNT_COLS] = df[COUNT_COLS].astype("int64")
    # Aggregated source rows should be unique by month, carrier, flight number and route.
    duplicate_count = int(df.duplicated(["month", "carrier", "flight_number", "origin", "dest"]).sum())
    df = df.drop_duplicates(["month", "carrier", "flight_number", "origin", "dest"], keep="first")

    df["cancel_rate"] = df["cancelled"] / df["flights"].where(df["flights"] > 0)
    df["divert_rate"] = df["diverted"] / df["flights"].where(df["flights"] > 0)
    df["on_time_rate"] = df["on_time"] / df["flights"].where(df["flights"] > 0)
    df["late_30_rate"] = df["late_30"] / df["flights"].where(df["flights"] > 0)

    report = {
        "rows_before": before,
        "rows_after": len(df),
        "rows_rejected": len(rejected),
        "duplicate_business_keys_removed": duplicate_count,
        "missing_arr_delay_mean": int(df["arr_delay_mean"].isna().sum()),
        "missing_arr_delay_median": int(df["arr_delay_median"].isna().sum()),
        "date_min": str(df["month"].min().date()),
        "date_max": str(df["month"].max().date()),
        "airlines": int(df["carrier"].nunique()),
        "origin_airports": int(df["origin"].nunique()),
        "destination_airports": int(df["dest"].nunique()),
        "flight_count_sum": int(df["flights"].sum()),
        "cancelled_sum": int(df["cancelled"].sum()),
        "nulls": {k: int(v) for k, v in df.isna().sum().items()}
    }
    return df, report

def main():
    load_dotenv()
    raw_dir = Path(os.getenv("LOCAL_DATA_DIR", "data/raw"))
    out_dir = Path(os.getenv("OUTPUT_DIR", "data/processed"))
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = load_monthly_csvs(raw_dir)
    clean, report = clean_and_validate(raw)

    # Keep a typed, compressed analytical format for Athena/Glue.
    parquet_path = out_dir / "flight_punctuality"
    parquet_path.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(parquet_path / "part-00000.parquet", index=False, compression="snappy")

    # CSV is convenient for manual inspection; Parquet is preferred for analytics.
    clean.to_csv(out_dir / "flight_punctuality.csv", index=False)
    (out_dir / "quality_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if len(rejected := raw) == 0:
        LOG.warning("No source rows loaded.")
    LOG.info("Pipeline complete: %s", report)
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
