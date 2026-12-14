
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "airline_delay_risk_rf.joblib"
TEST_PATH = ROOT / "data" / "processed" / "test_features.parquet"
OUTPUT_DIR = ROOT / "data" / "processed"

print("Loading saved model...")
model = joblib.load(MODEL_PATH)

print("Loading test features...")
df = pd.read_parquet(TEST_PATH)

# Use the model's saved feature definition
features = model.feature_names_in_.tolist() if hasattr(
    model, "feature_names_in_"
) else None

# Pipeline feature_names_in_ may not be available in all versions.
# Use the project's explicit feature list as a fallback.
if features is None:
    features = [
        "carrier", "origin", "dest", "flight_number",
        "flight_month", "month_sin", "month_cos",
        "lag1_route_on_time", "lag1_route_delay_mean",
        "lag1_route_risk", "lag1_origin_delay_mean",
        "lag1_origin_risk", "carrier_hist_risk",
        "route_hist_risk", "origin_hist_risk",
        "dest_hist_risk", "lag1_route_on_time_missing",
        "lag1_route_delay_mean_missing",
        "lag1_route_risk_missing",
        "lag1_origin_delay_mean_missing",
        "lag1_origin_risk_missing",
    ]

missing = [col for col in features if col not in df.columns]

if missing:
    raise ValueError(f"Missing model features: {missing}")

X = df[features].head(100).copy()

print("Running inference...")
probabilities = model.predict_proba(X)[:, 1]

results = X[
    ["carrier", "origin", "dest", "flight_number"]
].copy()

results["risk_probability"] = probabilities
results["risk_percentage"] = (
    results["risk_probability"] * 100
).round(2)

# Demonstration flag only, not an approved operational threshold.
results["demo_high_risk_flag"] = (
    results["risk_probability"] >= 0.50
).astype(int)

output_path = OUTPUT_DIR / "inference_smoke_test.csv"

results.to_csv(output_path, index=False)

print("\nSample predictions:")
print(results.head(10).to_string(index=False))

print("\nPrediction summary:")
print("Records:", len(results))
print("Mean probability:", round(probabilities.mean(), 4))
print("Minimum probability:", round(probabilities.min(), 4))
print("Maximum probability:", round(probabilities.max(), 4))

print("\nSaved:", output_path)
print("\nSaved-model inference test successful.")
