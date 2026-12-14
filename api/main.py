
from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict
from typing import Any


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "airline_delay_risk_rf.joblib"
METADATA_PATH = BASE_DIR / "models" / "airline_delay_risk_rf_metadata.json"


# --------------------------------------------------
# 2. Load model and metadata
# --------------------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)

metadata = {}
if METADATA_PATH.exists():
    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)


# --------------------------------------------------
# 3. Expected model features
# --------------------------------------------------

FEATURES = [
    "carrier",
    "origin",
    "dest",
    "flight_number",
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


# --------------------------------------------------
# 4. FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="AirOps AI Copilot API",
    description="Airline delay-risk inference service",
    version="1.0.0"
)


# --------------------------------------------------
# 5. Request schema
# --------------------------------------------------

class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[dict[str, Any]] = Field(min_length=1, max_length=500)


# --------------------------------------------------
# 6. Health endpoint
# --------------------------------------------------

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "service": "AirOps AI Copilot"
    }


# --------------------------------------------------
# 7. Model information endpoint
# --------------------------------------------------

@app.get("/model-info")
def model_info():
    return {
        "model_name": "RandomForestClassifier",
        "model_file": MODEL_PATH.name,
        "feature_count": len(FEATURES),
        "features": FEATURES,
        "metadata": metadata
    }


# --------------------------------------------------
# 8. Prediction endpoint
# --------------------------------------------------

@app.post("/predict")
def predict(request: PredictionRequest):

    try:
        df = pd.DataFrame(request.records)

        # Check missing and unexpected features
        missing_features = set(FEATURES) - set(df.columns)
        extra_features = set(df.columns) - set(FEATURES)

        if missing_features:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Missing required features",
                    "features": sorted(missing_features)
                }
            )

        if extra_features:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Unexpected features",
                    "features": sorted(extra_features)
                }
            )

        df = df[FEATURES].copy()

        # Validate categorical features
        for col in ["carrier", "origin", "dest"]:
            if df[col].isna().any():
                raise HTTPException(
                    status_code=422,
                    detail=f"{col} cannot contain null values"
                )

            df[col] = df[col].astype(str)

        # Validate numeric features
        numeric_features = [
            col for col in FEATURES
            if col not in ["carrier", "origin", "dest"]
        ]

        for col in numeric_features:
            df[col] = pd.to_numeric(df[col], errors="raise")

        # Validate finite numeric values
        if not df[numeric_features].map(
            lambda column: column.map(
                lambda value: pd.notna(value) and abs(value) != float("inf")
            )
        ).all().all():
            raise HTTPException(
                status_code=422,
                detail="Numeric features must contain finite values"
            )

        # Model inference
        probabilities = model.predict_proba(df)[:, 1]

        results = []

        for index, probability in enumerate(probabilities):
            results.append({
                "record_number": index + 1,
                "risk_probability": round(float(probability), 4),
                "risk_percentage": round(float(probability) * 100, 2)
            })

        return {
            "status": "success",
            "model": "RandomForestClassifier",
            "records_processed": len(results),
            "predictions": results,
            "threshold_policy": "Not configured"
        }

    except HTTPException:
        raise

    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid input data: {str(error)}"
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )
