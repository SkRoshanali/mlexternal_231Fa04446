
from fastapi import FastAPI, HTTPException

from api.schemas import (
    PredictionInput,
    PredictionOutput,
    HealthOutput,
)
from api.service import load_model, predict_excursion

app = FastAPI(
    title="Pharmaceutical Cold Chain Thermal Excursion API",
    description="Predicts thermal excursion risk from cold-chain conditions.",
    version="1.0.0",
)


@app.get("/health", response_model=HealthOutput)
def health():
    try:
        load_model()
        return {
            "status": "healthy",
            "model_loaded": True,
        }
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Model unavailable: {exc}",
        )


@app.post("/predict", response_model=PredictionOutput)
def predict(data: PredictionInput):
    try:
        return predict_excursion(
            data.model_dump()
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {exc}",
        )
