
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODEL_PATH = ROOT / "artifacts" / "final_pipeline.joblib"

model = None


def load_model():
    global model

    if model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found: {MODEL_PATH}"
            )
        model = joblib.load(MODEL_PATH)

    return model


def predict_excursion(data: dict):
    trained_model = load_model()

    input_df = pd.DataFrame([data])

    prediction = int(trained_model.predict(input_df)[0])

    if prediction == 1:
        result = "Excursion Risk"
        message = (
            "The predicted conditions indicate a risk "
            "of thermal excursion."
        )
    else:
        result = "Conditions Acceptable"
        message = (
            "The predicted conditions are acceptable "
            "according to the model."
        )

    return {
        "prediction": prediction,
        "result": result,
        "message": message,
    }
