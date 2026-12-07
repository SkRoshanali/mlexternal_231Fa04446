
import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

MODEL_PATH = ROOT / "artifacts" / "final_pipeline.joblib"

FEATURES = [
    "initial_temperature",
    "ambient_temperature",
    "route_duration",
    "planned_door_openings",
    "insulation_efficiency",
    "compressor_efficiency",
    "vehicle_load",
    "traffic_alert",
]


def main():
    parser = argparse.ArgumentParser(
        description="Predict pharmaceutical cold-chain thermal excursions."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to input CSV file"
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Path to output CSV file"
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {input_path}"
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    df = pd.read_csv(input_path)

    missing = [
        column for column in FEATURES
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if df.empty:
        raise ValueError("Input CSV contains no records.")

    # Validate physical input ranges.
    limits = {
        "initial_temperature": (2, 8),
        "ambient_temperature": (18, 46),
        "route_duration": (0, 12),
        "planned_door_openings": (0, 12),
        "insulation_efficiency": (40, 100),
        "compressor_efficiency": (40, 100),
        "vehicle_load": (20, 100),
        "traffic_alert": (0, 1),
    }

    for column, (lower, upper) in limits.items():
        if not df[column].between(lower, upper).all():
            raise ValueError(
                f"{column} must be between {lower} and {upper}."
            )

    if (df["route_duration"] <= 0).any():
        raise ValueError("route_duration must be greater than 0.")

    if not df["planned_door_openings"].apply(
        lambda value: float(value).is_integer()
    ).all():
        raise ValueError("planned_door_openings must be integers.")

    if not df["traffic_alert"].isin([0, 1]).all():
        raise ValueError("traffic_alert must be 0 or 1.")

    model = joblib.load(MODEL_PATH)

    predictions = model.predict(df[FEATURES])

    output_df = df.copy()
    output_df["prediction"] = predictions
    output_df["predicted_excursion"] = predictions
    output_df["prediction_result"] = [
        "Excursion Risk" if prediction == 1
        else "Conditions Acceptable"
        for prediction in predictions
    ]

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output_df.to_csv(output_path, index=False)

    print("Prediction completed successfully.")
    print(f"Input records: {len(df)}")
    print(f"Output saved to: {output_path}")
    print("\nPrediction summary:")
    print(output_df["prediction_result"].value_counts())


if __name__ == "__main__":
    main()
