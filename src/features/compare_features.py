import sys
import pandas as pd
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score, accuracy_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.pipelines.preprocessing import build_preprocessing_pipeline

FEATURE_SETS = {
    "original_features": [
        "initial_temperature",
        "ambient_temperature",
        "route_duration",
        "planned_door_openings",
        "insulation_efficiency",
        "compressor_efficiency",
        "vehicle_load",
        "traffic_alert"
    ],

    "temperature_and_cooling": [
        "initial_temperature",
        "ambient_temperature",
        "route_duration",
        "planned_door_openings",
        "insulation_efficiency",
        "compressor_efficiency",
        "vehicle_load",
        "traffic_alert",
        "temperature_gap",
        "refrigeration_stress"
    ],

    "route_and_load": [
        "initial_temperature",
        "ambient_temperature",
        "route_duration",
        "planned_door_openings",
        "insulation_efficiency",
        "compressor_efficiency",
        "vehicle_load",
        "traffic_alert",
        "route_door_exposure",
        "cooling_load",
        "ambient_route_stress"
    ],

    "all_features": [
        "initial_temperature",
        "ambient_temperature",
        "route_duration",
        "planned_door_openings",
        "insulation_efficiency",
        "compressor_efficiency",
        "vehicle_load",
        "traffic_alert",
        "temperature_gap",
        "refrigeration_stress",
        "route_door_exposure",
        "cooling_load",
        "ambient_route_stress"
    ]
}


def load_pooled_data(split):
    files = [
        ROOT / "data" / "feature_store" /
        f"v1_{split}_features.csv",

        ROOT / "data" / "feature_store" /
        f"v2_{split}_features.csv"
    ]

    return pd.concat(
        [pd.read_csv(file) for file in files],
        ignore_index=True
    )


def compare_features():

    train = load_pooled_data("train")
    validation = load_pooled_data("validation")

    X_train_target = train["thermal_excursion"]
    y_validation = validation["thermal_excursion"]

    results = []

    for set_name, features in FEATURE_SETS.items():

        X_train = train[features]
        X_validation = validation[features]

        preprocessing = build_preprocessing_pipeline(features)

        model = Pipeline([
            ("preprocessing", preprocessing),
            ("classifier", LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=42
            ))
        ])

        # Fit only on training records
        model.fit(X_train, X_train_target)

        predictions = model.predict(X_validation)

        macro_f1 = f1_score(
            y_validation,
            predictions,
            average="macro",
            zero_division=0
        )

        accuracy = accuracy_score(
            y_validation,
            predictions
        )

        results.append({
            "feature_set": set_name,
            "number_of_features": len(features),
            "validation_macro_f1": macro_f1,
            "validation_accuracy": accuracy
        })

        print(f"\nFeature set: {set_name}")
        print(f"Features: {len(features)}")
        print(f"Macro F1: {macro_f1:.4f}")
        print(f"Accuracy: {accuracy:.4f}")

    results_df = pd.DataFrame(results)

    output = ROOT / "reports" / "experiments"
    output.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(
        output / "feature_comparison.csv",
        index=False
    )

    print("\nFEATURE COMPARISON RESULTS")
    print(results_df.to_string(index=False))

    print("\nBest feature combination:")
    print(
        results_df.sort_values(
            "validation_macro_f1",
            ascending=False
        ).iloc[0]
    )


if __name__ == "__main__":
    compare_features()
