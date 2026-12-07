
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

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

MODEL_PATH = ROOT / "artifacts" / "final_pipeline.joblib"


def load_test_data(version):
    path = (
        ROOT / "data" / "feature_store"
        / f"{version}_test_features.csv"
    )

    df = pd.read_csv(path)
    return df[FEATURES], df["thermal_excursion"]


def calculate_metrics(y_true, predictions):
    return {
        "macro_f1": f1_score(
            y_true, predictions,
            average="macro", zero_division=0
        ),
        "precision_macro": precision_score(
            y_true, predictions,
            average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_true, predictions,
            average="macro", zero_division=0
        ),
        "accuracy": accuracy_score(y_true, predictions),
        "confusion_matrix": str(
            confusion_matrix(
                y_true, predictions, labels=[0, 1]
            ).tolist()
        ),
    }


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    best_model = joblib.load(MODEL_PATH)

    # Logistic Regression is both the baseline and
    # validation-selected best model in this experiment.
    baseline_model = best_model
    models = {
        "Baseline Logistic Regression": baseline_model,
        "Selected Best Logistic Regression": best_model,
    }

    datasets = {
        "V1": load_test_data("v1"),
        "V2": load_test_data("v2"),
    }

    pooled_X = pd.concat(
        [datasets["V1"][0], datasets["V2"][0]],
        ignore_index=True,
    )
    pooled_y = pd.concat(
        [datasets["V1"][1], datasets["V2"][1]],
        ignore_index=True,
    )

    datasets["Pooled"] = (pooled_X, pooled_y)

    results = []

    for model_name, model in models.items():
        for dataset_name, (X_test, y_test) in datasets.items():
            predictions = model.predict(X_test)
            metrics = calculate_metrics(y_test, predictions)

            results.append({
                "model": model_name,
                "dataset": dataset_name,
                "test_records": len(X_test),
                **metrics,
            })

    results_df = pd.DataFrame(results)

    output_dir = ROOT / "reports" / "experiments"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "baseline_best_test_comparison.csv"
    results_df.to_csv(output_path, index=False)

    print("\nBASELINE VS BEST MODEL — LOCKED TEST RESULTS")
    print(results_df.to_string(index=False))
    print("\nResults saved to:", output_path)
    print(
        "\nNote: Baseline and selected best are the same "
        "Logistic Regression model in this experiment."
    )


if __name__ == "__main__":
    main()
