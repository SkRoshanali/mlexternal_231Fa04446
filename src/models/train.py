
import sys
import json
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.pipelines.preprocessing import build_preprocessing_pipeline


# ------------------------------------------------
# CONFIGURATION
# ------------------------------------------------

FEATURES = [
    "initial_temperature",
    "ambient_temperature",
    "route_duration",
    "planned_door_openings",
    "insulation_efficiency",
    "compressor_efficiency",
    "vehicle_load",
    "traffic_alert"
]

TARGET = "thermal_excursion"

MODEL_NAME = "Thermal_Excursion_Best_Model"

MLFLOW_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"

ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports" / "experiments"

ARTIFACT_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------
# LOAD POOLED DATA
# ------------------------------------------------

def load_data(split):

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


# ------------------------------------------------
# METRICS
# ------------------------------------------------

def calculate_metrics(y_true, predictions):

    return {
        "macro_f1": f1_score(
            y_true, predictions,
            average="macro",
            zero_division=0
        ),

        "precision": precision_score(
            y_true, predictions,
            average="macro",
            zero_division=0
        ),

        "recall": recall_score(
            y_true, predictions,
            average="macro",
            zero_division=0
        ),

        "accuracy": accuracy_score(
            y_true, predictions
        ),

        "confusion_matrix": confusion_matrix(
            y_true, predictions
        ).tolist()
    }


# ------------------------------------------------
# PIPELINE BUILDER
# ------------------------------------------------

def build_model(classifier):

    preprocessing = build_preprocessing_pipeline(FEATURES)

    return Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", classifier)
    ])


# ------------------------------------------------
# MAIN TRAINING
# ------------------------------------------------

def main():

    print("Loading training and validation datasets...")

    train = load_data("train")
    validation = load_data("validation")

    X_train = train[FEATURES]
    y_train = train[TARGET]

    X_val = validation[FEATURES]
    y_val = validation[TARGET]

    print("Training records:", len(train))
    print("Validation records:", len(validation))

    # Initialize MLflow
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_registry_uri(MLFLOW_URI)

    mlflow.set_experiment(
        "Thermal_Excursion_Experiments"
    )

    results = []
    trained_models = {}

    # ------------------------------------------------
    # MODEL 1: LOGISTIC REGRESSION
    # ------------------------------------------------

    print("\nTraining Logistic Regression...")

    logistic = build_model(
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        )
    )

    logistic.fit(X_train, y_train)

    trained_models["Logistic Regression"] = logistic

    # ------------------------------------------------
    # MODEL 2: RANDOM FOREST WITH TUNING
    # ------------------------------------------------

    print("\nTuning Random Forest...")

    rf_pipeline = build_model(
        RandomForestClassifier(
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        )
    )

    param_grid = {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [None, 8, 15],
        "classifier__min_samples_split": [2, 5],
        "classifier__min_samples_leaf": [1, 2]
    }

    search = GridSearchCV(
        estimator=rf_pipeline,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=3,
        n_jobs=-1,
        verbose=1
    )

    search.fit(X_train, y_train)

    random_forest = search.best_estimator_

    trained_models["Random Forest"] = random_forest

    print("Best Random Forest parameters:")
    print(search.best_params_)

    # ------------------------------------------------
    # MODEL 3: GRADIENT BOOSTING
    # ------------------------------------------------

    print("\nTraining Gradient Boosting...")

    gradient = build_model(
        GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=2,
            random_state=42
        )
    )

    gradient.fit(X_train, y_train)

    trained_models["Gradient Boosting"] = gradient

    # ------------------------------------------------
    # VALIDATION AND MLFLOW TRACKING
    # ------------------------------------------------

    print("\nEvaluating models on validation data...")

    for model_name, model in trained_models.items():

        predictions = model.predict(X_val)

        metrics = calculate_metrics(y_val, predictions)

        results.append({
            "model": model_name,
            "macro_f1": metrics["macro_f1"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "accuracy": metrics["accuracy"],
            "confusion_matrix": json.dumps(
                metrics["confusion_matrix"]
            )
        })

        with mlflow.start_run(run_name=model_name):

            mlflow.log_param("model_name", model_name)
            mlflow.log_param("dataset_versions", "V1 + V2")
            mlflow.log_param("training_records", len(train))
            mlflow.log_param("validation_records", len(validation))
            mlflow.log_param("feature_count", len(FEATURES))
            mlflow.log_param("features", ",".join(FEATURES))
            mlflow.log_param("split_seed", 21)
            mlflow.log_param("selection_metric", "validation_macro_f1")

            if model_name == "Random Forest":
                for key, value in search.best_params_.items():
                    mlflow.log_param(key, value)

                mlflow.log_param(
                    "cv_best_macro_f1",
                    search.best_score_
                )

            mlflow.log_metrics({
                "validation_macro_f1": metrics["macro_f1"],
                "validation_precision": metrics["precision"],
                "validation_recall": metrics["recall"],
                "validation_accuracy": metrics["accuracy"]
            })

            mlflow.log_dict(
                metrics["confusion_matrix"],
                "validation_confusion_matrix.json"
            )

            mlflow.sklearn.log_model(
                model,
                name="model",
                skops_trusted_types=[
                    "numpy.dtype",
                    "sklearn.tree._tree.Tree"
                ]
            )

        print(f"\n{model_name}")
        print(metrics)

    # ------------------------------------------------
    # COMPARE AND SELECT BEST MODEL
    # ------------------------------------------------

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "macro_f1",
        ascending=False
    )

    results_df.to_csv(
        REPORT_DIR / "model_comparison.csv",
        index=False
    )

    print("\nMODEL COMPARISON")
    print(results_df.to_string(index=False))

    best_model_name = results_df.iloc[0]["model"]

    print("\nSelected model:", best_model_name)

    # ------------------------------------------------
    # FINAL FIT USING TRAIN + VALIDATION
    # ------------------------------------------------

    # Validation has already been used for model selection.
    # Test data remains untouched.

    combined = pd.concat(
        [train, validation],
        ignore_index=True
    )

    X_combined = combined[FEATURES]
    y_combined = combined[TARGET]

    final_model = trained_models[best_model_name]

    final_model.fit(X_combined, y_combined)

    # Save fitted pipeline
    joblib.dump(
        final_model,
        ARTIFACT_DIR / "final_pipeline.joblib"
    )

    # Save metadata
    metadata = {
        "model_name": best_model_name,
        "features": FEATURES,
        "target": TARGET,
        "training_data": "V1 + V2 train and validation",
        "selection_metric": "validation_macro_f1",
        "model_registry_name": MODEL_NAME
    }

    with open(
        ARTIFACT_DIR / "model_metadata.json",
        "w"
    ) as file:
        json.dump(metadata, file, indent=4)

    # ------------------------------------------------
    # REGISTER FINAL MODEL
    # ------------------------------------------------

    with mlflow.start_run(run_name="Final_Model_Registration"):

        mlflow.log_param("selected_model", best_model_name)
        mlflow.log_param("training_records", len(combined))
        mlflow.log_param("data_versions", "V1 + V2")
        mlflow.log_param("final_features", ",".join(FEATURES))

        mlflow.sklearn.log_model(
            final_model,
            name="final_model",
            registered_model_name=MODEL_NAME,
            skops_trusted_types=[
                "numpy.dtype",
                "sklearn.tree._tree.Tree"
            ]
        )

    print("\nFinal pipeline saved successfully.")
    print("MLflow model registration completed.")
    print("Model path: artifacts/final_pipeline.joblib")


if __name__ == "__main__":
    main()
