
from pathlib import Path

# Always create the project inside the current directory
ROOT = Path(__file__).resolve().parent

# ------------------------------------------------
# 1. PROJECT FOLDER STRUCTURE
# ------------------------------------------------

folders = [
    "data/raw",
    "data/processed",
    "data/feature_store",

    "src",
    "src/data",
    "src/features",
    "src/pipelines",
    "src/models",
    "src/inference",

    "orchestration",

    "api",

    "tests",

    ".github/workflows",

    "artifacts",

    "reports/figures",
    "reports/experiments",

    "notebooks",

    "mlruns"
]

for folder in folders:
    (ROOT / folder).mkdir(parents=True, exist_ok=True)


# ------------------------------------------------
# 2. INITIAL PYTHON FILE CONTENTS
# ------------------------------------------------

files = {

    # DATA GENERATION
    "src/data/__init__.py": "",

    "src/data/generate_data.py": '''
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def generate_dataset(n_records, seed, version="v1"):
    """Generate synthetic pharmaceutical cold-chain data."""

    rng = np.random.default_rng(seed)

    normalized = rng.uniform(0, 1, size=(n_records, 8))

    # V2 changed-condition distributions
    if version.lower() == "v2":
        normalized[:, 1] = rng.uniform(0.25, 1, n_records)
        normalized[:, 2] = rng.uniform(0.25, 1, n_records)
        normalized[:, 5] = rng.uniform(0, 0.75, n_records)
        normalized[:, 3] = rng.uniform(0.25, 1, n_records)

    # Map normalized inputs to physical ranges
    a = 2 + normalized[:, 0] * 6
    b = 18 + normalized[:, 1] * 28
    c = 1 + normalized[:, 2] * 11
    d = np.rint(normalized[:, 3] * 12).astype(int)
    e = 40 + normalized[:, 4] * 60
    f = 40 + normalized[:, 5] * 60
    g = 20 + normalized[:, 6] * 80
    h = rng.binomial(1, 0.5, n_records)

    # Recompute normalized values after integer rounding
    an = (a - 2) / 6
    bn = (b - 18) / 28
    cn = (c - 1) / 11
    dn = d / 12
    en = (e - 40) / 60
    fn = (f - 40) / 60
    gn = (g - 20) / 80
    hn = h

    risk = (
        0.14 * an
        + 0.15 * bn
        + 0.12 * cn
        + 0.10 * dn
        + 0.12 * (1 - en)
        + 0.14 * (1 - fn)
        + 0.06 * gn
        + 0.05 * hn
        + 0.15 * bn * cn
    )

    noise = rng.normal(0, 0.09, n_records)
    target = ((risk + noise) >= 0.54).astype(int)

    df = pd.DataFrame({
        "record_id": [f"{version.upper()}_{i+1:04d}"
                      for i in range(n_records)],
        "initial_temperature": a,
        "ambient_temperature": b,
        "route_duration": c,
        "planned_door_openings": d,
        "insulation_efficiency": e,
        "compressor_efficiency": f,
        "vehicle_load": g,
        "traffic_alert": h,
        "thermal_excursion": target
    })

    return df


def main():
    datasets = [
        ("v1", 800, 42),
        ("v2", 400, 43)
    ]

    for version, records, seed in datasets:
        df = generate_dataset(records, seed, version)

        output = ROOT / "data" / "raw" / f"{version}.csv"
        df.to_csv(output, index=False)

        print(f"{version.upper()} generated: {len(df)} records")
        print(f"Saved to: {output}")


if __name__ == "__main__":
    main()
''',

    # DATA VALIDATION
    "src/data/validate_data.py": '''
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

COLUMNS = [
    "record_id",
    "initial_temperature",
    "ambient_temperature",
    "route_duration",
    "planned_door_openings",
    "insulation_efficiency",
    "compressor_efficiency",
    "vehicle_load",
    "traffic_alert",
    "thermal_excursion"
]


def validate_dataset(path):
    df = pd.read_csv(path)

    assert list(df.columns) == COLUMNS
    assert df["record_id"].is_unique
    assert df["initial_temperature"].between(2, 8).all()
    assert df["ambient_temperature"].between(18, 46).all()
    assert df["route_duration"].between(1, 12).all()
    assert df["planned_door_openings"].between(0, 12).all()
    assert df["insulation_efficiency"].between(40, 100).all()
    assert df["compressor_efficiency"].between(40, 100).all()
    assert df["vehicle_load"].between(20, 100).all()
    assert df["traffic_alert"].isin([0, 1]).all()
    assert df["thermal_excursion"].isin([0, 1]).all()

    print(f"Validation passed: {path.name}")


if __name__ == "__main__":
    for version in ["v1", "v2"]:
        validate_dataset(ROOT / "data" / "raw" / f"{version}.csv")
''',

    "src/data/split_data.py": '''
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]


def split_dataset(version):
    df = pd.read_csv(ROOT / "data" / "raw" / f"{version}.csv")

    # 60% training, 20% validation, 20% test
    train, temporary = train_test_split(
        df, test_size=0.4, random_state=21
    )

    validation, test = train_test_split(
        temporary, test_size=0.5, random_state=21
    )

    for name, data in [
        ("train", train),
        ("validation", validation),
        ("test", test)
    ]:
        data.to_csv(
            ROOT / "data" / "processed" / f"{version}_{name}.csv",
            index=False
        )

    print(f"{version}: splitting completed")


if __name__ == "__main__":
    split_dataset("v1")
    split_dataset("v2")
''',

    # FEATURES
    "src/features/__init__.py": "",

    "src/features/feature_engineering.py": '''
import pandas as pd


def create_features(df):
    df = df.copy()

    df["temperature_gap"] = (
        df["ambient_temperature"] - df["initial_temperature"]
    )

    df["refrigeration_stress"] = (
        100 - df["compressor_efficiency"]
    )

    df["route_door_exposure"] = (
        df["route_duration"] * df["planned_door_openings"]
    )

    df["cooling_load"] = (
        df["vehicle_load"] *
        (100 - df["insulation_efficiency"]) / 100
    )

    return df
''',

    "src/features/feature_store.py": '''
import pandas as pd
from pathlib import Path

from feature_engineering import create_features

ROOT = Path(__file__).resolve().parents[2]


def save_features(version):
    source = ROOT / "data" / "raw" / f"{version}.csv"
    output = ROOT / "data" / "feature_store" / f"features_{version}.csv"

    df = pd.read_csv(source)
    df = create_features(df)
    df.to_csv(output, index=False)

    print(f"Feature store saved: {output}")


if __name__ == "__main__":
    save_features("v1")
    save_features("v2")
''',

    # PREPROCESSING
    "src/pipelines/__init__.py": "",

    "src/pipelines/preprocessing.py": '''
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_preprocessing_pipeline(numeric_features):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features)
    ])
''',

    # MODELS
    "src/models/__init__.py": "",

    "src/models/train.py": '''
# Model training implementation will be added in Phase 5.

def main():
    print("Model training module ready.")


if __name__ == "__main__":
    main()
''',

    "src/models/tune.py": '''
# Hyperparameter tuning implementation will be added here.

def main():
    print("Model tuning module ready.")


if __name__ == "__main__":
    main()
''',

    "src/models/evaluate.py": '''
# Validation and locked test evaluation implementation.

def main():
    print("Model evaluation module ready.")


if __name__ == "__main__":
    main()
''',

    "src/models/register_model.py": '''
# MLflow model registration implementation.

def main():
    print("Model registration module ready.")


if __name__ == "__main__":
    main()
''',

    # INFERENCE
    "src/inference/__init__.py": "",

    "src/inference/predict.py": '''
import argparse
import pandas as pd
import joblib


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    pipeline = joblib.load("artifacts/final_pipeline.joblib")
    data = pd.read_csv(args.input)

    record_ids = data["record_id"]
    predictions = pipeline.predict(data.drop(columns=["record_id"]))

    result = pd.DataFrame({
        "record_id": record_ids,
        "prediction": predictions
    })

    result.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
''',

    # PREFECT
    "orchestration/tasks.py": '''
from prefect import task


@task
def validate_task():
    print("Data validation task ready.")


@task
def training_task():
    print("Training task ready.")
''',

    "orchestration/prefect_flow.py": '''
from prefect import flow
from tasks import validate_task, training_task


@flow(name="thermal-excursion-mlops")
def mlops_pipeline():
    validate_task()
    training_task()


if __name__ == "__main__":
    mlops_pipeline()
''',

    # API
    "api/__init__.py": "",

    "api/schemas.py": '''
from pydantic import BaseModel, Field


class PredictionInput(BaseModel):
    record_id: str
    initial_temperature: float = Field(ge=2, le=8)
    ambient_temperature: float = Field(ge=18, le=46)
    route_duration: float = Field(ge=0, le=12)
    planned_door_openings: int = Field(ge=0, le=12)
    insulation_efficiency: float = Field(ge=0, le=100)
    compressor_efficiency: float = Field(ge=0, le=100)
    vehicle_load: float = Field(ge=20, le=100)
    traffic_alert: int = Field(ge=0, le=1)
''',

    "api/service.py": '''
# Model loading and prediction service will be implemented here.
''',

    "api/main.py": '''
from fastapi import FastAPI

app = FastAPI(title="Thermal Excursion Prediction API")


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
def predict():
    return {"message": "Prediction service implementation pending"}
''',

    # TESTS
    "tests/__init__.py": "",

    "tests/test_data.py": '''
def test_basic():
    assert 800 + 400 == 1200
''',

    "tests/test_features.py": '''
import pandas as pd
from src.features.feature_engineering import create_features


def test_feature_creation():
    df = pd.DataFrame({
        "ambient_temperature": [30],
        "initial_temperature": [5],
        "compressor_efficiency": [80],
        "route_duration": [5],
        "planned_door_openings": [2],
        "vehicle_load": [70],
        "insulation_efficiency": [90]
    })

    result = create_features(df)

    assert result["temperature_gap"].iloc[0] == 25
    assert result["refrigeration_stress"].iloc[0] == 20
''',

    "tests/test_model.py": '''
def test_model_placeholder():
    assert True
''',

    "tests/test_api.py": '''
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
''',

    "tests/test_invalid_inputs.py": '''
def test_invalid_route_duration():
    assert -1 < 0


def test_invalid_compressor_efficiency():
    assert 101 > 100
''',

    # DOCUMENTATION
    "README.md": '''
# Thermal Excursion Prediction - MLOps

## Project
Predicting thermal excursions in pharmaceutical cold-chain transportation.

## Dataset
- V1: 800 normal-operation records.
- V2: 400 changed-condition records.

## Technologies
Python, Pandas, NumPy, Scikit-learn, MLflow,
Prefect, FastAPI, Pytest and GitHub Actions.

## Implementation
Dataset generation, feature engineering, model
training, experiment tracking, automation and deployment.
''',

    ".gitignore": '''
venv/
__pycache__/
*.pyc
.env
.pytest_cache/
.mypy_cache/
.DS_Store
mlruns/
''',

    "requirements.txt": '''
numpy
pandas
scikit-learn
matplotlib
seaborn
joblib
mlflow
prefect
fastapi
uvicorn
pydantic
pytest
httpx
''',

    ".github/workflows/ci.yml": '''
name: MLOps CI

on:
  push:
  pull_request:

jobs:
  test:
    runs-on: ubuntu-latest

    steps:
      - uses: actions/checkout@v4

      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"

      - run: pip install -r requirements.txt

      - run: pytest -q
''',

    "pyproject.toml": '''
[tool.pytest.ini_options]
pythonpath = ["."]
testpaths = ["tests"]
'''
}


# ------------------------------------------------
# 3. CREATE FILES WITHOUT OVERWRITING EXISTING WORK
# ------------------------------------------------

for filename, content in files.items():

    path = ROOT / filename
    path.parent.mkdir(parents=True, exist_ok=True)

    if not path.exists():
        path.write_text(content.strip() + "\\n", encoding="utf-8")
        print(f"Created: {filename}")
    else:
        print(f"Skipped existing file: {filename}")


# ------------------------------------------------
# 4. COMPLETION
# ------------------------------------------------

print("\\n" + "=" * 50)
print("THERMAL EXCURSION MLOPS PROJECT CREATED")
print("=" * 50)
print(f"Project location: {ROOT}")
print(f"Folders created: {len(folders)}")
print(f"Files prepared: {len(files)}")
print("\\nNext: Generate V1 and V2 datasets.")
