import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_script(script_path):
    script = ROOT / script_path

    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=ROOT,
        capture_output=True,
        text=True
    )

    if result.stdout:
        print(result.stdout)

    if result.returncode != 0:
        if result.stderr:
            print(result.stderr)
        raise RuntimeError(f"Pipeline step failed: {script_path}")

    return result.stdout


def validate_data_task():
    return run_script("src/data/validate_data.py")


def feature_store_task():
    return run_script("src/features/feature_store.py")


def train_model_task():
    return run_script("src/models/train.py")


def evaluate_model_task():
    return run_script("src/models/evaluate.py")