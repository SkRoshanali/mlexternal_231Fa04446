
import pandas as pd
from pathlib import Path

from feature_engineering import create_features

ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "data" / "feature_store"


def save_features():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    files = [
        "v1_train.csv",
        "v1_validation.csv",
        "v1_test.csv",
        "v2_train.csv",
        "v2_validation.csv",
        "v2_test.csv"
    ]

    for filename in files:

        input_path = INPUT_DIR / filename

        df = pd.read_csv(input_path)

        # Apply reusable feature transformation
        feature_df = create_features(df)

        output_name = filename.replace(".csv", "_features.csv")

        output_path = OUTPUT_DIR / output_name

        feature_df.to_csv(output_path, index=False)

        print(f"Features saved: {output_name}")
        print(f"Records: {len(feature_df)}")
        print("-" * 40)


if __name__ == "__main__":
    save_features()
