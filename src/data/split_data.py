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