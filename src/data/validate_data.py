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