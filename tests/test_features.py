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