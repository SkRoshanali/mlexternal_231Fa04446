
import pandas as pd


def create_features(df):
    """
    Create reusable features for thermal excursion prediction.

    Uses only available input measurements.
    Does not use target, latent noise or simulation risk score.
    """

    df = df.copy()

    # Feature 1: Difference between ambient and initial temperature
    df["temperature_gap"] = (
        df["ambient_temperature"] -
        df["initial_temperature"]
    )

    # Feature 2: Compressor degradation
    df["refrigeration_stress"] = (
        100 - df["compressor_efficiency"]
    )

    # Feature 3: Combined route duration and door openings
    df["route_door_exposure"] = (
        df["route_duration"] *
        df["planned_door_openings"]
    )

    # Feature 4: Combined vehicle load and insulation weakness
    df["cooling_load"] = (
        df["vehicle_load"] *
        (100 - df["insulation_efficiency"]) / 100
    )

    # Feature 5: Ambient temperature and route interaction
    df["ambient_route_stress"] = (
        df["ambient_temperature"] *
        df["route_duration"]
    )

    return df


if __name__ == "__main__":
    print("Feature engineering module ready.")
