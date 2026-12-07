
from pydantic import BaseModel, Field, ConfigDict


class PredictionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    initial_temperature: float = Field(ge=2, le=8)
    ambient_temperature: float = Field(ge=18, le=46)
    route_duration: float = Field(gt=0, le=12)
    planned_door_openings: int = Field(ge=0, le=12)
    insulation_efficiency: float = Field(ge=40, le=100)
    compressor_efficiency: float = Field(ge=40, le=100)
    vehicle_load: float = Field(ge=20, le=100)
    traffic_alert: int = Field(ge=0, le=1)


class PredictionOutput(BaseModel):
    prediction: int
    result: str
    message: str


class HealthOutput(BaseModel):
    status: str
    model_loaded: bool
