
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

VALID_PAYLOAD_1 = {
    "initial_temperature": 5.0,
    "ambient_temperature": 25.0,
    "route_duration": 3.0,
    "planned_door_openings": 2,
    "insulation_efficiency": 90.0,
    "compressor_efficiency": 95.0,
    "vehicle_load": 50.0,
    "traffic_alert": 0
}

VALID_PAYLOAD_2 = {
    "initial_temperature": 7.0,
    "ambient_temperature": 42.0,
    "route_duration": 10.0,
    "planned_door_openings": 10,
    "insulation_efficiency": 50.0,
    "compressor_efficiency": 45.0,
    "vehicle_load": 95.0,
    "traffic_alert": 1
}


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_valid_prediction_1():
    response = client.post("/predict", json=VALID_PAYLOAD_1)
    assert response.status_code == 200
    assert response.json()["prediction"] in [0, 1]
    assert response.json()["result"] in [
        "Excursion Risk",
        "Conditions Acceptable"
    ]


def test_valid_prediction_2():
    response = client.post("/predict", json=VALID_PAYLOAD_2)
    assert response.status_code == 200
    assert response.json()["prediction"] in [0, 1]


def test_negative_route_duration_rejected():
    payload = VALID_PAYLOAD_1.copy()
    payload["route_duration"] = -1

    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_compressor_efficiency_above_100_rejected():
    payload = VALID_PAYLOAD_1.copy()
    payload["compressor_efficiency"] = 105

    response = client.post("/predict", json=payload)
    assert response.status_code == 422
