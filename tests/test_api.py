from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)

def test_predict_smoke():
    payload = {"values": [0.1] * 60}
    r = client.post("/predict", json=payload)   # <— no http://127.0.0.1
    assert r.status_code == 200
    body = r.json()
    assert {"score", "threshold", "is_anomaly"} <= body.keys()
