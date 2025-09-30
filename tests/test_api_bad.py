from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)

def test_predict_rejects_bad_shape():
    bad = {"values": [0.1, 0.2, 0.3]}  # not 60
    r = client.post("/predict", json=bad)
    assert r.status_code in (400, 422)
