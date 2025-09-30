from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import torch
import numpy as np
from pathlib import Path
from src.models.model import LSTMAutoencoder, reconstruction_error
from src.utils.io import load_threshold

app = FastAPI(title="Predictive Maintenance API", version="0.1.0")

MODEL_PATH = Path("data/models/autoencoder.pt")
THRESH_PATH = Path("data/models/threshold.json")
WINDOW = 60

class SeriesIn(BaseModel):
    values: list[float] = Field(..., description="Time-ordered sensor values; len >= WINDOW")

def load_model():
    if not MODEL_PATH.exists() or not THRESH_PATH.exists():
        return None, None, None
    ckpt = torch.load(MODEL_PATH, map_location="cpu")
    model = LSTMAutoencoder()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["mean"], ckpt["std"]

@app.post("/predict")
def predict(payload: SeriesIn):
    arr = np.array(payload.values, dtype=np.float32)
    if arr.shape[0] < WINDOW:
        raise HTTPException(status_code=400, detail=f"Need at least {WINDOW} points")
    model, mean, std = load_model()
    if model is None:
        raise HTTPException(status_code=503, detail="Model not trained yet")
    # Use last WINDOW points
    x = arr[-WINDOW:]
    x = ((x - mean) / (std + 1e-6)).reshape(1, WINDOW, 1)
    x = torch.from_numpy(x)
    with torch.no_grad():
        yhat = model(x)
        err = reconstruction_error(x, yhat).item()
    thr = load_threshold(THRESH_PATH)
    return {"score": err, "is_anomaly": bool(err > thr), "threshold": thr}
