import argparse
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from src.models.model import LSTMAutoencoder, reconstruction_error
from src.utils.io import load_threshold, save_scores

def rolling_window(a, window):
    shape = (a.size - window + 1, window)
    strides = (a.strides[0], a.strides[0])
    return np.lib.stride_tricks.as_strided(a, shape=shape, strides=strides)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="CSV with timestamp,value")
    ap.add_argument("--model", required=True, help="Path to model .pt")
    ap.add_argument("--threshold", required=True, help="Path to threshold json")
    ap.add_argument("--window", type=int, default=60)
    ap.add_argument("--out", default="data/interim/anomaly_scores.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.inp)
    values = df["value"].astype(float).values
    timestamps = df["timestamp"].values

    ckpt = torch.load(args.model, map_location="cpu")
    model = LSTMAutoencoder()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    mean, std = ckpt["mean"], ckpt["std"]

    thr = load_threshold(Path(args.threshold))

    if len(values) < args.window:
        raise ValueError("Not enough samples for the chosen window")
    windows = rolling_window(values, args.window).astype(np.float32)
    norm = (windows - mean) / (std + 1e-6)
    x = torch.from_numpy(norm).unsqueeze(-1)
    with torch.no_grad():
        yhat = model(x)
        errs = reconstruction_error(x, yhat).numpy()

    # Align window scores to timestamps (use the end timestamp of each window)
    ts = timestamps[args.window-1:]
    out_df = pd.DataFrame({"timestamp": ts, "score": errs, "is_anomaly": errs > thr})
    save_scores(Path(args.out), out_df)
    print(f"Wrote scores to {args.out}")

if __name__ == "__main__":
    main()
