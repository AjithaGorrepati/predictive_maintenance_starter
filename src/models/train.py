import argparse, json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from src.models.model import LSTMAutoencoder, reconstruction_error
from src.utils.io import ensure_dir, save_threshold

def train(windows_path: Path, epochs: int = 5, batch_size: int = 64, lr: float = 1e-3, model_out: Path = None, thresh_out: Path = None):
    windows = np.load(windows_path)
    if windows.ndim != 2:
        raise ValueError("Expected windows as (N, T)")
    # Normalize
    mean = windows.mean()
    std = windows.std() + 1e-6
    windows = (windows - mean) / std
    # Shape to (N, T, 1)
    x = torch.tensor(windows, dtype=torch.float32).unsqueeze(-1)
    ds = TensorDataset(x, x)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model = LSTMAutoencoder()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    model.train()
    for ep in range(epochs):
        total = 0.0
        for xb, yb in dl:
            opt.zero_grad()
            yhat = model(xb)
            loss = loss_fn(yhat, yb)
            loss.backward()
            opt.step()
            total += loss.item() * xb.size(0)
        print(f"Epoch {ep+1}/{epochs} - loss={total/len(ds):.6f}")

    # Set threshold as mean + 3*std of train reconstruction error
    model.eval()
    with torch.no_grad():
        yhat = model(x)
        errs = reconstruction_error(x, yhat).numpy()
    threshold = float(errs.mean() + 3*errs.std())

    ensure_dir(model_out.parent)
    torch.save({"state_dict": model.state_dict(), "mean": float(mean), "std": float(std)}, model_out)
    save_threshold(thresh_out, threshold)
    print(f"Saved model to {model_out}")
    print(f"Saved threshold {threshold:.6f} to {thresh_out}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--model_out", default="data/models/autoencoder.pt")
    ap.add_argument("--threshold", default="data/models/threshold.json")
    args = ap.parse_args()
    train(Path(args.windows), args.epochs, args.batch_size, args.lr, Path(args.model_out), Path(args.threshold))

if __name__ == "__main__":
    main()
