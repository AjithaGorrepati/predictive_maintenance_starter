import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from src.utils.io import save_windows

def window_series(values: np.ndarray, window: int, stride: int):
    out = []
    for start in range(0, len(values) - window + 1, stride):
        w = values[start:start+window]
        out.append(w)
    return np.stack(out) if out else np.empty((0, window))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="CSV with timestamp,value")
    ap.add_argument("--out", dest="outp", required=True, help="NPY path for windows")
    ap.add_argument("--window", type=int, default=60)
    ap.add_argument("--stride", type=int, default=10)
    args = ap.parse_args()

    df = pd.read_csv(args.inp)
    values = df["value"].astype(float).values
    windows = window_series(values, window=args.window, stride=args.stride).astype(np.float32)
    save_windows(Path(args.outp), windows)
    print(f"Saved windows: {windows.shape} -> {args.outp}")

if __name__ == "__main__":
    main()
