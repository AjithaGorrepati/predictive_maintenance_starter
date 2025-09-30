import argparse, time, random
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from pathlib import Path

def generate(seconds=60, freq_hz=1.0, anomaly_prob=0.02, seed=42):
    rng = np.random.default_rng(seed)
    dt = 1.0 / freq_hz
    t0 = datetime.utcnow()
    rows = []
    base = 50.0
    amp = 10.0
    for i in range(int(seconds*freq_hz)):
        ts = t0 + timedelta(seconds=i*dt)
        val = base + amp*np.sin(i*0.1) + rng.normal(0, 0.8)
        if rng.random() < anomaly_prob:
            # inject spike or drop
            val += rng.choice([20, -20, 30, -30])
        rows.append((ts.isoformat(), float(val)))
    return pd.DataFrame(rows, columns=["timestamp","value"])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--seconds", type=int, default=60)
    ap.add_argument("--freq", type=float, default=1.0)
    ap.add_argument("--anomaly_prob", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = generate(args.seconds, args.freq, args.anomaly_prob, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows to {out}")

if __name__ == "__main__":
    main()
