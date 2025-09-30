import os, sys, time, json, subprocess, signal
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]

def run(step_name, *args):
    """Run a python module with arguments, fail fast on error."""
    cmd = [sys.executable, "-m", *args]
    print(f"\n▶ {step_name}: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=ROOT)
    if proc.returncode != 0:
        raise SystemExit(f"❌ {step_name} failed with exit code {proc.returncode}")
    print(f"✅ {step_name} finished")

def wait_for_api(url="http://127.0.0.1:8000/docs", timeout=30):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            r = requests.get(url, timeout=2)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.5)
    return False

def main():
    os.chdir(ROOT)

    # 1) Simulate sensor data
    run("simulate", "src.ingest.simulate_sensor_stream",
        "--out", "data/raw/sensors.csv", "--seconds", "180")

    # 2) Build features (60s windows, stride 10)
    run("features", "src.features.build_features",
        "--in", "data/raw/sensors.csv",
        "--out", "data/interim/windows.npy",
        "--window", "60", "--stride", "10")

    # 3) Train model (saves model + threshold)
    run("train", "src.models.train",
        "--windows", "data/interim/windows.npy",
        "--epochs", "5",
        "--model_out", "data/models/autoencoder.pt",
        "--threshold", "data/models/threshold.json")

    # 4) Batch inference (writes anomaly_scores.csv)
    run("infer", "src.models.infer",
        "--in", "data/raw/sensors.csv",
        "--model", "data/models/autoencoder.pt",
        "--threshold", "data/models/threshold.json",
        "--out", "data/interim/anomaly_scores.csv")

    # 5) Build a payload from the last 60 values
    df = pd.read_csv("data/raw/sensors.csv")
    vals = df["value"].tail(60).astype(float).tolist()
    if len(vals) < 60:
        raise SystemExit(f"❌ Need at least 60 values, got {len(vals)}. Did simulate run?")
    payload = {"values": vals}
    Path("payload.json").write_text(json.dumps(payload))
    print(f"✅ Built payload.json with {len(vals)} values")

    # 6) Start API (uvicorn) in background, wait until ready
    env = os.environ.copy()
    api_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "src.api.main:app", "--host", "127.0.0.1", "--port", "8000", "--reload"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    try:
        if not wait_for_api():
            # show a few log lines to help debug
            try:
                print(api_proc.stdout.read(4000))
            except Exception:
                pass
            raise SystemExit("❌ API did not become ready in time")

        # 7) Call /predict with our payload
        r = requests.post("http://127.0.0.1:8000/predict", json=payload, timeout=10)
        print("\n🔎 /predict status:", r.status_code)
        print("📦 response:", r.json())

    finally:
        # 8) Cleanly terminate the API server
        try:
            api_proc.send_signal(signal.SIGINT)
            api_proc.wait(timeout=5)
        except Exception:
            api_proc.kill()

if __name__ == "__main__":
    main()
