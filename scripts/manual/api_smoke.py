import json
import pandas as pd
import requests

# Load last 60 values from the CSV
df = pd.read_csv("data/raw/sensors.csv")
vals = df["value"].tail(60).astype(float).tolist()

if len(vals) < 60:
    raise ValueError(f"Not enough values in sensors.csv, got {len(vals)}")

payload = {"values": vals}
print(f"✅ Built payload with {len(vals)} values")

# Save payload to file (optional, just for visibility)
with open("payload.json", "w") as f:
    json.dump(payload, f)

# Send to FastAPI
url = "http://127.0.0.1:8000/predict"
resp = requests.post(url, json=payload)

print("Status:", resp.status_code)
print("Response:", resp.json())
