# AI-Driven Predictive Maintenance (Starter)

End-to-end reference project demonstrating anomaly detection on equipment/IoT sensor data with:
- **Training**: PyTorch LSTM Autoencoder on synthetic time-series
- **Orchestration**: Apache Airflow DAG
- **Serving**: FastAPI model API
- **Containerization**: Dockerfiles for training & API
- **Deployment**: Kubernetes Deployment & Service manifests

> This is a minimal, working baseline you can extend with your real data.

---

## Project Structure

```
predictive_maintenance_starter/
├─ README.md
├─ requirements.txt
├─ src/
│  ├─ ingest/
│  │  └─ simulate_sensor_stream.py
│  ├─ features/
│  │  └─ build_features.py
│  ├─ models/
│  │  ├─ model.py
│  │  ├─ train.py
│  │  └─ infer.py
│  ├─ api/
│  │  └─ main.py
│  ├─ pipelines/
│  │  └─ dag_predictive_maintenance.py
│  └─ utils/
│     ├─ config.py
│     └─ io.py
├─ data/
│  ├─ raw/
│  ├─ interim/
│  └─ models/
├─ docker/
│  ├─ Dockerfile.api
│  └─ Dockerfile.train
└─ k8s/
   ├─ deployment.yaml
   └─ service.yaml
```

## Quickstart (Local)

1) Create a virtualenv and install deps:
```bash
python3.11 -m venv .venv 
source .venv/bin/activate
python -V
python -m pip install --upgrade pip setuptools wheel
```

2) Generate synthetic data:
```bash
python src/ingest/simulate_sensor_stream.py --out data/raw/sensors.csv --seconds 120
```

3) Build features and window the series:
```bash
python src/features/build_features.py --in data/raw/sensors.csv --out data/interim/windows.npy --window 60 --stride 10
```

4) Train the model (saves to `data/models/autoencoder.pt` and `threshold.json`):
```bash
python src/models/train.py --windows data/interim/windows.npy --epochs 5
```

5) Try inference on the latest CSV (produces `data/interim/anomaly_scores.csv`):
```bash
python src/models/infer.py --in data/raw/sensors.csv --model data/models/autoencoder.pt --threshold data/models/threshold.json
```

6) Serve the model API:
```bash
uvicorn src.api.main:app --reload
```
Then POST to `http://127.0.0.1:8000/predict` with a JSON body:
```json
{"values": [0.1, 0.2, 0.15, ...]}
```

## Airflow (Local Dev)

- Put `src/pipelines/dag_predictive_maintenance.py` into your Airflow `dags/` folder.
- Set env var `PMS_HOME` to this repo path or edit the DAG file to your paths.

## Docker

Build images:
```bash
docker build -t pm-train -f docker/Dockerfile.train .
docker build -t pm-api -f docker/Dockerfile.api .
```

## Kubernetes

Apply manifests (after pushing images / using local cluster registry):
```bash
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
```

## Notes for Real Data

- Replace `simulate_sensor_stream.py` with your actual ingestion.
- Update `build_features.py` to match your sampling rate/feature engineering.
- Consider multivariate models (multiple sensors) and domain-specific thresholds.
