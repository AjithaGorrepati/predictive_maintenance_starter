import os
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.bash import BashOperator

# Set this to your project root path or use env var
PMS_HOME = os.environ.get("PMS_HOME", "/opt/airflow/predictive_maintenance_starter")

default_args = {
    "owner": "airflow",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 0,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    dag_id="predictive_maintenance",
    default_args=default_args,
    description="End-to-end predictive maintenance pipeline",
    schedule_interval="@hourly",
    start_date=datetime(2025, 1, 1),
    catchup=False,
) as dag:

    ingest = BashOperator(
        task_id="ingest",
        bash_command=f"python {PMS_HOME}/src/ingest/simulate_sensor_stream.py --out {PMS_HOME}/data/raw/sensors.csv --seconds 600"
    )

    features = BashOperator(
        task_id="features",
        bash_command=f"python {PMS_HOME}/src/features/build_features.py --in {PMS_HOME}/data/raw/sensors.csv --out {PMS_HOME}/data/interim/windows.npy --window 60 --stride 10"
    )

    train = BashOperator(
        task_id="train",
        bash_command=f"python {PMS_HOME}/src/models/train.py --windows {PMS_HOME}/data/interim/windows.npy --epochs 3 --model_out {PMS_HOME}/data/models/autoencoder.pt --threshold {PMS_HOME}/data/models/threshold.json"
    )

    infer = BashOperator(
        task_id="infer",
        bash_command=f"python {PMS_HOME}/src/models/infer.py --in {PMS_HOME}/data/raw/sensors.csv --model {PMS_HOME}/data/models/autoencoder.pt --threshold {PMS_HOME}/data/models/threshold.json --out {PMS_HOME}/data/interim/anomaly_scores.csv"
    )

    ingest >> features >> train >> infer
