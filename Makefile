# ===== Predictive Maintenance Makefile (TAB recipes) =====
SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c

# Python & runtime
PY ?= python3
UVICORN ?= uvicorn
WINLEN ?= 60
STRIDE ?= 10
SECONDS ?= 120
PORT ?= 8000

VENV := .venv
REQ  := requirements-311.txt

define ensure_venv
@test -d $(VENV) || ($(PY) -m venv $(VENV))
endef

# ---- Setup --------------------------------------------------------------

venv: ## Create Python 3.11 virtualenv
	$(PY) -m venv $(VENV)

deps: ## Install deps (PyTorch CPU + project)
	$(call ensure_venv)
	. $(VENV)/bin/activate && $(PY) -m pip install --upgrade pip setuptools wheel
	. $(VENV)/bin/activate && $(PY) -m pip install -r $(REQ)

# ---- Pipeline steps -----------------------------------------------------

simulate: ## Generate synthetic data CSV
	$(call ensure_venv)
	. $(VENV)/bin/activate && $(PY) -m src.ingest.simulate_sensor_stream --out data/raw/sensors.csv --seconds $(SECONDS)
	@echo \"✅ wrote data/raw/sensors.csv\"

features: ## Build sliding windows (NPY)
	$(call ensure_venv)
	. $(VENV)/bin/activate && $(PY) -m src.features.build_features --in data/raw/sensors.csv --out data/interim/windows.npy --window $(WINLEN) --stride $(STRIDE)
	@echo \"✅ wrote data/interim/windows.npy\"

train: ## Train the LSTM autoencoder
	$(call ensure_venv)
	. $(VENV)/bin/activate && $(PY) -m src.models.train \
		--windows data/interim/windows.npy --epochs 5 --model_out data/models/autoencoder.pt
	@echo "✅ trained autoencoder.pt"

infer: ## Batch inference → anomaly_scores.csv
	$(call ensure_venv)
	. $(VENV)/bin/activate && $(PY) -m src.models.infer --in data/raw/sensors.csv --model data/models/autoencoder.pt --threshold data/models/threshold.json --out data/interim/anomaly_scores.csv
	@echo \"✅ wrote data/interim/anomaly_scores.csv\"

payload: ## Build payload.json (last 60 CSV values)
	$(call ensure_venv)
	. $(VENV)/bin/activate && $(PY) -c "import pandas as pd, json; \
df=pd.read_csv('data/raw/sensors.csv'); \
vals=df.iloc[-60:,1].astype(float).tolist(); \
json.dump({'values':vals}, open('payload.json','w')); \
print('payload length:', len(vals))"
	@echo \"✅ wrote payload.json\"

# ---- API ----------------------------------------------------------------

api: ## Start FastAPI server (Ctrl+C to stop)
	$(call ensure_venv)
	. $(VENV)/bin/activate && $(UVICORN) src.api.main:app --reload --port $(PORT)

call: ## Call API /predict with payload.json
	$(call ensure_venv)
	curl -s http://127.0.0.1:$(PORT)/predict \
	  -H "Content-Type: application/json" \
	  --data @payload.json | jq .

# ---- End-to-end ---------------------------------------------------------

e2e: ## simulate→features→train→infer→start API→call /predict
	$(call ensure_venv)
	. $(VENV)/bin/activate && $(PY) -m scripts.e2e_test

# ---- Housekeeping -------------------------------------------------------

clean: ## Remove generated artifacts
	rm -f payload.json
	rm -f data/interim/anomaly_scores.csv data/interim/windows.npy
	rm -f data/models/autoencoder.pt data/models/threshold.json
	@echo \"✅ cleaned artifacts\"

.PHONY: help venv deps simulate features train infer payload call api e2e clean

help: ## Show this help
	@echo 'Usage: make <target>'
	@grep -E '^[a-zA-Z0-9_.-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*## "}{printf "  %-18s %s\n", $$1, $$2}'
dev: ## simulate→features→train→infer→payload→api→call
	$(MAKE) simulate
	$(MAKE) features
	$(MAKE) train
	$(MAKE) infer
	$(MAKE) payload
	( $(MAKE) api & ); sleep 3
	$(MAKE) call
test:  ## Run tests with pytest
	@PYTHONPATH=. $(VENV)/bin/pytest -q 
