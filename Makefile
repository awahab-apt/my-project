PYTHON ?= python3
export PYTHONPATH := src

.PHONY: help setup download features train-vision train-hazard dashboard report pipeline serve test lint clean docker-build docker-run

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-16s\033[0m %s\n", $$1, $$2}'

setup: ## install dependencies
	$(PYTHON) -m pip install --break-system-packages --upgrade pip
	$(PYTHON) -m pip install --break-system-packages -r requirements.txt

download: ## fetch PlantVillage parquet shards + write provenance manifest
	$(PYTHON) -m adr.train.download_data

features: ## extract features + run dataset quality gates
	$(PYTHON) -m adr.train.extract_features

train-vision: ## train, select and calibrate the vision model
	$(PYTHON) -m adr.train.train_vision

train-hazard: ## build the climate hazard layer and live alerts
	$(PYTHON) -m adr.train.train_risk

dashboard: ## render the self-contained HTML dashboard
	$(PYTHON) -m adr.dashboard.build_dashboard

report: ## render the PDF technical report
	$(PYTHON) -m adr.reports.build_report

pipeline: download features train-vision train-hazard dashboard report ## run everything end to end

serve: ## run the FastAPI service with autoreload
	$(PYTHON) -m uvicorn adr.serve.api:app --host 0.0.0.0 --port 8000 --reload

test: ## run the pytest suite
	$(PYTHON) -m pytest tests -q

lint: ## byte-compile every module as a fast syntax gate
	$(PYTHON) -m compileall -q src tests

clean: ## remove generated artefacts (keeps raw data)
	rm -rf artifacts/figures artifacts/reports artifacts/models artifacts/quality \
	       artifacts/plotdata data/processed/pv_features.npz data/processed/radar.sqlite

docker-build: ## build the service image
	docker build -t agri-outbreak-radar .

docker-run: ## run the service image on :8000
	docker run --rm -p 8000:8000 agri-outbreak-radar
