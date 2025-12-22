IMAGE_NAME = itmo-epml-hw-$(shell whoami):latest
CONTAINER_NAME = epml
PORT ?= 1234

.PHONY: install format lint test clean docker-build docker-run docker-clean all

vendor:
	@pip install poetry==2.2.1

install: vendor
	@poetry lock && poetry install
	@poetry run pre-commit install
	@pip install apache-airflow==3.1.5

format:
	@poetry run black src/ tests/
	@poetry run isort src/ tests/

lint:
	@poetry run ruff check src/ tests/
	@poetry run mypy src/
	@poetry run bandit -r src/

test:
	@poetry run pytest tests/ -v --cov=src --cov-report=html --cov-report=term-missing

train: process-data
	@mkdir -p mlruns/artifacts
	@poetry run python -m src.modeling.train

pull-data:
	@poetry run dvc pull

process-data: pull-data
	@poetry run dvc repro

run-mlflow:
	@nohup poetry run mlflow ui --backend-store-uri sqlite:///mlflow.db --backend-store-uri sqlite:///mlflow.db --default-artifact-root file:./mlruns --host 127.0.0.1 --port 5001 > mlflow.log 2>&1 &

run-airflow:
	@mkdir -p $(PWD)/airflow
	@export AIRFLOW_HOME=$(PWD)/airflow && \
	 export AIRFLOW__CORE__LOAD_EXAMPLES=False && \
	 export AIRFLOW__CORE__DAGS_FOLDER=$(PWD)/src/dags && \
	 airflow standalone

clean:
	@find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	@find . -type f -name "*.pyc" -delete
	@find . -type f -name "*.pyo" -delete
	@find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
	@rm -rf htmlcov/ .coverage airflow/ mlflow.db mlruns/ mlflow.log

docker-build:
	@docker build -t ${IMAGE_NAME} .

docker-run: docker-clean docker-build
	@docker run -d -p ${PORT}:${PORT} --env-file env.docker --name ${CONTAINER_NAME} ${IMAGE_NAME}

docker-clean:
	-docker stop ${CONTAINER_NAME} 2>/dev/null || true
	-docker rm ${CONTAINER_NAME} 2>/dev/null || true

docker-clean-force:
	@docker stop ${CONTAINER_NAME} && docker rm ${CONTAINER_NAME}

all: install format lint test
	@echo "OK"
