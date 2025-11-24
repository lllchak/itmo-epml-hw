IMAGE_NAME = itmo-epml-hw-$(shell whoami):latest
CONTAINER_NAME = epml
PORT ?= 1234

.PHONY: install format lint test clean docker-build docker-run docker-clean all

install:
	poetry lock && poetry install
	poetry run pre-commit install

format:
	poetry run black src/ tests/
	poetry run isort src/ tests/

lint:
	poetry run ruff check src/ tests/
	poetry run mypy src/
	poetry run bandit -r src/

test:
	poetry run pytest tests/ -v --cov=src --cov-report=html --cov-report=term-missing

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
	rm -rf htmlcov/ .coverage

docker-build:
	docker build -t ${IMAGE_NAME} .

docker-run: docker-clean docker-build
	docker run -d -p ${PORT}:${PORT} --env-file env.docker --name ${CONTAINER_NAME} ${IMAGE_NAME}

docker-clean:
	-docker stop ${CONTAINER_NAME} 2>/dev/null || true
	-docker rm ${CONTAINER_NAME} 2>/dev/null || true

docker-clean-force:
	docker stop ${CONTAINER_NAME} && docker rm ${CONTAINER_NAME}

all: install format lint test
	@echo "OK"
