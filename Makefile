.PHONY: up ops down reset install lint test data train reports load

up:            ## Run the whole product at http://localhost:3000
	docker compose up --build

ops:           ## The same, plus MLflow, Airflow, Prometheus and Grafana
	docker compose --profile ops up --build

down:
	docker compose --profile ops down

reset:         ## Stop and delete all local data
	docker compose --profile ops down --volumes

install:
	uv sync --all-extras

lint:
	uv run ruff check src tests dags
	uv run ruff format --check src tests dags
	uv run mypy
	cd web && npm run typecheck

test:
	uv run pytest -q

data:          ## Download every public dataset (about 1.2 GB)
	uv run ironclad download

train: data    ## Rebuild every model from raw data
	uv run python -m ironclad.search.train_encoder
	uv run python -m ironclad.search.train_ranker
	uv run python -m ironclad.fraud.train_shield
	uv run python -m ironclad.demo.catalogue

reports:       ## Reproduce every number in the README
	uv run python -m ironclad.fraud.benchmark --seeds 3 --epochs 200
	uv run python -m ironclad.fraud.evaluate_shield
	uv run python -m ironclad.recs.benchmark
	uv run python -m ironclad.experiments.validate
	cp reports/*_benchmark.json reports/experiment_validation.json reports/containment.json web/reports/

load:          ## Load test a running API
	uv run python scripts/load_test.py
