.PHONY: setup train up down demo test evaluate benchmark clean logs

setup:
	uv sync --python 3.12 --extra dev
	uv run python -m streamguard.models.train

train:
	uv run python -m streamguard.models.train

up:
	uv run python -m streamguard.models.train
	docker compose up -d --build

down:
	docker compose down -v --remove-orphans

demo: setup up
	uv run python -m streamguard.chaos.runner

test:
	uv run pytest -v

evaluate: train
	uv run python experiments/evaluate_detectors.py
	uv run python experiments/evaluate_estimators.py

benchmark: up
	uv run python experiments/benchmark_platform.py

logs:
	docker compose logs -f --tail=100

clean: down
	rm -rf artifacts/runtime artifacts/models/challenger_adapted_*.joblib
