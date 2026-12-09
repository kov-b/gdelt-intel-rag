SHELL := /bin/bash
export PATH := /Applications/Docker.app/Contents/Resources/bin:$(PATH)

P ?= 0

.PHONY: up down fmt test check gate

up:
	docker compose up -d --wait

down:
	docker compose down

fmt:
	uv run ruff format .
	uv run ruff check --fix .

test:
	uv run pytest -q

check:
	uv run python scripts/privacy_check.py
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy --strict src evals
	uv run pytest --cov=gdelt_intel --cov-fail-under=85 -q

gate:
	bash scripts/gates/phase_$(P).sh
