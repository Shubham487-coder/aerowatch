.PHONY: install lint format test check evaluate train up down deploy

install:
	uv sync
	uv run pre-commit install

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy

format:
	uv run ruff check --fix .
	uv run ruff format .

test:
	uv run pytest --cov

check: lint test

evaluate:
	uv run python experiments/35_project_code_check.py

train:
	uv run python scripts/register_model.py

up:
	docker compose up -d

down:
	docker compose down

deploy:
	@echo Not implemented yet
