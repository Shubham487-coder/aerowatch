.PHONY: install lint format test check evaluate train api smoke versions replay batchcheck image image-arm up down deploy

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

api:
	uv run uvicorn aerowatch.api.main:build_app --factory --port 8800

smoke:
	uv run python scripts/api_smoke_test.py

versions:
	uv run python scripts/register_versions.py

replay:
	uv run python scripts/api_realtime_replay.py

batchcheck:
	uv run python scripts/check_batch_independence.py

image:
	docker build -f docker/api/Dockerfile -t aerowatch-api .

image-arm:
	docker buildx build --platform linux/arm64 -f docker/api/Dockerfile -t aerowatch-api:arm64 --load .
	docker run --rm --platform linux/arm64 aerowatch-api:arm64 python -c "import platform, aerowatch.api.main; print('API imports on', platform.machine())"

up:
	docker compose up -d --build

down:
	docker compose down

deploy:
	@echo Not implemented yet
