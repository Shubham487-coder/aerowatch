# AeroWatch API image. No model inside: at startup it loads aerowatch-rul@champion from MLflow,
# so a promotion in MLflow reaches the API without a new image (guidebook, Phase 4).
# Build from the repo root:   docker build -f docker/api/Dockerfile -t aerowatch-api .
# Both processor types:       docker buildx build --platform linux/amd64,linux/arm64 \
#                               -f docker/api/Dockerfile -t aerowatch-api .

# ---------- stage 1: install the locked libraries and the project into /app/.venv ----------
FROM python:3.11-slim AS build
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# libraries first (cached until uv.lock changes), without the dev and GPU (explore) groups
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-group explore --no-install-project
# then the project itself, installed as a normal package (the source is not needed afterwards)
COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-dev --no-group explore --no-editable

# ---------- stage 2: the small runtime image ----------
FROM python:3.11-slim
RUN useradd --create-home --uid 10001 aerowatch
COPY --from=build --chown=aerowatch:aerowatch /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
USER aerowatch
WORKDIR /home/aerowatch
EXPOSE 8800
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8800/api/v1/health/live', timeout=4)"]
CMD ["uvicorn", "aerowatch.api.main:build_app", "--factory", "--host", "0.0.0.0", "--port", "8800"]
