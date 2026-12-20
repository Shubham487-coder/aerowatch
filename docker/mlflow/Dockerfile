# MLflow tracking server: the official image of our version, plus the Postgres driver.
ARG MLFLOW_VERSION
FROM ghcr.io/mlflow/mlflow:v${MLFLOW_VERSION}
RUN pip install --no-cache-dir "psycopg[binary]"
