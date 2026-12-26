"""Putting a taught model version into the MLflow model registry, as one served package.

The package holds both taught pieces (healthy-engine model, RUL model) and the project code, so it
predicts from flight moments alone (models/pipeline.py). Call inside an active MLflow run.
"""

import tempfile
from pathlib import Path

import joblib
import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
import sklearn

from aerowatch.features.condition_norm import HealthyEngineModel
from aerowatch.models.pipeline import RulPipeline, predict_flights
from aerowatch.models.rul import RulModel

CODE = str(Path(__file__).resolve().parents[1])  # the aerowatch package folder


def requirements() -> list[str]:
    return [
        f"mlflow=={mlflow.__version__}",
        f"scikit-learn=={sklearn.__version__}",
        f"pandas=={pd.__version__}",
        f"numpy=={np.__version__}",
        f"joblib=={joblib.__version__}",
    ]


def register_package(
    healthy: HealthyEngineModel, rul: RulModel, model_name: str, check_on: pd.DataFrame
) -> str:
    """Check the package predicts exactly like the model on `check_on`, then register it.

    Returns the new registry version number.
    """
    with tempfile.TemporaryDirectory() as folder:
        files = {"healthy": Path(folder) / "healthy.joblib", "rul": Path(folder) / "rul.joblib"}
        healthy.save(files["healthy"])
        rul.save(files["rul"])
        artifacts = {name: str(path) for name, path in files.items()}

        package = Path(folder) / "package"
        mlflow.pyfunc.save_model(package, python_model=RulPipeline(), artifacts=artifacts)
        served = mlflow.pyfunc.load_model(str(package)).predict(check_on)
        pd.testing.assert_frame_equal(served, predict_flights(check_on, healthy, rul))

        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=RulPipeline(),
            artifacts=artifacts,
            code_paths=[CODE],
            pip_requirements=requirements(),
            registered_model_name=model_name,
        )
    return str(info.registered_model_version)
