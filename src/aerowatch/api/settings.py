"""API settings, read from environment variables (prefix AEROWATCH_) or the .env file.

Example: AEROWATCH_MODEL_ALIAS=challenger. Nothing secret has a default; the admin token is only
read from the environment, so the reload endpoint is switched off unless one is set.
"""

from functools import lru_cache

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AEROWATCH_", env_file=".env", extra="ignore")

    mlflow_tracking_uri: str = "http://localhost:5000"
    model_name: str = "aerowatch-rul"
    model_alias: str = "champion"
    admin_token: SecretStr | None = None  # unset = POST /admin/reload is switched off

    # status of a prediction, from the middle value (flights left)
    critical_below: float = Field(default=10, gt=0)
    warning_below: float = Field(default=25, gt=0)

    # request size limits (the model needs each engine's earlier flights too)
    max_request_mb: float = Field(default=200, gt=0)  # one engine's full life is about 40 MB
    max_engines: int = Field(default=20, ge=1)
    max_flights: int = Field(default=200, ge=1)
    max_moments: int = Field(default=5000, ge=1)  # every-10th-second moments per flight

    cors_origins: list[str] = ["http://localhost:8501", "http://localhost:3000"]
    inference_workers: int = Field(default=2, ge=1)

    @field_validator("admin_token", mode="before")
    @classmethod
    def empty_token_means_off(cls, value: object) -> object:
        """Docker Compose passes an empty text when no token is set: that means switched off."""
        return None if value in ("", None) else value

    @model_validator(mode="after")
    def critical_before_warning(self) -> "Settings":
        if self.critical_below >= self.warning_below:
            raise ValueError("critical_below must be smaller than warning_below")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
