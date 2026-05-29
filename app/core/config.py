"""Application configuration."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables when present."""

    app_name: str = "Keystroke Dynamics Identity Verification"
    database_path: Path = Field(default=Path("data/keystroke.db"))
    artifacts_dir: Path = Field(default=Path("artifacts"))
    min_training_samples_per_user: int = 3
    suspicious_threshold: float = 0.65
    impersonation_threshold: float = 0.35
    profile_drift_threshold: float = 2.5

    class Config:
        env_prefix = "KEYSTROKE_"


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""

    settings = Settings()
    settings.database_path.parent.mkdir(parents=True, exist_ok=True)
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    return settings
