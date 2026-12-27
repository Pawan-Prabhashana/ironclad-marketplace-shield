"""Settings, read from the environment. Every variable starts with ``IRONCLAD_``."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEV_SECRET = "local-development-only-change-me-please"  # noqa: S105


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="IRONCLAD_", env_file=".env", extra="ignore")

    env: Literal["local", "production"] = "local"
    demo: bool = True

    database_url: str = "postgresql://ironclad_app:ironclad_app@localhost:5432/ironclad"
    admin_database_url: str = "postgresql://ironclad:ironclad@localhost:5432/ironclad"
    app_password: SecretStr = SecretStr("ironclad_app")
    redis_url: str = "redis://localhost:6379/0"

    event_bus: Literal["kafka", "redis"] = "redis"
    kafka_bootstrap: str = "localhost:9092"
    events_topic: str = "marketplace.events"
    dead_letter_topic: str = "marketplace.events.dead"

    search_backend: Literal["elasticsearch", "postgres"] = "postgres"
    elasticsearch_url: str = "http://localhost:9200"
    elasticsearch_index: str = "products"

    models_dir: Path = Path("models")
    demo_catalogue: Path = Path("data/demo/catalogue.parquet")

    jwt_secret: SecretStr = SecretStr(DEV_SECRET)
    ops_key: SecretStr | None = None
    cors_origins: list[str] = ["http://localhost:3000"]
    public_url: str = "http://localhost:3000"
    api_url: str = "http://localhost:8000"

    payhere_merchant_id: str = ""
    payhere_secret: SecretStr = SecretStr("")
    payhere_sandbox: bool = True
    stripe_secret: SecretStr = SecretStr("")
    stripe_webhook_secret: SecretStr = SecretStr("")
    platform_fee_bps: int = 500

    detect_every_seconds: float = 2.0
    window_hours: float = 168.0

    @model_validator(mode="after")
    def refuse_unsafe_production(self) -> Settings:
        if self.env == "production":
            if self.jwt_secret.get_secret_value() == DEV_SECRET:
                raise ValueError("IRONCLAD_JWT_SECRET must be set in production")
            if self.app_password.get_secret_value() == "ironclad_app":
                raise ValueError("IRONCLAD_APP_PASSWORD must be set in production")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
