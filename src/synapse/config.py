"""Application configuration.

Settings are loaded from environment variables (prefix ``SYNAPSE_``) and an
optional ``.env`` file via pydantic-settings.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for synapse.

    All fields can be overridden with environment variables using the
    ``SYNAPSE_`` prefix, e.g. ``SYNAPSE_DB_PORT=5433``.
    """

    model_config = SettingsConfigDict(
        env_prefix="SYNAPSE_",
        env_file=".env",
        extra="ignore",
    )

    # --- Database ---
    db_host: str = "localhost"
    db_port: int = 5433
    db_name: str = "synapse"
    db_user: str = "synapse"
    db_password: str = "synapse"

    # --- Embeddings ---
    embedding_model: str = "jinaai/jina-embeddings-v2-base-code"
    embedding_dim: int = 768
    fastembed_cache_dir: str | None = None

    # --- Behaviour ---
    similarity_threshold: float = 0.90

    @property
    def dsn(self) -> str:
        """Return a ``postgresql://`` connection string built from DB fields."""
        return (
            f"postgresql://{self.db_user}:{self.db_password}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}"
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached :class:`Settings` instance."""
    return Settings()
