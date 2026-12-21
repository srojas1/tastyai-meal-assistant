"""Centralised settings loaded from environment variables / .env."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM gateway
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    # Model routing: cheap models for structured/tool work, judge from another family
    model_orchestrator: str = "openai/gpt-4o-mini"
    model_search_agent: str = "openai/gpt-4o-mini"
    model_responder: str = "openai/gpt-4o-mini"
    model_judge: str = "google/gemini-3.8-flash"
    model_image: str = "google/gemini-2.5-flash-image"
    generate_images: bool = True

    # Vector DB
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "recipes"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # Data pipeline
    raw_data_path: Path = Path("data/raw/RAW_recipes.csv")
    processed_path: Path = Path("data/processed/recipes.jsonl")
    max_recipes: int = 15000

    # Local state
    state_dir: Path = Path("data/state")
    images_dir: Path = Path("data/images")
    models_dir: Path = Path("data/models")

    # Agent budgets
    search_agent_max_iterations: int = 4
    candidates_per_turn: int = 3

    # Observability
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    @property
    def checkpoints_db(self) -> Path:
        return self.state_dir / "checkpoints.sqlite"

    @property
    def profiles_db(self) -> Path:
        return self.state_dir / "profiles.sqlite"

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()
