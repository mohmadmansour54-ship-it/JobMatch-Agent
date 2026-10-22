"""Application settings, loaded from environment variables or a `.env` file."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openai_api_key: str = ""
    chat_model: str = "gpt-4o-mini"
    # Upper bound on model turns per request, so a confused model can't loop
    # forever (and can't run up an unbounded bill).
    max_steps: int = 10


@lru_cache
def get_settings() -> Settings:
    return Settings()
