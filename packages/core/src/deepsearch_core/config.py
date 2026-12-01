from pathlib import Path

from platformdirs import user_data_dir
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def default_data_dir() -> Path:
    """Return the platform user data directory used for downloads and memories."""
    return Path(user_data_dir("deepsearch"))


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o-mini", alias="OPENAI_MODEL")
    model_api_base_url: str = Field(default="https://api.openai.com/v1", alias="MODEL_API_BASE_URL")
    model_timeout_seconds: float = Field(default=180.0, alias="MODEL_TIMEOUT_SECONDS")
    model_max_retries: int = Field(default=1, alias="MODEL_MAX_RETRIES")
    search_max_results: int = Field(default=5, alias="SEARCH_MAX_RESULTS")
    serper_base_url: str = Field(default="https://google.serper.dev/search", alias="SERPER_BASE_URL")
    serper_api_key: str = Field(default="", alias="SERPER_API_KEY")
    serper_gl: str = Field(default="it", alias="SERPER_GL")
    serper_hl: str = Field(default="it", alias="SERPER_HL")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    log_format: str = Field(default="json", alias="LOG_FORMAT")
    benchmark_output: str = Field(default="", alias="BENCHMARK_OUTPUT")
    data_dir: Path = Field(default_factory=default_data_dir, alias="DEEPSEARCH_DATA_DIR")
    langfuse_api_key: str = Field(default="", alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: str = Field(default="", alias="LANGFUSE_SECRET_KEY")
    langfuse_base_url_key: str = Field(default="", alias="LANGFUSE_BASE_URL")

    @field_validator("data_dir", mode="before")
    @classmethod
    def _blank_data_dir_uses_the_default(cls, value: object) -> object:
        """Keep an empty `DEEPSEARCH_DATA_DIR` from resolving to the current directory."""
        if isinstance(value, str) and not value.strip():
            return default_data_dir()
        return value


settings = Settings()
