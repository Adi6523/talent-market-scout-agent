"""Configuration management for Talent Market Scout Agent."""

from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv


DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_YOUTH4WORK_BASE_URL = "https://mcp.youth4work.com"
DEFAULT_ARBEITNOW_BASE_URL = "https://www.arbeitnow.com"
DEFAULT_JOBS_TIMEOUT_SECONDS = 15.0


class ConfigurationError(RuntimeError):
    """Raised when required application configuration is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    google_api_key: str
    gemini_model: str = DEFAULT_GEMINI_MODEL
    youth4work_base_url: str = DEFAULT_YOUTH4WORK_BASE_URL
    arbeitnow_base_url: str = DEFAULT_ARBEITNOW_BASE_URL
    jobs_timeout_seconds: float = DEFAULT_JOBS_TIMEOUT_SECONDS


def load_settings(*, require_api_key: bool = True) -> Settings:
    """Load configuration from `.env` and process environment variables.

    Args:
        require_api_key: When True, raises ConfigurationError if GOOGLE_API_KEY
            is missing or blank.

    Returns:
        A frozen Settings instance.

    Raises:
        ConfigurationError: If GOOGLE_API_KEY is required but not configured.
    """
    load_dotenv()

    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    model_name = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    youth4work_url = (
        os.getenv("YOUTH4WORK_BASE_URL", DEFAULT_YOUTH4WORK_BASE_URL).strip()
        or DEFAULT_YOUTH4WORK_BASE_URL
    )
    arbeitnow_url = (
        os.getenv("ARBEITNOW_BASE_URL", DEFAULT_ARBEITNOW_BASE_URL).strip()
        or DEFAULT_ARBEITNOW_BASE_URL
    )
    timeout_raw = os.getenv("JOBS_API_TIMEOUT_SECONDS", "").strip()
    try:
        jobs_timeout = float(timeout_raw) if timeout_raw else DEFAULT_JOBS_TIMEOUT_SECONDS
    except ValueError:
        jobs_timeout = DEFAULT_JOBS_TIMEOUT_SECONDS

    if require_api_key and (not api_key or api_key == "your-google-api-key-here"):
        raise ConfigurationError(
            "GOOGLE_API_KEY is missing. Set GOOGLE_API_KEY in your environment or .env file."
        )

    return Settings(
        google_api_key=api_key,
        gemini_model=model_name,
        youth4work_base_url=youth4work_url,
        arbeitnow_base_url=arbeitnow_url,
        jobs_timeout_seconds=jobs_timeout,
    )
