"""Configuration management for Talent Market Scout Agent."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv


DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_LLM_PRIMARY_PROVIDER = "gemini"
DEFAULT_LLM_FALLBACK_PROVIDERS: tuple[str, ...] = ("openrouter", "openai")
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_LLM_TIMEOUT_SECONDS = 30.0
DEFAULT_YOUTH4WORK_BASE_URL = "https://mcp.youth4work.com"
DEFAULT_ARBEITNOW_BASE_URL = "https://www.arbeitnow.com"
DEFAULT_ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api"
DEFAULT_JOOBLE_HOST = "in.jooble.org"
DEFAULT_JOBICY_BASE_URL = "https://jobicy.com"
DEFAULT_YUBHUB_BASE_URL = "https://api.yubhub.co"
DEFAULT_HIMALAYAS_BASE_URL = "https://himalayas.app"
DEFAULT_REMOTIVE_BASE_URL = "https://remotive.com"
DEFAULT_USAJOBS_BASE_URL = "https://data.usajobs.gov/api"
DEFAULT_GREENHOUSE_BOARDS: tuple[str, ...] = ("stripe", "cloudflare")
DEFAULT_LEVER_COMPANIES: tuple[str, ...] = ("palantir",)
DEFAULT_ASHBY_BOARDS: tuple[str, ...] = ("linear",)
DEFAULT_JOBS_TIMEOUT_SECONDS = 15.0


class ConfigurationError(RuntimeError):
    """Raised when required application configuration is missing or invalid."""


def _clean_secret_env(name: str) -> str:
    """Read an optional credential env var, treating placeholders as empty."""
    val = os.getenv(name, "").strip()
    if not val or val.lower().startswith("your-"):
        return ""
    return val


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    google_api_key: str
    gemini_model: str = DEFAULT_GEMINI_MODEL
    llm_primary_provider: str = DEFAULT_LLM_PRIMARY_PROVIDER
    llm_fallback_providers: tuple[str, ...] = DEFAULT_LLM_FALLBACK_PROVIDERS
    openrouter_api_key: str = ""
    openrouter_model: str = ""
    openrouter_base_url: str = DEFAULT_OPENROUTER_BASE_URL
    openai_api_key: str = ""
    openai_model: str = ""
    llm_timeout_seconds: float = DEFAULT_LLM_TIMEOUT_SECONDS
    youth4work_base_url: str = DEFAULT_YOUTH4WORK_BASE_URL
    arbeitnow_base_url: str = DEFAULT_ARBEITNOW_BASE_URL
    adzuna_app_id: str = ""
    adzuna_app_key: str = ""
    adzuna_base_url: str = DEFAULT_ADZUNA_BASE_URL
    jooble_api_key: str = ""
    jooble_host: str = DEFAULT_JOOBLE_HOST
    jobicy_base_url: str = DEFAULT_JOBICY_BASE_URL
    yubhub_base_url: str = DEFAULT_YUBHUB_BASE_URL
    himalayas_base_url: str = DEFAULT_HIMALAYAS_BASE_URL
    remotive_base_url: str = DEFAULT_REMOTIVE_BASE_URL
    greenhouse_boards: tuple[str, ...] = DEFAULT_GREENHOUSE_BOARDS
    lever_companies: tuple[str, ...] = DEFAULT_LEVER_COMPANIES
    ashby_boards: tuple[str, ...] = DEFAULT_ASHBY_BOARDS
    usajobs_api_key: str = ""
    usajobs_user_agent: str = ""
    usajobs_base_url: str = DEFAULT_USAJOBS_BASE_URL
    jobs_timeout_seconds: float = DEFAULT_JOBS_TIMEOUT_SECONDS
    enabled_providers: Optional[tuple[str, ...]] = None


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

    api_key = _clean_secret_env("GOOGLE_API_KEY")
    model_name = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    llm_primary = (
        os.getenv("LLM_PRIMARY_PROVIDER", DEFAULT_LLM_PRIMARY_PROVIDER).strip().lower()
        or DEFAULT_LLM_PRIMARY_PROVIDER
    )
    fallback_raw = os.getenv("LLM_FALLBACK_PROVIDERS", "").strip()
    if fallback_raw:
        llm_fallbacks = tuple(
            p.strip().lower() for p in fallback_raw.split(",") if p.strip()
        )
    elif "LLM_FALLBACK_PROVIDERS" in os.environ:
        llm_fallbacks = ()
    else:
        llm_fallbacks = DEFAULT_LLM_FALLBACK_PROVIDERS
    openrouter_api_key = _clean_secret_env("OPENROUTER_API_KEY")
    openrouter_model = os.getenv("OPENROUTER_MODEL", "").strip()
    openrouter_base_url = (
        os.getenv("OPENROUTER_BASE_URL", DEFAULT_OPENROUTER_BASE_URL).strip()
        or DEFAULT_OPENROUTER_BASE_URL
    )
    openai_api_key = _clean_secret_env("OPENAI_API_KEY")
    openai_model = os.getenv("OPENAI_MODEL", "").strip()
    llm_timeout_raw = os.getenv("LLM_TIMEOUT_SECONDS", "").strip()
    try:
        llm_timeout = float(llm_timeout_raw) if llm_timeout_raw else DEFAULT_LLM_TIMEOUT_SECONDS
    except ValueError:
        llm_timeout = DEFAULT_LLM_TIMEOUT_SECONDS
    youth4work_url = (
        os.getenv("YOUTH4WORK_BASE_URL", DEFAULT_YOUTH4WORK_BASE_URL).strip()
        or DEFAULT_YOUTH4WORK_BASE_URL
    )
    arbeitnow_url = (
        os.getenv("ARBEITNOW_BASE_URL", DEFAULT_ARBEITNOW_BASE_URL).strip()
        or DEFAULT_ARBEITNOW_BASE_URL
    )
    adzuna_app_id = _clean_secret_env("ADZUNA_APP_ID")
    adzuna_app_key = _clean_secret_env("ADZUNA_APP_KEY")
    adzuna_base_url = (
        os.getenv("ADZUNA_BASE_URL", DEFAULT_ADZUNA_BASE_URL).strip()
        or DEFAULT_ADZUNA_BASE_URL
    )
    jooble_api_key = _clean_secret_env("JOOBLE_API_KEY")
    jooble_host = (
        os.getenv("JOOBLE_HOST", DEFAULT_JOOBLE_HOST).strip()
        or DEFAULT_JOOBLE_HOST
    )
    jobicy_base_url = (
        os.getenv("JOBICY_BASE_URL", DEFAULT_JOBICY_BASE_URL).strip()
        or DEFAULT_JOBICY_BASE_URL
    )
    yubhub_base_url = (
        os.getenv("YUBHUB_BASE_URL", DEFAULT_YUBHUB_BASE_URL).strip()
        or DEFAULT_YUBHUB_BASE_URL
    )
    himalayas_base_url = (
        os.getenv("HIMALAYAS_BASE_URL", DEFAULT_HIMALAYAS_BASE_URL).strip()
        or DEFAULT_HIMALAYAS_BASE_URL
    )
    remotive_base_url = (
        os.getenv("REMOTIVE_BASE_URL", DEFAULT_REMOTIVE_BASE_URL).strip()
        or DEFAULT_REMOTIVE_BASE_URL
    )
    gh_raw = os.getenv("GREENHOUSE_BOARD_TOKENS", "").strip()
    greenhouse_boards = (
        tuple(b.strip() for b in gh_raw.split(",") if b.strip())
        if gh_raw
        else DEFAULT_GREENHOUSE_BOARDS
    )
    lever_raw = os.getenv("LEVER_COMPANIES", "").strip()
    lever_companies = (
        tuple(c.strip() for c in lever_raw.split(",") if c.strip())
        if lever_raw
        else DEFAULT_LEVER_COMPANIES
    )
    ashby_raw = os.getenv("ASHBY_BOARDS", "").strip()
    ashby_boards = (
        tuple(b.strip() for b in ashby_raw.split(",") if b.strip())
        if ashby_raw
        else DEFAULT_ASHBY_BOARDS
    )
    usajobs_api_key = _clean_secret_env("USAJOBS_API_KEY")
    usajobs_user_agent = _clean_secret_env("USAJOBS_USER_AGENT")
    usajobs_base_url = (
        os.getenv("USAJOBS_BASE_URL", DEFAULT_USAJOBS_BASE_URL).strip()
        or DEFAULT_USAJOBS_BASE_URL
    )

    timeout_raw = os.getenv("JOBS_API_TIMEOUT_SECONDS", "").strip()
    try:
        jobs_timeout = float(timeout_raw) if timeout_raw else DEFAULT_JOBS_TIMEOUT_SECONDS
    except ValueError:
        jobs_timeout = DEFAULT_JOBS_TIMEOUT_SECONDS

    enabled_raw = os.getenv("ENABLED_PROVIDERS", "").strip()
    enabled_providers = (
        tuple(p.strip().lower() for p in enabled_raw.split(",") if p.strip())
        if enabled_raw
        else None
    )

    if require_api_key and not api_key:
        raise ConfigurationError(
            "GOOGLE_API_KEY is missing. Set GOOGLE_API_KEY in your environment or .env file."
        )

    return Settings(
        google_api_key=api_key,
        gemini_model=model_name,
        llm_primary_provider=llm_primary,
        llm_fallback_providers=llm_fallbacks,
        openrouter_api_key=openrouter_api_key,
        openrouter_model=openrouter_model,
        openrouter_base_url=openrouter_base_url,
        openai_api_key=openai_api_key,
        openai_model=openai_model,
        llm_timeout_seconds=llm_timeout,
        youth4work_base_url=youth4work_url,
        arbeitnow_base_url=arbeitnow_url,
        adzuna_app_id=adzuna_app_id,
        adzuna_app_key=adzuna_app_key,
        adzuna_base_url=adzuna_base_url,
        jooble_api_key=jooble_api_key,
        jooble_host=jooble_host,
        jobicy_base_url=jobicy_base_url,
        yubhub_base_url=yubhub_base_url,
        himalayas_base_url=himalayas_base_url,
        remotive_base_url=remotive_base_url,
        greenhouse_boards=greenhouse_boards,
        lever_companies=lever_companies,
        ashby_boards=ashby_boards,
        usajobs_api_key=usajobs_api_key,
        usajobs_user_agent=usajobs_user_agent,
        usajobs_base_url=usajobs_base_url,
        jobs_timeout_seconds=jobs_timeout,
        enabled_providers=enabled_providers,
    )
