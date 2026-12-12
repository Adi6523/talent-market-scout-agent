"""Provider-agnostic job search abstraction, normalized models, and error types."""

from __future__ import annotations

from abc import ABC, abstractmethod
import time
from typing import Any, Callable, Optional

import httpx
from pydantic import BaseModel, Field


class JobsProviderError(RuntimeError):
    """Base exception raised when a jobs data provider fails."""


class ProviderTimeoutError(JobsProviderError):
    """Raised when a jobs provider request exceeds its timeout."""


class ProviderRateLimitError(JobsProviderError):
    """Raised when a jobs provider returns HTTP 429 rate limit exceeded."""


class ProviderHTTPError(JobsProviderError):
    """Raised when a jobs provider returns a non-success HTTP status or invalid payload."""


class JobSearchQuery(BaseModel):
    """Normalized job search parameters passed to any JobsProvider implementation."""

    role: str = Field(..., description="Clarified target role or job title.")
    location: str = Field(..., description="Clarified target hiring location.")
    seniority: Optional[str] = Field(default=None, description="Optional seniority filter.")
    work_mode: Optional[str] = Field(default=None, description="Optional work mode filter.")
    limit: int = Field(default=20, ge=1, le=100, description="Maximum results to request.")


class JobPosting(BaseModel):
    """Normalized job posting returned by a JobsProvider.

    Fields not supplied by a given provider remain None or empty.
    """

    title: str
    company: Optional[str] = None
    location: Optional[str] = None
    description: Optional[str] = None
    skills: list[str] = Field(default_factory=list)
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    currency: Optional[str] = None
    experience: Optional[str] = None
    posted_at: Optional[str] = None
    work_mode: Optional[str] = None
    url: Optional[str] = None
    source: str = "unknown"
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class JobsProvider(ABC):
    """Abstract base class allowing job data providers to be swapped without graph changes."""

    @abstractmethod
    def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
        """Search for job postings matching the given normalized query."""


def execute_json_request(
    *,
    client: httpx.Client,
    method: str,
    url: str,
    provider_name: str,
    params: Optional[dict[str, Any]] = None,
    json_body: Optional[dict[str, Any]] = None,
    max_retries: int = 0,
    backoff_base_seconds: float = 0.5,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Execute an HTTP request with optional 429 backoff and normalized error types."""
    last_response: Optional[httpx.Response] = None

    for attempt in range(max_retries + 1):
        try:
            response = client.request(
                method=method,
                url=url,
                params=params,
                json=json_body,
            )
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                f"{provider_name} request timed out: {exc}"
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderHTTPError(
                f"{provider_name} network error: {exc}"
            ) from exc

        last_response = response
        if response.status_code == 429:
            if attempt < max_retries:
                retry_after_raw = response.headers.get("Retry-After", "").strip()
                delay = backoff_base_seconds * (2**attempt)
                if retry_after_raw:
                    try:
                        delay = max(0.0, min(float(retry_after_raw), 10.0))
                    except ValueError:
                        pass
                if delay > 0:
                    sleep_fn(delay)
                continue
            raise ProviderRateLimitError(
                f"{provider_name} rate limit exceeded (HTTP 429)."
            )
        break

    assert last_response is not None
    response = last_response

    if response.status_code >= 400:
        raise ProviderHTTPError(
            f"{provider_name} returned HTTP {response.status_code}."
        )

    try:
        payload = response.json()
    except ValueError as exc:
        raise ProviderHTTPError(
            f"{provider_name} returned invalid JSON."
        ) from exc

    if not isinstance(payload, dict):
        raise ProviderHTTPError(
            f"{provider_name} returned unexpected payload type: {type(payload).__name__}."
        )

    return payload
