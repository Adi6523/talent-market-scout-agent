"""Remotive public remote jobs API provider adapter (no API key required)."""

from __future__ import annotations

import time
from typing import Any, Optional

import httpx

from app.services.jobs_provider import (
    JobPosting,
    JobSearchQuery,
    JobsProvider,
    ProviderHTTPError,
    ProviderRateLimitError,
    ProviderTimeoutError,
)


class RemotiveJobsProvider(JobsProvider):
    """JobsProvider backed by Remotive's public /api/remote-jobs endpoint."""

    name = "remotive"
    DEFAULT_BASE_URL = "https://remotive.com"
    SEARCH_ENDPOINT = "/api/remote-jobs"

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_BASE_URL,
        timeout_seconds: float = 15.0,
        cache_ttl_seconds: float = 600.0,
        client: Optional[httpx.Client] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.cache_ttl_seconds = cache_ttl_seconds
        self._client = client
        self._cache: dict[str, tuple[float, list[JobPosting]]] = {}

    def _normalize_job(self, item: dict[str, Any]) -> Optional[JobPosting]:
        title = str(item.get("title") or "").strip()
        if not title:
            return None

        tags = [
            str(t).strip()
            for t in (item.get("tags") or [])
            if str(t).strip()
        ]
        loc = str(item.get("candidate_required_location") or "").strip() or "Worldwide"
        salary_text = str(item.get("salary") or "").strip() or None

        return JobPosting(
            title=title,
            company=str(item.get("company_name") or "").strip() or None,
            location=loc,
            description=str(item.get("description") or "").strip() or None,
            skills=tags,
            salary_min=None,
            salary_max=None,
            currency=None,
            experience=None,
            posted_at=str(item.get("publication_date") or "").strip() or None,
            work_mode="Remote",
            url=str(item.get("url") or "").strip() or None,
            source=self.name,
            raw_metadata={
                "id": item.get("id"),
                "category": item.get("category"),
                "job_type": item.get("job_type"),
                "salary_text": salary_text,
            },
        )

    def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
        search_term = query.role.strip()
        cache_key = search_term.lower()
        now = time.monotonic()
        cached = self._cache.get(cache_key)
        if cached is not None and (now - cached[0]) < self.cache_ttl_seconds:
            return list(cached[1][: query.limit])

        url = f"{self.base_url}{self.SEARCH_ENDPOINT}"
        params = {"search": search_term, "limit": max(20, min(query.limit, 50))}
        try:
            if self._client is not None:
                resp = self._client.get(url, params=params, timeout=self.timeout_seconds)
            else:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    resp = client.get(url, params=params)
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                f"Remotive request timed out after {self.timeout_seconds}s: {exc}"
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderHTTPError(f"Remotive transport error: {exc}") from exc

        if resp.status_code == 429:
            raise ProviderRateLimitError("Remotive HTTP 429 rate limit exceeded.")
        if resp.status_code >= 400:
            raise ProviderHTTPError(f"Remotive HTTP {resp.status_code}: {resp.text[:200]}")

        try:
            payload = resp.json()
        except ValueError as exc:
            raise ProviderHTTPError(f"Remotive returned invalid JSON: {exc}") from exc

        raw_jobs = payload.get("jobs") if isinstance(payload, dict) else None
        if not isinstance(raw_jobs, list):
            raise ProviderHTTPError("Remotive response missing 'jobs' list.")

        normalized: list[JobPosting] = []
        for item in raw_jobs:
            if not isinstance(item, dict):
                continue
            posting = self._normalize_job(item)
            if posting is not None:
                normalized.append(posting)

        self._cache[cache_key] = (now, list(normalized))
        return normalized[: query.limit]
