"""Lever Postings public API provider adapter (company-slug scoped, no API key)."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Optional, Sequence

import httpx

from app.services.jobs_provider import (
    JobPosting,
    JobSearchQuery,
    JobsProvider,
    ProviderHTTPError,
    ProviderRateLimitError,
    ProviderTimeoutError,
)


DEFAULT_LEVER_COMPANIES: tuple[str, ...] = ("palantir",)


def _matches_role_and_location(item: dict[str, Any], role: str, location: str) -> bool:
    role_tokens = [t for t in role.strip().lower().split() if len(t) > 1]
    title = str(item.get("text") or "").lower()
    if role_tokens and not all(tok in title for tok in role_tokens):
        return False

    loc_target = (location or "").strip().lower()
    if not loc_target or loc_target in ("remote", "anywhere", "worldwide"):
        return True
    cats = item.get("categories") if isinstance(item.get("categories"), dict) else {}
    job_loc = str(cats.get("location") or "").lower()
    city = loc_target.split(",")[0].strip()
    return city in job_loc or ("remote" in str(item.get("workplaceType") or "").lower() and "remote" in loc_target)


class LeverJobsProvider(JobsProvider):
    """JobsProvider backed by Lever's public Postings API for configured company slugs."""

    name = "lever"
    DEFAULT_BASE_URL = "https://api.lever.co/v0/postings"

    def __init__(
        self,
        *,
        companies: Sequence[str] = DEFAULT_LEVER_COMPANIES,
        base_url: str = DEFAULT_BASE_URL,
        timeout_seconds: float = 15.0,
        cache_ttl_seconds: float = 300.0,
        client: Optional[httpx.Client] = None,
    ) -> None:
        self.companies = tuple(c.strip() for c in companies if c and c.strip())
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.cache_ttl_seconds = cache_ttl_seconds
        self._client = client
        self._cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}

    def is_configured(self) -> bool:
        return len(self.companies) > 0

    def _fetch_company(self, company: str) -> list[dict[str, Any]]:
        now = time.monotonic()
        cached = self._cache.get(company)
        if cached is not None and (now - cached[0]) < self.cache_ttl_seconds:
            return cached[1]

        url = f"{self.base_url}/{company}"
        try:
            if self._client is not None:
                resp = self._client.get(url, params={"mode": "json"}, timeout=self.timeout_seconds)
            else:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    resp = client.get(url, params={"mode": "json"})
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                f"Lever request for '{company}' timed out after {self.timeout_seconds}s: {exc}"
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderHTTPError(f"Lever transport error for '{company}': {exc}") from exc

        if resp.status_code == 429:
            raise ProviderRateLimitError("Lever HTTP 429 rate limit exceeded.")
        if resp.status_code >= 400:
            raise ProviderHTTPError(f"Lever HTTP {resp.status_code} for '{company}': {resp.text[:200]}")

        try:
            payload = resp.json()
        except ValueError as exc:
            raise ProviderHTTPError(f"Lever returned invalid JSON for '{company}': {exc}") from exc

        if not isinstance(payload, list):
            raise ProviderHTTPError(f"Lever response for '{company}' expected JSON list.")

        self._cache[company] = (now, payload)
        return payload

    def _normalize_job(self, item: dict[str, Any], company: str) -> Optional[JobPosting]:
        title = str(item.get("text") or "").strip()
        if not title:
            return None

        cats = item.get("categories") if isinstance(item.get("categories"), dict) else {}
        location = str(cats.get("location") or "").strip() or None
        wp = str(item.get("workplaceType") or "").strip().lower()
        work_mode = "Remote" if wp == "remote" else ("Hybrid" if wp == "hybrid" else ("Onsite" if wp == "onsite" else None))

        created_ms = item.get("createdAt")
        posted_at: Optional[str] = None
        if isinstance(created_ms, (int, float)) and created_ms > 0:
            posted_at = datetime.fromtimestamp(float(created_ms) / 1000.0, tz=timezone.utc).date().isoformat()

        desc = str(item.get("descriptionPlain") or item.get("description") or "").strip() or None
        return JobPosting(
            title=title,
            company=company.title(),
            location=location,
            description=desc,
            skills=[],
            salary_min=None,
            salary_max=None,
            currency=None,
            experience=None,
            posted_at=posted_at,
            work_mode=work_mode,
            url=str(item.get("hostedUrl") or item.get("applyUrl") or "").strip() or None,
            source=self.name,
            raw_metadata={
                "id": item.get("id"),
                "company_slug": company,
                "team": cats.get("team"),
                "department": cats.get("department"),
            },
        )

    def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
        if not self.is_configured():
            return []

        results: list[JobPosting] = []
        for company in self.companies:
            for item in self._fetch_company(company):
                if not isinstance(item, dict):
                    continue
                if not _matches_role_and_location(item, query.role, query.location):
                    continue
                posting = self._normalize_job(item, company)
                if posting is not None:
                    results.append(posting)
                if len(results) >= query.limit:
                    return results[: query.limit]
        return results[: query.limit]
