"""Arbeitnow Job Board API adapter with rate limiting, backoff, and TTL caching.

Official documentation: https://www.arbeitnow.com/blog/job-board-api
Endpoint: GET https://www.arbeitnow.com/api/job-board-api
Authentication: None required
Pagination: `page` query parameter
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Callable, Optional

import httpx

from app.services.jobs_provider import (
    JobPosting,
    JobSearchQuery,
    JobsProvider,
    execute_json_request,
)
from app.utils.config import (
    DEFAULT_ARBEITNOW_BASE_URL,
    DEFAULT_JOBS_TIMEOUT_SECONDS,
)


_US_TARGET_HINTS = {
    "usa",
    "united states",
    "austin",
    "texas",
    "tx",
    "california",
    "new york",
    "seattle",
    "boston",
    "chicago",
    "san francisco",
}
_INDIA_TARGET_HINTS = {"india", "bangalore", "bengaluru", "pune", "mumbai", "delhi", "hyderabad", "chennai"}
_WORLDWIDE_HINTS = {"worldwide", "global", "anywhere", "remote - global"}


def is_arbeitnow_location_eligible(item_location: str, is_remote: bool, target_location: str) -> bool:
    """Verify Arbeitnow listing location/remote eligibility for the user's target market."""
    loc_query = target_location.strip().lower()
    item_loc = item_location.strip().lower()

    if not loc_query:
        return True

    if loc_query in {"remote", "worldwide", "anywhere"}:
        return is_remote or loc_query in item_loc

    if loc_query in item_loc:
        return True

    if not is_remote:
        return False

    # For remote postings, require explicit target-country or worldwide eligibility
    if any(h in loc_query for h in _US_TARGET_HINTS):
        return any(
            h in item_loc
            for h in ("usa", "united states", "u.s.", "us only", "north america", "worldwide", "global", "anywhere")
        )
    if any(h in loc_query for h in _INDIA_TARGET_HINTS):
        return any(h in item_loc for h in ("india", "apac", "worldwide", "global", "anywhere"))

    return any(h in item_loc for h in _WORLDWIDE_HINTS)


class ArbeitnowJobsProvider(JobsProvider):
    """JobsProvider implementation backed by Arbeitnow's public job-board-api."""

    BASE_URL = DEFAULT_ARBEITNOW_BASE_URL
    SEARCH_ENDPOINT = "/api/job-board-api"
    MAX_PAGES = 3

    def __init__(
        self,
        *,
        base_url: str = BASE_URL,
        timeout_seconds: float = DEFAULT_JOBS_TIMEOUT_SECONDS,
        visa_sponsorship: Optional[bool] = None,
        min_request_interval_seconds: float = 0.5,
        max_retries: int = 2,
        backoff_base_seconds: float = 0.5,
        cache_ttl_seconds: float = 300.0,
        client: Optional[httpx.Client] = None,
        time_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.visa_sponsorship = visa_sponsorship
        self.min_request_interval_seconds = max(0.0, min_request_interval_seconds)
        self.max_retries = max(0, max_retries)
        self.backoff_base_seconds = max(0.0, backoff_base_seconds)
        self.cache_ttl_seconds = max(0.0, cache_ttl_seconds)
        self._client = client
        self._time_fn = time_fn
        self._sleep_fn = sleep_fn
        self._last_request_ts: Optional[float] = None
        self._page_cache: dict[tuple[int, Optional[bool]], tuple[float, dict[str, Any]]] = {}

    def _respect_rate_limit(self) -> None:
        """Enforce configurable minimum delay between consecutive live requests."""
        if self._last_request_ts is not None and self.min_request_interval_seconds > 0:
            elapsed = self._time_fn() - self._last_request_ts
            remaining = self.min_request_interval_seconds - elapsed
            if remaining > 0:
                self._sleep_fn(remaining)

    def _fetch_page(self, client: httpx.Client, url: str, page: int) -> dict[str, Any]:
        """Fetch a page from TTL cache or live endpoint with backoff."""
        cache_key = (page, self.visa_sponsorship)
        now = self._time_fn()
        if self.cache_ttl_seconds > 0 and cache_key in self._page_cache:
            cached_at, cached_payload = self._page_cache[cache_key]
            if (now - cached_at) < self.cache_ttl_seconds:
                return cached_payload

        self._respect_rate_limit()
        params: dict[str, Any] = {"page": page}
        if self.visa_sponsorship is not None:
            params["visa_sponsorship"] = str(self.visa_sponsorship).lower()

        data = execute_json_request(
            client=client,
            method="GET",
            url=url,
            provider_name="ArbeitnowJobsProvider",
            params=params,
            max_retries=self.max_retries,
            backoff_base_seconds=self.backoff_base_seconds,
            sleep_fn=self._sleep_fn,
        )
        self._last_request_ts = self._time_fn()
        if self.cache_ttl_seconds > 0:
            self._page_cache[cache_key] = (self._last_request_ts, data)
        return data

    def _matches_query(self, item: dict[str, Any], query: JobSearchQuery) -> bool:
        """Filter Arbeitnow listings client-side against role, location, and work_mode."""
        role_tokens = [t for t in query.role.lower().split() if t]
        title = str(item.get("title") or "").lower()
        description = str(item.get("description") or "").lower()
        tags = " ".join(str(t).lower() for t in (item.get("tags") or []))
        searchable = f"{title} {tags} {description}"

        if role_tokens and not all(tok in searchable for tok in role_tokens):
            return False

        loc_query = query.location.strip()
        item_loc = str(item.get("location") or "")
        is_remote = bool(item.get("remote"))

        if not is_arbeitnow_location_eligible(item_loc, is_remote, loc_query):
            return False

        if query.work_mode and query.work_mode.strip().lower() == "remote" and not is_remote:
            return False

        return True

    def _normalize_item(self, item: dict[str, Any]) -> Optional[JobPosting]:
        title = str(item.get("title") or "").strip()
        if not title:
            return None

        tags = [str(t).strip() for t in (item.get("tags") or []) if str(t).strip()]
        job_types = [str(t).strip() for t in (item.get("job_types") or []) if str(t).strip()]

        created_at = item.get("created_at")
        posted_at: Optional[str] = None
        if isinstance(created_at, (int, float)):
            posted_at = datetime.fromtimestamp(created_at, tz=timezone.utc).date().isoformat()
        elif isinstance(created_at, str) and created_at.strip():
            posted_at = created_at.strip()

        is_remote = item.get("remote") is True
        work_mode = "Remote" if is_remote else (", ".join(job_types) if job_types else None)

        return JobPosting(
            title=title,
            company=str(item["company_name"]).strip() if item.get("company_name") else None,
            location=str(item["location"]).strip() if item.get("location") else None,
            description=str(item["description"]).strip() if item.get("description") else None,
            skills=tags,
            salary_min=None,
            salary_max=None,
            currency=None,
            experience=None,
            posted_at=posted_at,
            work_mode=work_mode,
            url=str(item["url"]).strip() if item.get("url") else None,
            source="arbeitnow",
            raw_metadata={
                "slug": item.get("slug"),
                "remote": item.get("remote"),
                "job_types": job_types,
            },
        )

    def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
        """Fetch Arbeitnow job board pages and return normalized matching postings."""
        url = f"{self.base_url}{self.SEARCH_ENDPOINT}"
        postings: list[JobPosting] = []
        owns_client = self._client is None
        client = self._client or httpx.Client(timeout=self.timeout_seconds)

        try:
            page = 1
            while page <= self.MAX_PAGES and len(postings) < query.limit:
                data = self._fetch_page(client, url, page)
                items = data.get("data") or []
                if not isinstance(items, list) or not items:
                    break

                for item in items:
                    if not isinstance(item, dict):
                        continue
                    if not self._matches_query(item, query):
                        continue
                    normalized = self._normalize_item(item)
                    if normalized is not None:
                        postings.append(normalized)
                        if len(postings) >= query.limit:
                            break

                links = data.get("links") or {}
                if not isinstance(links, dict) or not links.get("next"):
                    break
                page += 1
        finally:
            if owns_client:
                client.close()

        return postings[: query.limit]
