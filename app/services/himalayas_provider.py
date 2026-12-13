"""Himalayas public remote jobs API provider adapter (no API key required)."""

from __future__ import annotations

import time
from datetime import datetime, timezone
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


def _epoch_to_iso(value: Any) -> Optional[str]:
    if isinstance(value, (int, float)) and value > 0:
        try:
            ts = float(value) / 1000.0 if value > 10_000_000_000 else float(value)
            return datetime.fromtimestamp(ts, tz=timezone.utc).date().isoformat()
        except (OSError, OverflowError, ValueError):
            return None
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _matches_role(item: dict[str, Any], role: str) -> bool:
    tokens = [t for t in role.strip().lower().split() if len(t) > 1]
    if not tokens:
        return True
    haystack = " ".join(
        [
            str(item.get("title") or ""),
            str(item.get("excerpt") or ""),
            " ".join(str(c) for c in (item.get("categories") or [])),
        ]
    ).lower()
    return all(tok in haystack for tok in tokens)


class HimalayasJobsProvider(JobsProvider):
    """JobsProvider backed by Himalayas' free public /jobs/api endpoint."""

    name = "himalayas"
    DEFAULT_BASE_URL = "https://himalayas.app"
    SEARCH_ENDPOINT = "/jobs/api"

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_BASE_URL,
        timeout_seconds: float = 15.0,
        cache_ttl_seconds: float = 300.0,
        max_pages: int = 2,
        client: Optional[httpx.Client] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.cache_ttl_seconds = cache_ttl_seconds
        self.max_pages = max(1, max_pages)
        self._client = client
        self._cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}

    def _fetch_page(self, cursor: Optional[str]) -> dict[str, Any]:
        cache_key = cursor or "__first__"
        now = time.monotonic()
        cached = self._cache.get(cache_key)
        if cached is not None and (now - cached[0]) < self.cache_ttl_seconds:
            return {"jobs": cached[1], "nextCursor": None}

        params: dict[str, Any] = {"limit": 20}
        if cursor:
            params["cursor"] = cursor
        url = f"{self.base_url}{self.SEARCH_ENDPOINT}"
        try:
            if self._client is not None:
                resp = self._client.get(url, params=params, timeout=self.timeout_seconds)
            else:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    resp = client.get(url, params=params)
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                f"Himalayas request timed out after {self.timeout_seconds}s: {exc}"
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderHTTPError(f"Himalayas transport error: {exc}") from exc

        if resp.status_code == 429:
            raise ProviderRateLimitError("Himalayas HTTP 429 rate limit exceeded.")
        if resp.status_code >= 400:
            raise ProviderHTTPError(f"Himalayas HTTP {resp.status_code}: {resp.text[:200]}")

        try:
            payload = resp.json()
        except ValueError as exc:
            raise ProviderHTTPError(f"Himalayas returned invalid JSON: {exc}") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("jobs"), list):
            raise ProviderHTTPError("Himalayas response missing 'jobs' list.")

        self._cache[cache_key] = (now, list(payload["jobs"]))
        return payload

    def _normalize_job(self, item: dict[str, Any]) -> Optional[JobPosting]:
        title = str(item.get("title") or "").strip()
        if not title:
            return None

        restrictions = [
            str(r).strip()
            for r in (item.get("locationRestrictions") or [])
            if str(r).strip()
        ]
        location = ", ".join(restrictions) if restrictions else "Anywhere"

        smin_raw = item.get("minSalary")
        smax_raw = item.get("maxSalary")
        smin = float(smin_raw) if isinstance(smin_raw, (int, float)) and smin_raw > 0 else None
        smax = float(smax_raw) if isinstance(smax_raw, (int, float)) and smax_raw > 0 else None
        currency = str(item.get("currency") or "").strip().upper() or None
        if smin is None and smax is None:
            currency = None

        sen_raw = item.get("seniority")
        experience = (
            ", ".join(str(s).strip() for s in sen_raw if str(s).strip())
            if isinstance(sen_raw, list)
            else (str(sen_raw).strip() if sen_raw else None)
        ) or None

        cats = [
            str(c).replace("-", " ").strip()
            for c in (item.get("categories") or [])
            if str(c).strip()
        ]
        return JobPosting(
            title=title,
            company=str(item.get("companyName") or "").strip() or None,
            location=location,
            description=str(item.get("description") or item.get("excerpt") or "").strip() or None,
            skills=cats,
            salary_min=smin,
            salary_max=smax,
            currency=currency,
            experience=experience,
            posted_at=_epoch_to_iso(item.get("pubDate")),
            work_mode="Remote",
            url=str(item.get("applicationLink") or item.get("guid") or "").strip() or None,
            source=self.name,
            raw_metadata={
                "id": item.get("guid") or item.get("applicationLink"),
                "salary_period": item.get("salaryPeriod"),
                "location_restrictions": restrictions,
                "employment_type": item.get("employmentType"),
            },
        )

    def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
        results: list[JobPosting] = []
        cursor: Optional[str] = None
        for _ in range(self.max_pages):
            payload = self._fetch_page(cursor)
            raw_jobs = payload.get("jobs") or []
            for item in raw_jobs:
                if not isinstance(item, dict) or not _matches_role(item, query.role):
                    continue
                posting = self._normalize_job(item)
                if posting is not None:
                    results.append(posting)
                if len(results) >= query.limit:
                    return results[: query.limit]
            next_cursor = payload.get("nextCursor")
            if not next_cursor or next_cursor == cursor:
                break
            cursor = str(next_cursor)
        return results[: query.limit]
