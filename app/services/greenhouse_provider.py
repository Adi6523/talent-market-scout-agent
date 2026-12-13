"""Greenhouse public Job Board API provider adapter (board-token scoped, no API key)."""

from __future__ import annotations

import html
import time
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


DEFAULT_GREENHOUSE_BOARDS: tuple[str, ...] = ("stripe", "cloudflare")


def _matches_role_and_location(item: dict[str, Any], role: str, location: str) -> bool:
    role_tokens = [t for t in role.strip().lower().split() if len(t) > 1]
    title = str(item.get("title") or "").lower()
    if role_tokens and not all(tok in title for tok in role_tokens):
        return False

    loc_target = (location or "").strip().lower()
    if not loc_target or loc_target in ("remote", "anywhere", "worldwide"):
        return True
    job_loc = str((item.get("location") or {}).get("name") if isinstance(item.get("location"), dict) else item.get("location") or "").lower()
    city = loc_target.split(",")[0].strip()
    if city and city in job_loc:
        return True
    if city == "bangalore" and "bengaluru" in job_loc:
        return True
    if city == "bengaluru" and "bangalore" in job_loc:
        return True

    is_india_target = "india" in loc_target or any(
        c in loc_target for c in ("bangalore", "bengaluru", "pune", "mumbai", "hyderabad", "chennai", "delhi", "noida", "gurgaon", "kolkata")
    )
    is_us_target = any(
        u in loc_target for u in ("usa", "united states", "u.s.", "texas", "austin", "california", "new york", "seattle", "chicago")
    ) or loc_target.endswith(", us")

    if "remote" in job_loc:
        if is_india_target:
            return "india" in job_loc
        if is_us_target:
            return any(u in job_loc for u in ("us-remote", "us - remote", "united states", "usa", "remote, us", "remote - us"))
    return False


class GreenhouseJobsProvider(JobsProvider):
    """JobsProvider backed by Greenhouse's public Job Board API for configured employer boards."""

    name = "greenhouse"
    DEFAULT_BASE_URL = "https://boards-api.greenhouse.io/v1/boards"

    def __init__(
        self,
        *,
        board_tokens: Sequence[str] = DEFAULT_GREENHOUSE_BOARDS,
        base_url: str = DEFAULT_BASE_URL,
        timeout_seconds: float = 15.0,
        cache_ttl_seconds: float = 300.0,
        client: Optional[httpx.Client] = None,
    ) -> None:
        self.board_tokens = tuple(t.strip() for t in board_tokens if t and t.strip())
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.cache_ttl_seconds = cache_ttl_seconds
        self._client = client
        self._cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}

    def is_configured(self) -> bool:
        return len(self.board_tokens) > 0

    def _fetch_board(self, board: str) -> list[dict[str, Any]]:
        now = time.monotonic()
        cached = self._cache.get(board)
        if cached is not None and (now - cached[0]) < self.cache_ttl_seconds:
            return cached[1]

        url = f"{self.base_url}/{board}/jobs"
        try:
            if self._client is not None:
                resp = self._client.get(url, params={"content": "true"}, timeout=self.timeout_seconds)
            else:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    resp = client.get(url, params={"content": "true"})
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                f"Greenhouse request for '{board}' timed out after {self.timeout_seconds}s: {exc}"
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderHTTPError(f"Greenhouse transport error for '{board}': {exc}") from exc

        if resp.status_code == 429:
            raise ProviderRateLimitError("Greenhouse HTTP 429 rate limit exceeded.")
        if resp.status_code >= 400:
            raise ProviderHTTPError(f"Greenhouse HTTP {resp.status_code} for '{board}': {resp.text[:200]}")

        try:
            payload = resp.json()
        except ValueError as exc:
            raise ProviderHTTPError(f"Greenhouse returned invalid JSON for '{board}': {exc}") from exc

        jobs = payload.get("jobs") if isinstance(payload, dict) else None
        if not isinstance(jobs, list):
            raise ProviderHTTPError(f"Greenhouse response for '{board}' missing 'jobs' list.")

        self._cache[board] = (now, jobs)
        return jobs

    def _normalize_job(self, item: dict[str, Any], board: str) -> Optional[JobPosting]:
        title = str(item.get("title") or "").strip()
        if not title:
            return None

        loc_raw = item.get("location")
        loc_name = (
            str(loc_raw.get("name") or "").strip()
            if isinstance(loc_raw, dict)
            else str(loc_raw or "").strip()
        ) or None
        work_mode = "Remote" if loc_name and "remote" in loc_name.lower() else None
        content_raw = item.get("content")
        description = html.unescape(str(content_raw)).strip() if content_raw else None

        return JobPosting(
            title=title,
            company=str(item.get("company_name") or board.title()).strip(),
            location=loc_name,
            description=description,
            skills=[],
            salary_min=None,
            salary_max=None,
            currency=None,
            experience=None,
            posted_at=str(item.get("first_published") or item.get("updated_at") or "").strip() or None,
            work_mode=work_mode,
            url=str(item.get("absolute_url") or "").strip() or None,
            source=self.name,
            raw_metadata={
                "id": item.get("id"),
                "board_token": board,
                "internal_job_id": item.get("internal_job_id"),
            },
        )

    def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
        if not self.is_configured():
            return []

        results: list[JobPosting] = []
        for board in self.board_tokens:
            for item in self._fetch_board(board):
                if not isinstance(item, dict):
                    continue
                if not _matches_role_and_location(item, query.role, query.location):
                    continue
                posting = self._normalize_job(item, board)
                if posting is not None:
                    results.append(posting)
                if len(results) >= query.limit:
                    return results[: query.limit]
        return results[: query.limit]
