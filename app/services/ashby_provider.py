"""Ashby Job Board public API provider adapter (board-scoped, no API key)."""

from __future__ import annotations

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


DEFAULT_ASHBY_BOARDS: tuple[str, ...] = ("linear",)


def _matches_role_and_location(item: dict[str, Any], role: str, location: str) -> bool:
    role_tokens = [t for t in role.strip().lower().split() if len(t) > 1]
    title = str(item.get("title") or "").lower()
    if role_tokens and not all(tok in title for tok in role_tokens):
        return False

    loc_target = (location or "").strip().lower()
    if not loc_target or loc_target in ("remote", "anywhere", "worldwide"):
        return True
    job_loc = str(item.get("location") or "").lower()
    city = loc_target.split(",")[0].strip()
    return city in job_loc or (bool(item.get("isRemote")) and "remote" in loc_target)


def _extract_compensation(item: dict[str, Any]) -> tuple[Optional[float], Optional[float], Optional[str]]:
    comp = item.get("compensation")
    if not isinstance(comp, dict) or not item.get("shouldDisplayCompensationOnJobPostings"):
        return None, None, None
    tiers = comp.get("compensationTiers") or comp.get("summaryComponents") or []
    if not isinstance(tiers, list):
        return None, None, None
    for tier in tiers:
        if not isinstance(tier, dict):
            continue
        smin = tier.get("minValue")
        smax = tier.get("maxValue")
        curr = str(tier.get("currencyCode") or "").strip().upper() or None
        if isinstance(smin, (int, float)) and isinstance(smax, (int, float)) and smin > 0 and smax >= smin:
            return float(smin), float(smax), curr
    return None, None, None


class AshbyJobsProvider(JobsProvider):
    """JobsProvider backed by Ashby's public Job Board API for configured employer boards."""

    name = "ashby"
    DEFAULT_BASE_URL = "https://api.ashbyhq.com/posting-api/job-board"

    def __init__(
        self,
        *,
        board_names: Sequence[str] = DEFAULT_ASHBY_BOARDS,
        base_url: str = DEFAULT_BASE_URL,
        timeout_seconds: float = 15.0,
        cache_ttl_seconds: float = 300.0,
        client: Optional[httpx.Client] = None,
    ) -> None:
        self.board_names = tuple(b.strip() for b in board_names if b and b.strip())
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.cache_ttl_seconds = cache_ttl_seconds
        self._client = client
        self._cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}

    def is_configured(self) -> bool:
        return len(self.board_names) > 0

    def _fetch_board(self, board: str) -> list[dict[str, Any]]:
        now = time.monotonic()
        cached = self._cache.get(board)
        if cached is not None and (now - cached[0]) < self.cache_ttl_seconds:
            return cached[1]

        url = f"{self.base_url}/{board}"
        try:
            if self._client is not None:
                resp = self._client.get(url, params={"includeCompensation": "true"}, timeout=self.timeout_seconds)
            else:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    resp = client.get(url, params={"includeCompensation": "true"})
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                f"Ashby request for '{board}' timed out after {self.timeout_seconds}s: {exc}"
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderHTTPError(f"Ashby transport error for '{board}': {exc}") from exc

        if resp.status_code == 429:
            raise ProviderRateLimitError("Ashby HTTP 429 rate limit exceeded.")
        if resp.status_code >= 400:
            raise ProviderHTTPError(f"Ashby HTTP {resp.status_code} for '{board}': {resp.text[:200]}")

        try:
            payload = resp.json()
        except ValueError as exc:
            raise ProviderHTTPError(f"Ashby returned invalid JSON for '{board}': {exc}") from exc

        jobs = payload.get("jobs") if isinstance(payload, dict) else None
        if not isinstance(jobs, list):
            raise ProviderHTTPError(f"Ashby response for '{board}' missing 'jobs' list.")

        self._cache[board] = (now, jobs)
        return jobs

    def _normalize_job(self, item: dict[str, Any], board: str) -> Optional[JobPosting]:
        if item.get("isListed") is False:
            return None
        title = str(item.get("title") or "").strip()
        if not title:
            return None

        location = str(item.get("location") or "").strip() or None
        wp = str(item.get("workplaceType") or "").strip().lower()
        work_mode = "Remote" if (item.get("isRemote") or wp == "remote") else ("Hybrid" if wp == "hybrid" else ("Onsite" if wp == "onsite" else None))
        smin, smax, curr = _extract_compensation(item)
        desc = str(item.get("descriptionPlain") or item.get("descriptionHtml") or "").strip() or None

        return JobPosting(
            title=title,
            company=board.title(),
            location=location,
            description=desc,
            skills=[],
            salary_min=smin,
            salary_max=smax,
            currency=curr,
            experience=None,
            posted_at=str(item.get("publishedAt") or "").strip() or None,
            work_mode=work_mode,
            url=str(item.get("jobUrl") or item.get("applyUrl") or "").strip() or None,
            source=self.name,
            raw_metadata={
                "id": item.get("id"),
                "board_name": board,
                "department": item.get("department"),
                "team": item.get("team"),
            },
        )

    def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
        if not self.is_configured():
            return []

        results: list[JobPosting] = []
        for board in self.board_names:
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
