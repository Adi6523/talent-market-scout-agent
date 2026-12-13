"""Jobicy public remote jobs API adapter (no API key required)."""

from __future__ import annotations

from typing import Any, Optional

import httpx

from app.services.jobs_provider import (
    JobPosting,
    JobSearchQuery,
    JobsProvider,
    execute_json_request,
)
from app.utils.config import DEFAULT_JOBICY_BASE_URL, DEFAULT_JOBS_TIMEOUT_SECONDS


_WORLDWIDE_GEO = {"anywhere", "worldwide", "global", "remote"}
_INDIA_GEO = {"india", "anywhere", "worldwide", "global"}
_US_GEO = {"usa", "united states", "u.s.", "anywhere", "worldwide", "global"}


def is_jobicy_location_eligible(item_geo: str, target_location: str) -> bool:
    """Verify whether a Jobicy remote posting is eligible for the target location."""
    geo_lower = (item_geo or "").strip().lower()
    target_lower = (target_location or "").strip().lower()

    if not target_lower or target_lower in _WORLDWIDE_GEO:
        return True
    if not geo_lower:
        return False
    if target_lower in geo_lower:
        return True

    if any(h in target_lower for h in ("india", "bangalore", "bengaluru", "pune", "mumbai", "delhi")):
        return any(h in geo_lower for h in _INDIA_GEO)
    if any(h in target_lower for h in ("usa", "united states", "texas", "tx", "austin", "california", "new york")):
        return any(h in geo_lower for h in _US_GEO)

    return any(h in geo_lower for h in _WORLDWIDE_GEO)


class JobicyJobsProvider(JobsProvider):
    """JobsProvider implementation backed by Jobicy's public /api/jobs endpoint."""

    BASE_URL = DEFAULT_JOBICY_BASE_URL
    SEARCH_ENDPOINT = "/api/jobs"
    MAX_PAGES = 3

    def __init__(
        self,
        *,
        base_url: str = BASE_URL,
        endpoint_path: str = SEARCH_ENDPOINT,
        timeout_seconds: float = DEFAULT_JOBS_TIMEOUT_SECONDS,
        client: Optional[httpx.Client] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.endpoint_path = endpoint_path
        self.timeout_seconds = timeout_seconds
        self._client = client

    def _matches_role(self, item: dict[str, Any], role: str) -> bool:
        tokens = [t for t in role.lower().split() if t]
        if not tokens:
            return True
        title = str(item.get("jobTitle") or item.get("title") or "").lower()
        desc = str(item.get("jobDescription") or item.get("description") or "").lower()
        # Require at least one meaningful role token in the title itself so unrelated
        # HR/payroll jobs mentioning generic words in their description are not matched.
        if not any(tok in title for tok in tokens):
            return False
        searchable = f"{title} {desc}"
        return all(tok in searchable for tok in tokens)

    def _normalize_item(self, item: dict[str, Any]) -> Optional[JobPosting]:
        title = str(item.get("jobTitle") or item.get("title") or "").strip()
        if not title:
            return None

        s_min_raw = item.get("annualSalaryMin") or item.get("salaryMin")
        s_max_raw = item.get("annualSalaryMax") or item.get("salaryMax")
        salary_min = float(s_min_raw) if isinstance(s_min_raw, (int, float)) else None
        salary_max = float(s_max_raw) if isinstance(s_max_raw, (int, float)) else None
        currency = (
            str(item.get("salaryCurrency") or "").strip().upper() or None
            if (salary_min is not None or salary_max is not None)
            else None
        )

        pub_date = str(item.get("pubDate") or item.get("publishedAt") or "").strip()
        posted_at = pub_date[:10] if pub_date else None
        job_level = str(item.get("jobLevel") or item.get("experience") or "").strip() or None
        job_type = item.get("jobType")
        if isinstance(job_type, list):
            job_type = ", ".join(str(x) for x in job_type if x)

        return JobPosting(
            title=title,
            company=str(item.get("companyName") or item.get("company") or "").strip() or None,
            location=str(item.get("jobGeo") or item.get("location") or "").strip() or None,
            description=str(item.get("jobDescription") or item.get("description") or "").strip() or None,
            skills=[],
            salary_min=salary_min,
            salary_max=salary_max,
            currency=currency,
            experience=job_level,
            posted_at=posted_at,
            work_mode="Remote",
            url=str(item.get("url") or "").strip() or None,
            source="jobicy",
            raw_metadata={
                "id": item.get("id"),
                "jobType": job_type,
                "jobIndustry": item.get("jobIndustry"),
                "salary_period": "annual" if (salary_min is not None or salary_max is not None) else None,
            },
        )

    def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
        """Query Jobicy public remote jobs API with cursor pagination and geo filtering."""
        url = f"{self.base_url}{self.endpoint_path}"
        postings: list[JobPosting] = []
        owns_client = self._client is None
        client = self._client or httpx.Client(timeout=self.timeout_seconds)

        try:
            cursor: Optional[str] = None
            page = 1
            while page <= self.MAX_PAGES and len(postings) < query.limit:
                params: dict[str, Any] = {
                    "count": min(query.limit, 50),
                    "tag": query.role.strip(),
                }
                if cursor:
                    params["cursor"] = cursor

                data = execute_json_request(
                    client=client,
                    method="GET",
                    url=url,
                    provider_name="JobicyJobsProvider",
                    params=params,
                )
                jobs = data.get("jobs") or []
                if not isinstance(jobs, list) or not jobs:
                    break

                for item in jobs:
                    if not isinstance(item, dict):
                        continue
                    item_geo = str(item.get("jobGeo") or item.get("location") or "")
                    if not is_jobicy_location_eligible(item_geo, query.location):
                        continue
                    if not self._matches_role(item, query.role):
                        continue
                    normalized = self._normalize_item(item)
                    if normalized is not None:
                        postings.append(normalized)
                        if len(postings) >= query.limit:
                            break

                next_cursor = data.get("nextCursor") or data.get("cursor")
                if not next_cursor or next_cursor == cursor:
                    break
                cursor = str(next_cursor)
                page += 1
        finally:
            if owns_client:
                client.close()

        return postings[: query.limit]
