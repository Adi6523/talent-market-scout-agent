"""Youth4work public jobs API adapter.

Official OpenAPI specification: https://mcp.youth4work.com/openapi.json
Endpoint: POST /api/v1/public/tools/search_jobs
Authentication: None required (public tool)
Rate limit: 60 requests/min per IP (HTTP 429 on limit)
"""

from __future__ import annotations

from typing import Any, Optional

import httpx

from app.services.jobs_provider import (
    JobPosting,
    JobSearchQuery,
    JobsProvider,
    execute_json_request,
)
from app.utils.config import (
    DEFAULT_JOBS_TIMEOUT_SECONDS,
    DEFAULT_YOUTH4WORK_BASE_URL,
)


_WORK_MODE_TO_YOUTH4WORK_TYPE = {
    "remote": "work-from-home",
    "work-from-home": "work-from-home",
    "wfh": "work-from-home",
    "full-time": "full-time",
    "full time": "full-time",
    "part-time": "part-time",
    "part time": "part-time",
    "internship": "internship",
}


class Youth4workJobsProvider(JobsProvider):
    """JobsProvider implementation backed by Youth4work's public search_jobs API."""

    OPENAPI_DOCS_URL = "https://mcp.youth4work.com/openapi.json"
    BASE_URL = DEFAULT_YOUTH4WORK_BASE_URL
    SEARCH_ENDPOINT = "/api/v1/public/tools/search_jobs"
    PAGE_SIZE = 20
    MAX_PAGES = 3

    def __init__(
        self,
        *,
        base_url: str = BASE_URL,
        timeout_seconds: float = DEFAULT_JOBS_TIMEOUT_SECONDS,
        client: Optional[httpx.Client] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._client = client

    def _build_payload(self, query: JobSearchQuery, page: int) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "query": query.role.strip()[:100],
            "page": page,
        }
        loc = query.location.strip()
        is_remote_loc = loc.lower() in {"remote", "worldwide", "anywhere"}
        if loc and not is_remote_loc:
            city_only = loc.split(",")[0].strip() if "," in loc else loc
            payload["city"] = city_only[:100]

        if is_remote_loc:
            payload["type"] = "work-from-home"
        elif query.work_mode:
            mapped_type = _WORK_MODE_TO_YOUTH4WORK_TYPE.get(
                query.work_mode.strip().lower()
            )
            if mapped_type:
                payload["type"] = mapped_type

        return payload

    def _normalize_item(self, item: dict[str, Any]) -> Optional[JobPosting]:
        title = str(item.get("title") or "").strip()
        if not title:
            return None

        raw_skills = item.get("skills")
        skills: list[str] = []
        if isinstance(raw_skills, str):
            skills = [s.strip() for s in raw_skills.split(",") if s.strip()]
        elif isinstance(raw_skills, list):
            skills = [str(s).strip() for s in raw_skills if str(s).strip()]

        experience = item.get("experienceYears")
        posted = item.get("posted")
        work_mode = item.get("type")

        return JobPosting(
            title=title,
            company=str(item["company"]).strip() if item.get("company") else None,
            location=str(item["city"]).strip() if item.get("city") else None,
            description=None,
            skills=skills,
            salary_min=None,
            salary_max=None,
            currency=None,
            experience=str(experience).strip() if experience else None,
            posted_at=str(posted).strip() if posted else None,
            work_mode=str(work_mode).strip() if work_mode else None,
            url=str(item["url"]).strip() if item.get("url") else None,
            source="youth4work",
            raw_metadata={
                "id": item.get("id"),
                "government": item.get("government"),
            },
        )

    def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
        """Query Youth4work public search_jobs endpoint and return normalized postings."""
        url = f"{self.base_url}{self.SEARCH_ENDPOINT}"
        postings: list[JobPosting] = []
        owns_client = self._client is None
        client = self._client or httpx.Client(timeout=self.timeout_seconds)

        try:
            page = 1
            while page <= self.MAX_PAGES and len(postings) < query.limit:
                data = execute_json_request(
                    client=client,
                    method="POST",
                    url=url,
                    provider_name="Youth4workJobsProvider",
                    json_body=self._build_payload(query, page),
                )
                results = data.get("results") or []
                if not isinstance(results, list) or not results:
                    break

                for item in results:
                    if not isinstance(item, dict):
                        continue
                    normalized = self._normalize_item(item)
                    if normalized is not None:
                        postings.append(normalized)
                        if len(postings) >= query.limit:
                            break

                if not data.get("hasMore", False):
                    break
                page += 1
        finally:
            if owns_client:
                client.close()

        return postings[: query.limit]
