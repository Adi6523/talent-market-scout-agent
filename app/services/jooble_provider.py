"""Jooble REST API adapter supporting India (in.jooble.org) and configurable hosts."""

from __future__ import annotations

from typing import Any, Optional

import httpx

from app.services.jobs_provider import (
    JobPosting,
    JobSearchQuery,
    JobsProvider,
    ProviderHTTPError,
    execute_json_request,
)
from app.utils.config import DEFAULT_JOBS_TIMEOUT_SECONDS, DEFAULT_JOOBLE_HOST


class JoobleJobsProvider(JobsProvider):
    """JobsProvider implementation backed by the Jooble REST API."""

    DEFAULT_HOST = DEFAULT_JOOBLE_HOST
    MAX_PAGES = 3

    def __init__(
        self,
        *,
        api_key: str = "",
        host: str = DEFAULT_HOST,
        timeout_seconds: float = DEFAULT_JOBS_TIMEOUT_SECONDS,
        client: Optional[httpx.Client] = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.host = (host or DEFAULT_HOST).strip().removeprefix("https://").removeprefix("http://").strip("/")
        self.timeout_seconds = timeout_seconds
        self._client = client

    def is_configured(self) -> bool:
        """Return True when JOOBLE_API_KEY is present."""
        return bool(self.api_key)

    def _normalize_item(self, item: dict[str, Any]) -> Optional[JobPosting]:
        title = str(item.get("title") or "").strip()
        if not title:
            return None

        raw_salary = str(item.get("salary") or "").strip() or None
        updated = str(item.get("updated") or "").strip()
        posted_at = updated[:10] if updated else None
        description = str(item.get("snippet") or item.get("description") or "").strip() or None

        return JobPosting(
            title=title,
            company=str(item.get("company") or "").strip() or None,
            location=str(item.get("location") or "").strip() or None,
            description=description,
            skills=[],
            salary_min=None,
            salary_max=None,
            currency=None,
            experience=None,
            posted_at=posted_at,
            work_mode=str(item.get("type") or "").strip() or None,
            url=str(item.get("link") or "").strip() or None,
            source="jooble",
            raw_metadata={
                "id": item.get("id"),
                "salary_raw": raw_salary,
                "host": self.host,
            },
        )

    def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
        """Query Jooble REST API with POST JSON payload and normalized results."""
        if not self.is_configured():
            raise ProviderHTTPError("JoobleJobsProvider credentials are not configured.")

        url = f"https://{self.host}/api/{self.api_key}"
        postings: list[JobPosting] = []
        owns_client = self._client is None
        client = self._client or httpx.Client(timeout=self.timeout_seconds)

        try:
            page = 1
            while page <= self.MAX_PAGES and len(postings) < query.limit:
                loc = query.location.strip()
                location_param = loc.split(",")[0].strip() if "," in loc else loc
                payload: dict[str, Any] = {
                    "keywords": query.role.strip(),
                    "location": location_param,
                    "page": page,
                    "ResultOnPage": min(query.limit, 50),
                }
                data = execute_json_request(
                    client=client,
                    method="POST",
                    url=url,
                    provider_name="JoobleJobsProvider",
                    json_body=payload,
                )
                jobs = data.get("jobs") or []
                if not isinstance(jobs, list) or not jobs:
                    break

                for item in jobs:
                    if not isinstance(item, dict):
                        continue
                    normalized = self._normalize_item(item)
                    if normalized is not None:
                        postings.append(normalized)
                        if len(postings) >= query.limit:
                            break
                page += 1
        finally:
            if owns_client:
                client.close()

        return postings[: query.limit]
