"""USAJOBS official US federal jobs REST API provider adapter (requires free API key)."""

from __future__ import annotations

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


class USAJobsProvider(JobsProvider):
    """JobsProvider backed by USAJOBS /api/search (requires USAJOBS_API_KEY & USAJOBS_USER_AGENT)."""

    name = "usajobs"
    DEFAULT_BASE_URL = "https://data.usajobs.gov/api"
    SEARCH_ENDPOINT = "/search"

    def __init__(
        self,
        *,
        api_key: str = "",
        user_agent: str = "",
        base_url: str = DEFAULT_BASE_URL,
        timeout_seconds: float = 15.0,
        client: Optional[httpx.Client] = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.user_agent = user_agent.strip()
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._client = client

    def is_configured(self) -> bool:
        return bool(self.api_key and self.user_agent)

    def _normalize_job(self, entry: dict[str, Any]) -> Optional[JobPosting]:
        desc_obj = entry.get("MatchedObjectDescriptor")
        if not isinstance(desc_obj, dict):
            return None
        title = str(desc_obj.get("PositionTitle") or "").strip()
        if not title:
            return None

        company = str(desc_obj.get("OrganizationName") or "").strip() or None
        location = str(desc_obj.get("PositionLocationDisplay") or "").strip() or None
        url = str(desc_obj.get("PositionURI") or "").strip() or None
        posted_at = str(desc_obj.get("PublicationStartDate") or "").strip() or None

        user_area = desc_obj.get("UserArea") if isinstance(desc_obj.get("UserArea"), dict) else {}
        details = user_area.get("Details") if isinstance(user_area.get("Details"), dict) else {}
        description = str(details.get("JobSummary") or desc_obj.get("QualificationSummary") or "").strip() or None
        work_mode = "Remote" if details.get("TeleworkEligible") else None

        smin: Optional[float] = None
        smax: Optional[float] = None
        currency: Optional[str] = None
        rem = desc_obj.get("PositionRemuneration")
        if isinstance(rem, list) and rem and isinstance(rem[0], dict):
            try:
                low = float(rem[0].get("MinimumRange"))
                high = float(rem[0].get("MaximumRange"))
                if low > 0 and high >= low:
                    smin, smax, currency = low, high, "USD"
            except (TypeError, ValueError):
                pass

        return JobPosting(
            title=title,
            company=company,
            location=location,
            description=description,
            skills=[],
            salary_min=smin,
            salary_max=smax,
            currency=currency,
            experience=None,
            posted_at=posted_at,
            work_mode=work_mode,
            url=url,
            source=self.name,
            raw_metadata={
                "id": entry.get("MatchedObjectId"),
                "department": desc_obj.get("DepartmentName"),
            },
        )

    def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
        if not self.is_configured():
            raise ProviderHTTPError("USAJOBS_API_KEY / USAJOBS_USER_AGENT is not configured.")

        url = f"{self.base_url}{self.SEARCH_ENDPOINT}"
        params: dict[str, Any] = {
            "Keyword": query.role.strip(),
            "ResultsPerPage": min(max(int(query.limit or 20), 1), 50),
        }
        if query.location and query.location.strip().lower() not in ("remote", "anywhere", "worldwide"):
            params["LocationName"] = query.location.strip()
        if (query.work_mode or "").strip().lower() == "remote":
            params["RemoteIndicator"] = "true"

        headers = {
            "Authorization-Key": self.api_key,
            "User-Agent": self.user_agent,
            "Host": "data.usajobs.gov",
        }
        try:
            if self._client is not None:
                resp = self._client.get(url, params=params, headers=headers, timeout=self.timeout_seconds)
            else:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    resp = client.get(url, params=params, headers=headers)
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                f"USAJOBS request timed out after {self.timeout_seconds}s: {exc}"
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderHTTPError(f"USAJOBS transport error: {exc}") from exc

        if resp.status_code in (401, 403):
            raise ProviderHTTPError(f"USAJOBS authentication failed (HTTP {resp.status_code}).")
        if resp.status_code == 429:
            raise ProviderRateLimitError("USAJOBS HTTP 429 rate limit exceeded.")
        if resp.status_code >= 400:
            raise ProviderHTTPError(f"USAJOBS HTTP {resp.status_code}: {resp.text[:200]}")

        try:
            payload = resp.json()
        except ValueError as exc:
            raise ProviderHTTPError(f"USAJOBS returned invalid JSON: {exc}") from exc

        sr = payload.get("SearchResult") if isinstance(payload, dict) else None
        items = sr.get("SearchResultItems") if isinstance(sr, dict) else None
        if not isinstance(items, list):
            raise ProviderHTTPError("USAJOBS response missing 'SearchResult.SearchResultItems' list.")

        results: list[JobPosting] = []
        for entry in items:
            if not isinstance(entry, dict):
                continue
            posting = self._normalize_job(entry)
            if posting is not None:
                results.append(posting)
        return results[: query.limit]
