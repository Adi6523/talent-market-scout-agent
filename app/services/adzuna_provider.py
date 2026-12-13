"""Adzuna Jobs API adapter supporting India and international markets."""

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
from app.utils.config import DEFAULT_ADZUNA_BASE_URL, DEFAULT_JOBS_TIMEOUT_SECONDS


_COUNTRY_CURRENCY: dict[str, str] = {
    "in": "INR",
    "us": "USD",
    "gb": "GBP",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "ca": "CAD",
    "au": "AUD",
    "sg": "SGD",
}

_COUNTRY_HINTS: dict[str, tuple[str, ...]] = {
    "in": (
        "india",
        "bangalore",
        "bengaluru",
        "pune",
        "mumbai",
        "delhi",
        "hyderabad",
        "chennai",
        "kolkata",
        "noida",
        "gurgaon",
        "gurugram",
        "karnataka",
        "maharashtra",
    ),
    "us": (
        "usa",
        "united states",
        "u.s.",
        "texas",
        "tx",
        "austin",
        "dallas",
        "houston",
        "california",
        "new york",
        "seattle",
        "boston",
        "chicago",
        "san francisco",
    ),
    "gb": ("uk", "united kingdom", "london", "manchester", "england", "scotland"),
    "de": ("germany", "berlin", "munich", "hamburg", "frankfurt"),
    "ca": ("canada", "toronto", "vancouver", "montreal"),
    "au": ("australia", "sydney", "melbourne"),
    "sg": ("singapore",),
}


def resolve_adzuna_country(location: str) -> str:
    """Map a location string to an Adzuna ISO country code (defaults to 'in' or 'us')."""
    loc = (location or "").strip().lower()
    for code, hints in _COUNTRY_HINTS.items():
        if any(h in loc for h in hints):
            return code
    return "us"


class AdzunaJobsProvider(JobsProvider):
    """JobsProvider implementation backed by the Adzuna Jobs REST API."""

    BASE_URL = DEFAULT_ADZUNA_BASE_URL
    MAX_PAGES = 3
    MAX_RESULTS_PER_PAGE = 50

    def __init__(
        self,
        *,
        app_id: str = "",
        app_key: str = "",
        base_url: str = BASE_URL,
        timeout_seconds: float = DEFAULT_JOBS_TIMEOUT_SECONDS,
        client: Optional[httpx.Client] = None,
    ) -> None:
        self.app_id = app_id.strip()
        self.app_key = app_key.strip()
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._client = client

    def is_configured(self) -> bool:
        """Return True when both Adzuna app_id and app_key are present."""
        return bool(self.app_id and self.app_key)

    def _normalize_item(self, item: dict[str, Any], country: str) -> Optional[JobPosting]:
        title = str(item.get("title") or "").strip()
        if not title:
            return None

        company_obj = item.get("company")
        company = (
            str(company_obj.get("display_name") or "").strip() or None
            if isinstance(company_obj, dict)
            else None
        )
        loc_obj = item.get("location")
        location = (
            str(loc_obj.get("display_name") or "").strip() or None
            if isinstance(loc_obj, dict)
            else None
        )

        s_min_raw = item.get("salary_min")
        s_max_raw = item.get("salary_max")
        salary_min = float(s_min_raw) if isinstance(s_min_raw, (int, float)) else None
        salary_max = float(s_max_raw) if isinstance(s_max_raw, (int, float)) else None
        currency = (
            _COUNTRY_CURRENCY.get(country)
            if (salary_min is not None or salary_max is not None)
            else None
        )

        is_predicted = bool(int(item.get("salary_is_predicted") or 0))
        created = str(item.get("created") or "").strip()
        posted_at = created[:10] if created else None

        cat_obj = item.get("category")
        category = cat_obj.get("label") if isinstance(cat_obj, dict) else None

        return JobPosting(
            title=title,
            company=company,
            location=location,
            description=str(item.get("description") or "").strip() or None,
            skills=[],
            salary_min=salary_min,
            salary_max=salary_max,
            currency=currency,
            experience=None,
            posted_at=posted_at,
            work_mode=str(item.get("contract_type") or "").strip() or None,
            url=str(item.get("redirect_url") or "").strip() or None,
            source="adzuna",
            raw_metadata={
                "id": item.get("id"),
                "country": country,
                "salary_is_predicted": is_predicted,
                "category": category,
            },
        )

    def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
        """Query Adzuna search endpoint with path pagination and normalized postings."""
        if not self.is_configured():
            raise ProviderHTTPError("AdzunaJobsProvider credentials are not configured.")

        country = resolve_adzuna_country(query.location)
        per_page = min(query.limit, self.MAX_RESULTS_PER_PAGE)
        postings: list[JobPosting] = []
        owns_client = self._client is None
        client = self._client or httpx.Client(timeout=self.timeout_seconds)

        try:
            page = 1
            while page <= self.MAX_PAGES and len(postings) < query.limit:
                url = f"{self.base_url}/jobs/{country}/search/{page}"
                params: dict[str, Any] = {
                    "app_id": self.app_id,
                    "app_key": self.app_key,
                    "what": query.role.strip(),
                    "results_per_page": per_page,
                }
                loc = query.location.strip()
                if loc and loc.lower() not in {"india", "usa", "united states", "uk", "remote"}:
                    where_val = loc.split(",")[0].strip() if "," in loc else loc
                    params["where"] = where_val
                if query.work_mode and query.work_mode.strip().lower() == "full-time":
                    params["full_time"] = 1

                data = execute_json_request(
                    client=client,
                    method="GET",
                    url=url,
                    provider_name="AdzunaJobsProvider",
                    params=params,
                )
                results = data.get("results") or []
                if not isinstance(results, list) or not results:
                    break

                for item in results:
                    if not isinstance(item, dict):
                        continue
                    normalized = self._normalize_item(item, country)
                    if normalized is not None:
                        postings.append(normalized)
                        if len(postings) >= query.limit:
                            break
                page += 1
        finally:
            if owns_client:
                client.close()

        return postings[: query.limit]
