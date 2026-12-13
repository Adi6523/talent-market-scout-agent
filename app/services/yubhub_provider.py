"""YubHub Public API job provider adapter (CC BY 4.0, no API key required)."""

from __future__ import annotations

import re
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


_COUNTRY_CODE_MAP: dict[str, str] = {
    "usa": "US",
    "u.s.": "US",
    "united states": "US",
    "us": "US",
    "austin": "US",
    "texas": "US",
    "new york": "US",
    "san francisco": "US",
    "seattle": "US",
    "uk": "GB",
    "u.k.": "GB",
    "united kingdom": "GB",
    "england": "GB",
    "london": "GB",
    "germany": "DE",
    "berlin": "DE",
    "munich": "DE",
    "canada": "CA",
    "toronto": "CA",
    "vancouver": "CA",
    "france": "FR",
    "paris": "FR",
    "australia": "AU",
    "sydney": "AU",
    "melbourne": "AU",
    "new zealand": "NZ",
    "auckland": "NZ",
}

_CURRENCY_SYMBOL_TO_CODE = {
    "$": "USD",
    "€": "EUR",
    "£": "GBP",
    "zł": "PLN",
}

_SALARY_RANGE_RE = re.compile(
    r"^\s*(?:(?P<sym1>[$€£]|zł)\s*)?(?P<min>\d[\d,]*(?:\.\d+)?)\s*(?P<code1>[A-Z]{3})?"
    r"\s*[-–]\s*"
    r"(?:(?P<sym2>[$€£]|zł)\s*)?(?P<max>\d[\d,]*(?:\.\d+)?)\s*(?P<code2>[A-Z]{3})?"
)


def _parse_salary_range(raw: Optional[str]) -> tuple[Optional[float], Optional[float], Optional[str]]:
    """Conservatively parse an explicit 'min - max' salary string without fabricating."""
    if not raw or not isinstance(raw, str):
        return None, None, None
    match = _SALARY_RANGE_RE.search(raw.strip())
    if not match:
        return None, None, None
    try:
        smin = float(match.group("min").replace(",", ""))
        smax = float(match.group("max").replace(",", ""))
    except ValueError:
        return None, None, None
    if smin <= 0 or smax < smin:
        return None, None, None

    code = match.group("code1") or match.group("code2")
    if not code:
        sym = match.group("sym1") or match.group("sym2")
        code = _CURRENCY_SYMBOL_TO_CODE.get(sym or "")
    return smin, smax, (code.upper() if code else None)


def _epoch_ms_to_iso(value: Any) -> Optional[str]:
    """Convert epoch milliseconds to ISO-8601 UTC date string when valid."""
    if isinstance(value, (int, float)) and value > 0:
        try:
            dt = datetime.fromtimestamp(float(value) / 1000.0, tz=timezone.utc)
            return dt.date().isoformat()
        except (OSError, OverflowError, ValueError):
            return None
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _normalize_work_mode(raw: Optional[str]) -> Optional[str]:
    if not raw or not isinstance(raw, str):
        return None
    low = raw.strip().lower()
    if low == "remote":
        return "Remote"
    if low == "hybrid":
        return "Hybrid"
    if low in ("onsite", "on-site"):
        return "Onsite"
    return raw.strip() or None


def _extract_country_and_city(location: str) -> tuple[Optional[str], Optional[str]]:
    """Infer supported ISO alpha-2 country and city slug from target location."""
    loc_clean = (location or "").strip()
    if not loc_clean or loc_clean.lower() in ("remote", "anywhere", "worldwide"):
        return None, None

    low = loc_clean.lower()
    country_code: Optional[str] = None
    for hint, code in _COUNTRY_CODE_MAP.items():
        if re.search(rf"\b{re.escape(hint)}\b", low):
            country_code = code
            break

    city_slug: Optional[str] = None
    if "," in loc_clean:
        first_part = loc_clean.split(",")[0].strip().lower()
        if first_part and first_part not in ("remote", "anywhere", "worldwide"):
            city_slug = re.sub(r"[^a-z0-9]+", "-", first_part).strip("-") or None
    elif country_code is None and low not in ("remote", "anywhere", "worldwide"):
        city_slug = re.sub(r"[^a-z0-9]+", "-", low).strip("-") or None

    return country_code, city_slug


class YubhubJobsProvider(JobsProvider):
    """JobsProvider backed by YubHub's free public /search endpoint (CC BY 4.0)."""

    name = "yubhub"
    ATTRIBUTION = "Data by YubHub (https://yubhub.co)"
    LICENSE = "CC BY 4.0"
    DEFAULT_BASE_URL = "https://api.yubhub.co"
    SEARCH_ENDPOINT = "/search"
    RATE_LIMIT_NOTE = "30 requests/minute per IP; edge-cached up to 4 hours."

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_BASE_URL,
        timeout_seconds: float = 15.0,
        cache_ttl_seconds: float = 300.0,
        client: Optional[httpx.Client] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.cache_ttl_seconds = cache_ttl_seconds
        self._client = client
        self._cache: dict[tuple[Any, ...], tuple[float, list[JobPosting]]] = {}

    def _build_params(self, query: JobSearchQuery) -> dict[str, Any]:
        q = query.role.strip()[:100]
        per_page = min(max(int(query.limit or 20), 10), 30)
        params: dict[str, Any] = {
            "q": q,
            "page": 1,
            "perPage": per_page,
        }
        country_code, city_slug = _extract_country_and_city(query.location)
        if country_code:
            params["country"] = country_code
        if city_slug:
            params["city"] = city_slug

        wm = (query.work_mode or "").strip().lower()
        if wm in ("remote", "hybrid", "onsite"):
            params["arrangement"] = wm
        elif (query.location or "").strip().lower() in ("remote", "anywhere", "worldwide"):
            params["arrangement"] = "remote"

        sen = (query.seniority or "").strip().lower()
        if sen in ("entry", "junior"):
            params["level"] = "entry"
        elif sen in ("mid", "mid-level", "intermediate"):
            params["level"] = "mid"
        elif sen in ("senior", "staff", "lead", "principal"):
            params["level"] = "senior"

        return params

    def _normalize_job(self, item: dict[str, Any]) -> Optional[JobPosting]:
        title = str(item.get("title") or "").strip()
        if not title:
            return None

        company = str(item.get("company") or "").strip() or None
        location = str(item.get("location") or "").strip() or None
        description = str(item.get("description") or "").strip() or None
        raw_skills = item.get("skills")
        skills = (
            [str(s).strip() for s in raw_skills if str(s).strip()]
            if isinstance(raw_skills, list)
            else []
        )
        salary_range = item.get("salary_range")
        smin, smax, currency = _parse_salary_range(
            str(salary_range) if salary_range is not None else None
        )
        experience = str(item.get("experience_level") or "").strip() or None
        posted_at = _epoch_ms_to_iso(item.get("enriched_at") or item.get("datePosted"))
        work_mode = _normalize_work_mode(item.get("work_arrangement"))
        url = str(item.get("source_url") or item.get("url") or "").strip() or None

        return JobPosting(
            title=title,
            company=company,
            location=location,
            description=description,
            skills=skills,
            salary_min=smin,
            salary_max=smax,
            currency=currency,
            experience=experience,
            posted_at=posted_at,
            work_mode=work_mode,
            url=url,
            source=self.name,
            raw_metadata={
                "id": item.get("id"),
                "category": item.get("category"),
                "industry": item.get("industry"),
                "salary_range": salary_range,
                "attribution": self.ATTRIBUTION,
                "license": self.LICENSE,
            },
        )

    def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
        if len(query.role.strip()) < 2:
            return []

        params = self._build_params(query)
        cache_key = tuple(sorted(params.items()))
        now = time.monotonic()
        cached = self._cache.get(cache_key)
        if cached is not None and (now - cached[0]) < self.cache_ttl_seconds:
            return list(cached[1][: query.limit])

        url = f"{self.base_url}{self.SEARCH_ENDPOINT}"
        try:
            if self._client is not None:
                resp = self._client.get(url, params=params, timeout=self.timeout_seconds)
            else:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    resp = client.get(url, params=params)
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                f"YubHub request timed out after {self.timeout_seconds}s: {exc}"
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderHTTPError(f"YubHub transport error: {exc}") from exc

        if resp.status_code == 429:
            retry_after = resp.headers.get("Retry-After", "")
            raise ProviderRateLimitError(
                f"YubHub HTTP 429 rate limit exceeded (Retry-After={retry_after or 'unspecified'})."
            )
        if resp.status_code >= 400:
            raise ProviderHTTPError(f"YubHub HTTP {resp.status_code}: {resp.text[:200]}")

        try:
            payload = resp.json()
        except ValueError as exc:
            raise ProviderHTTPError(f"YubHub returned invalid JSON: {exc}") from exc

        data = payload.get("data") if isinstance(payload, dict) else None
        raw_jobs = data.get("jobs") if isinstance(data, dict) else None
        if not isinstance(raw_jobs, list):
            raise ProviderHTTPError("YubHub response missing 'data.jobs' list.")

        normalized: list[JobPosting] = []
        for raw_item in raw_jobs:
            if not isinstance(raw_item, dict):
                continue
            posting = self._normalize_job(raw_item)
            if posting is not None:
                normalized.append(posting)

        self._cache[cache_key] = (now, list(normalized))
        return normalized[: query.limit]
