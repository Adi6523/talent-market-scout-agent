"""External service abstractions and job provider adapters."""

from app.services.analytics import (
    analyze_compensation,
    analyze_demand,
    analyze_market,
    analyze_skills,
    chunk_postings,
    normalize_skill,
)
from app.services.arbeitnow_provider import ArbeitnowJobsProvider
from app.services.jobs_provider import (
    JobPosting,
    JobSearchQuery,
    JobsProvider,
    JobsProviderError,
    ProviderHTTPError,
    ProviderRateLimitError,
    ProviderTimeoutError,
)
from app.services.youth4work_provider import Youth4workJobsProvider

__all__ = [
    "JobSearchQuery",
    "JobPosting",
    "JobsProvider",
    "JobsProviderError",
    "ProviderTimeoutError",
    "ProviderRateLimitError",
    "ProviderHTTPError",
    "Youth4workJobsProvider",
    "ArbeitnowJobsProvider",
    "analyze_demand",
    "analyze_compensation",
    "analyze_skills",
    "analyze_market",
    "chunk_postings",
    "normalize_skill",
]
