"""External service abstractions and job provider adapters."""

from app.services.adzuna_provider import AdzunaJobsProvider
from app.services.analytics import (
    analyze_compensation,
    analyze_demand,
    analyze_market,
    analyze_skills,
    chunk_postings,
    normalize_skill,
)
from app.services.arbeitnow_provider import ArbeitnowJobsProvider
from app.services.jobicy_provider import JobicyJobsProvider
from app.services.jobs_provider import (
    JobPosting,
    JobSearchQuery,
    JobsProvider,
    JobsProviderError,
    ProviderHTTPError,
    ProviderRateLimitError,
    ProviderTimeoutError,
)
from app.services.jooble_provider import JoobleJobsProvider
from app.services.market_brief import (
    BriefValidationError,
    generate_market_brief,
    render_market_brief_json,
    render_market_brief_markdown,
    validate_brief_against_analytics,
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
    "AdzunaJobsProvider",
    "JoobleJobsProvider",
    "JobicyJobsProvider",
    "analyze_demand",
    "analyze_compensation",
    "analyze_skills",
    "analyze_market",
    "chunk_postings",
    "normalize_skill",
    "BriefValidationError",
    "generate_market_brief",
    "render_market_brief_json",
    "render_market_brief_markdown",
    "validate_brief_against_analytics",
]
