"""External service abstractions and job provider adapters."""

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
]
