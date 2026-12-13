"""Unit and live-connectivity tests for YubhubJobsProvider."""

from __future__ import annotations

import httpx
import pytest

from app.schemas.search_plan import SearchPlan
from app.services.deduplication import deduplicate_postings
from app.services.jobs_provider import (
    JobPosting,
    JobSearchQuery,
    JobsProvider,
    ProviderHTTPError,
    ProviderRateLimitError,
    ProviderTimeoutError,
)
from app.services.orchestrator import evaluate_posting_relevance, execute_search_plan, select_providers
from app.services.yubhub_provider import YubhubJobsProvider


def _mock_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_yubhub_successful_retrieval_normalization_and_attribution() -> None:
    """Successful JSON retrieval normalizes salary, work mode, date, and CC BY 4.0 attribution."""
    client = _mock_client(
        lambda req: httpx.Response(
            200,
            json={
                "data": {
                    "count": 1,
                    "jobs": [
                        {
                            "id": "job_yh_1",
                            "title": "Software Engineer",
                            "company": "Workday",
                            "location": "Austin, TX",
                            "salary_range": "$140,000 USD - $180,000 USD",
                            "work_arrangement": "hybrid",
                            "experience_level": "mid",
                            "category": "Engineering",
                            "industry": "Technology",
                            "source_url": "https://example.com/jobs/1",
                            "enriched_at": 1797124318737,
                        }
                    ],
                }
            },
        )
    )
    provider = YubhubJobsProvider(client=client)
    results = provider.search_jobs(JobSearchQuery(role="Software Engineer", location="Austin, TX", limit=10))

    assert len(results) == 1
    job = results[0]
    assert job.title == "Software Engineer"
    assert job.company == "Workday"
    assert job.location == "Austin, TX"
    assert job.description is None
    assert job.salary_min == 140000.0
    assert job.salary_max == 180000.0
    assert job.currency == "USD"
    assert job.work_mode == "Hybrid"
    assert job.experience == "mid"
    assert job.posted_at is not None
    assert job.url == "https://example.com/jobs/1"
    assert job.source == "yubhub"
    assert job.raw_metadata["attribution"] == "Data by YubHub (https://yubhub.co)"


def test_yubhub_handles_missing_description_salary_and_location() -> None:
    """Missing optional fields remain None without inventing salary or location."""
    client = _mock_client(
        lambda req: httpx.Response(
            200,
            json={
                "data": {
                    "jobs": [
                        {
                            "id": "job_yh_min",
                            "title": "Data Analyst",
                            "company": "ExampleCo",
                            "location": None,
                            "salary_range": None,
                            "source_url": "https://example.com/jobs/min",
                        }
                    ]
                }
            },
        )
    )
    provider = YubhubJobsProvider(client=client)
    results = provider.search_jobs(JobSearchQuery(role="Data Analyst", location="Austin, TX"))
    assert len(results) == 1
    assert results[0].description is None
    assert results[0].salary_min is None
    assert results[0].salary_max is None
    assert results[0].currency is None
    assert results[0].location is None


def test_yubhub_handles_invalid_json_missing_jobs_timeout_and_rate_limit() -> None:
    """Invalid JSON, missing data.jobs, timeout, and HTTP 429 raise typed JobsProviderErrors."""
    invalid_json_provider = YubhubJobsProvider(
        client=_mock_client(lambda req: httpx.Response(200, text="not-json"))
    )
    with pytest.raises(ProviderHTTPError):
        invalid_json_provider.search_jobs(JobSearchQuery(role="Data Analyst", location="Austin, TX"))

    missing_jobs_provider = YubhubJobsProvider(
        client=_mock_client(lambda req: httpx.Response(200, json={"data": {}}))
    )
    with pytest.raises(ProviderHTTPError):
        missing_jobs_provider.search_jobs(JobSearchQuery(role="Data Analyst", location="Austin, TX"))

    rate_limited = YubhubJobsProvider(
        client=_mock_client(lambda req: httpx.Response(429, headers={"Retry-After": "60"}))
    )
    with pytest.raises(ProviderRateLimitError, match="429"):
        rate_limited.search_jobs(JobSearchQuery(role="Data Analyst", location="Austin, TX"))

    def _timeout(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=req)

    timed_out = YubhubJobsProvider(client=_mock_client(_timeout))
    with pytest.raises(ProviderTimeoutError):
        timed_out.search_jobs(JobSearchQuery(role="Data Analyst", location="Austin, TX"))


def test_yubhub_deduplication_relevance_geography_and_failure_isolation() -> None:
    """Verify YubHub deduplication, role/geo filtering, India skip, and failure isolation."""
    p1 = JobPosting(
        title="Software Engineer",
        company="Workday",
        location="Austin, TX",
        url="https://example.com/jobs/1?utm_source=yubhub",
        source="yubhub",
    )
    p2 = JobPosting(
        title="Software Engineer",
        company="Workday",
        location="Austin, TX",
        url="https://example.com/jobs/1",
        source="adzuna",
    )
    dedup = deduplicate_postings([p1, p2])
    assert len(dedup.unique_postings) == 1
    assert dedup.duplicate_count == 1

    ok_us, _ = evaluate_posting_relevance(p1, "Software Engineer", "Austin, TX")
    assert ok_us is True

    foreign = JobPosting(
        title="Software Engineer",
        company="BerlinCo",
        location="Berlin, Germany",
        url="https://example.com/de",
        source="yubhub",
    )
    ok_in, reason_in = evaluate_posting_relevance(foreign, "Software Engineer", "Bangalore, India")
    assert ok_in is False and reason_in is not None

    # India local search skips yubhub; US local search selects yubhub
    providers = {"yubhub": YubhubJobsProvider(client=_mock_client(lambda r: httpx.Response(200, json={"data": {"jobs": []}})))}
    sel_in, skip_in = select_providers(location="Bangalore, India", work_mode=None, available_providers=providers)
    assert "yubhub" not in sel_in and "yubhub" in skip_in

    sel_us, skip_us = select_providers(location="Austin, TX", work_mode=None, available_providers=providers)
    assert "yubhub" in sel_us and "yubhub" not in skip_us

    # Failure isolation: failing provider alongside healthy YubHub retains YubHub results
    class _FailingProvider(JobsProvider):
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            raise ProviderHTTPError("HTTP 500")

    ok_yubhub = YubhubJobsProvider(
        client=_mock_client(
            lambda req: httpx.Response(
                200,
                json={
                    "data": {
                        "jobs": [
                            {
                                "id": "job_yh_austin",
                                "title": "Software Engineer",
                                "company": "AustinCo",
                                "location": "Austin, TX",
                                "source_url": "https://example.com/austin",
                            }
                        ]
                    }
                },
            )
        )
    )
    plan = SearchPlan(
        original_role="Software Engineer",
        original_location="Austin, TX",
        selected_providers=["adzuna", "yubhub"],
        target_posting_count=5,
    )
    outcome = execute_search_plan(plan, {"adzuna": _FailingProvider(), "yubhub": ok_yubhub}, max_expansion_rounds=0)
    assert len(outcome.postings) == 1
    assert outcome.postings[0].source == "yubhub"
    assert outcome.provider_stats["adzuna"]["failures"] == 1


@pytest.mark.integration
def test_yubhub_live_feed_connectivity_integration() -> None:
    """Verify real YubHub public /search connectivity with zero API keys."""
    provider = YubhubJobsProvider()
    results = provider.search_jobs(JobSearchQuery(role="Software Engineer", location="Austin, TX", limit=10))
    assert len(results) >= 1
    assert all(p.source == "yubhub" for p in results)
    assert all(p.raw_metadata.get("attribution") == "Data by YubHub (https://yubhub.co)" for p in results)
    print(f"YUBHUB_LIVE_COUNT={len(results)} SAMPLE_TITLE={results[0].title!r} SAMPLE_LOC={results[0].location!r}")
