"""Mocked unit tests for Youth4work and Arbeitnow JobsProvider adapters."""

from __future__ import annotations

import json

import httpx
import pytest

from app.services.arbeitnow_provider import ArbeitnowJobsProvider
from app.services.jobs_provider import (
    JobSearchQuery,
    ProviderHTTPError,
    ProviderRateLimitError,
    ProviderTimeoutError,
)
from app.services.youth4work_provider import Youth4workJobsProvider
from app.tools.jobs_tools import create_search_jobs_tool


def _mock_client(handler) -> httpx.Client:
    """Create an httpx.Client backed by a deterministic MockTransport."""
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_youth4work_normalizes_response_without_inventing_missing_fields() -> None:
    """Youth4work adapter normalizes returned fields and leaves absent fields as None."""
    captured_payload: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/api/v1/public/tools/search_jobs"
        captured_payload.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "query": "Data Analyst",
                "page": 1,
                "pageSize": 20,
                "hasMore": False,
                "results": [
                    {
                        "id": 248694,
                        "title": "Lead Data Analyst",
                        "company": "Target Corporation",
                        "city": "Bangalore",
                        "type": "full-time",
                        "experienceYears": "8 - 12",
                        "skills": "SQL Server, Decision Making, Data Science",
                        "government": False,
                        "posted": "2026-11-09",
                        "url": "https://www.cos.youth4work.com/target-corporation/jobs/248694",
                    }
                ],
            },
        )

    provider = Youth4workJobsProvider(client=_mock_client(handler))
    postings = provider.search_jobs(
        JobSearchQuery(role="Data Analyst", location="Bangalore", work_mode="full-time")
    )

    assert captured_payload == {
        "query": "Data Analyst",
        "city": "Bangalore",
        "type": "full-time",
        "page": 1,
    }
    assert len(postings) == 1
    job = postings[0]
    assert job.title == "Lead Data Analyst"
    assert job.company == "Target Corporation"
    assert job.location == "Bangalore"
    assert job.skills == ["SQL Server", "Decision Making", "Data Science"]
    assert job.experience == "8 - 12"
    assert job.posted_at == "2026-11-09"
    assert job.work_mode == "full-time"
    assert job.url == "https://www.cos.youth4work.com/target-corporation/jobs/248694"
    assert job.source == "youth4work"
    assert job.description is None
    assert job.salary_min is None
    assert job.salary_max is None
    assert job.currency is None


def test_youth4work_handles_empty_results() -> None:
    """Empty results array returns an empty list cleanly."""
    client = _mock_client(lambda req: httpx.Response(200, json={"results": [], "hasMore": False}))
    provider = Youth4workJobsProvider(client=client)

    assert provider.search_jobs(JobSearchQuery(role="Quantum Chef", location="Pune")) == []


@pytest.mark.parametrize(
    ("status_code", "expected_exc"),
    [
        (429, ProviderRateLimitError),
        (500, ProviderHTTPError),
    ],
)
def test_youth4work_handles_http_errors_and_rate_limits(status_code: int, expected_exc) -> None:
    """HTTP 429 and 5xx map to typed provider exceptions."""
    client = _mock_client(lambda req: httpx.Response(status_code, json={"error": "failed"}))
    provider = Youth4workJobsProvider(client=client)

    with pytest.raises(expected_exc):
        provider.search_jobs(JobSearchQuery(role="Data Analyst", location="Bangalore"))


def test_youth4work_handles_timeout() -> None:
    """Request timeouts raise ProviderTimeoutError."""

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    provider = Youth4workJobsProvider(client=_mock_client(timeout_handler))
    with pytest.raises(ProviderTimeoutError):
        provider.search_jobs(JobSearchQuery(role="Data Analyst", location="Bangalore"))


def test_arbeitnow_filters_and_normalizes_without_inventing_salary_or_experience() -> None:
    """Arbeitnow adapter filters client-side, paginates, and normalizes fields."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/api/job-board-api"
        page = request.url.params.get("page")
        if page == "1":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "slug": "marketing-manager-munich",
                            "company_name": "Other GmbH",
                            "title": "Marketing Manager",
                            "description": "<p>Marketing</p>",
                            "remote": False,
                            "url": "https://www.arbeitnow.com/view/marketing-manager-munich",
                            "tags": ["Marketing"],
                            "job_types": ["Full-time"],
                            "location": "Munich",
                            "created_at": 1700000000,
                        }
                    ],
                    "links": {"next": "https://www.arbeitnow.com/api/job-board-api?page=2"},
                },
            )
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "slug": "python-backend-berlin",
                        "company_name": "Example Tech GmbH",
                        "title": "Senior Backend Engineer",
                        "description": "<p>Python and FastAPI</p>",
                        "remote": True,
                        "url": "https://www.arbeitnow.com/view/python-backend-berlin",
                        "tags": ["Python", "FastAPI"],
                        "job_types": ["Full-time"],
                        "location": "Berlin",
                        "created_at": 1700000000,
                    }
                ],
                "links": {"next": None},
            },
        )

    provider = ArbeitnowJobsProvider(client=_mock_client(handler))
    postings = provider.search_jobs(
        JobSearchQuery(role="Python Engineer", location="Berlin", work_mode="remote")
    )

    assert len(postings) == 1
    job = postings[0]
    assert job.title == "Senior Backend Engineer"
    assert job.company == "Example Tech GmbH"
    assert job.location == "Berlin"
    assert job.description == "<p>Python and FastAPI</p>"
    assert job.skills == ["Python", "FastAPI"]
    assert job.work_mode == "Remote"
    assert job.posted_at == "2023-11-14"
    assert job.url == "https://www.arbeitnow.com/view/python-backend-berlin"
    assert job.source == "arbeitnow"
    assert job.salary_min is None
    assert job.salary_max is None
    assert job.currency is None
    assert job.experience is None


def test_arbeitnow_handles_empty_rate_limit_and_timeout() -> None:
    """Arbeitnow adapter handles empty data, HTTP 429, and timeouts gracefully."""
    empty_provider = ArbeitnowJobsProvider(
        client=_mock_client(lambda req: httpx.Response(200, json={"data": [], "links": {}}))
    )
    assert empty_provider.search_jobs(JobSearchQuery(role="Data Analyst", location="Berlin")) == []

    rate_limited = ArbeitnowJobsProvider(
        client=_mock_client(lambda req: httpx.Response(429, json={"message": "Too Many Requests"}))
    )
    with pytest.raises(ProviderRateLimitError):
        rate_limited.search_jobs(JobSearchQuery(role="Data Analyst", location="Berlin"))

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("connect timeout", request=request)

    timed_out = ArbeitnowJobsProvider(client=_mock_client(timeout_handler))
    with pytest.raises(ProviderTimeoutError):
        timed_out.search_jobs(JobSearchQuery(role="Data Analyst", location="Berlin"))


def test_search_jobs_tool_returns_structured_error_json_on_provider_failure() -> None:
    """create_search_jobs_tool catches JobsProviderError so ToolNode does not crash."""
    client = _mock_client(lambda req: httpx.Response(429, json={"error": "rate limit"}))
    tool = create_search_jobs_tool(Youth4workJobsProvider(client=client))

    raw_output = tool.invoke({"role": "Data Analyst", "location": "Bangalore"})
    parsed = json.loads(raw_output)
    assert parsed["results"] == []
    assert "429" in parsed["error"]
