"""Tests for search planning, query expansion, deduplication, rate limiting, caching, and E2E."""

from __future__ import annotations

import httpx
import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.graph.builder import build_scout_graph, create_thread_config
from app.graph.state import create_initial_state
from app.schemas.hiring_request import ClarityAssessment, HiringRequest
from app.schemas.search_plan import SearchPlan
from app.services.arbeitnow_provider import ArbeitnowJobsProvider
from app.services.deduplication import deduplicate_postings, normalize_url
from app.services.jobs_provider import (
    JobPosting,
    JobSearchQuery,
    JobsProvider,
    ProviderHTTPError,
    ProviderRateLimitError,
    ProviderTimeoutError,
)
from tests.conftest import FakeStructuredChatModel, _assess_engineer_texas


# ---------------------------------------------------------------------------
# Deduplication Tests
# ---------------------------------------------------------------------------


def test_normalize_url_strips_tracking_parameters() -> None:
    """Tracking params (utm_*, fbclid, ref) should be stripped while keeping canonical path."""
    u1 = "HTTPS://Example.com/jobs/123/?utm_source=linkedin&fbclid=abc&page=1"
    u2 = "https://example.com/jobs/123?page=1&ref=newsletter"
    assert normalize_url(u1) == normalize_url(u2)


def test_deduplicate_postings_removes_duplicates_and_preserves_distinct_jobs() -> None:
    """Deduplication removes URL/ID/signature duplicates without dropping distinct vacancies."""
    postings = [
        JobPosting(
            title="Python Developer",
            company="Acme",
            location="Pune",
            url="https://example.com/job/1?utm_source=x",
            source="youth4work",
            raw_metadata={"id": 1},
        ),
        JobPosting(
            title="Python Developer",
            company="Acme",
            location="Pune",
            url="https://example.com/job/1",
            source="arbeitnow",
            raw_metadata={"slug": "job-1"},
        ),
        JobPosting(
            title="Python Developer",
            company="Other Corp",
            location="Pune",
            url="https://example.com/job/2",
            source="youth4work",
            raw_metadata={"id": 2},
        ),
    ]
    res = deduplicate_postings(postings)
    assert res.duplicate_count == 1
    assert len(res.unique_postings) == 2
    assert res.unique_postings[0].source == "youth4work"
    assert res.unique_postings[1].company == "Other Corp"


# ---------------------------------------------------------------------------
# Arbeitnow Rate Limiting, Backoff & TTL Caching Tests
# ---------------------------------------------------------------------------


def test_arbeitnow_respects_retry_after_and_uses_ttl_cache() -> None:
    """Arbeitnow retries 429 using Retry-After, enforces delay, and reuses TTL cache."""
    calls = 0
    sleeps: list[float] = []
    clock = [100.0]

    def fake_time() -> float:
        return clock[0]

    def fake_sleep(sec: float) -> None:
        sleeps.append(sec)
        clock[0] += sec

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "1.5"}, json={"error": "slow down"})
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "slug": "py-berlin",
                        "title": "Python Engineer",
                        "company_name": "EuroTech",
                        "location": "Berlin",
                        "remote": True,
                        "tags": ["Python"],
                        "url": "https://www.arbeitnow.com/view/py-berlin",
                        "created_at": 1700000000,
                    }
                ],
                "links": {"next": None},
            },
        )

    provider = ArbeitnowJobsProvider(
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        min_request_interval_seconds=0.5,
        max_retries=2,
        cache_ttl_seconds=300.0,
        time_fn=fake_time,
        sleep_fn=fake_sleep,
    )

    first = provider.search_jobs(JobSearchQuery(role="Python", location="Berlin"))
    second = provider.search_jobs(JobSearchQuery(role="Python", location="Berlin"))

    assert len(first) == 1
    assert len(second) == 1
    assert sleeps == [1.5]
    assert calls == 2  # 2nd search_jobs hit TTL cache with 0 extra HTTP requests


# ---------------------------------------------------------------------------
# End-to-End Scenarios (Tests A - E)
# ---------------------------------------------------------------------------


def test_e2e_a_clear_request_plans_searches_and_deduplicates() -> None:
    """TEST A: Clear request executes intake -> clarity -> plan_search -> execute_search."""
    llm = FakeStructuredChatModel(
        responses={
            HiringRequest: HiringRequest(role="Python Developer", location="Pune, India"),
            ClarityAssessment: ClarityAssessment(is_clear=True),
            SearchPlan: SearchPlan(
                original_role="Python Developer",
                original_location="Pune, India",
                title_variations=["Python Developer", "Python Engineer"],
                location_variations=["Pune", "Bangalore"],
                target_posting_count=10,
                selected_providers=["youth4work", "arbeitnow"],
                search_queries=["Python Developer", "Python"],
            ),
        }
    )

    class _MockY4W(JobsProvider):
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            if query.role == "Python Engineer":
                return [
                    JobPosting(
                        title="Python Backend Engineer",
                        company="PuneTech",
                        location="Pune",
                        url="https://y4w.example/1",
                        source="youth4work",
                    )
                ]
            return []

    class _MockArbeitnow(JobsProvider):
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            return []

    graph = build_scout_graph(
        llm=llm,
        checkpointer=MemorySaver(),
        providers={"youth4work": _MockY4W(), "arbeitnow": _MockArbeitnow()},
        require_plan_approval=False,
    )
    result = graph.invoke(
        create_initial_state("Find Python Developer jobs in Pune, India."),
        config=create_thread_config("e2e-clear"),
    )

    assert "__interrupt__" not in result
    assert result["is_clear"] is True
    assert result["search_plan"]["original_role"] == "Python Developer"
    assert len(result["job_postings"]) == 1
    assert result["job_postings"][0]["source"] == "youth4work"
    assert result["expansion_rounds_used"] >= 1


def test_e2e_b_ambiguous_request_clarifies_and_completes_search() -> None:
    """TEST B: Ambiguous request pauses with interrupt(), resumes, then plans and searches."""
    llm = FakeStructuredChatModel(
        responses={
            HiringRequest: HiringRequest(role="Engineer", location="Texas"),
            ClarityAssessment: _assess_engineer_texas,
            SearchPlan: SearchPlan(
                original_role="Software Engineer",
                original_location="Austin, TX",
                title_variations=["Software Engineer"],
                location_variations=["Austin, TX"],
                target_posting_count=5,
                selected_providers=["arbeitnow"],
            ),
        }
    )

    class _MockArbeitnow(JobsProvider):
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            return [
                JobPosting(
                    title="Software Engineer",
                    company="AustinCo",
                    location="Austin, TX",
                    url="https://arb.example/austin-1",
                    source="arbeitnow",
                )
            ]

    graph = build_scout_graph(
        llm=llm,
        checkpointer=MemorySaver(),
        providers={"arbeitnow": _MockArbeitnow()},
        require_plan_approval=False,
    )
    config = create_thread_config("e2e-ambiguous")

    paused = graph.invoke(create_initial_state("Find Engineer jobs in Texas."), config=config)
    assert "__interrupt__" in paused
    qs = paused["__interrupt__"][0].value["questions"]

    resumed = graph.invoke(
        Command(resume={qs[0]: "Software Engineer", qs[1]: "Austin, TX"}),
        config=config,
    )
    assert "__interrupt__" not in resumed
    assert resumed["clarification_completed"] is True
    assert resumed["role"] == "Software Engineer"
    assert resumed["location"] == "Austin, TX"
    assert len(resumed["job_postings"]) == 1


def test_e2e_c_zero_results_stops_after_two_expansions_and_discloses() -> None:
    """TEST C: Zero results runs max 2 expansion rounds, fabricates nothing, and discloses."""
    llm = FakeStructuredChatModel(
        responses={
            HiringRequest: HiringRequest(role="Underwater Basket Weaver", location="Antarctica"),
            ClarityAssessment: ClarityAssessment(is_clear=True),
            SearchPlan: SearchPlan(
                original_role="Underwater Basket Weaver",
                original_location="Antarctica",
                title_variations=["Underwater Basket Weaver", "Basket Weaver"],
                location_variations=["Antarctica", "Remote"],
                target_posting_count=10,
                selected_providers=["youth4work", "arbeitnow"],
            ),
        }
    )

    class _EmptyProvider(JobsProvider):
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            return []

    graph = build_scout_graph(
        llm=llm,
        checkpointer=MemorySaver(),
        providers={"youth4work": _EmptyProvider(), "arbeitnow": _EmptyProvider()},
        require_plan_approval=False,
    )
    result = graph.invoke(
        create_initial_state("Find Underwater Basket Weaver jobs in Antarctica."),
        config=create_thread_config("e2e-zero"),
    )

    assert result["job_postings"] == []
    assert result["expansion_rounds_used"] == 2
    assert any("No geographically relevant postings found" in d for d in result["broadening_disclosures"])


@pytest.mark.parametrize(
    "failing_exc",
    [
        ProviderRateLimitError("HTTP 429"),
        ProviderHTTPError("HTTP 500"),
        ProviderTimeoutError("timed out"),
        ProviderHTTPError("invalid JSON"),
    ],
)
def test_e2e_d_provider_failure_retains_results_from_healthy_provider(failing_exc) -> None:
    """TEST D: Failure in one provider is recorded while healthy provider results are retained."""
    llm = FakeStructuredChatModel(
        responses={
            HiringRequest: HiringRequest(role="Python Developer", location="Remote"),
            ClarityAssessment: ClarityAssessment(is_clear=True),
            SearchPlan: SearchPlan(
                original_role="Python Developer",
                original_location="Remote",
                title_variations=["Python Developer"],
                location_variations=["Remote"],
                work_mode="remote",
                target_posting_count=5,
                selected_providers=["youth4work", "arbeitnow"],
            ),
        }
    )

    class _FailingProvider(JobsProvider):
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            raise failing_exc

    class _HealthyProvider(JobsProvider):
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            return [
                JobPosting(
                    title="Remote Python Developer",
                    company="RemoteCo",
                    location="Remote",
                    url="https://healthy.example/1",
                    source="arbeitnow",
                )
            ]

    graph = build_scout_graph(
        llm=llm,
        checkpointer=MemorySaver(),
        providers={"youth4work": _FailingProvider(), "arbeitnow": _HealthyProvider()},
        require_plan_approval=False,
    )
    result = graph.invoke(
        create_initial_state("Find Remote Python Developer jobs."),
        config=create_thread_config("e2e-failure"),
    )

    assert len(result["job_postings"]) == 1
    assert result["job_postings"][0]["source"] == "arbeitnow"
    assert len(result["errors"]) >= 1


def test_e2e_e_duplicate_results_across_providers_are_deduplicated() -> None:
    """TEST E: Same job returned by both providers is deduplicated with count and source kept."""
    llm = FakeStructuredChatModel(
        responses={
            HiringRequest: HiringRequest(role="Python Developer", location="Remote"),
            ClarityAssessment: ClarityAssessment(is_clear=True),
            SearchPlan: SearchPlan(
                original_role="Python Developer",
                original_location="Remote",
                title_variations=["Python Developer"],
                location_variations=["Remote"],
                work_mode="remote",
                target_posting_count=10,
                selected_providers=["youth4work", "arbeitnow"],
            ),
        }
    )

    class _P1(JobsProvider):
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            return [
                JobPosting(
                    title="Python Developer",
                    company="SharedCo",
                    location="Remote",
                    url="https://jobs.example/shared?utm_source=y4w",
                    source="youth4work",
                )
            ]

    class _P2(JobsProvider):
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            return [
                JobPosting(
                    title="Python Developer",
                    company="SharedCo",
                    location="Remote",
                    url="https://jobs.example/shared",
                    source="arbeitnow",
                )
            ]

    graph = build_scout_graph(
        llm=llm,
        checkpointer=MemorySaver(),
        providers={"youth4work": _P1(), "arbeitnow": _P2()},
        require_plan_approval=False,
    )
    result = graph.invoke(
        create_initial_state("Find Remote Python Developer jobs."),
        config=create_thread_config("e2e-dedup"),
    )

    assert len(result["job_postings"]) == 1
    assert result["duplicate_count"] >= 1
    assert result["job_postings"][0]["source"] in {"youth4work", "arbeitnow"}
