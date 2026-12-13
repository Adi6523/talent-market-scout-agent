"""Unit and live-endpoint tests for expanded job providers (Himalayas, Remotive, Greenhouse, Lever, Ashby, USAJOBS)."""

from __future__ import annotations

import httpx
import pytest

from app.schemas.search_plan import SearchPlan
from app.services.ashby_provider import AshbyJobsProvider
from app.services.deduplication import deduplicate_postings
from app.services.greenhouse_provider import GreenhouseJobsProvider
from app.services.himalayas_provider import HimalayasJobsProvider
from app.services.jobs_provider import (
    JobSearchQuery,
    ProviderHTTPError,
    ProviderRateLimitError,
    ProviderTimeoutError,
)
from app.services.lever_provider import LeverJobsProvider
from app.services.orchestrator import evaluate_posting_relevance, execute_search_plan, select_providers
from app.services.remotive_provider import RemotiveJobsProvider
from app.services.usajobs_provider import USAJobsProvider


def _mock_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_himalayas_parsing_empty_errors_and_timeout() -> None:
    client = _mock_client(
        lambda req: httpx.Response(
            200,
            json={
                "jobs": [
                    {
                        "title": "Software Engineer",
                        "companyName": "CloudCo",
                        "locationRestrictions": ["India"],
                        "minSalary": 100000,
                        "maxSalary": 140000,
                        "currency": "USD",
                        "pubDate": 1797131902,
                        "description": "Python and SQL.",
                        "categories": ["Backend-Engineering"],
                        "applicationLink": "https://himalayas.app/jobs/1",
                        "guid": "h1",
                    }
                ],
                "nextCursor": None,
            },
        )
    )
    prov = HimalayasJobsProvider(client=client)
    res = prov.search_jobs(JobSearchQuery(role="Software Engineer", location="Remote, India"))
    assert len(res) == 1
    assert res[0].source == "himalayas"
    assert res[0].salary_min == 100000.0
    assert res[0].currency == "USD"
    assert res[0].work_mode == "Remote"

    empty_prov = HimalayasJobsProvider(client=_mock_client(lambda r: httpx.Response(200, json={"jobs": []})))
    assert empty_prov.search_jobs(JobSearchQuery(role="Software Engineer", location="Remote")) == []

    bad_prov = HimalayasJobsProvider(client=_mock_client(lambda r: httpx.Response(200, text="bad")))
    with pytest.raises(ProviderHTTPError):
        bad_prov.search_jobs(JobSearchQuery(role="Software Engineer", location="Remote"))

    rl_prov = HimalayasJobsProvider(client=_mock_client(lambda r: httpx.Response(429)))
    with pytest.raises(ProviderRateLimitError):
        rl_prov.search_jobs(JobSearchQuery(role="Software Engineer", location="Remote"))

    to_prov = HimalayasJobsProvider(client=_mock_client(lambda r: (_ for _ in ()).throw(httpx.ReadTimeout("to", request=r))))
    with pytest.raises(ProviderTimeoutError):
        to_prov.search_jobs(JobSearchQuery(role="Software Engineer", location="Remote"))


def test_remotive_parsing_empty_and_errors() -> None:
    client = _mock_client(
        lambda req: httpx.Response(
            200,
            json={
                "jobs": [
                    {
                        "id": 99,
                        "title": "Backend Software Engineer",
                        "company_name": "RemoteTech",
                        "candidate_required_location": "Worldwide",
                        "salary": "$120k",
                        "publication_date": "2026-12-11T10:00:00",
                        "url": "https://remotive.com/jobs/99",
                        "tags": ["Python", "PostgreSQL"],
                        "description": "<p>Build APIs.</p>",
                    }
                ]
            },
        )
    )
    prov = RemotiveJobsProvider(client=client)
    res = prov.search_jobs(JobSearchQuery(role="Software Engineer", location="Remote"))
    assert len(res) == 1
    assert res[0].source == "remotive"
    assert res[0].salary_min is None  # free-text salary kept in raw_metadata, never fabricated
    assert res[0].raw_metadata["salary_text"] == "$120k"

    empty = RemotiveJobsProvider(client=_mock_client(lambda r: httpx.Response(200, json={"jobs": []})))
    assert empty.search_jobs(JobSearchQuery(role="Software Engineer", location="Remote")) == []


def test_greenhouse_lever_ashby_parsing_errors_and_missing_fields() -> None:
    gh = GreenhouseJobsProvider(
        board_tokens=("stripe",),
        client=_mock_client(
            lambda r: httpx.Response(
                200,
                json={
                    "jobs": [
                        {
                            "id": 1,
                            "title": "Software Engineer, Platform",
                            "company_name": "Stripe",
                            "location": {"name": "Bengaluru, India"},
                            "absolute_url": "https://stripe.com/jobs/1",
                            "first_published": "2026-12-01",
                            "content": "Build distributed systems.",
                        }
                    ]
                },
            )
        ),
    )
    gh_res = gh.search_jobs(JobSearchQuery(role="Software Engineer", location="Bengaluru, India"))
    assert len(gh_res) == 1
    assert gh_res[0].source == "greenhouse"
    assert gh_res[0].location == "Bengaluru, India"

    lv = LeverJobsProvider(
        companies=("palantir",),
        client=_mock_client(
            lambda r: httpx.Response(
                200,
                json=[
                    {
                        "id": "lv1",
                        "text": "Software Engineer",
                        "categories": {"location": "Austin, TX", "team": "Eng"},
                        "workplaceType": "hybrid",
                        "createdAt": 1797124318737,
                        "hostedUrl": "https://jobs.lever.co/palantir/lv1",
                        "descriptionPlain": "Build software.",
                    }
                ],
            )
        ),
    )
    lv_res = lv.search_jobs(JobSearchQuery(role="Software Engineer", location="Austin, TX"))
    assert len(lv_res) == 1
    assert lv_res[0].source == "lever"
    assert lv_res[0].work_mode == "Hybrid"

    ab = AshbyJobsProvider(
        board_names=("linear",),
        client=_mock_client(
            lambda r: httpx.Response(
                200,
                json={
                    "jobs": [
                        {
                            "id": "ab1",
                            "title": "Senior Software Engineer",
                            "location": "Austin, TX",
                            "isRemote": False,
                            "isListed": True,
                            "shouldDisplayCompensationOnJobPostings": True,
                            "compensation": {
                                "compensationTiers": [
                                    {"minValue": 160000, "maxValue": 210000, "currencyCode": "USD"}
                                ]
                            },
                            "jobUrl": "https://jobs.ashbyhq.com/linear/ab1",
                            "publishedAt": "2026-12-05",
                        }
                    ]
                },
            )
        ),
    )
    ab_res = ab.search_jobs(JobSearchQuery(role="Software Engineer", location="Austin, TX"))
    assert len(ab_res) == 1
    assert ab_res[0].source == "ashby"
    assert ab_res[0].salary_min == 160000.0
    assert ab_res[0].currency == "USD"

    ab_err = AshbyJobsProvider(board_names=("linear",), client=_mock_client(lambda r: httpx.Response(500)))
    with pytest.raises(ProviderHTTPError):
        ab_err.search_jobs(JobSearchQuery(role="Software Engineer", location="Austin, TX"))


def test_usajobs_auth_failure_missing_creds_and_parsing() -> None:
    unconf = USAJobsProvider(api_key="", user_agent="")
    assert unconf.is_configured() is False
    with pytest.raises(ProviderHTTPError):
        unconf.search_jobs(JobSearchQuery(role="Software Engineer", location="Austin, TX"))

    auth_fail = USAJobsProvider(
        api_key="bad",
        user_agent="test@example.com",
        client=_mock_client(lambda r: httpx.Response(401)),
    )
    with pytest.raises(ProviderHTTPError, match="401"):
        auth_fail.search_jobs(JobSearchQuery(role="Software Engineer", location="Austin, TX"))

    ok = USAJobsProvider(
        api_key="key",
        user_agent="test@example.com",
        client=_mock_client(
            lambda r: httpx.Response(
                200,
                json={
                    "SearchResult": {
                        "SearchResultItems": [
                            {
                                "MatchedObjectId": "us1",
                                "MatchedObjectDescriptor": {
                                    "PositionTitle": "Software Engineer",
                                    "OrganizationName": "USDS",
                                    "PositionLocationDisplay": "Austin, TX",
                                    "PositionURI": "https://www.usajobs.gov/job/1",
                                    "PublicationStartDate": "2026-12-01",
                                    "PositionRemuneration": [{"MinimumRange": "110000", "MaximumRange": "150000"}],
                                    "UserArea": {"Details": {"TeleworkEligible": False, "JobSummary": "Build services."}},
                                },
                            }
                        ]
                    }
                },
            )
        ),
    )
    res = ok.search_jobs(JobSearchQuery(role="Software Engineer", location="Austin, TX"))
    assert len(res) == 1
    assert res[0].source == "usajobs"
    assert res[0].salary_min == 110000.0
    assert res[0].currency == "USD"


def test_orchestrator_concurrency_dedup_geo_selection_and_relevance() -> None:
    gh = GreenhouseJobsProvider(
        board_tokens=("stripe",),
        client=_mock_client(
            lambda r: httpx.Response(
                200,
                json={
                    "jobs": [
                        {
                            "id": 1,
                            "title": "Software Engineer",
                            "company_name": "Stripe",
                            "location": {"name": "Bengaluru, India"},
                            "absolute_url": "https://stripe.com/jobs/1",
                        }
                    ]
                },
            )
        ),
    )
    lv_fail = LeverJobsProvider(
        companies=("palantir",),
        client=_mock_client(lambda r: httpx.Response(500)),
    )
    providers = {
        "greenhouse": gh,
        "lever": lv_fail,
        "usajobs": USAJobsProvider(api_key="k", user_agent="u@e.com", client=_mock_client(lambda r: httpx.Response(200, json={"SearchResult": {"SearchResultItems": []}}))),
        "himalayas": HimalayasJobsProvider(client=_mock_client(lambda r: httpx.Response(200, json={"jobs": []}))),
        "remotive": RemotiveJobsProvider(client=_mock_client(lambda r: httpx.Response(200, json={"jobs": []}))),
    }

    sel_in, skip_in = select_providers(location="Bengaluru, India", work_mode=None, available_providers=providers)
    assert "greenhouse" in sel_in and "lever" in sel_in
    assert "usajobs" in skip_in and "himalayas" in skip_in and "remotive" in skip_in

    plan = SearchPlan(
        original_role="Software Engineer",
        original_location="Bengaluru, India",
        selected_providers=["greenhouse", "lever"],
        target_posting_count=5,
    )
    outcome = execute_search_plan(plan, providers, max_expansion_rounds=0)
    assert len(outcome.postings) == 1
    assert outcome.postings[0].source == "greenhouse"
    assert outcome.provider_stats["lever"]["failures"] == 1
    ok_rel, _ = evaluate_posting_relevance(outcome.postings[0], "Software Engineer", "Bengaluru, India")
    assert ok_rel is True

    # Deduplication across providers on identical URL
    dup = deduplicate_postings([outcome.postings[0], outcome.postings[0].model_copy(update={"source": "adzuna"})])
    assert len(dup.unique_postings) == 1 and dup.duplicate_count == 1


def test_greenhouse_and_orchestrator_exclude_us_remote_from_bangalore() -> None:
    """US-Remote postings must never leak into Bangalore, India searches or be classified as other_country."""
    gh = GreenhouseJobsProvider(
        board_tokens=("stripe",),
        client=_mock_client(
            lambda r: httpx.Response(
                200,
                json={
                    "jobs": [
                        {
                            "id": 10,
                            "title": "Software Engineer, Revenue",
                            "company_name": "Stripe",
                            "location": {"name": "San Francisco, New York City, Seattle, Chicago, US-Remote"},
                            "absolute_url": "https://stripe.com/jobs/10",
                        },
                        {
                            "id": 11,
                            "title": "Software Engineer, Core",
                            "company_name": "Stripe",
                            "location": {"name": "Bangalore"},
                            "absolute_url": "https://stripe.com/jobs/11",
                        },
                    ]
                },
            )
        ),
    )
    res = gh.search_jobs(JobSearchQuery(role="Software Engineer", location="Bangalore, India"))
    assert len(res) == 1
    assert res[0].location == "Bangalore"

    us_remote_posting = res[0].model_copy(
        update={"location": "San Francisco, New York City, Seattle, Chicago, US-Remote"}
    )
    ok, reason = evaluate_posting_relevance(us_remote_posting, "Software Engineer", "Bangalore, India")
    assert ok is False and reason is not None and "outside India" in reason


@pytest.mark.integration
def test_expanded_public_providers_live_connectivity_integration() -> None:
    """Verify real public endpoints for Himalayas, Greenhouse, Lever, and Ashby without API keys."""
    hm = HimalayasJobsProvider()
    gh = GreenhouseJobsProvider(board_tokens=("stripe",))
    lv = LeverJobsProvider(companies=("palantir",))
    ab = AshbyJobsProvider(board_names=("linear",))

    hm_jobs = hm.search_jobs(JobSearchQuery(role="Engineer", location="Remote", limit=5))
    gh_jobs = gh.search_jobs(JobSearchQuery(role="Software Engineer", location="Bengaluru, India", limit=5))
    lv_jobs = lv.search_jobs(JobSearchQuery(role="Software Engineer", location="Remote", limit=5))
    ab_jobs = ab.search_jobs(JobSearchQuery(role="Engineer", location="Remote", limit=5))

    assert len(hm_jobs) >= 1
    assert len(gh_jobs) >= 1
    assert len(lv_jobs) >= 1
    assert len(ab_jobs) >= 1
    print(f"LIVE_COUNTS: himalayas={len(hm_jobs)} greenhouse={len(gh_jobs)} lever={len(lv_jobs)} ashby={len(ab_jobs)}")
