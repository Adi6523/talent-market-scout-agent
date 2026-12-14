"""Mocked tests for Adzuna, Jooble, Jobicy, multi-provider orchestration, and report quality."""

from __future__ import annotations

import json

import httpx
import pytest

from app.schemas.analytics import BatchSkillsExtraction, PostingSkillsExtraction
from app.schemas.market_brief import (
    BriefRecommendations,
    GeminiBriefDraft,
    KeyInsight,
)
from app.schemas.search_plan import SearchPlan
from app.services.adzuna_provider import AdzunaJobsProvider, resolve_adzuna_country
from app.services.analytics import (
    analyze_compensation,
    analyze_market,
    analyze_skills,
    classify_posting_geography,
)
from app.services.jobicy_provider import JobicyJobsProvider, is_jobicy_location_eligible
from app.services.jobs_provider import (
    JobPosting,
    JobSearchQuery,
    JobsProvider,
    ProviderHTTPError,
)
from app.services.jooble_provider import JoobleJobsProvider
from app.services.market_brief import generate_market_brief
from app.services.orchestrator import (
    build_configured_providers,
    execute_search_plan,
    select_providers,
)
from app.utils.config import Settings
from tests.conftest import FakeStructuredChatModel


def _mock_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


# ---------------------------------------------------------------------------
# Adzuna Tests
# ---------------------------------------------------------------------------


def test_adzuna_normalizes_india_pagination_and_predicted_salary() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        if request.url.path.endswith("/search/1"):
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "adz-1",
                            "title": "Data Analyst",
                            "company": {"display_name": "FinTech India"},
                            "location": {"display_name": "Bangalore, Karnataka"},
                            "description": "SQL and Python required.",
                            "salary_min": 900000,
                            "salary_max": 1200000,
                            "salary_is_predicted": 1,
                            "created": "2026-12-01T10:00:00Z",
                            "redirect_url": "https://adzuna.example/1",
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "id": "adz-2",
                        "title": "Senior Data Analyst",
                        "company": {"display_name": "RetailCo"},
                        "location": {"display_name": "Bangalore"},
                        "description": "Tableau and SQL.",
                        "salary_min": 1400000,
                        "salary_max": 1600000,
                        "salary_is_predicted": 0,
                        "created": "2026-12-02T10:00:00Z",
                        "redirect_url": "https://adzuna.example/2",
                    }
                ]
            },
        )

    assert resolve_adzuna_country("Bangalore, India") == "in"
    provider = AdzunaJobsProvider(
        app_id="test_id",
        app_key="test_key",
        client=_mock_client(handler),
    )
    postings = provider.search_jobs(
        JobSearchQuery(role="Data Analyst", location="Bangalore, India", limit=2)
    )

    assert len(postings) == 2
    assert postings[0].currency == "INR"
    assert postings[0].raw_metadata["salary_is_predicted"] is True
    assert postings[1].raw_metadata["salary_is_predicted"] is False

    comp = analyze_compensation(postings)
    assert comp.predicted_count == 1
    assert comp.disclosed_count == 1


def test_adzuna_missing_credentials_and_missing_fields() -> None:
    unconfigured = AdzunaJobsProvider(app_id="", app_key="")
    assert unconfigured.is_configured() is False
    with pytest.raises(ProviderHTTPError):
        unconfigured.search_jobs(JobSearchQuery(role="Data Analyst", location="Bangalore"))

    client = _mock_client(
        lambda req: httpx.Response(
            200,
            json={"results": [{"id": "adz-3", "title": "Analyst", "redirect_url": "https://adzuna.example/3"}]},
        )
    )
    provider = AdzunaJobsProvider(app_id="id", app_key="key", client=client)
    items = provider.search_jobs(JobSearchQuery(role="Analyst", location="London", limit=1))
    assert len(items) == 1
    assert items[0].company is None
    assert items[0].salary_min is None
    assert items[0].currency is None


# ---------------------------------------------------------------------------
# Jooble Tests
# ---------------------------------------------------------------------------


def test_jooble_india_post_pagination_and_free_text_salary() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.host == "in.jooble.org"
        body = json.loads(request.content.decode("utf-8"))
        if body["page"] == 1:
            return httpx.Response(
                200,
                json={
                    "jobs": [
                        {
                            "id": "jbl-1",
                            "title": "Data Analyst",
                            "company": "Analytics India",
                            "location": "Bangalore",
                            "salary": "₹8,00,000 - ₹12,00,000 a year",
                            "snippet": "Looking for SQL and Power BI.",
                            "updated": "2026-12-05T08:00:00Z",
                            "link": "https://in.jooble.org/desc/1",
                        }
                    ]
                },
            )
        return httpx.Response(200, json={"jobs": []})

    provider = JoobleJobsProvider(
        api_key="secret-test-key",
        host="in.jooble.org",
        client=_mock_client(handler),
    )
    postings = provider.search_jobs(
        JobSearchQuery(role="Data Analyst", location="Bangalore, India", limit=5)
    )

    assert len(postings) == 1
    job = postings[0]
    assert job.source == "jooble"
    assert job.salary_min is None
    assert job.salary_max is None
    assert job.currency is None
    assert job.raw_metadata["salary_raw"] == "₹8,00,000 - ₹12,00,000 a year"


def test_jooble_missing_credentials_raises() -> None:
    provider = JoobleJobsProvider(api_key="")
    assert provider.is_configured() is False
    with pytest.raises(ProviderHTTPError):
        provider.search_jobs(JobSearchQuery(role="Data Analyst", location="Bangalore"))


# ---------------------------------------------------------------------------
# Jobicy Tests
# ---------------------------------------------------------------------------


def test_jobicy_cursor_pagination_location_filtering_and_salary() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/api/jobs"
        cursor = request.url.params.get("cursor")
        if not cursor:
            return httpx.Response(
                200,
                json={
                    "jobs": [
                        {
                            "id": 101,
                            "jobTitle": "Remote Data Analyst",
                            "companyName": "GlobalRemote",
                            "jobGeo": "Europe Only",
                            "jobDescription": "Python and SQL.",
                            "jobLevel": "Senior",
                            "pubDate": "2026-12-01",
                            "url": "https://jobicy.com/jobs/101",
                        },
                        {
                            "id": 102,
                            "jobTitle": "Remote Data Analyst",
                            "companyName": "WorldwideCo",
                            "jobGeo": "Worldwide",
                            "jobDescription": "Python, SQL, Tableau.",
                            "jobLevel": "Mid",
                            "annualSalaryMin": 70000,
                            "annualSalaryMax": 95000,
                            "salaryCurrency": "USD",
                            "pubDate": "2026-12-02",
                            "url": "https://jobicy.com/jobs/102",
                        },
                    ],
                    "nextCursor": "cur_2",
                },
            )
        return httpx.Response(200, json={"jobs": []})

    assert is_jobicy_location_eligible("Europe Only", "Austin, TX") is False
    assert is_jobicy_location_eligible("Worldwide", "Bangalore, India") is True

    provider = JobicyJobsProvider(client=_mock_client(handler))
    postings = provider.search_jobs(
        JobSearchQuery(role="Data Analyst", location="Austin, TX", limit=5)
    )

    assert len(postings) == 1
    assert postings[0].company == "WorldwideCo"
    assert postings[0].work_mode == "Remote"
    assert postings[0].salary_min == 70000.0
    assert postings[0].currency == "USD"
    assert postings[0].experience == "Mid"


# ---------------------------------------------------------------------------
# Configuration, Orchestration, Deduplication & Report Quality
# ---------------------------------------------------------------------------


def test_build_configured_providers_skips_unconfigured_gracefully() -> None:
    settings = Settings(
        google_api_key="dummy",
        adzuna_app_id="",
        adzuna_app_key="",
        jooble_api_key="",
    )
    providers, skipped = build_configured_providers(settings)
    assert "adzuna" not in providers
    assert "jooble" not in providers
    assert "adzuna" in skipped
    assert "jooble" in skipped
    assert {"youth4work", "arbeitnow", "jobicy"}.issubset(providers.keys())

    # Geography selection for India uses Adzuna, Jooble, Youth4work when configured
    all_mock = {
        k: JobicyJobsProvider()
        for k in ("adzuna", "jooble", "youth4work", "arbeitnow", "jobicy")
    }
    selected_in, skipped_in = select_providers(
        location="Bangalore, India",
        work_mode=None,
        available_providers=all_mock,
    )
    assert selected_in == ["adzuna", "jooble", "youth4work"]
    assert "jobicy" in skipped_in


def test_orchestrator_deduplicates_across_providers_and_isolates_failures() -> None:
    class _AdzunaMock(JobsProvider):
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            return [
                JobPosting(
                    title="Data Analyst",
                    company="SharedCorp",
                    location="Bangalore",
                    url="https://shared.example/job/1?utm_source=adzuna",
                    source="adzuna",
                )
            ]

    class _JoobleFailingMock(JobsProvider):
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            raise ProviderHTTPError("Jooble 500")

    class _Youth4workMock(JobsProvider):
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            return [
                JobPosting(
                    title="Data Analyst",
                    company="SharedCorp",
                    location="Bangalore",
                    url="https://shared.example/job/1",
                    source="youth4work",
                ),
                JobPosting(
                    title="BI Analyst",
                    company="OtherCorp",
                    location="Bangalore",
                    url="https://y4w.example/job/2",
                    source="youth4work",
                ),
            ]

    plan = SearchPlan(
        original_role="Data Analyst",
        original_location="Bangalore, India",
        title_variations=["Data Analyst", "BI Analyst"],
        location_variations=["Bangalore, India"],
        target_posting_count=10,
        selected_providers=["adzuna", "jooble", "youth4work"],
    )
    outcome = execute_search_plan(
        plan,
        {
            "adzuna": _AdzunaMock(),
            "jooble": _JoobleFailingMock(),
            "youth4work": _Youth4workMock(),
        },
        max_expansion_rounds=0,
    )

    assert len(outcome.postings) == 2
    assert outcome.duplicate_count == 1
    assert len(outcome.provider_errors) == 1
    assert outcome.provider_stats["adzuna"]["unique_results"] == 1
    assert outcome.provider_stats["jooble"]["failures"] == 1
    assert outcome.provider_stats["youth4work"]["unique_results"] == 1


def test_skill_provenance_and_source_wise_counts_in_brief() -> None:
    postings = [
        JobPosting(
            title="Data Analyst",
            company="CorpA",
            location="Bangalore",
            skills=["SQL"],
            description="Requires Python and Stakeholder Alignment.",
            url="https://example.com/1",
            source="adzuna",
        ),
        JobPosting(
            title="BI Analyst",
            company="CorpB",
            location="Bangalore",
            skills=["Tableau"],
            description=None,
            url="https://example.com/2",
            source="youth4work",
        ),
    ]
    llm_skills = FakeStructuredChatModel(
        responses={
            BatchSkillsExtraction: BatchSkillsExtraction(
                results=[
                    PostingSkillsExtraction(posting_index=0, skills=["Stakeholder Alignment"])
                ]
            )
        }
    )
    analytics = analyze_market(postings, llm=llm_skills)
    assert analytics.skills.postings_with_description == 1
    assert analytics.skills.missing_description_count == 1
    assert analytics.skills.skill_provenance == {
        "postings_from_structured_tags": 2,
        "postings_from_description_rules": 1,
        "postings_from_llm_extraction": 1,
    }

    brief_draft = GeminiBriefDraft(
        executive_summary=(
            "Observed sample demand includes 2 unique postings across 2 providers. "
            "SQL, Python, and Tableau appear in the sample while salary data is unavailable."
        ),
        key_insights=[
            KeyInsight(
                insight="SQL appears in the sample.",
                confidence="Medium",
                supporting_posting_count=1,
                evidence="1 posting lists SQL.",
                metric_source="skills",
                metric_value=1.0,
            )
        ],
        recommendations=BriefRecommendations(
            suggested_job_title="Data Analyst",
            salary_band=None,
            top_skills=["Python", "SQL"],
        ),
        hiring_outlook="Competitive",
        hiring_outlook_reason="Directional sample of 2 postings with limited sample size.",
    )
    brief, _, md_str, errors = generate_market_brief(
        original_request="Data Analyst, Bangalore",
        search_plan={},
        analytics=analytics,
        llm=FakeStructuredChatModel(responses={GeminiBriefDraft: brief_draft}),
    )
    assert errors == []
    assert brief is not None
    assert brief.run_notes.source_posting_counts == {"adzuna": 1, "youth4work": 1}
    assert "Source-wise Posting Counts" in md_str
    assert "adzuna: 1" in md_str
    assert "youth4work: 1" in md_str


# ---------------------------------------------------------------------------
# Fix 1 & Fix 2 Regression Tests
# ---------------------------------------------------------------------------


def test_compensation_only_disclosed_vs_only_predicted_vs_mixed() -> None:
    """Predicted salaries are never mixed into employer-disclosed stats or disclosure %."""
    # 1. Only disclosed salaries
    only_disclosed = [
        JobPosting(
            title="D1",
            salary_min=100000.0,
            salary_max=100000.0,
            currency="USD",
            source="adzuna",
            raw_metadata={"salary_is_predicted": False},
        ),
        JobPosting(
            title="D2",
            salary_min=140000.0,
            salary_max=140000.0,
            currency="USD",
            source="adzuna",
            raw_metadata={"salary_is_predicted": False},
        ),
    ]
    res_d = analyze_compensation(only_disclosed)
    assert res_d.status == "available"
    assert res_d.disclosed_count == 2
    assert res_d.predicted_count == 0
    assert res_d.salary_disclosure_percentage == 100.0
    assert res_d.median_salary == 120000.0

    # 2. Only predicted salaries -> disclosed status must be unavailable
    only_predicted = [
        JobPosting(
            title="P1",
            salary_min=900000.0,
            salary_max=1100000.0,
            currency="INR",
            source="adzuna",
            raw_metadata={"salary_is_predicted": True},
        ),
        JobPosting(
            title="P2",
            salary_min=1200000.0,
            salary_max=1400000.0,
            currency="INR",
            source="adzuna",
            raw_metadata={"salary_is_predicted": True},
        ),
    ]
    res_p = analyze_compensation(only_predicted)
    assert res_p.status == "unavailable"
    assert "predicted" in (res_p.unavailable_reason or "").lower()
    assert res_p.disclosed_count == 0
    assert res_p.salary_disclosure_percentage == 0.0
    assert res_p.minimum_salary is None
    assert res_p.median_salary is None
    assert res_p.predicted_count == 2
    assert res_p.predicted_currency == "INR"
    assert res_p.predicted_minimum_salary == 900000.0
    assert res_p.predicted_maximum_salary == 1400000.0
    assert res_p.predicted_median_salary == 1150000.0

    # 3. Mixed disclosed and predicted -> disclosed stats & % ignore predicted
    mixed = [
        JobPosting(
            title="D1",
            salary_min=800000.0,
            salary_max=800000.0,
            currency="INR",
            source="adzuna",
            raw_metadata={"salary_is_predicted": False},
        ),
        JobPosting(
            title="P1",
            salary_min=5000000.0,
            salary_max=5000000.0,
            currency="INR",
            source="adzuna",
            raw_metadata={"salary_is_predicted": True},
        ),
    ]
    res_m = analyze_compensation(mixed)
    assert res_m.status == "available"
    assert res_m.disclosed_count == 1
    assert res_m.predicted_count == 1
    assert res_m.salary_disclosure_percentage == 50.0
    assert res_m.median_salary == 800000.0
    assert res_m.maximum_salary == 800000.0
    assert res_m.predicted_median_salary == 5000000.0


def test_provider_stats_retained_results_reconciles_with_truncation_and_run_notes() -> None:
    """provider_stats tracks unique_results (pre-truncation) and retained_results (post-truncation)."""

    class _ProviderA(JobsProvider):
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            return [
                JobPosting(
                    title=f"Data Analyst {i}",
                    company="CorpA",
                    location="Bangalore",
                    url=f"https://a.example/{i}",
                    source="adzuna",
                )
                for i in range(4)
            ]

    class _ProviderB(JobsProvider):
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            return [
                JobPosting(
                    title=f"BI Analyst {i}",
                    company="CorpB",
                    location="Bangalore",
                    url=f"https://b.example/{i}",
                    source="youth4work",
                )
                for i in range(4)
            ]

    plan = SearchPlan(
        original_role="Data Analyst",
        original_location="Bangalore, India",
        title_variations=["Data Analyst"],
        location_variations=["Bangalore, India"],
        target_posting_count=5,
        selected_providers=["adzuna", "youth4work"],
    )
    outcome = execute_search_plan(
        plan,
        {"adzuna": _ProviderA(), "youth4work": _ProviderB()},
        max_expansion_rounds=0,
    )

    assert outcome.unique_postings_after_deduplication == 8
    assert outcome.truncated_postings_count == 3
    assert len(outcome.postings) == 5

    assert outcome.provider_stats["adzuna"]["unique_results"] == 4
    assert outcome.provider_stats["adzuna"]["retained_results"] == 4
    assert outcome.provider_stats["youth4work"]["unique_results"] == 4
    assert outcome.provider_stats["youth4work"]["retained_results"] == 1

    analytics = analyze_market(outcome.postings)
    assert analytics.demand.provider_counts == {"adzuna": 4, "youth4work": 1}
    assert sum(s["retained_results"] for s in outcome.provider_stats.values()) == len(outcome.postings)


def test_geographic_classification_separates_local_country_and_remote_segments() -> None:
    """Local city, other country, country-remote, and worldwide-remote are classified separately."""
    local_p = JobPosting(
        title="Data Analyst",
        company="LocalCo",
        location="Bangalore",
        work_mode="full-time",
        salary_min=1000000.0,
        salary_max=1200000.0,
        currency="INR",
        url="https://example.com/1",
        source="youth4work",
    )
    other_in_p = JobPosting(
        title="Data Analyst",
        company="PuneCo",
        location="Pune",
        work_mode="full-time",
        url="https://example.com/2",
        source="youth4work",
    )
    country_remote_p = JobPosting(
        title="Data Analyst",
        company="RemoteInCo",
        location="India",
        work_mode="Remote",
        url="https://example.com/3",
        source="jobicy",
    )
    worldwide_remote_p = JobPosting(
        title="Data Analyst",
        company="GlobalCo",
        location="Worldwide",
        work_mode="Remote",
        salary_min=80000.0,
        salary_max=100000.0,
        currency="USD",
        url="https://example.com/4",
        source="jobicy",
    )

    target = "Bangalore, India"
    assert classify_posting_geography(local_p, target) == "local_city"
    assert classify_posting_geography(other_in_p, target) == "other_same_country"
    assert classify_posting_geography(country_remote_p, target) == "country_remote"
    assert classify_posting_geography(worldwide_remote_p, target) == "worldwide_remote"

    analytics = analyze_market(
        [local_p, other_in_p, country_remote_p, worldwide_remote_p],
        target_location=target,
    )
    assert analytics.demand.geographic_breakdown == {
        "local_city": 1,
        "other_same_country": 1,
        "country_remote": 1,
        "worldwide_remote": 1,
    }
    assert "local" in analytics.compensation.segmented_compensation
    assert "remote" in analytics.compensation.segmented_compensation
    assert analytics.compensation.segmented_compensation["local"]["currency"] == "INR"
    assert analytics.compensation.segmented_compensation["remote"]["currency"] == "USD"


def test_geographic_classification_all_ten_edge_cases_and_reconciliation() -> None:
    """Verify all 10 geographic classification edge cases and exact count reconciliation."""
    # 1. Bangalore-local job
    assert (
        classify_posting_geography(
            JobPosting(title="DA", location="Bangalore", work_mode="full-time", source="youth4work"),
            "Bangalore, India",
        )
        == "local_city"
    )
    # 2. Pune-local job
    assert (
        classify_posting_geography(
            JobPosting(title="Py", location="Pune", work_mode="full-time", source="youth4work"),
            "Pune, India",
        )
        == "local_city"
    )
    # 3. Other Indian city (Mumbai for Bangalore search)
    assert (
        classify_posting_geography(
            JobPosting(title="DA", location="Mumbai", work_mode="full-time", source="youth4work"),
            "Bangalore, India",
        )
        == "other_same_country"
    )
    # 3b. Pune for Bangalore search is also other_same_country (never other_country)
    assert (
        classify_posting_geography(
            JobPosting(title="DA", location="Pune, India", work_mode="full-time", source="adzuna"),
            "Bangalore, India",
        )
        == "other_same_country"
    )
    # 3c. Physical posting in another country (London, UK for Bangalore search) -> other_country
    assert (
        classify_posting_geography(
            JobPosting(title="DA", location="London, UK", work_mode="full-time", source="adzuna"),
            "Bangalore, India",
        )
        == "other_country"
    )
    # 3d. Unknown geography markers -> unknown
    for unk_loc in ("Unknown", "Unspecified", "N/A", ""):
        assert (
            classify_posting_geography(
                JobPosting(title="DA", location=unk_loc, work_mode="full-time", source="adzuna"),
                "Bangalore, India",
            )
            == "unknown"
        )
    # 4. India-eligible remote
    assert (
        classify_posting_geography(
            JobPosting(title="DA", location="India", work_mode="Remote", source="jobicy"),
            "Bangalore, India",
        )
        == "country_remote"
    )
    # 5. US-only remote for Bangalore search -> other_country
    assert (
        classify_posting_geography(
            JobPosting(title="DA", location="USA", work_mode="Remote", source="jobicy"),
            "Bangalore, India",
        )
        == "other_country"
    )
    # 6. Worldwide remote
    assert (
        classify_posting_geography(
            JobPosting(title="SE", location="Worldwide", work_mode="Remote", source="jobicy"),
            "Worldwide",
        )
        == "worldwide_remote"
    )
    # 7. APAC/EMEA remote with uncertain country eligibility -> unknown
    assert (
        classify_posting_geography(
            JobPosting(title="DA", location="APAC, EMEA", work_mode="Remote", source="jobicy"),
            "Bangalore, India",
        )
        == "unknown"
    )
    # 8. Unknown / empty location -> unknown
    assert (
        classify_posting_geography(
            JobPosting(title="DA", location=None, work_mode="Remote", source="jobicy"),
            "Bangalore, India",
        )
        == "unknown"
    )
    # 9. Worldwide search with country-restricted remote (USA) -> not worldwide_remote
    assert (
        classify_posting_geography(
            JobPosting(title="SE", location="USA", work_mode="Remote", source="jobicy"),
            "Worldwide",
        )
        == "other_country"
    )
    # 10. Texas state-level posting is same-country (USA), not Austin-local or other_country
    assert (
        classify_posting_geography(
            JobPosting(title="SE", location="Texas", work_mode="full-time", source="adzuna"),
            "Austin, TX",
        )
        == "other_same_country"
    )
    assert (
        classify_posting_geography(
            JobPosting(title="SE", location="Texas", work_mode="full-time", source="adzuna"),
            "Texas",
        )
        == "other_same_country"
    )


def test_gemini_429_quota_uses_deterministic_fallback_brief() -> None:
    """When Gemini raises 429 RESOURCE_EXHAUSTED, generate_market_brief builds a safe fallback."""

    class _QuotaLLM(FakeStructuredChatModel):
        def with_structured_output(self, schema, **kwargs):
            class _QuotaBoom:
                def invoke(self, messages, **kwargs):
                    raise RuntimeError("429 RESOURCE_EXHAUSTED: Quota exceeded")

            return _QuotaBoom()

    postings = [
        JobPosting(
            title="ML Engineer",
            company="AI India",
            location="Bangalore",
            skills=["Python", "Machine Learning"],
            url="https://example.com/ml1",
            source="youth4work",
        )
    ]
    analytics = analyze_market(postings, target_location="Bangalore, India")
    brief, json_str, md_str, errors = generate_market_brief(
        original_request="Find Machine Learning Engineer jobs in India.",
        search_plan={"original_role": "Machine Learning Engineer", "original_location": "Bangalore, India"},
        analytics=analytics,
        llm=_QuotaLLM(responses={}),
    )

    assert brief is not None
    assert json_str is not None
    assert md_str is not None
    assert brief.recommendations.salary_band is None
    assert "deterministic fallback" in brief.hiring_outlook_reason.lower()
    assert any("429" in e for e in errors)
    assert sum(analytics.demand.geographic_breakdown.values()) == analytics.unique_postings
