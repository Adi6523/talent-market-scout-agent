"""Unit tests for Phase 9 search expansion quality, geography, and count reconciliation."""

from __future__ import annotations

import json

from app.schemas.search_plan import SearchPlan
from app.services.arbeitnow_provider import (
    ArbeitnowJobsProvider,
    is_arbeitnow_location_eligible,
)
from app.services.jobs_provider import JobPosting, JobSearchQuery, JobsProvider
from app.services.orchestrator import (
    execute_search_plan,
    get_meaningful_role_variants,
    select_providers,
)
from app.services.youth4work_provider import Youth4workJobsProvider
from scripts.run_samples import _format_postings_audit


def test_data_analyst_does_not_broaden_to_generic_data() -> None:
    variants = get_meaningful_role_variants("Data Analyst", ["Data", "Business Data Analyst"])
    assert "Data" not in variants
    assert "data" not in [v.lower() for v in variants]
    assert "Business Data Analyst" in variants


def test_software_engineer_does_not_broaden_to_generic_software() -> None:
    variants = get_meaningful_role_variants("Software Engineer", ["Software", "Backend Engineer"])
    assert "Software" not in variants
    assert "software" not in [v.lower() for v in variants]
    assert "Backend Engineer" in variants


def test_youth4work_remote_search_uses_work_from_home_filter() -> None:
    provider = Youth4workJobsProvider()
    payload = provider._build_payload(JobSearchQuery(role="Data Analyst", location="Remote"), page=1)
    assert payload["type"] == "work-from-home"
    assert "city" not in payload

    city_payload = provider._build_payload(
        JobSearchQuery(role="Data Analyst", location="Bangalore, India"), page=1
    )
    assert city_payload["city"] == "Bangalore"


def test_provider_selection_respects_geography_and_skips_youth4work_for_us() -> None:
    dummy = {"youth4work": Youth4workJobsProvider(), "arbeitnow": ArbeitnowJobsProvider()}

    selected_us, skipped_us = select_providers(
        location="Austin, TX",
        work_mode=None,
        available_providers=dummy,
    )
    assert "youth4work" not in selected_us
    assert "youth4work" in skipped_us

    selected_in, skipped_in = select_providers(
        location="Bangalore, India",
        work_mode=None,
        available_providers=dummy,
    )
    assert selected_in == ["youth4work"]
    assert "arbeitnow" in skipped_in


def test_arbeitnow_remote_postings_not_automatically_us_eligible() -> None:
    assert is_arbeitnow_location_eligible("Berlin, Germany", True, "Austin, TX") is False
    assert is_arbeitnow_location_eligible("Worldwide", True, "Austin, TX") is True
    assert is_arbeitnow_location_eligible("United States (Remote)", True, "Austin, TX") is True
    assert is_arbeitnow_location_eligible("Berlin", True, "Bangalore, India") is False


def test_empty_results_handled_honestly_with_zero_counts() -> None:
    class _EmptyProvider(JobsProvider):
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            return []

    plan = SearchPlan(
        original_role="Software Engineer",
        original_location="Austin, TX",
        title_variations=["Software Engineer"],
        location_variations=["Austin, TX"],
        target_posting_count=10,
        selected_providers=["arbeitnow", "youth4work"],
    )
    outcome = execute_search_plan(
        plan,
        {"youth4work": _EmptyProvider(), "arbeitnow": _EmptyProvider()},
    )
    assert outcome.postings == []
    assert outcome.total_raw_postings_fetched == 0
    assert any("No geographically relevant postings" in d for d in outcome.broadening_disclosures)


def test_count_reconciliation_and_truncation_are_mathematically_exact() -> None:
    class _ManyProvider(JobsProvider):
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            return [
                JobPosting(
                    title=f"Data Analyst {i}",
                    company="Genpact",
                    location="Bangalore",
                    url=f"https://example.com/job/{i}",
                    source="youth4work",
                )
                for i in range(12)
            ] + [
                JobPosting(
                    title="Data Analyst 0",
                    company="Genpact",
                    location="Bangalore",
                    url="https://example.com/job/0",
                    source="youth4work",
                )
            ]

    plan = SearchPlan(
        original_role="Data Analyst",
        original_location="Bangalore, India",
        title_variations=["Data Analyst"],
        location_variations=["Bangalore, India"],
        target_posting_count=5,
        selected_providers=["youth4work"],
    )
    outcome = execute_search_plan(plan, {"youth4work": _ManyProvider()})

    assert outcome.total_raw_postings_fetched == 13
    assert outcome.duplicate_count == 1
    assert outcome.unique_postings_after_deduplication == 12
    assert outcome.truncated_postings_count == 7
    assert len(outcome.postings) == 5
    assert (
        outcome.total_raw_postings_fetched
        - outcome.irrelevant_postings_excluded
        - outcome.duplicate_count
        == outcome.unique_postings_after_deduplication
    )
    assert (
        outcome.unique_postings_after_deduplication - outcome.truncated_postings_count
        == len(outcome.postings)
    )


def test_postings_audit_formatter_produces_valid_json_records() -> None:
    records = _format_postings_audit(
        [
            {
                "title": "Data Analyst",
                "company": "Target",
                "location": "Bangalore",
                "work_mode": "full-time",
                "source": "youth4work",
                "url": "https://example.com/1",
                "posted_at": "2026-11-09",
                "skills": ["SQL", "Python"],
            }
        ]
    )
    dumped = json.dumps(records)
    parsed = json.loads(dumped)
    assert parsed[0]["provider"] == "youth4work"
    assert parsed[0]["country"] == "India"
    assert parsed[0]["skills"] == ["SQL", "Python"]


def test_carrot_hr_payroll_posting_rejected_for_data_analyst() -> None:
    """1: Carrot-style HR/payroll posting mentioning generic data/analyst words is rejected."""
    from app.services.jobicy_provider import JobicyJobsProvider
    from app.services.orchestrator import is_role_relevant

    carrot_posting = JobPosting(
        title="International Payroll & HRIS Specialist",
        company="Carrot",
        location="Anywhere",
        description=(
            "Manage ADP Workforce Now, Deel, International Payroll, HRIS Implementation, "
            "and People Operations. Collaborate with payroll analyst teams on employee data."
        ),
        skills=["ADP Workforce Now", "Deel", "International Payroll", "HRIS Implementation"],
        salary_min=96000.0,
        salary_max=120000.0,
        currency="USD",
        work_mode="Remote",
        url="https://jobicy.com/jobs/carrot-1",
        source="jobicy",
    )
    assert is_role_relevant(carrot_posting, "Data Analyst") is False

    provider = JobicyJobsProvider()
    assert (
        provider._matches_role(
            {
                "jobTitle": "International Payroll & HRIS Specialist",
                "jobDescription": "Collaborate with analyst on employee data and Deel payroll.",
            },
            "Data Analyst",
        )
        is False
    )


def test_genuine_data_analyst_and_business_data_analyst_retained() -> None:
    """2 & 3: Genuine Data Analyst, Business Data Analyst, and Junior Data Analyst are retained."""
    from app.services.orchestrator import is_role_relevant

    for title in ("Data Analyst", "Business Data Analyst", "Junior Data Analyst", "Senior BI Analyst"):
        posting = JobPosting(
            title=title,
            company="AnalyticsCo",
            location="Pune, India",
            description="Build SQL queries, Python pipelines, and Tableau dashboards.",
            skills=["SQL", "Python", "Tableau"],
            url=f"https://example.com/{title.lower().replace(' ', '-')}",
            source="youth4work",
        )
        assert is_role_relevant(posting, "Data Analyst") is True


def test_worldwide_remote_classified_separately_from_pune_local() -> None:
    """4: Worldwide remote posting is classified separately from Pune local jobs."""
    from app.services.analytics import classify_posting_geography

    local_pune = JobPosting(
        title="Data Analyst",
        company="PuneCo",
        location="Pune, India",
        work_mode="Onsite",
        url="https://example.com/pune",
        source="youth4work",
    )
    worldwide_remote = JobPosting(
        title="Data Analyst",
        company="GlobalCo",
        location="Anywhere",
        work_mode="Remote",
        url="https://example.com/global",
        source="jobicy",
    )

    assert classify_posting_geography(local_pune, "Pune, India") == "local_city"
    assert classify_posting_geography(worldwide_remote, "Pune, India") == "worldwide_remote"


def test_india_remote_separated_and_foreign_country_excluded() -> None:
    """5 & 6: India-remote is separated as country_remote, and foreign-restricted postings are excluded."""
    from app.services.analytics import analyze_demand, classify_posting_geography
    from app.services.orchestrator import evaluate_posting_relevance

    india_remote = JobPosting(
        title="Data Analyst",
        company="RemoteIndiaCo",
        location="Remote, India",
        work_mode="Remote",
        url="https://example.com/in-rem",
        source="jobicy",
    )
    us_only = JobPosting(
        title="Data Analyst",
        company="USCo",
        location="United States",
        work_mode="Remote",
        url="https://example.com/us-only",
        source="jobicy",
    )

    ok_in, reason_in = evaluate_posting_relevance(india_remote, "Data Analyst", "Pune, India")
    ok_us, reason_us = evaluate_posting_relevance(us_only, "Data Analyst", "Pune, India")

    assert ok_in is True and reason_in is None
    assert ok_us is False and reason_us is not None and "outside India" in reason_us
    assert classify_posting_geography(india_remote, "Pune, India") == "country_remote"

    demand = analyze_demand([india_remote], target_location="Pune, India")
    assert demand.geographic_breakdown.get("country_remote") == 1
    assert demand.geographic_breakdown.get("local_city", 0) == 0


def test_provider_diagnostics_distinguish_remote_fallback_from_fully_skipped() -> None:
    """Providers skipped for local search but executed in Round 2 remote fallback must not be listed as skipped."""
    from app.services.jobs_provider import JobsProviderError
    from app.services.market_brief import build_run_notes, render_market_brief_markdown
    from app.services.analytics import analyze_market
    from app.schemas.market_brief import MarketBrief, BriefRecommendations, KeyInsight

    class _LocalOkProvider(JobsProvider):
        name = "jooble"
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            return [
                JobPosting(
                    title="Data Analyst",
                    company="LocalCo",
                    location="Austin, TX",
                    work_mode="Onsite",
                    url="https://example.com/local",
                    source="jooble",
                )
            ]

    class _RemoteFallbackProvider(JobsProvider):
        name = "jobicy"
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            return [
                JobPosting(
                    title="Data Analyst",
                    company="RemoteUSCo",
                    location="Remote, USA",
                    work_mode="Remote",
                    url="https://example.com/rem",
                    source="jobicy",
                )
            ]

    class _FailingProvider(JobsProvider):
        name = "adzuna"
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            raise JobsProviderError("HTTP 503")

    class _SkippedProvider(JobsProvider):
        name = "youth4work"
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            return []

    plan = SearchPlan(
        original_role="Data Analyst",
        original_location="Austin, TX",
        selected_providers=["jooble", "adzuna", "jobicy", "youth4work"],
        target_posting_count=10,
    )
    providers = {
        "jooble": _LocalOkProvider(),
        "adzuna": _FailingProvider(),
        "jobicy": _RemoteFallbackProvider(),
        "youth4work": _SkippedProvider(),
    }
    outcome = execute_search_plan(plan, providers, max_expansion_rounds=2)

    assert "jobicy" not in outcome.providers_skipped_and_reasons
    assert "jobicy" in outcome.providers_remote_fallback
    assert "youth4work" in outcome.providers_skipped_and_reasons
    assert outcome.provider_execution_status["jooble"] == "executed"
    assert outcome.provider_execution_status["jobicy"] == "remote_fallback_only"
    assert outcome.provider_execution_status["adzuna"] == "failed"
    assert outcome.provider_execution_status["youth4work"] == "skipped"

    analytics = analyze_market(outcome.postings, target_location="Austin, TX")
    run_notes = build_run_notes(
        original_request="Data Analyst in Austin, TX",
        analytics=analytics,
        clarifying_questions=[],
        clarification_answers={},
        broadening_disclosures=outcome.broadening_disclosures,
        errors=outcome.provider_errors,
        search_metrics={
            "total_raw_postings_fetched": outcome.total_raw_postings_fetched,
            "irrelevant_postings_excluded": outcome.irrelevant_postings_excluded,
            "duplicates_removed": outcome.duplicate_count,
            "postings_retained_for_analysis": len(outcome.postings),
            "providers_skipped_and_reasons": outcome.providers_skipped_and_reasons,
            "providers_remote_fallback": outcome.providers_remote_fallback,
            "provider_execution_status": outcome.provider_execution_status,
            "provider_stats": outcome.provider_stats,
        },
    )
    brief = MarketBrief(
        executive_summary="Two relevant postings were retrieved for Data Analyst in Pune, India. Sample size is limited.",
        key_insights=[
            KeyInsight(
                insight="Two relevant postings were retained across local and remote fallback sources.",
                confidence="Low",
                supporting_posting_count=2,
                metric_source="demand",
                metric_value=2,
                evidence="Verified 2 unique postings.",
            )
        ],
        recommendations=BriefRecommendations(
            suggested_job_title="Data Analyst",
            salary_band=None,
            top_skills=[],
        ),
        hiring_outlook="Competitive",
        outlook_basis="insufficient_evidence",
        hiring_outlook_reason="Limited sample size of 2 postings.",
        run_notes=run_notes,
    )
    md = render_market_brief_markdown(brief)
    assert "status=remote_fallback_only" in md
    assert "status=executed" in md
    assert "status=failed" in md
    assert "**Remote Fallback Providers (Skipped for Local Search)**:" in md
    assert "**Skipped Providers**:\n  - youth4work:" in md


def test_software_engineer_and_developer_relevance_matrix() -> None:
    """Correction 1: Software Engineer and Software Developer accept SWE stack roles and reject non-SWE roles."""
    from app.services.orchestrator import is_role_relevant

    accepted_titles = [
        "Software Engineer",
        "Senior Software Engineer",
        "Software Developer",
        "Software Development Engineer",
        "Backend Engineer",
        "Backend Developer",
        "Frontend Developer",
        "Full Stack Developer",
        "Python Developer",
        "Java Developer",
        "Node.js Developer",
        "React Developer",
    ]
    rejected_titles = [
        "DevOps Engineer",
        "Data Engineer",
        "Engineering Manager",
        "Software Support Specialist",
        "Software Sales Representative",
        "Software QA Analyst",
        "Software Tester",
    ]

    for target_role in ("Software Engineer", "Software Developer"):
        for title in accepted_titles:
            posting = JobPosting(title=title, location="Bangalore, India", source="youth4work")
            assert is_role_relevant(posting, target_role) is True, f"{title} should match {target_role}"
        for title in rejected_titles:
            posting = JobPosting(title=title, location="Bangalore, India", source="youth4work")
            assert is_role_relevant(posting, target_role) is False, f"{title} should NOT match {target_role}"


def test_data_analyst_rejects_people_systems_even_with_analytics_skills_and_retains_valid_titles() -> None:
    """Correction 2: Data Analyst rejects People Systems/Payroll/FinOps roles even with SQL/Python/Tableau/Power BI."""
    from app.services.orchestrator import is_role_relevant

    accepted_titles = [
        "Data Analyst",
        "Senior Data Analyst",
        "Business Data Analyst",
        "BI Analyst",
        "Business Intelligence Analyst",
    ]
    for title in accepted_titles:
        posting = JobPosting(title=title, location="Pune, India", source="youth4work")
        assert is_role_relevant(posting, "Data Analyst") is True

    rejected_titles = [
        "FinOps Data Engineer",
        "People Systems Analyst",
        "People Systems & Payroll Analyst",
        "Payroll Analyst",
    ]
    analytics_desc = "Build dashboards and pipelines using SQL, Python, Tableau, and Power BI."
    for title in rejected_titles:
        posting = JobPosting(
            title=title,
            location="Pune, India",
            description=analytics_desc,
            skills=["SQL", "Python", "Tableau", "Power BI"],
            source="jobicy",
        )
        assert is_role_relevant(posting, "Data Analyst") is False, f"{title} should be rejected for Data Analyst"
