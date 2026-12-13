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


# ---------------------------------------------------------------------------
# PHASE 3 REGRESSION TESTS: SENIORITY, GEOGRAPHY, EXPANSION & ZERO-RESULT
# ---------------------------------------------------------------------------


def test_junior_request_excludes_senior_staff_principal_and_manager() -> None:
    """1. Junior request must reject Senior, Staff, Principal, and Manager roles."""
    from app.services.orchestrator import evaluate_posting_relevance

    for bad_title in (
        "Senior Software Engineer",
        "Sr. Software Engineer",
        "Staff Software Engineer",
        "Principal Software Engineer",
        "Mid-Level Software Engineer",
        "Engineering Manager",
        "Software Engineer",
    ):
        posting = JobPosting(
            title=bad_title,
            location="Pune, India",
            work_mode="remote",
            source="youth4work",
        )
        ok, reason = evaluate_posting_relevance(
            posting,
            "Software Engineer",
            "Pune, India",
            target_seniority="Junior",
            target_work_mode="remote",
        )
        assert ok is False, f"{bad_title} should be rejected for Junior"
        assert reason is not None and (
            "Seniority mismatch" in reason or "Role mismatch" in reason
        )
        if bad_title == "Software Engineer":
            assert "unknown_seniority" in reason

    junior_posting = JobPosting(
        title="Junior Software Engineer",
        location="Pune, India",
        work_mode="remote",
        source="youth4work",
    )
    ok_jr, _ = evaluate_posting_relevance(
        junior_posting,
        "Software Engineer",
        "Pune, India",
        target_seniority="Junior",
        target_work_mode="remote",
    )
    assert ok_jr is True


def test_senior_request_excludes_junior_and_unknown_classified_honestly() -> None:
    """2. Senior request rejects Junior roles; untagged postings classify as 'unknown'."""
    from app.services.orchestrator import classify_posting_seniority, evaluate_posting_relevance

    untagged = JobPosting(title="Software Engineer", location="Pune, India", source="youth4work")
    assert classify_posting_seniority(untagged) == "unknown"

    for bad_title in (
        "Junior Software Engineer",
        "Mid-Level Software Engineer",
        "Software Engineer",
    ):
        bad_p = JobPosting(title=bad_title, location="Pune, India", source="youth4work")
        ok, reason = evaluate_posting_relevance(
            bad_p,
            "Software Engineer",
            "Pune, India",
            target_seniority="Senior",
        )
        assert ok is False, f"{bad_title} should be rejected for Senior"
        assert reason is not None and "Seniority mismatch" in reason
        if bad_title == "Software Engineer":
            assert "unknown_seniority" in reason

    senior_p = JobPosting(title="Senior Software Engineer", location="Pune, India", source="youth4work")
    ok_sr, _ = evaluate_posting_relevance(
        senior_p,
        "Software Engineer",
        "Pune, India",
        target_seniority="Senior",
    )
    assert ok_sr is True

    # Requests without a seniority constraint remain unrestricted across levels
    for any_title in ("Software Engineer", "Junior Software Engineer", "Senior Software Engineer"):
        any_p = JobPosting(title=any_title, location="Pune, India", source="youth4work")
        assert evaluate_posting_relevance(any_p, "Software Engineer", "Pune, India", target_seniority=None)[0] is True


def test_pune_work_mode_and_geographic_interaction_matrix() -> None:
    """Verify Remote, Onsite, and Hybrid interactions for Pune, India."""
    from app.services.orchestrator import evaluate_posting_relevance

    india_remote = JobPosting(title="Software Engineer", location="India (Remote)", work_mode="remote", source="jobicy")
    worldwide_remote = JobPosting(title="Software Engineer", location="Worldwide", work_mode="remote", source="jobicy")
    mumbai_onsite = JobPosting(title="Software Engineer", location="Mumbai, India", work_mode="onsite", source="youth4work")
    mumbai_untagged = JobPosting(title="Software Engineer", location="Mumbai, India", source="youth4work")
    pune_hybrid = JobPosting(title="Software Engineer", location="Pune, India", work_mode="hybrid", source="youth4work")
    pune_onsite = JobPosting(title="Software Engineer", location="Pune, India", work_mode="onsite", source="youth4work")

    # Pune + India + Remote: accepts India-remote & worldwide remote; rejects physical Mumbai jobs
    assert evaluate_posting_relevance(india_remote, "Software Engineer", "Pune, India", target_work_mode="remote")[0] is True
    assert evaluate_posting_relevance(worldwide_remote, "Software Engineer", "Pune, India", target_work_mode="remote")[0] is True
    assert evaluate_posting_relevance(mumbai_onsite, "Software Engineer", "Pune, India", target_work_mode="remote")[0] is False
    assert evaluate_posting_relevance(mumbai_untagged, "Software Engineer", "Pune, India", target_work_mode="remote")[0] is False

    # Pune + India + Onsite: rejects remote-only postings
    assert evaluate_posting_relevance(india_remote, "Software Engineer", "Pune, India", target_work_mode="onsite")[0] is False
    assert evaluate_posting_relevance(pune_onsite, "Software Engineer", "Pune, India", target_work_mode="onsite")[0] is True

    # Pune + India + Hybrid: rejects remote-only and onsite-only postings
    assert evaluate_posting_relevance(india_remote, "Software Engineer", "Pune, India", target_work_mode="hybrid")[0] is False
    assert evaluate_posting_relevance(pune_onsite, "Software Engineer", "Pune, India", target_work_mode="hybrid")[0] is False
    assert evaluate_posting_relevance(pune_hybrid, "Software Engineer", "Pune, India", target_work_mode="hybrid")[0] is True


def test_pune_request_handles_local_pune_and_same_country_vs_restricted() -> None:
    """3. Pune request accepts local Pune and physical India jobs, rejects foreign restricted."""
    from app.services.analytics import classify_posting_geography, is_same_country_posting
    from app.services.orchestrator import evaluate_posting_relevance

    pune_local = JobPosting(title="Software Engineer", location="Pune, Maharashtra, India", source="youth4work")
    mumbai_india = JobPosting(title="Software Engineer", location="Mumbai, India", source="youth4work")
    singapore_job = JobPosting(title="Software Engineer", location="Singapore", work_mode="remote", source="jobicy")

    assert classify_posting_geography(pune_local, "Pune, India") == "local_city"
    assert is_same_country_posting(mumbai_india, "Pune, India") is True
    assert is_same_country_posting(singapore_job, "Pune, India") is False

    assert evaluate_posting_relevance(pune_local, "Software Engineer", "Pune, India")[0] is True
    assert evaluate_posting_relevance(mumbai_india, "Software Engineer", "Pune, India")[0] is True
    assert evaluate_posting_relevance(singapore_job, "Software Engineer", "Pune, India")[0] is False


def test_india_eligible_remote_jobs_accepted_for_india_request() -> None:
    """4. India-eligible remote jobs are accepted for an India-based request."""
    from app.services.analytics import classify_posting_geography
    from app.services.orchestrator import evaluate_posting_relevance

    india_remote = JobPosting(
        title="Software Engineer",
        location="India (Remote)",
        work_mode="remote",
        source="jobicy",
    )
    assert classify_posting_geography(india_remote, "Pune, India") == "country_remote"
    ok, _ = evaluate_posting_relevance(india_remote, "Software Engineer", "Pune, India")
    assert ok is True


def test_us_and_europe_only_remote_rejected_for_india_request() -> None:
    """5. US-only and Europe-only remote jobs are rejected for an India-based request."""
    from app.services.orchestrator import evaluate_posting_relevance

    for loc in ("USA Only", "United States (Remote)", "Europe Only", "Remote - EMEA", "Germany"):
        posting = JobPosting(
            title="Software Engineer",
            location=loc,
            work_mode="remote",
            source="jobicy",
        )
        ok, _ = evaluate_posting_relevance(posting, "Software Engineer", "Pune, India")
        assert ok is False, f"{loc} should be rejected for Pune, India"


def test_worldwide_remote_jobs_handled_correctly() -> None:
    """6. Unrestricted Worldwide remote jobs are accepted and classified as worldwide_remote."""
    from app.services.analytics import classify_posting_geography
    from app.services.orchestrator import evaluate_posting_relevance

    worldwide_p = JobPosting(
        title="Software Engineer",
        location="Worldwide",
        work_mode="remote",
        source="jobicy",
    )
    assert classify_posting_geography(worldwide_p, "Pune, India") == "worldwide_remote"
    assert evaluate_posting_relevance(worldwide_p, "Software Engineer", "Pune, India")[0] is True


def test_unknown_geographic_eligibility_rejected_for_india_request() -> None:
    """7. Unknown geographic eligibility is not assumed India-eligible."""
    from app.services.analytics import classify_posting_geography
    from app.services.orchestrator import evaluate_posting_relevance

    for loc in ("", "Remote", "APAC"):
        posting = JobPosting(
            title="Software Engineer",
            location=loc,
            work_mode="remote",
            source="jobicy",
        )
        assert classify_posting_geography(posting, "Pune, India") == "unknown"
        ok, reason = evaluate_posting_relevance(posting, "Software Engineer", "Pune, India")
        assert ok is False
        assert reason is not None and "Unknown geographic eligibility" in reason


def test_search_expansion_preserves_seniority_geography_and_onsite_work_mode() -> None:
    """8. Search expansion preserves seniority, geography, and explicit onsite work mode."""
    from app.schemas.search_plan import SearchPlan
    from app.services.jobs_provider import JobSearchQuery, JobsProvider
    from app.services.orchestrator import execute_search_plan

    class _MixedProvider(JobsProvider):
        def __init__(self) -> None:
            self.queries: list[JobSearchQuery] = []

        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            self.queries.append(query)
            return [
                JobPosting(
                    title="Senior Software Engineer",
                    location="Pune, India",
                    work_mode="onsite",
                    url="https://example.com/sr",
                    source="youth4work",
                ),
                JobPosting(
                    title="Junior Software Engineer",
                    location="Pune, India",
                    work_mode="remote",
                    url="https://example.com/rem",
                    source="youth4work",
                ),
            ]

    y4w = _MixedProvider()
    remote_prov = _MixedProvider()
    plan = SearchPlan(
        original_role="Software Engineer",
        original_location="Pune, India",
        seniority="Junior",
        work_mode="onsite",
        title_variations=["Software Developer"],
        location_variations=["Pune, India"],
        target_posting_count=10,
        selected_providers=["youth4work"],
    )

    outcome = execute_search_plan(
        plan,
        providers={"youth4work": y4w, "jobicy": remote_prov},
        max_expansion_rounds=2,
    )
    assert len(outcome.postings) == 0
    assert remote_prov.queries == []  # Round 2 remote fallback skipped for explicit onsite


def test_zero_eligible_jobs_after_strict_filtering_produces_truthful_report() -> None:
    """9. Zero eligible jobs after filtering produces an insufficient_evidence MarketBrief."""
    from app.services.analytics import analyze_market
    from app.services.market_brief import build_zero_postings_market_brief

    analytics = analyze_market([], target_location="Pune, India", requested_currency="INR")
    brief = build_zero_postings_market_brief(
        original_request="Junior Software Engineer in Pune, India",
        search_plan={"original_role": "Software Engineer", "original_location": "Pune, India"},
        analytics=analytics,
        clarifying_questions=[],
        clarification_answers={},
        broadening_disclosures=[],
        errors=[],
        search_metrics={"total_raw_postings_fetched": 5, "irrelevant_postings_excluded": 5},
        min_evidence_threshold=10,
    )
    assert brief.outlook_basis == "insufficient_evidence"
    assert brief.run_notes.postings_analysed == 0
    assert brief.recommendations.salary_band is None
    assert analytics.compensation.requested_currency == "INR"


def test_mid_level_request_excludes_unknown_and_incompatible_seniority() -> None:
    """Mid-level request accepts verified mid-level only and rejects junior/senior/staff/lead/unknown."""
    from app.services.orchestrator import evaluate_posting_relevance

    for title in (
        "Junior Software Engineer",
        "Senior Software Engineer",
        "Staff Software Engineer",
        "Principal Software Engineer",
        "Engineering Manager",
        "Software Engineer",
    ):
        posting = JobPosting(title=title, location="Pune, India", source="youth4work")
        ok, reason = evaluate_posting_relevance(
            posting,
            "Software Engineer",
            "Pune, India",
            target_seniority="Mid-level",
        )
        assert ok is False, f"{title} should be rejected for Mid-level"
        assert reason is not None
        if title == "Software Engineer":
            assert "unknown_seniority" in reason

    mid_title = JobPosting(title="Mid-Level Software Engineer", location="Pune, India", source="youth4work")
    assert evaluate_posting_relevance(mid_title, "Software Engineer", "Pune, India", target_seniority="Mid-level")[0] is True

    mid_exp = JobPosting(title="Software Engineer", experience="Mid-level (3 years)", location="Pune, India", source="youth4work")
    assert evaluate_posting_relevance(mid_exp, "Software Engineer", "Pune, India", target_seniority="Mid-level")[0] is True

    # target_seniority=None remains unrestricted
    untagged = JobPosting(title="Software Engineer", location="Pune, India", source="youth4work")
    assert evaluate_posting_relevance(untagged, "Software Engineer", "Pune, India", target_seniority=None)[0] is True


