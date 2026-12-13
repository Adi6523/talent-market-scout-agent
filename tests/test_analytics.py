"""Synthetic unit and LangGraph integration tests for Phase 7 Market Analysis Engine."""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver

from app.graph.builder import build_scout_graph, create_thread_config
from app.graph.state import create_initial_state
from app.schemas.analytics import BatchSkillsExtraction, PostingSkillsExtraction
from app.schemas.hiring_request import ClarityAssessment, HiringRequest
from app.schemas.search_plan import SearchPlan
from app.services.analytics import (
    analyze_compensation,
    analyze_demand,
    analyze_market,
    analyze_skills,
)
from app.services.jobs_provider import JobPosting, JobSearchQuery, JobsProvider
from tests.conftest import FakeStructuredChatModel


# ---------------------------------------------------------------------------
# DEMAND TESTS (Synthetic)
# ---------------------------------------------------------------------------


def test_demand_empty_dataset() -> None:
    res = analyze_demand([])
    assert res.total_analyzed_postings == 0
    assert res.unique_postings == 0
    assert res.top_employers == []
    assert res.most_recent_posting_date is None
    assert res.oldest_posting_date is None


def test_demand_single_posting() -> None:
    postings = [
        JobPosting(
            title="Data Analyst",
            company="Acme Corp",
            location="Bangalore",
            posted_at="2026-11-10",
            url="https://example.com/1",
            source="youth4work",
        )
    ]
    res = analyze_demand(postings)
    assert res.unique_postings == 1
    assert res.most_recent_posting_date == "2026-11-10"
    assert res.oldest_posting_date == "2026-11-10"
    assert res.top_employers[0].employer == "Acme Corp"
    assert res.top_employers[0].count == 1


def test_demand_multiple_employers_missing_fields_and_dates() -> None:
    postings = [
        JobPosting(
            title="Role A",
            company="Alpha",
            posted_at="2026-11-01",
            url="https://example.com/a1",
            source="youth4work",
        ),
        JobPosting(
            title="Role B",
            company="Alpha",
            posted_at="2026-11-05",
            url="https://example.com/a2",
            source="youth4work",
        ),
        JobPosting(
            title="Role C",
            company=None,
            posted_at=None,
            url="https://example.com/c1",
            source="arbeitnow",
        ),
        JobPosting(
            title="Role D",
            company="Beta",
            posted_at="2026-11-05",
            url="https://example.com/d1",
            source="arbeitnow",
        ),
    ]
    res = analyze_demand(postings)
    assert res.unique_postings == 4
    assert res.missing_company_count == 1
    assert res.missing_date_count == 1
    assert res.oldest_posting_date == "2026-11-01"
    assert res.most_recent_posting_date == "2026-11-05"
    assert res.employer_counts == {"Alpha": 2, "Beta": 1}
    assert res.supporting_evidence_counts == {"with_company": 3, "with_date": 3}
    assert [(d.date, d.count) for d in res.posting_date_distribution] == [
        ("2026-11-01", 1),
        ("2026-11-05", 2),
    ]


def test_demand_via_analyze_market_excludes_duplicates() -> None:
    postings = [
        JobPosting(
            title="Python Dev",
            company="Acme",
            location="Pune",
            url="https://example.com/1?utm_source=x",
            source="youth4work",
        ),
        JobPosting(
            title="Python Dev",
            company="Acme",
            location="Pune",
            url="https://example.com/1",
            source="arbeitnow",
        ),
    ]
    analytics = analyze_market(postings)
    assert analytics.total_analyzed_postings == 2
    assert analytics.unique_postings == 1
    assert analytics.demand.duplicate_excluded_count == 1
    assert analytics.demand.employer_counts == {"Acme": 1}


# ---------------------------------------------------------------------------
# COMPENSATION TESTS (Synthetic)
# ---------------------------------------------------------------------------


def test_compensation_no_salary_data_returns_unavailable() -> None:
    postings = [JobPosting(title="Analyst", source="youth4work")]
    res = analyze_compensation(postings)
    assert res.status == "unavailable"
    assert res.postings_with_salary == 0
    assert res.postings_without_salary == 1
    assert res.median_salary is None


def test_compensation_single_salary_record() -> None:
    postings = [
        JobPosting(
            title="Engineer",
            salary_min=100000.0,
            salary_max=120000.0,
            currency="USD",
            source="synthetic",
        )
    ]
    res = analyze_compensation(postings)
    assert res.status == "available"
    assert res.currency == "USD"
    assert res.minimum_salary == 100000.0
    assert res.maximum_salary == 120000.0
    assert res.median_salary == 110000.0
    assert res.percentile_25 == 110000.0
    assert res.percentile_75 == 110000.0
    assert res.middle_50_range == (110000.0, 110000.0)


def test_compensation_multiple_salaries_with_missing_and_predicted() -> None:
    postings = [
        JobPosting(
            title="J1",
            salary_min=80000.0,
            salary_max=80000.0,
            currency="USD",
            source="synthetic",
            raw_metadata={"salary_is_predicted": False},
        ),
        JobPosting(
            title="J2",
            salary_min=100000.0,
            salary_max=100000.0,
            currency="USD",
            source="synthetic",
            raw_metadata={"salary_is_predicted": True},
        ),
        JobPosting(
            title="J3",
            salary_min=120000.0,
            salary_max=120000.0,
            currency="USD",
            source="synthetic",
        ),
        JobPosting(
            title="J4",
            salary_min=None,
            salary_max=None,
            source="synthetic",
        ),
    ]
    res = analyze_compensation(postings)
    assert res.status == "available"
    assert res.postings_with_salary == 2
    assert res.postings_without_salary == 1
    assert res.salary_disclosure_percentage == 50.0
    assert res.median_salary == 100000.0
    assert res.disclosed_count == 2
    assert res.predicted_count == 1
    assert res.predicted_median_salary == 100000.0


def test_compensation_does_not_mix_currencies_or_periods() -> None:
    postings = [
        JobPosting(
            title="US Role 1",
            salary_min=100000.0,
            salary_max=120000.0,
            currency="USD",
            source="synthetic",
            raw_metadata={"salary_period": "annual"},
        ),
        JobPosting(
            title="US Role 2",
            salary_min=130000.0,
            salary_max=150000.0,
            currency="USD",
            source="synthetic",
            raw_metadata={"salary_period": "annual"},
        ),
        JobPosting(
            title="India Monthly",
            salary_min=80000.0,
            salary_max=100000.0,
            currency="INR",
            source="synthetic",
            raw_metadata={"salary_period": "monthly"},
        ),
    ]
    res = analyze_compensation(postings)
    assert res.currency == "USD"
    assert res.salary_period == "annual"
    assert res.supporting_evidence_count == 2
    assert res.mixed_currencies_detected == ["INR", "USD"]
    assert res.mixed_periods_detected == ["annual", "monthly"]


def test_compensation_excludes_malformed_salary_values() -> None:
    postings = [
        JobPosting(title="Neg", salary_min=-5000.0, salary_max=10000.0, currency="USD", source="s"),
        JobPosting(title="Inverted", salary_min=90000.0, salary_max=50000.0, currency="USD", source="s"),
        JobPosting(title="Zero", salary_min=0.0, salary_max=0.0, currency="USD", source="s"),
    ]
    res = analyze_compensation(postings)
    assert res.status == "unavailable"
    assert res.malformed_excluded_count == 3


# ---------------------------------------------------------------------------
# SKILLS TESTS (Synthetic)
# ---------------------------------------------------------------------------


def test_skills_empty_and_missing_description() -> None:
    postings = [JobPosting(title="Generic", skills=[], description=None, source="synthetic")]
    res = analyze_skills(postings)
    assert res.postings_with_skills == 0
    assert res.postings_without_skills == 1
    assert res.missing_description_count == 1
    assert res.top_skills == []


def test_skills_normalization_aliases_capitalization_and_dedup_per_posting() -> None:
    postings = [
        JobPosting(
            title="Backend",
            skills=["postgres", "PostgreSQL", "js", "JavaScript", "ml", "Machine Learning"],
            description="<p>Experience with Python, python, and Postgres.</p>",
            source="synthetic",
        ),
        JobPosting(
            title="Data",
            skills=["PYTHON"],
            description="<p>Strong SQL and Machine Learning skills required.</p>",
            source="synthetic",
        ),
    ]
    res = analyze_skills(postings)
    counts = {item.skill: item.count for item in res.top_skills}
    assert counts["Python"] == 2
    assert counts["PostgreSQL"] == 1
    assert counts["JavaScript"] == 1
    assert counts["Machine Learning"] == 2
    assert counts["SQL"] == 1
    pcts = {item.skill: item.percentage for item in res.top_skills}
    assert pcts["Python"] == 100.0
    assert pcts["PostgreSQL"] == 50.0


# ---------------------------------------------------------------------------
# BATCHING & LANGGRAPH INTEGRATION TESTS
# ---------------------------------------------------------------------------


def test_analyze_market_batches_over_200_postings_without_double_counting() -> None:
    postings = [
        JobPosting(
            title=f"Engineer {i}",
            company="ScaleCo",
            location="Remote",
            skills=["Python", "SQL"],
            url=f"https://example.com/jobs/{i}",
            source="synthetic",
        )
        for i in range(250)
    ]
    analytics = analyze_market(postings, batch_size=200)
    assert analytics.batch_count == 2
    assert analytics.unique_postings == 250
    assert analytics.demand.employer_counts == {"ScaleCo": 250}
    assert analytics.skills.evidence_counts["Python"] == 250


def test_scout_graph_stores_market_analytics_in_agent_state() -> None:
    llm = FakeStructuredChatModel(
        responses={
            HiringRequest: HiringRequest(role="Data Analyst", location="Bangalore"),
            ClarityAssessment: ClarityAssessment(is_clear=True),
            SearchPlan: SearchPlan(
                original_role="Data Analyst",
                original_location="Bangalore",
                title_variations=["Data Analyst"],
                location_variations=["Bangalore"],
                target_posting_count=5,
                selected_providers=["youth4work"],
            ),
        }
    )

    class _MockY4W(JobsProvider):
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            return [
                JobPosting(
                    title="Data Analyst",
                    company="Target Corp",
                    location="Bangalore",
                    skills=["SQL", "Python"],
                    posted_at="2026-11-09",
                    url="https://y4w.example/1",
                    source="youth4work",
                )
            ]

    graph = build_scout_graph(
        llm=llm,
        checkpointer=MemorySaver(),
        providers={"youth4work": _MockY4W()},
        require_plan_approval=False,
    )
    result = graph.invoke(
        create_initial_state("Data Analyst, Bangalore"),
        config=create_thread_config("e2e-analytics"),
    )

    assert result["market_analytics"] is not None
    analytics = result["market_analytics"]
    assert analytics["unique_postings"] == 1
    assert analytics["demand"]["employer_counts"] == {"Target Corp": 1}
    assert analytics["compensation"]["status"] == "unavailable"
    assert analytics["skills"]["evidence_counts"]["Python"] == 1


# ---------------------------------------------------------------------------
# GEMINI SEMANTIC SKILL EXTRACTION & FALLBACK TESTS
# ---------------------------------------------------------------------------


def test_gemini_skill_extraction_merges_and_deduplicates_per_posting() -> None:
    """Valid Gemini skills merge with deterministic skills and never double-count."""
    postings = [
        JobPosting(
            title="Senior Data Engineer",
            skills=["SQL"],
            description="<p>Looking for Stakeholder Management, postgres, and PostgreSQL.</p>",
            url="https://example.com/1",
            source="synthetic",
        )
    ]
    llm = FakeStructuredChatModel(
        responses={
            BatchSkillsExtraction: BatchSkillsExtraction(
                results=[
                    PostingSkillsExtraction(
                        posting_index=0,
                        skills=["Stakeholder Management", "postgres", "PostgreSQL", "sql"],
                    )
                ]
            )
        }
    )

    analytics = analyze_market(postings, llm=llm)
    counts = analytics.skills.evidence_counts
    assert counts["SQL"] == 1
    assert counts["PostgreSQL"] == 1
    assert counts["Stakeholder Management"] == 1


def test_gemini_skill_extraction_ignores_empty_and_invalid_indices() -> None:
    """Empty skills and out-of-range posting_index values are safely ignored."""
    postings = [
        JobPosting(
            title="Analyst",
            skills=["Python"],
            description="<p>Analyze data.</p>",
            url="https://example.com/1",
            source="synthetic",
        )
    ]
    llm = FakeStructuredChatModel(
        responses={
            BatchSkillsExtraction: BatchSkillsExtraction(
                results=[
                    PostingSkillsExtraction(posting_index=0, skills=[]),
                    PostingSkillsExtraction(posting_index=99, skills=["Phantom Skill"]),
                ]
            )
        }
    )

    analytics = analyze_market(postings, llm=llm)
    assert analytics.skills.evidence_counts == {"Python": 1}


def test_gemini_skill_extraction_falls_back_gracefully_on_api_failure() -> None:
    """Timeout or API error in Gemini falls back to deterministic extraction without crashing."""

    class _FailingSkillLLM(FakeStructuredChatModel):
        def with_structured_output(self, schema, **kwargs):
            class _Boom:
                def invoke(self, messages, **kwargs):
                    raise TimeoutError("Gemini request timed out")

            return _Boom()

    postings = [
        JobPosting(
            title="Python Dev",
            skills=["FastAPI"],
            description="<p>Build APIs with Python and Docker.</p>",
            url="https://example.com/1",
            source="synthetic",
        )
    ]
    errors: list[str] = []
    analytics = analyze_market(postings, llm=_FailingSkillLLM(responses={}), errors=errors)

    assert analytics.skills.evidence_counts["Python"] == 1
    assert analytics.skills.evidence_counts["FastAPI"] == 1
    assert analytics.skills.evidence_counts["Docker"] == 1
    assert len(errors) == 1
    assert "fallback" in errors[0].lower()


def test_gemini_skill_extraction_batches_over_200_without_double_counting() -> None:
    """250 postings processed in batches of 200 with LLM extraction never double-count."""
    postings = [
        JobPosting(
            title=f"Engineer {i}",
            company="BatchCo",
            description="<p>Requires Python and Data Governance.</p>",
            url=f"https://example.com/batch/{i}",
            source="synthetic",
        )
        for i in range(250)
    ]

    def _batch_resp(messages) -> BatchSkillsExtraction:
        text = str(messages[-1].content)
        indices = []
        for token in text.split("[posting_index=")[1:]:
            idx_str = token.split("]", 1)[0]
            indices.append(int(idx_str))
        return BatchSkillsExtraction(
            results=[
                PostingSkillsExtraction(posting_index=i, skills=["Python", "Data Governance"])
                for i in indices
            ]
        )

    llm = FakeStructuredChatModel(responses={BatchSkillsExtraction: _batch_resp})
    analytics = analyze_market(postings, batch_size=200, llm=llm)

    assert analytics.batch_count == 2
    assert analytics.unique_postings == 250
    assert analytics.skills.evidence_counts["Python"] == 250
    assert analytics.skills.evidence_counts["Data Governance"] == 250


def test_requested_currency_inr_not_confused_with_usd_disclosed_salaries() -> None:
    """10. INR request with only USD disclosed salaries keeps USD un-converted and flags mismatch."""
    postings = [
        JobPosting(
            title="Software Engineer",
            location="Worldwide",
            work_mode="remote",
            salary_min=90000,
            salary_max=120000,
            currency="USD",
            url="https://example.com/usd-1",
            source="jobicy",
        )
    ]
    analytics = analyze_market(
        postings,
        target_location="Pune, India",
        requested_currency="INR",
    )
    comp = analytics.compensation
    assert comp.status == "available"
    assert comp.currency == "USD"
    assert comp.requested_currency == "INR"
    assert comp.currency_mismatch_note is not None
    assert "INR" in comp.currency_mismatch_note
    assert comp.minimum_salary == 90000.0


def test_employer_disclosed_and_predicted_salaries_remain_distinguishable() -> None:
    """11. Employer-disclosed and predicted salaries are never mixed into disclosed stats."""
    postings = [
        JobPosting(
            title="Software Engineer",
            location="Pune, India",
            salary_min=800000,
            salary_max=1200000,
            currency="INR",
            url="https://example.com/disclosed",
            source="adzuna",
            raw_metadata={"salary_is_predicted": False},
        ),
        JobPosting(
            title="Software Engineer",
            location="Pune, India",
            salary_min=2500000,
            salary_max=3000000,
            currency="INR",
            url="https://example.com/predicted",
            source="adzuna",
            raw_metadata={"salary_is_predicted": True},
        ),
    ]
    analytics = analyze_market(
        postings,
        target_location="Pune, India",
        requested_currency="INR",
    )
    comp = analytics.compensation
    assert comp.disclosed_count == 1
    assert comp.predicted_count == 1
    assert comp.minimum_salary == 800000.0
    assert comp.maximum_salary == 1200000.0
    assert comp.predicted_minimum_salary == 2500000.0
    assert comp.predicted_maximum_salary == 3000000.0

