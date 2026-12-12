"""Unit and LangGraph integration tests for Phase 8 Final Market Brief Generation."""

from __future__ import annotations

import json

import pytest
from langgraph.checkpoint.memory import MemorySaver
from pydantic import ValidationError

from app.graph.builder import build_scout_graph, create_thread_config
from app.graph.nodes import generate_market_brief_node
from app.graph.state import create_initial_state
from app.schemas.hiring_request import ClarityAssessment, HiringRequest
from app.schemas.market_brief import (
    BriefRecommendations,
    GeminiBriefDraft,
    KeyInsight,
    MarketBrief,
)
from app.schemas.search_plan import SearchPlan
from app.services.analytics import analyze_market
from app.services.jobs_provider import JobPosting, JobSearchQuery, JobsProvider
from app.services.market_brief import generate_market_brief
from tests.conftest import FakeStructuredChatModel


def _sample_analytics_without_salary():
    postings = [
        JobPosting(
            title="Python Developer",
            company="AlphaTech",
            location="Pune",
            skills=["Python", "SQL", "FastAPI"],
            posted_at="2026-11-10",
            url="https://example.com/1",
            source="youth4work",
        ),
        JobPosting(
            title="Backend Python Engineer",
            company="BetaTech",
            location="Pune",
            skills=["Python", "PostgreSQL"],
            posted_at="2026-11-12",
            url="https://example.com/2",
            source="youth4work",
        ),
    ]
    return analyze_market(postings)


def _valid_draft(*, salary_band=None, top_skills=None, count: int = 2) -> GeminiBriefDraft:
    return GeminiBriefDraft(
        executive_summary=(
            "Hiring demand for Python Developer roles in Pune shows active unique postings across employers. "
            "Python and SQL are the most frequently requested technical skills, while structured salary data is currently unavailable."
        ),
        key_insights=[
            KeyInsight(
                insight="Python is requested across all retrieved postings.",
                confidence="High",
                supporting_posting_count=count,
                evidence=f"{count} of {count} unique postings explicitly list Python.",
                metric_source="skills",
                metric_value=float(count),
            ),
            KeyInsight(
                insight="Compensation bands are undisclosed in the current sample.",
                confidence="High",
                supporting_posting_count=count,
                evidence="CompensationAnalysis reports 0 postings with structured salary data.",
                metric_source="compensation",
                metric_value=0.0,
            ),
        ],
        recommendations=BriefRecommendations(
            suggested_job_title="Python Developer",
            salary_band=salary_band,
            top_skills=top_skills if top_skills is not None else ["Python", "SQL"],
        ),
        hiring_outlook="Competitive",
        hiring_outlook_reason="Moderate active supply with strong demand for core Python and database skills.",
    )


def test_valid_gemini_brief_and_json_markdown_rendering() -> None:
    """Valid Gemini draft produces MarketBrief, valid JSON, and readable Markdown."""
    analytics = _sample_analytics_without_salary()
    llm = FakeStructuredChatModel(responses={GeminiBriefDraft: _valid_draft()})

    brief, json_str, md_str, errors = generate_market_brief(
        original_request="Find Python Developer jobs in Pune, India.",
        search_plan={"original_role": "Python Developer", "original_location": "Pune, India"},
        analytics=analytics,
        llm=llm,
    )

    assert errors == []
    assert isinstance(brief, MarketBrief)
    assert brief.hiring_outlook == "Competitive"
    assert brief.recommendations.salary_band is None
    assert brief.run_notes.postings_analysed == 2

    parsed_json = json.loads(json_str)
    assert parsed_json["hiring_outlook"] == "Competitive"
    assert parsed_json["run_notes"]["original_hiring_request"] == "Find Python Developer jobs in Pune, India."

    assert "# Talent Market Scout — Final Market Brief" in md_str
    assert "## Hiring Outlook: **Competitive**" in md_str
    assert "Unavailable (insufficient salary data)" in md_str


def test_schema_rejects_invalid_outlook_and_invalid_sentence_count() -> None:
    """Pydantic schemas enforce permitted hiring_outlook and 2-3 sentence summary."""
    with pytest.raises(ValidationError):
        GeminiBriefDraft(
            executive_summary="Only one sentence.",
            key_insights=[
                KeyInsight(
                    insight="Test",
                    confidence="High",
                    supporting_posting_count=1,
                    evidence="Evidence",
                )
            ],
            recommendations=BriefRecommendations(suggested_job_title="Dev", top_skills=[]),
            hiring_outlook="Competitive",
            hiring_outlook_reason="Reason",
        )

    with pytest.raises(ValidationError):
        GeminiBriefDraft(
            executive_summary="First sentence. Second sentence.",
            key_insights=[
                KeyInsight(
                    insight="Test",
                    confidence="High",
                    supporting_posting_count=1,
                    evidence="Evidence",
                )
            ],
            recommendations=BriefRecommendations(suggested_job_title="Dev", top_skills=[]),
            hiring_outlook="Impossible",
            hiring_outlook_reason="Reason",
        )


def test_evidence_validation_rejects_fabricated_salary_unverified_skills_and_bad_counts() -> None:
    """Validation rejects fabricated salary_band, unverified skills, and inflated counts."""
    analytics = _sample_analytics_without_salary()

    # 1. Fabricated salary_band when compensation is unavailable
    llm_salary = FakeStructuredChatModel(
        responses={GeminiBriefDraft: _valid_draft(salary_band="INR 12-18 LPA")}
    )
    brief, _, _, errors = generate_market_brief(
        original_request="Python Developer, Pune",
        search_plan={},
        analytics=analytics,
        llm=llm_salary,
    )
    assert brief is None
    assert any("salary_band" in e for e in errors)

    # 2. Unverified skill not in SkillAnalysis.top_skills
    llm_skill = FakeStructuredChatModel(
        responses={GeminiBriefDraft: _valid_draft(top_skills=["Quantum Blockchain"])}
    )
    brief, _, _, errors = generate_market_brief(
        original_request="Python Developer, Pune",
        search_plan={},
        analytics=analytics,
        llm=llm_skill,
    )
    assert brief is None
    assert any("Quantum Blockchain" in e for e in errors)

    # 3. Supporting posting count exceeding unique_postings
    bad_count_draft = _valid_draft()
    bad_count_draft.key_insights[0].supporting_posting_count = 99
    llm_count = FakeStructuredChatModel(responses={GeminiBriefDraft: bad_count_draft})
    brief, _, _, errors = generate_market_brief(
        original_request="Python Developer, Pune",
        search_plan={},
        analytics=analytics,
        llm=llm_count,
    )
    assert brief is None
    assert any("exceeds unique_postings" in e for e in errors)


def test_invalid_gemini_response_fails_gracefully_without_fabricating() -> None:
    """API timeout/error from Gemini records error and returns None without crashing."""

    class _BoomLLM(FakeStructuredChatModel):
        def with_structured_output(self, schema, **kwargs):
            class _Boom:
                def invoke(self, messages, **kwargs):
                    raise RuntimeError("Gemini API unavailable")

            return _Boom()

    analytics = _sample_analytics_without_salary()
    brief, json_str, md_str, errors = generate_market_brief(
        original_request="Python Developer, Pune",
        search_plan={},
        analytics=analytics,
        llm=_BoomLLM(responses={}),
    )
    assert brief is None
    assert json_str is None
    assert md_str is None
    assert any("Gemini API unavailable" in e for e in errors)


def test_empty_postings_and_missing_analytics_handled_gracefully() -> None:
    """Empty postings (0) and missing/malformed market_analytics never crash or fabricate."""
    empty_analytics = analyze_market([])
    brief, json_str, md_str, errors = generate_market_brief(
        original_request="Rare Role, Nowhere",
        search_plan={},
        analytics=empty_analytics,
        llm=FakeStructuredChatModel(responses={}),
    )
    assert brief is None
    assert json_str is None
    assert md_str is None
    assert any("0 unique job postings" in e for e in errors)

    state = create_initial_state("Rare Role")
    state["market_analytics"] = None
    node_out = generate_market_brief_node(state, llm=FakeStructuredChatModel(responses={}))
    assert node_out["market_brief"] is None
    assert any("missing" in e for e in node_out["errors"])


def test_full_scout_graph_generates_and_stores_market_brief() -> None:
    """End-to-end build_scout_graph() stores validated MarketBrief, JSON, and Markdown."""
    draft = _valid_draft(top_skills=["Python"], count=1)

    llm = FakeStructuredChatModel(
        responses={
            HiringRequest: HiringRequest(role="Python Developer", location="Pune"),
            ClarityAssessment: ClarityAssessment(is_clear=True),
            SearchPlan: SearchPlan(
                original_role="Python Developer",
                original_location="Pune",
                title_variations=["Python Developer"],
                location_variations=["Pune"],
                target_posting_count=5,
                selected_providers=["youth4work"],
            ),
            GeminiBriefDraft: draft,
        }
    )

    class _MockY4W(JobsProvider):
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            return [
                JobPosting(
                    title="Python Developer",
                    company="PuneTech",
                    location="Pune",
                    skills=["Python"],
                    posted_at="2026-11-10",
                    url="https://y4w.example/1",
                    source="youth4work",
                )
            ]

    graph = build_scout_graph(
        llm=llm,
        checkpointer=MemorySaver(),
        providers={"youth4work": _MockY4W()},
    )
    result = graph.invoke(
        create_initial_state("Find Python Developer jobs in Pune."),
        config=create_thread_config("e2e-phase8-brief"),
    )

    assert result["market_brief"] is not None
    assert result["market_brief"]["hiring_outlook"] == "Competitive"
    assert result["market_brief_json"] is not None
    assert result["market_brief_markdown"] is not None
    assert "Python Developer" in result["market_brief_markdown"]


def _sample_analytics_with_salary(count: int = 2):
    postings = [
        JobPosting(
            title=f"Python Developer {i}",
            company=f"TechCo {i}",
            location="Remote",
            skills=["Python", "SQL"],
            salary_min=80000.0 + (i * 10000.0),
            salary_max=100000.0 + (i * 10000.0),
            currency="USD",
            posted_at="2026-11-10",
            url=f"https://example.com/sal/{i}",
            source="synthetic",
            raw_metadata={"salary_period": "annual"},
        )
        for i in range(count)
    ]
    return analyze_market(postings)


def test_valid_salary_band_with_matching_currency_and_period() -> None:
    """When compensation is available, valid salary_band passes and uses deterministic range."""
    analytics = _sample_analytics_with_salary(count=3)
    draft = _valid_draft(salary_band="USD 90,000 - 115,000 (annual)", top_skills=["Python", "SQL"], count=3)
    llm = FakeStructuredChatModel(responses={GeminiBriefDraft: draft})

    brief, json_str, md_str, errors = generate_market_brief(
        original_request="Python Developer, Remote",
        search_plan={},
        analytics=analytics,
        llm=llm,
    )

    assert errors == []
    assert brief is not None
    assert brief.recommendations.salary_band is not None
    assert "USD" in brief.recommendations.salary_band
    assert "annual" in brief.recommendations.salary_band
    assert brief.recommendations.salary_band in md_str
    assert json.loads(json_str)["recommendations"]["salary_band"] == brief.recommendations.salary_band


def test_salary_band_outside_supported_range_is_rejected() -> None:
    """Salary band exceeding verified [minimum_salary, maximum_salary] is rejected."""
    analytics = _sample_analytics_with_salary(count=2)
    draft = _valid_draft(salary_band="USD 250,000 - 300,000 (annual)")
    llm = FakeStructuredChatModel(responses={GeminiBriefDraft: draft})

    brief, _, _, errors = generate_market_brief(
        original_request="Python Developer, Remote",
        search_plan={},
        analytics=analytics,
        llm=llm,
    )

    assert brief is None
    assert any("outside verified range" in e for e in errors)


@pytest.mark.parametrize(
    ("bad_band", "expected_substr"),
    [
        ("EUR 90,000 - 110,000 (annual)", "currency"),
        ("USD 90,000 monthly", "monthly"),
    ],
)
def test_incorrect_currency_or_salary_period_is_rejected(bad_band: str, expected_substr: str) -> None:
    """Mismatched currency or salary period in salary_band is rejected."""
    analytics = _sample_analytics_with_salary(count=2)
    draft = _valid_draft(salary_band=bad_band)
    llm = FakeStructuredChatModel(responses={GeminiBriefDraft: draft})

    brief, _, _, errors = generate_market_brief(
        original_request="Python Developer, Remote",
        search_plan={},
        analytics=analytics,
        llm=llm,
    )

    assert brief is None
    assert any(expected_substr in e.lower() for e in errors)


def test_unsupported_numerical_claim_and_salary_claim_in_insights_rejected() -> None:
    """Insights with unsupported metric_value or salary claims without salary data are rejected."""
    analytics = _sample_analytics_without_salary()

    # 1. Unsupported metric_value
    bad_metric_draft = _valid_draft()
    bad_metric_draft.key_insights[0].metric_source = "demand"
    bad_metric_draft.key_insights[0].metric_value = 999.0
    brief, _, _, errors = generate_market_brief(
        original_request="Python Developer, Pune",
        search_plan={},
        analytics=analytics,
        llm=FakeStructuredChatModel(responses={GeminiBriefDraft: bad_metric_draft}),
    )
    assert brief is None
    assert any("metric_value" in e for e in errors)

    # 2. Salary figure claim when compensation is unavailable
    bad_salary_prose = _valid_draft()
    bad_salary_prose.key_insights[1] = KeyInsight(
        insight="Typical pay is around $120,000 per year.",
        confidence="Medium",
        supporting_posting_count=2,
        evidence="Estimated $120,000 from market.",
        metric_source="compensation",
    )
    brief2, _, _, errors2 = generate_market_brief(
        original_request="Python Developer, Pune",
        search_plan={},
        analytics=analytics,
        llm=FakeStructuredChatModel(responses={GeminiBriefDraft: bad_salary_prose}),
    )
    assert brief2 is None
    assert any("salary figure claim" in e for e in errors2)


def test_small_sample_hiring_outlook_discloses_limited_sample_size() -> None:
    """When unique_postings < min_evidence_threshold, outlook is retained and reason discloses sample size."""
    analytics = _sample_analytics_without_salary()  # 2 postings (< 5)
    llm = FakeStructuredChatModel(responses={GeminiBriefDraft: _valid_draft()})

    brief, json_str, md_str, errors = generate_market_brief(
        original_request="Python Developer, Pune",
        search_plan={},
        analytics=analytics,
        llm=llm,
        min_evidence_threshold=5,
    )

    assert errors == []
    assert brief is not None
    assert brief.hiring_outlook in {"Favourable", "Competitive", "Hard to fill"}
    assert "limited sample size" in brief.hiring_outlook_reason.lower()
    assert any("small sample size" in lim.lower() for lim in brief.run_notes.relevant_limitations)
    assert json.loads(json_str)["hiring_outlook"] == brief.hiring_outlook
    assert brief.hiring_outlook_reason in md_str


def test_normal_hiring_outlook_with_sufficient_evidence_has_no_small_sample_warning() -> None:
    """When unique_postings >= min_evidence_threshold, no small-sample warning is added."""
    analytics = _sample_analytics_with_salary(count=6)
    draft = _valid_draft(salary_band=None, top_skills=["Python", "SQL"], count=6)
    llm = FakeStructuredChatModel(responses={GeminiBriefDraft: draft})

    brief, _, _, errors = generate_market_brief(
        original_request="Python Developer, Remote",
        search_plan={},
        analytics=analytics,
        llm=llm,
        min_evidence_threshold=5,
    )

    assert errors == []
    assert brief is not None
    assert "limited sample size" not in brief.hiring_outlook_reason.lower()
    assert not any("small sample size" in lim.lower() for lim in brief.run_notes.relevant_limitations)


def test_numerical_claim_with_metric_value_none_is_rejected() -> None:
    """Numerical claim in insight/evidence prose with metric_value=None must be rejected."""
    analytics = _sample_analytics_without_salary()
    draft = _valid_draft()
    draft.key_insights[0] = KeyInsight(
        insight="Python appears in 2 postings.",
        confidence="High",
        supporting_posting_count=2,
        evidence="Observed in 2 postings.",
        metric_source="skills",
        metric_value=None,
    )
    brief, _, _, errors = generate_market_brief(
        original_request="Python Developer, Pune",
        search_plan={},
        analytics=analytics,
        llm=FakeStructuredChatModel(responses={GeminiBriefDraft: draft}),
    )
    assert brief is None
    assert any("metric_value is none" in e.lower() for e in errors)


def test_qualitative_insight_without_metric_value_is_accepted() -> None:
    """Purely qualitative insight with no numbers in prose may omit metric_value."""
    analytics = _sample_analytics_without_salary()
    draft = _valid_draft()
    draft.key_insights.append(
        KeyInsight(
            insight="Employers emphasize backend API experience alongside database proficiency.",
            confidence="Medium",
            supporting_posting_count=2,
            evidence="Qualitative synthesis of skill tags across retrieved postings.",
            metric_source="skills",
            metric_value=None,
        )
    )
    brief, _, _, errors = generate_market_brief(
        original_request="Python Developer, Pune",
        search_plan={},
        analytics=analytics,
        llm=FakeStructuredChatModel(responses={GeminiBriefDraft: draft}),
    )
    assert errors == []
    assert brief is not None
    assert len(brief.key_insights) == 3


def test_multiple_numerical_claims_in_one_insight_validated() -> None:
    """All verified multiple numerical claims pass; any single unsupported claim fails."""
    analytics = _sample_analytics_without_salary()

    # Valid multiple claims: 2 postings and 100% both exist in verified SkillAnalysis
    valid_multi = _valid_draft()
    valid_multi.key_insights[0] = KeyInsight(
        insight="Python appears in 2 of 2 postings (100%).",
        confidence="High",
        supporting_posting_count=2,
        evidence="SkillAnalysis confirms 2 postings (100%) on 2026-11-10.",
        metric_source="skills",
        metric_value=2.0,
    )
    brief_ok, _, _, errors_ok = generate_market_brief(
        original_request="Python Developer, Pune",
        search_plan={},
        analytics=analytics,
        llm=FakeStructuredChatModel(responses={GeminiBriefDraft: valid_multi}),
    )
    assert errors_ok == []
    assert brief_ok is not None

    # Invalid multiple claims: 2 is valid, but 450 is unsupported
    bad_multi = _valid_draft()
    bad_multi.key_insights[0] = KeyInsight(
        insight="Python appears in 2 postings with 450 competing applicants.",
        confidence="High",
        supporting_posting_count=2,
        evidence="Observed 2 postings and 450 applicants.",
        metric_source="skills",
        metric_value=2.0,
    )
    brief_bad, _, _, errors_bad = generate_market_brief(
        original_request="Python Developer, Pune",
        search_plan={},
        analytics=analytics,
        llm=FakeStructuredChatModel(responses={GeminiBriefDraft: bad_multi}),
    )
    assert brief_bad is None
    assert any("unsupported numerical claim 450" in e.lower() for e in errors_bad)
