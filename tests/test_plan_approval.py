"""Tests for Human-in-the-loop (HITL) Search Plan Approval workflow."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.graph.builder import build_scout_graph, create_thread_config
from app.graph.state import create_initial_state
from app.schemas.analytics import BatchSkillsExtraction, PostingSkillsExtraction
from app.schemas.hiring_request import ClarityAssessment, HiringRequest
from app.schemas.market_brief import BriefRecommendations, GeminiBriefDraft, KeyInsight
from app.schemas.search_plan import SearchPlan
from app.services.jobs_provider import JobPosting, JobSearchQuery, JobsProvider


class _FakeStructuredLLM:
    """Minimal deterministic structured-output LLM for testing HITL plan approval."""

    def __init__(self, responses: dict[Any, Any]) -> None:
        self._responses = responses
        self._counts: dict[Any, int] = {}

    def with_structured_output(self, schema: Any, **_kwargs: Any) -> Any:
        raw = self._responses.get(schema)
        if isinstance(raw, list):
            idx = self._counts.get(schema, 0)
            self._counts[schema] = idx + 1
            response = raw[min(idx, len(raw) - 1)]
        else:
            response = raw

        class _Runnable:
            def invoke(self, _messages: Any) -> Any:
                return response

        return _Runnable()


class _SpyProvider(JobsProvider):
    """Spy JobsProvider that tracks every call and returns realistic postings."""

    def __init__(self, source: str = "youth4work") -> None:
        self.source = source
        self.calls: list[JobSearchQuery] = []

    def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
        self.calls.append(query)
        return [
            JobPosting(
                title="Data Analyst",
                company="Acme Analytics",
                location="Bangalore, India",
                experience="Mid-level (2-4 years)",
                description="Analyze datasets using SQL and Python.",
                skills=["SQL", "Python"],
                url="https://jobs.example/da-1",
                source=self.source,
            )
        ]


def _make_llm(
    *,
    role: str = "Data Analyst",
    location: str = "Bangalore, India",
    clarity: ClarityAssessment | list[ClarityAssessment] | None = None,
    plan: SearchPlan | None = None,
) -> _FakeStructuredLLM:
    default_clarity = clarity or ClarityAssessment(is_clear=True)
    default_plan = plan or SearchPlan(
        original_role=role,
        original_location=location,
        title_variations=[role, "Business Data Analyst"],
        location_variations=[location],
        seniority="Mid-level",
        work_mode="onsite",
        job_type="full-time",
        date_range="30d",
        target_posting_count=15,
        selected_providers=["youth4work"],
        search_queries=[role],
        expansion_strategy="Round 1: title variants; Round 2: broader India.",
    )
    return _FakeStructuredLLM(
        responses={
            HiringRequest: HiringRequest(
                role=role,
                location=location,
                seniority="Mid-level",
                work_mode="onsite",
                currency="INR",
            ),
            ClarityAssessment: default_clarity,
            SearchPlan: default_plan,
            BatchSkillsExtraction: BatchSkillsExtraction(
                postings=[PostingSkillsExtraction(posting_index=0, skills=["SQL", "Python"])]
            ),
            GeminiBriefDraft: GeminiBriefDraft(
                executive_summary=(
                    "The Bangalore Data Analyst sample shows active hiring demand. "
                    "SQL and Python remain core requirements across postings."
                ),
                key_insights=[
                    KeyInsight(
                        insight="SQL is requested in 1 posting in the retrieved sample.",
                        confidence="Low",
                        supporting_posting_count=1,
                        evidence="Verified against SkillAnalysis top skills (1 posting).",
                        metric_source="skills",
                        metric_value=1.0,
                    )
                ],
                recommendations=BriefRecommendations(
                    suggested_job_title="Data Analyst",
                    salary_band=None,
                    top_skills=["SQL", "Python"],
                ),
                hiring_outlook="Competitive",
                hiring_outlook_reason=(
                    "Based on a limited sample of 1 unique posting, market conclusions are preliminary."
                ),
            ),
        }
    )


def test_graph_pauses_after_search_plan_and_no_provider_called_before_approval() -> None:
    """1 & 2: Graph pauses after search-plan generation and calls 0 providers before approval."""
    spy = _SpyProvider()
    graph = build_scout_graph(
        llm=_make_llm(),
        checkpointer=MemorySaver(),
        providers={"youth4work": spy},
    )
    config = create_thread_config("hitl-plan-pause")

    paused = graph.invoke(
        create_initial_state("Find Data Analyst jobs in Bangalore, India."),
        config=config,
    )

    assert "__interrupt__" in paused
    assert len(spy.calls) == 0

    payload = paused["__interrupt__"][0].value
    assert payload["type"] == "search_plan_approval"
    assert payload["status"] == "pending"
    assert payload["allowed_actions"] == ["approve", "modify", "reject"]

    review = payload["search_plan_review"]
    assert review["target_role"] == "Data Analyst"
    assert review["location"] == "Bangalore, India"
    assert review["country"] == "India"
    assert review["seniority"] == "Mid-level"
    assert review["work_mode"] == "onsite"
    assert review["currency"] == "INR"
    assert review["search_keywords"] == ["Data Analyst"]
    assert review["selected_providers"] == ["youth4work"]
    assert review["search_filters"]["job_type"] == "full-time"
    assert review["maximum_results"] == 15
    assert "Round 1" in review["planned_expansion_strategy"]


def test_approval_resumes_same_thread_and_executes_search() -> None:
    """3 & 9: Approving resumes the same thread and completes full search, analytics, and brief."""
    spy = _SpyProvider()
    graph = build_scout_graph(
        llm=_make_llm(),
        checkpointer=MemorySaver(),
        providers={"youth4work": spy},
    )
    config = create_thread_config("hitl-plan-approve")

    paused = graph.invoke(
        create_initial_state("Find Data Analyst jobs in Bangalore, India."),
        config=config,
    )
    assert "__interrupt__" in paused
    assert len(spy.calls) == 0

    final = graph.invoke(
        Command(resume={"action": "approve", "feedback": "Looks good."}),
        config=config,
    )

    assert "__interrupt__" not in final
    assert final["search_plan_approval_status"] == "approved"
    assert final["approved_search_plan"] is not None
    assert final["approval_feedback"] == "Looks good."
    assert final["approval_attempts"] == 1
    assert len(spy.calls) >= 1
    assert len(final["job_postings"]) == 1
    assert final["market_analytics"] is not None
    assert final["market_brief"] is not None
    assert final["market_brief_json"] is not None
    assert final["market_brief_markdown"] is not None


def test_modify_updates_plan_and_requires_approval_again() -> None:
    """4 & 5: Modifying updates the SearchPlan and pauses again for approval before searching."""
    spy = _SpyProvider()
    graph = build_scout_graph(
        llm=_make_llm(),
        checkpointer=MemorySaver(),
        providers={"youth4work": spy},
    )
    config = create_thread_config("hitl-plan-modify")

    paused_1 = graph.invoke(
        create_initial_state("Find Data Analyst jobs in Bangalore, India."),
        config=config,
    )
    assert "__interrupt__" in paused_1

    paused_2 = graph.invoke(
        Command(
            resume={
                "action": "modify",
                "modifications": {
                    "target_posting_count": 35,
                    "work_mode": "hybrid",
                    "search_queries": ["Data Analyst", "BI Analyst"],
                },
                "feedback": "Increase target count and include BI Analyst.",
            }
        ),
        config=config,
    )

    assert "__interrupt__" in paused_2
    assert len(spy.calls) == 0

    payload_2 = paused_2["__interrupt__"][0].value
    assert payload_2["status"] == "modified"
    assert payload_2["approval_attempts"] == 1
    assert payload_2["search_plan_review"]["maximum_results"] == 35
    assert payload_2["search_plan_review"]["work_mode"] == "hybrid"
    assert payload_2["search_plan_review"]["search_keywords"] == ["Data Analyst", "BI Analyst"]

    final = graph.invoke(Command(resume={"action": "approve"}), config=config)
    assert "__interrupt__" not in final
    assert final["search_plan_approval_status"] == "approved"
    assert final["approved_search_plan"]["target_posting_count"] == 35
    assert final["approval_attempts"] == 2
    assert len(spy.calls) >= 1


def test_reject_terminates_cleanly_without_provider_calls() -> None:
    """6: Rejection stops the research run cleanly and records the rejection."""
    spy = _SpyProvider()
    graph = build_scout_graph(
        llm=_make_llm(),
        checkpointer=MemorySaver(),
        providers={"youth4work": spy},
    )
    config = create_thread_config("hitl-plan-reject")

    paused = graph.invoke(
        create_initial_state("Find Data Analyst jobs in Bangalore, India."),
        config=config,
    )
    assert "__interrupt__" in paused

    final = graph.invoke(
        Command(resume={"action": "reject", "feedback": "Wrong target market."}),
        config=config,
    )

    assert "__interrupt__" not in final
    assert len(spy.calls) == 0
    assert final["search_plan_approval_status"] == "rejected"
    assert final["approved_search_plan"] is None
    assert final["approval_feedback"] == "Wrong target market."
    assert final["job_postings"] == []
    assert final["market_analytics"] is None
    assert final["market_brief"] is None


def test_invalid_approval_response_returns_validation_error_without_searching() -> None:
    """7: Invalid approval responses return a clear validation error and never call providers."""
    spy = _SpyProvider()
    graph = build_scout_graph(
        llm=_make_llm(),
        checkpointer=MemorySaver(),
        providers={"youth4work": spy},
    )
    config = create_thread_config("hitl-plan-invalid")

    paused = graph.invoke(
        create_initial_state("Find Data Analyst jobs in Bangalore, India."),
        config=config,
    )
    assert "__interrupt__" in paused

    # Unknown action
    invalid_1 = graph.invoke(
        Command(resume={"action": "launch_missiles"}),
        config=config,
    )
    assert "__interrupt__" in invalid_1
    assert len(spy.calls) == 0
    p1 = invalid_1["__interrupt__"][0].value
    assert p1["status"] == "invalid"
    assert p1["validation_error"] is not None
    assert "Unsupported approval action" in p1["validation_error"]

    # Invalid modification (target_posting_count > 200 violates SearchPlan schema)
    invalid_2 = graph.invoke(
        Command(resume={"action": "modify", "modifications": {"target_posting_count": 999}}),
        config=config,
    )
    assert "__interrupt__" in invalid_2
    assert len(spy.calls) == 0
    p2 = invalid_2["__interrupt__"][0].value
    assert p2["status"] == "invalid"
    assert "Invalid search plan modification" in p2["validation_error"]

    # Finally approve cleanly on the same thread
    final = graph.invoke(Command(resume={"action": "approve"}), config=config)
    assert "__interrupt__" not in final
    assert final["search_plan_approval_status"] == "approved"
    assert len(spy.calls) >= 1


def test_existing_clarification_workflow_then_plan_approval() -> None:
    """8: Ambiguous request runs clarification interrupt first, then plan approval interrupt."""
    spy = _SpyProvider()
    llm = _make_llm(
        role="Data Analyst",
        location="Bangalore, India",
        clarity=[
            ClarityAssessment(
                is_clear=False,
                ambiguity_reasons=["Role and city are underspecified."],
                clarifying_questions=["Which specific role?", "Which city in India?"],
            ),
            ClarityAssessment(is_clear=True),
        ],
    )
    graph = build_scout_graph(
        llm=llm,
        checkpointer=MemorySaver(),
        providers={"youth4work": spy},
    )
    config = create_thread_config("hitl-clarify-then-approve")

    # 1. Pause for clarification
    clarify_pause = graph.invoke(
        create_initial_state("Find Analyst jobs in India."),
        config=config,
    )
    assert "__interrupt__" in clarify_pause
    assert clarify_pause["__interrupt__"][0].value["type"] == "clarification_request"
    qs = clarify_pause["__interrupt__"][0].value["questions"]

    # 2. Resume clarification -> pauses for search plan approval
    plan_pause = graph.invoke(
        Command(resume={qs[0]: "Data Analyst", qs[1]: "Bangalore, India"}),
        config=config,
    )
    assert "__interrupt__" in plan_pause
    assert plan_pause["__interrupt__"][0].value["type"] == "search_plan_approval"
    assert len(spy.calls) == 0

    # 3. Approve plan -> completes full research run
    final = graph.invoke(Command(resume={"action": "approve"}), config=config)
    assert "__interrupt__" not in final
    assert final["clarification_completed"] is True
    assert final["search_plan_approval_status"] == "approved"
    assert len(spy.calls) >= 1
    assert final["market_brief"] is not None
    assert final["clarifying_questions"] == []
    assert final["market_brief"]["run_notes"]["clarification_questions_asked"] == qs
    assert final["market_brief"]["run_notes"]["clarification_answers"] == {
        qs[0]: "Data Analyst",
        qs[1]: "Bangalore, India",
    }


def test_country_inference_recognizes_valid_countries_and_avoids_ambiguous_guesses() -> None:
    """Country inference handles names/abbreviations and returns None for ambiguous locations."""
    from app.graph.nodes import _infer_country_from_location

    assert _infer_country_from_location("Bangalore, India") == "India"
    assert _infer_country_from_location("Pune, IN") == "India"
    assert _infer_country_from_location("Austin, TX") == "United States"
    assert _infer_country_from_location("New York, US") == "United States"
    assert _infer_country_from_location("UK") == "United Kingdom"
    assert _infer_country_from_location("Berlin, DE") == "Germany"
    assert _infer_country_from_location("Toronto, Canada") == "Canada"

    # Ambiguous / non-country locations must not be guessed
    assert _infer_country_from_location("London") is None
    assert _infer_country_from_location("Cambridge") is None
    assert _infer_country_from_location("Georgia") is None
    assert _infer_country_from_location("Ukraine") is None
    assert _infer_country_from_location("APAC") is None
    assert _infer_country_from_location("Remote") is None


def test_explicit_country_precedence_and_modification_via_approval() -> None:
    """Explicit country takes precedence over inference and can be modified during approval."""
    spy = _SpyProvider()
    plan_with_explicit_country = SearchPlan(
        original_role="Data Analyst",
        original_location="London",
        country="Canada",
        title_variations=["Data Analyst"],
        location_variations=["London"],
        target_posting_count=10,
        selected_providers=["youth4work"],
        search_queries=["Data Analyst"],
    )
    graph = build_scout_graph(
        llm=_make_llm(role="Data Analyst", location="London", plan=plan_with_explicit_country),
        checkpointer=MemorySaver(),
        providers={"youth4work": spy},
    )
    config = create_thread_config("hitl-country-modify")

    paused_1 = graph.invoke(create_initial_state("Find Data Analyst jobs in London."), config=config)
    assert paused_1["__interrupt__"][0].value["search_plan_review"]["country"] == "Canada"

    paused_2 = graph.invoke(
        Command(resume={"action": "modify", "modifications": {"country": "United Kingdom"}}),
        config=config,
    )
    assert "__interrupt__" in paused_2
    assert len(spy.calls) == 0
    assert paused_2["__interrupt__"][0].value["search_plan_review"]["country"] == "United Kingdom"

    final = graph.invoke(Command(resume={"action": "approve"}), config=config)
    assert final["search_plan_approval_status"] == "approved"
    assert final["approved_search_plan"]["country"] == "United Kingdom"
    assert len(spy.calls) >= 1


def test_clarification_followed_by_rejection_terminates_cleanly() -> None:
    """Ambiguous request -> clarification -> search plan -> reject ends cleanly with 0 provider calls."""
    spy = _SpyProvider()
    llm = _make_llm(
        role="Data Analyst",
        location="Bangalore, India",
        clarity=[
            ClarityAssessment(
                is_clear=False,
                ambiguity_reasons=["Underspecified."],
                clarifying_questions=["Which role?", "Which city?"],
            ),
            ClarityAssessment(is_clear=True),
        ],
    )
    graph = build_scout_graph(
        llm=llm,
        checkpointer=MemorySaver(),
        providers={"youth4work": spy},
    )
    config = create_thread_config("hitl-clarify-then-reject")

    p1 = graph.invoke(create_initial_state("Find Analyst jobs."), config=config)
    qs = p1["__interrupt__"][0].value["questions"]
    p2 = graph.invoke(Command(resume={qs[0]: "Data Analyst", qs[1]: "Bangalore, India"}), config=config)
    assert p2["__interrupt__"][0].value["type"] == "search_plan_approval"
    assert len(spy.calls) == 0

    final = graph.invoke(Command(resume={"action": "reject", "feedback": "Stop run."}), config=config)
    assert "__interrupt__" not in final
    assert len(spy.calls) == 0
    assert final["clarification_completed"] is True
    assert final["search_plan_approval_status"] == "rejected"
    assert final["job_postings"] == []


def test_sample_runner_and_live_runner_handle_clarification_and_plan_approval(
    monkeypatch: Any,
    tmp_path: Any,
) -> None:
    """run_samples.py and run_live_scenarios.py handle both clarification and plan-approval interrupts."""
    import scripts.run_live_scenarios as run_live_scenarios
    import scripts.run_samples as run_samples

    class _AustinSpy(JobsProvider):
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            return [
                JobPosting(
                    title="Software Engineer",
                    company="AustinTech",
                    location="Austin, TX",
                    description="Build Python and SQL services.",
                    skills=["Python", "SQL"],
                    url="https://jobs.example/austin-1",
                    source="arbeitnow",
                )
            ]

    ambiguous_llm = _make_llm(
        role="Software Engineer",
        location="Austin, TX",
        clarity=[
            ClarityAssessment(
                is_clear=False,
                ambiguity_reasons=["Underspecified."],
                clarifying_questions=["Which engineering discipline?", "Which city in Texas?"],
            ),
            ClarityAssessment(is_clear=True),
        ],
        plan=SearchPlan(
            original_role="Software Engineer",
            original_location="Austin, TX",
            title_variations=["Software Engineer"],
            location_variations=["Austin, TX"],
            target_posting_count=10,
            selected_providers=["arbeitnow"],
            search_queries=["Software Engineer"],
        ),
    )

    monkeypatch.setattr(run_samples, "SAMPLES_ROOT", tmp_path / "samples")
    monkeypatch.setattr(
        run_samples,
        "build_scout_graph",
        lambda checkpointer=None: build_scout_graph(
            llm=ambiguous_llm,
            checkpointer=checkpointer or MemorySaver(),
            providers={"arbeitnow": _AustinSpy()},
        ),
    )

    meta_b = run_samples.run_sample_b()
    assert meta_b["clarification_required"] is True
    assert meta_b["final_brief_generation_status"] == "generated"
    assert (tmp_path / "samples" / "ambiguous_request" / "clarification_transcript.json").exists()

    live_llm = _make_llm(role="Data Analyst", location="Bangalore, India")
    spy = _SpyProvider()
    monkeypatch.setattr(
        run_live_scenarios,
        "build_scout_graph",
        lambda checkpointer=None: build_scout_graph(
            llm=live_llm,
            checkpointer=checkpointer or MemorySaver(),
            providers={"youth4work": spy},
        ),
    )
    summary = run_live_scenarios.run_scenario(
        "01_data_analyst_bangalore",
        "Find Data Analyst jobs in Bangalore, India.",
    )
    assert summary["clarification_rounds"] == []
    assert summary["final_brief_generated"] is True
    assert summary["unique_postings_retained"] == 1

