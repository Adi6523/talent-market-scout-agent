"""Human-in-the-loop (HITL) tests for interrupt(), Command(resume=...), and MemorySaver."""

from __future__ import annotations

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.graph.builder import build_graph, create_thread_config
from app.graph.state import create_initial_state


def test_hitl_interrupt_and_resume_with_same_thread_preserves_state(ambiguous_llm) -> None:
    """Interrupting and resuming with Command(resume=...) preserves prior state and resolves clarity."""
    checkpointer = MemorySaver()
    graph = build_graph(llm=ambiguous_llm, checkpointer=checkpointer)
    config = create_thread_config("thread-hitl-001")

    initial_result = graph.invoke(create_initial_state("Engineer, Texas"), config=config)
    assert "__interrupt__" in initial_result

    questions = initial_result["__interrupt__"][0].value["questions"]
    user_answers = {
        questions[0]: "Backend Python Engineer",
        questions[1]: "Austin, TX",
        "seniority": "Senior",
    }

    resumed_result = graph.invoke(Command(resume=user_answers), config=config)

    assert "__interrupt__" not in resumed_result
    assert resumed_result["original_request"] == "Engineer, Texas"
    assert resumed_result["is_clear"] is True
    assert resumed_result["clarification_completed"] is True
    assert resumed_result["clarification_attempts"] == 1
    assert resumed_result["clarification_answers"] == user_answers
    assert resumed_result["role"] == "Backend Python Engineer"
    assert resumed_result["location"] == "Austin, TX"
    assert resumed_result["seniority"] == "Senior"

    snapshot = graph.get_state(config)
    assert snapshot.values["clarification_completed"] is True
    assert snapshot.values["role"] == "Backend Python Engineer"


def test_hitl_incomplete_clarification_triggers_followup_for_remaining_ambiguity(
    ambiguous_llm,
) -> None:
    """Incomplete answer ('Software Engineer') preserves role and asks only the remaining city question."""
    graph = build_graph(llm=ambiguous_llm, checkpointer=MemorySaver())
    config = create_thread_config("thread-hitl-incomplete")

    round_1 = graph.invoke(create_initial_state("Engineer, Texas"), config=config)
    questions_r1 = round_1["__interrupt__"][0].value["questions"]
    assert len(questions_r1) == 2

    round_2 = graph.invoke(
        Command(resume={questions_r1[0]: "Software Engineer", questions_r1[1]: "   "}),
        config=config,
    )

    assert "__interrupt__" in round_2
    assert round_2["role"] == "Software Engineer"
    assert round_2["location"] == "Texas"
    assert round_2["is_clear"] is False
    assert round_2["clarification_attempts"] == 1

    questions_r2 = round_2["__interrupt__"][0].value["questions"]
    assert len(questions_r2) == 1
    assert "city" in questions_r2[0].lower()

    final_result = graph.invoke(
        Command(resume={questions_r2[0]: "Austin, TX"}),
        config=config,
    )

    assert "__interrupt__" not in final_result
    assert final_result["original_request"] == "Engineer, Texas"
    assert final_result["role"] == "Software Engineer"
    assert final_result["location"] == "Austin, TX"
    assert final_result["is_clear"] is True
    assert final_result["clarification_attempts"] == 2
    assert final_result["clarification_answers"][questions_r1[0]] == "Software Engineer"
    assert final_result["clarification_answers"][questions_r2[0]] == "Austin, TX"


def test_hitl_stops_at_max_clarification_attempts(ambiguous_llm) -> None:
    """Graph must stop clarifying once max_clarification_attempts is reached."""
    graph = build_graph(llm=ambiguous_llm, checkpointer=MemorySaver())
    config = create_thread_config("thread-hitl-max-attempts")
    initial_state = create_initial_state("Engineer, Texas", max_clarification_attempts=2)

    state = graph.invoke(initial_state, config=config)
    assert "__interrupt__" in state

    state = graph.invoke(Command(resume={"note": "still deciding"}), config=config)
    assert "__interrupt__" in state
    assert state["clarification_attempts"] == 1

    state = graph.invoke(Command(resume={"note": "still deciding"}), config=config)
    assert "__interrupt__" not in state
    assert state["clarification_attempts"] == 2
    assert state["is_clear"] is False


def test_separate_threads_do_not_bleed_state(ambiguous_llm, clear_llm) -> None:
    """Checkpointer must isolate state per thread_id."""
    saver = MemorySaver()
    ambiguous_graph = build_graph(llm=ambiguous_llm, checkpointer=saver)
    clear_graph = build_graph(llm=clear_llm, checkpointer=saver)

    thread_a = create_thread_config("thread-a")
    thread_b = create_thread_config("thread-b")

    res_a = ambiguous_graph.invoke(create_initial_state("Engineer, Texas"), config=thread_a)
    res_b = clear_graph.invoke(create_initial_state("Data Analyst, Bangalore"), config=thread_b)

    assert "__interrupt__" in res_a
    assert "__interrupt__" not in res_b
    assert res_b["role"] == "Data Analyst"
    assert ambiguous_graph.get_state(thread_a).values["role"] == "Engineer"


@pytest.mark.integration
def test_live_gemini_hitl_clarification_and_resume_integration() -> None:
    """Verify real Gemini triggers HITL clarification interrupt() and resumes via Command(resume=...) on the same thread."""
    import pytest
    from app.graph.builder import build_scout_graph
    from app.services.jobs_provider import JobPosting, JobSearchQuery, JobsProvider
    from app.utils.config import load_settings

    settings = load_settings(require_api_key=False)
    api_key = settings.google_api_key
    if not api_key or api_key == "your-google-api-key-here":
        pytest.skip("GOOGLE_API_KEY is not configured for live Gemini integration test.")

    class _MockAustinProvider(JobsProvider):
        def __init__(self) -> None:
            self.calls: list[JobSearchQuery] = []

        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            self.calls.append(query)
            return [
                JobPosting(
                    title="Software Engineer",
                    company="Austin Cloud Systems",
                    location="Austin, TX",
                    description="Develop Python and SQL backend services.",
                    skills=["Python", "SQL"],
                    url="https://mock.example.com/austin-swe-1",
                    source="jooble",
                )
            ]

    mock_provider = _MockAustinProvider()
    graph = build_scout_graph(
        llm=None,
        checkpointer=MemorySaver(),
        providers={"jooble": mock_provider},
        require_plan_approval=True,
    )
    config = create_thread_config()
    thread_id = config["configurable"]["thread_id"]

    # 1. Initial ambiguous request -> must pause at clarification interrupt()
    paused = graph.invoke(
        create_initial_state("Find Engineer jobs in Texas."),
        config=config,
    )
    assert "__interrupt__" in paused
    clarify_payload = paused["__interrupt__"][0].value
    assert clarify_payload["type"] == "clarification_request"
    asked_questions = list(clarify_payload.get("questions") or [])
    assert 1 <= len(asked_questions) <= 3

    # 2. Resume on the SAME thread_id with clarification answer
    resumed = graph.invoke(
        Command(resume="Software Engineer, Austin, Texas."),
        config=config,
    )
    # If Gemini asks a follow-up clarification round, record and answer cleanly
    if "__interrupt__" in resumed and resumed["__interrupt__"][0].value.get("type") == "clarification_request":
        followup_qs = list(resumed["__interrupt__"][0].value.get("questions") or [])
        asked_questions.extend(q for q in followup_qs if q not in asked_questions)
        resumed = graph.invoke(
            Command(resume="Software Engineer in Austin, Texas."),
            config=config,
        )

    assert "__interrupt__" in resumed
    plan_payload = resumed["__interrupt__"][0].value
    assert plan_payload["type"] == "search_plan_approval"

    # Verify same thread state retained clarification answers & completed clarification
    snapshot = graph.get_state(config)
    assert snapshot.config["configurable"]["thread_id"] == thread_id
    assert snapshot.values["clarification_completed"] is True
    assert snapshot.values["clarification_attempts"] >= 1
    assert any(
        "Software Engineer" in str(v) or "Austin" in str(v)
        for v in (snapshot.values.get("clarification_answers") or {}).values()
    )

    # 3. Approve search plan -> reach final MarketBrief with RunNotes
    final = graph.invoke(Command(resume={"action": "approve"}), config=config)
    assert "__interrupt__" not in final
    assert final["market_brief"] is not None
    run_notes = final["market_brief"]["run_notes"]
    assert run_notes["original_hiring_request"] == "Find Engineer jobs in Texas."
    for q in asked_questions:
        assert q in run_notes["clarification_questions_asked"]
    assert len(run_notes["clarification_answers"]) >= 1
    print(f"THREAD_ID={thread_id}")
    print(f"CLARIFY_PAYLOAD={clarify_payload}")
    print(f"FINAL_CLARIFICATION_STATE={{'completed': {final['clarification_completed']}, 'attempts': {final['clarification_attempts']}, 'role': {final.get('role')!r}, 'location': {final.get('location')!r}}}")
    print(f"RUN_NOTES_CLARIFICATION={{'questions': {run_notes['clarification_questions_asked']}, 'answers': {run_notes['clarification_answers']}}}")


def test_clarification_extracts_separate_role_and_location_dict() -> None:
    """1: Separate role and location dict answers update both fields cleanly."""
    from app.graph.nodes import _extract_field_updates

    state = create_initial_state("Find Engineer jobs in Texas.")
    state["role"] = "Engineer"
    state["location"] = "Texas"
    updates = _extract_field_updates(
        state,
        {
            "Which engineering discipline?": "Software Engineer",
            "Which city in Texas?": "Austin, TX",
        },
    )
    assert updates["role"] == "Software Engineer"
    assert updates["location"] == "Austin, TX"


def test_clarification_extracts_combined_single_string_answer() -> None:
    """2: Combined single-string answer extracts role and location without stuffing full string into role."""
    from app.graph.nodes import _extract_field_updates

    state = create_initial_state("Find Engineer jobs in Texas.")
    state["role"] = "Engineer"
    state["location"] = "Texas"
    updates = _extract_field_updates(
        state,
        {
            "What specific engineering discipline or specialization are you looking for?": "Software Engineer, Austin, Texas."
        },
    )
    assert updates["role"] == "Software Engineer"
    assert updates["location"] == "Austin, Texas"


def test_clarification_role_only_preserves_existing_location() -> None:
    """3: Role-only clarification updates role and does not overwrite existing location."""
    from app.graph.nodes import _extract_field_updates

    state = create_initial_state("Find Engineer jobs in Bangalore, India.")
    state["role"] = "Engineer"
    state["location"] = "Bangalore, India"
    updates = _extract_field_updates(
        state,
        {"Which engineering discipline?": "Software Engineer"},
    )
    assert updates["role"] == "Software Engineer"
    assert "location" not in updates


def test_clarification_location_only_preserves_existing_role() -> None:
    """4: Location-only clarification updates location and does not overwrite existing role."""
    from app.graph.nodes import _extract_field_updates

    state = create_initial_state("Find Software Engineer jobs in Texas.")
    state["role"] = "Software Engineer"
    state["location"] = "Texas"
    updates = _extract_field_updates(
        state,
        {"Which city in Texas?": "Austin, Texas"},
    )
    assert updates["location"] == "Austin, Texas"
    assert "role" not in updates


def test_clarification_seniority_updates_seniority_only() -> None:
    """5: Seniority clarification updates seniority without touching role or location."""
    from app.graph.nodes import _extract_field_updates

    state = create_initial_state("Find Data Analyst jobs in Pune, India.")
    state["role"] = "Data Analyst"
    state["location"] = "Pune, India"
    updates = _extract_field_updates(
        state,
        {"What seniority level?": "Senior"},
    )
    assert updates["seniority"] == "Senior"
    assert "role" not in updates
    assert "location" not in updates


def test_clarification_multi_turn_preserves_prior_answers_and_questions(ambiguous_llm) -> None:
    """6: Multi-turn clarification preserves prior answers, questions asked, and resolved fields."""
    graph = build_graph(llm=ambiguous_llm, checkpointer=MemorySaver())
    config = create_thread_config("hitl-multi-turn-extract")

    first = graph.invoke(create_initial_state("Engineer, Texas"), config=config)
    assert "__interrupt__" in first
    q1 = first["__interrupt__"][0].value["questions"]

    second = graph.invoke(
        Command(resume={"Which engineering discipline?": "Software Engineer"}),
        config=config,
    )
    assert "__interrupt__" in second
    q2 = second["__interrupt__"][0].value["questions"]
    assert second["role"] == "Software Engineer"

    final = graph.invoke(
        Command(resume={"Which city in Texas?": "Austin, TX"}),
        config=config,
    )
    assert "__interrupt__" not in final
    assert final["role"] == "Software Engineer"
    assert final["location"] == "Austin, TX"
    assert final["clarification_answers"] == {
        "Which engineering discipline?": "Software Engineer",
        "Which city in Texas?": "Austin, TX",
    }
    for q in q1 + q2:
        assert q in final["clarification_questions_asked"]
