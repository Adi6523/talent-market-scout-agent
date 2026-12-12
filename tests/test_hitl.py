"""Human-in-the-loop (HITL) tests for interrupt(), Command(resume=...), and MemorySaver."""

from __future__ import annotations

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
