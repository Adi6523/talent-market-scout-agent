"""Unit tests for Pydantic schemas, clarity assessment, and conditional routing."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.graph.nodes import assess_clarity_node, intake_node
from app.graph.routing import route_clarity
from app.graph.state import create_initial_state
from app.schemas.hiring_request import ClarityAssessment, HiringRequest


def test_clear_hiring_request_assessment(clear_llm) -> None:
    """A clear request ('Data Analyst, Bangalore') should be marked clear with no questions."""
    state = create_initial_state("Data Analyst, Bangalore")
    intake_update = intake_node(state, llm=clear_llm)
    state.update(intake_update)

    clarity_update = assess_clarity_node(state, llm=clear_llm)
    assert clarity_update["is_clear"] is True
    assert clarity_update["ambiguity_reasons"] == []
    assert clarity_update["clarifying_questions"] == []
    assert route_clarity({**state, **clarity_update}) == "continue"


def test_ambiguous_hiring_request_assessment(ambiguous_llm) -> None:
    """An ambiguous request ('Engineer, Texas') should be marked unclear and route to clarify."""
    state = create_initial_state("Engineer, Texas")
    intake_update = intake_node(state, llm=ambiguous_llm)
    state.update(intake_update)

    clarity_update = assess_clarity_node(state, llm=ambiguous_llm)
    assert clarity_update["is_clear"] is False
    assert len(clarity_update["ambiguity_reasons"]) >= 1
    assert 1 <= len(clarity_update["clarifying_questions"]) <= 3
    assert route_clarity({**state, **clarity_update}) == "clarify"


def test_missing_optional_information_remains_none_and_clear(clear_llm) -> None:
    """Missing optional fields (seniority, work_mode, currency) stay None and do not force ambiguity."""
    state = create_initial_state("Data Analyst, Bangalore")
    intake_update = intake_node(state, llm=clear_llm)

    assert intake_update["role"] == "Data Analyst"
    assert intake_update["location"] == "Bangalore"
    assert intake_update["seniority"] is None
    assert intake_update["work_mode"] is None
    assert intake_update["currency"] is None

    state.update(intake_update)
    clarity_update = assess_clarity_node(state, llm=clear_llm)
    assert clarity_update["is_clear"] is True


def test_clarity_assessment_rejects_more_than_three_questions() -> None:
    """ClarityAssessment must enforce a strict maximum of 3 clarifying questions."""
    with pytest.raises(ValidationError):
        ClarityAssessment(
            is_clear=False,
            ambiguity_reasons=["Too broad"],
            clarifying_questions=[
                "Question 1?",
                "Question 2?",
                "Question 3?",
                "Question 4?",
            ],
        )


def test_clarity_assessment_rejects_questions_when_clear() -> None:
    """ClarityAssessment must reject unnecessary questions when is_clear is True."""
    with pytest.raises(ValidationError):
        ClarityAssessment(
            is_clear=True,
            ambiguity_reasons=[],
            clarifying_questions=["Unnecessary question?"],
        )


def test_hiring_request_normalizes_blank_strings_to_none() -> None:
    """Blank optional strings should normalize to None."""
    req = HiringRequest(
        role="  Data Analyst ",
        location="Bangalore",
        seniority="   ",
        work_mode="",
        currency=None,
    )
    assert req.role == "Data Analyst"
    assert req.location == "Bangalore"
    assert req.seniority is None
    assert req.work_mode is None
    assert req.currency is None
