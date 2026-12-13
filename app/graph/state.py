"""Typed LangGraph state definition for Talent Market Scout Agent."""

from __future__ import annotations

from typing import Annotated, Any, Optional, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


DEFAULT_MAX_CLARIFICATION_ATTEMPTS = 3


class AgentState(TypedDict):
    """Typed state passed between nodes in the Talent Market Scout graph.

    Attributes:
        original_request: Raw hiring request string submitted by the user.
        role: Extracted or clarified target job title/role, or None if not provided.
        location: Extracted or clarified target hiring location, or None if not provided.
        seniority: Extracted or clarified seniority level, or None if not provided.
        work_mode: Extracted work arrangement (e.g., Remote, Hybrid, Onsite), or None.
        currency: Extracted compensation currency code/symbol, or None if not provided.
        is_clear: Whether the hiring request is specific enough to proceed without clarification.
        ambiguity_reasons: List of explanations describing why the request is ambiguous.
        clarifying_questions: Targeted questions (1-3) generated when the request is ambiguous.
        clarification_answers: Accumulated answers supplied by the user across HITL turns.
        clarification_completed: True once at least one clarification round has been answered.
        clarification_attempts: Number of clarification rounds executed so far.
        max_clarification_attempts: Maximum allowed clarification rounds to prevent loops.
        messages: LangChain message history with add_messages reducer for tool calling.
        errors: Non-fatal error messages recorded during node execution.
    """

    original_request: str
    role: Optional[str]
    location: Optional[str]
    seniority: Optional[str]
    work_mode: Optional[str]
    currency: Optional[str]
    is_clear: bool
    ambiguity_reasons: list[str]
    clarifying_questions: list[str]
    clarification_questions_asked: list[str]
    clarification_answers: dict[str, Any]
    clarification_completed: bool
    clarification_attempts: int
    max_clarification_attempts: int
    search_plan: Optional[dict[str, Any]]
    # Search plan approval status: "pending", "approved", "modified", "rejected", or "invalid".
    search_plan_approval_status: Optional[str]
    # Validated SearchPlan dict explicitly approved by the user for execution.
    approved_search_plan: Optional[dict[str, Any]]
    # Optional user feedback, modification summary, or validation error from plan review.
    approval_feedback: Optional[str]
    # Number of search-plan approval / modification / invalid-response cycles completed.
    approval_attempts: int
    job_postings: list[dict[str, Any]]
    raw_relevant_postings: list[dict[str, Any]]
    pending_search_calls: list[dict[str, Any]]
    search_exhausted: bool
    search_history: list[dict[str, Any]]
    expansion_rounds_used: int
    duplicate_count: int
    broadening_disclosures: list[str]
    search_metrics: Optional[dict[str, Any]]
    market_analytics: Optional[dict[str, Any]]
    market_brief: Optional[dict[str, Any]]
    market_brief_json: Optional[str]
    market_brief_markdown: Optional[str]
    messages: Annotated[list[AnyMessage], add_messages]
    errors: list[str]


def create_initial_state(
    original_request: str,
    *,
    max_clarification_attempts: int = DEFAULT_MAX_CLARIFICATION_ATTEMPTS,
) -> AgentState:
    """Create a properly initialized AgentState for a new graph execution.

    Args:
        original_request: The raw hiring request text from the user.
        max_clarification_attempts: Maximum HITL clarification turns allowed.

    Returns:
        An AgentState dictionary with all fields initialized to safe defaults.
    """
    return AgentState(
        original_request=original_request.strip(),
        role=None,
        location=None,
        seniority=None,
        work_mode=None,
        currency=None,
        is_clear=False,
        ambiguity_reasons=[],
        clarifying_questions=[],
        clarification_questions_asked=[],
        clarification_answers={},
        clarification_completed=False,
        clarification_attempts=0,
        max_clarification_attempts=max_clarification_attempts,
        search_plan=None,
        search_plan_approval_status=None,
        approved_search_plan=None,
        approval_feedback=None,
        approval_attempts=0,
        job_postings=[],
        raw_relevant_postings=[],
        pending_search_calls=[],
        search_exhausted=False,
        search_history=[],
        expansion_rounds_used=0,
        duplicate_count=0,
        broadening_disclosures=[],
        search_metrics=None,
        market_analytics=None,
        market_brief=None,
        market_brief_json=None,
        market_brief_markdown=None,
        messages=[],
        errors=[],
    )
