"""Conditional routing logic for the Talent Market Scout graph."""

from __future__ import annotations

from typing import Literal

from app.graph.state import AgentState


def route_clarity(state: AgentState) -> Literal["clarify", "continue"]:
    """Route execution based on request clarity and remaining clarification budget.

    Args:
        state: Current AgentState after clarity assessment.

    Returns:
        "continue" if the request is clear or the maximum clarification attempts
        have been reached; otherwise "clarify".
    """
    if state.get("is_clear", False):
        return "continue"

    attempts = state.get("clarification_attempts", 0)
    max_attempts = state.get("max_clarification_attempts", 3)
    if attempts >= max_attempts:
        return "continue"

    return "clarify"


def route_search_plan_approval(
    state: AgentState,
) -> Literal["execute", "reapprove", "reject"]:
    """Route execution after user review of the generated search plan."""
    status = state.get("search_plan_approval_status")
    if status == "approved" and state.get("approved_search_plan"):
        return "execute"
    if status == "rejected":
        return "reject"
    if int(state.get("approval_attempts") or 0) >= 10:
        return "reject"
    return "reapprove"


def route_search_expansion(
    state: AgentState,
    *,
    max_expansion_rounds: int = 2,
) -> Literal["expand_search", "analyze"]:
    """Conditionally decide whether to run another search expansion round or proceed to analysis."""
    if state.get("search_exhausted", False):
        return "analyze"

    rounds_used = int(state.get("expansion_rounds_used") or 0)
    if rounds_used >= max_expansion_rounds:
        return "analyze"

    plan = state.get("approved_search_plan") or state.get("search_plan") or {}
    target_count = int(plan.get("target_posting_count") or 20)
    metrics = state.get("search_metrics") or {}
    unique_count = int(
        metrics.get("unique_postings_after_deduplication")
        if "unique_postings_after_deduplication" in metrics
        else len(state.get("job_postings") or [])
    )
    if unique_count >= target_count:
        return "analyze"

    return "expand_search"
