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
