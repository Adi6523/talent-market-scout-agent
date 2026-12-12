"""Terminal-based demonstration for Phase 1 of the Talent Market Scout Agent."""

from __future__ import annotations

import json
import sys
from typing import Any

from langgraph.types import Command

from app.graph.builder import build_graph, create_thread_config
from app.graph.state import create_initial_state
from app.utils.config import ConfigurationError, load_settings


def _print_header(title: str) -> None:
    """Print a formatted section header."""
    print(f"\n{'=' * 60}")
    print(title)
    print("=" * 60)


def _print_state_summary(state: dict[str, Any]) -> None:
    """Display key AgentState fields in a readable format."""
    summary = {
        "original_request": state.get("original_request"),
        "role": state.get("role"),
        "location": state.get("location"),
        "seniority": state.get("seniority"),
        "work_mode": state.get("work_mode"),
        "currency": state.get("currency"),
        "is_clear": state.get("is_clear"),
        "ambiguity_reasons": state.get("ambiguity_reasons"),
        "clarifying_questions": state.get("clarifying_questions"),
        "clarification_answers": state.get("clarification_answers"),
        "clarification_completed": state.get("clarification_completed"),
        "clarification_attempts": state.get("clarification_attempts"),
        "errors": state.get("errors"),
    }
    print(json.dumps(summary, indent=2))


def run_hiring_request(request_text: str) -> dict[str, Any]:
    """Execute the Phase 1 LangGraph workflow for a single hiring request.

    Demonstrates:
    - Unique thread ID creation
    - Initial graph invocation (intake -> assess_clarity -> conditional route)
    - HITL interruption via interrupt() when ambiguous
    - Resumption via Command(resume=...) using the same thread ID
    """
    graph = build_graph()
    config = create_thread_config()
    thread_id = config["configurable"]["thread_id"]
    initial_state = create_initial_state(request_text)

    _print_header("STAGE 1: INITIAL GRAPH INVOCATION (Intake & Clarity Assessment)")
    print(f"Thread ID: {thread_id}")
    print(f"Hiring Request: {request_text}")

    result = graph.invoke(initial_state, config=config)

    if "__interrupt__" in result and result["__interrupt__"]:
        round_num = 0
        while "__interrupt__" in result and result["__interrupt__"]:
            round_num += 1
            interrupt_info = result["__interrupt__"][0]
            payload = getattr(interrupt_info, "value", interrupt_info)
            questions = payload.get("questions", []) if isinstance(payload, dict) else []
            reasons = (
                payload.get("ambiguity_reasons", []) if isinstance(payload, dict) else []
            )

            _print_header(
                f"STAGE 2 (Round {round_num}): CLARIFICATION REQUIRED (Graph Interrupted)"
            )
            print("Execution paused at `clarify` node via LangGraph interrupt().")
            if reasons:
                print("Ambiguity reasons:")
                for reason in reasons:
                    print(f"  - {reason}")

            print("\nPlease answer the following clarifying questions:")
            user_answers: dict[str, str] = {}
            for idx, question in enumerate(questions, start=1):
                print(f"\n[{idx}] {question}")
                answer = input("Your answer: ").strip()
                user_answers[question] = answer

            _print_header(
                f"STAGE 3 (Round {round_num}): RESUMING GRAPH EXECUTION (Command(resume=...))"
            )
            print(f"Resuming Thread ID: {thread_id}")
            result = graph.invoke(Command(resume=user_answers), config=config)

        _print_header("STAGE 4: EXECUTION COMPLETED (After Clarification)")
    else:
        _print_header("STAGE 2: CLARITY CHECK PASSED (Clarification Skipped)")
        print("Request is sufficiently clear. Routed directly to END.")
        _print_header("STAGE 3: EXECUTION COMPLETED")

    _print_state_summary(result)
    return result


def main() -> int:
    """Interactive CLI entrypoint supporting Scenario A, Scenario B, or custom input."""
    try:
        load_settings(require_api_key=True)
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    _print_header("JOVEO TALENT MARKET SCOUT AGENT - PHASE 1 DEMO")
    print("Choose a scenario or enter a custom hiring request:")
    print("  1. Scenario A (Clear):     Data Analyst, Bangalore")
    print("  2. Scenario B (Ambiguous): Engineer, Texas")
    print("  3. Custom hiring request")

    choice = input("\nSelect option [1/2/3]: ").strip()

    if choice == "1":
        request_text = "Data Analyst, Bangalore"
    elif choice == "2":
        request_text = "Engineer, Texas"
    elif choice == "3":
        request_text = input("Enter hiring request: ").strip()
    else:
        print("Invalid selection. Exiting.", file=sys.stderr)
        return 1

    if not request_text:
        print("Hiring request cannot be empty. Exiting.", file=sys.stderr)
        return 1

    run_hiring_request(request_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
