"""Execute the two official Phase 9 sample scenarios using build_scout_graph()."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.graph.builder import build_scout_graph, create_thread_config
from app.graph.state import create_initial_state


SAMPLES_ROOT = ROOT_DIR / "samples"


def _answer_for_question(question: str) -> str:
    """Provide realistic human-in-the-loop answers to actual Gemini questions."""
    q = question.lower()
    if any(kw in q for kw in ("city", "location", "where", "region", "area", "metro")):
        return "Austin, TX"
    if any(kw in q for kw in ("discipline", "type", "specialization", "role", "title", "engineering", "field")):
        return "Software Engineer"
    if any(kw in q for kw in ("seniority", "level", "experience")):
        return "Senior"
    if any(kw in q for kw in ("remote", "hybrid", "onsite", "work mode", "arrangement")):
        return "Hybrid"
    return "Software Engineer in Austin, TX"


def _format_postings_audit(raw_postings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Format retained postings for postings.json auditability."""
    records: list[dict[str, Any]] = []
    for p in raw_postings:
        loc = str(p.get("location") or "").strip() or None
        country: str | None = None
        if loc and "," in loc:
            country = loc.split(",")[-1].strip() or None
        elif p.get("source") == "youth4work" and loc:
            country = "India"

        records.append(
            {
                "title": p.get("title"),
                "company": p.get("company"),
                "location": loc,
                "country": country,
                "work_mode": p.get("work_mode"),
                "provider": p.get("source"),
                "url": p.get("url"),
                "posted_at": p.get("posted_at"),
                "skills": p.get("skills") or [],
            }
        )
    return records


def _build_run_metadata(
    *,
    sample_name: str,
    original_request: str,
    thread_id: str,
    clarification_required: bool,
    questions_asked: list[str],
    answers_provided: dict[str, Any],
    final_state: dict[str, Any],
) -> dict[str, Any]:
    metrics = final_state.get("search_metrics") or {}
    analytics = final_state.get("market_analytics") or {}
    comp = analytics.get("compensation") or {}
    demand = analytics.get("demand") or {}
    skills = analytics.get("skills") or {}

    brief_generated = final_state.get("market_brief") is not None
    limitations = list(final_state.get("broadening_disclosures") or [])
    for err in final_state.get("errors") or []:
        if err not in limitations:
            limitations.append(err)

    return {
        "sample_name": sample_name,
        "original_request": original_request,
        "thread_id": thread_id,
        "execution_timestamp": datetime.now(timezone.utc).isoformat(),
        "clarification_required": clarification_required,
        "questions_asked": questions_asked,
        "answers_provided": answers_provided,
        "search_plan": final_state.get("search_plan"),
        "providers_selected": metrics.get("providers_selected", []),
        "providers_skipped_and_reasons": metrics.get("providers_skipped_and_reasons", {}),
        "total_raw_postings_fetched": metrics.get("total_raw_postings_fetched", 0),
        "irrelevant_postings_excluded": metrics.get("irrelevant_postings_excluded", 0),
        "invalid_postings_excluded": 0,
        "duplicates_removed": metrics.get("duplicates_removed", 0),
        "unique_postings_after_deduplication": metrics.get("unique_postings_after_deduplication", 0),
        "truncated_postings_count": metrics.get("truncated_postings_count", 0),
        "postings_retained_for_analysis": metrics.get("postings_retained_for_analysis", 0),
        "expansion_rounds_used": metrics.get("expansion_rounds_used", 0),
        "compensation_data_availability": {
            "status": comp.get("status", "unavailable"),
            "unavailable_reason": comp.get("unavailable_reason"),
            "postings_with_salary": comp.get("postings_with_salary", 0),
            "postings_without_salary": comp.get("postings_without_salary", 0),
        },
        "market_analytics_summary": {
            "unique_postings": analytics.get("unique_postings", 0),
            "batch_count": analytics.get("batch_count", 1),
            "top_employers": demand.get("top_employers", [])[:5],
            "top_skills": skills.get("top_skills", [])[:10],
        },
        "final_brief_generation_status": "generated" if brief_generated else "not_generated",
        "errors_and_limitations": limitations,
    }


def _save_outputs(
    *,
    out_dir: Path,
    metadata: dict[str, Any],
    final_state: dict[str, Any],
    transcript: dict[str, Any] | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    postings_audit = _format_postings_audit(list(final_state.get("job_postings") or []))
    (out_dir / "postings.json").write_text(
        json.dumps(postings_audit, indent=2), encoding="utf-8"
    )
    if transcript is not None:
        (out_dir / "clarification_transcript.json").write_text(
            json.dumps(transcript, indent=2), encoding="utf-8"
        )

    brief_json = final_state.get("market_brief_json")
    if brief_json:
        (out_dir / "market_brief.json").write_text(brief_json, encoding="utf-8")
    else:
        (out_dir / "market_brief.json").write_text(
            json.dumps(
                {
                    "status": "not_generated",
                    "reason": "Zero geographically relevant postings retrieved.",
                    "errors": final_state.get("errors") or [],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    brief_md = final_state.get("market_brief_markdown")
    if brief_md:
        (out_dir / "market_brief.md").write_text(brief_md, encoding="utf-8")
    else:
        lines = [
            "# Talent Market Scout — Final Market Brief",
            "",
            "**Status**: Not generated (0 geographically relevant postings retrieved).",
            "",
            "## Limitations & Disclosures",
        ]
        for item in metadata.get("errors_and_limitations") or []:
            lines.append(f"- {item}")
        (out_dir / "market_brief.md").write_text("\n".join(lines), encoding="utf-8")


def _invoke_sample_graph(
    *,
    request: str,
    answer_fn: Any = None,
) -> tuple[dict[str, Any], str, bool, list[dict[str, Any]], list[str], dict[str, Any], bool]:
    """Run build_scout_graph() through clarification and search-plan approval interrupts."""
    graph = build_scout_graph(checkpointer=MemorySaver())
    config = create_thread_config()
    thread_id = config["configurable"]["thread_id"]

    result = graph.invoke(create_initial_state(request), config=config)
    transcript_rounds: list[dict[str, Any]] = []
    all_questions: list[str] = []
    all_answers: dict[str, Any] = {}
    clarification_round = 0
    plan_approved = False

    while "__interrupt__" in result and result["__interrupt__"]:
        payload = result["__interrupt__"][0].value
        interrupt_type = payload.get("type") if isinstance(payload, dict) else None

        if interrupt_type == "search_plan_approval":
            plan_approved = True
            result = graph.invoke(
                Command(
                    resume={
                        "action": "approve",
                        "feedback": "Approved automated sample search plan.",
                    }
                ),
                config=config,
            )
            continue

        clarification_round += 1
        questions = list(payload.get("questions") or []) if isinstance(payload, dict) else []
        answers = (
            {q: answer_fn(q) for q in questions}
            if answer_fn is not None
            else {q: q for q in questions}
        )
        all_questions.extend(questions)
        all_answers.update(answers)
        transcript_rounds.append(
            {
                "round": clarification_round,
                "thread_id": thread_id,
                "ambiguity_reasons": list(payload.get("ambiguity_reasons") or []),
                "questions_asked": questions,
                "answers_provided": answers,
            }
        )
        result = graph.invoke(Command(resume=answers), config=config)

    return (
        result,
        thread_id,
        clarification_round > 0,
        transcript_rounds,
        all_questions,
        all_answers,
        plan_approved,
    )


def run_sample_a() -> dict[str, Any]:
    request = "Find Data Analyst jobs in Bangalore, India."
    (
        result,
        thread_id,
        clarification_required,
        _rounds,
        questions_asked,
        answers_provided,
        _plan_approved,
    ) = _invoke_sample_graph(request=request)

    metadata = _build_run_metadata(
        sample_name="Sample Run A - Clear Request",
        original_request=request,
        thread_id=thread_id,
        clarification_required=clarification_required,
        questions_asked=questions_asked,
        answers_provided=answers_provided,
        final_state=result,
    )
    _save_outputs(
        out_dir=SAMPLES_ROOT / "clear_request",
        metadata=metadata,
        final_state=result,
    )
    print(
        "Sample A completed:",
        metadata["final_brief_generation_status"],
        "| retained:",
        metadata["postings_retained_for_analysis"],
    )
    return metadata


def run_sample_b() -> dict[str, Any]:
    request = "Find Engineer jobs in Texas."
    (
        result,
        thread_id,
        clarification_required,
        transcript_rounds,
        all_questions,
        all_answers,
        _plan_approved,
    ) = _invoke_sample_graph(request=request, answer_fn=_answer_for_question)

    transcript = {
        "sample_name": "Sample Run B - Ambiguous Request",
        "original_request": request,
        "thread_id": thread_id,
        "interrupt_occurred": clarification_required,
        "resumed_with_same_thread_id": True,
        "rounds": transcript_rounds,
        "final_clarified_fields": {
            "role": result.get("role"),
            "location": result.get("location"),
            "seniority": result.get("seniority"),
            "is_clear": result.get("is_clear"),
            "clarification_completed": result.get("clarification_completed"),
        },
    }

    metadata = _build_run_metadata(
        sample_name="Sample Run B - Ambiguous Request",
        original_request=request,
        thread_id=thread_id,
        clarification_required=clarification_required,
        questions_asked=all_questions,
        answers_provided=all_answers,
        final_state=result,
    )
    _save_outputs(
        out_dir=SAMPLES_ROOT / "ambiguous_request",
        metadata=metadata,
        final_state=result,
        transcript=transcript,
    )
    print(
        "Sample B completed:",
        metadata["final_brief_generation_status"],
        "| retained:",
        metadata["postings_retained_for_analysis"],
    )
    return metadata


if __name__ == "__main__":
    run_sample_a()
    run_sample_b()
