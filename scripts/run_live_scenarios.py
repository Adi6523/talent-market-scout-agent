"""Live integration runner for 5 research scenarios with multi-round HITL support."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.graph.builder import build_scout_graph, create_thread_config
from app.graph.state import create_initial_state


OUT_ROOT = ROOT_DIR / "live_test_results"


def _predefined_answer(slug: str, question: str) -> str:
    """Return scenario-appropriate clarification answers for live HITL tests."""
    ql = question.lower()
    if slug == "03_ml_engineer_india":
        if any(k in ql for k in ("city", "location", "where", "region", "metro")):
            return "Bangalore, India"
        if any(k in ql for k in ("work mode", "remote", "hybrid", "onsite")):
            return "Hybrid"
        if any(k in ql for k in ("seniority", "level", "experience")):
            return "Mid-Senior"
        return "Bangalore, India"

    if slug == "04_remote_software_engineer_worldwide":
        if any(k in ql for k in ("region", "location", "country", "timezone", "where")):
            return "Worldwide"
        if any(k in ql for k in ("discipline", "specialization", "stack", "role", "type")):
            return "Backend Software Engineer"
        if any(k in ql for k in ("seniority", "level", "experience")):
            return "Senior"
        return "Worldwide"

    if slug == "05_engineer_texas_clarify":
        if any(k in ql for k in ("city", "location", "where", "region", "area", "metro")):
            return "Austin, TX"
        if any(k in ql for k in ("discipline", "type", "specialization", "role", "title", "engineering", "field")):
            return "Software Engineer"
        return "Software Engineer in Austin, TX"

    return "Bangalore, India"


def run_scenario(slug: str, request_text: str) -> dict[str, Any]:
    """Execute one scenario end-to-end, handling multi-round HITL interrupts."""
    graph = build_scout_graph(checkpointer=MemorySaver())
    config = create_thread_config()
    thread_id = config["configurable"]["thread_id"]
    result = graph.invoke(create_initial_state(request_text), config=config)

    clarification_rounds: list[dict[str, Any]] = []
    round_num = 0
    while "__interrupt__" in result and result["__interrupt__"]:
        payload = result["__interrupt__"][0].value
        interrupt_type = payload.get("type") if isinstance(payload, dict) else None

        if interrupt_type == "search_plan_approval":
            result = graph.invoke(
                Command(
                    resume={
                        "action": "approve",
                        "feedback": "Approved automated live scenario search plan.",
                    }
                ),
                config=config,
            )
            continue

        round_num += 1
        questions = list(payload.get("questions") or []) if isinstance(payload, dict) else []
        answers = {q: _predefined_answer(slug, q) for q in questions}
        clarification_rounds.append(
            {
                "round": round_num,
                "thread_id": thread_id,
                "questions": questions,
                "answers": answers,
            }
        )
        result = graph.invoke(Command(resume=answers), config=config)

    metrics = result.get("search_metrics") or {}
    analytics = result.get("market_analytics") or {}
    demand = analytics.get("demand") or {}
    comp = analytics.get("compensation") or {}
    skills = analytics.get("skills") or {}
    history = result.get("search_history") or []
    providers_called = sorted({str(h.get("provider")) for h in history if h.get("provider")})

    summary = {
        "scenario": slug,
        "request": request_text,
        "thread_id": thread_id,
        "clarification_rounds": clarification_rounds,
        "clarified_role": result.get("role"),
        "clarified_location": result.get("location"),
        "providers_selected": metrics.get("providers_selected", []),
        "providers_skipped_and_reasons": metrics.get("providers_skipped_and_reasons", {}),
        "providers_actually_called": providers_called,
        "provider_stats": metrics.get("provider_stats", {}),
        "total_raw_postings_fetched": metrics.get("total_raw_postings_fetched", 0),
        "irrelevant_postings_excluded": metrics.get("irrelevant_postings_excluded", 0),
        "duplicates_removed": metrics.get("duplicates_removed", 0),
        "unique_postings_after_deduplication": metrics.get("unique_postings_after_deduplication", 0),
        "truncated_postings_count": metrics.get("truncated_postings_count", 0),
        "unique_postings_retained": metrics.get("postings_retained_for_analysis", 0),
        "geographic_breakdown": demand.get("geographic_breakdown", {}),
        "country_distribution": demand.get("country_distribution", {}),
        "location_distribution": demand.get("location_distribution", {}),
        "predicted_salary_count": comp.get("predicted_count", 0),
        "employer_disclosed_salary_count": comp.get("disclosed_count", 0),
        "compensation_status": comp.get("status", "unavailable"),
        "salary_segment": comp.get("salary_segment"),
        "segmented_compensation": comp.get("segmented_compensation", {}),
        "description_availability": {
            "with_description": skills.get("postings_with_description", 0),
            "missing_description": skills.get("missing_description_count", 0),
        },
        "top_skills": skills.get("top_skills", [])[:8],
        "final_brief_generated": result.get("market_brief") is not None,
        "errors": result.get("errors", []),
    }

    scen_dir = OUT_ROOT / slug
    scen_dir.mkdir(parents=True, exist_ok=True)
    (scen_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if result.get("market_brief_json"):
        (scen_dir / "market_brief.json").write_text(result["market_brief_json"], encoding="utf-8")
    if result.get("market_brief_markdown"):
        (scen_dir / "market_brief.md").write_text(result["market_brief_markdown"], encoding="utf-8")

    print(
        f"[{slug}] clarify_rounds={len(clarification_rounds)} | called={providers_called} "
        f"| retained={summary['unique_postings_retained']} | geo={summary['geographic_breakdown']} "
        f"| brief={summary['final_brief_generated']}"
    )
    return summary


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    scenarios = [
        ("01_data_analyst_bangalore", "Find Data Analyst jobs in Bangalore, India."),
        ("02_python_developer_pune", "Find Python Developer jobs in Pune, India."),
        ("03_ml_engineer_india", "Find Machine Learning Engineer jobs in India."),
        ("04_remote_software_engineer_worldwide", "Find Remote Software Engineer jobs worldwide."),
        ("05_engineer_texas_clarify", "Find Engineer jobs in Texas."),
    ]
    all_summaries = []
    for idx, (slug, req) in enumerate(scenarios):
        if idx > 0:
            time.sleep(5.0)
        all_summaries.append(run_scenario(slug, req))

    (OUT_ROOT / "all_scenarios_summary.json").write_text(
        json.dumps(all_summaries, indent=2), encoding="utf-8"
    )
    print("ALL_DONE")


if __name__ == "__main__":
    main()
