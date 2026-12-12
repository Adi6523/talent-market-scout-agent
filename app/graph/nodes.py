"""LangGraph node implementations for intake, clarity assessment, and HITL clarification."""

from __future__ import annotations

from typing import Any, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from app.graph.state import AgentState
from app.llm.gemini import get_gemini_llm
from app.schemas.analytics import MarketAnalytics
from app.schemas.hiring_request import ClarityAssessment, HiringRequest
from app.schemas.search_plan import SearchPlan
from app.services.analytics import analyze_market
from app.services.arbeitnow_provider import ArbeitnowJobsProvider
from app.services.jobs_provider import JobPosting, JobsProvider
from app.services.market_brief import generate_market_brief
from app.services.orchestrator import execute_search_plan, select_providers
from app.services.youth4work_provider import Youth4workJobsProvider


_INTAKE_SYSTEM_PROMPT = """You are a senior talent acquisition data extractor.
Extract structured hiring details from the user's request.

Rules:
- Populate role, location, seniority, work_mode, currency, and additional_details ONLY when explicitly stated or unambiguously present in the request.
- Do NOT invent, guess, or infer missing information.
- Leave any unstated field as null/None.
- Keep extracted values concise and faithful to the user's phrasing."""

_CLARITY_SYSTEM_PROMPT = """You are a senior talent market scout evaluating whether a hiring request is clear enough to run a market search.

Rules:
1. Role and location are the primary required search dimensions.
2. Missing optional information (seniority, work_mode, currency) must NOT automatically make a request ambiguous.
3. Do NOT ask about seniority unless the user's request makes seniority materially necessary to disambiguate the search.
4. Mark is_clear=True when both role and location are specific enough for a market search (e.g., "Data Analyst, Bangalore" -> is_clear=True, clarifying_questions=[]).
5. Mark is_clear=False when the role is overly broad/generic (e.g., "Engineer" without discipline/specialization), the location is missing or overly broad, or critical search context is ambiguous (e.g., "Engineer, Texas" -> is_clear=False).
6. If prior clarification answers are provided, treat already-resolved fields as settled and ONLY ask follow-up questions for remaining unresolved mandatory fields (role or location).
7. When is_clear=False, generate between 1 and 3 targeted, non-redundant clarifying questions. Never generate more than 3 questions.
8. When is_clear=True, ambiguity_reasons and clarifying_questions MUST be empty lists."""


def _resolve_llm(llm: Optional[BaseChatModel]) -> BaseChatModel:
    """Return the provided LLM or lazily initialize the configured Gemini model."""
    return llm if llm is not None else get_gemini_llm()


def intake_node(
    state: AgentState,
    llm: Optional[BaseChatModel] = None,
) -> dict[str, Any]:
    """Extract structured hiring fields from the user's original request.

    Args:
        state: Current graph state containing `original_request`.
        llm: Optional BaseChatModel for dependency injection in tests.

    Returns:
        Partial state update with extracted role, location, seniority, work_mode,
        and currency (preserving missing fields as None).
    """
    original_request = (state.get("original_request") or "").strip()
    errors = list(state.get("errors") or [])

    if not original_request:
        errors.append("intake_node: original_request is empty.")
        return {
            "role": None,
            "location": None,
            "seniority": None,
            "work_mode": None,
            "currency": None,
            "errors": errors,
        }

    try:
        model = _resolve_llm(llm)
        structured_llm = model.with_structured_output(HiringRequest)
        extracted: HiringRequest = structured_llm.invoke(
            [
                SystemMessage(content=_INTAKE_SYSTEM_PROMPT),
                HumanMessage(content=f"Hiring request: {original_request}"),
            ]
        )
        return {
            "role": extracted.role,
            "location": extracted.location,
            "seniority": extracted.seniority,
            "work_mode": extracted.work_mode,
            "currency": extracted.currency,
            "errors": errors,
        }
    except Exception as exc:
        errors.append(f"intake_node failed: {exc}")
        return {
            "role": None,
            "location": None,
            "seniority": None,
            "work_mode": None,
            "currency": None,
            "errors": errors,
        }


def assess_clarity_node(
    state: AgentState,
    llm: Optional[BaseChatModel] = None,
) -> dict[str, Any]:
    """Assess whether the hiring request is clear or requires user clarification.

    Args:
        state: Current graph state with original_request and extracted fields.
        llm: Optional BaseChatModel for dependency injection in tests.

    Returns:
        Partial state update with `is_clear`, `ambiguity_reasons`, and
        `clarifying_questions`.
    """
    errors = list(state.get("errors") or [])
    original_request = (state.get("original_request") or "").strip()

    if not original_request:
        errors.append("assess_clarity_node: original_request is empty.")
        return {
            "is_clear": False,
            "ambiguity_reasons": ["No hiring request was provided."],
            "clarifying_questions": [
                "What specific role and location are you hiring for?"
            ],
            "errors": errors,
        }

    prior_answers = state.get("clarification_answers") or {}
    summary = (
        f"Original request: {original_request}\n"
        f"Extracted role: {state.get('role')}\n"
        f"Extracted location: {state.get('location')}\n"
        f"Extracted seniority: {state.get('seniority')}\n"
        f"Extracted work_mode: {state.get('work_mode')}\n"
        f"Extracted currency: {state.get('currency')}\n"
        f"Previous clarification answers: {prior_answers if prior_answers else 'None'}"
    )

    try:
        model = _resolve_llm(llm)
        structured_llm = model.with_structured_output(ClarityAssessment)
        assessment: ClarityAssessment = structured_llm.invoke(
            [
                SystemMessage(content=_CLARITY_SYSTEM_PROMPT),
                HumanMessage(content=summary),
            ]
        )
        return {
            "is_clear": assessment.is_clear,
            "ambiguity_reasons": assessment.ambiguity_reasons,
            "clarifying_questions": assessment.clarifying_questions[:3],
            "errors": errors,
        }
    except Exception as exc:
        errors.append(f"assess_clarity_node failed: {exc}")
        return {
            "is_clear": False,
            "ambiguity_reasons": ["Unable to verify request clarity automatically."],
            "clarifying_questions": [
                "Could you specify the exact role title and target location?"
            ],
            "errors": errors,
        }


def _clean_answer(value: Any) -> Optional[str]:
    """Normalize a single answer value to a stripped non-empty string or None."""
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else None
    text = str(value).strip()
    return text if text else None


def _extract_field_updates(
    state: AgentState,
    answers_dict: dict[str, Any],
) -> dict[str, Optional[str]]:
    """Map clarification answers to role, location, and seniority updates when provided."""
    updates: dict[str, Optional[str]] = {}

    normalized_keys = {str(k).strip().lower(): v for k, v in answers_dict.items()}

    for field in ("role", "location", "seniority"):
        if field in normalized_keys:
            cleaned = _clean_answer(normalized_keys[field])
            if cleaned is not None:
                updates[field] = cleaned

    for key, raw_val in answers_dict.items():
        cleaned = _clean_answer(raw_val)
        if cleaned is None:
            continue
        key_lower = str(key).strip().lower()
        if "location" not in updates and any(
            kw in key_lower for kw in ("location", "city", "region", "state", "country", "where", "based in")
        ):
            updates["location"] = cleaned
        elif "seniority" not in updates and any(
            kw in key_lower for kw in ("seniority", "level", "experience")
        ):
            updates["seniority"] = cleaned
        elif "role" not in updates and any(
            kw in key_lower
            for kw in ("role", "title", "engineer", "discipline", "specialization", "function", "position")
        ):
            updates["role"] = cleaned

    return updates


def clarification_node(state: AgentState) -> dict[str, Any]:
    """Pause graph execution via LangGraph interrupt() and apply resumed user answers.

    Important LangGraph interrupt semantics:
    - No external side effects are performed before `interrupt()`.
    - When resumed with `Command(resume=...)`, this node re-executes from its start
      and `interrupt()` returns the resumed payload instead of pausing again.
    - No reliance on local variables surviving across interruption.
    """
    questions = list(state.get("clarifying_questions") or [])

    interrupt_payload = {
        "type": "clarification_request",
        "questions": questions,
        "ambiguity_reasons": list(state.get("ambiguity_reasons") or []),
        "current_details": {
            "role": state.get("role"),
            "location": state.get("location"),
            "seniority": state.get("seniority"),
        },
    }

    resumed_value = interrupt(interrupt_payload)

    answers_dict: dict[str, Any] = {}
    if isinstance(resumed_value, dict):
        answers_dict = {str(k): v for k, v in resumed_value.items()}
    elif isinstance(resumed_value, list):
        for idx, answer in enumerate(resumed_value):
            key = questions[idx] if idx < len(questions) else f"question_{idx + 1}"
            answers_dict[key] = answer
    elif resumed_value is not None:
        key = questions[0] if questions else "response"
        answers_dict[key] = resumed_value

    merged_answers = dict(state.get("clarification_answers") or {})
    merged_answers.update(answers_dict)

    field_updates = _extract_field_updates(state, answers_dict)
    attempts = int(state.get("clarification_attempts") or 0) + 1

    result: dict[str, Any] = {
        "clarification_answers": merged_answers,
        "clarification_completed": True,
        "clarification_attempts": attempts,
    }
    result.update(field_updates)
    return result


_SEARCH_PLAN_SYSTEM_PROMPT = """You are a senior talent market search strategist.
Create a structured SearchPlan for a clarified hiring request.

Rules:
1. Preserve original_role and original_location faithfully.
2. Provide 2-4 semantically equivalent title_variations (starting with original_role).
3. Keep location_variations starting with the initial target city/location; include broader/remote alternatives ONLY for Round 2 expansion.
4. Select appropriate providers from ['youth4work', 'arbeitnow'] based on geography:
   - Youth4work covers Indian jobs and remote listings.
   - Arbeitnow covers European, UK, and remote tech listings (do NOT assume Arbeitnow has Indian onsite jobs).
5. Never invent job postings, companies, or salary statistics."""


def search_planning_node(
    state: AgentState,
    llm: Optional[BaseChatModel] = None,
) -> dict[str, Any]:
    """Generate a structured SearchPlan using Gemini before querying job providers."""
    role = (state.get("role") or state.get("original_request") or "").strip()
    location = (state.get("location") or "Remote").strip()
    errors = list(state.get("errors") or [])

    fallback_plan = SearchPlan(
        original_role=role,
        original_location=location,
        title_variations=[role] if role else [],
        location_variations=[location] if location else [],
        seniority=state.get("seniority"),
        work_mode=state.get("work_mode"),
        search_queries=[role] if role else [],
        selected_providers=["youth4work", "arbeitnow"],
    )

    try:
        model = _resolve_llm(llm)
        structured_llm = model.with_structured_output(SearchPlan)
        plan: SearchPlan = structured_llm.invoke(
            [
                SystemMessage(content=_SEARCH_PLAN_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"Original request: {state.get('original_request')}\n"
                        f"Role: {role}\n"
                        f"Location: {location}\n"
                        f"Seniority: {state.get('seniority')}\n"
                        f"Work mode: {state.get('work_mode')}"
                    )
                ),
            ]
        )
        return {"search_plan": plan.model_dump(), "errors": errors}
    except Exception as exc:
        errors.append(f"search_planning_node fallback used: {exc}")
        return {"search_plan": fallback_plan.model_dump(), "errors": errors}


def execute_search_node(
    state: AgentState,
    providers: Optional[dict[str, JobsProvider]] = None,
) -> dict[str, Any]:
    """Execute the SearchPlan across providers with controlled expansion and deduplication."""
    active_providers = providers or {
        "youth4work": Youth4workJobsProvider(),
        "arbeitnow": ArbeitnowJobsProvider(),
    }
    errors = list(state.get("errors") or [])

    raw_plan = state.get("search_plan")
    if isinstance(raw_plan, dict):
        plan = SearchPlan.model_validate(raw_plan)
    else:
        selected, _ = select_providers(
            location=state.get("location") or "",
            work_mode=state.get("work_mode"),
            available_providers=active_providers,
        )
        plan = SearchPlan(
            original_role=(state.get("role") or "").strip(),
            original_location=(state.get("location") or "Remote").strip(),
            selected_providers=selected,
        )

    outcome = execute_search_plan(plan, active_providers, max_expansion_rounds=2)
    errors.extend(outcome.provider_errors)

    search_metrics = {
        "total_raw_postings_fetched": outcome.total_raw_postings_fetched,
        "irrelevant_postings_excluded": outcome.irrelevant_postings_excluded,
        "duplicates_removed": outcome.duplicate_count,
        "unique_postings_after_deduplication": outcome.unique_postings_after_deduplication,
        "truncated_postings_count": outcome.truncated_postings_count,
        "postings_retained_for_analysis": len(outcome.postings),
        "expansion_rounds_used": outcome.expansion_rounds_used,
        "providers_selected": outcome.providers_selected,
        "providers_skipped_and_reasons": outcome.providers_skipped_and_reasons,
    }

    return {
        "job_postings": [p.model_dump() for p in outcome.postings],
        "duplicate_count": outcome.duplicate_count,
        "search_history": outcome.search_history,
        "expansion_rounds_used": outcome.expansion_rounds_used,
        "broadening_disclosures": outcome.broadening_disclosures,
        "search_metrics": search_metrics,
        "errors": errors,
    }


def analyze_market_node(
    state: AgentState,
    llm: Optional[BaseChatModel] = None,
) -> dict[str, Any]:
    """Run Demand, Compensation, and Skills analysis with optional Gemini skill extraction."""
    raw_postings = state.get("job_postings") or []
    errors = list(state.get("errors") or [])

    parsed_postings: list[JobPosting] = []
    for item in raw_postings:
        try:
            if isinstance(item, JobPosting):
                parsed_postings.append(item)
            elif isinstance(item, dict):
                parsed_postings.append(JobPosting.model_validate(item))
        except Exception as exc:
            errors.append(f"analyze_market_node skipped malformed posting: {exc}")

    resolved_llm = llm
    if resolved_llm is None and any((p.description or "").strip() for p in parsed_postings):
        try:
            resolved_llm = _resolve_llm(None)
        except Exception as exc:
            errors.append(f"analyze_market_node LLM unavailable, using deterministic skills: {exc}")
            resolved_llm = None

    analytics = analyze_market(parsed_postings, llm=resolved_llm, errors=errors)
    return {
        "market_analytics": analytics.model_dump(),
        "errors": errors,
    }


def generate_market_brief_node(
    state: AgentState,
    llm: Optional[BaseChatModel] = None,
) -> dict[str, Any]:
    """Generate and validate the final MarketBrief from AgentState analytics."""
    errors = list(state.get("errors") or [])
    raw_analytics = state.get("market_analytics")

    if not isinstance(raw_analytics, dict):
        errors.append("generate_market_brief_node skipped: market_analytics is missing.")
        return {
            "market_brief": None,
            "market_brief_json": None,
            "market_brief_markdown": None,
            "errors": errors,
        }

    try:
        analytics = MarketAnalytics.model_validate(raw_analytics)
    except Exception as exc:
        errors.append(f"generate_market_brief_node invalid market_analytics: {exc}")
        return {
            "market_brief": None,
            "market_brief_json": None,
            "market_brief_markdown": None,
            "errors": errors,
        }

    if analytics.unique_postings == 0:
        errors.append("generate_market_brief skipped: 0 unique job postings were retrieved.")
        return {
            "market_brief": None,
            "market_brief_json": None,
            "market_brief_markdown": None,
            "errors": errors,
        }

    try:
        resolved_llm = _resolve_llm(llm)
    except Exception as exc:
        errors.append(f"generate_market_brief_node LLM unavailable: {exc}")
        return {
            "market_brief": None,
            "market_brief_json": None,
            "market_brief_markdown": None,
            "errors": errors,
        }

    brief, json_str, md_str, updated_errors = generate_market_brief(
        original_request=state.get("original_request") or "",
        search_plan=state.get("search_plan"),
        analytics=analytics,
        llm=resolved_llm,
        clarifying_questions=list(state.get("clarifying_questions") or []),
        clarification_answers=dict(state.get("clarification_answers") or {}),
        broadening_disclosures=list(state.get("broadening_disclosures") or []),
        prior_errors=errors,
    )
    return {
        "market_brief": brief.model_dump() if brief is not None else None,
        "market_brief_json": json_str,
        "market_brief_markdown": md_str,
        "errors": updated_errors,
    }
