"""LangGraph node implementations for intake, clarity assessment, and HITL clarification."""

from __future__ import annotations

import json
import re
import uuid
from typing import Any, Optional, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.types import interrupt
from pydantic import ValidationError

from app.graph.state import AgentState
from app.llm.provider_manager import get_llm_with_failover
from app.schemas.analytics import MarketAnalytics
from app.schemas.hiring_request import ClarityAssessment, HiringRequest
from app.schemas.search_plan import SearchPlan
from app.services.analytics import analyze_market
from app.services.deduplication import deduplicate_postings
from app.services.jobs_provider import JobPosting, JobsProvider
from app.services.market_brief import generate_market_brief
from app.services.orchestrator import (
    _detect_geography,
    build_configured_providers,
    evaluate_posting_relevance,
    execute_search_plan,
    get_meaningful_role_variants,
    select_providers,
)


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
    """Return the provided LLM or lazily initialize the multi-provider failover LLM."""
    return llm if llm is not None else get_llm_with_failover()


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
        category, sanitized = _sanitize_llm_error(exc)
        if category == "rate_limit_429":
            errors.append(
                "intake_node fallback used (rate_limit_429): Gemini API quota or rate limit reached."
            )
        else:
            errors.append(f"intake_node failed ({category}): {sanitized}")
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
        category, sanitized = _sanitize_llm_error(exc)
        if category == "rate_limit_429":
            errors.append(
                "assess_clarity_node fallback used (rate_limit_429): Gemini API quota or rate limit reached."
            )
        else:
            errors.append(f"assess_clarity_node failed ({category}): {sanitized}")
        has_core_fields = bool(
            str(state.get("role") or "").strip()
            and str(state.get("location") or "").strip()
        )
        if has_core_fields:
            return {
                "is_clear": True,
                "ambiguity_reasons": [],
                "clarifying_questions": [],
                "errors": errors,
            }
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


_ROLE_HINT_WORDS = (
    "engineer",
    "developer",
    "analyst",
    "scientist",
    "architect",
    "manager",
    "designer",
    "consultant",
    "specialist",
    "lead",
    "intern",
    "director",
    "recruiter",
    "administrator",
    "technician",
    "devops",
    "sre",
)


def _split_combined_role_location(text: str) -> Optional[tuple[str, str]]:
    """Extract (role, location) from combined answers like 'Software Engineer, Austin, Texas.'."""
    cleaned = text.strip().rstrip(".")
    if not cleaned:
        return None

    in_match = re.match(r"^(.+?)\s+(?:in|at)\s+(.+)$", cleaned, flags=re.IGNORECASE)
    if in_match:
        left = in_match.group(1).strip(" ,.")
        right = in_match.group(2).strip(" ,.")
        if left and right and any(w in left.lower() for w in _ROLE_HINT_WORDS):
            return left, right

    parts = [p.strip() for p in cleaned.split(",") if p.strip()]
    if len(parts) >= 3 and any(w in parts[0].lower() for w in _ROLE_HINT_WORDS):
        return parts[0], ", ".join(parts[1:])
    if len(parts) == 2 and any(w in parts[0].lower() for w in _ROLE_HINT_WORDS) and not any(
        w in parts[1].lower() for w in _ROLE_HINT_WORDS
    ):
        return parts[0], parts[1]

    return None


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
        combined = _split_combined_role_location(cleaned)
        if combined is not None:
            comb_role, comb_loc = combined
            updates.setdefault("role", comb_role)
            updates.setdefault("location", comb_loc)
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

    asked_history = list(state.get("clarification_questions_asked") or [])
    for q in questions:
        q_clean = str(q).strip()
        if q_clean and q_clean not in asked_history:
            asked_history.append(q_clean)

    field_updates = _extract_field_updates(state, answers_dict)
    attempts = int(state.get("clarification_attempts") or 0) + 1

    result: dict[str, Any] = {
        "clarification_answers": merged_answers,
        "clarification_questions_asked": asked_history,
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
        category, sanitized = _sanitize_llm_error(exc)
        if category == "rate_limit_429":
            errors.append(
                "search_planning_node fallback used (rate_limit_429): "
                "Gemini API daily quota or rate limit reached; proceeding with deterministic search plan."
            )
        else:
            errors.append(f"search_planning_node fallback used ({category}): {sanitized}")
        return {"search_plan": fallback_plan.model_dump(), "errors": errors}


_MODIFIABLE_PLAN_FIELDS = frozenset(SearchPlan.model_fields.keys())


_COUNTRY_NAME_PATTERNS: list[tuple[str, str]] = [
    (r"\bindia\b", "India"),
    (r"\b(?:united states|united states of america|usa|u\.s\.a\.|u\.s\.)\b", "United States"),
    (r"\b(?:united kingdom|great britain|england|scotland|wales|u\.k\.|uk)\b", "United Kingdom"),
    (r"\bcanada\b", "Canada"),
    (r"\b(?:germany|deutschland)\b", "Germany"),
    (r"\baustralia\b", "Australia"),
    (r"\bsingapore\b", "Singapore"),
    (r"\bfrance\b", "France"),
    (r"\bnetherlands\b", "Netherlands"),
    (r"\b(?:worldwide|global)\b", "Worldwide"),
]

_COUNTRY_ABBREV_MAP: dict[str, str] = {
    "in": "India",
    "ind": "India",
    "us": "United States",
    "usa": "United States",
    "uk": "United Kingdom",
    "gb": "United Kingdom",
    "gbr": "United Kingdom",
    "de": "Germany",
    "deu": "Germany",
    "au": "Australia",
    "aus": "Australia",
    "sg": "Singapore",
    "sgp": "Singapore",
    "fr": "France",
    "nl": "Netherlands",
}

_US_STATE_ABBREVS = frozenset({"tx", "ny", "ca", "wa", "ma", "il", "fl", "ga", "nc", "va", "co", "az"})
_UNAMBIGUOUS_INDIA_CITIES = frozenset(
    {"bangalore", "bengaluru", "pune", "mumbai", "new delhi", "delhi", "chennai", "kolkata", "gurugram", "gurgaon", "noida"}
)
_UNAMBIGUOUS_US_REGIONS = frozenset(
    {"texas", "california", "new york city", "nyc", "seattle", "san francisco", "austin", "chicago", "boston"}
)
_AMBIGUOUS_LOCATION_TOKENS = frozenset({"london", "cambridge", "georgia", "springfield", "hyderabad", "remote", "apac", "emea"})


def _infer_country_from_location(location: str) -> Optional[str]:
    """Best-effort country inference from location text without guessing ambiguous places."""
    raw = (location or "").strip()
    if not raw:
        return None
    loc_lower = raw.lower()

    # 1. Explicit country name / standard acronym anywhere with word boundaries
    for pattern, country_name in _COUNTRY_NAME_PATTERNS:
        if re.search(pattern, loc_lower):
            return country_name

    # 2. Comma-separated trailing country/state code (e.g. "Pune, IN", "Austin, TX", "Berlin, DE")
    parts = [p.strip().lower() for p in raw.split(",") if p.strip()]
    if len(parts) >= 2:
        last_token = parts[-1].rstrip(".")
        if last_token in _COUNTRY_ABBREV_MAP:
            return _COUNTRY_ABBREV_MAP[last_token]
        if last_token in _US_STATE_ABBREVS:
            return "United States"

    # 3. Single-token country abbreviation (e.g. "US", "UK", "IN")
    normalized_single = loc_lower.rstrip(".")
    if normalized_single in _COUNTRY_ABBREV_MAP:
        return _COUNTRY_ABBREV_MAP[normalized_single]

    # 4. Reject known ambiguous standalone locations (e.g. "London", "Georgia", "Remote", "APAC")
    if normalized_single in _AMBIGUOUS_LOCATION_TOKENS:
        return None

    # 5. Unambiguous city/state names when no conflicting qualifier exists
    if any(re.search(rf"\b{re.escape(city)}\b", loc_lower) for city in _UNAMBIGUOUS_INDIA_CITIES):
        return "India"
    if any(re.search(rf"\b{re.escape(region)}\b", loc_lower) for region in _UNAMBIGUOUS_US_REGIONS):
        return "United States"

    return None


def _build_search_plan_review(state: AgentState, plan: SearchPlan) -> dict[str, Any]:
    """Build the structured search-plan summary presented to the user for approval."""
    explicit_country = _clean_answer(plan.country)
    resolved_country = explicit_country or _infer_country_from_location(plan.original_location)
    return {
        "target_role": plan.original_role,
        "location": plan.original_location,
        "country": resolved_country,
        "seniority": plan.seniority if plan.seniority is not None else state.get("seniority"),
        "work_mode": plan.work_mode if plan.work_mode is not None else state.get("work_mode"),
        "currency": state.get("currency"),
        "search_keywords": list(plan.search_queries or ([plan.original_role] if plan.original_role else [])),
        "title_variations": list(plan.title_variations),
        "location_variations": list(plan.location_variations),
        "selected_providers": list(plan.selected_providers),
        "search_filters": {
            "job_type": plan.job_type,
            "date_range": plan.date_range,
            "work_mode": plan.work_mode if plan.work_mode is not None else state.get("work_mode"),
        },
        "maximum_results": plan.target_posting_count,
        "planned_expansion_strategy": plan.expansion_strategy,
    }


def _parse_approval_response(
    resumed_value: Any,
    current_plan: SearchPlan,
) -> tuple[str, Optional[SearchPlan], Optional[str]]:
    """Parse and validate user response for search-plan approval.

    Returns:
        Tuple of (status, updated_plan_or_none, feedback_message).
        status is one of: "approved", "modified", "rejected", "invalid".
    """
    if isinstance(resumed_value, str):
        action = resumed_value.strip().lower()
        if action in ("approve", "approved", "yes", "y", "ok", "confirm"):
            return "approved", current_plan, None
        if action in ("reject", "rejected", "no", "n", "cancel", "abort"):
            return "rejected", None, "Search plan rejected by user."
        return (
            "invalid",
            None,
            f"Unsupported approval action '{resumed_value}'. Expected 'approve', 'modify', or 'reject'.",
        )

    if not isinstance(resumed_value, dict) or not resumed_value:
        return (
            "invalid",
            None,
            "Invalid approval response: expected a non-empty dict with 'action' ('approve', 'modify', or 'reject').",
        )

    raw_action = resumed_value.get("action")
    if raw_action is None and resumed_value.get("approved") is True:
        raw_action = "approve"
    action = str(raw_action).strip().lower() if raw_action is not None else ""
    feedback = _clean_answer(resumed_value.get("feedback") or resumed_value.get("reason"))

    if action in ("approve", "approved"):
        return "approved", current_plan, feedback

    if action in ("reject", "rejected", "cancel", "abort"):
        return "rejected", None, feedback or "Search plan rejected by user."

    if action in ("modify", "modified", "edit", "update"):
        raw_mods = resumed_value.get("modifications")
        if raw_mods is None:
            raw_mods = resumed_value.get("plan")
        if raw_mods is None:
            inline_mods = {
                k: v for k, v in resumed_value.items() if k not in ("action", "feedback", "reason")
            }
            raw_mods = inline_mods if inline_mods else None

        if not isinstance(raw_mods, dict) or not raw_mods:
            return (
                "invalid",
                None,
                "Modification action requires a non-empty 'modifications' dictionary.",
            )

        unknown_fields = set(raw_mods.keys()) - _MODIFIABLE_PLAN_FIELDS
        if unknown_fields:
            return (
                "invalid",
                None,
                f"Unknown search plan fields in modifications: {sorted(unknown_fields)}.",
            )

        merged_plan_data = current_plan.model_dump()
        merged_plan_data.update(raw_mods)
        try:
            updated_plan = SearchPlan.model_validate(merged_plan_data)
        except ValidationError as exc:
            return (
                "invalid",
                None,
                f"Invalid search plan modification: {exc}",
            )

        if not updated_plan.original_role.strip() or not updated_plan.original_location.strip():
            return (
                "invalid",
                None,
                "Modified search plan must retain non-empty original_role and original_location.",
            )

        return (
            "modified",
            updated_plan,
            feedback or "Search plan updated; please review and approve.",
        )

    return (
        "invalid",
        None,
        f"Unsupported approval action '{raw_action}'. Expected 'approve', 'modify', or 'reject'.",
    )


def search_plan_approval_node(state: AgentState) -> dict[str, Any]:
    """Pause via LangGraph interrupt() so the user can approve, modify, or reject the SearchPlan."""
    raw_plan = state.get("search_plan")
    current_plan = SearchPlan.model_validate(raw_plan) if isinstance(raw_plan, dict) else SearchPlan(
        original_role=(state.get("role") or "").strip() or "Unknown Role",
        original_location=(state.get("location") or "").strip() or "Remote",
    )

    prior_status = state.get("search_plan_approval_status")
    attempts = int(state.get("approval_attempts") or 0)

    interrupt_payload = {
        "type": "search_plan_approval",
        "status": prior_status or "pending",
        "approval_attempts": attempts,
        "validation_error": (
            state.get("approval_feedback") if prior_status == "invalid" else None
        ),
        "search_plan_review": _build_search_plan_review(state, current_plan),
        "search_plan": current_plan.model_dump(),
        "allowed_actions": ["approve", "modify", "reject"],
    }

    resumed_value = interrupt(interrupt_payload)
    status, updated_plan, feedback = _parse_approval_response(resumed_value, current_plan)
    next_attempts = attempts + 1

    if status == "approved":
        approved_dict = (updated_plan or current_plan).model_dump()
        return {
            "search_plan": approved_dict,
            "approved_search_plan": approved_dict,
            "search_plan_approval_status": "approved",
            "approval_feedback": feedback,
            "approval_attempts": next_attempts,
        }

    if status == "modified" and updated_plan is not None:
        updated_dict = updated_plan.model_dump()
        return {
            "search_plan": updated_dict,
            "approved_search_plan": None,
            "search_plan_approval_status": "modified",
            "approval_feedback": feedback,
            "approval_attempts": next_attempts,
        }

    if status == "rejected":
        return {
            "approved_search_plan": None,
            "search_plan_approval_status": "rejected",
            "approval_feedback": feedback or "Search plan rejected by user.",
            "approval_attempts": next_attempts,
        }

    return {
        "approved_search_plan": None,
        "search_plan_approval_status": "invalid",
        "approval_feedback": feedback or "Invalid search-plan approval response.",
        "approval_attempts": next_attempts,
    }


def execute_search_node(
    state: AgentState,
    providers: Optional[dict[str, JobsProvider]] = None,
) -> dict[str, Any]:
    """Execute the SearchPlan across providers with controlled expansion and deduplication."""
    unconfigured_reasons: dict[str, str] = {}
    if providers is not None:
        active_providers = providers
    else:
        active_providers, unconfigured_reasons = build_configured_providers()
    errors = list(state.get("errors") or [])

    raw_plan = state.get("approved_search_plan") or state.get("search_plan")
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
    combined_skipped = {**unconfigured_reasons, **outcome.providers_skipped_and_reasons}
    combined_execution_status = {
        **{p_name: "skipped" for p_name in unconfigured_reasons},
        **outcome.provider_execution_status,
    }
    combined_disclosures = list(outcome.broadening_disclosures)
    for p_name, reason in unconfigured_reasons.items():
        combined_disclosures.append(f"Unconfigured provider '{p_name}': {reason}")

    search_metrics = {
        "total_raw_postings_fetched": outcome.total_raw_postings_fetched,
        "irrelevant_postings_excluded": outcome.irrelevant_postings_excluded,
        "rejection_reasons": outcome.rejection_reasons,
        "duplicates_removed": outcome.duplicate_count,
        "unique_postings_after_deduplication": outcome.unique_postings_after_deduplication,
        "truncated_postings_count": outcome.truncated_postings_count,
        "postings_retained_for_analysis": len(outcome.postings),
        "expansion_rounds_used": outcome.expansion_rounds_used,
        "providers_selected": outcome.providers_selected,
        "providers_skipped_and_reasons": combined_skipped,
        "providers_remote_fallback": outcome.providers_remote_fallback,
        "provider_execution_status": combined_execution_status,
        "provider_stats": outcome.provider_stats,
    }

    return {
        "job_postings": [p.model_dump() for p in outcome.postings],
        "duplicate_count": outcome.duplicate_count,
        "search_history": outcome.search_history,
        "expansion_rounds_used": outcome.expansion_rounds_used,
        "broadening_disclosures": combined_disclosures,
        "search_metrics": search_metrics,
        "errors": errors,
    }


def _resolve_active_providers_and_plan(
    state: AgentState,
    providers: Optional[dict[str, JobsProvider]],
) -> tuple[dict[str, JobsProvider], dict[str, str], SearchPlan]:
    """Resolve configured/injected providers and the active SearchPlan."""
    unconfigured_reasons: dict[str, str] = {}
    if providers is not None:
        active_providers = providers
    else:
        active_providers, unconfigured_reasons = build_configured_providers()

    raw_plan = state.get("approved_search_plan") or state.get("search_plan")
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
    return active_providers, unconfigured_reasons, plan


def _executed_search_keys(history: list[dict[str, Any]]) -> set[tuple[str, str, str, Optional[str]]]:
    """Build deduplication keys for already-executed provider search queries."""
    keys: set[tuple[str, str, str, Optional[str]]] = set()
    for entry in history:
        p = str(entry.get("provider") or "").strip()
        r = str(entry.get("role") or "").strip().lower()
        loc = str(entry.get("location") or "").strip().lower()
        wm = entry.get("work_mode")
        if p:
            keys.add((p, r, loc, wm))
    return keys


def _queue_calls_for_batch(
    *,
    round_num: int,
    role_query: str,
    loc_query: str,
    provider_names: list[str],
    plan: SearchPlan,
    executed_keys: set[tuple[str, str, str, Optional[str]]],
    work_mode_override: Optional[str] = None,
    is_broadened: bool = False,
    reason: str = "",
) -> list[dict[str, Any]]:
    """Build non-duplicate pending search tool-call descriptors for one batch."""
    effective_mode = work_mode_override or plan.work_mode
    calls: list[dict[str, Any]] = []
    for prov_name in provider_names:
        key = (
            prov_name,
            role_query.strip().lower(),
            loc_query.strip().lower(),
            effective_mode,
        )
        if key in executed_keys:
            continue
        executed_keys.add(key)
        calls.append(
            {
                "round": round_num,
                "provider": prov_name,
                "role": role_query,
                "location": loc_query,
                "seniority": plan.seniority,
                "work_mode": effective_mode,
                "limit": max(plan.target_posting_count, 20),
                "is_broadened": is_broadened,
                "reason": reason,
            }
        )
    return calls


def prepare_search_node(
    state: AgentState,
    providers: Optional[dict[str, JobsProvider]] = None,
) -> dict[str, Any]:
    """Initialize Round 0 search calls and provider diagnostics before ToolNode execution."""
    active_providers, unconfigured_reasons, plan = _resolve_active_providers_and_plan(state, providers)
    selected_providers, skipped_providers = select_providers(
        location=plan.original_location,
        work_mode=plan.work_mode,
        available_providers=active_providers,
        planned_providers=plan.selected_providers,
    )
    initial_loc = (
        plan.location_variations[0] if plan.location_variations else plan.original_location
    )
    executed_keys = _executed_search_keys(list(state.get("search_history") or []))
    pending_calls = _queue_calls_for_batch(
        round_num=0,
        role_query=plan.original_role,
        loc_query=initial_loc,
        provider_names=selected_providers,
        plan=plan,
        executed_keys=executed_keys,
        is_broadened=False,
        reason="Initial exact search",
    )
    disclosures = list(state.get("broadening_disclosures") or [])
    for p_name, reason in unconfigured_reasons.items():
        msg = f"Unconfigured provider '{p_name}': {reason}"
        if msg not in disclosures:
            disclosures.append(msg)

    metrics = {
        "total_raw_postings_fetched": 0,
        "irrelevant_postings_excluded": 0,
        "rejection_reasons": [],
        "duplicates_removed": 0,
        "unique_postings_after_deduplication": 0,
        "truncated_postings_count": 0,
        "postings_retained_for_analysis": 0,
        "expansion_rounds_used": 0,
        "providers_selected": selected_providers,
        "initial_skipped_reasons": dict(skipped_providers),
        "unconfigured_reasons": dict(unconfigured_reasons),
        "providers_skipped_and_reasons": {**unconfigured_reasons, **skipped_providers},
        "providers_remote_fallback": {},
        "provider_execution_status": {
            **{p: "skipped" for p in unconfigured_reasons},
            **{p: "skipped" for p in skipped_providers},
        },
        "provider_stats": {},
    }
    return {
        "pending_search_calls": pending_calls,
        "raw_relevant_postings": [],
        "job_postings": [],
        "duplicate_count": 0,
        "search_history": [],
        "expansion_rounds_used": 0,
        "search_exhausted": False,
        "broadening_disclosures": disclosures,
        "search_metrics": metrics,
    }


def _sanitize_llm_error(exc: Exception) -> tuple[str, str]:
    """Classify and sanitize an LLM exception without exposing secrets or local paths."""
    raw = str(exc) or type(exc).__name__
    lower = raw.lower()
    if "429" in lower or "resource_exhausted" in lower or "rate" in lower or "quota" in lower:
        category = "rate_limit_429"
    elif "503" in lower or "unavailable" in lower or "overloaded" in lower:
        category = "service_unavailable_503"
    elif "timeout" in lower or "timed out" in lower:
        category = "timeout"
    else:
        category = type(exc).__name__

    sanitized = re.sub(r"AIza[0-9A-Za-z_\-]+", "[REDACTED]", raw)
    sanitized = re.sub(
        r"(?i)(api[_-]?key|app[_-]?key|key|token|secret|authorization|bearer)\s*[:=]\s*[^\s,;\"'&]+",
        r"\1=[REDACTED]",
        sanitized,
    )
    sanitized = re.sub(r"[A-Za-z]:\\[^\s\"']+", "[LOCAL_PATH]", sanitized)
    sanitized = re.sub(r"/(?:Users|home|var|opt|tmp|etc)/[^\s\"']+", "[LOCAL_PATH]", sanitized)
    if len(sanitized) > 240:
        sanitized = sanitized[:237] + "..."
    return category, sanitized


def search_agent_node(
    state: AgentState,
    llm: Optional[BaseChatModel] = None,
    tools: Sequence[BaseTool] = (),
) -> dict[str, Any]:
    """Bind search_jobs tool to the LLM and emit tool calls for ToolNode execution."""
    pending_calls = list(state.get("pending_search_calls") or [])
    executed_keys = _executed_search_keys(list(state.get("search_history") or []))
    remaining_calls = [
        c
        for c in pending_calls
        if c.get("provider")
        and c.get("role")
        and c.get("location")
        and (
            str(c.get("provider") or "").strip(),
            str(c.get("role") or "").strip().lower(),
            str(c.get("location") or "").strip().lower(),
            c.get("work_mode"),
        )
        not in executed_keys
    ]
    if not remaining_calls:
        return {
            "messages": [AIMessage(content="No provider calls queued for this round.")],
            "pending_search_calls": [],
        }

    errors = list(state.get("errors") or [])
    call_lines = [
        f"- provider_name={c['provider']!r}, role={c['role']!r}, location={c['location']!r}, "
        f"seniority={c.get('seniority')!r}, work_mode={c.get('work_mode')!r}, limit={c.get('limit', 20)}"
        for c in remaining_calls
    ]
    prompt_msg = HumanMessage(
        content=(
            "Call the `search_jobs` tool once for each of the following approved search batches:\n"
            + "\n".join(call_lines)
        )
    )
    model = _resolve_llm(llm)
    existing_tool_calls: list[Any] = []
    response: Any = None
    response_content = ""

    if callable(getattr(model, "bind_tools", None)):
        try:
            bound_llm = model.bind_tools(list(tools))
            response = bound_llm.invoke([prompt_msg])
            existing_tool_calls = list(getattr(response, "tool_calls", None) or [])
            response_content = str(getattr(response, "content", ""))
        except Exception as exc:
            category, sanitized = _sanitize_llm_error(exc)
            errors.append(
                f"search_agent_node LLM invocation failed ({category}); "
                f"using approved pending search calls fallback: {sanitized}"
            )
            response = None
            existing_tool_calls = []
            response_content = ""

    if existing_tool_calls:
        ai_msg = response if isinstance(response, AIMessage) else AIMessage(
            content=response_content,
            tool_calls=existing_tool_calls,
        )
    else:
        synthesized_calls = [
            {
                "name": "search_jobs",
                "args": {
                    "role": c["role"],
                    "location": c["location"],
                    "provider_name": c["provider"],
                    "seniority": c.get("seniority"),
                    "work_mode": c.get("work_mode"),
                    "limit": c.get("limit", 20),
                },
                "id": f"search_call_{uuid.uuid4().hex[:12]}",
                "type": "tool_call",
            }
            for c in remaining_calls
        ]
        ai_msg = AIMessage(
            content=response_content,
            tool_calls=synthesized_calls,
        )

    return {"messages": [prompt_msg, ai_msg], "errors": errors}


def collect_search_results_node(
    state: AgentState,
    providers: Optional[dict[str, JobsProvider]] = None,
) -> dict[str, Any]:
    """Parse ToolNode outputs, filter relevance, deduplicate, and update search state."""
    _, unconfigured_reasons, plan = _resolve_active_providers_and_plan(state, providers)
    messages = list(state.get("messages") or [])
    pending_calls = list(state.get("pending_search_calls") or [])
    metrics = dict(state.get("search_metrics") or {})
    errors = list(state.get("errors") or [])
    disclosures = list(state.get("broadening_disclosures") or [])
    history = list(state.get("search_history") or [])
    rejection_reasons = list(metrics.get("rejection_reasons") or [])
    total_raw = int(metrics.get("total_raw_postings_fetched") or 0)
    irrelevant_excluded = int(metrics.get("irrelevant_postings_excluded") or 0)

    relevant_postings: list[JobPosting] = [
        JobPosting.model_validate(item) for item in (state.get("raw_relevant_postings") or [])
    ]

    # Collect ToolMessages produced after the latest AIMessage with tool_calls
    last_ai_idx = -1
    for idx in range(len(messages) - 1, -1, -1):
        if isinstance(messages[idx], AIMessage) and getattr(messages[idx], "tool_calls", None):
            last_ai_idx = idx
            break

    tool_messages: list[ToolMessage] = []
    call_meta_by_id: dict[str, dict[str, Any]] = {}
    if last_ai_idx >= 0 and pending_calls:
        ai_calls = list(getattr(messages[last_ai_idx], "tool_calls", None) or [])
        for idx, tc in enumerate(ai_calls):
            tc_id = str(tc.get("id") or "")
            if tc_id and idx < len(pending_calls):
                call_meta_by_id[tc_id] = pending_calls[idx]
        for msg in messages[last_ai_idx + 1 :]:
            if isinstance(msg, ToolMessage):
                tool_messages.append(msg)

    for idx, tmsg in enumerate(tool_messages):
        meta = call_meta_by_id.get(str(getattr(tmsg, "tool_call_id", "") or ""))
        if meta is None and idx < len(pending_calls):
            meta = pending_calls[idx]
        meta = meta or {}

        try:
            payload = json.loads(tmsg.content) if isinstance(tmsg.content, str) else tmsg.content
        except Exception:
            payload = {"results": [], "error": f"Malformed tool output: {tmsg.content}"}

        if isinstance(payload, list):
            batch_items = [
                {
                    "provider": meta.get("provider") or "unknown",
                    "role": meta.get("role") or plan.original_role,
                    "location": meta.get("location") or plan.original_location,
                    "work_mode": meta.get("work_mode"),
                    "results": payload,
                    "error": None,
                }
            ]
        elif isinstance(payload, dict) and "batches" in payload:
            batch_items = list(payload.get("batches") or [])
        elif isinstance(payload, dict):
            batch_items = [payload]
        else:
            batch_items = []

        for b in batch_items:
            prov_name = str(b.get("provider") or meta.get("provider") or "unknown")
            role_q = str(b.get("role") or meta.get("role") or plan.original_role)
            loc_q = str(b.get("location") or meta.get("location") or plan.original_location)
            wm_q = b.get("work_mode") if "work_mode" in b else meta.get("work_mode")
            round_num = int(meta.get("round") or state.get("expansion_rounds_used") or 0)
            is_broadened = bool(meta.get("is_broadened", round_num > 0))
            reason_str = str(meta.get("reason") or "")
            err_text = b.get("error")

            if err_text:
                err_msg = f"{prov_name} failed for ({role_q}, {loc_q}): {err_text}"
                errors.append(err_msg)
                history.append(
                    {
                        "round": round_num,
                        "provider": prov_name,
                        "role": role_q,
                        "location": loc_q,
                        "work_mode": wm_q,
                        "results_count": 0,
                        "relevant_count": 0,
                        "is_broadened": is_broadened,
                        "reason": reason_str,
                        "error": str(err_text),
                    }
                )
                continue

            raw_items = list(b.get("results") or [])
            total_raw += len(raw_items)
            relevant_for_batch = 0
            for raw_item in raw_items:
                posting = JobPosting.model_validate(raw_item)
                ok, rej_reason = evaluate_posting_relevance(
                    posting,
                    plan.original_role,
                    plan.original_location,
                    target_seniority=plan.seniority,
                    target_work_mode=plan.work_mode,
                )
                if ok:
                    relevant_postings.append(posting)
                    relevant_for_batch += 1
                else:
                    irrelevant_excluded += 1
                    rejection_reasons.append(
                        {
                            "provider": posting.source,
                            "title": posting.title,
                            "location": posting.location or "Unknown",
                            "reason": rej_reason or "Irrelevant posting",
                        }
                    )
            history.append(
                {
                    "round": round_num,
                    "provider": prov_name,
                    "role": role_q,
                    "location": loc_q,
                    "work_mode": wm_q,
                    "results_count": len(raw_items),
                    "relevant_count": relevant_for_batch,
                    "is_broadened": is_broadened,
                    "reason": reason_str,
                }
            )

    dedup = deduplicate_postings(relevant_postings)
    retained = dedup.unique_postings[: plan.target_posting_count]
    truncated = max(0, len(dedup.unique_postings) - len(retained))

    provider_stats: dict[str, dict[str, int]] = {}
    for entry in history:
        p_name = str(entry.get("provider") or "")
        if not p_name:
            continue
        stat = provider_stats.setdefault(
            p_name,
            {
                "raw_results": 0,
                "relevant_results": 0,
                "unique_results": 0,
                "retained_results": 0,
                "failures": 0,
            },
        )
        stat["raw_results"] += int(entry.get("results_count") or 0)
        stat["relevant_results"] += int(entry.get("relevant_count") or 0)
        if entry.get("error"):
            stat["failures"] += 1
    for p in dedup.unique_postings:
        provider_stats.setdefault(
            p.source,
            {"raw_results": 0, "relevant_results": 0, "unique_results": 0, "retained_results": 0, "failures": 0},
        )["unique_results"] += 1
    for p in retained:
        provider_stats.setdefault(
            p.source,
            {"raw_results": 0, "relevant_results": 0, "unique_results": 0, "retained_results": 0, "failures": 0},
        )["retained_results"] += 1

    executed_in_history = {str(e.get("provider")) for e in history if e.get("provider")}
    initial_skipped = dict(metrics.get("initial_skipped_reasons") or {})
    saved_unconfigured = dict(metrics.get("unconfigured_reasons") or unconfigured_reasons)
    fully_skipped: dict[str, str] = dict(saved_unconfigured)
    remote_fallback: dict[str, str] = {}
    for prov_name, reason in initial_skipped.items():
        if prov_name in executed_in_history:
            remote_fallback[prov_name] = f"{reason} Executed during Round 2 remote fallback."
        else:
            fully_skipped[prov_name] = reason

    execution_status: dict[str, str] = {}
    for prov_name, stat in provider_stats.items():
        if int(stat.get("failures") or 0) > 0:
            execution_status[prov_name] = "failed"
        elif prov_name in remote_fallback:
            execution_status[prov_name] = "remote_fallback_only"
        else:
            execution_status[prov_name] = "executed"
    for prov_name in fully_skipped:
        execution_status.setdefault(prov_name, "skipped")

    updated_metrics = {
        **metrics,
        "total_raw_postings_fetched": total_raw,
        "irrelevant_postings_excluded": irrelevant_excluded,
        "rejection_reasons": rejection_reasons,
        "duplicates_removed": dedup.duplicate_count,
        "unique_postings_after_deduplication": len(dedup.unique_postings),
        "truncated_postings_count": truncated,
        "postings_retained_for_analysis": len(retained),
        "expansion_rounds_used": int(state.get("expansion_rounds_used") or 0),
        "providers_skipped_and_reasons": fully_skipped,
        "providers_remote_fallback": remote_fallback,
        "provider_execution_status": execution_status,
        "provider_stats": provider_stats,
    }

    rounds_now = int(state.get("expansion_rounds_used") or 0)
    if rounds_now >= 2 and not dedup.unique_postings:
        no_res_msg = (
            f"No geographically relevant postings found for '{plan.original_role}' in '{plan.original_location}' "
            f"after {rounds_now} expansion round(s)."
        )
        if no_res_msg not in disclosures:
            disclosures.append(no_res_msg)

    return {
        "raw_relevant_postings": [p.model_dump() for p in relevant_postings],
        "job_postings": [p.model_dump() for p in retained],
        "duplicate_count": dedup.duplicate_count,
        "search_history": history,
        "pending_search_calls": [],
        "broadening_disclosures": disclosures,
        "search_metrics": updated_metrics,
        "errors": errors,
    }


def expand_search_node(
    state: AgentState,
    providers: Optional[dict[str, JobsProvider]] = None,
) -> dict[str, Any]:
    """Prepare the next expansion round (Round 1 role variants or Round 2 remote fallback)."""
    active_providers, _, plan = _resolve_active_providers_and_plan(state, providers)
    metrics = dict(state.get("search_metrics") or {})
    disclosures = list(state.get("broadening_disclosures") or [])
    history = list(state.get("search_history") or [])
    executed_keys = _executed_search_keys(history)
    rounds_used = int(state.get("expansion_rounds_used") or 0)
    selected_providers = list(metrics.get("providers_selected") or [])
    initial_loc = (
        plan.location_variations[0] if plan.location_variations else plan.original_location
    )

    # Round 1: Meaningful role variants while preserving original location
    if rounds_used == 0:
        role_variants = get_meaningful_role_variants(plan.original_role, plan.title_variations)
        if selected_providers and role_variants:
            round1_calls: list[dict[str, Any]] = []
            for variant in role_variants[:2]:
                round1_calls.extend(
                    _queue_calls_for_batch(
                        round_num=1,
                        role_query=variant,
                        loc_query=initial_loc,
                        provider_names=selected_providers,
                        plan=plan,
                        executed_keys=executed_keys,
                        is_broadened=True,
                        reason="Round 1: meaningful role variant",
                    )
                )
            if round1_calls:
                disclosures.append(
                    f"Expanded role search from '{plan.original_role}' to meaningful variants "
                    f"({', '.join(role_variants[:2])}) in '{initial_loc}'."
                )
                updated_metrics = {**metrics, "expansion_rounds_used": 1}
                return {
                    "expansion_rounds_used": 1,
                    "pending_search_calls": round1_calls,
                    "broadening_disclosures": disclosures,
                    "search_metrics": updated_metrics,
                }

    # Round 2: Geographically compatible remote fallback (only when work_mode allows remote)
    explicit_mode = (plan.work_mode or "").strip().lower()
    if rounds_used <= 1 and explicit_mode not in ("onsite", "hybrid"):
        geo = _detect_geography(plan.original_location)
        remote_providers, _ = select_providers(
            location=plan.original_location,
            work_mode="remote",
            available_providers=active_providers,
        )
        round2_calls: list[dict[str, Any]] = []
        for prov_name in remote_providers:
            if prov_name in ("arbeitnow", "jobicy", "yubhub", "himalayas", "remotive"):
                round2_calls.extend(
                    _queue_calls_for_batch(
                        round_num=2,
                        role_query=plan.original_role,
                        loc_query=plan.original_location,
                        provider_names=[prov_name],
                        plan=plan,
                        executed_keys=executed_keys,
                        work_mode_override="remote",
                        is_broadened=True,
                        reason=f"Round 2: remote-eligible listings for '{plan.original_location}'",
                    )
                )
            elif geo == "india":
                round2_calls.extend(
                    _queue_calls_for_batch(
                        round_num=2,
                        role_query=plan.original_role,
                        loc_query="Remote",
                        provider_names=[prov_name],
                        plan=plan,
                        executed_keys=executed_keys,
                        work_mode_override="remote",
                        is_broadened=True,
                        reason="Round 2: Youth4work work-from-home fallback (India)",
                    )
                )
        if round2_calls:
            disclosures.append(
                f"Expanded Round 2 to geographically filtered remote listings for '{plan.original_location}'."
            )
            updated_metrics = {**metrics, "expansion_rounds_used": 2}
            return {
                "expansion_rounds_used": 2,
                "pending_search_calls": round2_calls,
                "broadening_disclosures": disclosures,
                "search_metrics": updated_metrics,
            }

    if not state.get("job_postings"):
        disclosures.append(
            f"No geographically relevant postings found for '{plan.original_role}' in '{plan.original_location}' "
            f"after {rounds_used} expansion round(s)."
        )
    return {
        "pending_search_calls": [],
        "search_exhausted": True,
        "broadening_disclosures": disclosures,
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

    target_location = (state.get("location") or state.get("original_request") or "").strip()
    analytics = analyze_market(
        parsed_postings,
        llm=resolved_llm,
        errors=errors,
        target_location=target_location,
        requested_currency=state.get("currency"),
    )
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

    resolved_llm = llm
    if resolved_llm is None and analytics.unique_postings > 0:
        try:
            resolved_llm = _resolve_llm(None)
        except Exception as exc:
            errors.append(f"generate_market_brief_node LLM unavailable: {exc}")
            resolved_llm = None

    brief, json_str, md_str, updated_errors = generate_market_brief(
        original_request=state.get("original_request") or "",
        search_plan=state.get("search_plan"),
        analytics=analytics,
        llm=resolved_llm,
        clarifying_questions=list(
            state.get("clarification_questions_asked")
            or state.get("clarifying_questions")
            or []
        ),
        clarification_answers=dict(state.get("clarification_answers") or {}),
        broadening_disclosures=list(state.get("broadening_disclosures") or []),
        prior_errors=errors,
        search_metrics=state.get("search_metrics"),
        fallback_on_validation_failure=True,
    )
    return {
        "market_brief": brief.model_dump() if brief is not None else None,
        "market_brief_json": json_str,
        "market_brief_markdown": md_str,
        "errors": updated_errors,
    }
