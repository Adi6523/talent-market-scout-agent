"""Phase 8 Final Market Brief generation, evidence validation, and formatting."""

from __future__ import annotations

import json
import math
import re
from typing import Any, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.schemas.analytics import CompensationAnalysis, MarketAnalytics
from app.schemas.market_brief import (
    BriefRecommendations,
    GeminiBriefDraft,
    KeyInsight,
    MarketBrief,
    RunNotes,
)


DEFAULT_MIN_OUTLOOK_EVIDENCE_THRESHOLD = 5

_SALARY_CLAIM_RE = re.compile(
    r"(?:(?:USD|INR|EUR|GBP|CAD|AUD|\$|₹|€|£)\s*\d+(?:[.,]\d+)?(?:\s*[kKmM])?)"
    r"|(?:\b\d+(?:[.,]\d+)?\s*(?:LPA|lpa)\b)"
)
_CURRENCY_TOKEN_RE = re.compile(r"\b(USD|INR|EUR|GBP|CAD|AUD)\b|([$₹€£])")
_CURRENCY_SYMBOL_MAP = {"$": "USD", "₹": "INR", "€": "EUR", "£": "GBP"}
_NUMBER_WITH_SUFFIX_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*([kKmM])?")


class BriefValidationError(ValueError):
    """Raised when a Gemini-generated market brief violates verified analytics evidence."""


_BRIEF_SYSTEM_PROMPT = """You are a senior talent market intelligence analyst writing a concise, evidence-backed Final Market Brief.

Rules:
1. Reuse ONLY the verified Python analytics provided (DemandAnalysis, CompensationAnalysis, SkillAnalysis). Do NOT calculate or invent statistics.
2. `executive_summary` MUST be 2 to 3 sentences summarizing demand, skills, and compensation availability.
3. Every item in `key_insights` MUST cite:
   - `metric_source`: 'demand', 'compensation', or 'skills'
   - `metric_value`: exact numeric metric from that section when citing a number (or null if qualitative/unavailable)
   - `supporting_posting_count` (<= unique_postings)
   - explicit `evidence` and `confidence` ('High', 'Medium', or 'Low').
4. `hiring_outlook` MUST be exactly one of: 'Favourable', 'Competitive', or 'Hard to fill', with a grounded `hiring_outlook_reason`. If postings are few, explicitly note the limited sample size.
5. `recommendations.salary_band` MUST be null/None when `compensation.status` is 'unavailable'. Never invent a salary band or currency.
6. `recommendations.top_skills` MUST only include skill names present in `skills.top_skills`."""


def format_verified_salary_band(comp: CompensationAnalysis) -> Optional[str]:
    """Deterministically format the verified salary band from CompensationAnalysis."""
    if comp.status != "available":
        return None
    currency = comp.currency or "UNSPECIFIED"
    period = comp.salary_period or "annual"
    if comp.middle_50_range is not None:
        low, high = comp.middle_50_range
        label = "middle 50%"
    elif comp.minimum_salary is not None and comp.maximum_salary is not None:
        low, high = comp.minimum_salary, comp.maximum_salary
        label = "observed range"
    else:
        return None

    if math.isclose(low, high):
        return f"{currency} {low:,.0f} ({period}, {label})"
    return f"{currency} {low:,.0f} - {high:,.0f} ({period}, {label})"


def _validate_salary_band(
    draft_band: Optional[str],
    comp: CompensationAnalysis,
) -> Optional[str]:
    """Validate any LLM-proposed salary_band and return the deterministic verified band."""
    if comp.status == "unavailable":
        if draft_band is not None:
            raise BriefValidationError(
                "recommendations.salary_band must be None when compensation status is 'unavailable'."
            )
        return None

    verified_band = format_verified_salary_band(comp)
    if draft_band is None:
        return verified_band

    # Validate currency consistency
    expected_currency = (comp.currency or "").upper()
    found_currencies: set[str] = set()
    for code, sym in _CURRENCY_TOKEN_RE.findall(draft_band):
        if code:
            found_currencies.add(code.upper())
        if sym and sym in _CURRENCY_SYMBOL_MAP:
            found_currencies.add(_CURRENCY_SYMBOL_MAP[sym])
    if expected_currency and expected_currency != "UNSPECIFIED" and found_currencies:
        if expected_currency not in found_currencies or len(found_currencies - {expected_currency}) > 0:
            raise BriefValidationError(
                f"salary_band currency {sorted(found_currencies)} does not match "
                f"verified compensation currency '{expected_currency}'."
            )

    # Validate salary period consistency
    expected_period = (comp.salary_period or "annual").lower()
    band_lower = draft_band.lower()
    if expected_period == "annual" and any(
        tok in band_lower for tok in ("monthly", "per month", "/month", "/mo")
    ):
        raise BriefValidationError(
            "salary_band specifies monthly period, conflicting with verified 'annual' period."
        )
    if expected_period == "monthly" and any(
        tok in band_lower for tok in ("annual", "yearly", "per year", "per annum", "/yr")
    ):
        raise BriefValidationError(
            "salary_band specifies annual period, conflicting with verified 'monthly' period."
        )

    # Validate numeric bounds against verified [minimum_salary, maximum_salary]
    if comp.minimum_salary is not None and comp.maximum_salary is not None:
        cleaned_for_nums = re.sub(r"\b50\s*%", "", draft_band)
        for num_str, suffix in _NUMBER_WITH_SUFFIX_RE.findall(cleaned_for_nums):
            val = float(num_str.replace(",", ""))
            if suffix and suffix.lower() == "k":
                val *= 1_000.0
            elif suffix and suffix.lower() == "m":
                val *= 1_000_000.0
            if val < comp.minimum_salary or val > comp.maximum_salary:
                raise BriefValidationError(
                    f"salary_band value {val:,.0f} falls outside verified range "
                    f"[{comp.minimum_salary:,.0f}, {comp.maximum_salary:,.0f}]."
                )

    return verified_band


def _collect_allowed_metric_values(analytics: MarketAnalytics) -> dict[str, set[float]]:
    """Collect exact verified numeric values per analytics section."""
    demand_vals: set[float] = {
        float(analytics.demand.total_analyzed_postings),
        float(analytics.demand.unique_postings),
        float(analytics.demand.duplicate_excluded_count),
        float(analytics.demand.missing_company_count),
        float(analytics.demand.missing_date_count),
        *(float(v) for v in analytics.demand.employer_counts.values()),
        *(float(v) for v in analytics.demand.provider_counts.values()),
        *(float(d.count) for d in analytics.demand.posting_date_distribution),
        *(float(v) for v in analytics.demand.supporting_evidence_counts.values()),
    }

    comp_vals: set[float] = {
        float(analytics.compensation.postings_with_salary),
        float(analytics.compensation.postings_without_salary),
        float(analytics.compensation.salary_disclosure_percentage),
        float(analytics.compensation.malformed_excluded_count),
        float(analytics.compensation.disclosed_count),
        float(analytics.compensation.predicted_count),
        float(analytics.compensation.supporting_evidence_count),
    }
    for opt in (
        analytics.compensation.minimum_salary,
        analytics.compensation.maximum_salary,
        analytics.compensation.median_salary,
        analytics.compensation.percentile_25,
        analytics.compensation.percentile_75,
    ):
        if opt is not None:
            comp_vals.add(float(opt))

    skill_vals: set[float] = {
        float(analytics.skills.unique_postings),
        float(analytics.skills.postings_with_skills),
        float(analytics.skills.postings_without_skills),
        float(analytics.skills.missing_description_count),
        *(float(s.count) for s in analytics.skills.top_skills),
        *(float(s.percentage) for s in analytics.skills.top_skills),
    }

    return {
        "demand": demand_vals,
        "compensation": comp_vals,
        "skills": skill_vals,
    }


def _extract_prose_numbers(text: str) -> list[float]:
    """Extract numeric claims from prose while ignoring ISO dates (YYYY-MM-DD)."""
    without_dates = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", text)
    values: list[float] = []
    for num_str, suffix in _NUMBER_WITH_SUFFIX_RE.findall(without_dates):
        val = float(num_str.replace(",", ""))
        if suffix and suffix.lower() == "k":
            val *= 1_000.0
        elif suffix and suffix.lower() == "m":
            val *= 1_000_000.0
        values.append(val)
    return values


def _is_close_to_any(target: float, candidates: set[float]) -> bool:
    return any(math.isclose(target, c, rel_tol=1e-4, abs_tol=1e-2) for c in candidates)


def _validate_insight_evidence(
    idx: int,
    item: KeyInsight,
    analytics: MarketAnalytics,
    allowed_metrics: dict[str, set[float]],
) -> None:
    """Validate structured evidence fields and prevent unsupported salary/metric claims."""
    if item.supporting_posting_count > analytics.unique_postings:
        raise BriefValidationError(
            f"key_insights[{idx}].supporting_posting_count ({item.supporting_posting_count}) "
            f"exceeds unique_postings ({analytics.unique_postings})."
        )

    if analytics.compensation.status == "unavailable":
        if _SALARY_CLAIM_RE.search(item.insight) or _SALARY_CLAIM_RE.search(item.evidence):
            raise BriefValidationError(
                f"key_insights[{idx}] contains a salary figure claim despite compensation status being 'unavailable'."
            )
        if item.metric_source == "compensation" and item.metric_value not in (
            None,
            0.0,
            float(analytics.compensation.postings_without_salary),
        ):
            raise BriefValidationError(
                f"key_insights[{idx}].metric_value ({item.metric_value}) is unsupported "
                "when compensation status is 'unavailable'."
            )

    section_vals = allowed_metrics.get(item.metric_source, set())
    if item.metric_value is not None:
        if not _is_close_to_any(float(item.metric_value), section_vals):
            raise BriefValidationError(
                f"key_insights[{idx}].metric_value ({item.metric_value}) does not match "
                f"any verified '{item.metric_source}' metric."
            )

    prose_numbers = _extract_prose_numbers(item.insight) + _extract_prose_numbers(item.evidence)
    if prose_numbers:
        if item.metric_value is None:
            raise BriefValidationError(
                f"key_insights[{idx}] contains numerical claim(s) {prose_numbers} "
                "but metric_value is None."
            )
        all_verified_vals: set[float] = {float(item.supporting_posting_count), float(item.metric_value)}
        for vals in allowed_metrics.values():
            all_verified_vals.update(vals)
        for num in prose_numbers:
            if not _is_close_to_any(num, all_verified_vals):
                raise BriefValidationError(
                    f"key_insights[{idx}] contains unsupported numerical claim {num} in prose."
                )


def validate_brief_against_analytics(
    draft: GeminiBriefDraft,
    analytics: MarketAnalytics,
    *,
    min_evidence_threshold: int = DEFAULT_MIN_OUTLOOK_EVIDENCE_THRESHOLD,
) -> GeminiBriefDraft:
    """Validate Gemini's structured brief against verified Phase 7 MarketAnalytics."""
    allowed_metrics = _collect_allowed_metric_values(analytics)

    for idx, item in enumerate(draft.key_insights):
        _validate_insight_evidence(idx, item, analytics, allowed_metrics)

    verified_salary_band = _validate_salary_band(
        draft.recommendations.salary_band,
        analytics.compensation,
    )

    verified_skills_map = {
        s.skill.lower(): s.skill for s in analytics.skills.top_skills
    }
    if verified_skills_map:
        if not draft.recommendations.top_skills:
            raise BriefValidationError(
                "recommendations.top_skills cannot be empty when verified skills exist."
            )
        normalized_recommended: list[str] = []
        for skill in draft.recommendations.top_skills:
            canonical = verified_skills_map.get(skill.strip().lower())
            if canonical is None:
                raise BriefValidationError(
                    f"Recommended skill '{skill}' is not in verified SkillAnalysis.top_skills."
                )
            if canonical not in normalized_recommended:
                normalized_recommended.append(canonical)
    elif draft.recommendations.top_skills:
        raise BriefValidationError(
            "recommendations.top_skills must be empty when no verified skills were extracted."
        )
    else:
        normalized_recommended = []

    updated_rec = BriefRecommendations(
        suggested_job_title=draft.recommendations.suggested_job_title,
        salary_band=verified_salary_band,
        top_skills=normalized_recommended,
    )

    outlook_reason = draft.hiring_outlook_reason
    if analytics.unique_postings < min_evidence_threshold:
        disclosure_markers = ("limited", "small sample", "insufficient", "sample size")
        if not any(marker in outlook_reason.lower() for marker in disclosure_markers):
            outlook_reason = (
                f"{outlook_reason} (Limited sample size: based on {analytics.unique_postings} "
                "unique posting(s); treat as directional rather than a broad market conclusion.)"
            )

    return draft.model_copy(
        update={
            "recommendations": updated_rec,
            "hiring_outlook_reason": outlook_reason,
        }
    )


def build_run_notes(
    *,
    original_request: str,
    clarifying_questions: list[str],
    clarification_answers: dict[str, Any],
    analytics: MarketAnalytics,
    broadening_disclosures: list[str],
    errors: list[str],
    min_evidence_threshold: int = DEFAULT_MIN_OUTLOOK_EVIDENCE_THRESHOLD,
) -> RunNotes:
    """Construct deterministic RunNotes from execution state and analytics."""
    assumptions: list[str] = [
        "All volume, compensation, and skill metrics are computed deterministically over deduplicated postings.",
    ]
    if analytics.compensation.status == "available" and analytics.compensation.salary_period:
        assumptions.append(
            f"Compensation statistics reflect {analytics.compensation.salary_period} "
            f"{analytics.compensation.currency or 'UNSPECIFIED'} postings only."
        )

    limitations: list[str] = list(broadening_disclosures)
    if analytics.unique_postings < min_evidence_threshold:
        limitations.append(
            f"Small sample size ({analytics.unique_postings} < {min_evidence_threshold} threshold): "
            "hiring outlook is directional only."
        )
    if analytics.compensation.status == "unavailable" and analytics.compensation.unavailable_reason:
        limitations.append(analytics.compensation.unavailable_reason)
    if analytics.skills.missing_description_count > 0:
        limitations.append(
            f"{analytics.skills.missing_description_count} of {analytics.unique_postings} "
            "unique postings lacked a job description."
        )
    if analytics.demand.missing_company_count > 0:
        limitations.append(
            f"{analytics.demand.missing_company_count} postings lacked an employer name."
        )
    if analytics.demand.missing_date_count > 0:
        limitations.append(
            f"{analytics.demand.missing_date_count} postings lacked a valid posting date."
        )
    for err in errors:
        if err not in limitations:
            limitations.append(err)

    return RunNotes(
        original_hiring_request=original_request,
        clarification_questions_asked=list(clarifying_questions),
        clarification_answers=dict(clarification_answers),
        postings_analysed=analytics.unique_postings,
        assumptions=assumptions,
        relevant_limitations=limitations,
    )


def render_market_brief_json(brief: MarketBrief) -> str:
    """Serialize a validated MarketBrief to formatted JSON."""
    return brief.model_dump_json(indent=2)


def render_market_brief_markdown(brief: MarketBrief) -> str:
    """Render a validated MarketBrief as readable Markdown."""
    lines: list[str] = [
        "# Talent Market Scout — Final Market Brief",
        "",
        "## Executive Summary",
        brief.executive_summary,
        "",
        f"## Hiring Outlook: **{brief.hiring_outlook}**",
        brief.hiring_outlook_reason,
        "",
        "## Key Insights",
    ]
    for idx, item in enumerate(brief.key_insights, start=1):
        lines.append(
            f"{idx}. **{item.insight}** "
            f"(Confidence: `{item.confidence}`, Supporting postings: `{item.supporting_posting_count}`, Source: `{item.metric_source}`)"
        )
        lines.append(f"   - Evidence: {item.evidence}")

    lines.extend(
        [
            "",
            "## Recommendations",
            f"- **Suggested Job Title**: {brief.recommendations.suggested_job_title}",
            f"- **Salary Band**: {brief.recommendations.salary_band or 'Unavailable (insufficient salary data)'}",
            "- **Top Skills**: "
            + (", ".join(brief.recommendations.top_skills) if brief.recommendations.top_skills else "None identified"),
            "",
            "## Run Notes",
            f"- **Original Request**: {brief.run_notes.original_hiring_request}",
            f"- **Postings Analysed**: {brief.run_notes.postings_analysed}",
        ]
    )

    if brief.run_notes.clarification_questions_asked:
        lines.append("- **Clarification Questions**:")
        for q in brief.run_notes.clarification_questions_asked:
            ans = brief.run_notes.clarification_answers.get(q, "No answer recorded")
            lines.append(f"  - {q} → {ans}")

    if brief.run_notes.assumptions:
        lines.append("- **Assumptions**:")
        for a in brief.run_notes.assumptions:
            lines.append(f"  - {a}")

    if brief.run_notes.relevant_limitations:
        lines.append("- **Limitations**:")
        for lim in brief.run_notes.relevant_limitations:
            lines.append(f"  - {lim}")

    return "\n".join(lines)


def generate_market_brief(
    *,
    original_request: str,
    search_plan: Optional[dict[str, Any]],
    analytics: MarketAnalytics,
    llm: BaseChatModel,
    clarifying_questions: Optional[list[str]] = None,
    clarification_answers: Optional[dict[str, Any]] = None,
    broadening_disclosures: Optional[list[str]] = None,
    prior_errors: Optional[list[str]] = None,
    min_evidence_threshold: int = DEFAULT_MIN_OUTLOOK_EVIDENCE_THRESHOLD,
) -> tuple[Optional[MarketBrief], Optional[str], Optional[str], list[str]]:
    """Generate and validate the Phase 8 MarketBrief using Gemini and verified analytics.

    Returns:
        Tuple of `(market_brief, json_str, markdown_str, errors)`.
        Never crashes or silently fabricates a brief on empty data or LLM failure.
    """
    errors = list(prior_errors or [])

    if analytics.unique_postings == 0:
        errors.append(
            "generate_market_brief skipped: 0 unique job postings were retrieved."
        )
        return None, None, None, errors

    context_payload = {
        "original_request": original_request,
        "search_plan": search_plan or {},
        "demand": analytics.demand.model_dump(),
        "compensation": analytics.compensation.model_dump(),
        "skills": analytics.skills.model_dump(),
        "min_evidence_threshold": min_evidence_threshold,
    }

    try:
        structured_llm = llm.with_structured_output(GeminiBriefDraft)
        draft: GeminiBriefDraft = structured_llm.invoke(
            [
                SystemMessage(content=_BRIEF_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        "Generate the structured MarketBrief draft from these verified analytics:\n"
                        f"{json.dumps(context_payload, indent=2)}"
                    )
                ),
            ]
        )
        if not isinstance(draft, GeminiBriefDraft):
            raise BriefValidationError(
                f"Expected GeminiBriefDraft, got {type(draft).__name__}."
            )
        validated_draft = validate_brief_against_analytics(
            draft,
            analytics,
            min_evidence_threshold=min_evidence_threshold,
        )
    except Exception as exc:
        errors.append(f"generate_market_brief failed: {exc}")
        return None, None, None, errors

    run_notes = build_run_notes(
        original_request=original_request,
        clarifying_questions=list(clarifying_questions or []),
        clarification_answers=dict(clarification_answers or {}),
        analytics=analytics,
        broadening_disclosures=list(broadening_disclosures or []),
        errors=errors,
        min_evidence_threshold=min_evidence_threshold,
    )

    brief = MarketBrief(
        executive_summary=validated_draft.executive_summary,
        key_insights=validated_draft.key_insights,
        recommendations=validated_draft.recommendations,
        hiring_outlook=validated_draft.hiring_outlook,
        hiring_outlook_reason=validated_draft.hiring_outlook_reason,
        run_notes=run_notes,
    )
    return (
        brief,
        render_market_brief_json(brief),
        render_market_brief_markdown(brief),
        errors,
    )
