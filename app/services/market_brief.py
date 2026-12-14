"""Phase 8 Final Market Brief generation, evidence validation, and formatting."""

from __future__ import annotations

import json
import logging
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
    OutlookBasis,
    RunNotes,
)

logger = logging.getLogger(__name__)

DEFAULT_MIN_OUTLOOK_EVIDENCE_THRESHOLD = 10
MIN_DISCLOSED_SALARY_FOR_BAND = 5

_SALARY_CLAIM_RE = re.compile(
    r"(?:(?:USD|INR|EUR|GBP|CAD|AUD|\$|₹|€|£)\s*\d+(?:[.,]\d+)?(?:\s*[kKmM])?)"
    r"|(?:\b\d+(?:[.,]\d+)?\s*(?:LPA|lpa)\b)"
)
_CURRENCY_TOKEN_RE = re.compile(r"\b(USD|INR|EUR|GBP|CAD|AUD)\b|([$₹€£])")
_CURRENCY_SYMBOL_MAP = {"$": "USD", "₹": "INR", "€": "EUR", "£": "GBP"}
_NUMBER_WITH_SUFFIX_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*([kKmM])?")


_GEO_LABELS = {
    "local_city": "Local city opportunities",
    "other_same_country": "Other city in same country opportunities",
    "other_country": "Other country opportunities",
    "country_remote": "Country-eligible remote opportunities",
    "worldwide_remote": "Worldwide remote opportunities",
    "unknown": "Unknown location/eligibility opportunities",
}


class BriefValidationError(ValueError):
    """Raised when a Gemini-generated market brief violates verified analytics evidence."""


_BRIEF_SYSTEM_PROMPT = """You are a senior talent market intelligence analyst writing a concise, evidence-backed Final Market Brief.

Rules:
1. Reuse ONLY the verified Python analytics provided (DemandAnalysis, CompensationAnalysis, SkillAnalysis). Do NOT calculate, derive, subtract, sum, round, or invent statistics.
2. Every number appearing anywhere in `key_insights` (`insight`, `evidence`, `metric_value`, `supporting_posting_count`) MUST appear verbatim in the provided analytics JSON (for example, do NOT write `49` when `unique_postings` is `50` and `missing_description_count` is `1`).
3. `executive_summary` MUST be 2 to 3 sentences summarizing observed sample demand, skills, and compensation availability.
4. Distinguish observed sample demand from actual market-wide demand, and distinguish local city opportunities from other-country, country-eligible remote, worldwide remote, and unknown-location opportunities (never combine remote postings into city-specific demand). If a few employers dominate the sample, explain employer concentration without claiming the entire market has low demand.
5. Every item in `key_insights` MUST cite:
   - `metric_source`: 'demand', 'compensation', or 'skills'
   - `metric_value`: exact numeric metric from that section when citing a number (or null if qualitative/unavailable)
   - `supporting_posting_count` (<= unique_postings)
   - explicit `evidence` and `confidence` ('High', 'Medium', or 'Low').
6. `hiring_outlook` MUST be exactly one of: 'Favourable', 'Competitive', or 'Hard to fill', with a grounded `hiring_outlook_reason`. Never infer 'Hard to fill' merely because few postings were retrieved; be cautious when sample size is limited.
7. `recommendations.salary_band` MUST be null/None when `compensation.status` is 'unavailable'. Never invent a salary band or currency, and distinguish sample salary disclosure from market-wide disclosure.
8. `recommendations.top_skills` MUST only include skill names present in `skills.top_skills`."""


def format_verified_salary_band(comp: CompensationAnalysis) -> Optional[str]:
    """Deterministically format the verified salary band when >= 5 disclosed salaries exist."""
    if comp.status != "available" or comp.disclosed_count < MIN_DISCLOSED_SALARY_FOR_BAND:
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
        *(float(v) for v in analytics.demand.geographic_breakdown.values()),
        *(float(v) for v in analytics.demand.location_distribution.values()),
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
        analytics.compensation.predicted_minimum_salary,
        analytics.compensation.predicted_maximum_salary,
        analytics.compensation.predicted_median_salary,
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


def _compute_outlook_basis(
    analytics: MarketAnalytics,
    search_plan: Optional[dict[str, Any]] = None,
    min_evidence_threshold: int = DEFAULT_MIN_OUTLOOK_EVIDENCE_THRESHOLD,
) -> OutlookBasis:
    """Determine whether sample size and local coverage support a definitive hiring outlook."""
    if analytics.unique_postings < min_evidence_threshold:
        return "insufficient_evidence"
    loc = str((search_plan or {}).get("original_location") or "").strip().lower()
    is_remote_search = (
        str((search_plan or {}).get("work_mode") or "").strip().lower() == "remote"
        or any(w in loc for w in ("worldwide", "global", "remote", "anywhere"))
    )
    if loc and not is_remote_search:
        if analytics.demand.geographic_breakdown.get("local_city", 0) == 0:
            return "insufficient_evidence"
    return "sufficient_evidence"


def _validate_insight_evidence(
    idx: int,
    item: KeyInsight,
    analytics: MarketAnalytics,
    allowed_metrics: dict[str, set[float]],
) -> None:
    """Validate structured evidence fields and prevent unsupported salary/metric claims."""
    if analytics.unique_postings <= 1 and item.confidence != "Low":
        raise BriefValidationError(
            f"key_insights[{idx}].confidence must be 'Low' when unique_postings <= 1."
        )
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
    search_metrics: Optional[dict[str, Any]] = None,
    min_evidence_threshold: int = DEFAULT_MIN_OUTLOOK_EVIDENCE_THRESHOLD,
) -> RunNotes:
    """Construct deterministic RunNotes from execution state and analytics."""
    assumptions: list[str] = [
        "All volume, compensation, and skill metrics are computed deterministically over deduplicated postings.",
        "Observed posting counts and employer concentration reflect only the retrieved sample, not total market-wide demand.",
        "Salary disclosure percentages reflect only the retrieved sample, not market-wide salary transparency.",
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
    if analytics.compensation.predicted_count > 0:
        limitations.append(
            f"{analytics.compensation.predicted_count} posting(s) contained algorithmically predicted "
            "salaries, which are reported separately and excluded from employer-disclosed statistics."
        )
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
        err_str = str(err)
        if err_str.startswith("generate_market_brief "):
            continue
        if err_str not in limitations:
            limitations.append(err_str)

    metrics = search_metrics or {}
    provider_stats = dict(metrics.get("provider_stats") or {})
    if "yubhub" in provider_stats:
        attr_note = "Source attribution: Data by YubHub (https://yubhub.co) (CC BY 4.0)."
        if attr_note not in assumptions:
            assumptions.append(attr_note)
    providers_skipped = dict(metrics.get("providers_skipped_and_reasons") or {})
    rejection_reasons = list(metrics.get("rejection_reasons") or [])
    outcome_breakdown: dict[str, int] = {}
    if metrics:
        outcome_breakdown = {
            "total_raw_postings_fetched": int(metrics.get("total_raw_postings_fetched") or 0),
            "irrelevant_postings_excluded": int(metrics.get("irrelevant_postings_excluded") or 0),
            "duplicates_removed": int(metrics.get("duplicates_removed") or 0),
            "postings_retained_for_analysis": int(metrics.get("postings_retained_for_analysis") or 0),
        }

    return RunNotes(
        original_hiring_request=original_request,
        clarification_questions_asked=list(clarifying_questions),
        clarification_answers=dict(clarification_answers),
        postings_analysed=analytics.unique_postings,
        source_posting_counts=dict(analytics.demand.provider_counts),
        geographic_breakdown=dict(analytics.demand.geographic_breakdown),
        location_distribution=dict(analytics.demand.location_distribution),
        provider_coverage=dict(metrics.get("provider_stats") or {}),
        providers_skipped=providers_skipped,
        providers_remote_fallback=dict(metrics.get("providers_remote_fallback") or {}),
        provider_execution_status=dict(metrics.get("provider_execution_status") or {}),
        rejection_reasons=rejection_reasons,
        search_outcome_breakdown=outcome_breakdown,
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
        f"## Hiring Outlook: **{brief.hiring_outlook}** (`{brief.outlook_basis}`)",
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
            "- **Source-wise Posting Counts**: "
            + (
                ", ".join(f"{src}: {cnt}" for src, cnt in brief.run_notes.source_posting_counts.items())
                if brief.run_notes.source_posting_counts
                else "None"
            ),
            "- **Geographic Breakdown**: "
            + (
                ", ".join(
                    f"{_GEO_LABELS.get(cat, cat)}: {cnt}"
                    for cat, cnt in brief.run_notes.geographic_breakdown.items()
                )
                if brief.run_notes.geographic_breakdown
                else "None"
            ),
        ]
    )

    if brief.run_notes.provider_coverage:
        lines.append("- **Provider Coverage**:")
        for prov, stats in brief.run_notes.provider_coverage.items():
            status = brief.run_notes.provider_execution_status.get(prov)
            status_str = f", status={status}" if status else ""
            attr_str = (
                ", attribution=Data by YubHub (https://yubhub.co)"
                if prov == "yubhub"
                else ""
            )
            lines.append(
                f"  - {prov}: raw={stats.get('raw_results', 0)}, "
                f"relevant={stats.get('relevant_results', 0)}, "
                f"unique={stats.get('unique_results', 0)}, "
                f"retained={stats.get('retained_results', 0)}, "
                f"failures={stats.get('failures', 0)}{status_str}{attr_str}"
            )

    if brief.run_notes.search_outcome_breakdown:
        b = brief.run_notes.search_outcome_breakdown
        lines.append(
            "- **Search Outcome Breakdown**: "
            f"raw={b.get('total_raw_postings_fetched', 0)}, "
            f"excluded={b.get('irrelevant_postings_excluded', 0)}, "
            f"duplicates={b.get('duplicates_removed', 0)}, "
            f"retained={b.get('postings_retained_for_analysis', 0)}"
        )

    if brief.run_notes.providers_remote_fallback:
        lines.append("- **Remote Fallback Providers (Skipped for Local Search)**:")
        for prov, reason in brief.run_notes.providers_remote_fallback.items():
            lines.append(f"  - {prov}: {reason}")

    if brief.run_notes.providers_skipped:
        lines.append("- **Skipped Providers**:")
        for prov, reason in brief.run_notes.providers_skipped.items():
            lines.append(f"  - {prov}: {reason}")

    if brief.run_notes.rejection_reasons:
        lines.append("- **Excluded Postings (Rejection Reasons)**:")
        for item in brief.run_notes.rejection_reasons[:10]:
            lines.append(
                f"  - [{item.get('provider', 'provider')}] {item.get('title', 'Unknown')}: "
                f"{item.get('reason', 'Excluded')}"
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


def _is_quota_or_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in ("429", "resource_exhausted", "quota exceeded", "rate limit")
    )


def _deduplicate_insights(insights: list[KeyInsight]) -> list[KeyInsight]:
    """Remove redundant insights expressing the exact same metric or finding."""
    deduped: list[KeyInsight] = []
    seen_texts: set[str] = set()
    seen_metrics: set[tuple[str, Optional[float], int]] = set()
    for item in insights:
        norm_text = re.sub(r"\s+", " ", item.insight.strip().lower())
        metric_key = (item.metric_source, item.metric_value, item.supporting_posting_count)
        if norm_text in seen_texts or metric_key in seen_metrics:
            continue
        seen_texts.add(norm_text)
        seen_metrics.add(metric_key)
        deduped.append(item)
    return deduped


def build_deterministic_fallback_brief(
    *,
    original_request: str,
    search_plan: Optional[dict[str, Any]],
    analytics: MarketAnalytics,
    clarifying_questions: list[str],
    clarification_answers: dict[str, Any],
    broadening_disclosures: list[str],
    errors: list[str],
    search_metrics: Optional[dict[str, Any]],
    min_evidence_threshold: int,
    fallback_reason: str = "Gemini temporarily unavailable",
) -> MarketBrief:
    """Build a zero-fabrication deterministic MarketBrief from verified Python analytics."""
    role = (search_plan or {}).get("original_role") or "Target Role"
    location = (search_plan or {}).get("original_location") or "Target Location"
    top_skills_list = [s.skill for s in analytics.skills.top_skills[:5]]

    if analytics.compensation.status == "available":
        sample_qualifier = (
            "sample observation only (small sample)"
            if analytics.unique_postings < min_evidence_threshold
            else "sample disclosure"
        )
        comp_sentence = (
            f"Employer-disclosed {analytics.compensation.salary_period} compensation in "
            f"{analytics.compensation.currency} spans {analytics.compensation.minimum_salary:,.0f} "
            f"to {analytics.compensation.maximum_salary:,.0f} across {analytics.compensation.disclosed_count} posting(s) "
            f"({analytics.compensation.salary_disclosure_percentage}% {sample_qualifier})."
        )
        salary_band = format_verified_salary_band(analytics.compensation)
    else:
        comp_sentence = (
            f"Employer-disclosed structured salary data is unavailable in the retrieved sample "
            f"({analytics.compensation.salary_disclosure_percentage}% sample disclosure)."
        )
        salary_band = None

    summary = (
        f"[Deterministic Fallback Report] The retrieved sample for {role} in {location} contains "
        f"{analytics.unique_postings} unique posting(s) across {len(analytics.demand.provider_counts)} provider(s). "
        f"{comp_sentence}"
    )

    geo_items = list(analytics.demand.geographic_breakdown.items())
    single_geo_label: Optional[str] = None
    if len(geo_items) == 1 and geo_items[0][1] == analytics.unique_postings:
        single_geo_label = _GEO_LABELS.get(geo_items[0][0], geo_items[0][0])

    demand_insight_text = (
        f"Sample contains {analytics.unique_postings} unique posting(s) ({single_geo_label})."
        if single_geo_label
        else f"Sample contains {analytics.unique_postings} unique posting(s) across retrieved sources."
    )
    insights: list[KeyInsight] = [
        KeyInsight(
            insight=demand_insight_text,
            confidence="Medium" if analytics.unique_postings >= min_evidence_threshold else "Low",
            supporting_posting_count=analytics.unique_postings,
            evidence=f"DemandAnalysis reports {analytics.unique_postings} unique postings.",
            metric_source="demand",
            metric_value=float(analytics.unique_postings),
        )
    ]

    if geo_items and single_geo_label is None:
        top_geo_key, top_geo_count = max(geo_items, key=lambda kv: kv[1])
        top_geo_label = _GEO_LABELS.get(top_geo_key, top_geo_key)
        insights.append(
            KeyInsight(
                insight=f"{top_geo_label} account for {top_geo_count} posting(s) in the sample.",
                confidence="Medium" if analytics.unique_postings >= min_evidence_threshold else "Low",
                supporting_posting_count=top_geo_count,
                evidence=f"DemandAnalysis geographic_breakdown records {top_geo_label}: {top_geo_count}.",
                metric_source="demand",
                metric_value=float(top_geo_count),
            )
        )

    if analytics.skills.top_skills:
        top = analytics.skills.top_skills[0]
        insights.append(
            KeyInsight(
                insight=f"{top.skill} is the most frequently observed skill in the sample.",
                confidence="Medium" if analytics.unique_postings >= min_evidence_threshold else "Low",
                supporting_posting_count=top.count,
                evidence=f"SkillAnalysis records {top.skill} in {top.count} posting(s) ({top.percentage}%).",
                metric_source="skills",
                metric_value=float(top.count),
            )
        )

    insights.append(
        KeyInsight(
            insight=(
                f"Sample salary disclosure is {analytics.compensation.salary_disclosure_percentage}% "
                f"({analytics.compensation.disclosed_count} disclosed posting(s))."
            ),
            confidence="Low" if analytics.unique_postings <= 1 else "High",
            supporting_posting_count=analytics.compensation.disclosed_count,
            evidence=(
                f"CompensationAnalysis records {analytics.compensation.disclosed_count} disclosed "
                f"and {analytics.compensation.predicted_count} predicted salary posting(s)."
            ),
            metric_source="compensation",
            metric_value=float(analytics.compensation.salary_disclosure_percentage),
        )
    )
    insights = _deduplicate_insights(insights)

    outlook_basis = _compute_outlook_basis(analytics, search_plan, min_evidence_threshold)
    local_count = analytics.demand.geographic_breakdown.get("local_city", 0)
    if outlook_basis == "insufficient_evidence":
        if local_count == 0 and location.lower() not in ("remote", "worldwide", "global", "anywhere"):
            outlook_reason = (
                f"Insufficient local evidence for {location} (0 local city postings; "
                f"limited sample size: {analytics.unique_postings} < {min_evidence_threshold} threshold). "
                "Directional deterministic fallback assessment only."
            )
        else:
            outlook_reason = (
                f"Limited sample size ({analytics.unique_postings} unique posting(s) < {min_evidence_threshold} threshold). "
                "Directional deterministic fallback assessment only."
            )
    else:
        outlook_reason = (
            f"Deterministic fallback assessment generated from {analytics.unique_postings} unique posting(s)."
        )

    run_notes = build_run_notes(
        original_request=original_request,
        clarifying_questions=clarifying_questions,
        clarification_answers=clarification_answers,
        analytics=analytics,
        broadening_disclosures=broadening_disclosures,
        errors=errors,
        search_metrics=search_metrics,
        min_evidence_threshold=min_evidence_threshold,
    )
    fallback_note = "AI summary unavailable; rule-based report generated."
    if fallback_note not in run_notes.relevant_limitations:
        run_notes.relevant_limitations.append(fallback_note)

    return MarketBrief(
        executive_summary=summary,
        key_insights=insights,
        recommendations=BriefRecommendations(
            suggested_job_title=role,
            salary_band=salary_band,
            top_skills=top_skills_list,
        ),
        hiring_outlook="Competitive",
        outlook_basis=outlook_basis,
        hiring_outlook_reason=outlook_reason,
        run_notes=run_notes,
    )


def build_zero_postings_market_brief(
    *,
    original_request: str,
    search_plan: Optional[dict[str, Any]],
    analytics: MarketAnalytics,
    clarifying_questions: list[str],
    clarification_answers: dict[str, Any],
    broadening_disclosures: list[str],
    errors: list[str],
    search_metrics: Optional[dict[str, Any]],
    min_evidence_threshold: int,
) -> MarketBrief:
    """Build a valid insufficient-evidence MarketBrief when 0 relevant postings are retained."""
    role = (search_plan or {}).get("original_role") or "Target Role"
    location = (search_plan or {}).get("original_location") or "Target Location"
    metrics = search_metrics or {}
    raw_fetched = int(metrics.get("total_raw_postings_fetched") or 0)
    excluded_count = int(metrics.get("irrelevant_postings_excluded") or 0)
    rejection_reasons = list(metrics.get("rejection_reasons") or [])
    skipped = dict(metrics.get("providers_skipped_and_reasons") or {})
    provider_stats = dict(metrics.get("provider_stats") or {})

    role_rejected = sum(
        1 for r in rejection_reasons if "role mismatch" in str(r.get("reason") or "").lower()
    )
    geo_rejected = sum(
        1
        for r in rejection_reasons
        if "geographic" in str(r.get("reason") or "").lower()
        or "unknown geography" in str(r.get("reason") or "").lower()
    )
    cred_skipped = [
        p
        for p, reason in skipped.items()
        if "not configured" in reason.lower() or "credential" in reason.lower()
    ]
    provider_failures = sum(int(s.get("failures") or 0) for s in provider_stats.values())

    outcome_parts: list[str] = []
    if raw_fetched == 0:
        outcome_parts.append("queried providers returned 0 raw postings")
    else:
        outcome_parts.append(f"{raw_fetched} raw posting(s) were retrieved")
        if role_rejected > 0:
            outcome_parts.append(f"{role_rejected} rejected as role-irrelevant")
        if geo_rejected > 0:
            outcome_parts.append(f"{geo_rejected} excluded due to geographic eligibility")
        if excluded_count > (role_rejected + geo_rejected):
            outcome_parts.append(f"{excluded_count} total excluded")
    if cred_skipped:
        outcome_parts.append(
            f"{len(cred_skipped)} provider(s) skipped due to missing credentials ({', '.join(sorted(cred_skipped))})"
        )
    if provider_failures > 0:
        outcome_parts.append(f"{provider_failures} provider request failure(s) occurred")

    outcome_summary = "; ".join(outcome_parts) + "."
    summary = (
        f"Zero relevant postings were retrieved for {role} in {location}, so no reliable local demand conclusion can be drawn. "
        f"No salary statistics or skills analysis are available due to insufficient evidence. "
        f"Search outcome: {outcome_summary}"
    )

    insights = [
        KeyInsight(
            insight=(
                f"Zero relevant postings were retrieved for {role} in {location}; "
                "no reliable local demand, salary, or skills conclusions can be drawn."
            ),
            confidence="Low",
            supporting_posting_count=0,
            evidence=f"DemandAnalysis reports 0 unique retained postings ({outcome_summary})",
            metric_source="demand",
            metric_value=0.0,
        )
    ]

    run_notes = build_run_notes(
        original_request=original_request,
        clarifying_questions=clarifying_questions,
        clarification_answers=clarification_answers,
        analytics=analytics,
        broadening_disclosures=broadening_disclosures,
        errors=errors,
        search_metrics=search_metrics,
        min_evidence_threshold=min_evidence_threshold,
    )
    required_notes = [
        "Zero relevant postings were retrieved.",
        "No reliable local demand conclusion can be drawn.",
        "No salary statistics are available.",
        "Skills analysis is unavailable due to insufficient evidence.",
    ]
    for note in reversed(required_notes):
        if note not in run_notes.relevant_limitations:
            run_notes.relevant_limitations.insert(0, note)

    return MarketBrief(
        executive_summary=summary,
        key_insights=insights,
        recommendations=BriefRecommendations(
            suggested_job_title=role,
            salary_band=None,
            top_skills=[],
        ),
        hiring_outlook="Competitive",
        outlook_basis="insufficient_evidence",
        hiring_outlook_reason=(
            f"Insufficient evidence: 0 relevant postings were retrieved for {role} in {location}, "
            "so no reliable local demand, compensation, or hiring outlook conclusion can be drawn."
        ),
        run_notes=run_notes,
    )


def generate_market_brief(
    *,
    original_request: str,
    search_plan: Optional[dict[str, Any]],
    analytics: MarketAnalytics,
    llm: Optional[BaseChatModel],
    clarifying_questions: Optional[list[str]] = None,
    clarification_answers: Optional[dict[str, Any]] = None,
    broadening_disclosures: Optional[list[str]] = None,
    prior_errors: Optional[list[str]] = None,
    search_metrics: Optional[dict[str, Any]] = None,
    min_evidence_threshold: int = DEFAULT_MIN_OUTLOOK_EVIDENCE_THRESHOLD,
    max_validation_retries: int = 2,
    fallback_on_validation_failure: bool = False,
) -> tuple[Optional[MarketBrief], Optional[str], Optional[str], list[str]]:
    """Generate and validate the Phase 8 MarketBrief using Gemini and verified analytics.

    Retries with explicit validation feedback up to `max_validation_retries` times on
    `BriefValidationError`. Falls back deterministically on quota/429 errors, or on
    validation/API exhaustion when `fallback_on_validation_failure=True`.
    """
    errors = list(prior_errors or [])

    if analytics.unique_postings == 0:
        zero_brief = build_zero_postings_market_brief(
            original_request=original_request,
            search_plan=search_plan,
            analytics=analytics,
            clarifying_questions=list(clarifying_questions or []),
            clarification_answers=dict(clarification_answers or {}),
            broadening_disclosures=list(broadening_disclosures or []),
            errors=errors,
            search_metrics=search_metrics,
            min_evidence_threshold=min_evidence_threshold,
        )
        return (
            zero_brief,
            render_market_brief_json(zero_brief),
            render_market_brief_markdown(zero_brief),
            errors,
        )

    if llm is None:
        errors.append("generate_market_brief used deterministic fallback: LLM unavailable.")
        fallback_brief = build_deterministic_fallback_brief(
            original_request=original_request,
            search_plan=search_plan,
            analytics=analytics,
            clarifying_questions=list(clarifying_questions or []),
            clarification_answers=dict(clarification_answers or {}),
            broadening_disclosures=list(broadening_disclosures or []),
            errors=errors,
            search_metrics=search_metrics,
            min_evidence_threshold=min_evidence_threshold,
            fallback_reason="LLM unavailable",
        )
        return (
            fallback_brief,
            render_market_brief_json(fallback_brief),
            render_market_brief_markdown(fallback_brief),
            errors,
        )

    context_payload = {
        "original_request": original_request,
        "search_plan": search_plan or {},
        "demand": analytics.demand.model_dump(),
        "compensation": analytics.compensation.model_dump(),
        "skills": analytics.skills.model_dump(),
        "min_evidence_threshold": min_evidence_threshold,
    }

    messages: list[Any] = [
        SystemMessage(content=_BRIEF_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                "Generate the structured MarketBrief draft from these verified analytics:\n"
                f"{json.dumps(context_payload, indent=2)}"
            )
        ),
    ]

    structured_llm = llm.with_structured_output(GeminiBriefDraft)
    validated_draft: Optional[GeminiBriefDraft] = None
    last_validation_error: Optional[Exception] = None
    total_attempts = max(1, 1 + max_validation_retries)

    for attempt in range(total_attempts):
        try:
            draft: GeminiBriefDraft = structured_llm.invoke(messages)
            if not isinstance(draft, GeminiBriefDraft):
                raise BriefValidationError(
                    f"Expected GeminiBriefDraft, got {type(draft).__name__}."
                )
            validated_draft = validate_brief_against_analytics(
                draft,
                analytics,
                min_evidence_threshold=min_evidence_threshold,
            )
            break
        except BriefValidationError as exc:
            last_validation_error = exc
            if attempt + 1 < total_attempts:
                messages.append(
                    HumanMessage(
                        content=(
                            f"Your previous draft failed strict evidence validation: {exc}\n"
                            "Regenerate the MarketBrief using ONLY exact numeric values present "
                            "verbatim in the analytics JSON. Do NOT compute, subtract, or invent numbers."
                        )
                    )
                )
                continue
            errors.append(f"generate_market_brief failed: {exc}")
            if fallback_on_validation_failure:
                errors.append(
                    f"generate_market_brief used deterministic fallback after {total_attempts} failed validation attempt(s)."
                )
                fallback_brief = build_deterministic_fallback_brief(
                    original_request=original_request,
                    search_plan=search_plan,
                    analytics=analytics,
                    clarifying_questions=list(clarifying_questions or []),
                    clarification_answers=dict(clarification_answers or {}),
                    broadening_disclosures=list(broadening_disclosures or []),
                    errors=errors,
                    search_metrics=search_metrics,
                    min_evidence_threshold=min_evidence_threshold,
                    fallback_reason=f"validation failure after {total_attempts} attempt(s)",
                )
                return (
                    fallback_brief,
                    render_market_brief_json(fallback_brief),
                    render_market_brief_markdown(fallback_brief),
                    errors,
                )
            return None, None, None, errors
        except Exception as exc:
            logger.warning("Gemini quota/rate-limit fallback triggered: %s", exc)
            if _is_quota_or_rate_limit_error(exc):
                errors.append(
                    f"generate_market_brief used deterministic fallback after Gemini quota/rate-limit error: {exc}"
                )
                fallback_brief = build_deterministic_fallback_brief(
                    original_request=original_request,
                    search_plan=search_plan,
                    analytics=analytics,
                    clarifying_questions=list(clarifying_questions or []),
                    clarification_answers=dict(clarification_answers or {}),
                    broadening_disclosures=list(broadening_disclosures or []),
                    errors=errors,
                    search_metrics=search_metrics,
                    min_evidence_threshold=min_evidence_threshold,
                    fallback_reason="Gemini quota/rate-limit error",
                )
                return (
                    fallback_brief,
                    render_market_brief_json(fallback_brief),
                    render_market_brief_markdown(fallback_brief),
                    errors,
                )
            errors.append(f"generate_market_brief failed: {exc}")
            if fallback_on_validation_failure:
                errors.append(
                    f"generate_market_brief used deterministic fallback after Gemini error: {exc}"
                )
                fallback_brief = build_deterministic_fallback_brief(
                    original_request=original_request,
                    search_plan=search_plan,
                    analytics=analytics,
                    clarifying_questions=list(clarifying_questions or []),
                    clarification_answers=dict(clarification_answers or {}),
                    broadening_disclosures=list(broadening_disclosures or []),
                    errors=errors,
                    search_metrics=search_metrics,
                    min_evidence_threshold=min_evidence_threshold,
                    fallback_reason="Gemini API error",
                )
                return (
                    fallback_brief,
                    render_market_brief_json(fallback_brief),
                    render_market_brief_markdown(fallback_brief),
                    errors,
                )
            return None, None, None, errors

    if validated_draft is None:
        errors.append(f"generate_market_brief failed: {last_validation_error}")
        return None, None, None, errors

    run_notes = build_run_notes(
        original_request=original_request,
        clarifying_questions=list(clarifying_questions or []),
        clarification_answers=dict(clarification_answers or {}),
        analytics=analytics,
        broadening_disclosures=list(broadening_disclosures or []),
        errors=errors,
        search_metrics=search_metrics,
        min_evidence_threshold=min_evidence_threshold,
    )

    outlook_basis = _compute_outlook_basis(analytics, search_plan, min_evidence_threshold)
    brief = MarketBrief(
        executive_summary=validated_draft.executive_summary,
        key_insights=validated_draft.key_insights,
        recommendations=validated_draft.recommendations,
        hiring_outlook=validated_draft.hiring_outlook,
        outlook_basis=outlook_basis,
        hiring_outlook_reason=validated_draft.hiring_outlook_reason,
        run_notes=run_notes,
    )
    return (
        brief,
        render_market_brief_json(brief),
        render_market_brief_markdown(brief),
        errors,
    )
