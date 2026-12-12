"""Multi-provider search orchestration with controlled 2-round query expansion."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from app.schemas.search_plan import SearchPlan
from app.services.deduplication import deduplicate_postings
from app.services.jobs_provider import (
    JobPosting,
    JobSearchQuery,
    JobsProvider,
    JobsProviderError,
)


_INDIAN_LOCATION_HINTS = {
    "india",
    "pune",
    "bangalore",
    "bengaluru",
    "mumbai",
    "delhi",
    "new delhi",
    "hyderabad",
    "chennai",
    "kolkata",
    "noida",
    "gurgaon",
    "gurugram",
    "ahmedabad",
    "jaipur",
    "kochi",
    "karnataka",
    "maharashtra",
}

_US_LOCATION_HINTS = {
    "usa",
    "united states",
    "u.s.",
    "texas",
    "tx",
    "austin",
    "dallas",
    "houston",
    "california",
    "new york",
    "ny",
    "seattle",
    "san francisco",
    "boston",
    "chicago",
}

_GENERIC_SINGLE_WORDS = {
    "data",
    "software",
    "engineer",
    "developer",
    "analyst",
    "manager",
    "specialist",
    "lead",
    "senior",
    "junior",
}

_ROLE_VARIANT_FALLBACKS: dict[str, list[str]] = {
    "data analyst": ["Business Data Analyst", "Reporting Analyst", "BI Analyst"],
    "software engineer": ["Software Developer", "Backend Engineer", "Full Stack Engineer"],
    "python developer": ["Python Engineer", "Backend Python Developer", "Software Developer Python"],
    "machine learning engineer": ["ML Engineer", "AI Engineer", "Data Scientist"],
    "data scientist": ["Machine Learning Engineer", "Applied Scientist", "Analytics Scientist"],
}


def _detect_geography(location: str) -> str:
    """Classify location into 'india', 'us', 'remote', or 'other'."""
    loc = (location or "").strip().lower()
    if loc in {"remote", "worldwide", "anywhere"}:
        return "remote"
    tokens = {t.strip("., ") for t in loc.replace(",", " ").split() if t.strip("., ")}
    if any(hint in loc for hint in _INDIAN_LOCATION_HINTS if " " in hint) or bool(
        tokens & _INDIAN_LOCATION_HINTS
    ):
        return "india"
    if any(hint in loc for hint in _US_LOCATION_HINTS if " " in hint) or bool(
        tokens & _US_LOCATION_HINTS
    ):
        return "us"
    return "other"


def select_providers(
    *,
    location: str,
    work_mode: Optional[str],
    available_providers: dict[str, JobsProvider],
    planned_providers: Optional[list[str]] = None,
) -> tuple[list[str], dict[str, str]]:
    """Select geographically suitable providers and record reasons for any skipped."""
    geo = _detect_geography(location)
    is_remote = (work_mode or "").strip().lower() == "remote" or geo == "remote"

    selected: list[str] = []
    skipped: dict[str, str] = {}

    if geo == "india":
        if "youth4work" in available_providers:
            selected.append("youth4work")
        if "arbeitnow" in available_providers:
            if is_remote:
                selected.append("arbeitnow")
            else:
                skipped["arbeitnow"] = (
                    "Arbeitnow covers Europe/UK/international remote roles and lacks Indian local coverage."
                )
    elif geo == "us":
        if "youth4work" in available_providers:
            skipped["youth4work"] = (
                "Youth4work only covers Indian jobs and does not support US geographic searches."
            )
        if "arbeitnow" in available_providers:
            if is_remote:
                selected.append("arbeitnow")
            else:
                skipped["arbeitnow"] = (
                    "Arbeitnow primarily covers Europe/UK/international remote roles with limited US local coverage."
                )
    else:
        for name in planned_providers or []:
            key = name.strip().lower()
            if key in available_providers and key not in selected:
                selected.append(key)
        for name in ("arbeitnow", "youth4work"):
            if name in available_providers and name not in selected:
                selected.append(name)

    return selected, skipped


def get_meaningful_role_variants(
    original_role: str,
    planned_variations: Optional[list[str]] = None,
) -> list[str]:
    """Return meaningful multi-word role variants, excluding generic 1-word broadenings."""
    orig = original_role.strip()
    orig_lower = orig.lower()
    candidates: list[str] = []

    for variant in planned_variations or []:
        v = variant.strip()
        if not v or v.lower() == orig_lower:
            continue
        if len(orig.split()) >= 2 and v.lower() in _GENERIC_SINGLE_WORDS:
            continue
        if v.lower() not in [c.lower() for c in candidates]:
            candidates.append(v)

    for fallback in _ROLE_VARIANT_FALLBACKS.get(orig_lower, []):
        if fallback.lower() != orig_lower and fallback.lower() not in [c.lower() for c in candidates]:
            candidates.append(fallback)

    return candidates


def _is_posting_relevant(
    posting: JobPosting,
    target_role: str,
    target_location: str,
) -> bool:
    """Check basic role and geographic relevance without discarding valid variants."""
    geo = _detect_geography(target_location)
    loc_lower = (posting.location or "").strip().lower()
    if geo == "us" and any(h in loc_lower for h in _INDIAN_LOCATION_HINTS):
        return False
    if geo == "india" and any(
        h in loc_lower for h in ("berlin", "munich", "germany", "london", "uk")
    ):
        return False
    return True


@dataclass
class SearchExecutionResult:
    """Aggregated, deduplicated, and reconciled outcome of multi-provider search."""

    postings: list[JobPosting] = field(default_factory=list)
    total_raw_postings_fetched: int = 0
    irrelevant_postings_excluded: int = 0
    duplicate_count: int = 0
    unique_postings_after_deduplication: int = 0
    truncated_postings_count: int = 0
    providers_selected: list[str] = field(default_factory=list)
    providers_skipped_and_reasons: dict[str, str] = field(default_factory=dict)
    search_history: list[dict[str, Any]] = field(default_factory=list)
    expansion_rounds_used: int = 0
    broadening_disclosures: list[str] = field(default_factory=list)
    provider_errors: list[str] = field(default_factory=list)


def execute_search_plan(
    plan: SearchPlan,
    providers: dict[str, JobsProvider],
    *,
    max_expansion_rounds: int = 2,
) -> SearchExecutionResult:
    """Execute a SearchPlan across geographically suitable providers (max 2 expansion rounds)."""
    relevant_postings: list[JobPosting] = []
    total_raw = 0
    irrelevant_excluded = 0
    history: list[dict[str, Any]] = []
    disclosures: list[str] = []
    errors: list[str] = []
    executed_keys: set[tuple[str, str, str, Optional[str]]] = set()

    selected_providers, skipped_providers = select_providers(
        location=plan.original_location,
        work_mode=plan.work_mode,
        available_providers=providers,
        planned_providers=plan.selected_providers,
    )
    for prov_name, reason in skipped_providers.items():
        disclosures.append(f"Skipped provider '{prov_name}': {reason}")

    def _run_batch(
        round_num: int,
        role_query: str,
        loc_query: str,
        provider_names: list[str],
        *,
        work_mode_override: Optional[str] = None,
        is_broadened: bool,
        reason: str,
    ) -> None:
        nonlocal total_raw, irrelevant_excluded
        effective_mode = work_mode_override or plan.work_mode
        for prov_name in provider_names:
            provider = providers.get(prov_name)
            if provider is None:
                continue
            dedup_key = (
                prov_name,
                role_query.strip().lower(),
                loc_query.strip().lower(),
                effective_mode,
            )
            if dedup_key in executed_keys:
                continue
            executed_keys.add(dedup_key)

            query = JobSearchQuery(
                role=role_query,
                location=loc_query,
                seniority=plan.seniority,
                work_mode=effective_mode,
                limit=min(plan.target_posting_count, 100),
            )
            try:
                items = provider.search_jobs(query)
                total_raw += len(items)
                kept = 0
                for item in items:
                    if _is_posting_relevant(item, plan.original_role, plan.original_location):
                        relevant_postings.append(item)
                        kept += 1
                    else:
                        irrelevant_excluded += 1
                history.append(
                    {
                        "round": round_num,
                        "provider": prov_name,
                        "role": role_query,
                        "location": loc_query,
                        "work_mode": effective_mode,
                        "results_count": len(items),
                        "relevant_count": kept,
                        "is_broadened": is_broadened,
                        "reason": reason,
                    }
                )
            except JobsProviderError as exc:
                err_msg = f"{prov_name} failed for ({role_query}, {loc_query}): {exc}"
                errors.append(err_msg)
                history.append(
                    {
                        "round": round_num,
                        "provider": prov_name,
                        "role": role_query,
                        "location": loc_query,
                        "work_mode": effective_mode,
                        "results_count": 0,
                        "relevant_count": 0,
                        "is_broadened": is_broadened,
                        "reason": reason,
                        "error": str(exc),
                    }
                )

    initial_loc = (
        plan.location_variations[0] if plan.location_variations else plan.original_location
    )
    if selected_providers:
        _run_batch(
            0,
            plan.original_role,
            initial_loc,
            selected_providers,
            is_broadened=False,
            reason="Initial exact search",
        )

    expansion_rounds_used = 0
    dedup = deduplicate_postings(relevant_postings)
    role_variants = get_meaningful_role_variants(plan.original_role, plan.title_variations)

    # Round 1: Meaningful role variants while preserving original location
    if (
        selected_providers
        and len(dedup.unique_postings) < plan.target_posting_count
        and max_expansion_rounds >= 1
        and role_variants
    ):
        expansion_rounds_used = 1
        for variant in role_variants[:2]:
            if len(dedup.unique_postings) >= plan.target_posting_count:
                break
            _run_batch(
                1,
                variant,
                initial_loc,
                selected_providers,
                is_broadened=True,
                reason="Round 1: meaningful role variant",
            )
            dedup = deduplicate_postings(relevant_postings)
        disclosures.append(
            f"Expanded role search from '{plan.original_role}' to meaningful variants "
            f"({', '.join(role_variants[:2])}) in '{initial_loc}'."
        )

    # Round 2: Geographically compatible remote fallback (strictly filtered)
    if (
        len(dedup.unique_postings) < plan.target_posting_count
        and max_expansion_rounds >= 2
    ):
        geo = _detect_geography(plan.original_location)
        remote_providers, _ = select_providers(
            location=plan.original_location,
            work_mode="remote",
            available_providers=providers,
        )
        if remote_providers:
            expansion_rounds_used = 2
            query_role = plan.original_role
            for prov_name in remote_providers:
                if len(dedup.unique_postings) >= plan.target_posting_count:
                    break
                if prov_name == "arbeitnow":
                    # Pass target location so Arbeitnow enforces country/worldwide remote eligibility
                    _run_batch(
                        2,
                        query_role,
                        plan.original_location,
                        [prov_name],
                        work_mode_override="remote",
                        is_broadened=True,
                        reason=f"Round 2: remote-eligible listings for '{plan.original_location}'",
                    )
                else:
                    # Youth4work remote search uses work-from-home filter (India only)
                    if geo == "india":
                        _run_batch(
                            2,
                            query_role,
                            "Remote",
                            [prov_name],
                            work_mode_override="remote",
                            is_broadened=True,
                            reason="Round 2: Youth4work work-from-home fallback (India)",
                        )
                dedup = deduplicate_postings(relevant_postings)
            disclosures.append(
                f"Expanded Round 2 to geographically filtered remote listings for '{plan.original_location}'."
            )

    if not dedup.unique_postings:
        disclosures.append(
            f"No geographically relevant postings found for '{plan.original_role}' in '{plan.original_location}' "
            f"after {expansion_rounds_used} expansion round(s)."
        )

    retained = dedup.unique_postings[: plan.target_posting_count]
    truncated = max(0, len(dedup.unique_postings) - len(retained))

    return SearchExecutionResult(
        postings=retained,
        total_raw_postings_fetched=total_raw,
        irrelevant_postings_excluded=irrelevant_excluded,
        duplicate_count=dedup.duplicate_count,
        unique_postings_after_deduplication=len(dedup.unique_postings),
        truncated_postings_count=truncated,
        providers_selected=selected_providers,
        providers_skipped_and_reasons=skipped_providers,
        search_history=history,
        expansion_rounds_used=expansion_rounds_used,
        broadening_disclosures=disclosures,
        provider_errors=errors,
    )
