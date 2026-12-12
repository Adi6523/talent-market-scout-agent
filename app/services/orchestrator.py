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
}


def select_providers(
    *,
    location: str,
    work_mode: Optional[str],
    available_providers: dict[str, JobsProvider],
    planned_providers: Optional[list[str]] = None,
) -> list[str]:
    """Select and order providers based on location, work_mode, and coverage."""
    loc_lower = (location or "").strip().lower()
    is_india = any(hint in loc_lower for hint in _INDIAN_LOCATION_HINTS)
    is_remote = (work_mode or "").strip().lower() == "remote" or "remote" in loc_lower

    ordered: list[str] = []
    if is_india:
        if "youth4work" in available_providers:
            ordered.append("youth4work")
        if is_remote and "arbeitnow" in available_providers:
            ordered.append("arbeitnow")
    else:
        if "arbeitnow" in available_providers:
            ordered.append("arbeitnow")
        if "youth4work" in available_providers:
            ordered.append("youth4work")

    for name in planned_providers or []:
        key = name.strip().lower()
        if key in available_providers and key not in ordered:
            if is_india and key == "arbeitnow" and not is_remote:
                continue
            ordered.append(key)

    return ordered


def _broaden_role_keyword(role: str) -> str:
    """Extract a broader primary keyword from a multi-word role title."""
    tokens = [t for t in role.strip().split() if t]
    if len(tokens) <= 1:
        return role.strip()
    stop_words = {"developer", "engineer", "specialist", "analyst", "manager", "lead", "senior", "junior"}
    core = [t for t in tokens if t.lower() not in stop_words]
    return " ".join(core) if core else tokens[0]


@dataclass
class SearchExecutionResult:
    """Aggregated, deduplicated outcome of multi-provider search and expansion."""

    postings: list[JobPosting] = field(default_factory=list)
    duplicate_count: int = 0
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
    """Execute a SearchPlan across providers with up to 2 controlled expansion rounds."""
    raw_postings: list[JobPosting] = []
    history: list[dict[str, Any]] = []
    disclosures: list[str] = []
    errors: list[str] = []
    executed_keys: set[tuple[str, str, str]] = set()

    primary_providers = select_providers(
        location=plan.original_location,
        work_mode=plan.work_mode,
        available_providers=providers,
        planned_providers=plan.selected_providers,
    )
    if not primary_providers:
        primary_providers = list(providers.keys())

    def _run_batch(
        round_num: int,
        role_query: str,
        loc_query: str,
        provider_names: list[str],
        is_broadened: bool,
        reason: str,
    ) -> None:
        for prov_name in provider_names:
            provider = providers.get(prov_name)
            if provider is None:
                continue
            dedup_key = (prov_name, role_query.strip().lower(), loc_query.strip().lower())
            if dedup_key in executed_keys:
                continue
            executed_keys.add(dedup_key)

            query = JobSearchQuery(
                role=role_query,
                location=loc_query,
                seniority=plan.seniority,
                work_mode=plan.work_mode,
                limit=min(plan.target_posting_count, 100),
            )
            try:
                items = provider.search_jobs(query)
                raw_postings.extend(items)
                history.append(
                    {
                        "round": round_num,
                        "provider": prov_name,
                        "role": role_query,
                        "location": loc_query,
                        "results_count": len(items),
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
                        "results_count": 0,
                        "is_broadened": is_broadened,
                        "reason": reason,
                        "error": str(exc),
                    }
                )

    initial_loc = (
        plan.location_variations[0] if plan.location_variations else plan.original_location
    )
    _run_batch(
        0,
        plan.original_role,
        initial_loc,
        primary_providers,
        is_broadened=False,
        reason="Initial exact search",
    )

    expansion_rounds_used = 0
    dedup = deduplicate_postings(raw_postings)

    # Round 1: Broaden job-title keywords while preserving location
    if len(dedup.unique_postings) < plan.target_posting_count and max_expansion_rounds >= 1:
        expansion_rounds_used = 1
        broad_keyword = _broaden_role_keyword(plan.original_role)
        round1_roles = [broad_keyword] + [
            r for r in plan.title_variations if r.lower() != plan.original_role.lower()
        ]
        for r_query in round1_roles[:2]:
            if len(dedup.unique_postings) >= plan.target_posting_count:
                break
            _run_batch(
                1,
                r_query,
                initial_loc,
                primary_providers,
                is_broadened=True,
                reason="Round 1: broadened title keywords",
            )
            dedup = deduplicate_postings(raw_postings)
        disclosures.append(
            f"Broadened role keywords from '{plan.original_role}' (e.g., '{broad_keyword}') "
            f"in '{initial_loc}' because initial exact matches were below target ({plan.target_posting_count})."
        )

    # Round 2: Try alternative locations / remote + remaining providers
    if len(dedup.unique_postings) < plan.target_posting_count and max_expansion_rounds >= 2:
        expansion_rounds_used = 2
        alt_locations = [
            loc for loc in plan.location_variations[1:] if loc.lower() != initial_loc.lower()
        ]
        if "remote" not in [loc.lower() for loc in alt_locations] and initial_loc.lower() != "remote":
            alt_locations.append("Remote")

        all_provider_names = list(dict.fromkeys(primary_providers + list(providers.keys())))
        broad_keyword = _broaden_role_keyword(plan.original_role)

        for alt_loc in alt_locations[:2]:
            if len(dedup.unique_postings) >= plan.target_posting_count:
                break
            target_providers = (
                all_provider_names if alt_loc.lower() == "remote" else primary_providers
            )
            _run_batch(
                2,
                broad_keyword,
                alt_loc,
                target_providers,
                is_broadened=True,
                reason=f"Round 2: alternative/remote location '{alt_loc}'",
            )
            dedup = deduplicate_postings(raw_postings)
        disclosures.append(
            f"Expanded location beyond '{initial_loc}' to alternative/remote locations "
            f"({', '.join(alt_locations[:2])}) after Round 1 remained below target."
        )

    if not dedup.unique_postings:
        disclosures.append(
            f"No matching postings found for '{plan.original_role}' in '{plan.original_location}' "
            f"after {expansion_rounds_used} expansion round(s)."
        )

    return SearchExecutionResult(
        postings=dedup.unique_postings[: plan.target_posting_count],
        duplicate_count=dedup.duplicate_count,
        search_history=history,
        expansion_rounds_used=expansion_rounds_used,
        broadening_disclosures=disclosures,
        provider_errors=errors,
    )
