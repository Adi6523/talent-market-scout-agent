"""Multi-provider search orchestration with controlled 2-round query expansion."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import re
from typing import Any, Literal, Optional

from app.schemas.search_plan import SearchPlan
from app.services.adzuna_provider import AdzunaJobsProvider
from app.services.analytics import (
    classify_posting_geography,
    is_same_country_posting,
)
from app.services.arbeitnow_provider import ArbeitnowJobsProvider
from app.services.ashby_provider import AshbyJobsProvider
from app.services.deduplication import deduplicate_postings
from app.services.greenhouse_provider import GreenhouseJobsProvider
from app.services.himalayas_provider import HimalayasJobsProvider
from app.services.jobicy_provider import JobicyJobsProvider
from app.services.jobs_provider import (
    JobPosting,
    JobSearchQuery,
    JobsProvider,
    JobsProviderError,
)
from app.services.jooble_provider import JoobleJobsProvider
from app.services.lever_provider import LeverJobsProvider
from app.services.remotive_provider import RemotiveJobsProvider
from app.services.usajobs_provider import USAJobsProvider
from app.services.youth4work_provider import Youth4workJobsProvider
from app.services.yubhub_provider import YubhubJobsProvider
from app.utils.config import Settings, load_settings


def build_configured_providers(
    settings: Optional[Settings] = None,
) -> tuple[dict[str, JobsProvider], dict[str, str]]:
    """Instantiate configured job providers, skipping unconfigured ones gracefully."""
    cfg = settings or load_settings(require_api_key=False)
    enabled = set(cfg.enabled_providers) if cfg.enabled_providers is not None else None

    providers: dict[str, JobsProvider] = {}
    unconfigured_reasons: dict[str, str] = {}

    def _is_enabled(name: str) -> bool:
        return enabled is None or name in enabled

    if _is_enabled("adzuna"):
        adzuna = AdzunaJobsProvider(
            app_id=cfg.adzuna_app_id,
            app_key=cfg.adzuna_app_key,
            base_url=cfg.adzuna_base_url,
            timeout_seconds=cfg.jobs_timeout_seconds,
        )
        if adzuna.is_configured():
            providers["adzuna"] = adzuna
        else:
            unconfigured_reasons["adzuna"] = (
                "ADZUNA_APP_ID / ADZUNA_APP_KEY not configured in environment."
            )

    if _is_enabled("jooble"):
        jooble = JoobleJobsProvider(
            api_key=cfg.jooble_api_key,
            host=cfg.jooble_host,
            timeout_seconds=cfg.jobs_timeout_seconds,
        )
        if jooble.is_configured():
            providers["jooble"] = jooble
        else:
            unconfigured_reasons["jooble"] = (
                "JOOBLE_API_KEY not configured in environment."
            )

    if _is_enabled("youth4work"):
        providers["youth4work"] = Youth4workJobsProvider(
            base_url=cfg.youth4work_base_url,
            timeout_seconds=cfg.jobs_timeout_seconds,
        )

    if _is_enabled("arbeitnow"):
        providers["arbeitnow"] = ArbeitnowJobsProvider(
            base_url=cfg.arbeitnow_base_url,
            timeout_seconds=cfg.jobs_timeout_seconds,
        )

    if _is_enabled("jobicy"):
        providers["jobicy"] = JobicyJobsProvider(
            base_url=cfg.jobicy_base_url,
            timeout_seconds=cfg.jobs_timeout_seconds,
        )

    if _is_enabled("yubhub"):
        providers["yubhub"] = YubhubJobsProvider(
            base_url=cfg.yubhub_base_url,
            timeout_seconds=cfg.jobs_timeout_seconds,
        )

    if _is_enabled("himalayas"):
        providers["himalayas"] = HimalayasJobsProvider(
            base_url=cfg.himalayas_base_url,
            timeout_seconds=cfg.jobs_timeout_seconds,
        )

    if _is_enabled("remotive"):
        providers["remotive"] = RemotiveJobsProvider(
            base_url=cfg.remotive_base_url,
            timeout_seconds=cfg.jobs_timeout_seconds,
        )

    if _is_enabled("greenhouse"):
        gh = GreenhouseJobsProvider(
            board_tokens=cfg.greenhouse_boards,
            timeout_seconds=cfg.jobs_timeout_seconds,
        )
        if gh.is_configured():
            providers["greenhouse"] = gh
        else:
            unconfigured_reasons["greenhouse"] = "GREENHOUSE_BOARD_TOKENS not configured."

    if _is_enabled("lever"):
        lv = LeverJobsProvider(
            companies=cfg.lever_companies,
            timeout_seconds=cfg.jobs_timeout_seconds,
        )
        if lv.is_configured():
            providers["lever"] = lv
        else:
            unconfigured_reasons["lever"] = "LEVER_COMPANIES not configured."

    if _is_enabled("ashby"):
        ab = AshbyJobsProvider(
            board_names=cfg.ashby_boards,
            timeout_seconds=cfg.jobs_timeout_seconds,
        )
        if ab.is_configured():
            providers["ashby"] = ab
        else:
            unconfigured_reasons["ashby"] = "ASHBY_BOARDS not configured."

    if _is_enabled("usajobs"):
        uj = USAJobsProvider(
            api_key=cfg.usajobs_api_key,
            user_agent=cfg.usajobs_user_agent,
            base_url=cfg.usajobs_base_url,
            timeout_seconds=cfg.jobs_timeout_seconds,
        )
        if uj.is_configured():
            providers["usajobs"] = uj
        else:
            unconfigured_reasons["usajobs"] = (
                "USAJOBS_API_KEY / USAJOBS_USER_AGENT not configured in environment."
            )

    return providers, unconfigured_reasons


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
        for name in ("adzuna", "jooble", "youth4work", "greenhouse", "lever", "ashby"):
            if name in available_providers:
                selected.append(name)
        if "usajobs" in available_providers:
            skipped["usajobs"] = "USAJOBS only covers US federal positions."
        for name, reason in (
            (
                "arbeitnow",
                "Arbeitnow covers Europe/UK/international remote roles and lacks Indian local coverage.",
            ),
            (
                "jobicy",
                "Jobicy provides remote-only listings and is reserved for remote searches/fallback.",
            ),
            (
                "yubhub",
                "YubHub covers US, UK, Germany, Canada, France, Australia, New Zealand, and international remote roles, lacking Indian local coverage.",
            ),
            (
                "himalayas",
                "Himalayas provides remote-only listings and is reserved for remote searches/fallback.",
            ),
            (
                "remotive",
                "Remotive provides remote-only listings and is reserved for remote searches/fallback.",
            ),
        ):
            if name in available_providers:
                if is_remote:
                    selected.append(name)
                else:
                    skipped[name] = reason
    elif geo == "us":
        for name in ("adzuna", "jooble", "yubhub", "usajobs", "greenhouse", "lever", "ashby"):
            if name in available_providers:
                selected.append(name)
        if "youth4work" in available_providers:
            skipped["youth4work"] = (
                "Youth4work only covers Indian jobs and does not support US geographic searches."
            )
        for name, reason in (
            (
                "arbeitnow",
                "Arbeitnow primarily covers Europe/UK/international remote roles with limited US local coverage.",
            ),
            (
                "jobicy",
                "Jobicy provides remote-only listings and is reserved for remote searches/fallback.",
            ),
            (
                "himalayas",
                "Himalayas provides remote-only listings and is reserved for remote searches/fallback.",
            ),
            (
                "remotive",
                "Remotive provides remote-only listings and is reserved for remote searches/fallback.",
            ),
        ):
            if name in available_providers:
                if is_remote:
                    selected.append(name)
                else:
                    skipped[name] = reason
    elif geo == "remote":
        for name in (
            "jobicy",
            "himalayas",
            "remotive",
            "yubhub",
            "arbeitnow",
            "greenhouse",
            "lever",
            "ashby",
            "adzuna",
            "jooble",
            "youth4work",
            "usajobs",
        ):
            if name in available_providers:
                selected.append(name)
    else:
        for name in ("adzuna", "yubhub", "arbeitnow", "jooble", "greenhouse", "lever", "ashby", "youth4work"):
            if name in available_providers and name not in selected:
                selected.append(name)
        if "usajobs" in available_providers:
            skipped["usajobs"] = "USAJOBS only covers US federal positions."
        for name, reason in (
            (
                "jobicy",
                "Jobicy provides remote-only listings and is reserved for remote searches/fallback.",
            ),
            (
                "himalayas",
                "Himalayas provides remote-only listings and is reserved for remote searches/fallback.",
            ),
            (
                "remotive",
                "Remotive provides remote-only listings and is reserved for remote searches/fallback.",
            ),
        ):
            if name in available_providers:
                if is_remote:
                    selected.append(name)
                else:
                    skipped[name] = reason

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


_UNRELATED_ROLE_FAMILY_KEYWORDS: tuple[str, ...] = (
    "payroll",
    "hris",
    "people systems",
    "people operations",
    "human resources",
    "talent acquisition",
    "recruiter",
    "recruiting",
    "benefits administrator",
    "compensation & benefits",
    "account executive",
    "sales representative",
    "business development representative",
    "registered nurse",
    "pharmacist",
    "paralegal",
    "bookkeeper",
)

_SOFTWARE_ENGINEER_TITLE_MARKERS: tuple[str, ...] = (
    "software engineer",
    "software developer",
    "software development engineer",
    "backend engineer",
    "backend developer",
    "back-end engineer",
    "back-end developer",
    "frontend engineer",
    "frontend developer",
    "front-end engineer",
    "front-end developer",
    "full stack engineer",
    "full stack developer",
    "full-stack engineer",
    "full-stack developer",
    "python developer",
    "java developer",
    "node.js developer",
    "nodejs developer",
    "react developer",
)

_SOFTWARE_ENGINEER_EXCLUDED_MARKERS: tuple[str, ...] = (
    "software support",
    "software sales",
    "software qa",
    "software tester",
    "qa analyst",
    "qa engineer",
    "test engineer",
    "testing & qa",
    "devops",
    "data engineer",
    "engineering manager",
    "technical support",
    "customer support",
)

_DATA_ANALYST_TITLE_MARKERS: tuple[str, ...] = (
    "data analyst",
    "bi analyst",
    "business intelligence",
    "reporting analyst",
    "analytics engineer",
    "product analyst",
    "quantitative analyst",
    "data analytics",
)

_DATA_ANALYST_RESPONSIBILITY_MARKERS: tuple[str, ...] = (
    "sql",
    "python",
    "tableau",
    "power bi",
    "looker",
    "data visualization",
    "data modeling",
    "data warehouse",
    "etl",
    "pandas",
    "statistical analysis",
    "a/b testing",
)


def is_role_relevant(posting: JobPosting, target_role: str) -> bool:
    """Evaluate title and description relevance while rejecting clearly unrelated role families."""
    role_lower = (target_role or "").strip().lower()
    if not role_lower:
        return True

    title_lower = (posting.title or "").strip().lower()
    if not title_lower:
        return False

    desc_lower = (posting.description or "").strip().lower()
    skills_lower = " ".join(s.lower() for s in (posting.skills or []))
    body_text = f"{desc_lower} {skills_lower}".strip()

    variants = [role_lower] + [
        v.lower() for v in get_meaningful_role_variants(target_role)
    ]

    # Exact or variant phrase match in title (e.g., "Business Data Analyst", "Junior Data Analyst")
    title_matches_variant = any(v in title_lower for v in variants)

    # Detect clearly unrelated role families in title (e.g., HRIS, Payroll, People Operations)
    has_unrelated_title_family = any(
        kw in title_lower for kw in _UNRELATED_ROLE_FAMILY_KEYWORDS
    )
    if has_unrelated_title_family and not title_matches_variant:
        return False

    # Dedicated Software Engineer / Software Developer matching without broad generic token leaks
    if "software engineer" in role_lower or "software developer" in role_lower:
        if any(excl in title_lower for excl in _SOFTWARE_ENGINEER_EXCLUDED_MARKERS):
            return False
        return any(marker in title_lower for marker in _SOFTWARE_ENGINEER_TITLE_MARKERS)

    # If title matches a meaningful variant (and isn't an unrelated family), retain it
    if title_matches_variant:
        return True

    # Special handling for Data Analyst searches so generic "analyst"/"data" words don't leak HR/payroll jobs
    if "data analyst" in role_lower or "analytics" in role_lower:
        if any(marker in title_lower for marker in _DATA_ANALYST_TITLE_MARKERS):
            return True
        if "analyst" in title_lower:
            # Allow adjacent analyst titles only if description/skills confirm data-analytics work
            # and not HR/payroll dominance.
            has_unrelated_body = any(
                kw in body_text for kw in ("international payroll", "hris", "adp workforce", "people operations")
            )
            has_analytics_body = any(
                marker in body_text for marker in _DATA_ANALYST_RESPONSIBILITY_MARKERS
            )
            return has_analytics_body and not has_unrelated_body
        return False

    # General role fallback: require significant non-generic token overlap in title
    generic_tokens = {"senior", "junior", "lead", "staff", "principal", "associate", "engineer", "developer", "analyst", "manager", "specialist"}
    role_tokens = [t for t in role_lower.split() if len(t) > 1]
    meaningful_tokens = [t for t in role_tokens if t not in generic_tokens] or role_tokens
    if any(tok in title_lower for tok in meaningful_tokens):
        return True

    return all(tok in title_lower for tok in role_tokens)


_SENIORITY_STAFF_RE = re.compile(
    r"\b(?:staff|principal|distinguished|fellow|chief\s+architect|architect)\b",
    re.IGNORECASE,
)
_SENIORITY_LEAD_MANAGER_RE = re.compile(
    r"\b(?:engineering\s+manager|tech\s+lead|team\s+lead|lead|manager|director|vp|vice\s+president|head\s+of)\b",
    re.IGNORECASE,
)
_SENIORITY_SENIOR_RE = re.compile(
    r"\b(?:senior|sr\.?|iii|iv|level\s*[345]|l[567])\b",
    re.IGNORECASE,
)
_SENIORITY_MID_RE = re.compile(
    r"\b(?:mid[\s-]*level|intermediate|ii|level\s*2)\b",
    re.IGNORECASE,
)
_SENIORITY_JUNIOR_RE = re.compile(
    r"\b(?:junior|jr\.?|entry[\s-]*level|fresher|graduate|grad|intern|internship|trainee|apprentice|associate|level\s*1)\b",
    re.IGNORECASE,
)
_EXPERIENCE_SENIOR_RE = re.compile(r"\b(?:[5-9]|1\d)\+?\s*(?:years?|yrs?)\b", re.IGNORECASE)
_EXPERIENCE_JUNIOR_RE = re.compile(r"\b(?:0[\s-]*[12]|1[\s-]*2|0\+?)\s*(?:years?|yrs?)\b", re.IGNORECASE)


def classify_posting_seniority(
    posting: JobPosting,
) -> Literal["junior", "mid", "senior", "staff_principal", "lead_manager", "unknown"]:
    """Deterministically classify a posting's seniority level, returning 'unknown' if absent."""
    title = (posting.title or "").strip()
    exp = (posting.experience or "").strip()

    if _SENIORITY_STAFF_RE.search(title):
        return "staff_principal"
    if _SENIORITY_LEAD_MANAGER_RE.search(title):
        return "lead_manager"
    if _SENIORITY_SENIOR_RE.search(title):
        return "senior"
    if _SENIORITY_JUNIOR_RE.search(title):
        return "junior"
    if _SENIORITY_MID_RE.search(title):
        return "mid"

    if exp:
        if _SENIORITY_STAFF_RE.search(exp):
            return "staff_principal"
        if _SENIORITY_SENIOR_RE.search(exp) or _EXPERIENCE_SENIOR_RE.search(exp):
            return "senior"
        if _SENIORITY_JUNIOR_RE.search(exp) or _EXPERIENCE_JUNIOR_RE.search(exp):
            return "junior"
        if _SENIORITY_MID_RE.search(exp):
            return "mid"

    return "unknown"


def _normalize_target_seniority(target_seniority: Optional[str]) -> Optional[str]:
    low = (target_seniority or "").strip().lower()
    if not low:
        return None
    if any(k in low for k in ("staff", "principal", "architect")):
        return "staff_principal"
    if any(k in low for k in ("lead", "manager", "director", "head")):
        return "lead_manager"
    if any(k in low for k in ("senior", "sr")):
        return "senior"
    if any(k in low for k in ("junior", "jr", "entry", "fresher", "intern", "graduate", "associate")):
        return "junior"
    if "mid" in low:
        return "mid"
    return None


def is_seniority_compatible(
    posting: JobPosting,
    target_seniority: Optional[str],
) -> tuple[bool, Optional[str]]:
    """Enforce deterministic seniority eligibility when user specifies seniority."""
    norm_target = _normalize_target_seniority(target_seniority)
    if not norm_target:
        return True, None

    posting_level = classify_posting_seniority(posting)
    if norm_target == "junior":
        if posting_level == "unknown":
            return (
                False,
                f"Seniority mismatch (unknown_seniority): '{posting.title}' has no verified Junior seniority indicator.",
            )
        if posting_level != "junior":
            return (
                False,
                f"Seniority mismatch: '{posting.title}' ({posting_level}) is not eligible for Junior target.",
            )
    elif norm_target == "mid":
        if posting_level == "unknown":
            return (
                False,
                f"Seniority mismatch (unknown_seniority): '{posting.title}' has no verified Mid-level seniority indicator.",
            )
        if posting_level != "mid":
            return (
                False,
                f"Seniority mismatch: '{posting.title}' ({posting_level}) does not match Mid-level target.",
            )
    elif norm_target == "senior":
        if posting_level == "unknown":
            return (
                False,
                f"Seniority mismatch (unknown_seniority): '{posting.title}' has no verified Senior seniority indicator.",
            )
        if posting_level != "senior":
            return (
                False,
                f"Seniority mismatch: '{posting.title}' ({posting_level}) does not match Senior target.",
            )
    elif norm_target in ("staff_principal", "lead_manager"):
        if posting_level == "unknown":
            return (
                False,
                f"Seniority mismatch (unknown_seniority): '{posting.title}' has no verified {target_seniority} indicator.",
            )
        if posting_level in ("junior", "mid"):
            return (
                False,
                f"Seniority mismatch: '{posting.title}' ({posting_level}) does not match {target_seniority} target.",
            )

    return True, None


def is_work_mode_compatible(
    posting: JobPosting,
    target_work_mode: Optional[str],
) -> tuple[bool, Optional[str]]:
    """Enforce explicit work-mode preferences without relaxing onsite/hybrid into remote-only."""
    target = (target_work_mode or "").strip().lower()
    if not target:
        return True, None

    posting_mode = (posting.work_mode or "").strip().lower()
    is_remote_only_source = posting.source in ("jobicy", "remotive", "himalayas")
    if target == "onsite" and (posting_mode == "remote" or is_remote_only_source):
        return False, f"Work-mode mismatch: remote posting '{posting.title}' does not match onsite requirement."
    if target == "remote" and posting_mode in ("onsite", "hybrid"):
        return False, f"Work-mode mismatch: {posting_mode} posting '{posting.title}' does not match remote requirement."
    if target == "hybrid":
        if posting_mode in ("remote", "onsite") or is_remote_only_source:
            return False, f"Work-mode mismatch: '{posting.title}' ({posting_mode or posting.source}) does not match hybrid requirement."
    return True, None


def evaluate_posting_relevance(
    posting: JobPosting,
    target_role: str,
    target_location: str,
    *,
    target_seniority: Optional[str] = None,
    target_work_mode: Optional[str] = None,
) -> tuple[bool, Optional[str]]:
    """Evaluate role, seniority, work-mode, and strict geographic eligibility."""
    if not is_role_relevant(posting, target_role):
        return (
            False,
            f"Role mismatch: '{posting.title}' does not match target role '{target_role}'.",
        )

    seniority_ok, seniority_reason = is_seniority_compatible(posting, target_seniority)
    if not seniority_ok:
        return False, seniority_reason

    mode_ok, mode_reason = is_work_mode_compatible(posting, target_work_mode)
    if not mode_ok:
        return False, mode_reason

    geo = _detect_geography(target_location)
    loc_lower = (posting.location or "").strip().lower()
    is_remote_posting = (posting.work_mode or "").strip().lower() == "remote"

    # Reject postings explicitly restricted to a different country
    if geo == "us" and any(h in loc_lower for h in _INDIAN_LOCATION_HINTS):
        return False, f"Geographic mismatch: '{posting.location}' is outside target US market."
    if geo == "india" and any(
        h in loc_lower
        for h in (
            "berlin",
            "munich",
            "germany",
            "london",
            "uk",
            "united kingdom",
            "usa",
            "united states",
            "us only",
            "us-remote",
            "us - remote",
            "remote, us",
            "remote - us",
            "u.s.",
            "san francisco",
            "new york",
            "seattle",
            "chicago",
            "austin",
            "texas",
            "california",
            "boston",
            "canada",
            "australia",
        )
    ):
        return (
            False,
            f"Geographic mismatch: '{posting.location}' is restricted outside India.",
        )

    geo_class = classify_posting_geography(posting, target_location)
    explicit_work_mode = (target_work_mode or "").strip().lower()
    if geo in ("india", "us"):
        if explicit_work_mode == "remote":
            if geo_class in ("country_remote", "worldwide_remote"):
                return True, None
            if geo_class == "local_city" and is_remote_posting:
                return True, None
            if geo_class == "unknown":
                return (
                    False,
                    f"Unknown geographic eligibility ('{posting.location or 'None'}') cannot be verified for '{target_location}'.",
                )
            return (
                False,
                f"Work-mode/geographic mismatch: non-remote posting '{posting.location}' does not satisfy Remote requirement.",
            )

        if geo_class in ("local_city", "other_same_country", "country_remote", "worldwide_remote"):
            return True, None
        if geo_class == "other_country" and is_same_country_posting(posting, target_location):
            return True, None
        if geo_class == "unknown":
            return (
                False,
                f"Unknown geographic eligibility ('{posting.location or 'None'}') cannot be verified for '{target_location}'.",
            )
        return (
            False,
            f"Geographic eligibility mismatch: '{posting.location}' does not cover '{target_location}'.",
        )

    if geo == "remote" and geo_class == "other_country":
        return (
            False,
            f"Geographic eligibility mismatch: '{posting.location}' is country-restricted rather than worldwide remote.",
        )

    if geo == "remote" and geo_class == "unknown" and not is_remote_posting and loc_lower != "remote":
        return (
            False,
            f"Unknown geographic eligibility ('{posting.location or 'None'}') cannot be verified as worldwide remote.",
        )

    return True, None


def _is_posting_relevant(
    posting: JobPosting,
    target_role: str,
    target_location: str,
) -> bool:
    """Check role and geographic relevance without discarding valid variants."""
    ok, _ = evaluate_posting_relevance(posting, target_role, target_location)
    return ok


@dataclass
class SearchExecutionResult:
    """Aggregated, deduplicated, and reconciled outcome of multi-provider search."""

    postings: list[JobPosting] = field(default_factory=list)
    total_raw_postings_fetched: int = 0
    irrelevant_postings_excluded: int = 0
    rejection_reasons: list[dict[str, str]] = field(default_factory=list)
    duplicate_count: int = 0
    unique_postings_after_deduplication: int = 0
    truncated_postings_count: int = 0
    providers_selected: list[str] = field(default_factory=list)
    providers_skipped_and_reasons: dict[str, str] = field(default_factory=dict)
    providers_remote_fallback: dict[str, str] = field(default_factory=dict)
    provider_execution_status: dict[str, str] = field(default_factory=dict)
    provider_stats: dict[str, dict[str, int]] = field(default_factory=dict)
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
    rejection_reasons: list[dict[str, str]] = []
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
    initial_skipped = dict(skipped_providers)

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
        pending_jobs: list[tuple[str, JobsProvider]] = []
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
            pending_jobs.append((prov_name, provider))

        if not pending_jobs:
            return

        query = JobSearchQuery(
            role=role_query,
            location=loc_query,
            seniority=plan.seniority,
            work_mode=effective_mode,
            limit=min(plan.target_posting_count, 100),
        )

        def _invoke(item: tuple[str, JobsProvider]) -> tuple[str, Optional[list[JobPosting]], Optional[JobsProviderError]]:
            p_name, prov = item
            try:
                return p_name, prov.search_jobs(query), None
            except JobsProviderError as exc:
                return p_name, None, exc

        if len(pending_jobs) == 1:
            outcomes = [_invoke(pending_jobs[0])]
        else:
            with ThreadPoolExecutor(max_workers=min(4, len(pending_jobs))) as pool:
                outcomes = list(pool.map(_invoke, pending_jobs))

        for prov_name, items, exc in outcomes:
            if exc is not None:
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
                continue

            raw_items = items or []
            total_raw += len(raw_items)
            kept = 0
            for item in raw_items:
                ok, reason_msg = evaluate_posting_relevance(
                    item,
                    plan.original_role,
                    plan.original_location,
                    target_seniority=plan.seniority,
                    target_work_mode=plan.work_mode,
                )
                if ok:
                    relevant_postings.append(item)
                    kept += 1
                else:
                    irrelevant_excluded += 1
                    if reason_msg:
                        rejection_reasons.append(
                            {
                                "provider": prov_name,
                                "title": item.title,
                                "location": item.location or "",
                                "reason": reason_msg,
                            }
                        )
            history.append(
                {
                    "round": round_num,
                    "provider": prov_name,
                    "role": role_query,
                    "location": loc_query,
                    "work_mode": effective_mode,
                    "results_count": len(raw_items),
                    "relevant_count": kept,
                    "is_broadened": is_broadened,
                    "reason": reason,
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

    # Round 2: Geographically compatible remote fallback (only when work_mode allows remote)
    explicit_mode = (plan.work_mode or "").strip().lower()
    if (
        len(dedup.unique_postings) < plan.target_posting_count
        and max_expansion_rounds >= 2
        and explicit_mode not in ("onsite", "hybrid")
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
                if prov_name in ("arbeitnow", "jobicy", "yubhub", "himalayas", "remotive"):
                    # Pass target location so Arbeitnow/Jobicy enforce country/worldwide remote eligibility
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
        stat = provider_stats.setdefault(
            p.source,
            {
                "raw_results": 0,
                "relevant_results": 0,
                "unique_results": 0,
                "retained_results": 0,
                "failures": 0,
            },
        )
        stat["unique_results"] += 1
    for p in retained:
        stat = provider_stats.setdefault(
            p.source,
            {
                "raw_results": 0,
                "relevant_results": 0,
                "unique_results": 0,
                "retained_results": 0,
                "failures": 0,
            },
        )
        stat["retained_results"] += 1

    executed_in_history = {
        str(entry.get("provider"))
        for entry in history
        if entry.get("provider")
    }
    fully_skipped_providers: dict[str, str] = {}
    remote_fallback_providers: dict[str, str] = {}
    for prov_name, reason in initial_skipped.items():
        if prov_name in executed_in_history:
            remote_fallback_providers[prov_name] = (
                f"{reason} Executed during Round 2 remote fallback."
            )
            disclosures.append(
                f"Provider '{prov_name}' skipped for local search ({reason}) and executed in Round 2 remote fallback."
            )
        else:
            fully_skipped_providers[prov_name] = reason
            disclosures.append(f"Skipped provider '{prov_name}': {reason}")

    provider_execution_status: dict[str, str] = {}
    for prov_name, stat in provider_stats.items():
        if int(stat.get("failures") or 0) > 0:
            provider_execution_status[prov_name] = "failed"
        elif prov_name in remote_fallback_providers:
            provider_execution_status[prov_name] = "remote_fallback_only"
        else:
            provider_execution_status[prov_name] = "executed"
    for prov_name in fully_skipped_providers:
        provider_execution_status.setdefault(prov_name, "skipped")

    return SearchExecutionResult(
        postings=retained,
        total_raw_postings_fetched=total_raw,
        irrelevant_postings_excluded=irrelevant_excluded,
        rejection_reasons=rejection_reasons,
        duplicate_count=dedup.duplicate_count,
        unique_postings_after_deduplication=len(dedup.unique_postings),
        truncated_postings_count=truncated,
        providers_selected=selected_providers,
        providers_skipped_and_reasons=fully_skipped_providers,
        providers_remote_fallback=remote_fallback_providers,
        provider_execution_status=provider_execution_status,
        provider_stats=provider_stats,
        search_history=history,
        expansion_rounds_used=expansion_rounds_used,
        broadening_disclosures=disclosures,
        provider_errors=errors,
    )
