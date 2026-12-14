"""Deterministic Phase 7 Market Analysis Engine (Demand, Compensation, Skills)."""

from __future__ import annotations

import math
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from typing import Any, Iterable, Literal, Optional, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.schemas.analytics import (
    BatchSkillsExtraction,
    CompensationAnalysis,
    DateDistribution,
    DemandAnalysis,
    EmployerCount,
    MarketAnalytics,
    SkillAnalysis,
    SkillCount,
)
from app.services.deduplication import deduplicate_postings
from app.services.jobs_provider import JobPosting


DEFAULT_ANALYSIS_BATCH_SIZE = 200
MIN_DISCLOSED_SALARY_OBSERVATIONS = 5

SKILL_ALIASES: dict[str, str] = {
    "python": "Python",
    "py": "Python",
    "sql": "SQL",
    "sql server": "SQL Server",
    "postgresql": "PostgreSQL",
    "postgres": "PostgreSQL",
    "mysql": "MySQL",
    "nosql": "NoSQL",
    "mongodb": "MongoDB",
    "redis": "Redis",
    "javascript": "JavaScript",
    "js": "JavaScript",
    "typescript": "TypeScript",
    "ts": "TypeScript",
    "machine learning": "Machine Learning",
    "ml": "Machine Learning",
    "deep learning": "Deep Learning",
    "dl": "Deep Learning",
    "artificial intelligence": "Artificial Intelligence",
    "ai": "Artificial Intelligence",
    "data science": "Data Science",
    "data analysis": "Data Analysis",
    "nlp": "NLP",
    "natural language processing": "NLP",
    "llm": "LLM",
    "llms": "LLM",
    "langchain": "LangChain",
    "langgraph": "LangGraph",
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "react": "React",
    "reactjs": "React",
    "react.js": "React",
    "node.js": "Node.js",
    "nodejs": "Node.js",
    "node": "Node.js",
    "java": "Java",
    "c++": "C++",
    "c#": "C#",
    ".net": ".NET",
    "go": "Go",
    "golang": "Go",
    "rust": "Rust",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "azure": "Azure",
    "docker": "Docker",
    "kubernetes": "Kubernetes",
    "k8s": "Kubernetes",
    "git": "Git",
    "linux": "Linux",
    "ci/cd": "CI/CD",
    "rest": "REST API",
    "rest api": "REST API",
    "graphql": "GraphQL",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "scikit-learn": "Scikit-learn",
    "sklearn": "Scikit-learn",
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
    "spark": "Apache Spark",
    "pyspark": "PySpark",
    "kafka": "Kafka",
    "airflow": "Apache Airflow",
    "terraform": "Terraform",
    "tableau": "Tableau",
    "power bi": "Power BI",
    "excel": "Excel",
}

# Precompile boundary-aware regexes for description scanning (longest aliases first).
_DESCRIPTION_SKILL_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            rf"(?<![a-zA-Z0-9_+#]){re.escape(alias)}(?![a-zA-Z0-9_+#])",
            re.IGNORECASE,
        ),
        canonical,
    )
    for alias, canonical in sorted(
        SKILL_ALIASES.items(), key=lambda kv: len(kv[0]), reverse=True
    )
]


def chunk_postings(
    postings: Sequence[JobPosting],
    batch_size: int = DEFAULT_ANALYSIS_BATCH_SIZE,
) -> list[list[JobPosting]]:
    """Split postings into deterministic fixed-size batches."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    items = list(postings)
    if not items:
        return []
    return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]


def normalize_skill(raw_skill: str) -> Optional[str]:
    """Normalize a single skill string using the controlled alias dictionary."""
    cleaned = raw_skill.strip()
    if not cleaned:
        return None
    lower = cleaned.lower()
    if lower in SKILL_ALIASES:
        return SKILL_ALIASES[lower]
    if len(cleaned) <= 4 and cleaned.isupper():
        return cleaned
    return cleaned[0].upper() + cleaned[1:] if cleaned[0].islower() else cleaned


def _parse_iso_date(raw_date: Optional[str]) -> Optional[str]:
    """Parse an ISO-8601 date or datetime prefix into YYYY-MM-DD."""
    if not raw_date or not raw_date.strip():
        return None
    candidate = raw_date.strip()[:10]
    try:
        parsed = date.fromisoformat(candidate)
        return parsed.isoformat()
    except ValueError:
        return None


def _strip_html(text: str) -> str:
    """Remove HTML tags from job descriptions before regex skill matching."""
    return re.sub(r"<[^>]+>", " ", text)


def _extract_structured_skills(posting: JobPosting) -> set[str]:
    """Extract normalized skills from structured posting.skills and tags only."""
    found: set[str] = set()
    for raw in posting.skills:
        norm = normalize_skill(raw)
        if norm:
            found.add(norm)
    extra_tags = getattr(posting, "tags", None)
    if isinstance(extra_tags, Iterable) and not isinstance(extra_tags, (str, bytes)):
        for tag in extra_tags:
            norm = normalize_skill(str(tag))
            if norm:
                found.add(norm)
    raw_meta_tags = posting.raw_metadata.get("tags")
    if isinstance(raw_meta_tags, list):
        for tag in raw_meta_tags:
            norm = normalize_skill(str(tag))
            if norm:
                found.add(norm)
    return found


def _extract_description_skills(posting: JobPosting) -> set[str]:
    """Extract normalized skills from HTML-stripped posting description."""
    found: set[str] = set()
    if posting.description:
        plain_text = _strip_html(posting.description)
        for pattern, canonical in _DESCRIPTION_SKILL_PATTERNS:
            if pattern.search(plain_text):
                found.add(canonical)
    return found


def extract_posting_skills(posting: JobPosting) -> set[str]:
    """Extract and normalize unique skills from skills, tags, and description."""
    return _extract_structured_skills(posting) | _extract_description_skills(posting)


_STATE_ONLY_NAMES = {"texas", "california", "karnataka", "maharashtra", "new york state"}
_BROAD_REGIONS = {"apac", "emea", "latam", "europe", "asia", "americas", "north america"}


def _extract_target_country_and_city(target_location: str) -> tuple[Optional[str], Optional[str]]:
    """Extract normalized (country, city) from target_location without treating states as cities."""
    clean = (target_location or "").strip().lower()
    if not clean:
        return None, None
    if clean in {"worldwide", "global", "anywhere", "remote"}:
        return "worldwide", None

    parts = [p.strip() for p in clean.split(",") if p.strip()]
    first = parts[0] if parts else ""

    country: Optional[str] = None
    if any(h in clean for h in ("india", "bangalore", "bengaluru", "pune", "mumbai", "delhi", "hyderabad", "chennai")):
        country = "india"
    elif any(h in clean for h in ("usa", "united states", "u.s.", "texas", "tx", "austin", "dallas", "houston", "california", "new york")):
        country = "usa"

    city: Optional[str] = None
    if first and first not in {"india", "usa", "united states", "u.s.", "tx", "remote", "worldwide"} and first not in _STATE_ONLY_NAMES:
        city = first

    return country, city


def classify_posting_geography(
    posting: JobPosting,
    target_location: str = "",
) -> Literal[
    "local_city",
    "other_same_country",
    "other_country",
    "country_remote",
    "worldwide_remote",
    "unknown",
]:
    """Classify a posting into local_city, other_same_country, other_country, country_remote, worldwide_remote, or unknown."""
    loc_raw = (posting.location or "").strip()
    loc_lower = loc_raw.lower()
    mode_lower = (posting.work_mode or "").strip().lower()

    if not loc_lower or loc_lower in {"unspecified", "unknown", "n/a", "na", "tbd"}:
        return "unknown"

    is_remote = (
        mode_lower in {"remote", "work-from-home"}
        or posting.source == "jobicy"
        or (posting.source == "arbeitnow" and bool(posting.raw_metadata.get("remote")))
        or loc_lower in {"remote", "worldwide", "global", "anywhere"}
    )

    target_country, target_city = _extract_target_country_and_city(target_location)

    if is_remote:
        if any(w in loc_lower for w in ("worldwide", "global", "anywhere")):
            return "worldwide_remote"
        if loc_lower == "remote":
            return "unknown"

        if target_country == "india":
            if any(h in loc_lower for h in ("india", "bangalore", "bengaluru", "pune", "mumbai", "delhi", "hyderabad", "chennai")):
                return "country_remote"
        elif target_country == "usa":
            if any(h in loc_lower for h in ("usa", "united states", "u.s.", "us only", "austin", "texas")):
                return "country_remote"
        elif target_country == "worldwide":
            # Country-restricted remote postings (e.g. 'USA' only) are not worldwide-eligible
            return "other_country"

        # Broad regions like APAC or EMEA without explicit country eligibility -> unknown
        loc_tokens = {t.strip("., ") for t in loc_lower.replace(",", " ").split() if t.strip("., ")}
        if loc_tokens & _BROAD_REGIONS:
            return "unknown"
        return "other_country"

    # Physical / non-remote posting
    if target_city and target_city in loc_lower:
        return "local_city"

    if target_country == "india" and (
        posting.source == "youth4work"
        or any(h in loc_lower for h in ("india", "pune", "bangalore", "bengaluru", "mumbai", "delhi", "hyderabad", "chennai", "karnataka", "maharashtra"))
    ):
        return "other_same_country"

    if target_country == "usa" and any(
        h in loc_lower for h in ("usa", "united states", "texas", "tx", "austin", "dallas", "houston", "california", "new york")
    ):
        return "other_same_country"

    return "other_country"


def is_same_country_posting(
    posting: JobPosting,
    target_location: str = "",
) -> bool:
    """Return True only when a non-remote posting is physically located in the target country."""
    target_country, _ = _extract_target_country_and_city(target_location)
    if target_country not in ("india", "usa"):
        return False

    loc_lower = (posting.location or "").strip().lower()
    mode_lower = (posting.work_mode or "").strip().lower()
    is_remote = (
        mode_lower in {"remote", "work-from-home"}
        or posting.source == "jobicy"
        or (posting.source == "arbeitnow" and bool(posting.raw_metadata.get("remote")))
        or loc_lower in {"remote", "worldwide", "global", "anywhere"}
    )
    if is_remote:
        return False

    if target_country == "india":
        return posting.source == "youth4work" or any(
            h in loc_lower
            for h in (
                "india",
                "pune",
                "bangalore",
                "bengaluru",
                "mumbai",
                "delhi",
                "hyderabad",
                "chennai",
                "karnataka",
                "maharashtra",
                "noida",
                "gurugram",
                "gurgaon",
                "kolkata",
                "ahmedabad",
            )
        )

    return any(
        h in loc_lower
        for h in (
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
            "seattle",
            "chicago",
            "boston",
            "san francisco",
            "atlanta",
            "denver",
        )
    )


def _infer_posting_country(posting: JobPosting) -> str:
    meta_country = str(posting.raw_metadata.get("country") or "").strip()
    if meta_country:
        return meta_country.upper() if len(meta_country) <= 3 else meta_country
    if posting.source == "youth4work":
        return "India"
    loc = (posting.location or "").strip()
    if not loc:
        return "Unspecified"
    low = loc.lower()
    if any(w in low for w in ("worldwide", "global", "anywhere")):
        return "Worldwide"
    if "," in loc:
        return loc.split(",")[-1].strip() or "Unspecified"
    return loc


def analyze_demand(
    unique_postings: Sequence[JobPosting],
    *,
    total_analyzed_postings: Optional[int] = None,
    duplicate_excluded_count: int = 0,
    target_location: str = "",
) -> DemandAnalysis:
    """Compute deterministic Demand & Volume analytics over unique postings."""
    total_count = (
        total_analyzed_postings
        if total_analyzed_postings is not None
        else len(unique_postings)
    )
    unique_count = len(unique_postings)

    employer_counter: Counter[str] = Counter()
    date_counter: Counter[str] = Counter()
    provider_counter: Counter[str] = Counter()
    geo_counter: Counter[str] = Counter()
    country_counter: Counter[str] = Counter()
    location_counter: Counter[str] = Counter()
    missing_company_count = 0
    missing_date_count = 0

    for posting in unique_postings:
        provider_counter[posting.source] += 1
        geo_cat = classify_posting_geography(posting, target_location)
        geo_counter[geo_cat] += 1
        country_counter[_infer_posting_country(posting)] += 1
        loc_label = (posting.location or "").strip() or "Unspecified"
        location_counter[loc_label] += 1

        company = (posting.company or "").strip()
        if company:
            employer_counter[company] += 1
        else:
            missing_company_count += 1

        iso_date = _parse_iso_date(posting.posted_at)
        if iso_date:
            date_counter[iso_date] += 1
        else:
            missing_date_count += 1

    sorted_employers = sorted(
        employer_counter.items(), key=lambda kv: (-kv[1], kv[0].lower())
    )
    top_employers = [
        EmployerCount(employer=name, count=cnt) for name, cnt in sorted_employers[:10]
    ]
    sorted_dates = sorted(date_counter.items(), key=lambda kv: kv[0])
    date_dist = [DateDistribution(date=d, count=cnt) for d, cnt in sorted_dates]

    return DemandAnalysis(
        total_analyzed_postings=total_count,
        unique_postings=unique_count,
        duplicate_excluded_count=duplicate_excluded_count,
        missing_company_count=missing_company_count,
        missing_date_count=missing_date_count,
        most_recent_posting_date=sorted_dates[-1][0] if sorted_dates else None,
        oldest_posting_date=sorted_dates[0][0] if sorted_dates else None,
        top_employers=top_employers,
        employer_counts=dict(sorted_employers),
        posting_date_distribution=date_dist,
        provider_counts=dict(sorted(provider_counter.items())),
        geographic_breakdown=dict(geo_counter),
        country_distribution=dict(sorted(country_counter.items(), key=lambda kv: (-kv[1], kv[0]))),
        location_distribution=dict(sorted(location_counter.items(), key=lambda kv: (-kv[1], kv[0]))),
        supporting_evidence_counts={
            "with_company": unique_count - missing_company_count,
            "with_date": unique_count - missing_date_count,
        },
    )


@dataclass(frozen=True)
class _ParsedSalary:
    min_val: float
    max_val: float
    midpoint: float
    currency: str
    period: str
    is_predicted: bool
    segment: str = "local"


def _normalize_period(raw_period: Optional[str]) -> str:
    if not raw_period or not str(raw_period).strip():
        return "annual"
    val = str(raw_period).strip().lower()
    if val in {"month", "monthly", "per month", "pm"}:
        return "monthly"
    if val in {"year", "yearly", "annual", "annually", "per annum", "pa"}:
        return "annual"
    return val


def _parse_salary_record(
    posting: JobPosting,
    target_location: str = "",
) -> tuple[Optional[_ParsedSalary], bool]:
    """Return (ParsedSalary, is_malformed). Missing salaries return (None, False)."""
    s_min = posting.salary_min
    s_max = posting.salary_max
    if s_min is None and s_max is None:
        return None, False

    for val in (s_min, s_max):
        if val is not None and (not math.isfinite(val) or val < 0):
            return None, True

    if s_min is not None and s_max is not None and s_min > s_max:
        return None, True

    low = float(s_min if s_min is not None else s_max)  # type: ignore[arg-type]
    high = float(s_max if s_max is not None else s_min)  # type: ignore[arg-type]
    if high == 0.0:
        return None, True

    currency = (posting.currency or "").strip().upper() or "UNSPECIFIED"
    period = _normalize_period(posting.raw_metadata.get("salary_period"))
    is_predicted = bool(
        posting.raw_metadata.get("salary_is_predicted")
        or str(posting.raw_metadata.get("salary_type") or "").strip().lower() == "predicted"
    )
    geo_cat = classify_posting_geography(posting, target_location)
    segment = "remote" if geo_cat in {"country_remote", "worldwide_remote"} else "local"

    return (
        _ParsedSalary(
            min_val=low,
            max_val=high,
            midpoint=(low + high) / 2.0,
            currency=currency,
            period=period,
            is_predicted=is_predicted,
            segment=segment,
        ),
        False,
    )


def _compute_percentiles(records: list[_ParsedSalary]) -> tuple[float, float, float]:
    midpoints = sorted(r.midpoint for r in records)
    if len(midpoints) == 1:
        val = round(midpoints[0], 2)
        return val, val, val
    q25, q50, q75 = statistics.quantiles(midpoints, n=4, method="inclusive")
    return round(q25, 2), round(q50, 2), round(q75, 2)


def analyze_compensation(
    unique_postings: Sequence[JobPosting],
    *,
    total_analyzed_postings: Optional[int] = None,
    target_location: str = "",
    min_percentile_observations: int = 1,
    requested_currency: Optional[str] = None,
) -> CompensationAnalysis:
    """Compute deterministic Compensation analytics using ONLY employer-disclosed salaries.

    Algorithmically predicted salaries are excluded from disclosed statistics and
    reported separately. Local and remote salaries are segmented and never mixed.
    """
    total_count = (
        total_analyzed_postings
        if total_analyzed_postings is not None
        else len(unique_postings)
    )
    unique_count = len(unique_postings)

    disclosed_cohorts: dict[tuple[str, str, str], list[_ParsedSalary]] = defaultdict(list)
    predicted_cohorts: dict[tuple[str, str], list[_ParsedSalary]] = defaultdict(list)
    without_salary = 0
    malformed_count = 0

    for posting in unique_postings:
        parsed, is_malformed = _parse_salary_record(posting, target_location)
        if is_malformed:
            malformed_count += 1
        elif parsed is None:
            without_salary += 1
        elif parsed.is_predicted:
            predicted_cohorts[(parsed.currency, parsed.period)].append(parsed)
        else:
            disclosed_cohorts[(parsed.segment, parsed.currency, parsed.period)].append(parsed)

    total_disclosed = sum(len(items) for items in disclosed_cohorts.values())
    total_predicted = sum(len(items) for items in predicted_cohorts.values())
    req_curr = (requested_currency or "").strip().upper() or None

    pred_currency: Optional[str] = None
    pred_min: Optional[float] = None
    pred_max: Optional[float] = None
    pred_median: Optional[float] = None
    if total_predicted > 0:
        pred_key, pred_records = max(
            predicted_cohorts.items(),
            key=lambda kv: (len(kv[1]), kv[0][0], kv[0][1]),
        )
        pred_currency = pred_key[0]
        pred_min = min(r.min_val for r in pred_records)
        pred_max = max(r.max_val for r in pred_records)
        _, pred_median, _ = _compute_percentiles(pred_records)

    if total_disclosed == 0:
        if total_predicted > 0:
            reason = (
                "Only algorithmically predicted salaries were found; "
                "no employer-disclosed salaries available."
            )
        elif malformed_count > 0:
            reason = "Only malformed salary records were found."
        else:
            reason = "No structured salary information available in retrieved postings."

        return CompensationAnalysis(
            status="unavailable",
            unavailable_reason=reason,
            total_analyzed_postings=total_count,
            unique_postings=unique_count,
            postings_with_salary=0,
            postings_without_salary=without_salary,
            salary_disclosure_percentage=0.0,
            malformed_excluded_count=malformed_count,
            disclosed_count=0,
            predicted_count=total_predicted,
            predicted_currency=pred_currency,
            predicted_minimum_salary=pred_min,
            predicted_maximum_salary=pred_max,
            predicted_median_salary=pred_median,
            requested_currency=req_curr,
            currency_mismatch_note=(
                f"Requested currency '{req_curr}' was not available in retrieved postings."
                if req_curr and pred_currency and pred_currency != req_curr
                else None
            ),
            supporting_evidence_count=0,
        )

    all_currencies = sorted({curr for _, curr, _ in disclosed_cohorts.keys()})
    all_periods = sorted({per for _, _, per in disclosed_cohorts.keys()})

    segmented: dict[str, dict[str, Any]] = {}
    for seg_name in ("local", "remote"):
        seg_cohorts = {
            (curr, per): recs
            for (seg, curr, per), recs in disclosed_cohorts.items()
            if seg == seg_name
        }
        if seg_cohorts:
            (s_curr, s_per), s_recs = max(
                seg_cohorts.items(),
                key=lambda kv: (len(kv[1]), kv[0][0], kv[0][1]),
            )
            sp25, smed, sp75 = _compute_percentiles(s_recs)
            segmented[seg_name] = {
                "count": len(s_recs),
                "currency": s_curr,
                "salary_period": s_per,
                "minimum_salary": min(r.min_val for r in s_recs),
                "maximum_salary": max(r.max_val for r in s_recs),
                "median_salary": smed,
                "middle_50_range": [sp25, sp75],
            }

    matching_cohorts = (
        {k: v for k, v in disclosed_cohorts.items() if k[1] == req_curr}
        if req_curr
        else {}
    )
    cohort_pool = matching_cohorts if matching_cohorts else disclosed_cohorts
    primary_key, primary_records = max(
        cohort_pool.items(),
        key=lambda kv: (len(kv[1]), kv[0][0], kv[0][1], kv[0][2]),
    )
    primary_segment, primary_currency, primary_period = primary_key
    mismatch_note: Optional[str] = None
    if req_curr and primary_currency != req_curr:
        mismatch_note = (
            f"Requested currency '{req_curr}' was not available in employer-disclosed "
            f"postings; reporting un-converted {primary_currency} figures."
        )
    if len(primary_records) >= min_percentile_observations:
        p25, median, p75 = _compute_percentiles(primary_records)
        mid_50: Optional[tuple[float, float]] = (p25, p75)
    else:
        p25 = None
        median = None
        p75 = None
        mid_50 = None

    disclosure_pct = (
        round((total_disclosed / unique_count) * 100.0, 2)
        if unique_count > 0
        else 0.0
    )

    return CompensationAnalysis(
        status="available",
        unavailable_reason=None,
        total_analyzed_postings=total_count,
        unique_postings=unique_count,
        postings_with_salary=total_disclosed,
        postings_without_salary=without_salary,
        salary_disclosure_percentage=disclosure_pct,
        malformed_excluded_count=malformed_count,
        currency=primary_currency,
        salary_period=primary_period,
        salary_segment=primary_segment,
        minimum_salary=min(r.min_val for r in primary_records),
        maximum_salary=max(r.max_val for r in primary_records),
        median_salary=median,
        percentile_25=p25,
        percentile_75=p75,
        middle_50_range=mid_50,
        disclosed_count=total_disclosed,
        predicted_count=total_predicted,
        predicted_currency=pred_currency,
        predicted_minimum_salary=pred_min,
        predicted_maximum_salary=pred_max,
        predicted_median_salary=pred_median,
        mixed_currencies_detected=all_currencies if len(all_currencies) > 1 else [],
        mixed_periods_detected=all_periods if len(all_periods) > 1 else [],
        requested_currency=req_curr,
        currency_mismatch_note=mismatch_note,
        segmented_compensation=segmented,
        supporting_evidence_count=len(primary_records),
    )


_SKILL_EXTRACTION_SYSTEM_PROMPT = """You are a precise technical skill extractor.
Given a batch of job postings with their 0-based posting_index, extract ONLY technical and professional skills that are explicitly mentioned in each posting's description.

Rules:
- Return only skills actually supported by the text of that posting.
- Do NOT infer, guess, or invent skills that are not explicitly stated.
- Keep skill names concise (e.g., 'Python', 'PostgreSQL', 'Kubernetes', 'Stakeholder Management').
- If no skills are mentioned in a description, return an empty skills list for that posting_index."""

DEFAULT_LLM_SKILL_BATCH_SIZE = 20
_MAX_DESCRIPTION_CHARS = 2000


def extract_skills_with_gemini(
    postings: Sequence[JobPosting],
    llm: BaseChatModel,
    *,
    llm_batch_size: int = DEFAULT_LLM_SKILL_BATCH_SIZE,
    errors: Optional[list[str]] = None,
) -> dict[int, set[str]]:
    """Extract and normalize skills from posting descriptions in batches using Gemini.

    Gracefully falls back to empty additions on malformed output, timeouts, or API errors.
    """
    indexed_with_desc: list[tuple[int, JobPosting]] = [
        (idx, p) for idx, p in enumerate(postings) if (p.description or "").strip()
    ]
    if not indexed_with_desc:
        return {}

    extracted_by_index: dict[int, set[str]] = {}
    structured_llm = llm.with_structured_output(BatchSkillsExtraction)

    for start in range(0, len(indexed_with_desc), max(1, llm_batch_size)):
        sub_batch = indexed_with_desc[start : start + max(1, llm_batch_size)]
        valid_indices = {idx for idx, _ in sub_batch}
        prompt_blocks = [
            f"[posting_index={idx}] Title: {p.title}\n"
            f"Description: {_strip_html(p.description or '')[:_MAX_DESCRIPTION_CHARS].strip()}"
            for idx, p in sub_batch
        ]
        try:
            response: BatchSkillsExtraction = structured_llm.invoke(
                [
                    SystemMessage(content=_SKILL_EXTRACTION_SYSTEM_PROMPT),
                    HumanMessage(content="\n\n---\n\n".join(prompt_blocks)),
                ]
            )
            if not isinstance(response, BatchSkillsExtraction):
                continue
            for item in response.results:
                if item.posting_index not in valid_indices:
                    continue
                posting_set = extracted_by_index.setdefault(item.posting_index, set())
                for raw_skill in item.skills:
                    norm = normalize_skill(raw_skill)
                    if norm:
                        posting_set.add(norm)
        except Exception as exc:
            if errors is not None:
                errors.append(f"Gemini skill extraction fallback triggered: {exc}")

    return extracted_by_index


def analyze_skills(
    unique_postings: Sequence[JobPosting],
    *,
    total_analyzed_postings: Optional[int] = None,
    top_n: int = 15,
    extra_skills_by_index: Optional[dict[int, set[str]]] = None,
) -> SkillAnalysis:
    """Extract, normalize, and rank top skills across unique postings."""
    total_count = (
        total_analyzed_postings
        if total_analyzed_postings is not None
        else len(unique_postings)
    )
    unique_count = len(unique_postings)

    skill_counter: Counter[str] = Counter()
    postings_with_skills = 0
    postings_with_description = 0
    missing_description_count = 0
    structured_tag_postings = 0
    description_extracted_postings = 0
    llm_extracted_postings = 0

    for idx, posting in enumerate(unique_postings):
        if (posting.description or "").strip():
            postings_with_description += 1
        else:
            missing_description_count += 1

        struct_skills = _extract_structured_skills(posting)
        desc_skills = _extract_description_skills(posting)
        llm_skills = extra_skills_by_index.get(idx, set()) if extra_skills_by_index else set()

        if struct_skills:
            structured_tag_postings += 1
        if desc_skills:
            description_extracted_postings += 1
        if llm_skills:
            llm_extracted_postings += 1

        posting_skills = struct_skills | desc_skills | llm_skills
        if posting_skills:
            postings_with_skills += 1
            for skill in posting_skills:
                skill_counter[skill] += 1

    sorted_skills = sorted(
        skill_counter.items(), key=lambda kv: (-kv[1], kv[0].lower())
    )[:top_n]
    top_skills = [
        SkillCount(
            skill=name,
            count=cnt,
            percentage=round((cnt / unique_count) * 100.0, 2) if unique_count > 0 else 0.0,
        )
        for name, cnt in sorted_skills
    ]

    return SkillAnalysis(
        total_analyzed_postings=total_count,
        unique_postings=unique_count,
        postings_with_skills=postings_with_skills,
        postings_without_skills=unique_count - postings_with_skills,
        postings_with_description=postings_with_description,
        missing_description_count=missing_description_count,
        top_skills=top_skills,
        evidence_counts={name: cnt for name, cnt in sorted_skills},
        skill_provenance={
            "postings_from_structured_tags": structured_tag_postings,
            "postings_from_description_rules": description_extracted_postings,
            "postings_from_llm_extraction": llm_extracted_postings,
        },
    )


def analyze_market(
    postings: Sequence[JobPosting],
    *,
    batch_size: int = DEFAULT_ANALYSIS_BATCH_SIZE,
    llm: Optional[BaseChatModel] = None,
    errors: Optional[list[str]] = None,
    target_location: str = "",
    requested_currency: Optional[str] = None,
) -> MarketAnalytics:
    """Run deterministic Demand, Compensation, and Skills analysis with batch support.

    Deduplicates postings up front so multi-batch processing never double-counts.
    When `llm` is provided, extracts additional explicit skills from descriptions
    per batch and merges them with deterministic skills before counting.
    """
    dedup = deduplicate_postings(postings)
    unique_items = dedup.unique_postings
    batches = chunk_postings(unique_items, batch_size=batch_size)

    aggregated_unique: list[JobPosting] = []
    merged_llm_skills: dict[int, set[str]] = {}
    offset = 0
    for batch in batches:
        if llm is not None:
            batch_llm_skills = extract_skills_with_gemini(
                batch, llm, errors=errors
            )
            for local_idx, skill_set in batch_llm_skills.items():
                merged_llm_skills[offset + local_idx] = skill_set
        aggregated_unique.extend(batch)
        offset += len(batch)

    total_count = len(postings)
    demand = analyze_demand(
        aggregated_unique,
        total_analyzed_postings=total_count,
        duplicate_excluded_count=dedup.duplicate_count,
        target_location=target_location,
    )
    compensation = analyze_compensation(
        aggregated_unique,
        total_analyzed_postings=total_count,
        target_location=target_location,
        min_percentile_observations=MIN_DISCLOSED_SALARY_OBSERVATIONS,
        requested_currency=requested_currency,
    )
    skills = analyze_skills(
        aggregated_unique,
        total_analyzed_postings=total_count,
        extra_skills_by_index=merged_llm_skills or None,
    )
    providers = sorted({p.source for p in aggregated_unique})

    return MarketAnalytics(
        total_analyzed_postings=total_count,
        unique_postings=len(aggregated_unique),
        batch_count=max(1, len(batches)),
        providers=providers,
        demand=demand,
        compensation=compensation,
        skills=skills,
    )
