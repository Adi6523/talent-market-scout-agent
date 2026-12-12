"""Deduplication utilities for normalized JobPosting records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from app.services.jobs_provider import JobPosting


_TRACKING_PARAM_PREFIXES = ("utm_",)
_TRACKING_PARAM_NAMES = {
    "fbclid",
    "gclid",
    "ref",
    "referrer",
    "source",
    "trk",
    "mc_cid",
    "mc_eid",
}


def normalize_url(url: Optional[str]) -> Optional[str]:
    """Normalize a job URL by lowercasing scheme/host and stripping tracking query params."""
    if not url or not url.strip():
        return None
    parsed = urlparse(url.strip())
    if not parsed.scheme or not parsed.netloc:
        return None

    filtered_query = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=True)
        if not k.lower().startswith(_TRACKING_PARAM_PREFIXES)
        and k.lower() not in _TRACKING_PARAM_NAMES
    ]
    clean_path = parsed.path.rstrip("/") or "/"
    normalized = parsed._replace(
        scheme=parsed.scheme.lower(),
        netloc=parsed.netloc.lower(),
        path=clean_path,
        query=urlencode(filtered_query),
        fragment="",
    )
    return urlunparse(normalized)


@dataclass(frozen=True)
class DeduplicationResult:
    """Result of deduplicating a sequence of normalized JobPosting items."""

    unique_postings: list[JobPosting]
    duplicate_count: int


def deduplicate_postings(postings: Sequence[JobPosting]) -> DeduplicationResult:
    """Remove duplicate job postings while preserving source attribution.

    Deduplication keys checked in priority order:
    1. Normalized job URL (tracking parameters stripped).
    2. Provider + provider job ID (`raw_metadata['id']` or `raw_metadata['slug']`).
    3. Normalized `(title, company, location)` fallback when company and location exist.
    """
    seen_urls: set[str] = set()
    seen_provider_ids: set[tuple[str, str]] = set()
    seen_signatures: set[tuple[str, str, str]] = set()

    unique: list[JobPosting] = []
    duplicate_count = 0

    for posting in postings:
        norm_url = normalize_url(posting.url)
        raw_id = posting.raw_metadata.get("id") or posting.raw_metadata.get("slug")
        provider_id_key = (
            (posting.source.strip().lower(), str(raw_id).strip())
            if raw_id is not None and str(raw_id).strip()
            else None
        )

        title_norm = posting.title.strip().lower()
        company_norm = (posting.company or "").strip().lower()
        location_norm = (posting.location or "").strip().lower()
        signature_key = (
            (title_norm, company_norm, location_norm)
            if company_norm and location_norm
            else None
        )

        is_duplicate = False
        if norm_url and norm_url in seen_urls:
            is_duplicate = True
        elif provider_id_key and provider_id_key in seen_provider_ids:
            is_duplicate = True
        elif signature_key and signature_key in seen_signatures:
            is_duplicate = True

        if is_duplicate:
            duplicate_count += 1
            continue

        if norm_url:
            seen_urls.add(norm_url)
        if provider_id_key:
            seen_provider_ids.add(provider_id_key)
        if signature_key:
            seen_signatures.add(signature_key)

        unique.append(posting)

    return DeduplicationResult(
        unique_postings=unique,
        duplicate_count=duplicate_count,
    )
