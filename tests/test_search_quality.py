"""Unit tests for Phase 9 search expansion quality, geography, and count reconciliation."""

from __future__ import annotations

import json

from app.schemas.search_plan import SearchPlan
from app.services.arbeitnow_provider import (
    ArbeitnowJobsProvider,
    is_arbeitnow_location_eligible,
)
from app.services.jobs_provider import JobPosting, JobSearchQuery, JobsProvider
from app.services.orchestrator import (
    execute_search_plan,
    get_meaningful_role_variants,
    select_providers,
)
from app.services.youth4work_provider import Youth4workJobsProvider
from scripts.run_samples import _format_postings_audit


def test_data_analyst_does_not_broaden_to_generic_data() -> None:
    variants = get_meaningful_role_variants("Data Analyst", ["Data", "Business Data Analyst"])
    assert "Data" not in variants
    assert "data" not in [v.lower() for v in variants]
    assert "Business Data Analyst" in variants


def test_software_engineer_does_not_broaden_to_generic_software() -> None:
    variants = get_meaningful_role_variants("Software Engineer", ["Software", "Backend Engineer"])
    assert "Software" not in variants
    assert "software" not in [v.lower() for v in variants]
    assert "Backend Engineer" in variants


def test_youth4work_remote_search_uses_work_from_home_filter() -> None:
    provider = Youth4workJobsProvider()
    payload = provider._build_payload(JobSearchQuery(role="Data Analyst", location="Remote"), page=1)
    assert payload["type"] == "work-from-home"
    assert "city" not in payload

    city_payload = provider._build_payload(
        JobSearchQuery(role="Data Analyst", location="Bangalore, India"), page=1
    )
    assert city_payload["city"] == "Bangalore"


def test_provider_selection_respects_geography_and_skips_youth4work_for_us() -> None:
    dummy = {"youth4work": Youth4workJobsProvider(), "arbeitnow": ArbeitnowJobsProvider()}

    selected_us, skipped_us = select_providers(
        location="Austin, TX",
        work_mode=None,
        available_providers=dummy,
    )
    assert "youth4work" not in selected_us
    assert "youth4work" in skipped_us

    selected_in, skipped_in = select_providers(
        location="Bangalore, India",
        work_mode=None,
        available_providers=dummy,
    )
    assert selected_in == ["youth4work"]
    assert "arbeitnow" in skipped_in


def test_arbeitnow_remote_postings_not_automatically_us_eligible() -> None:
    assert is_arbeitnow_location_eligible("Berlin, Germany", True, "Austin, TX") is False
    assert is_arbeitnow_location_eligible("Worldwide", True, "Austin, TX") is True
    assert is_arbeitnow_location_eligible("United States (Remote)", True, "Austin, TX") is True
    assert is_arbeitnow_location_eligible("Berlin", True, "Bangalore, India") is False


def test_empty_results_handled_honestly_with_zero_counts() -> None:
    class _EmptyProvider(JobsProvider):
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            return []

    plan = SearchPlan(
        original_role="Software Engineer",
        original_location="Austin, TX",
        title_variations=["Software Engineer"],
        location_variations=["Austin, TX"],
        target_posting_count=10,
        selected_providers=["arbeitnow", "youth4work"],
    )
    outcome = execute_search_plan(
        plan,
        {"youth4work": _EmptyProvider(), "arbeitnow": _EmptyProvider()},
    )
    assert outcome.postings == []
    assert outcome.total_raw_postings_fetched == 0
    assert any("No geographically relevant postings" in d for d in outcome.broadening_disclosures)


def test_count_reconciliation_and_truncation_are_mathematically_exact() -> None:
    class _ManyProvider(JobsProvider):
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            return [
                JobPosting(
                    title=f"Data Analyst {i}",
                    company="Genpact",
                    location="Bangalore",
                    url=f"https://example.com/job/{i}",
                    source="youth4work",
                )
                for i in range(12)
            ] + [
                JobPosting(
                    title="Data Analyst 0",
                    company="Genpact",
                    location="Bangalore",
                    url="https://example.com/job/0",
                    source="youth4work",
                )
            ]

    plan = SearchPlan(
        original_role="Data Analyst",
        original_location="Bangalore, India",
        title_variations=["Data Analyst"],
        location_variations=["Bangalore, India"],
        target_posting_count=5,
        selected_providers=["youth4work"],
    )
    outcome = execute_search_plan(plan, {"youth4work": _ManyProvider()})

    assert outcome.total_raw_postings_fetched == 13
    assert outcome.duplicate_count == 1
    assert outcome.unique_postings_after_deduplication == 12
    assert outcome.truncated_postings_count == 7
    assert len(outcome.postings) == 5
    assert (
        outcome.total_raw_postings_fetched
        - outcome.irrelevant_postings_excluded
        - outcome.duplicate_count
        == outcome.unique_postings_after_deduplication
    )
    assert (
        outcome.unique_postings_after_deduplication - outcome.truncated_postings_count
        == len(outcome.postings)
    )


def test_postings_audit_formatter_produces_valid_json_records() -> None:
    records = _format_postings_audit(
        [
            {
                "title": "Data Analyst",
                "company": "Target",
                "location": "Bangalore",
                "work_mode": "full-time",
                "source": "youth4work",
                "url": "https://example.com/1",
                "posted_at": "2026-11-09",
                "skills": ["SQL", "Python"],
            }
        ]
    )
    dumped = json.dumps(records)
    parsed = json.loads(dumped)
    assert parsed[0]["provider"] == "youth4work"
    assert parsed[0]["country"] == "India"
    assert parsed[0]["skills"] == ["SQL", "Python"]
