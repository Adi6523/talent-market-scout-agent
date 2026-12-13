"""Pydantic v2 output schemas for the Phase 7 Market Analysis Engine."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class EmployerCount(BaseModel):
    """Posting count for a single hiring employer."""

    employer: str
    count: int = Field(..., ge=1)


class DateDistribution(BaseModel):
    """Posting count for a single ISO date (YYYY-MM-DD)."""

    date: str
    count: int = Field(..., ge=1)


class DemandAnalysis(BaseModel):
    """Deterministic demand and volume metrics across unique job postings."""

    total_analyzed_postings: int = Field(..., ge=0)
    unique_postings: int = Field(..., ge=0)
    duplicate_excluded_count: int = Field(default=0, ge=0)
    missing_company_count: int = Field(default=0, ge=0)
    missing_date_count: int = Field(default=0, ge=0)
    most_recent_posting_date: Optional[str] = None
    oldest_posting_date: Optional[str] = None
    top_employers: list[EmployerCount] = Field(default_factory=list)
    employer_counts: dict[str, int] = Field(default_factory=dict)
    posting_date_distribution: list[DateDistribution] = Field(default_factory=list)
    provider_counts: dict[str, int] = Field(default_factory=dict)
    geographic_breakdown: dict[str, int] = Field(default_factory=dict)
    country_distribution: dict[str, int] = Field(default_factory=dict)
    location_distribution: dict[str, int] = Field(default_factory=dict)
    supporting_evidence_counts: dict[str, int] = Field(default_factory=dict)


class CompensationAnalysis(BaseModel):
    """Deterministic compensation statistics computed only from valid salary records."""

    status: Literal["available", "unavailable"]
    unavailable_reason: Optional[str] = None
    total_analyzed_postings: int = Field(..., ge=0)
    unique_postings: int = Field(..., ge=0)
    postings_with_salary: int = Field(default=0, ge=0)
    postings_without_salary: int = Field(default=0, ge=0)
    salary_disclosure_percentage: float = Field(default=0.0, ge=0.0, le=100.0)
    malformed_excluded_count: int = Field(default=0, ge=0)
    currency: Optional[str] = None
    salary_period: Optional[str] = None
    salary_segment: Optional[str] = None
    minimum_salary: Optional[float] = None
    maximum_salary: Optional[float] = None
    median_salary: Optional[float] = None
    percentile_25: Optional[float] = None
    percentile_75: Optional[float] = None
    middle_50_range: Optional[tuple[float, float]] = None
    disclosed_count: int = Field(default=0, ge=0)
    predicted_count: int = Field(default=0, ge=0)
    predicted_currency: Optional[str] = None
    predicted_minimum_salary: Optional[float] = None
    predicted_maximum_salary: Optional[float] = None
    predicted_median_salary: Optional[float] = None
    mixed_currencies_detected: list[str] = Field(default_factory=list)
    mixed_periods_detected: list[str] = Field(default_factory=list)
    requested_currency: Optional[str] = None
    currency_mismatch_note: Optional[str] = None
    segmented_compensation: dict[str, dict[str, Any]] = Field(default_factory=dict)
    supporting_evidence_count: int = Field(default=0, ge=0)


class SkillCount(BaseModel):
    """Normalized skill frequency and percentage across unique postings."""

    skill: str
    count: int = Field(..., ge=1)
    percentage: float = Field(..., ge=0.0, le=100.0)


class PostingSkillsExtraction(BaseModel):
    """Structured skills extracted by Gemini for a single job posting."""

    posting_index: int = Field(
        ..., ge=0, description="0-based index of the posting within the batch."
    )
    skills: list[str] = Field(
        default_factory=list,
        description="Technical and professional skills explicitly mentioned in the posting.",
    )


class BatchSkillsExtraction(BaseModel):
    """Structured batch response for Gemini semantic skill extraction."""

    results: list[PostingSkillsExtraction] = Field(default_factory=list)


class SkillAnalysis(BaseModel):
    """Deterministic skill extraction and normalization summary."""

    total_analyzed_postings: int = Field(..., ge=0)
    unique_postings: int = Field(..., ge=0)
    postings_with_skills: int = Field(default=0, ge=0)
    postings_without_skills: int = Field(default=0, ge=0)
    postings_with_description: int = Field(default=0, ge=0)
    missing_description_count: int = Field(default=0, ge=0)
    top_skills: list[SkillCount] = Field(default_factory=list)
    evidence_counts: dict[str, int] = Field(default_factory=dict)
    skill_provenance: dict[str, int] = Field(default_factory=dict)


class MarketAnalytics(BaseModel):
    """Combined market analysis output across Demand, Compensation, and Skills."""

    total_analyzed_postings: int = Field(..., ge=0)
    unique_postings: int = Field(..., ge=0)
    batch_count: int = Field(default=1, ge=1)
    providers: list[str] = Field(default_factory=list)
    demand: DemandAnalysis
    compensation: CompensationAnalysis
    skills: SkillAnalysis
