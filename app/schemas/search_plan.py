"""Pydantic v2 schema for Gemini-generated job search planning."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, field_validator


class SearchPlan(BaseModel):
    """Structured search plan produced before querying job providers."""

    original_role: str = Field(..., description="Original clarified role requested by the user.")
    original_location: str = Field(
        ..., description="Original clarified location requested by the user."
    )
    country: Optional[str] = Field(
        default=None,
        description="Explicit target country if specified or confirmed by the user.",
    )
    title_variations: list[str] = Field(
        default_factory=list,
        description="Semantically equivalent job title variations (original title first).",
    )
    location_variations: list[str] = Field(
        default_factory=list,
        description="Initial location first, followed by expansion alternatives if needed.",
    )
    seniority: Optional[str] = Field(default=None, description="Target seniority level if specified.")
    work_mode: Optional[str] = Field(default=None, description="Target work mode if specified.")
    job_type: Optional[str] = Field(default=None, description="Job type (e.g., full-time, contract).")
    date_range: Optional[str] = Field(default=None, description="Requested recency window if any.")
    target_posting_count: int = Field(
        default=20,
        ge=1,
        le=200,
        description="Desired number of unique job postings to collect.",
    )
    selected_providers: list[str] = Field(
        default_factory=list,
        description="Ordered list of providers to query (e.g., 'youth4work', 'arbeitnow').",
    )
    search_queries: list[str] = Field(
        default_factory=list,
        description="Ordered keyword queries from most specific to broadest.",
    )
    expansion_strategy: str = Field(
        default="Round 1: broaden title keywords; Round 2: try title variations and alternative/remote locations.",
        description="Explanation of how queries will be broadened if initial results are sparse.",
    )

    @field_validator(
        "title_variations",
        "location_variations",
        "selected_providers",
        "search_queries",
        mode="before",
    )
    @classmethod
    def _clean_list(cls, value: object) -> list[str]:
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("Expected a list of strings.")
        return [str(v).strip() for v in value if str(v).strip()]
