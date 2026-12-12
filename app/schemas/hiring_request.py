"""Pydantic v2 models for hiring request parsing and clarity evaluation."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class HiringRequest(BaseModel):
    """Structured representation of a hiring request extracted from user input.

    Role and location are the primary search dimensions. Optional attributes
    must remain None when not explicitly stated by the user.
    """

    role: Optional[str] = Field(
        default=None,
        description="Target job title or role (e.g., 'Data Analyst', 'Backend Engineer').",
    )
    location: Optional[str] = Field(
        default=None,
        description="Target hiring location such as city, state, or country.",
    )
    seniority: Optional[str] = Field(
        default=None,
        description="Explicitly stated seniority level (e.g., 'Junior', 'Senior', 'Staff').",
    )
    work_mode: Optional[str] = Field(
        default=None,
        description="Explicitly stated work mode (e.g., 'Remote', 'Hybrid', 'Onsite').",
    )
    currency: Optional[str] = Field(
        default=None,
        description="Explicitly stated compensation currency (e.g., 'USD', 'INR').",
    )
    additional_details: Optional[str] = Field(
        default=None,
        description="Any additional hiring context explicitly provided by the user.",
    )

    @field_validator(
        "role",
        "location",
        "seniority",
        "work_mode",
        "currency",
        "additional_details",
        mode="before",
    )
    @classmethod
    def _normalize_blank_to_none(cls, value: Optional[str]) -> Optional[str]:
        """Convert empty or whitespace-only strings to None so missing fields stay None."""
        if value is None:
            return None
        if isinstance(value, str):
            stripped = value.strip()
            return stripped if stripped else None
        return value


class ClarityAssessment(BaseModel):
    """Structured assessment of whether a hiring request is clear enough to proceed.

    Validation rules:
    - Maximum of 3 clarifying questions.
    - No unnecessary questions when the request is already clear.
    - At least 1 clarifying question when the request is marked ambiguous.
    """

    is_clear: bool = Field(
        ...,
        description=(
            "True if role and location are specific enough to run a talent market search; "
            "False if critical ambiguity exists."
        ),
    )
    ambiguity_reasons: list[str] = Field(
        default_factory=list,
        description="Concise reasons explaining why the request is ambiguous, if any.",
    )
    clarifying_questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="Between 1 and 3 targeted clarifying questions when is_clear is False.",
    )

    @field_validator("ambiguity_reasons", "clarifying_questions", mode="before")
    @classmethod
    def _clean_string_list(cls, value: object) -> list[str]:
        """Normalize string lists by stripping whitespace and dropping empty items."""
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("Expected a list of strings.")
        cleaned: list[str] = []
        for item in value:
            if isinstance(item, str):
                text = item.strip()
                if text:
                    cleaned.append(text)
        return cleaned

    @field_validator("clarifying_questions")
    @classmethod
    def _validate_max_three_questions(cls, value: list[str]) -> list[str]:
        """Enforce a maximum of three clarifying questions."""
        if len(value) > 3:
            raise ValueError("clarifying_questions cannot contain more than 3 questions.")
        return value

    @model_validator(mode="after")
    def _validate_clarity_consistency(self) -> "ClarityAssessment":
        """Ensure clarifying_questions aligns with is_clear."""
        if self.is_clear and self.clarifying_questions:
            raise ValueError("clarifying_questions must be empty when is_clear is True.")
        if not self.is_clear and not self.clarifying_questions:
            raise ValueError(
                "At least one clarifying question is required when is_clear is False."
            )
        return self
