"""OpenAPI-documented Pydantic schemas for Talent Market Scout REST endpoints."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


ResearchRunStatus = Literal[
    "awaiting_clarification",
    "awaiting_plan_approval",
    "completed",
    "rejected",
    "failed",
]


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(..., examples=["ok"])
    service: str = Field(..., examples=["talent-market-scout-api"])
    version: str = Field(..., examples=["0.1.0"])
    checkpointer_backend: str = Field(..., examples=["sqlite"])


class StartResearchRequest(BaseModel):
    """Request payload to start a new talent market research run."""

    request: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="Natural-language hiring request.",
        examples=["Find Data Analyst jobs in Bangalore, India."],
    )

    @field_validator("request")
    @classmethod
    def _strip_request(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 3:
            raise ValueError("Hiring request must contain at least 3 non-whitespace characters.")
        return cleaned


class ClarifyResearchRequest(BaseModel):
    """Clarification answers to resume an interrupted clarification step."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "answers": {
                    "Which specific engineering discipline?": "Software Engineer",
                    "Which city in Texas?": "Austin, TX",
                }
            }
        }
    )

    answers: dict[str, str] = Field(
        ...,
        min_length=1,
        description="Mapping of clarifying question text (or field name) to user answer.",
    )

    @field_validator("answers")
    @classmethod
    def _validate_non_empty_answers(cls, value: dict[str, str]) -> dict[str, str]:
        cleaned = {str(k).strip(): str(v).strip() for k, v in value.items() if str(k).strip() and str(v).strip()}
        if not cleaned:
            raise ValueError("At least one non-empty clarification answer is required.")
        return cleaned


class ApprovalRequest(BaseModel):
    """User decision for the generated search plan."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"action": "approve", "feedback": "Looks good, proceed."},
                {
                    "action": "modify",
                    "modifications": {"target_posting_count": 30, "country": "India"},
                    "feedback": "Increase target count.",
                },
                {"action": "reject", "feedback": "Wrong target market."},
            ]
        }
    )

    action: Literal["approve", "modify", "reject"] = Field(
        ..., description="Decision on the proposed search plan."
    )
    modifications: Optional[dict[str, Any]] = Field(
        default=None,
        description="Partial SearchPlan fields to update when action='modify'.",
    )
    feedback: Optional[str] = Field(
        default=None,
        description="Optional user note or rejection reason.",
    )


class ResearchProgress(BaseModel):
    """Summary of current LangGraph AgentState progress."""

    role: Optional[str] = None
    location: Optional[str] = None
    seniority: Optional[str] = None
    work_mode: Optional[str] = None
    currency: Optional[str] = None
    is_clear: Optional[bool] = None
    clarification_completed: bool = False
    clarification_attempts: int = 0
    search_plan_approval_status: Optional[str] = None
    approval_attempts: int = 0
    postings_retained: int = 0
    expansion_rounds_used: int = 0
    market_brief_generated: bool = False


class ResearchStatusResponse(BaseModel):
    """Unified status response returned after starting, polling, or resuming a run."""

    research_id: str = Field(..., examples=["res_1234abcd"])
    thread_id: str = Field(..., examples=["550e8400-e29b-41d4-a716-446655440000"])
    status: ResearchRunStatus
    original_request: str
    pending_interrupt: Optional[dict[str, Any]] = Field(
        default=None,
        description="Active LangGraph interrupt payload when paused for clarification or plan approval.",
    )
    progress: ResearchProgress
    errors: list[str] = Field(default_factory=list)


class SearchPlanResponse(BaseModel):
    """Search plan and approval review details."""

    research_id: str
    thread_id: str
    status: ResearchRunStatus
    search_plan_approval_status: Optional[str] = None
    approval_attempts: int = 0
    approval_feedback: Optional[str] = None
    search_plan_review: Optional[dict[str, Any]] = None
    search_plan: Optional[dict[str, Any]] = None


class MarketBriefReportResponse(BaseModel):
    """Final MarketBrief JSON with generation provenance and limitations."""

    research_id: str
    thread_id: str
    report_status: Literal["generated", "not_generated", "rejected"]
    generation_method: Optional[Literal["gemini", "deterministic_fallback"]] = None
    market_brief: Optional[dict[str, Any]] = None
    market_analytics: Optional[dict[str, Any]] = None
    job_postings: list[dict[str, Any]] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    """Standard JSON error payload."""

    detail: str
