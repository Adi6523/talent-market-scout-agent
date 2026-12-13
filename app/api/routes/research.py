"""REST endpoints for executing and resuming Talent Market Scout LangGraph workflows."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Response

from app.api.dependencies import ScoutAPIRuntime, get_runtime
from app.api.schemas.research import (
    ApprovalRequest,
    ClarifyResearchRequest,
    ErrorResponse,
    MarketBriefReportResponse,
    ResearchStatusResponse,
    SearchPlanResponse,
    StartResearchRequest,
)


router = APIRouter(prefix="/api/research", tags=["research"])


@router.post(
    "",
    response_model=ResearchStatusResponse,
    responses={422: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    summary="Start a talent market research run",
    description=(
        "Creates a research_id and LangGraph thread_id, starts the LangGraph scout workflow, "
        "and returns whether the run is interrupted (clarification or search-plan approval) or completed."
    ),
)
def start_research(
    payload: StartResearchRequest,
    runtime: ScoutAPIRuntime = Depends(get_runtime),
) -> ResearchStatusResponse:
    return runtime.start_research(payload.request)


@router.get(
    "/{research_id}",
    response_model=ResearchStatusResponse,
    responses={404: {"model": ErrorResponse}, 410: {"model": ErrorResponse}},
    summary="Get research status and pending interrupt",
    description="Returns current workflow status, progress fields, errors, and any active HITL interrupt.",
)
def get_research_status(
    research_id: str,
    runtime: ScoutAPIRuntime = Depends(get_runtime),
) -> ResearchStatusResponse:
    return runtime.get_status(research_id)


@router.post(
    "/{research_id}/clarify",
    response_model=ResearchStatusResponse,
    responses={
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        410: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
    summary="Submit clarification answers",
    description="Resumes an interrupted clarification request on the same LangGraph thread_id.",
)
def clarify_research(
    research_id: str,
    payload: ClarifyResearchRequest,
    runtime: ScoutAPIRuntime = Depends(get_runtime),
) -> ResearchStatusResponse:
    return runtime.resume_clarification(research_id, payload.answers)


@router.get(
    "/{research_id}/plan",
    response_model=SearchPlanResponse,
    responses={404: {"model": ErrorResponse}, 409: {"model": ErrorResponse}, 410: {"model": ErrorResponse}},
    summary="Get generated search plan and review details",
    description="Returns the generated SearchPlan, structured review summary, and approval status.",
)
def get_search_plan(
    research_id: str,
    runtime: ScoutAPIRuntime = Depends(get_runtime),
) -> SearchPlanResponse:
    return runtime.get_plan(research_id)


@router.post(
    "/{research_id}/approve",
    response_model=ResearchStatusResponse,
    responses={
        400: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        410: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
    summary="Approve, modify, or reject the search plan",
    description=(
        "Resumes the paused search-plan approval interrupt on the same thread_id. "
        "Supports repeated modification + re-approval, approval to execute searches, or rejection."
    ),
)
def approve_search_plan(
    research_id: str,
    payload: ApprovalRequest,
    runtime: ScoutAPIRuntime = Depends(get_runtime),
) -> ResearchStatusResponse:
    return runtime.resume_approval(
        research_id,
        action=payload.action,
        modifications=payload.modifications,
        feedback=payload.feedback,
    )


@router.get(
    "/{research_id}/report",
    response_model=MarketBriefReportResponse,
    responses={404: {"model": ErrorResponse}, 409: {"model": ErrorResponse}, 410: {"model": ErrorResponse}},
    summary="Get final MarketBrief report JSON",
    description="Returns the validated MarketBrief JSON, generation method (gemini or deterministic_fallback), and limitations.",
)
def get_research_report(
    research_id: str,
    runtime: ScoutAPIRuntime = Depends(get_runtime),
) -> MarketBriefReportResponse:
    return runtime.get_report(research_id)


@router.get(
    "/{research_id}/download",
    responses={
        400: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        410: {"model": ErrorResponse},
    },
    summary="Download final MarketBrief report",
    description="Downloads the generated MarketBrief as JSON or Markdown.",
)
def download_research_report(
    research_id: str,
    format: str = Query(
        default="markdown",
        description="Output format: 'json' or 'markdown'.",
        examples=["markdown", "json"],
    ),
    runtime: ScoutAPIRuntime = Depends(get_runtime),
) -> Response:
    content, media_type, filename = runtime.get_download_payload(research_id, format)
    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
