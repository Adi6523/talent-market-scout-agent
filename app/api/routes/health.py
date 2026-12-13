"""Health check endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.schemas.research import HealthResponse


router = APIRouter(prefix="/api", tags=["health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Check API health",
    description="Returns service health status, API version, and configured LangGraph checkpointer backend.",
)
def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok",
        service="talent-market-scout-api",
        version="0.1.0",
        checkpointer_backend="sqlite",
    )
