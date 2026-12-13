"""FastAPI application entrypoint for Talent Market Scout Agent."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.language_models.chat_models import BaseChatModel

from app.api.dependencies import ScoutAPIRuntime
from app.api.routes.health import router as health_router
from app.api.routes.research import router as research_router
from app.services.jobs_provider import JobsProvider
from app.utils.config import load_settings


def create_app(
    *,
    db_path: Optional[Path] = None,
    llm: Optional[BaseChatModel] = None,
    providers: Optional[dict[str, JobsProvider]] = None,
) -> FastAPI:
    """Create and configure the FastAPI application with SQLite persistence."""
    load_settings(require_api_key=False)

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> Any:
        runtime = ScoutAPIRuntime(db_path=db_path, llm=llm, providers=providers)
        fastapi_app.state.runtime = runtime
        try:
            yield
        finally:
            runtime.close()

    application = FastAPI(
        title="Talent Market Scout Agent API",
        version="0.1.0",
        description=(
            "REST API exposing the LangGraph Talent Market Scout workflow, "
            "including HITL clarification, search-plan approval, and MarketBrief reporting."
        ),
        lifespan=lifespan,
    )

    default_origins = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]
    extra_origins = [
        origin.strip().rstrip("/")
        for origin in os.getenv("CORS_ALLOWED_ORIGINS", "").split(",")
        if origin.strip()
    ]
    allowed_origins = list(dict.fromkeys(default_origins + extra_origins))

    application.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Content-Disposition"],
    )

    application.include_router(health_router)
    application.include_router(research_router)
    return application


app = create_app()
