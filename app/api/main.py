"""FastAPI application entrypoint for Talent Market Scout Agent."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.language_models.chat_models import BaseChatModel

from app.api.dependencies import ScoutAPIRuntime
from app.api.routes.health import router as health_router
from app.api.routes.research import router as research_router
from app.services.jobs_provider import JobsProvider
from app.utils.config import load_settings


DEFAULT_FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"


def create_app(
    *,
    db_path: Optional[Path] = None,
    llm: Optional[BaseChatModel] = None,
    providers: Optional[dict[str, JobsProvider]] = None,
    frontend_dist: Optional[Path] = None,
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

    dist_dir = (frontend_dist or DEFAULT_FRONTEND_DIST).resolve()
    index_file = dist_dir / "index.html"
    if index_file.is_file():
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            application.mount(
                "/assets",
                StaticFiles(directory=str(assets_dir)),
                name="frontend-assets",
            )

        @application.get("/{full_path:path}", include_in_schema=False)
        async def serve_spa(full_path: str) -> FileResponse:
            cleaned = full_path.lstrip("/")
            if cleaned == "api" or cleaned.startswith("api/"):
                raise HTTPException(status_code=404, detail="Not Found")
            if cleaned:
                candidate = (dist_dir / cleaned).resolve()
                try:
                    candidate.relative_to(dist_dir)
                except ValueError as exc:
                    raise HTTPException(status_code=404, detail="Not Found") from exc
                if candidate.is_file():
                    return FileResponse(candidate)
            return FileResponse(index_file)

    return application


app = create_app()
