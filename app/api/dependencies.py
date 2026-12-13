"""SQLite persistence, LangGraph SqliteSaver checkpointer, and FastAPI runtime dependencies."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import HTTPException, Request, status
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from app.api.schemas.research import (
    MarketBriefReportResponse,
    ResearchProgress,
    ResearchRunStatus,
    ResearchStatusResponse,
    SearchPlanResponse,
)
from app.graph.builder import build_scout_graph, create_thread_config
from app.graph.nodes import _build_search_plan_review
from app.graph.state import create_initial_state
from app.schemas.search_plan import SearchPlan
from app.services.jobs_provider import JobsProvider


DEFAULT_API_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "scout_api.db"


@dataclass
class ResearchRecord:
    """Persisted metadata row mapping a public research_id to a LangGraph thread_id."""

    research_id: str
    thread_id: str
    original_request: str
    status: ResearchRunStatus
    pending_interrupt_type: Optional[str]
    pending_interrupt_json: Optional[str]
    error_message: Optional[str]
    created_at: str
    updated_at: str


class SQLiteResearchStore:
    """Thread-safe SQLite persistence for research_id -> thread_id mapping and status."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._lock = threading.Lock()
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS research_runs (
                    research_id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    original_request TEXT NOT NULL,
                    status TEXT NOT NULL,
                    pending_interrupt_type TEXT,
                    pending_interrupt_json TEXT,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.commit()

    def upsert(self, record: ResearchRecord) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO research_runs (
                    research_id, thread_id, original_request, status,
                    pending_interrupt_type, pending_interrupt_json, error_message,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(research_id) DO UPDATE SET
                    status = excluded.status,
                    pending_interrupt_type = excluded.pending_interrupt_type,
                    pending_interrupt_json = excluded.pending_interrupt_json,
                    error_message = excluded.error_message,
                    updated_at = excluded.updated_at
                """,
                (
                    record.research_id,
                    record.thread_id,
                    record.original_request,
                    record.status,
                    record.pending_interrupt_type,
                    record.pending_interrupt_json,
                    record.error_message,
                    record.created_at,
                    record.updated_at,
                ),
            )
            self._conn.commit()

    def get(self, research_id: str) -> Optional[ResearchRecord]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT research_id, thread_id, original_request, status,
                       pending_interrupt_type, pending_interrupt_json, error_message,
                       created_at, updated_at
                FROM research_runs
                WHERE research_id = ?
                """,
                (research_id,),
            ).fetchone()
        if row is None:
            return None
        return ResearchRecord(
            research_id=row[0],
            thread_id=row[1],
            original_request=row[2],
            status=row[3],
            pending_interrupt_type=row[4],
            pending_interrupt_json=row[5],
            error_message=row[6],
            created_at=row[7],
            updated_at=row[8],
        )


_SECRET_ENV_NAMES = (
    "GOOGLE_API_KEY",
    "ADZUNA_APP_ID",
    "ADZUNA_APP_KEY",
    "JOOBLE_API_KEY",
)
_QUERY_SECRET_RE = re.compile(
    r"([?&](?:api_key|app_key|app_id|key|token)=)([^&\s]+)",
    re.IGNORECASE,
)
_WINDOWS_PATH_RE = re.compile(r"[A-Za-z]:\\(?:[^\\/:*?\"<>|\r\n]+\\)*[^\s\"'<>|]*")


def _sanitize_error_message(message: str) -> str:
    """Redact secret values, credential query params, and local file paths from API errors."""
    sanitized = str(message)
    for env_name in _SECRET_ENV_NAMES:
        val = os.getenv(env_name, "").strip()
        if val and not val.lower().startswith("your-"):
            sanitized = sanitized.replace(val, "[REDACTED]")
    sanitized = _QUERY_SECRET_RE.sub(r"\1[REDACTED]", sanitized)
    sanitized = _WINDOWS_PATH_RE.sub("[LOCAL_PATH]", sanitized)
    return sanitized


def _sanitize_errors(errors: list[Any]) -> list[str]:
    """Sanitize a list of error strings before returning them in API responses."""
    return [_sanitize_error_message(str(err)) for err in errors]


def _extract_interrupt_payload(graph_result: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Extract the active LangGraph interrupt payload dict from an invoke result."""
    interrupts = graph_result.get("__interrupt__")
    if not interrupts:
        return None
    first = interrupts[0]
    value = getattr(first, "value", first)
    return value if isinstance(value, dict) else {"value": value}


def _derive_status_from_state(
    state_values: dict[str, Any],
    pending_interrupt: Optional[dict[str, Any]],
) -> ResearchRunStatus:
    """Determine normalized API ResearchRunStatus from graph state and interrupt."""
    if pending_interrupt is not None:
        itype = pending_interrupt.get("type")
        if itype == "clarification_request":
            return "awaiting_clarification"
        if itype == "search_plan_approval":
            return "awaiting_plan_approval"
    if state_values.get("search_plan_approval_status") == "rejected":
        return "rejected"
    return "completed"


def _build_progress(state_values: dict[str, Any]) -> ResearchProgress:
    """Project AgentState dict into the API ResearchProgress model."""
    return ResearchProgress(
        role=state_values.get("role"),
        location=state_values.get("location"),
        seniority=state_values.get("seniority"),
        work_mode=state_values.get("work_mode"),
        currency=state_values.get("currency"),
        is_clear=state_values.get("is_clear"),
        clarification_completed=bool(state_values.get("clarification_completed", False)),
        clarification_attempts=int(state_values.get("clarification_attempts") or 0),
        search_plan_approval_status=state_values.get("search_plan_approval_status"),
        approval_attempts=int(state_values.get("approval_attempts") or 0),
        postings_retained=len(state_values.get("job_postings") or []),
        expansion_rounds_used=int(state_values.get("expansion_rounds_used") or 0),
        market_brief_generated=state_values.get("market_brief") is not None,
    )


def _detect_generation_method(state_values: dict[str, Any]) -> Optional[str]:
    """Identify whether the MarketBrief came from Gemini or deterministic fallback."""
    brief = state_values.get("market_brief")
    if not isinstance(brief, dict):
        return None
    summary = str(brief.get("executive_summary") or "")
    if summary.startswith("[Deterministic Fallback Report]"):
        return "deterministic_fallback"
    errors = state_values.get("errors") or []
    if any("deterministic fallback" in str(e).lower() for e in errors):
        return "deterministic_fallback"
    return "gemini"


class ScoutAPIRuntime:
    """Coordinates SQLite persistence, SqliteSaver checkpointer, and LangGraph execution."""

    def __init__(
        self,
        *,
        db_path: Optional[Path] = None,
        llm: Optional[BaseChatModel] = None,
        providers: Optional[dict[str, JobsProvider]] = None,
    ) -> None:
        resolved_path = db_path or Path(
            os.getenv("SCOUT_API_DB_PATH", str(DEFAULT_API_DB_PATH))
        )
        if str(resolved_path) != ":memory:":
            resolved_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = resolved_path
        self._conn = sqlite3.connect(
            str(resolved_path),
            check_same_thread=False,
            timeout=30.0,
        )
        if str(resolved_path) != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA busy_timeout=30000;")
            self._store_conn = sqlite3.connect(
                str(resolved_path),
                check_same_thread=False,
                timeout=30.0,
            )
            self._store_conn.execute("PRAGMA journal_mode=WAL;")
            self._store_conn.execute("PRAGMA busy_timeout=30000;")
        else:
            self._store_conn = self._conn
        self.checkpointer = SqliteSaver(self._conn)
        self.checkpointer.setup()
        self.store = SQLiteResearchStore(self._store_conn)
        self.graph = build_scout_graph(
            llm=llm,
            checkpointer=self.checkpointer,
            providers=providers,
            require_plan_approval=True,
        )

    def close(self) -> None:
        if self._store_conn is not self._conn:
            self._store_conn.close()
        self._conn.close()

    def _require_record(self, research_id: str) -> ResearchRecord:
        record = self.store.get(research_id)
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown research_id '{research_id}'.",
            )
        return record

    def _load_state_snapshot(self, record: ResearchRecord) -> tuple[dict[str, Any], Optional[dict[str, Any]]]:
        """Load latest AgentState and any pending interrupt from SqliteSaver."""
        config = create_thread_config(record.thread_id)
        snapshot = self.graph.get_state(config)
        values = dict(snapshot.values) if snapshot and snapshot.values else {}
        if not values:
            raise HTTPException(
                status_code=status.HTTP_410_GONE,
                detail=f"Graph checkpoint state for research_id '{record.research_id}' is missing or expired.",
            )

        pending_interrupt: Optional[dict[str, Any]] = None
        if snapshot.tasks:
            for task in snapshot.tasks:
                task_interrupts = getattr(task, "interrupts", None) or ()
                if task_interrupts:
                    val = getattr(task_interrupts[0], "value", task_interrupts[0])
                    pending_interrupt = val if isinstance(val, dict) else {"value": val}
                    break

        if pending_interrupt is None and record.pending_interrupt_json:
            if record.status in ("awaiting_clarification", "awaiting_plan_approval"):
                try:
                    pending_interrupt = json.loads(record.pending_interrupt_json)
                except json.JSONDecodeError:
                    pending_interrupt = None

        return values, pending_interrupt

    def _persist_and_format_status(
        self,
        *,
        research_id: str,
        thread_id: str,
        original_request: str,
        created_at: str,
        graph_result: dict[str, Any],
    ) -> ResearchStatusResponse:
        pending_interrupt = _extract_interrupt_payload(graph_result)
        run_status = _derive_status_from_state(graph_result, pending_interrupt)
        now = datetime.now(timezone.utc).isoformat()
        self.store.upsert(
            ResearchRecord(
                research_id=research_id,
                thread_id=thread_id,
                original_request=original_request,
                status=run_status,
                pending_interrupt_type=(
                    pending_interrupt.get("type") if pending_interrupt else None
                ),
                pending_interrupt_json=(
                    json.dumps(pending_interrupt) if pending_interrupt else None
                ),
                error_message=None,
                created_at=created_at,
                updated_at=now,
            )
        )
        return ResearchStatusResponse(
            research_id=research_id,
            thread_id=thread_id,
            status=run_status,
            original_request=original_request,
            pending_interrupt=pending_interrupt,
            progress=_build_progress(graph_result),
            errors=_sanitize_errors(list(graph_result.get("errors") or [])),
        )

    def start_research(self, request_text: str) -> ResearchStatusResponse:
        research_id = f"res_{uuid.uuid4().hex[:12]}"
        config = create_thread_config()
        thread_id = config["configurable"]["thread_id"]
        now = datetime.now(timezone.utc).isoformat()

        try:
            result = self.graph.invoke(create_initial_state(request_text), config=config)
        except Exception as exc:
            safe_msg = _sanitize_error_message(str(exc))
            self.store.upsert(
                ResearchRecord(
                    research_id=research_id,
                    thread_id=thread_id,
                    original_request=request_text,
                    status="failed",
                    pending_interrupt_type=None,
                    pending_interrupt_json=None,
                    error_message=safe_msg,
                    created_at=now,
                    updated_at=now,
                )
            )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to execute research workflow: {safe_msg}",
            ) from exc

        return self._persist_and_format_status(
            research_id=research_id,
            thread_id=thread_id,
            original_request=request_text,
            created_at=now,
            graph_result=result,
        )

    def get_status(self, research_id: str) -> ResearchStatusResponse:
        record = self._require_record(research_id)
        if record.status == "failed":
            return ResearchStatusResponse(
                research_id=record.research_id,
                thread_id=record.thread_id,
                status="failed",
                original_request=record.original_request,
                pending_interrupt=None,
                progress=ResearchProgress(),
                errors=[record.error_message] if record.error_message else [],
            )

        values, pending_interrupt = self._load_state_snapshot(record)
        run_status = _derive_status_from_state(values, pending_interrupt)
        return ResearchStatusResponse(
            research_id=record.research_id,
            thread_id=record.thread_id,
            status=run_status,
            original_request=record.original_request,
            pending_interrupt=pending_interrupt,
            progress=_build_progress(values),
            errors=_sanitize_errors(list(values.get("errors") or [])),
        )

    def resume_clarification(
        self,
        research_id: str,
        answers: dict[str, str],
    ) -> ResearchStatusResponse:
        record = self._require_record(research_id)
        values, pending_interrupt = self._load_state_snapshot(record)
        current_status = _derive_status_from_state(values, pending_interrupt)

        if current_status != "awaiting_clarification":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Research '{research_id}' is not awaiting clarification "
                    f"(current status: '{current_status}')."
                ),
            )

        config = create_thread_config(record.thread_id)
        try:
            result = self.graph.invoke(Command(resume=answers), config=config)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to resume clarification: {_sanitize_error_message(str(exc))}",
            ) from exc

        return self._persist_and_format_status(
            research_id=record.research_id,
            thread_id=record.thread_id,
            original_request=record.original_request,
            created_at=record.created_at,
            graph_result=result,
        )

    def get_plan(self, research_id: str) -> SearchPlanResponse:
        record = self._require_record(research_id)
        values, pending_interrupt = self._load_state_snapshot(record)
        current_status = _derive_status_from_state(values, pending_interrupt)

        raw_plan = values.get("approved_search_plan") or values.get("search_plan")
        if not isinstance(raw_plan, dict):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Search plan is not yet available for research '{research_id}' "
                    f"(current status: '{current_status}')."
                ),
            )

        review = (
            pending_interrupt.get("search_plan_review")
            if isinstance(pending_interrupt, dict) and "search_plan_review" in pending_interrupt
            else _build_search_plan_review(values, SearchPlan.model_validate(raw_plan))
        )

        return SearchPlanResponse(
            research_id=record.research_id,
            thread_id=record.thread_id,
            status=current_status,
            search_plan_approval_status=values.get("search_plan_approval_status") or "pending",
            approval_attempts=int(values.get("approval_attempts") or 0),
            approval_feedback=values.get("approval_feedback"),
            search_plan_review=review,
            search_plan=raw_plan,
        )

    def resume_approval(
        self,
        research_id: str,
        *,
        action: str,
        modifications: Optional[dict[str, Any]] = None,
        feedback: Optional[str] = None,
    ) -> ResearchStatusResponse:
        record = self._require_record(research_id)
        values, pending_interrupt = self._load_state_snapshot(record)
        current_status = _derive_status_from_state(values, pending_interrupt)

        if current_status != "awaiting_plan_approval":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Research '{research_id}' is not awaiting search-plan approval "
                    f"(current status: '{current_status}')."
                ),
            )

        resume_payload: dict[str, Any] = {"action": action}
        if modifications is not None:
            resume_payload["modifications"] = modifications
        if feedback is not None:
            resume_payload["feedback"] = feedback

        config = create_thread_config(record.thread_id)
        try:
            result = self.graph.invoke(Command(resume=resume_payload), config=config)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to process search-plan approval: {_sanitize_error_message(str(exc))}",
            ) from exc

        response = self._persist_and_format_status(
            research_id=record.research_id,
            thread_id=record.thread_id,
            original_request=record.original_request,
            created_at=record.created_at,
            graph_result=result,
        )

        if (
            response.pending_interrupt
            and response.pending_interrupt.get("status") == "invalid"
        ):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=response.pending_interrupt.get("validation_error")
                or "Invalid search-plan approval payload.",
            )

        return response

    def get_report(self, research_id: str) -> MarketBriefReportResponse:
        record = self._require_record(research_id)
        values, pending_interrupt = self._load_state_snapshot(record)
        current_status = _derive_status_from_state(values, pending_interrupt)

        if current_status in ("awaiting_clarification", "awaiting_plan_approval"):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Report is not ready yet for research '{research_id}' "
                    f"(current status: '{current_status}')."
                ),
            )

        brief = values.get("market_brief")
        if current_status == "rejected":
            report_status = "rejected"
        elif brief is not None:
            report_status = "generated"
        else:
            report_status = "not_generated"

        limitations = list(values.get("broadening_disclosures") or [])
        if isinstance(brief, dict):
            run_notes = brief.get("run_notes") or {}
            for lim in run_notes.get("relevant_limitations") or []:
                if lim not in limitations:
                    limitations.append(lim)

        raw_analytics = values.get("market_analytics")
        raw_postings = values.get("job_postings")
        job_postings = (
            [p for p in raw_postings if isinstance(p, dict)]
            if isinstance(raw_postings, list)
            else []
        )
        return MarketBriefReportResponse(
            research_id=record.research_id,
            thread_id=record.thread_id,
            report_status=report_status,
            generation_method=_detect_generation_method(values),
            market_brief=brief if isinstance(brief, dict) else None,
            market_analytics=raw_analytics if isinstance(raw_analytics, dict) else None,
            job_postings=job_postings,
            limitations=limitations,
            errors=_sanitize_errors(list(values.get("errors") or [])),
        )

    def get_download_payload(
        self,
        research_id: str,
        fmt: str,
    ) -> tuple[str, str, str]:
        """Return (content, media_type, filename) for JSON or Markdown download."""
        normalized_fmt = fmt.strip().lower()
        if normalized_fmt not in ("json", "markdown", "md"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported download format '{fmt}'. Use 'json' or 'markdown'.",
            )

        record = self._require_record(research_id)
        values, pending_interrupt = self._load_state_snapshot(record)
        current_status = _derive_status_from_state(values, pending_interrupt)

        if current_status in ("awaiting_clarification", "awaiting_plan_approval"):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Report is not ready for download (current status: '{current_status}').",
            )

        if normalized_fmt == "json":
            content = values.get("market_brief_json")
            if not content and isinstance(values.get("market_brief"), dict):
                content = json.dumps(values["market_brief"], indent=2)
            if not content:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="JSON report is unavailable for this research run.",
                )
            return content, "application/json", f"market_brief_{research_id}.json"

        md_content = values.get("market_brief_markdown")
        if not md_content:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Markdown report is unavailable for this research run.",
            )
        return md_content, "text/markdown; charset=utf-8", f"market_brief_{research_id}.md"


def get_runtime(request: Request) -> ScoutAPIRuntime:
    """FastAPI dependency returning the app-scoped ScoutAPIRuntime."""
    return request.app.state.runtime
