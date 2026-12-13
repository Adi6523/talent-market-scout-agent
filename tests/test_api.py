"""FastAPI backend integration tests using TestClient and SQLite persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.api.main import create_app
from app.schemas.analytics import BatchSkillsExtraction, PostingSkillsExtraction
from app.schemas.hiring_request import ClarityAssessment, HiringRequest
from app.schemas.market_brief import BriefRecommendations, GeminiBriefDraft, KeyInsight
from app.schemas.search_plan import SearchPlan
from app.services.jobs_provider import JobPosting, JobSearchQuery, JobsProvider


class _FakeAPILLM:
    """Deterministic structured-output LLM supporting sequential responses per schema."""

    def __init__(self, responses: dict[Any, Any]) -> None:
        self._responses = responses
        self._counts: dict[Any, int] = {}

    def with_structured_output(self, schema: Any, **_kwargs: Any) -> Any:
        raw = self._responses.get(schema)
        if isinstance(raw, list):
            idx = self._counts.get(schema, 0)
            self._counts[schema] = idx + 1
            response = raw[min(idx, len(raw) - 1)]
        else:
            response = raw

        class _Runnable:
            def invoke(self, _messages: Any) -> Any:
                if isinstance(response, Exception):
                    raise response
                return response

        return _Runnable()


class _SpyProvider(JobsProvider):
    """Spy JobsProvider returning a realistic Indian Data Analyst posting."""

    def __init__(self) -> None:
        self.calls: list[JobSearchQuery] = []

    def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
        self.calls.append(query)
        return [
            JobPosting(
                title="Data Analyst",
                company="Acme Analytics",
                location="Bangalore, India",
                experience="Mid-level (2-4 years)",
                description="Analyze business metrics with SQL and Python.",
                skills=["SQL", "Python"],
                url="https://jobs.example/da-api-1",
                source="youth4work",
            )
        ]


def _make_llm(
    *,
    clarity: ClarityAssessment | list[ClarityAssessment] | None = None,
    brief_response: Any = None,
) -> _FakeAPILLM:
    return _FakeAPILLM(
        responses={
            HiringRequest: HiringRequest(
                role="Data Analyst",
                location="Bangalore, India",
                seniority="Mid-level",
                work_mode="onsite",
                currency="INR",
            ),
            ClarityAssessment: clarity or ClarityAssessment(is_clear=True),
            SearchPlan: SearchPlan(
                original_role="Data Analyst",
                original_location="Bangalore, India",
                country="India",
                title_variations=["Data Analyst", "BI Analyst"],
                location_variations=["Bangalore, India"],
                seniority="Mid-level",
                work_mode="onsite",
                job_type="full-time",
                target_posting_count=15,
                selected_providers=["youth4work"],
                search_queries=["Data Analyst"],
            ),
            BatchSkillsExtraction: BatchSkillsExtraction(
                postings=[PostingSkillsExtraction(posting_index=0, skills=["SQL", "Python"])]
            ),
            GeminiBriefDraft: brief_response
            or GeminiBriefDraft(
                executive_summary=(
                    "Observed sample demand for Data Analyst in Bangalore shows 1 unique posting. "
                    "SQL and Python are requested, while employer-disclosed salary is unavailable."
                ),
                key_insights=[
                    KeyInsight(
                        insight="SQL is requested in 1 posting in the retrieved sample.",
                        confidence="Low",
                        supporting_posting_count=1,
                        evidence="SkillAnalysis records SQL in 1 posting.",
                        metric_source="skills",
                        metric_value=1.0,
                    )
                ],
                recommendations=BriefRecommendations(
                    suggested_job_title="Data Analyst",
                    salary_band=None,
                    top_skills=["SQL", "Python"],
                ),
                hiring_outlook="Competitive",
                hiring_outlook_reason="Limited sample size of 1 posting; treat as directional.",
            ),
        }
    )


def test_health_endpoint(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "api.db", llm=_make_llm(), providers={"youth4work": _SpyProvider()})
    with TestClient(app) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["checkpointer_backend"] == "sqlite"


def test_full_clear_research_modify_reapprove_report_and_download(tmp_path: Path) -> None:
    spy = _SpyProvider()
    app = create_app(db_path=tmp_path / "api.db", llm=_make_llm(), providers={"youth4work": spy})

    with TestClient(app) as client:
        # 1. Start clear research -> pauses at plan approval
        start = client.post("/api/research", json={"request": "Find Data Analyst jobs in Bangalore, India."})
        assert start.status_code == 200
        data = start.json()
        research_id = data["research_id"]
        assert data["status"] == "awaiting_plan_approval"
        assert data["pending_interrupt"]["type"] == "search_plan_approval"
        assert len(spy.calls) == 0

        # 2. Report not ready yet -> 409
        not_ready = client.get(f"/api/research/{research_id}/report")
        assert not_ready.status_code == 409

        # 3. Inspect plan
        plan_resp = client.get(f"/api/research/{research_id}/plan")
        assert plan_resp.status_code == 200
        assert plan_resp.json()["search_plan_review"]["country"] == "India"

        # 4. Invalid modification -> 400 and still no provider calls
        bad_mod = client.post(
            f"/api/research/{research_id}/approve",
            json={"action": "modify", "modifications": {"target_posting_count": 999}},
        )
        assert bad_mod.status_code == 400
        assert len(spy.calls) == 0

        # 5. Valid modification -> re-interrupts for approval
        mod = client.post(
            f"/api/research/{research_id}/approve",
            json={"action": "modify", "modifications": {"target_posting_count": 25}},
        )
        assert mod.status_code == 200
        assert mod.json()["status"] == "awaiting_plan_approval"
        assert mod.json()["pending_interrupt"]["search_plan_review"]["maximum_results"] == 25
        assert len(spy.calls) == 0

        # 6. Approve -> completes run
        approved = client.post(
            f"/api/research/{research_id}/approve",
            json={"action": "approve", "feedback": "Proceed."},
        )
        assert approved.status_code == 200
        assert approved.json()["status"] == "completed"
        assert approved.json()["progress"]["postings_retained"] == 1
        assert approved.json()["progress"]["market_brief_generated"] is True
        assert len(spy.calls) >= 1

        # 7. Repeated resume protection -> 409
        repeat_approve = client.post(f"/api/research/{research_id}/approve", json={"action": "approve"})
        assert repeat_approve.status_code == 409

        # 8. Retrieve report JSON
        report = client.get(f"/api/research/{research_id}/report")
        assert report.status_code == 200
        rep_body = report.json()
        assert rep_body["report_status"] == "generated"
        assert rep_body["generation_method"] == "gemini"
        assert rep_body["market_brief"]["recommendations"]["suggested_job_title"] == "Data Analyst"
        assert len(rep_body["job_postings"]) == rep_body["market_brief"]["run_notes"]["postings_analysed"]
        assert rep_body["job_postings"][0]["title"] == "Data Analyst"

        # 9. Download JSON and Markdown
        dl_json = client.get(f"/api/research/{research_id}/download?format=json")
        assert dl_json.status_code == 200
        assert "application/json" in dl_json.headers["content-type"]
        assert json.loads(dl_json.text)["hiring_outlook"] == "Competitive"

        dl_md = client.get(f"/api/research/{research_id}/download?format=markdown")
        assert dl_md.status_code == 200
        assert "text/markdown" in dl_md.headers["content-type"]
        assert "# Talent Market Scout" in dl_md.text


def test_clarification_flow_and_persistence_across_restart(tmp_path: Path) -> None:
    db_file = tmp_path / "persist.db"
    spy = _SpyProvider()
    llm = _make_llm(
        clarity=[
            ClarityAssessment(
                is_clear=False,
                ambiguity_reasons=["Role and city are underspecified."],
                clarifying_questions=["Which role?", "Which city?"],
            ),
            ClarityAssessment(is_clear=True),
        ]
    )

    # First app instance starts research and pauses for clarification
    app1 = create_app(db_path=db_file, llm=llm, providers={"youth4work": spy})
    with TestClient(app1) as client1:
        start = client1.post("/api/research", json={"request": "Find Analyst jobs in India."})
        assert start.status_code == 200
        body1 = start.json()
        research_id = body1["research_id"]
        thread_id = body1["thread_id"]
        assert body1["status"] == "awaiting_clarification"
        assert body1["pending_interrupt"]["type"] == "clarification_request"

        # Calling /approve while awaiting clarification -> 409
        wrong_step = client1.post(f"/api/research/{research_id}/approve", json={"action": "approve"})
        assert wrong_step.status_code == 409

    # Second app instance (simulating server restart) resumes same research_id from SQLite
    app2 = create_app(db_path=db_file, llm=llm, providers={"youth4work": spy})
    with TestClient(app2) as client2:
        status_resp = client2.get(f"/api/research/{research_id}")
        assert status_resp.status_code == 200
        assert status_resp.json()["thread_id"] == thread_id
        assert status_resp.json()["status"] == "awaiting_clarification"

        clarified = client2.post(
            f"/api/research/{research_id}/clarify",
            json={"answers": {"Which role?": "Data Analyst", "Which city?": "Bangalore, India"}},
        )
        assert clarified.status_code == 200
        assert clarified.json()["thread_id"] == thread_id
        assert clarified.json()["status"] == "awaiting_plan_approval"

        # Repeated clarify -> 409
        repeat_clarify = client2.post(
            f"/api/research/{research_id}/clarify",
            json={"answers": {"Which role?": "Data Analyst"}},
        )
        assert repeat_clarify.status_code == 409


def test_reject_search_plan_and_unknown_research_id(tmp_path: Path) -> None:
    spy = _SpyProvider()
    app = create_app(db_path=tmp_path / "reject.db", llm=_make_llm(), providers={"youth4work": spy})

    with TestClient(app) as client:
        # Unknown ID -> 404
        assert client.get("/api/research/res_missing").status_code == 404
        assert client.post("/api/research/res_missing/clarify", json={"answers": {"q": "a"}}).status_code == 404
        assert client.get("/api/research/res_missing/plan").status_code == 404
        assert client.post("/api/research/res_missing/approve", json={"action": "approve"}).status_code == 404
        assert client.get("/api/research/res_missing/report").status_code == 404
        assert client.get("/api/research/res_missing/download").status_code == 404

        start = client.post("/api/research", json={"request": "Find Data Analyst jobs in Bangalore, India."})
        research_id = start.json()["research_id"]

        rejected = client.post(
            f"/api/research/{research_id}/approve",
            json={"action": "reject", "feedback": "Budget frozen."},
        )
        assert rejected.status_code == 200
        assert rejected.json()["status"] == "rejected"
        assert len(spy.calls) == 0

        rep = client.get(f"/api/research/{research_id}/report")
        assert rep.status_code == 200
        assert rep.json()["report_status"] == "rejected"


def test_deterministic_fallback_report_generation_method(tmp_path: Path) -> None:
    spy = _SpyProvider()
    llm = _make_llm(brief_response=RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded"))
    app = create_app(db_path=tmp_path / "fallback.db", llm=llm, providers={"youth4work": spy})

    with TestClient(app) as client:
        start = client.post("/api/research", json={"request": "Find Data Analyst jobs in Bangalore, India."})
        research_id = start.json()["research_id"]
        done = client.post(f"/api/research/{research_id}/approve", json={"action": "approve"})
        assert done.status_code == 200
        assert done.json()["status"] == "completed"

        rep = client.get(f"/api/research/{research_id}/report")
        assert rep.status_code == 200
        body = rep.json()
        assert body["report_status"] == "generated"
        assert body["generation_method"] == "deterministic_fallback"
        assert "[Deterministic Fallback Report]" in body["market_brief"]["executive_summary"]


def test_concurrent_research_requests_do_not_conflict(tmp_path: Path) -> None:
    """Simultaneous research runs maintain separate research_ids, thread_ids, and SQLite state."""
    from concurrent.futures import ThreadPoolExecutor

    spy = _SpyProvider()
    app = create_app(db_path=tmp_path / "concurrent.db", llm=_make_llm(), providers={"youth4work": spy})

    with TestClient(app) as client:
        def _run_one(idx: int) -> tuple[str, str, str]:
            r1 = client.post(
                "/api/research",
                json={"request": f"Find Data Analyst jobs in Bangalore, India ({idx})."},
            )
            assert r1.status_code == 200
            rid = r1.json()["research_id"]
            tid = r1.json()["thread_id"]
            r2 = client.post(f"/api/research/{rid}/approve", json={"action": "approve"})
            assert r2.status_code == 200
            return rid, tid, r2.json()["status"]

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(_run_one, range(4)))

        assert len({r[0] for r in results}) == 4
        assert len({r[1] for r in results}) == 4
        assert all(r[2] == "completed" for r in results)


def test_api_error_sanitization_redacts_secrets_and_paths(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Secrets, credential query params, and local Windows paths are redacted from API errors."""
    from app.services.jobs_provider import ProviderHTTPError

    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaSySecretTestKey12345")

    class _LeakingProvider(JobsProvider):
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            raise ProviderHTTPError(
                "HTTP error for https://api.adzuna.com/v1?app_key=secret999&key=AIzaSySecretTestKey12345 "
                "at E:\\Talent Market Scout Agent\\talent-market-scout\\app\\services\\provider.py"
            )

    app = create_app(
        db_path=tmp_path / "sanitize.db",
        llm=_make_llm(),
        providers={"youth4work": _LeakingProvider()},
    )
    with TestClient(app) as client:
        start = client.post("/api/research", json={"request": "Find Data Analyst jobs in Bangalore, India."})
        rid = start.json()["research_id"]
        done = client.post(f"/api/research/{rid}/approve", json={"action": "approve"})
        assert done.status_code == 200
        joined_errors = " ".join(done.json()["errors"])
        assert "AIzaSySecretTestKey12345" not in joined_errors
        assert "secret999" not in joined_errors
        assert "E:\\Talent Market Scout Agent" not in joined_errors
        assert "[REDACTED]" in joined_errors
        assert "[LOCAL_PATH]" in joined_errors


def test_cors_exposes_content_disposition_on_download(tmp_path: Path) -> None:
    """CORS headers allow React frontend to read Content-Disposition filename on /download."""
    spy = _SpyProvider()
    app = create_app(db_path=tmp_path / "cors.db", llm=_make_llm(), providers={"youth4work": spy})

    with TestClient(app) as client:
        start = client.post("/api/research", json={"request": "Find Data Analyst jobs in Bangalore, India."})
        rid = start.json()["research_id"]
        client.post(f"/api/research/{rid}/approve", json={"action": "approve"})

        dl = client.get(
            f"/api/research/{rid}/download?format=markdown",
            headers={"Origin": "http://localhost:5173"},
        )
        assert dl.status_code == 200
        assert dl.headers.get("access-control-allow-origin") == "http://localhost:5173"
        assert "Content-Disposition" in (dl.headers.get("access-control-expose-headers") or "")


def test_zero_posting_api_lifecycle_returns_valid_report_and_markdown(tmp_path: Path) -> None:
    """Zero-relevant-posting research completes with valid insufficient_evidence MarketBrief JSON & Markdown."""

    class _EmptyProvider(JobsProvider):
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            return []

    app = create_app(
        db_path=tmp_path / "zero_postings.db",
        llm=_make_llm(),
        providers={"youth4work": _EmptyProvider()},
    )
    with TestClient(app) as client:
        start = client.post(
            "/api/research",
            json={"request": "Find Data Analyst jobs in Bangalore, India."},
        )
        assert start.status_code == 200
        rid = start.json()["research_id"]
        assert start.json()["status"] == "awaiting_plan_approval"

        approved = client.post(
            f"/api/research/{rid}/approve",
            json={"action": "approve"},
        )
        assert approved.status_code == 200
        assert approved.json()["status"] == "completed"

        report_resp = client.get(f"/api/research/{rid}/report")
        assert report_resp.status_code == 200
        report_data = report_resp.json()
        assert report_data["job_postings"] == []
        brief = report_data["market_brief"]
        assert brief["outlook_basis"] == "insufficient_evidence"
        assert brief["hiring_outlook"] in ("Favourable", "Competitive", "Hard to fill")
        assert brief["recommendations"]["salary_band"] is None
        assert brief["recommendations"]["top_skills"] == []
        assert brief["run_notes"]["postings_analysed"] == 0

        md_resp = client.get(f"/api/research/{rid}/download?format=markdown")
        assert md_resp.status_code == 200
        assert "text/markdown" in md_resp.headers.get("content-type", "")
        assert "insufficient_evidence" in md_resp.text or "0" in md_resp.text


def test_static_frontend_and_spa_fallback(tmp_path: Path) -> None:
    dist_dir = tmp_path / "dist"
    assets_dir = dist_dir / "assets"
    assets_dir.mkdir(parents=True)
    (dist_dir / "index.html").write_text("<!doctype html><html><body><div id='root'></div></body></html>", encoding="utf-8")
    (assets_dir / "app.js").write_text("console.log('ok');", encoding="utf-8")
    (assets_dir / "style.css").write_text("body { margin: 0; }", encoding="utf-8")

    app = create_app(
        db_path=tmp_path / "spa.db",
        llm=_make_llm(),
        providers={"youth4work": _SpyProvider()},
        frontend_dist=dist_dir,
    )

    with TestClient(app) as client:
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert "<div id='root'></div>" in root_resp.text

        history_resp = client.get("/history")
        assert history_resp.status_code == 200
        assert "<div id='root'></div>" in history_resp.text

        js_resp = client.get("/assets/app.js")
        assert js_resp.status_code == 200
        assert "console.log('ok')" in js_resp.text

        css_resp = client.get("/assets/style.css")
        assert css_resp.status_code == 200
        assert "margin: 0" in css_resp.text

        api_health = client.get("/api/health")
        assert api_health.status_code == 200
        assert api_health.json()["status"] == "ok"

        api_404 = client.get("/api/nonexistent")
        assert api_404.status_code == 404
        assert api_404.json()["detail"] == "Not Found"

        docs_resp = client.get("/docs")
        assert docs_resp.status_code == 200
        assert "Swagger UI" in docs_resp.text

        openapi_resp = client.get("/openapi.json")
        assert openapi_resp.status_code == 200
        assert "/api/health" in openapi_resp.json()["paths"]


