# Talent Market Scout Agent

An AI-powered hiring request intake, clarification, and multi-provider job search agent built with **Python**, **LangGraph**, **LangChain**, **Pydantic v2**, and **Google Gemini**.

---

## Project Overview

Talent Market Scout Agent transforms natural-language hiring requests into structured, validated job searches across live public job boards. When a request is underspecified (such as `"Engineer, Texas"`), the agent pauses execution using LangGraph's human-in-the-loop (`interrupt()` / `Command(resume=...)`) mechanism, collects targeted clarifications while preserving thread state via `MemorySaver`, and only proceeds to search planning and job retrieval once the request is sufficiently clear.

---

## Problem Statement

Hiring managers and recruiters frequently submit brief or ambiguous talent requests (e.g., missing engineering discipline or city-level location). Traditional keyword search pipelines either:
- Silently guess intent and return irrelevant listings, or
- Fail with zero results when exact job-title + city queries are too narrow.

This project solves both problems with an explicit, stateful LangGraph workflow combining structured clarity gating, human-in-the-loop resumption, Gemini-assisted search planning, controlled query expansion, and cross-provider deduplication.

---

## Key Features

- **Typed LangGraph `StateGraph`**: Explicit `AgentState` (`TypedDict`) with `add_messages` reducer and bounded clarification/expansion counters.
- **Structured Intake & Clarity Assessment**: Pydantic v2 models (`HiringRequest`, `ClarityAssessment`) enforce schema validity without inventing missing fields.
- **Human-in-the-Loop (HITL) Clarification**: Pauses via `interrupt()`, resumes via `Command(resume=...)` on the same `thread_id` with `MemorySaver`, and supports multi-turn follow-ups for incomplete answers (capped at `max_clarification_attempts`).
- **Gemini Search Planning**: Generates a structured `SearchPlan` with semantic title variations, location variations, and geography-aware provider selection.
- **Controlled 2-Round Query Expansion**: Broadens title keywords in Round 1 and tries alternative/remote locations in Round 2, recording full search history and broadening disclosures.
- **Multi-Provider Orchestration & Deduplication**: Queries Youth4work and Arbeitnow independently, retains healthy provider results if one fails, and deduplicates by normalized URL (stripping tracking params), provider job ID, and `(title, company, location)`.
- **Resilient HTTP Layer**: Handles timeouts, HTTP `429` (`Retry-After` + exponential backoff), HTTP `5xx`, empty results, and lightweight TTL page caching for Arbeitnow.

---

## Technology Stack

- **Python** 3.11+ (verified on Python 3.13)
- **LangGraph** (`StateGraph`, `MemorySaver`, `interrupt`, `Command`, `ToolNode`, `tools_condition`)
- **LangChain** (`langchain-core`, `@tool`, `BaseChatModel`)
- **Google Gemini** (`langchain-google-genai`, `gemini-2.5-flash`)
- **Pydantic v2**
- **HTTPX**
- **python-dotenv**
- **Pytest**

---

## Architecture Overview

```text
talent-market-scout/
├── app/
│   ├── graph/
│   │   ├── state.py          # TypedDict AgentState & initial state factory
│   │   ├── nodes.py          # intake, assess_clarity, clarify, plan_search, execute_search
│   │   ├── routing.py        # route_clarity conditional edge logic
│   │   └── builder.py        # build_graph() (Phase 1 / tool-ready) & build_scout_graph()
│   ├── llm/
│   │   └── gemini.py         # Isolated ChatGoogleGenerativeAI & capability checks
│   ├── schemas/
│   │   ├── hiring_request.py # HiringRequest & ClarityAssessment Pydantic v2 models
│   │   └── search_plan.py    # SearchPlan Pydantic v2 model
│   ├── services/
│   │   ├── jobs_provider.py  # JobsProvider ABC, JobSearchQuery, JobPosting, HTTP error types
│   │   ├── youth4work_provider.py
│   │   ├── arbeitnow_provider.py
│   │   ├── orchestrator.py   # Provider selection & 2-round query expansion
│   │   └── deduplication.py  # URL normalization & cross-provider deduplication
│   ├── tools/
│   │   └── jobs_tools.py     # create_search_jobs_tool(provider) LangChain @tool wrapper
│   └── utils/
│       └── config.py         # Environment loading & ConfigurationError
├── tests/
│   ├── conftest.py
│   ├── test_clarity.py
│   ├── test_graph.py
│   ├── test_hitl.py
│   ├── test_jobs_providers.py
│   └── test_stabilization.py
├── .env.example
├── .gitignore
├── main.py
└── requirements.txt
```

---

## LangGraph Workflow

```text
START
  │
  ▼
intake
  │
  ▼
assess_clarity ◀──────────────────────┐
  │                                   │
  ├── "clarify" ──▶ clarify (interrupt / Command(resume=...))
  │
  └── "continue"
        ├── Phase 1 (build_graph): END (or agent ◀──▶ ToolNode when tools=[...])
        └── Full Scout (build_scout_graph):
              plan_search
                │
                ▼
              approve_search_plan (interrupt / Command(resume=...))
                ├── "reject" ──▶ END
                └── "execute" ──▶ prepare_search
                                    │
                                    ▼
                                  search_agent (bind_tools) ──▶ ToolNode (search_jobs)
                                    ▲                                │
                                    │                                ▼
                              expand_search ◀── route_search_expansion ── collect_search_results
                                (<= 2 rounds)         │
                                                      └── "analyze" ──▶ analyze_market ──▶ generate_market_brief ──▶ END
```

---

## Supported Job Data Providers

| Provider | Endpoint | Auth | Coverage & Notes |
| :--- | :--- | :--- | :--- |
| **Youth4work** | `POST https://mcp.youth4work.com/api/v1/public/tools/search_jobs` | None | Indian & remote roles; server-side `query`, `city`, `type`, `page`; returns `title`, `company`, `city`, `skills`, `experienceYears`, `posted`, `url` (no `description`; `salary` rarely present). |
| **Arbeitnow** | `GET https://www.arbeitnow.com/api/job-board-api` | None | Europe, UK & international remote tech roles; client-side filtering; includes `description`, `tags`, `remote`, `location`, `created_at`, `url` (TTL cache & `429` backoff). |
| **Jobicy** | `GET https://jobicy.com/api/v2/remote-jobs` | None | Remote-only listings with cursor/tag/geo filtering; used for remote searches and Round 2 remote fallback; includes `description`, `jobLevel`, `salaryMin/Max` where available. |
| **YubHub** | `GET https://api.yubhub.co/search` | None (`CC BY 4.0`) | US, UK, DE, CA, FR, AU, NZ & remote live roles; returns `title`, `company`, `location`, `salary_range`, `work_arrangement`, `experience_level`, `source_url`; requires attribution `Data by YubHub (https://yubhub.co)`. |
| **Himalayas** | `GET https://himalayas.app/jobs/api` | None | Remote-only international roles with cursor pagination, descriptions, categories, and structured salary when provided. |
| **Remotive** | `GET https://remotive.com/api/remote-jobs` | None | Remote-only international roles with descriptions and tags; TTL-cached (600s) to respect polling limits. |
| **Greenhouse / Lever / Ashby** | Public ATS board APIs | None (board-scoped) | Employer career-board APIs scoped to configured `GREENHOUSE_BOARD_TOKENS`, `LEVER_COMPANIES`, and `ASHBY_BOARDS` (not universal job-search APIs). |
| **USAJOBS** *(optional)* | `GET https://data.usajobs.gov/api/search` | `USAJOBS_API_KEY`, `USAJOBS_USER_AGENT` | Official US federal job listings with USD salary ranges; skipped gracefully if unconfigured. |
| **Adzuna** *(optional)* | `GET https://api.adzuna.com/v1/api/jobs/{country}/search/{page}` | `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | India & international local roles; preserves `salary_is_predicted` separately from employer-disclosed salaries; skipped gracefully if unconfigured. |
| **Jooble** *(optional)* | `POST https://{JOOBLE_HOST}/api/{key}` | `JOOBLE_API_KEY` | Regional local roles (e.g., `in.jooble.org`); preserves free-text salary in metadata; skipped gracefully if unconfigured. |

Additional documentation:
- [Architecture](docs/ARCHITECTURE.md)
- [Recruiter Workflow](docs/WORKFLOW.md)
- [Data Sources](docs/DATA_SOURCES.md)
- [Demo Script](docs/DEMO_SCRIPT.md)

---

## Failure-Handling & Evidence Guarantees

- **LLM Fallback**: `search_agent_node` catches Gemini `429` / `503` / timeout errors, records a sanitized diagnostic, and dispatches only the approved `pending_search_calls` through `ToolNode`. `generate_market_brief` retries validation failures and falls back to a deterministic `MarketBrief` (`generation_method: "deterministic_fallback"`) if Gemini is unavailable.
- **Provider Isolation**: Individual provider HTTP `429`, `5xx`, or timeout errors are isolated per provider so healthy providers still contribute postings and `provider_execution_status` reports `executed`, `remote_fallback_only`, `skipped`, or `failed`.
- **Evidence Discipline**: Predicted salaries are never mixed into employer-disclosed statistics, salary bands are suppressed when fewer than 5 disclosed observations exist, and zero-posting searches return a valid `insufficient_evidence` brief without fabricating skills or salaries.

---

## Gemini Integration

All LLM configuration is isolated in `app/llm/gemini.py` using `ChatGoogleGenerativeAI`:
- Credentials and model selection are read from environment variables (`GOOGLE_API_KEY`, `GEMINI_MODEL`).
- `verify_gemini_capabilities()` validates that the configured model supports `with_structured_output()` and `bind_tools()`.
- API keys are never hardcoded or logged.

---

## Installation Instructions

```bash
git clone https://github.com/<your-username>/talent-market-scout-agent.git
cd talent-market-scout-agent
python -m venv .venv
```

Activate the virtual environment:
- **Windows (PowerShell)**: `.\.venv\Scripts\Activate.ps1`
- **macOS / Linux**: `source .venv/bin/activate`

Install dependencies:
```bash
pip install -r requirements.txt
```

---

## Environment Configuration

Copy `.env.example` to `.env` and set your Gemini API key:

```bash
cp .env.example .env
```

```env
GOOGLE_API_KEY=your-google-api-key-here
GEMINI_MODEL=gemini-2.5-flash
```

Optional provider overrides in `.env` (defaults shown):
- `YOUTH4WORK_BASE_URL=https://mcp.youth4work.com`
- `ARBEITNOW_BASE_URL=https://www.arbeitnow.com`
- `JOBS_API_TIMEOUT_SECONDS=15.0`

---

## How to Run the Application

Run the interactive Phase 1 CLI demo:

```bash
python main.py
```

Run both official Phase 9 end-to-end sample scenarios (saves outputs to `samples/clear_request/` and `samples/ambiguous_request/`):

```bash
python scripts/run_samples.py
```

- **Sample A (`samples/clear_request/`)**: `"Find Data Analyst jobs in Bangalore, India."` — passes clarity assessment without interruption, plans search, retrieves & deduplicates live postings, runs market analytics, and generates `market_brief.json`, `market_brief.md`, and `run_metadata.json`.
- **Sample B (`samples/ambiguous_request/`)**: `"Find Engineer jobs in Texas."` — triggers `interrupt()` with Gemini clarifying questions, resumes via `Command(resume=...)` using the same `thread_id`, and saves `clarification_transcript.json`, `market_brief.json`, `market_brief.md`, and `run_metadata.json`.

---

## Human-in-the-Loop (HITL) Workflows

The full research graph (`build_scout_graph()` in `app/graph/builder.py`) uses LangGraph `interrupt()` and `MemorySaver` checkpointing for two human-in-the-loop review gates on the same `thread_id`:

1. **Clarification Workflow (`clarify`)**:
   - Triggered when `assess_clarity` determines the hiring request is ambiguous (e.g., `"Find Engineer jobs in Texas."`).
   - Pauses with `type: "clarification_request"` and 1–3 targeted questions.
   - Resume with `Command(resume={question: answer, ...})` using the same `config = create_thread_config(thread_id)`.

2. **Search-Plan Approval Workflow (`approve_search_plan`)**:
   - Triggered after `plan_search` generates a `SearchPlan` and **before** any job provider APIs are called.
   - Pauses with `type: "search_plan_approval"` and `search_plan_review` containing target role, location, country, seniority, work mode, currency, search keywords, selected providers, search filters, maximum results, and planned expansion strategy.
   - Supported `Command(resume=...)` payloads:
     - **Approve** (continues to `execute_search`):
       ```python
       graph.invoke(Command(resume={"action": "approve", "feedback": "Looks good."}), config=config)
       ```
     - **Modify** (validates against `SearchPlan`, updates the plan, and pauses again for re-approval):
       ```python
       graph.invoke(
           Command(
               resume={
                   "action": "modify",
                   "modifications": {
                       "target_posting_count": 35,
                       "work_mode": "hybrid",
                       "search_queries": ["Data Analyst", "BI Analyst"],
                   },
                   "feedback": "Include BI Analyst and increase target count.",
               }
           ),
           config=config,
       )
       ```
     - **Reject** (terminates the run cleanly without calling any provider):
       ```python
       graph.invoke(Command(resume={"action": "reject", "feedback": "Wrong target market."}), config=config)
       ```
     - **Invalid responses** return a `validation_error` and re-prompt without starting provider calls.

---

## FastAPI Backend & Persistence

The `app/api/` package exposes the LangGraph research workflow over REST for React/web clients while reusing the existing graph nodes, `SearchPlan`, analytics, and `MarketBrief` services:

- **Persistence**: Uses SQLite (`data/scout_api.db`, configurable via `SCOUT_API_DB_PATH`) with WAL mode and `langgraph-checkpoint-sqlite` (`SqliteSaver`) to persist `research_id -> thread_id` mappings, workflow status, and paused interrupts across server restarts.
- **Endpoints**:
  - `GET /api/health` — API health and checkpointer backend.
  - `POST /api/research` — Start a new research run (`awaiting_clarification` or `awaiting_plan_approval`).
  - `GET /api/research/{research_id}` — Poll status, active interrupt, progress, and sanitized errors.
  - `POST /api/research/{research_id}/clarify` — Submit clarification answers on the same `thread_id`.
  - `GET /api/research/{research_id}/plan` — Inspect the generated `SearchPlan` and review summary.
  - `POST /api/research/{research_id}/approve` — `approve`, `modify` (with re-approval loop), or `reject` the search plan.
  - `GET /api/research/{research_id}/report` — Retrieve validated `MarketBrief` JSON and `generation_method` (`gemini` or `deterministic_fallback`).
  - `GET /api/research/{research_id}/download?format=json|markdown` — Download JSON or Markdown report.

### Start the API Locally (Windows PowerShell)

```powershell
cd "e:\Talent Market Scout Agent\talent-market-scout"
.\.venv\Scripts\Activate.ps1
python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000 --reload
```

- **API Base URL**: `http://127.0.0.1:8000`
- **Swagger / OpenAPI Docs**: `http://127.0.0.1:8000/docs`

---

## React Frontend

A React + TypeScript + Vite + Tailwind CSS + Recharts workspace lives in `frontend/`, supporting:
- **Dashboard (`/`)**: Workspace metrics, recent activity, quick-start CTA, and backend health status.
- **New Research (`/research/new`)**: Validated hiring request form connected to `POST /api/research`.
- **Research Details (`/research/:researchId`)**: Truthful workflow progress & safe polling, interactive `ClarificationForm` (`POST /clarify`), interactive `SearchPlanReview` (`approve` / `modify` / `reject` via `POST /approve`), and lazy-loaded `MarketBriefDashboard` with Recharts charts and JSON/Markdown downloads.
- **Research History (`/history`)**: Locally indexed sessions with **Sync with Backend** confirmation (`GET /api/research/{id}`).
- **Settings (`/settings`)**: API base URL, live `/api/health` diagnostics, and Swagger `/docs` link.

### Frontend Installation & Startup (Windows PowerShell)

```powershell
cd "e:\Talent Market Scout Agent\talent-market-scout\frontend"
copy .env.example .env
npm install
npm run dev
```

- **Frontend URL**: `http://127.0.0.1:5173` (ensure the FastAPI backend is running on `http://127.0.0.1:8000`)
- **Environment variable** (`frontend/.env`): `VITE_API_BASE_URL=http://127.0.0.1:8000`

---

## How to Run Tests

Run all deterministic unit & mocked end-to-end tests (no API key required):
```bash
pytest -v -m "not integration"
```

Run the live Gemini integration test (requires `GOOGLE_API_KEY` in `.env`):
```bash
pytest -v -m integration
```

---

## Example User Requests

- **Clear Request**: `"Data Analyst, Bangalore"` or `"Find Software Engineer jobs in Bangalore, India."` — skips clarification and proceeds directly to search-plan approval.
- **Ambiguous Request**: `"Engineer, Texas"` — triggers `interrupt()` with 1–3 targeted clarifying questions, preserves state with `MemorySaver` / `SqliteSaver`, and resumes via `Command(resume=...)` on the same `thread_id`.

---

## 2–3 Minute Demo Walkthrough

1. **Start Backend & Frontend**: Launch `uvicorn app.api.main:app --host 127.0.0.1 --port 8000` and `npm run dev -- --host 127.0.0.1 --port 5173` in `frontend/`.
2. **Submit Ambiguous Request (`/research/new`)**: Enter `"Find Engineer jobs in Texas."` and submit; the UI pauses at `ClarificationForm` with Gemini's targeted questions.
3. **Resume Same Thread**: Answer `"Software Engineer"` and `"Austin, TX"` and submit; the same `thread_id` resumes and pauses at `SearchPlanReview`.
4. **Approve & Execute**: Review providers, keywords, and expansion strategy, then click **Approve**; `ToolNode` executes `search_jobs` with up to 2 conditional expansion rounds, runs deterministic analytics, and renders `MarketBriefDashboard`.
5. **Inspect & Export**: Review Demand, Compensation (with missing/predicted separation), Skills, and `RunNotes`, then download both **JSON** and **Markdown** reports.

---

## Current Development Status

- **Completed**:
  - LangGraph `StateGraph` with `MemorySaver` (CLI/scripts) and SQLite `SqliteSaver` (FastAPI API) checkpointing.
  - Gemini 2.5 Flash structured output, semantic skill extraction, and evidence-validated `MarketBrief` generation (with bounded validation retries and deterministic fallback).
  - Multi-provider job search (`Youth4work`, `Arbeitnow`, `Jobicy`, plus optional `Adzuna` and `Jooble`), 2-round query expansion, geographic classification, and cross-provider deduplication.
  - Dual HITL `interrupt()` gates: Clarification (`clarify`) and Search-Plan Approval (`approve_search_plan`).
  - FastAPI REST API (`app/api/`) and code-split React + TypeScript frontend (`frontend/`).
- **Not Included**: Multi-user authentication and cloud deployment configuration.

---

## Known Limitations

- `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`, and `JOOBLE_API_KEY` are optional; when unconfigured in `.env`, those providers are gracefully skipped.
- Neither Youth4work (in sampled responses) nor Arbeitnow returns structured `salary_min`, `salary_max`, or `currency` fields; missing salary data is reported as unavailable rather than fabricated.
- `POST /api/research/{id}/approve` executes search, analytics, and brief generation synchronously in a FastAPI worker thread, so intermediate sub-node progress is not streamed mid-execution.
- Single-node SQLite persistence (`data/scout_api.db` locally, or `/tmp/scout_api.db` on Render Free) is intended for single-process `uvicorn` (`--workers 1`). On Render Free, filesystem storage is ephemeral, so SQLite research history and LangGraph checkpoints reset after service restarts, sleeps, or redeployments.
