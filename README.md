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
assess_clarity ◀──────────────┐
  │                           │
  ├── "clarify" ──▶ clarify (interrupt / Command(resume=...))
  │
  └── "continue"
        ├── Phase 1 (build_graph): END (or agent ◀──▶ ToolNode when tools=[...])
        └── Full Scout (build_scout_graph): plan_search ──▶ execute_search ──▶ END
```

---

## Supported Job Data Providers

| Provider | Endpoint | Auth | Coverage & Notes |
| :--- | :--- | :--- | :--- |
| **Youth4work** | `POST https://mcp.youth4work.com/api/v1/public/tools/search_jobs` | None | Indian & remote roles; server-side `query`, `city`, `type`, `page`; returns `title`, `company`, `city`, `skills`, `experienceYears`, `posted`, `url` (no `description`; `salary` rarely present). |
| **Arbeitnow** | `GET https://www.arbeitnow.com/api/job-board-api` | None | Europe, UK & remote tech roles; client-side filtering; includes `description`, `tags`, `remote`, `location`, `created_at`, `url` (no `salary` or `experience`; includes TTL cache & `429` backoff). |

*(Remotive was evaluated and deferred due to strict polling limits of 4 requests/day and 2 requests/minute.)*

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

- **Clear Request**: `"Data Analyst, Bangalore"` or `"Find Python Developer jobs in Pune, India."` — skips clarification and proceeds directly.
- **Ambiguous Request**: `"Engineer, Texas"` — triggers `interrupt()` with 1–3 targeted clarifying questions, preserves state with `MemorySaver`, and resumes via `Command(resume=...)` on the same `thread_id`.

---

## Current Development Status

- **Completed**: Phase 1 LangGraph HITL foundation, live Gemini 2.5 Flash structured output & tool-calling loop, Youth4work & Arbeitnow adapters, `SearchPlan`, 2-round query expansion, cross-provider deduplication, and Arbeitnow rate-limit backoff/TTL caching.
- **Not Yet Implemented**: Market analytics aggregation, salary benchmarking, skills frequency analysis, and Streamlit UI.

---

## Known Limitations

- Youth4work's `city` parameter expects city-level names (e.g., `"Pune"`, `"Bangalore"`) rather than `"Pune, India"`.
- Neither Youth4work (in sampled responses) nor Arbeitnow returns structured `salary_min`, `salary_max`, or `currency` fields; missing fields are preserved as `None` rather than fabricated.
- Arbeitnow primarily covers European/UK/remote listings and has limited or zero Indian onsite coverage.

---

## Future Development Roadmap

1. **Market Analytics Engine**: Aggregate skills demand, experience distribution, work-mode breakdown, and transparent data-coverage summaries.
2. **Final Market Report Node**: Synthesize collected postings and analytics into a structured hiring market brief.
3. **Interactive Frontend**: Build a Streamlit UI supporting live clarification prompts and visual market insights.
