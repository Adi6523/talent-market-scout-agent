# Talent Market Scout Agent

An AI-powered, human-in-the-loop talent market research assistant that helps recruiters investigate job-market demand, compensation, required skills, and hiring trends using multiple job data providers.

Built for the **Joveo AI Enablement Engineer Fellowship** technical assessment using **LangGraph**, **LangChain**, **Google Gemini**, **Pydantic v2**, **FastAPI**, and **React + TypeScript**.

- **GitHub Repository**: https://github.com/Adi6523/talent-market-scout-agent
- **Live Render Deployment**: https://talent-market-scout-agent-yktr.onrender.com
- **Architecture Deep Dive**: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **Failure Modes & Reliability**: [docs/FAILURE_MODES.md](docs/FAILURE_MODES.md)
- **Assessment Mapping**: [docs/ASSESSMENT_MAPPING.md](docs/ASSESSMENT_MAPPING.md)
- **Demo Walkthrough**: [docs/DEMO_WALKTHROUGH.md](docs/DEMO_WALKTHROUGH.md)
- **Submission Checklist**: [docs/SUBMISSION_CHECKLIST.md](docs/SUBMISSION_CHECKLIST.md)

---

## 1. Problem Statement

Recruiters and talent acquisition teams evaluating a hiring market face several recurring challenges:

- **Fragmented job-market information**: Active openings are scattered across job boards, remote-first feeds, and company ATS career pages.
- **Difficulty comparing hiring demand**: Raw search hits often contain duplicates, cross-posted listings, and role/geography mismatches.
- **Compensation information scattered across sources**: Many postings omit salary, mix currencies or pay periods, or display algorithmic estimates alongside employer-disclosed ranges.
- **Difficulty identifying commonly requested skills**: Skills appear inconsistently across structured tags and unstructured HTML job descriptions.
- **Time required to manually investigate a role and location**: Synthesizing volume, employers, compensation bands, and skill priorities manually is slow and error-prone.

---

## 2. Proposed Solution

Talent Market Scout Agent orchestrates a stateful, human-in-the-loop **LangGraph `StateGraph`** workflow that turns a natural-language hiring request into a validated **MarketBrief** (JSON + Markdown + interactive recruiter dashboard):

1. **Structured Intake & Clarity Gate**: Extracts `role`, `location`, `seniority`, `work_mode`, and `currency` using Pydantic v2 schemas and pauses via `interrupt()` if the request is underspecified (e.g., `"Engineer, Texas"`).
2. **Human-in-the-Loop Search Plan Approval**: Generates a `SearchPlan` and pauses via a second `interrupt()` so the recruiter can **Approve**, **Modify**, or **Reject** keywords, providers, and constraints before any external job API is called.
3. **Tool-Driven Multi-Provider Search & 2-Round Expansion**: Executes `search_jobs` (`@tool`) via `ToolNode` across configured providers, applies deterministic Python eligibility rules (role, seniority, geography, work mode), deduplicates postings, and runs up to 2 controlled expansion rounds if needed.
4. **Deterministic Analytics + Validated Brief Generation**: Computes demand, segmented compensation, and normalized skill counts deterministically in Python, optionally extracts semantic skills from descriptions with Gemini, and generates an evidence-validated `MarketBrief` with deterministic fallback when Gemini is unavailable.

---

## 3. Key Features

- **Explicit LangGraph `StateGraph`** with typed `AgentState` (`TypedDict`) and `add_messages` reducer.
- **Two Human-in-the-Loop `interrupt()` Gates**: Clarification for ambiguous requests and Search Plan Approval (Approve / Modify / Reject) prior to provider execution, resumed on the same `thread_id` via `Command(resume=...)`.
- **SQLite + `MemorySaver` Checkpointing**: `SqliteSaver` (`data/scout_api.db` / `SCOUT_API_DB_PATH`) persists FastAPI sessions across restarts; `MemorySaver` supports CLI and unit tests.
- **LangChain `@tool` + `bind_tools()` + `ToolNode`**: Exposes `search_jobs` to Gemini with deterministic fallback to approved `pending_search_calls` when Gemini returns `429`/`503`/timeout.
- **12-Provider Registry with Graceful Isolation**: Supports 6 free public/remote APIs, 3 board-scoped ATS career-board feeds, and 3 optional credentialed APIs.
- **Deterministic Eligibility Enforcement**: Strictly filters by role family, seniority (`junior`, `mid`, `senior`, `staff_principal`, `lead_manager`, rejecting `unknown_seniority` on strict seniority requests), geographic/remote eligibility, and work mode (`onsite`, `hybrid`, `remote`).
- **Evidence-Validated Analytics & MarketBrief**: Separates employer-disclosed vs. algorithmically predicted salaries, preserves original currencies without misleading conversions, validates every numeric insight against `MarketAnalytics`, and produces truthful `insufficient_evidence` reports for zero-result searches.
- **Quota-Aware Gemini Wrapper**: `QuotaAwareChatGoogleGenerativeAI` fails fast on `429 RESOURCE_EXHAUSTED` daily quota while retrying recoverable `5xx`/timeout errors once.
- **Single-Service React + FastAPI Deployment**: FastAPI serves the React + TypeScript + Tailwind + Recharts SPA (`frontend/dist`) and REST API from one Render web service.

---

## 4. Technology Stack

| Technology | Purpose | Actual Usage in This Repository |
|---|---|---|
| **Python 3.11+** | Core runtime | Backend graph, services, API (`3.11.11` in `render.yaml`, verified on `3.13.14` locally) |
| **LangGraph** | Stateful agent orchestration & HITL | `StateGraph`, `interrupt()`, `Command(resume=...)`, `ToolNode`, `tools_condition`, `MemorySaver`, `SqliteSaver` |
| **LangChain** | LLM abstractions & tool calling | `@tool`, `BaseChatModel`, `with_structured_output()`, `bind_tools()`, `AIMessage`/`ToolMessage` |
| **Google Gemini** | Semantic extraction, planning & brief drafting | `langchain-google-genai` (`QuotaAwareChatGoogleGenerativeAI`, default `gemini-2.5-flash`) |
| **Pydantic v2** | Schema validation & structured outputs | `HiringRequest`, `ClarityAssessment`, `SearchPlan`, `JobPosting`, `MarketAnalytics`, `MarketBrief`, FastAPI schemas |
| **FastAPI & Uvicorn** | REST API & SPA static serving | `app/api/main.py`, `app/api/routes/health.py`, `app/api/routes/research.py` |
| **SQLite** | Session & checkpoint persistence | `ResearchStore` + `SqliteSaver` in `app/api/dependencies.py` |
| **HTTPX** | Provider HTTP client | All 12 provider adapters with timeouts and `Retry-After` handling |
| **React 19 + TypeScript + Vite** | Recruiter web dashboard | `frontend/src/` SPA with Tailwind CSS, React Router, Lucide icons, and Recharts |
| **Pytest** | Automated verification | `tests/` (172 unit/API tests + 5 integration tests) |

---

## 5. System Architecture

```mermaid
flowchart LR
    U[Recruiter] -->|HTTPS| FE[React + TypeScript SPA]
    FE -->|Same-Origin REST /api/*| API[FastAPI Backend]
    API <-->|Checkpoints & Sessions| DB[(SQLite + SqliteSaver)]
    API --> LG[LangGraph StateGraph]
    LG <-->|Structured Output & Tool Binding| LLM[Gemini 2.5 Flash]
    LG --> TOOLS[LangChain search_jobs ToolNode]
    TOOLS --> REG[12-Provider Registry]
    REG --> P1[Free Public & Remote APIs]
    REG --> P2[ATS Board Feeds]
    REG --> P3[Credentialed APIs]
    TOOLS --> FILT[Eligibility Filter & Deduplication]
    FILT --> AN[Deterministic Analytics Engine]
    AN -->|Pydantic MarketAnalytics| BRIEF[MarketBrief Generator & Validator]
    BRIEF -->|JSON & Markdown| API
    API -->|Dashboard + Downloads| FE
```

---

## 6. LangGraph Workflow

Implemented in `build_scout_graph()` ([app/graph/builder.py](app/graph/builder.py)), [app/graph/nodes.py](app/graph/nodes.py), and [app/graph/routing.py](app/graph/routing.py):

| Node | Responsibility | Input | Output | Next Step |
|---|---|---|---|---|
| `intake` (`intake_node`) | Extract structured hiring fields from `original_request` | `original_request` | `role`, `location`, `seniority`, `work_mode`, `currency` | `assess_clarity` |
| `assess_clarity` (`assess_clarity_node`) | Evaluate if role/location are specific enough | `original_request`, extracted fields | `is_clear`, `ambiguity_reasons`, `clarifying_questions` | `route_clarity` (`clarify` or `plan_search`) |
| `clarify` (`clarification_node`) | Pause via `interrupt()` and apply user answers | `clarifying_questions`, `clarification_attempts` | `clarification_answers`, updated fields, `clarification_attempts` | `assess_clarity` |
| `plan_search` (`search_planning_node`) | Generate structured `SearchPlan` (with sanitized fallback) | `role`, `location`, `seniority`, `work_mode` | `search_plan` | `approve_search_plan` |
| `approve_search_plan` (`search_plan_approval_node`) | Pause via `interrupt()` for Approve / Modify / Reject | `search_plan`, `approval_attempts` | `search_plan_approval_status`, `approved_search_plan` | `route_search_plan_approval` (`execute`, `reapprove`, or `reject` → `END`) |
| `prepare_search` (`prepare_search_node`) | Select geography-aware providers & build Round 0 calls | `approved_search_plan` | `pending_search_calls`, `search_metrics` | `search_agent` |
| `search_agent` (`search_agent_node`) | Invoke `bind_tools([search_jobs])` (or fallback tool calls) | `pending_search_calls` | `AIMessage` with `tool_calls` | `tools_condition` (`tools` or `collect_search_results`) |
| `tools` (`ToolNode`) | Execute `search_jobs` `@tool` against providers | `AIMessage.tool_calls` | `ToolMessage` JSON payloads | `collect_search_results` |
| `collect_search_results` (`collect_search_results_node`) | Filter relevance/seniority/geo/work-mode & deduplicate | `ToolMessage` outputs, `raw_relevant_postings` | `job_postings`, `search_history`, `search_metrics` | `route_search_expansion` (`expand_search` or `analyze`) |
| `expand_search` (`expand_search_node`) | Queue Round 1 role variants or Round 2 remote fallback | `expansion_rounds_used`, `search_history` | `pending_search_calls`, `broadening_disclosures` | `search_agent` |
| `analyze_market` (`analyze_market_node`) | Compute demand, compensation, and skills analytics | `job_postings`, `location`, `currency` | `market_analytics` | `generate_market_brief` |
| `generate_market_brief` (`generate_market_brief_node`) | Draft, validate, and render JSON + Markdown brief | `market_analytics`, `search_metrics` | `market_brief`, `market_brief_json`, `market_brief_markdown` | `END` |

**Conditional Edges & Termination**:
- `route_clarity`: Routes `"clarify"` until `is_clear=True` or `clarification_attempts >= max_clarification_attempts` (`3`).
- `route_search_plan_approval`: Routes `"execute"` on approval, `"reapprove"` on modification/invalid input (capped at `approval_attempts >= 10`), or `"reject"` → `END`.
- `tools_condition`: Routes `search_agent` to `ToolNode` (`"tools"`) or `collect_search_results`.
- `route_search_expansion`: Routes `"expand_search"` up to `max_expansion_rounds=2` while `unique_count < target_posting_count` and `not search_exhausted`, then `"analyze"` → `generate_market_brief` → `END`.

---

## 7. State Management

`AgentState` (`TypedDict`) is defined in [app/graph/state.py](app/graph/state.py):

| State Field | Type | Purpose | Updated By |
|---|---|---|---|
| `original_request` | `str` | Raw hiring request text | `create_initial_state` |
| `role`, `location`, `seniority`, `work_mode`, `currency` | `Optional[str]` | Extracted/clarified hiring parameters | `intake_node`, `clarification_node` |
| `is_clear` | `bool` | Clarity gate decision | `assess_clarity_node` |
| `ambiguity_reasons`, `clarifying_questions` | `list[str]` | Why clarification is needed & 1–3 questions | `assess_clarity_node` |
| `clarification_questions_asked` | `list[str]` | Audit log of all questions asked | `clarification_node` |
| `clarification_answers` | `dict[str, Any]` | Accumulated HITL answers | `clarification_node` |
| `clarification_completed` | `bool` | Whether clarification occurred | `clarification_node` |
| `clarification_attempts`, `max_clarification_attempts` | `int` | Loop-guard counters (default max `3`) | `clarification_node` |
| `search_plan` | `Optional[dict[str, Any]]` | Draft `SearchPlan` JSON | `search_planning_node`, `search_plan_approval_node` |
| `search_plan_approval_status` | `Optional[str]` | `"pending"`, `"approved"`, `"modified"`, `"rejected"`, `"invalid"` | `search_plan_approval_node` |
| `approved_search_plan` | `Optional[dict[str, Any]]` | Approved `SearchPlan` used for execution | `search_plan_approval_node` |
| `approval_feedback`, `approval_attempts` | `Optional[str]`, `int` | Review feedback and loop counter | `search_plan_approval_node` |
| `pending_search_calls` | `list[dict[str, Any]]` | Queued tool-call specs for current round | `prepare_search_node`, `expand_search_node` |
| `raw_relevant_postings`, `job_postings` | `list[dict[str, Any]]` | Pre-dedup relevant & final retained postings | `collect_search_results_node` |
| `search_history`, `expansion_rounds_used`, `search_exhausted` | `list[dict]`, `int`, `bool` | Expansion audit trail and stopping flags | `collect_search_results_node`, `expand_search_node` |
| `duplicate_count`, `broadening_disclosures`, `search_metrics` | `int`, `list[str]`, `Optional[dict]` | Deduplication, disclosures, provider stats | `prepare_search_node`, `collect_search_results_node`, `expand_search_node` |
| `market_analytics` | `Optional[dict[str, Any]]` | Serialized `MarketAnalytics` | `analyze_market_node` |
| `market_brief`, `market_brief_json`, `market_brief_markdown` | `Optional[dict]`, `Optional[str]` | Final validated report and exports | `generate_market_brief_node` |
| `messages` | `Annotated[list[AnyMessage], add_messages]` | LangChain tool-calling conversation history | `search_agent_node`, `ToolNode` |
| `errors` | `list[str]` | Sanitized non-fatal fallback/provider errors | Any node |

**Persistence & Resume**: `create_initial_state()` initializes all fields safely. FastAPI runs each research session under a unique `thread_id` persisted in SQLite (`SqliteSaver`), allowing interrupted graphs to pause indefinitely and resume via `graph.invoke(Command(resume=...), config=create_thread_config(thread_id))`.

---

## 8. Human-in-the-Loop

Two explicit HITL gates prevent wasted API calls and silent misinterpretation:

```mermaid
flowchart TD
    A[assess_clarity] -->|is_clear = false| B[clarify: interrupt]
    B -->|Command resume=answers| A
    A -->|is_clear = true| C[plan_search]
    C --> D[approve_search_plan: interrupt]
    D -->|action: modify| D
    D -->|action: reject| E[END: rejected]
    D -->|action: approve| F[prepare_search -> search_agent -> ToolNode]
```

**Clarification Pause & Resume**:
```python
user_response = interrupt({
    "type": "clarification_request",
    "questions": questions,
    "ambiguity_reasons": state.get("ambiguity_reasons", []),
})
# Resumed via:
graph.invoke(Command(resume={"Which city in Texas?": "Austin, TX"}), config=config)
```

**Search Plan Approval Pause & Resume**:
```python
decision = interrupt({
    "type": "search_plan_approval",
    "plan": review_summary,
    "instructions": "Respond with approve, modify (with updates), or reject.",
})
# Resumed via:
graph.invoke(Command(resume={"action": "approve"}), config=config)
```

---

## 9. LLM and Prompting Strategy

- **Model Isolation ([app/llm/gemini.py](app/llm/gemini.py))**: `get_gemini_llm()` instantiates `QuotaAwareChatGoogleGenerativeAI(ChatGoogleGenerativeAI)` with `temperature=0.0` and `max_retries=1`.
- **Quota-Aware Retries**: `QuotaAwareChatGoogleGenerativeAI._generate()` intercepts `429 RESOURCE_EXHAUSTED` / daily quota errors and fails fast without retrying, while retrying transient `5xx`/timeout errors once (`transient_retries=1`).
- **Structured Output & Tool Binding**: Uses `with_structured_output()` for `HiringRequest`, `ClarityAssessment`, `SearchPlan`, `BatchSkillsExtraction`, and `GeminiBriefDraft`, and `bind_tools([search_jobs])` in `search_agent_node`.
- **Deterministic vs. LLM Division**:
  - **Delegated to LLM**: Natural-language field extraction, clarity judgment, search-plan phrasing, tool-call emission, semantic skill extraction from descriptions, and narrative summary/insight drafting.
  - **Enforced Deterministically in Python**: Role relevance, seniority compatibility, geographic/remote eligibility, work-mode compatibility, deduplication, demand/salary/skill math, `GeminiBriefDraft` numerical validation (`validate_brief_against_analytics`), and full deterministic fallbacks when all LLM providers are unavailable.

---

## Multi-Provider LLM Architecture

To remain resilient against single-provider quota limits (`429 RESOURCE_EXHAUSTED`) or transient outages, [app/llm/provider_manager.py](app/llm/provider_manager.py) (`LLMProviderManager` and `FailoverChatModel`) implements ordered multi-provider failover across every LangGraph node:

1. **Primary Provider (`gemini`)**: `QuotaAwareChatGoogleGenerativeAI` (`GEMINI_MODEL=gemini-2.5-flash`).
2. **Secondary Provider (`openrouter`)**: Default backup provider (`LLM_FALLBACK_PROVIDERS=openrouter`) using `ChatOpenAI` pointed at `OPENROUTER_BASE_URL` (`https://openrouter.ai/api/v1`) when `OPENROUTER_API_KEY` and `OPENROUTER_MODEL` are configured.
3. **Optional Provider (`openai`)**: Supported in code when explicitly enabled and configured with `OPENAI_API_KEY` and `OPENAI_MODEL`, but omitted from the default fallback chain.
4. **Deterministic Python Fallback**: If all configured LLM providers fail (or no backup LLM keys are set), each graph node falls back deterministically without crashing or inventing market metrics.

- **Automatic Failover & Compatibility**: `FailoverChatModel` overrides `_generate()`, `with_structured_output()`, and `bind_tools()` so structured Pydantic outputs and LangChain tool-calling fail over seamlessly across providers. Each provider is attempted at most once per call (after Gemini's fast-fail on 429), unconfigured providers are skipped without live startup probes, and API keys are redacted from all logs and errors.
- **Cost Controls**: No backup providers are called when the primary succeeds, no live model health-check requests run at startup, and optional providers can be omitted completely.

---

## 10. Job Data Providers

The 12 providers registered in `build_configured_providers()` ([app/services/orchestrator.py](app/services/orchestrator.py)):

| Provider | Type | Auth Required | Geographic / Scope Focus | Main Limitations |
|---|---|---|---|---|
| `youth4work` | Free public REST (`POST`) | No | India local & India work-from-home | India-only; skipped for US/non-India searches |
| `arbeitnow` | Free public REST (`GET`) | No | Europe/UK & international remote | Limited US/India local coverage |
| `jobicy` | Free public RSS/JSON (`GET`) | No | Remote-only listings | Reserved for remote searches & Round 2 fallback |
| `yubhub` | Free public JSON feed (`GET`) | No | US, UK, DE, CA, FR, AU, NZ & remote | Requires attribution link (`https://yubhub.co`); lacks India local |
| `himalayas` | Free public REST (`GET`) | No | Remote-only listings | Reserved for remote searches & Round 2 fallback |
| `remotive` | Free public REST (`GET`) | No | Remote-only listings | Reserved for remote searches & Round 2 fallback |
| `greenhouse` | Public ATS board API (`GET`) | No (board slugs) | Employer-board-scoped (`stripe`, `cloudflare` default) | Only covers configured company boards |
| `lever` | Public ATS board API (`GET`) | No (company slugs) | Employer-board-scoped (`palantir` default) | Only covers configured company boards |
| `ashby` | Public ATS board API (`GET`) | No (board names) | Employer-board-scoped (`linear` default) | Only covers configured company boards |
| `adzuna` | Aggregator REST (`GET`) | Yes (`ADZUNA_APP_ID`, `ADZUNA_APP_KEY`) | Country-scoped (India, US, UK, etc.) | Skipped gracefully if credentials unset |
| `jooble` | Aggregator REST (`POST`) | Yes (`JOOBLE_API_KEY`) | Country host (`in.jooble.org` default) | Skipped gracefully if key unset |
| `usajobs` | Government REST (`GET`) | Yes (`USAJOBS_API_KEY`, `USAJOBS_USER_AGENT`) | US federal positions only | Skipped for non-US searches or missing credentials |

---

## 11. Job Processing Pipeline

```mermaid
flowchart LR
    FETCH[Provider Fetch] --> NORM[Normalize to JobPosting]
    NORM --> ROLE[is_role_relevant]
    ROLE --> SEN[is_seniority_compatible]
    SEN --> MODE[is_work_mode_compatible]
    MODE --> GEO[Strict Geographic Eligibility]
    GEO --> DEDUP[Deduplicate by URL, ID, Signature]
    DEDUP --> CAP[Retain up to target_posting_count]
```

- **Eligibility Enforcement (`evaluate_posting_relevance` in [app/services/orchestrator.py](app/services/orchestrator.py))**:
  - **Role**: Rejects unrelated role families (e.g., HR/Payroll/People Systems for Data Analyst; DevOps/QA/Support for Software Engineer).
  - **Seniority**: `classify_posting_seniority()` classifies `junior`, `mid`, `senior`, `staff_principal`, `lead_manager`, or `unknown`. Strict `Junior`, `Mid-level`, and `Senior` searches exclude mismatched levels and `unknown_seniority`.
  - **Work Mode**: Explicit `onsite` rejects `remote`; `hybrid` rejects `remote`-only and `onsite`-only; `remote` rejects `onsite`/`hybrid` and non-remote same-country physical jobs.
  - **Geography**: Country/city targets accept `local_city` (Local City), `other_same_country` (Other City in Same Country, for non-remote targets), `country_remote`, and `worldwide_remote`, while rejecting foreign (`other_country`) and `unknown` geography.
  - **Deduplication ([app/services/deduplication.py](app/services/deduplication.py))**: Removes duplicates by normalized URL (stripping tracking query params), provider job ID, and `(title, company, location)` signature.

---

## 12. Market Analytics

Implemented deterministically in [app/services/analytics.py](app/services/analytics.py):

- **Demand**: Computes `unique_postings`, `top_employers`, `posting_date_distribution`, `geographic_breakdown` (`local_city`, `other_same_country`, `other_country`, `country_remote`, `worldwide_remote`, `unknown`), and `provider_counts`.
- **Compensation**:
  - Strictly separates **employer-disclosed** salaries from **algorithmically predicted** salaries (`salary_is_predicted`).
  - Never treats missing salaries as `0` and never combines different currencies or pay periods.
  - Accepts `requested_currency`; prefers matching-currency cohorts when present and records `currency_mismatch_note` if disclosed salaries use a different currency (e.g., `USD` when `INR` was requested) without fabricating conversions.
  - Suppresses percentiles/salary bands when `< 5` disclosed postings exist (`MIN_DISCLOSED_SALARY_OBSERVATIONS = 5`).
- **Skills**: Merges structured tags, regex-matched description skills, and optional Gemini semantic skill extraction (batched in chunks of `200`), normalized via `SKILL_ALIASES` and counted at most once per posting.
- **Confidence & Insufficient Evidence**: `outlook_basis="insufficient_evidence"` is triggered when `< 10` retained postings exist (`DEFAULT_MIN_OUTLOOK_EVIDENCE_THRESHOLD = 10`) or `0` postings are retained.

---

## 13. Final Market Brief

Schema in [app/schemas/market_brief.py](app/schemas/market_brief.py) (`MarketBrief`), validated and rendered by [app/services/market_brief.py](app/services/market_brief.py):

- `executive_summary` (2–3 sentences enforced by validator)
- `key_insights` (`insight`, `confidence`, `supporting_posting_count`, `evidence`, `metric_source`, `metric_value`)
- `recommendations` (`suggested_job_title`, `salary_band`, `top_skills`)
- `hiring_outlook` (`"Favourable"`, `"Competitive"`, `"Hard to fill"`), `outlook_basis`, `hiring_outlook_reason`
- `run_notes` (original request, clarification Q&A, counts, provider coverage, skipped/fallback/failed statuses, excluded postings, assumptions, limitations)

*Illustrative schema shape (not real research data)*:
```json
{
  "executive_summary": "Sentence one. Sentence two.",
  "key_insights": [
    {
      "insight": "Sample insight.",
      "confidence": "Low",
      "supporting_posting_count": 2,
      "evidence": "Verified metric.",
      "metric_source": "demand",
      "metric_value": 2.0
    }
  ],
  "recommendations": {
    "suggested_job_title": "Data Analyst",
    "salary_band": null,
    "top_skills": ["SQL", "Python"]
  },
  "hiring_outlook": "Competitive",
  "outlook_basis": "insufficient_evidence",
  "hiring_outlook_reason": "Limited sample size.",
  "run_notes": { "postings_analysed": 2 }
}
```
Exports are rendered consistently as JSON (`render_market_brief_json`) and Markdown (`render_market_brief_markdown`).

---

## 14. Frontend

Built with React, TypeScript, Vite, Tailwind CSS, React Router, and Recharts in `frontend/src/`:

- **Sticky Desktop Sidebar + Mobile Drawer**: `Sidebar.tsx` remains stationary while scrolling on desktop (`lg:sticky lg:top-0 lg:h-screen`) and collapses to a slide-over drawer on mobile.
- **Interactive Workflows**: `NewResearchPage` (role, location, seniority, work mode, currency), `ClarificationForm`, `SearchPlanReview` (Approve / Modify / Reject), and `ResearchProgressPanel`.
- **Recruiter-Focused `MarketBriefDashboard.tsx`**:
  1. **Market Overview** (Executive Summary, JSON/Markdown download buttons, Hiring Outlook, reconciled KPIs, Geographic PieChart)
  2. **Job Listings** (`JobListingsSection.tsx` — searchable, filterable by company/location/work mode/provider, paginated, external job links, honest missing-field labels)
  3. **Hiring Employers** (postings, % share, locations, titles, click-to-filter Job Listings)
  4. **Skills Analysis** (Top Requested Skills BarChart + provenance)
  5. **Compensation Analysis** (employer-disclosed stats, small-sample warning, `currency_mismatch_note`, separate predicted cohort)
  6. **Market Insights and Recommendations**
  7. **Methodology, Limitations & Collapsible Advanced Details** (provider execution breakdown & excluded postings collapsed by default)

---

## 15. Backend and API

Implemented in [app/api/main.py](app/api/main.py), [app/api/routes/health.py](app/api/routes/health.py), and [app/api/routes/research.py](app/api/routes/research.py):

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Health check (`status`, `service`, `version`, `checkpointer_backend`) |
| `POST` | `/api/research` | Start a LangGraph research run (`StartResearchRequest` → `ResearchStatusResponse`) |
| `GET` | `/api/research/{research_id}` | Poll current session status, progress, and pending interrupt |
| `POST` | `/api/research/{research_id}/clarify` | Resume clarification interrupt with `ClarifyResearchRequest` |
| `GET` | `/api/research/{research_id}/plan` | Retrieve generated `SearchPlan` (`SearchPlanResponse`) |
| `POST` | `/api/research/{research_id}/approve` | Approve, modify, or reject search plan (`ApprovalRequest`) |
| `GET` | `/api/research/{research_id}/report` | Retrieve `MarketBrief`, `MarketAnalytics`, and retained `job_postings` |
| `GET` | `/api/research/{research_id}/download` | Download JSON or Markdown report (`format=json\|markdown`) |
| `GET` | `/{full_path:path}` | Serve React SPA & `/assets/*` static files (preserving `/docs`, `/openapi.json`, and 404 for unknown `/api/*`) |

---

## 16. Error Handling and Reliability

- **Gemini 429 Quota Exhaustion**: `QuotaAwareChatGoogleGenerativeAI` fails fast without retrying; `search_planning_node` records a sanitized `rate_limit_429` message; `search_agent_node` executes approved `pending_search_calls`; `generate_market_brief()` triggers `build_deterministic_fallback_brief()`.
- **Provider Failures & Timeouts**: Isolated per provider inside `ThreadPoolExecutor` / `ToolNode`; one provider timeout or HTTP error does not abort healthy providers.
- **Zero Results / Insufficient Evidence**: `build_zero_postings_market_brief()` generates a valid `MarketBrief` with `postings_analysed=0`, `outlook_basis="insufficient_evidence"`, and `salary_band=None`.
- **Invalid Structured Output**: `validate_brief_against_analytics()` rejects unverified numeric claims, retries up to 2 times with validation feedback, and falls back deterministically if needed.
- **Secret Redaction**: `_sanitize_llm_error()` and `_sanitize_error_message()` redact API keys (`AIza...`), tokens, and local filesystem paths before returning API errors.

---

## 17. Testing

- **Latest Verified Backend Unit & API Suite** (`pytest -v -m "not integration"`): **`172 passed, 5 deselected`** (exit code `0`).
- **Frontend Verification**: `npx.cmd tsc --noEmit` and `npm.cmd run build` passed prior to the backend-only quota reliability commit `130ca34` (no frontend files were changed in `130ca34`).
- **Integration Suite** (`pytest -v -m integration`): Tests live public providers and live Gemini end-to-end calls separately from mocked unit/API tests. Live Gemini integration tests require available `GOOGLE_API_KEY` quota and fail with `429 RESOURCE_EXHAUSTED` when the free-tier daily quota (`500`/day) is exhausted.

---

## 18. Project Structure

```text
talent-market-scout/
├── app/
│   ├── api/            # FastAPI app, SQLite ResearchStore, routes, OpenAPI schemas
│   ├── graph/          # StateGraph builder, AgentState, nodes, conditional routing
│   ├── llm/            # QuotaAwareChatGoogleGenerativeAI & multi-provider failover (provider_manager.py)
│   ├── schemas/        # Pydantic v2 models (HiringRequest, ClarityAssessment, SearchPlan, MarketAnalytics, MarketBrief)
│   ├── services/       # 12 provider adapters, orchestrator, deduplication, analytics, market_brief
│   ├── tools/          # LangChain @tool wrapper (create_search_jobs_tool)
│   └── utils/          # Environment settings & ConfigurationError
├── docs/               # Architecture, failure modes, assessment mapping, demo script, checklist
├── frontend/           # React + TypeScript + Vite + Tailwind + Recharts SPA
├── live_test_results/  # Recorded 5-scenario live provider outputs
├── samples/            # Official sample runs (clear & ambiguous/clarification)
├── scripts/            # CLI sample and live scenario runners
├── tests/              # 172 unit/API tests + 5 integration tests
├── main.py             # Interactive CLI entrypoint
├── render.yaml         # Render Free single-service Blueprint
├── requirements.txt    # Python dependencies
└── .env.example        # Environment variable template
```

> **Canonical Sample Directories**: `samples/01_data_analyst_bangalore/` and `samples/02_engineer_texas/` are the canonical sample directories prepared for assignment submission. The older `samples/clear_request/` and `samples/ambiguous_request/` directories are retained as original execution artifacts.

---

## 19. Local Setup (Windows PowerShell)

```powershell
git clone https://github.com/Adi6523/talent-market-scout-agent.git
cd talent-market-scout-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env to set GOOGLE_API_KEY (and optional provider keys)
```

**Run Backend API**:
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

**Run Frontend Dev Server (separate terminal)**:
```powershell
cd frontend
npm install
Copy-Item .env.example .env
npm run dev -- --host 127.0.0.1 --port 5173
```

**Run CLI**:
```powershell
.\.venv\Scripts\python.exe main.py
```

---

## 20. Environment Variables

Defined in [.env.example](.env.example) and loaded by [app/utils/config.py](app/utils/config.py):

- **Required for live LLM calls**: `GOOGLE_API_KEY`, `GEMINI_MODEL` (default `gemini-2.5-flash`).
- **Optional Paid/Credentialed Providers**: `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`, `JOOBLE_API_KEY`, `JOOBLE_HOST` (default `in.jooble.org`), `USAJOBS_API_KEY`, `USAJOBS_USER_AGENT`.
- **Optional ATS Board Slugs**: `GREENHOUSE_BOARD_TOKENS`, `LEVER_COMPANIES`, `ASHBY_BOARDS`.
- **Optional Runtime Settings**: `SCOUT_API_DB_PATH` (default `data/scout_api.db` locally, `/tmp/scout_api.db` on Render Free), `CORS_ALLOWED_ORIGINS`, `ENABLED_PROVIDERS`, `JOBS_TIMEOUT_SECONDS`.

---

## 21. Deployment

Configured for **single-service $0/month Render Free deployment** ([render.yaml](render.yaml)):

- **Build Command**: `pip install -r requirements.txt && npm --prefix frontend ci && npm --prefix frontend run build`
- **Start Command**: `uvicorn app.api.main:app --host 0.0.0.0 --port $PORT --workers 1`
- **Health Check**: `/api/health`
- **Static Serving**: FastAPI mounts `frontend/dist/assets` and serves `frontend/dist/index.html` for `/` and SPA routes.
- **Important Render Free Constraints**: Uses single-worker Uvicorn and ephemeral SQLite at `/tmp/scout_api.db` (sessions and checkpoints reset on restarts, sleeps, or redeploys; free instances also experience cold starts after inactivity). Note: if the Render service was created manually rather than via Blueprint, verify the Render Dashboard **Build Command** and `PYTHON_VERSION=3.11.11` match `render.yaml`.

---

## 22. Known Limitations

- **Provider Data Coverage**: Free public APIs return a limited sample rather than total market demand; ATS feeds (`greenhouse`, `lever`, `ashby`) only search configured company boards.
- **Gemini Free-Tier Quota**: Exhausting the 500/day free-tier quota switches intake/planning/skill extraction/brief generation to deterministic fallbacks until quota resets.
- **Incomplete Salary Disclosure**: Many retrieved postings omit structured salary fields; small sample sizes (`<5` disclosed) suppress benchmark bands.
- **Ephemeral SQLite on Render Free**: Research history and LangGraph checkpoints reset on container restarts/redeploys.
- **Single-Process Assumption**: `--workers 1` is required to avoid SQLite write contention.

---

## 23. Future Improvements *(Not Yet Implemented)*

- Managed PostgreSQL database & Postgres-backed LangGraph checkpointer for durable multi-worker persistence.
- Additional country-specific job aggregators and scheduled/cached market snapshots for historical trend tracking.
- Multi-user authentication and workspace isolation.
- Automated LLM evaluation datasets for clarity and brief quality benchmarking.

---

## 24. Demo

See the step-by-step presenter and engineering walkthrough in [docs/DEMO_WALKTHROUGH.md](docs/DEMO_WALKTHROUGH.md).

---

## 25. Repository

- **GitHub**: https://github.com/Adi6523/talent-market-scout-agent
- **Live URL**: https://talent-market-scout-agent-yktr.onrender.com
- *(No `LICENSE` file is currently present in the repository.)*
