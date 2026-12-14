# Architecture — Talent Market Scout Agent

## A. System Overview

Talent Market Scout Agent is a stateful, human-in-the-loop (HITL) hiring market intelligence system built for the Joveo AI Enablement Engineer Fellowship technical assessment. Rather than chaining opaque LLM calls, the application uses an explicit **LangGraph `StateGraph`** backed by typed state (`AgentState`), two `interrupt()` gates for clarification and search-plan approval, a LangChain `@tool` + `ToolNode` execution loop, deterministic Python eligibility and analytics engines, and a single-service **FastAPI + React** web interface.

The core architectural principle is a strict separation of responsibilities: **`LLMProviderManager` (`Gemini → OpenRouter → Deterministic Fallback`, with OpenAI optional)** handles semantic tasks (natural-language intake, clarity assessment, search-plan phrasing, tool-call emission, description skill extraction, and narrative drafting), while **deterministic Python** enforces all hard recruiter constraints (role relevance, seniority, geography, work mode), salary segmentation, mathematical aggregation, and numerical brief validation.

---

## B. High-Level Architecture Diagram

```mermaid
flowchart LR
    U[Recruiter Browser] -->|HTTPS| FE[React 19 + TypeScript SPA]
    FE -->|Same-Origin REST /api/*| API[FastAPI Backend]
    API <-->|Checkpoints & Runs| SQL[(SQLite + SqliteSaver)]
    API --> GRAPH[LangGraph StateGraph]
    GRAPH <-->|Structured Output & Tool Calling| GEM["LLMProviderManager (Gemini -> OpenRouter -> Deterministic)"]
    GRAPH --> TOOL[search_jobs @tool + ToolNode]
    TOOL --> ORCH[12-Provider Orchestrator]
    ORCH --> FILT[Eligibility Filter & Deduplication]
    FILT --> AN[Deterministic Analytics Engine]
    AN --> BRIEF[MarketBrief Validator & Renderer]
    BRIEF -->|JSON + Markdown| API
```

---

## C. LangGraph Execution Diagram

Implemented in `build_scout_graph()` ([app/graph/builder.py](../app/graph/builder.py)):

```mermaid
flowchart TD
    START((START)) --> INTAKE["intake (intake_node)"]
    INTAKE --> CLARITY["assess_clarity (assess_clarity_node)"]
    CLARITY -->|route_clarity: clarify| CLARIFY["clarify (clarification_node - interrupt)"]
    CLARIFY -->|Command resume| CLARITY
    CLARITY -->|route_clarity: continue| PLAN["plan_search (search_planning_node)"]
    PLAN --> APPROVE["approve_search_plan (search_plan_approval_node - interrupt)"]
    APPROVE -->|route_search_plan_approval: reapprove| APPROVE
    APPROVE -->|route_search_plan_approval: reject| END_NODE((END))
    APPROVE -->|route_search_plan_approval: execute| PREP["prepare_search (prepare_search_node)"]
    PREP --> AGENT["search_agent (search_agent_node)"]
    AGENT -->|tools_condition: tools| TOOLS["tools (ToolNode: search_jobs)"]
    TOOLS --> COLLECT["collect_search_results (collect_search_results_node)"]
    AGENT -->|tools_condition: END| COLLECT
    COLLECT -->|route_search_expansion: expand_search| EXPAND["expand_search (expand_search_node)"]
    EXPAND --> AGENT
    COLLECT -->|route_search_expansion: analyze| ANALYZE["analyze_market (analyze_market_node)"]
    ANALYZE --> BRIEF["generate_market_brief (generate_market_brief_node)"]
    BRIEF --> END_NODE
```

---

## D. `AgentState` Explanation

Defined as a `TypedDict` in [app/graph/state.py](../app/graph/state.py):

| State Field | Type | Responsibility |
|---|---|---|
| `original_request` | `str` | Raw natural-language hiring request |
| `role`, `location`, `seniority`, `work_mode`, `currency` | `Optional[str]` | Extracted and clarified recruiter constraints |
| `is_clear`, `ambiguity_reasons`, `clarifying_questions` | `bool`, `list[str]` | Clarity gate output and 1–3 targeted questions |
| `clarification_questions_asked`, `clarification_answers`, `clarification_completed` | `list[str]`, `dict`, `bool` | HITL clarification audit trail |
| `clarification_attempts`, `max_clarification_attempts` | `int` | Loop protection (default max `3`) |
| `search_plan`, `approved_search_plan` | `Optional[dict]` | Draft and user-approved `SearchPlan` |
| `search_plan_approval_status`, `approval_feedback`, `approval_attempts` | `Optional[str]`, `int` | Approval state machine (`pending`, `approved`, `modified`, `rejected`, `invalid`) |
| `pending_search_calls` | `list[dict]` | Queued provider queries for current round |
| `raw_relevant_postings`, `job_postings` | `list[dict]` | Pre-dedup relevant vs. final retained normalized `JobPosting` dicts |
| `search_history`, `expansion_rounds_used`, `search_exhausted` | `list[dict]`, `int`, `bool` | Round 0/1/2 execution history and stopping flags |
| `duplicate_count`, `broadening_disclosures`, `search_metrics` | `int`, `list[str]`, `Optional[dict]` | Deduplication count, disclosures, and per-provider statistics |
| `market_analytics` | `Optional[dict]` | Serialized `MarketAnalytics` (Demand, Compensation, Skills) |
| `market_brief`, `market_brief_json`, `market_brief_markdown` | `Optional[dict]`, `Optional[str]` | Validated final `MarketBrief` and export strings |
| `messages` | `Annotated[list[AnyMessage], add_messages]` | LangChain message history for `ToolNode` execution |
| `errors` | `list[str]` | Sanitized non-fatal errors and fallback notices |

---

## E. Human-in-the-Loop Design

1. **Clarification Gate (`clarification_node`)**: Prevents silent guessing on underspecified prompts (e.g., `"Engineer, Texas"`). Calls `interrupt({"type": "clarification_request", ...})` and merges answers on resume via `_extract_field_updates()`.
2. **Search Plan Approval Gate (`search_plan_approval_node`)**: Prevents wasted external API calls before the recruiter reviews target role, location, country, seniority, work mode, currency, keywords, providers, and expansion strategy. Supports `approve`, `modify` (re-validates and re-prompts), and `reject` (terminates cleanly at `END`).
3. **Checkpoint & Resume**: FastAPI persists both `ResearchStore` metadata and LangGraph `SqliteSaver` checkpoints in SQLite (`data/scout_api.db` locally; `/tmp/scout_api.db` on Render Free). Resuming with `Command(resume=...)` on the same `thread_id` continues from the exact interrupted node.

---

## F. Tool Architecture

- `create_search_jobs_tool()` ([app/tools/jobs_tools.py](../app/tools/jobs_tools.py)) wraps the configured `JobsProvider` registry behind a LangChain `@tool` (`search_jobs`).
- `search_agent_node` binds `[search_jobs]` via `model.bind_tools(list(tools))`. If Gemini fails (`429`/`503`/timeout), `search_agent_node` emits deterministic `AIMessage(tool_calls=...)` directly from `pending_search_calls` so `ToolNode` executes the approved searches reliably.

---

## G. Data Processing

1. **Normalization**: Each provider adapter maps raw JSON/RSS into the unified Pydantic `JobPosting` schema without inventing missing fields.
2. **Deterministic Eligibility (`evaluate_posting_relevance`)**: Enforces `is_role_relevant()`, `is_seniority_compatible()` (rejecting mismatched levels and `unknown_seniority` on strict `Junior`/`Mid-level`/`Senior` queries), `is_work_mode_compatible()`, and strict country/remote eligibility across six geographic categories (`local_city`, `other_same_country`, `other_country`, `country_remote`, `worldwide_remote`, `unknown`).
3. **Deduplication**: `deduplicate_postings()` deduplicates by normalized URL (stripping tracking parameters), provider job ID, and `(title, company, location)` signature.
4. **Analytics & Validation**: `analyze_market()` processes postings in batches of `200`, separates employer-disclosed vs. predicted salaries, preserves original currencies (`requested_currency` mismatch disclosure without conversion), and `validate_brief_against_analytics()` ensures Gemini cannot invent numeric claims.

---

## H. Failure Handling

- **Gemini Quota (`429 RESOURCE_EXHAUSTED`)**: `QuotaAwareChatGoogleGenerativeAI` disables blind SDK retries (`max_retries=1`) and fails fast on 429 while retrying transient `5xx`/timeouts once; `FailoverChatModel` in `app/llm/provider_manager.py` fails over cleanly to `openrouter` (when configured) and then `intake_node`, `assess_clarity_node`, `search_planning_node`, `search_agent_node`, `analyze_market_node`, and `generate_market_brief()` degrade cleanly to sanitized deterministic Python fallbacks.
- **Provider Isolation**: Failures, HTTP 429s, or timeouts in one provider are caught as `JobsProviderError` and recorded in `provider_coverage` without interrupting healthy providers.
- **Zero Results**: `build_zero_postings_market_brief()` outputs a valid `insufficient_evidence` brief with `postings_analysed=0` and `salary_band=None`.

---

## I. Engineering Trade-offs

- **Why LangGraph**: Explicit state transitions, native `interrupt()`/`Command(resume=...)` persistence, and inspectable conditional routing outperform ad-hoc loops for multi-turn HITL workflows.
- **Why Deterministic Python + LLM**: LLMs excel at ambiguity detection, semantic skill extraction, and summarization, but hard eligibility rules and financial math must be 100% deterministic and auditable.
- **Why Pydantic v2**: Strict schema validation catches malformed LLM drafts and provider payloads at boundaries.
- **Why Multiple Providers**: Public job boards vary dramatically by geography and remote focus; combining 12 adapters improves coverage while isolating per-provider gaps.
- **Why SQLite**: Zero-configuration, zero-cost persistence suitable for single-process deployment and assessment evaluation.
- **Current Deployment Limitation**: On Render Free (`$0/month`), `/tmp/scout_api.db` is ephemeral and single-worker Uvicorn (`--workers 1`) is required.

---

## J. Future Architecture *(Not Yet Implemented)*

- **Durable Persistence**: Migrate `ResearchStore` and LangGraph checkpointing to managed PostgreSQL (`PostgresSaver`) to support horizontal scaling and persistent history across redeploys.
- **Async Background Workers**: Offload multi-provider search execution to a task queue with WebSocket/SSE progress streaming.
- **Authenticated Multi-Tenant Workspaces**: Add recruiter accounts, saved searches, and longitudinal market-trend snapshots.
