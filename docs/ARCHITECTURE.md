# Architecture — Talent Market Scout Agent

## 1. LangGraph `StateGraph`
The application defines two `StateGraph` builders in [app/graph/builder.py](file:///e:/Talent%20Market%20Scout%20Agent/talent-market-scout/app/graph/builder.py):
- `build_graph()` — Phase 1 clarity + optional `ToolNode` loop.
- `build_scout_graph()` — Production research workflow:

```text
START -> intake -> assess_clarity -> route_clarity
  ├── "clarify"  -> clarify (interrupt) -> assess_clarity
  └── "continue" -> plan_search -> approve_search_plan (interrupt)
        ├── "reject"    -> END
        ├── "reapprove" -> approve_search_plan
        └── "execute"   -> prepare_search -> search_agent -> tools_condition
                              ├── "tools" -> tools (ToolNode) -> collect_search_results
                              └── END     -> collect_search_results
                            collect_search_results -> route_search_expansion
                              ├── "expand_search" -> expand_search -> search_agent
                              └── "analyze"       -> analyze_market -> generate_market_brief -> END
```

## 2. `AgentState`
Defined in [app/graph/state.py](file:///e:/Talent%20Market%20Scout%20Agent/talent-market-scout/app/graph/state.py) as a `TypedDict` with `messages: Annotated[list[AnyMessage], add_messages]`:
- **Request & Clarity**: `original_request`, `role`, `location`, `seniority`, `work_mode`, `currency`, `is_clear`, `ambiguity_reasons`, `clarifying_questions`, `clarification_questions_asked`, `clarification_answers`, `clarification_completed`, `clarification_attempts`, `max_clarification_attempts`.
- **Plan & Approval**: `search_plan`, `search_plan_approval_status`, `approved_search_plan`, `approval_feedback`, `approval_attempts`.
- **Search & Expansion**: `pending_search_calls`, `raw_relevant_postings`, `job_postings`, `search_history`, `expansion_rounds_used`, `search_exhausted`, `duplicate_count`, `broadening_disclosures`, `search_metrics`.
- **Analytics & Brief**: `market_analytics`, `market_brief`, `market_brief_json`, `market_brief_markdown`, `errors`.

## 3. Graph Nodes & Conditional Edges
- **Nodes** ([app/graph/nodes.py](file:///e:/Talent%20Market%20Scout%20Agent/talent-market-scout/app/graph/nodes.py)): `intake_node`, `assess_clarity_node`, `clarification_node`, `search_planning_node`, `search_plan_approval_node`, `prepare_search_node`, `search_agent_node`, `collect_search_results_node`, `expand_search_node`, `analyze_market_node`, `generate_market_brief_node`.
- **Conditional Edges** ([app/graph/routing.py](file:///e:/Talent%20Market%20Scout%20Agent/talent-market-scout/app/graph/routing.py)):
  - `route_clarity`: routes `"clarify"` vs `"continue"` (bounded by `max_clarification_attempts=3`).
  - `route_search_plan_approval`: routes `"execute"`, `"reapprove"`, or `"reject"`.
  - `tools_condition`: routes `search_agent` to `ToolNode` (`"tools"`) or `collect_search_results`.
  - `route_search_expansion`: routes `"expand_search"` (up to 2 rounds when `< target_posting_count`) or `"analyze"`.

## 4. LangChain Tool Integration & `ToolNode`
- [app/tools/jobs_tools.py](file:///e:/Talent%20Market%20Scout%20Agent/talent-market-scout/app/tools/jobs_tools.py) exposes `create_search_jobs_tool()` using `@tool`.
- `search_agent_node` binds `[search_jobs_tool]` via `model.bind_tools(list(tools))` and catches Gemini `429`/`503`/timeout errors, falling back strictly to approved `pending_search_calls` so `ToolNode` always executes provider queries.

## 5. Gemini Integration
- Isolated in [app/llm/gemini.py](file:///e:/Talent%20Market%20Scout%20Agent/talent-market-scout/app/llm/gemini.py) (`ChatGoogleGenerativeAI`, `gemini-2.5-flash`, `temperature=0.0`, `verify_gemini_capabilities()`).
- Used for structured intake (`HiringRequest`), clarity (`ClarityAssessment`), planning (`SearchPlan`), semantic skill extraction (`BatchSkillsExtraction`), tool invocation (`bind_tools`), and narrative brief drafting (`GeminiBriefDraft`).

## 6. Human-in-the-Loop & Checkpointer
- Both `clarify` and `approve_search_plan` pause with LangGraph `interrupt()` and resume on the same `thread_id` via `Command(resume=...)`.
- CLI/scripts use `MemorySaver`; FastAPI (`app/api/dependencies.py`) uses SQLite WAL (`data/scout_api.db`) + `langgraph-checkpoint-sqlite` (`SqliteSaver`).

## 7. Provider Orchestration, Analytics & Final Report
- **Orchestration** ([app/services/orchestrator.py](file:///e:/Talent%20Market%20Scout%20Agent/talent-market-scout/app/services/orchestrator.py)): Geography-aware provider selection across 12 registered providers (6 free aggregated/remote APIs, 3 board-scoped ATS career-board APIs, and 3 optional credentialed APIs), concurrent `ThreadPoolExecutor` batch execution in `execute_search_plan()`, role relevance (`is_role_relevant`), geographic filtering (`evaluate_posting_relevance`), and URL/ID/signature deduplication ([app/services/deduplication.py](file:///e:/Talent%20Market%20Scout%20Agent/talent-market-scout/app/services/deduplication.py)).
- **Analytics** ([app/services/analytics.py](file:///e:/Talent%20Market%20Scout%20Agent/talent-market-scout/app/services/analytics.py)): Deterministic Python demand, segmented compensation (predicted kept separate, `<5` suppresses bands), and deduplicated skill counting in 200-posting batches.
- **Market Brief** ([app/services/market_brief.py](file:///e:/Talent%20Market%20Scout%20Agent/talent-market-scout/app/services/market_brief.py)): Validates every numerical claim against `MarketAnalytics`, retries on validation failure, falls back to deterministic `MarketBrief` on Gemini error, and renders JSON + Markdown.
