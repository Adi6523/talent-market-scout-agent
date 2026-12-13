# 2–3 Minute Demo Script — Talent Market Scout Agent

## 1. Introduction & Problem Statement (0:00 – 0:30)
- **Hook**: Recruiters often start with underspecified requests like *"Find Engineer jobs in Texas"* or niche local searches like *"Data Analyst in Pune"*. Naive pipelines either guess wrong and return irrelevant jobs, or fail when exact searches return zero results.
- **Solution**: Talent Market Scout Agent is a stateful LangGraph + Gemini + FastAPI + React application that clarifies ambiguity before searching, requires human approval of the search plan, calls real job APIs through LangChain `@tool` / `ToolNode` with bounded conditional expansion, and produces an evidence-validated `MarketBrief`.

## 2. Architecture Overview (0:30 – 1:00)
- **Backend**: LangGraph `StateGraph` (`build_scout_graph`) with SQLite `SqliteSaver` checkpointing, `bind_tools()` + `ToolNode`, `route_search_expansion` (max 2 rounds), deterministic Python analytics, and Pydantic-validated `MarketBrief` generation.
- **Data Sources**: Free zero-key sources (`Youth4work`, `Arbeitnow`, `Jobicy`, `YubHub` with `CC BY 4.0` attribution) plus optional `Adzuna` and `Jooble`.
- **Frontend**: React + TypeScript + Tailwind + Recharts workspace (`http://127.0.0.1:5173`).

## 3. Live Walkthrough (1:00 – 2:30)
1. **Recruiter Request**: Open **New Research** (`/research/new`) and submit `"Find Engineer jobs in Texas."`.
2. **HITL Clarification**: Show the graph pausing at `ClarificationForm` (`interrupt()`) with Gemini's targeted questions (engineering discipline & Texas city). Enter `"Software Engineer"` and `"Austin, TX"` and submit — `Command(resume=...)` resumes the **same `thread_id`**.
3. **Search-Plan Approval**: Show `SearchPlanReview` displaying target role, location (`Austin, TX`), country (`US`), selected providers (`yubhub`), keywords, and expansion strategy. Click **Approve**.
4. **Tool Execution & Conditional Expansion**: Behind the scenes, `search_agent` invokes `search_jobs` via `ToolNode`, deduplicates postings, filters irrelevant titles, and runs deterministic demand/compensation/skills analysis.
5. **Market Brief & Exports**: Show `MarketBriefDashboard` with Executive Summary, Demand & Geographic Breakdown (local vs remote separated), Compensation (disclosed vs predicted vs insufficient-data guard), Top Skills, `RunNotes` (including `Data by YubHub (https://yubhub.co)` attribution and skipped provider reasons), and download both **JSON** and **Markdown** reports.

## 4. Closing (2:30 – 2:45)
- Highlight resilience: if Gemini hits a `429`/`503` rate limit, `search_agent_node` falls back to approved `pending_search_calls` and `generate_market_brief` falls back to a labeled deterministic brief; if 0 relevant postings match, the agent returns an honest `insufficient_evidence` report without fabricating salaries or skills.
