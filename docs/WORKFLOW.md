# Recruiter Workflow — Talent Market Scout Agent

## Step-by-Step Execution Flow

1. **Recruiter Request** (`POST /api/research` -> `intake_node` -> `assess_clarity_node`)
   - Extracts `role`, `location`, `seniority`, `work_mode`, `currency` via `HiringRequest` without inventing missing fields.
   - Evaluates whether `role` and `location` are specific enough via `ClarityAssessment`.

2. **Clarification** (`clarification_node`, if `is_clear=False`)
   - Pauses with `interrupt({"type": "clarification_request", "questions": [...]})` (1–3 targeted questions).
   - Resumes on the same `thread_id` via `POST /api/research/{id}/clarify` (`Command(resume=...)`), preserving `clarification_questions_asked` and `clarification_answers` across rounds (capped at 3 attempts).

3. **Search Plan** (`search_planning_node`)
   - Generates a structured `SearchPlan` with semantic title variants, location variations, target count, and geographically compatible providers.

4. **Human Approval** (`search_plan_approval_node`)
   - Pauses with `interrupt({"type": "search_plan_approval", ...})` before any provider API is called.
   - Supports `approve`, `modify` (re-validates and loops back for re-approval), and `reject` (terminates cleanly with zero provider calls).

5. **Job Search** (`prepare_search_node` -> `search_agent_node` -> `ToolNode` -> `expand_search_node`)
   - `search_agent_node` binds `search_jobs` (`@tool`) and dispatches approved batches to `ToolNode` (and `execute_search_plan()` executes independent provider calls concurrently via `ThreadPoolExecutor`).
   - Conditional edge `route_search_expansion` runs up to 2 additional rounds when `unique_postings < target_posting_count`:
     - Round 1: meaningful role variants in the target location.
     - Round 2: remote-eligible fallback (`Jobicy`, `Himalayas`, `Remotive`, `Arbeitnow`, `YubHub`, or `Youth4work` work-from-home for India).

6. **Normalization** (Provider adapters)
   - Normalizes heterogeneous feeds into `JobPosting`, preserving `source` attribution and keeping missing fields as `None`.

7. **Deduplication** (`deduplicate_postings`)
   - Deduplicates across providers and rounds by normalized URL (tracking params stripped), `(source, id/slug)`, and `(title, company, location)`.

8. **Relevance Filtering** (`is_role_relevant`)
   - Rejects unrelated role families (e.g., HR/payroll/People Systems for Data Analyst; QA/support/sales/DevOps/management for Software Engineer).

9. **Geographic Filtering** (`evaluate_posting_relevance`, `classify_posting_geography`)
   - Excludes foreign-restricted or unverifiable postings and classifies retained jobs into `local_city`, `other_country`, `country_remote`, `worldwide_remote`, or `unknown`.

10. **Market Analysis** (`analyze_market_node`)
    - Computes deterministic demand, compensation cohorts (separating predicted vs employer-disclosed salaries and suppressing bands when `< 5` disclosed), and deduplicated skills in 200-posting batches.

11. **Market Brief** (`generate_market_brief_node`)
    - Generates `MarketBrief` (Gemini narrative validated against analytics, or deterministic fallback / `insufficient_evidence` brief when 0 relevant postings are retained) and renders JSON + Markdown.

12. **Frontend Display & Export** (`frontend/`)
    - Displays `ClarificationForm`, `SearchPlanReview`, `MarketBriefDashboard` (with Recharts visualizations, provider coverage, and source attribution), and JSON/Markdown downloads (`/api/research/{id}/download`).

## Error & Fallback Handling
- **Gemini 429 / 503 / Timeout**: `search_agent_node` falls back to approved `pending_search_calls` for `ToolNode`; `analyze_market_node` falls back to deterministic rule-based skills; `generate_market_brief_node` falls back to `deterministic_fallback`.
- **Provider Errors**: HTTP 429, 5xx, and timeouts are isolated per provider so healthy providers still return results and `provider_execution_status` records `executed`, `remote_fallback_only`, `skipped`, or `failed`.
