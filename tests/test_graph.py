"""Graph execution tests, tool-routing readiness, Gemini config errors, and integration."""

from __future__ import annotations

import os

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

from app.graph.builder import build_graph, create_thread_config
from app.graph.state import create_initial_state
from app.llm.gemini import verify_gemini_capabilities
from app.schemas.hiring_request import ClarityAssessment, HiringRequest
from app.services.jobs_provider import JobPosting, JobSearchQuery, JobsProvider
from app.services.youth4work_provider import Youth4workJobsProvider
from app.tools.jobs_tools import create_search_jobs_tool
from app.utils.config import ConfigurationError, load_settings
from tests.conftest import FakeStructuredChatModel


def test_graph_completes_without_interrupt_for_clear_request(clear_llm) -> None:
    """Scenario A: 'Data Analyst, Bangalore' skips clarification and completes."""
    graph = build_graph(llm=clear_llm, checkpointer=MemorySaver())
    config = create_thread_config()
    initial_state = create_initial_state("Data Analyst, Bangalore")

    result = graph.invoke(initial_state, config=config)

    assert "__interrupt__" not in result
    assert result["original_request"] == "Data Analyst, Bangalore"
    assert result["role"] == "Data Analyst"
    assert result["location"] == "Bangalore"
    assert result["seniority"] is None
    assert result["work_mode"] is None
    assert result["currency"] is None
    assert result["is_clear"] is True
    assert result["clarification_completed"] is False
    assert result["clarifying_questions"] == []
    assert result["errors"] == []


def test_graph_interrupts_for_ambiguous_request(ambiguous_llm) -> None:
    """Scenario B (Phase 1 pause): 'Engineer, Texas' interrupts with 1-3 clarifying questions."""
    graph = build_graph(llm=ambiguous_llm, checkpointer=MemorySaver())
    config = create_thread_config()
    initial_state = create_initial_state("Engineer, Texas")

    result = graph.invoke(initial_state, config=config)

    assert "__interrupt__" in result
    assert len(result["__interrupt__"]) == 1

    payload = result["__interrupt__"][0].value
    assert payload["type"] == "clarification_request"
    assert 1 <= len(payload["questions"]) <= 3
    assert result["role"] == "Engineer"
    assert result["location"] == "Texas"
    assert result["is_clear"] is False
    assert result["clarification_completed"] is False


def test_tool_routing_readiness_with_tool_node_and_provider_abstraction() -> None:
    """Verify ToolNode + tools_condition + JobsProvider abstraction without live API calls."""

    class _StubProvider(JobsProvider):
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            return [
                JobPosting(
                    title=query.role,
                    company="Example Corp",
                    location=query.location,
                    source="stub",
                )
            ]

    tool = create_search_jobs_tool(_StubProvider())
    tool_llm = FakeStructuredChatModel(
        responses={
            HiringRequest: HiringRequest(role="Data Analyst", location="Bangalore"),
            ClarityAssessment: ClarityAssessment(is_clear=True),
        },
        tool_call_responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {"role": "Data Analyst", "location": "Bangalore"},
                        "id": "call_1",
                    }
                ],
            ),
            AIMessage(content="Found 1 matching Data Analyst posting in Bangalore."),
        ],
    )

    graph = build_graph(llm=tool_llm, checkpointer=MemorySaver(), tools=[tool])
    result = graph.invoke(
        create_initial_state("Data Analyst, Bangalore"),
        config=create_thread_config("thread-tools-ready"),
    )

    messages = result["messages"]
    assert isinstance(messages[0], HumanMessage)
    assert isinstance(messages[1], AIMessage) and messages[1].tool_calls
    assert isinstance(messages[2], ToolMessage)
    assert isinstance(messages[-1], AIMessage)
    assert "Found 1 matching" in messages[-1].content


def test_tool_agent_regression_turn_order_enforced_on_second_llm_call() -> None:
    """Regression test: 2nd LLM turn must receive [HumanMessage, AIMessage, ToolMessage]."""

    class _TurnOrderCheckingModel(FakeStructuredChatModel):
        seen_turn_types: list[list[type]] = []

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            self.seen_turn_types.append([type(m) for m in messages])
            if len(self.seen_turn_types) == 2:
                assert messages[0].type == "human"
                assert messages[1].type == "ai"
                assert messages[2].type == "tool"
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    class _StubProvider(JobsProvider):
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            return [JobPosting(title=query.role, location=query.location, source="stub")]

    model = _TurnOrderCheckingModel(
        responses={
            HiringRequest: HiringRequest(role="Python Developer", location="Pune"),
            ClarityAssessment: ClarityAssessment(is_clear=True),
        },
        tool_call_responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {"role": "Python Developer", "location": "Pune"},
                        "id": "call_reg_1",
                    }
                ],
            ),
            AIMessage(content="Completed tool turn cleanly."),
        ],
    )
    graph = build_graph(
        llm=model,
        checkpointer=MemorySaver(),
        tools=[create_search_jobs_tool(_StubProvider())],
    )
    result = graph.invoke(
        create_initial_state("Find Python Developer jobs in Pune."),
        config=create_thread_config("thread-reg-turn-order"),
    )
    assert len(model.seen_turn_types) == 2
    assert model.seen_turn_types[0] == [HumanMessage]
    assert model.seen_turn_types[1] == [HumanMessage, AIMessage, ToolMessage]
    assert result["messages"][-1].content == "Completed tool turn cleanly."


def test_youth4work_provider_exposes_isolated_endpoint_metadata() -> None:
    """Youth4workJobsProvider keeps endpoint and OpenAPI metadata isolated."""
    provider = Youth4workJobsProvider()
    assert provider.OPENAPI_DOCS_URL == "https://mcp.youth4work.com/openapi.json"
    assert provider.SEARCH_ENDPOINT == "/api/v1/public/tools/search_jobs"


def test_missing_api_key_raises_configuration_error(monkeypatch) -> None:
    """Missing GOOGLE_API_KEY should raise a clear ConfigurationError."""
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr("app.utils.config.load_dotenv", lambda: None)

    with pytest.raises(ConfigurationError, match="GOOGLE_API_KEY"):
        load_settings(require_api_key=True)


def test_unsupported_gemini_model_raises_configuration_error(clear_llm) -> None:
    """Unsupported model names (e.g., embedding models) must fail capability verification."""
    with pytest.raises(ConfigurationError, match="does not support"):
        verify_gemini_capabilities(clear_llm, "text-embedding-004")


@pytest.mark.integration
def test_live_gemini_clear_request_integration() -> None:
    """Manual integration test using a real Gemini API key.

    Run with: pytest -m integration
    """
    settings = load_settings(require_api_key=False)
    api_key = settings.google_api_key
    if not api_key or api_key == "your-google-api-key-here":
        pytest.skip("GOOGLE_API_KEY is not configured for live Gemini integration test.")

    graph = build_graph(checkpointer=MemorySaver())
    config = create_thread_config()
    result = graph.invoke(create_initial_state("Data Analyst, Bangalore"), config=config)

    assert result["errors"] == []
    assert result["role"] is not None
    assert result["location"] is not None
    assert result["is_clear"] is True


def test_scout_graph_uses_bind_tools_tool_node_and_conditional_expansion_routing() -> None:
    """Verify build_scout_graph uses bind_tools + ToolNode + conditional expansion (max 2 rounds & early stop)."""
    from langchain_core.messages import ToolMessage
    from app.graph.builder import build_scout_graph
    from app.schemas.analytics import BatchSkillsExtraction, PostingSkillsExtraction
    from app.schemas.market_brief import BriefRecommendations, GeminiBriefDraft, KeyInsight
    from app.schemas.search_plan import SearchPlan
    from tests.conftest import FakeStructuredChatModel

    class _CountingProvider(JobsProvider):
        def __init__(self, *, return_enough: bool) -> None:
            self.return_enough = return_enough
            self.calls: list[tuple[str, str, str | None]] = []

        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            self.calls.append((query.role, query.location, query.work_mode))
            if not self.return_enough:
                return []
            return [
                JobPosting(
                    title="Data Analyst",
                    company=f"Corp {i}",
                    location="Bangalore, India",
                    description="SQL and Python analytics.",
                    skills=["SQL", "Python"],
                    url=f"https://example.com/job/{i}",
                    source="youth4work",
                )
                for i in range(2)
            ]

    def _make_scout_llm(tool_calls_list: list[AIMessage]) -> FakeStructuredChatModel:
        return FakeStructuredChatModel(
            responses={
                HiringRequest: HiringRequest(role="Data Analyst", location="Bangalore, India"),
                ClarityAssessment: ClarityAssessment(is_clear=True),
                SearchPlan: SearchPlan(
                    original_role="Data Analyst",
                    original_location="Bangalore, India",
                    country="India",
                    title_variations=["Data Analyst", "BI Analyst"],
                    location_variations=["Bangalore, India"],
                    target_posting_count=2,
                    selected_providers=["youth4work"],
                    search_queries=["Data Analyst"],
                ),
                BatchSkillsExtraction: BatchSkillsExtraction(
                    postings=[PostingSkillsExtraction(posting_index=0, skills=["SQL", "Python"])]
                ),
                GeminiBriefDraft: GeminiBriefDraft(
                    executive_summary=(
                        "Sample demand for Data Analyst in Bangalore shows 2 postings. "
                        "SQL and Python are requested, while salary disclosure is unavailable."
                    ),
                    key_insights=[
                        KeyInsight(
                            insight="Retrieved 2 unique postings in the sample.",
                            confidence="Low",
                            supporting_posting_count=2,
                            evidence="DemandAnalysis records unique_postings=2.",
                            metric_source="demand",
                            metric_value=2.0,
                        )
                    ],
                    recommendations=BriefRecommendations(
                        suggested_job_title="Data Analyst",
                        salary_band=None,
                        top_skills=["SQL", "Python"],
                    ),
                    hiring_outlook="Competitive",
                    hiring_outlook_reason="Limited sample size of 2 postings.",
                ),
            },
            tool_call_responses=tool_calls_list,
        )

    # Case 1: Model emits tool_calls -> ToolNode executes search_jobs -> target=2 met in Round 0 -> stops immediately (0 expansions)
    early_provider = _CountingProvider(return_enough=True)
    early_llm = _make_scout_llm(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {
                            "role": "Data Analyst",
                            "location": "Bangalore, India",
                            "provider_name": "youth4work",
                            "limit": 20,
                        },
                        "id": "call_scout_1",
                    }
                ],
            )
        ]
    )
    graph_early = build_scout_graph(
        llm=early_llm,
        checkpointer=MemorySaver(),
        providers={"youth4work": early_provider},
        require_plan_approval=False,
    )
    res_early = graph_early.invoke(
        create_initial_state("Data Analyst, Bangalore, India"),
        config=create_thread_config("scout-tool-early-stop"),
    )
    assert res_early["expansion_rounds_used"] == 0
    assert len(early_provider.calls) == 1
    assert any(isinstance(m, ToolMessage) and m.name == "search_jobs" for m in res_early["messages"])
    assert len(res_early["job_postings"]) == 2
    assert res_early["market_brief"] is not None

    # Case 2: 0 postings returned -> conditional expansion routes through Round 1 & Round 2 and stops at max 2 rounds
    empty_provider = _CountingProvider(return_enough=False)
    graph_expand = build_scout_graph(
        llm=_make_scout_llm([]),
        checkpointer=MemorySaver(),
        providers={"youth4work": empty_provider},
        require_plan_approval=False,
    )
    res_expand = graph_expand.invoke(
        create_initial_state("Data Analyst, Bangalore, India"),
        config=create_thread_config("scout-tool-max-2-rounds"),
    )
    assert res_expand["expansion_rounds_used"] == 2
    assert len(empty_provider.calls) == 4  # Round 0 + Round 1 (2 variants) + Round 2 (Remote)
    assert len(set(empty_provider.calls)) == 4  # No duplicate identical queries
    assert any(isinstance(m, ToolMessage) and m.name == "search_jobs" for m in res_expand["messages"])
    assert res_expand["market_brief"]["outlook_basis"] == "insufficient_evidence"


@pytest.mark.integration
def test_live_gemini_scout_graph_tool_invocation_integration() -> None:
    """Verify real Gemini model binds search_jobs, emits tool_calls, and ToolNode executes the mocked provider."""
    from langchain_core.messages import ToolMessage
    from app.graph.builder import build_scout_graph

    settings = load_settings(require_api_key=False)
    api_key = settings.google_api_key
    if not api_key or api_key == "your-google-api-key-here":
        pytest.skip("GOOGLE_API_KEY is not configured for live Gemini integration test.")

    class _MockIndiaProvider(JobsProvider):
        def __init__(self) -> None:
            self.calls: list[JobSearchQuery] = []

        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            self.calls.append(query)
            return [
                JobPosting(
                    title="Data Analyst",
                    company="Bangalore Analytics Pvt Ltd",
                    location="Bangalore, India",
                    description="Analyze datasets using SQL, Python, and Power BI.",
                    skills=["SQL", "Python", "Power BI"],
                    url="https://mock.example.com/jobs/da-blr-1",
                    source="youth4work",
                )
            ]

    mock_provider = _MockIndiaProvider()
    graph = build_scout_graph(
        llm=None,
        checkpointer=MemorySaver(),
        providers={"youth4work": mock_provider},
        require_plan_approval=False,
    )
    result = graph.invoke(
        create_initial_state("Find Data Analyst jobs in Bangalore, India."),
        config=create_thread_config(),
    )

    messages = result.get("messages") or []
    assert any(
        isinstance(m, AIMessage)
        and any(tc.get("name") == "search_jobs" for tc in (m.tool_calls or []))
        for m in messages
    )
    assert any(isinstance(m, ToolMessage) and m.name == "search_jobs" for m in messages)
    assert len(mock_provider.calls) >= 1
    assert len(result.get("job_postings") or []) >= 1
    assert result.get("market_brief") is not None


def _build_failing_tool_llm(exc: Exception):
    """Build a FakeStructuredChatModel whose bind_tools().invoke() raises `exc`."""
    from langchain_core.runnables import RunnableLambda
    from app.schemas.analytics import BatchSkillsExtraction, PostingSkillsExtraction
    from app.schemas.market_brief import BriefRecommendations, GeminiBriefDraft, KeyInsight
    from app.schemas.search_plan import SearchPlan
    from tests.conftest import FakeStructuredChatModel

    class _FailingBindToolsModel(FakeStructuredChatModel):
        def bind_tools(self, tools, **kwargs):
            def _raise(_msgs):
                raise exc

            return RunnableLambda(_raise)

    return _FailingBindToolsModel(
        responses={
            HiringRequest: HiringRequest(role="Data Analyst", location="Bangalore, India"),
            ClarityAssessment: ClarityAssessment(is_clear=True),
            SearchPlan: SearchPlan(
                original_role="Data Analyst",
                original_location="Bangalore, India",
                country="India",
                title_variations=["Data Analyst"],
                location_variations=["Bangalore, India"],
                target_posting_count=1,
                selected_providers=["youth4work"],
                search_queries=["Data Analyst"],
            ),
            BatchSkillsExtraction: BatchSkillsExtraction(
                postings=[PostingSkillsExtraction(posting_index=0, skills=["SQL"])]
            ),
            GeminiBriefDraft: GeminiBriefDraft(
                executive_summary=(
                    "Observed sample demand for Data Analyst in Bangalore shows 1 posting. "
                    "SQL is requested, while salary disclosure is unavailable."
                ),
                key_insights=[
                    KeyInsight(
                        insight="Retrieved 1 unique posting in the sample.",
                        confidence="Low",
                        supporting_posting_count=1,
                        evidence="DemandAnalysis records unique_postings=1.",
                        metric_source="demand",
                        metric_value=1.0,
                    )
                ],
                recommendations=BriefRecommendations(
                    suggested_job_title="Data Analyst",
                    salary_band=None,
                    top_skills=["SQL"],
                ),
                hiring_outlook="Competitive",
                hiring_outlook_reason="Limited sample size of 1 posting.",
            ),
        }
    )


def test_search_agent_fallback_on_429_rate_limit() -> None:
    """TEST 1: Simulated 429 RESOURCE_EXHAUSTED triggers safe fallback, ToolNode execution, and state collection."""
    from langchain_core.messages import ToolMessage
    from app.graph.builder import build_scout_graph

    class _StubIndiaProvider(JobsProvider):
        def __init__(self) -> None:
            self.calls: list[JobSearchQuery] = []

        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            self.calls.append(query)
            return [
                JobPosting(
                    title="Data Analyst",
                    company="Bangalore Corp",
                    location="Bangalore, India",
                    description="SQL analytics.",
                    skills=["SQL"],
                    url="https://example.com/da-1",
                    source="youth4work",
                )
            ]

    provider = _StubIndiaProvider()
    llm = _build_failing_tool_llm(
        RuntimeError("429 RESOURCE_EXHAUSTED: Quota exceeded for free tier requests")
    )
    graph = build_scout_graph(
        llm=llm,
        checkpointer=MemorySaver(),
        providers={"youth4work": provider},
        require_plan_approval=False,
    )
    res = graph.invoke(
        create_initial_state("Data Analyst, Bangalore, India"),
        config=create_thread_config("test-429-fallback"),
    )

    assert len(provider.calls) == 1
    assert any(isinstance(m, ToolMessage) and m.name == "search_jobs" for m in res["messages"])
    assert len(res["job_postings"]) == 1
    assert any("rate_limit_429" in err for err in res["errors"])


def test_search_agent_fallback_on_503_service_unavailable() -> None:
    """TEST 2: Simulated 503 UNAVAILABLE triggers safe fallback and ToolNode execution."""
    from langchain_core.messages import ToolMessage
    from app.graph.builder import build_scout_graph

    class _StubIndiaProvider(JobsProvider):
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            return [
                JobPosting(
                    title="Data Analyst",
                    company="Bangalore Corp",
                    location="Bangalore, India",
                    description="SQL analytics.",
                    skills=["SQL"],
                    url="https://example.com/da-503",
                    source="youth4work",
                )
            ]

    llm = _build_failing_tool_llm(RuntimeError("503 UNAVAILABLE: model overloaded"))
    graph = build_scout_graph(
        llm=llm,
        checkpointer=MemorySaver(),
        providers={"youth4work": _StubIndiaProvider()},
        require_plan_approval=False,
    )
    res = graph.invoke(
        create_initial_state("Data Analyst, Bangalore, India"),
        config=create_thread_config("test-503-fallback"),
    )

    assert any(isinstance(m, ToolMessage) and m.name == "search_jobs" for m in res["messages"])
    assert len(res["job_postings"]) == 1
    assert any("service_unavailable_503" in err for err in res["errors"])


def test_search_agent_fallback_sanitizes_unexpected_exception_without_leaking_secrets() -> None:
    """TEST 3: Unexpected exceptions are sanitized without exposing API keys or local paths."""
    from app.graph.nodes import search_agent_node
    from app.tools.jobs_tools import create_search_jobs_tool

    class _DummyProvider(JobsProvider):
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            return []

    llm = _build_failing_tool_llm(
        ValueError(
            "Unexpected failure with AIzaSySecretToken98765 api_key=topsecret123 "
            "at C:\\Users\\Aditya\\secret\\app.py"
        )
    )
    state = create_initial_state("Data Analyst, Bangalore, India")
    state["pending_search_calls"] = [
        {
            "round": 0,
            "provider": "youth4work",
            "role": "Data Analyst",
            "location": "Bangalore, India",
            "limit": 20,
        }
    ]
    out = search_agent_node(state, llm=llm, tools=[create_search_jobs_tool({"youth4work": _DummyProvider()})])
    joined_errors = " ".join(out["errors"])
    assert "AIzaSySecretToken98765" not in joined_errors
    assert "topsecret123" not in joined_errors
    assert "C:\\Users\\Aditya" not in joined_errors
    assert "[REDACTED]" in joined_errors
    assert "[LOCAL_PATH]" in joined_errors
    ai_msg = out["messages"][-1]
    assert isinstance(ai_msg, AIMessage) and len(ai_msg.tool_calls) == 1


def test_search_agent_no_pending_calls_produces_no_synthetic_tool_calls() -> None:
    """TEST 4: Empty pending_search_calls emits no synthetic search_jobs tool calls."""
    from app.graph.nodes import search_agent_node

    state = create_initial_state("Data Analyst, Bangalore, India")
    state["pending_search_calls"] = []
    out = search_agent_node(state, llm=_build_failing_tool_llm(RuntimeError("should not be called")), tools=[])
    ai_msg = out["messages"][-1]
    assert isinstance(ai_msg, AIMessage)
    assert not getattr(ai_msg, "tool_calls", None)
    assert out["pending_search_calls"] == []


def test_search_agent_normal_gemini_tool_call_unchanged() -> None:
    """TEST 5: Normal LLM tool_calls response is preserved without fallback errors."""
    from app.graph.nodes import search_agent_node
    from app.tools.jobs_tools import create_search_jobs_tool
    from tests.conftest import FakeStructuredChatModel

    class _DummyProvider(JobsProvider):
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            return []

    llm = FakeStructuredChatModel(
        responses={},
        tool_call_responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {
                            "role": "Data Analyst",
                            "location": "Bangalore, India",
                            "provider_name": "youth4work",
                            "limit": 20,
                        },
                        "id": "call_normal_1",
                    }
                ],
            )
        ],
    )
    state = create_initial_state("Data Analyst, Bangalore, India")
    state["pending_search_calls"] = [
        {
            "round": 0,
            "provider": "youth4work",
            "role": "Data Analyst",
            "location": "Bangalore, India",
            "limit": 20,
        }
    ]
    out = search_agent_node(state, llm=llm, tools=[create_search_jobs_tool({"youth4work": _DummyProvider()})])
    assert out["errors"] == []
    assert out["messages"][-1].tool_calls[0]["id"] == "call_normal_1"


def test_search_agent_fallback_does_not_duplicate_executed_search_calls() -> None:
    """TEST 6: Repeated fallback never re-emits calls already present in search_history."""
    from app.graph.nodes import search_agent_node
    from app.tools.jobs_tools import create_search_jobs_tool

    class _DummyProvider(JobsProvider):
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            return []

    llm = _build_failing_tool_llm(RuntimeError("429 RESOURCE_EXHAUSTED"))
    state = create_initial_state("Data Analyst, Bangalore, India")
    state["search_history"] = [
        {
            "round": 0,
            "provider": "youth4work",
            "role": "Data Analyst",
            "location": "Bangalore, India",
            "work_mode": None,
            "results_count": 0,
            "relevant_count": 0,
        }
    ]
    state["pending_search_calls"] = [
        {
            "round": 0,
            "provider": "youth4work",
            "role": "Data Analyst",
            "location": "Bangalore, India",
            "work_mode": None,
            "limit": 20,
        },
        {
            "round": 1,
            "provider": "youth4work",
            "role": "BI Analyst",
            "location": "Bangalore, India",
            "work_mode": None,
            "limit": 20,
        },
    ]
    out = search_agent_node(state, llm=llm, tools=[create_search_jobs_tool({"youth4work": _DummyProvider()})])
    ai_msg = out["messages"][-1]
    assert len(ai_msg.tool_calls) == 1
    assert ai_msg.tool_calls[0]["args"]["role"] == "BI Analyst"
