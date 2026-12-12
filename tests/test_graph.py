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
