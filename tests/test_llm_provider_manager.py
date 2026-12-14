"""Mocked unit tests for multi-provider LLM failover (Gemini -> OpenRouter -> OpenAI -> fallback)."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import Field
import pytest

from app.graph.builder import build_scout_graph, create_thread_config
from app.graph.state import create_initial_state
from app.llm.provider_manager import (
    FailoverChatModel,
    LLMProviderChainError,
    LLMProviderManager,
)
from app.schemas.hiring_request import ClarityAssessment, HiringRequest
from app.schemas.search_plan import SearchPlan
from app.services.jobs_provider import JobPosting, JobSearchQuery, JobsProvider
from app.tools.jobs_tools import create_search_jobs_tool
from app.utils.config import Settings
from tests.conftest import FakeStructuredChatModel


class _StubProviderModel(FakeStructuredChatModel):
    """Test double supporting plain invoke, with_structured_output, and bind_tools."""

    fail_exc: Any = None
    text_reply: str = "ok"
    tool_call_name: Any = None
    calls: list[str] = Field(default_factory=list)

    def __init__(
        self,
        *,
        name: str,
        responses: dict[type[Any], Any] | None = None,
        fail_exc: Exception | None = None,
        text_reply: str = "ok",
        tool_call_name: str | None = None,
    ) -> None:
        super().__init__(
            name=name,
            responses=responses or {},
            fail_exc=fail_exc,
            text_reply=text_reply,
            tool_call_name=tool_call_name,
        )

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        self.calls.append("generate")
        if self.fail_exc is not None:
            raise self.fail_exc
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.text_reply))])

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        parent = self

        class _Bound:
            def invoke(self, messages: Any, config: Any = None, **ikwargs: Any) -> Any:
                parent.calls.append(f"structured:{schema.__name__}")
                if parent.fail_exc is not None:
                    raise parent.fail_exc
                return super(_StubProviderModel, parent).with_structured_output(schema).invoke(messages)

        return _Bound()

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        parent = self

        class _BoundTools:
            def invoke(self, messages: Any, config: Any = None, **ikwargs: Any) -> AIMessage:
                parent.calls.append("bind_tools")
                if parent.fail_exc is not None:
                    raise parent.fail_exc
                tool_calls = []
                if parent.tool_call_name:
                    tool_calls.append(
                        {
                            "name": parent.tool_call_name,
                            "args": {"role": "Data Analyst", "location": "Bangalore, India"},
                            "id": "call_test_1",
                            "type": "tool_call",
                        }
                    )
                return AIMessage(content="", tool_calls=tool_calls)

        return _BoundTools()


def test_gemini_succeeds_without_calling_backups() -> None:
    """1. When Gemini succeeds, OpenRouter and OpenAI are not called."""
    gem = _StubProviderModel(name="gemini", text_reply="from-gemini")
    or_m = _StubProviderModel(name="openrouter", text_reply="from-openrouter")
    oa_m = _StubProviderModel(name="openai", text_reply="from-openai")

    mgr = LLMProviderManager(providers_override=[("gemini", gem), ("openrouter", or_m), ("openai", oa_m)])
    out = mgr.get_model().invoke([HumanMessage(content="hello")])

    assert out.content == "from-gemini"
    assert len(gem.calls) == 1
    assert or_m.calls == []
    assert oa_m.calls == []


@pytest.mark.parametrize(
    "exc",
    [
        RuntimeError("429 RESOURCE_EXHAUSTED"),
        RuntimeError("503 Service Unavailable"),
    ],
)
def test_gemini_429_or_503_fails_over_to_openrouter(exc: Exception) -> None:
    """2-4. Gemini 429 or 503 immediately fails over to OpenRouter and succeeds."""
    gem = _StubProviderModel(name="gemini", fail_exc=exc)
    or_m = _StubProviderModel(name="openrouter", text_reply="from-openrouter")
    oa_m = _StubProviderModel(name="openai", text_reply="from-openai")

    mgr = LLMProviderManager(providers_override=[("gemini", gem), ("openrouter", or_m), ("openai", oa_m)])
    out = mgr.get_model().invoke([HumanMessage(content="hello")])

    assert out.content == "from-openrouter"
    assert len(gem.calls) == 1
    assert len(or_m.calls) == 1
    assert oa_m.calls == []


def test_gemini_and_openrouter_fail_uses_openai_once_each() -> None:
    """5 & 14. Gemini and OpenRouter fail -> OpenAI attempted; no infinite retries."""
    gem = _StubProviderModel(name="gemini", fail_exc=RuntimeError("429 RESOURCE_EXHAUSTED"))
    or_m = _StubProviderModel(name="openrouter", fail_exc=RuntimeError("502 Bad Gateway"))
    oa_m = _StubProviderModel(name="openai", text_reply="from-openai")

    mgr = LLMProviderManager(providers_override=[("gemini", gem), ("openrouter", or_m), ("openai", oa_m)])
    out = mgr.get_model().invoke([HumanMessage(content="hello")])

    assert out.content == "from-openai"
    assert len(gem.calls) == 1
    assert len(or_m.calls) == 1
    assert len(oa_m.calls) == 1


def test_missing_keys_skip_optional_providers_without_crashing() -> None:
    """7-9. Missing OpenRouter/OpenAI/Gemini keys skip safely without crashing."""
    settings_gemini_only = Settings(
        google_api_key="AIzaDummyKeyForUnitTestOnly12345",
        gemini_model="gemini-2.5-flash",
        llm_fallback_providers=("openrouter", "openai"),
        openrouter_api_key="",
        openrouter_model="",
        openai_api_key="",
        openai_model="",
    )
    mgr_g = LLMProviderManager(settings=settings_gemini_only)
    assert [name for name, _ in mgr_g.providers] == ["gemini"]
    assert any("openrouter skipped" in r for r in mgr_g.skipped_reasons)
    assert any("openai skipped" in r for r in mgr_g.skipped_reasons)

    settings_none = Settings(google_api_key="", gemini_model="gemini-2.5-flash")
    mgr_none = LLMProviderManager(settings=settings_none)
    assert mgr_none.providers == []
    with pytest.raises(LLMProviderChainError):
        mgr_none.get_model().invoke([HumanMessage(content="hello")])


def test_structured_output_and_bind_tools_failover_and_redact_secrets() -> None:
    """10-12. Structured output & bind_tools work through failover and never leak API keys."""
    secret_exc = RuntimeError(
        "429 RESOURCE_EXHAUSTED key=AIzaSecretLeak999 authorization=Bearer sk-or-v1-secret123 sk-proj-secret456"
    )
    gem = _StubProviderModel(name="gemini", fail_exc=secret_exc)
    or_m = _StubProviderModel(
        name="openrouter",
        responses={HiringRequest: HiringRequest(role="Data Analyst", location="Bangalore, India")},
        tool_call_name="search_jobs",
    )

    failover = LLMProviderManager(providers_override=[("gemini", gem), ("openrouter", or_m)]).get_model()

    structured = failover.with_structured_output(HiringRequest).invoke([HumanMessage(content="Data Analyst, Bangalore")])
    assert structured.role == "Data Analyst"
    assert structured.location == "Bangalore, India"

    class _DummyJobProv(JobsProvider):
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            return []

    tool = create_search_jobs_tool({"youth4work": _DummyJobProv()})
    tool_resp = failover.bind_tools([tool]).invoke([HumanMessage(content="search")])
    assert len(tool_resp.tool_calls) == 1
    assert tool_resp.tool_calls[0]["name"] == "search_jobs"

    # When all providers fail, raised error must redact secrets
    all_fail = FailoverChatModel(providers=[("gemini", gem)])
    with pytest.raises(LLMProviderChainError) as exc_info:
        all_fail.with_structured_output(HiringRequest).invoke([HumanMessage(content="test")])
    err_str = str(exc_info.value)
    assert "AIzaSecretLeak999" not in err_str
    assert "sk-or-v1-secret123" not in err_str
    assert "sk-proj-secret456" not in err_str


def test_all_providers_fail_triggers_deterministic_fallback_and_preserves_hitl() -> None:
    """6 & 13. All providers failing activates deterministic fallback while preserving HITL gates."""
    gem_fail = _StubProviderModel(name="gemini", fail_exc=RuntimeError("429 RESOURCE_EXHAUSTED"))
    or_fail = _StubProviderModel(name="openrouter", fail_exc=RuntimeError("503 Service Unavailable"))
    oa_fail = _StubProviderModel(name="openai", fail_exc=RuntimeError("500 Internal Server Error"))

    failover_all_down = LLMProviderManager(
        providers_override=[("gemini", gem_fail), ("openrouter", or_fail), ("openai", oa_fail)]
    ).get_model()

    class _StubY4W(JobsProvider):
        def search_jobs(self, query: JobSearchQuery) -> list[JobPosting]:
            return [
                JobPosting(
                    title="Data Analyst",
                    company="Bangalore Corp",
                    location="Bangalore, India",
                    skills=["SQL", "Python"],
                    url="https://example.com/1",
                    source="youth4work",
                )
            ]

    graph = build_scout_graph(
        llm=failover_all_down,
        checkpointer=MemorySaver(),
        providers={"youth4work": _StubY4W()},
        require_plan_approval=True,
    )
    cfg = create_thread_config("failover-hitl-all-down")

    # 1. Fails gracefully into clarification interrupt when intake/clarity fail
    paused_clarify = graph.invoke(create_initial_state("Find Data Analyst jobs in Bangalore, India."), config=cfg)
    assert "__interrupt__" in paused_clarify
    assert paused_clarify["__interrupt__"][0].value["type"] == "clarification_request"

    # 2. Resume clarification -> reaches search_plan_approval interrupt via deterministic SearchPlan
    paused_plan = graph.invoke(
        Command(resume={"role": "Data Analyst", "location": "Bangalore, India"}),
        config=cfg,
    )
    assert "__interrupt__" in paused_plan
    assert paused_plan["__interrupt__"][0].value["type"] == "search_plan_approval"

    # 3. Approve plan -> executes ToolNode + deterministic MarketBrief
    completed = graph.invoke(Command(resume={"action": "approve"}), config=cfg)
    assert completed["market_brief"] is not None
    assert completed["market_brief"]["run_notes"]["postings_analysed"] == 1
    assert len(gem_fail.calls) == len(or_fail.calls) == len(oa_fail.calls)


def test_default_failover_chain_is_gemini_then_openrouter_without_openai(
    monkeypatch: Any,
) -> None:
    """Default config uses gemini -> openrouter without requiring or enabling OpenAI."""
    from app.utils.config import load_settings

    # Isolate from local .env so real developer credentials are never loaded.
    monkeypatch.setattr("app.utils.config.load_dotenv", lambda *a, **kw: False)
    for var in (
        "LLM_PRIMARY_PROVIDER",
        "LLM_FALLBACK_PROVIDERS",
        "OPENROUTER_API_KEY",
        "OPENROUTER_MODEL",
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaDummyKeyForUnitTestOnly12345")

    settings = load_settings(require_api_key=False)
    assert settings.llm_primary_provider == "gemini"
    assert settings.llm_fallback_providers == ("openrouter",)

    mgr = LLMProviderManager(settings=settings)
    assert [name for name, _ in mgr.providers] == ["gemini"]
    assert any("openrouter skipped" in r for r in mgr.skipped_reasons)
    assert not any("openai" in r for r in mgr.skipped_reasons)

