"""Pytest configuration and deterministic fake LLM fixtures for Phase 1 tests."""

from __future__ import annotations

from typing import Any, Callable, Sequence, Type, Union

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import BaseTool
from pydantic import BaseModel

from app.schemas.hiring_request import ClarityAssessment, HiringRequest


def pytest_configure(config: pytest.Config) -> None:
    """Register custom markers."""
    config.addinivalue_line(
        "markers",
        "integration: manual integration test requiring a live GOOGLE_API_KEY.",
    )


ResponseSpec = Union[BaseModel, Callable[[list[BaseMessage]], BaseModel]]


class _StructuredRunnable:
    """Minimal runnable returned by FakeStructuredChatModel.with_structured_output()."""

    def __init__(
        self,
        schema: Type[BaseModel],
        response_map: dict[Type[BaseModel], ResponseSpec],
    ) -> None:
        self._schema = schema
        self._response_map = response_map

    def invoke(self, messages: list[BaseMessage], **kwargs: Any) -> BaseModel:
        if self._schema not in self._response_map:
            raise KeyError(f"No mock response configured for schema {self._schema.__name__}")
        spec = self._response_map[self._schema]
        return spec(messages) if callable(spec) else spec


class FakeStructuredChatModel(BaseChatModel):
    """Deterministic BaseChatModel mock supporting with_structured_output() and bind_tools()."""

    responses: dict[Type[BaseModel], ResponseSpec]
    tool_call_responses: list[AIMessage] = []

    @property
    def _llm_type(self) -> str:
        return "fake-structured-chat-model"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self.tool_call_responses:
            msg = self.tool_call_responses.pop(0)
            return ChatResult(generations=[ChatGeneration(message=msg)])
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])

    def with_structured_output(
        self,
        schema: Type[BaseModel],
        **kwargs: Any,
    ) -> _StructuredRunnable:
        return _StructuredRunnable(schema=schema, response_map=self.responses)

    def bind_tools(
        self,
        tools: Sequence[BaseTool],
        **kwargs: Any,
    ) -> Any:
        return RunnableLambda(lambda msgs: self._generate(msgs).generations[0].message)


@pytest.fixture
def clear_llm() -> FakeStructuredChatModel:
    """Mock LLM returning a clear hiring request ('Data Analyst, Bangalore')."""
    return FakeStructuredChatModel(
        responses={
            HiringRequest: HiringRequest(
                role="Data Analyst",
                location="Bangalore",
                seniority=None,
                work_mode=None,
                currency=None,
            ),
            ClarityAssessment: ClarityAssessment(
                is_clear=True,
                ambiguity_reasons=[],
                clarifying_questions=[],
            ),
        }
    )


def _assess_engineer_texas(messages: list[BaseMessage]) -> ClarityAssessment:
    """Context-aware clarity mock simulating multi-turn clarification."""
    text = "\n".join(str(m.content) for m in messages)
    role_unresolved = "Extracted role: Engineer\n" in text
    location_unresolved = "Extracted location: Texas\n" in text

    reasons: list[str] = []
    questions: list[str] = []
    if role_unresolved:
        reasons.append("The role 'Engineer' is too broad (e.g., Software, Mechanical, Civil).")
        questions.append("What specific engineering discipline or role title are you hiring for?")
    if location_unresolved:
        reasons.append("The location 'Texas' covers a large state without a specific city.")
        questions.append("Which city in Texas (or remote/hybrid setup) is this role based in?")

    if questions:
        return ClarityAssessment(
            is_clear=False,
            ambiguity_reasons=reasons,
            clarifying_questions=questions,
        )

    return ClarityAssessment(
        is_clear=True,
        ambiguity_reasons=[],
        clarifying_questions=[],
    )


@pytest.fixture
def ambiguous_llm() -> FakeStructuredChatModel:
    """Mock LLM returning an ambiguous hiring request ('Engineer, Texas') with multi-turn clarity."""
    return FakeStructuredChatModel(
        responses={
            HiringRequest: HiringRequest(
                role="Engineer",
                location="Texas",
                seniority=None,
                work_mode=None,
                currency=None,
            ),
            ClarityAssessment: _assess_engineer_texas,
        }
    )
