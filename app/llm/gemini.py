"""Google Gemini LLM configuration isolated from graph nodes."""

from __future__ import annotations

from typing import Optional, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_google_genai import ChatGoogleGenerativeAI

from app.utils.config import ConfigurationError, load_settings


_UNSUPPORTED_MODEL_PREFIXES = (
    "embedding",
    "text-embedding",
    "aqa",
    "imagen",
)


def verify_gemini_capabilities(llm: BaseChatModel, model_name: str) -> None:
    """Verify the configured Gemini model supports structured output and tool calling.

    Raises:
        ConfigurationError: If the model name is known to be incompatible or the
            chat model lacks `with_structured_output` / `bind_tools`.
    """
    normalized = model_name.strip().lower()
    if not normalized or any(normalized.startswith(p) for p in _UNSUPPORTED_MODEL_PREFIXES):
        raise ConfigurationError(
            f"GEMINI_MODEL '{model_name}' does not support chat structured output and tool calling."
        )

    if not callable(getattr(llm, "with_structured_output", None)):
        raise ConfigurationError(
            f"Model '{model_name}' does not support structured output."
        )
    if not callable(getattr(llm, "bind_tools", None)):
        raise ConfigurationError(
            f"Model '{model_name}' does not support function/tool calling."
        )


def get_gemini_llm(
    *,
    model: Optional[str] = None,
    temperature: float = 0.0,
) -> BaseChatModel:
    """Create a deterministic ChatGoogleGenerativeAI instance from environment config.

    Isolated behind BaseChatModel so alternative LLM providers can be swapped in
    without modifying LangGraph node logic.

    Args:
        model: Optional model override. Defaults to GEMINI_MODEL from environment.
        temperature: Sampling temperature. Defaults to 0.0 for deterministic extraction
            and classification.

    Returns:
        Configured BaseChatModel instance backed by Google Gemini.

    Raises:
        ConfigurationError: If GOOGLE_API_KEY is missing or the model is unsupported.
    """
    settings = load_settings(require_api_key=True)
    selected_model = model.strip() if model and model.strip() else settings.gemini_model

    llm = ChatGoogleGenerativeAI(
        model=selected_model,
        google_api_key=settings.google_api_key,
        temperature=temperature,
        max_retries=2,
    )
    verify_gemini_capabilities(llm, selected_model)
    return llm


def bind_gemini_tools(
    tools: Sequence[BaseTool],
    *,
    model: Optional[str] = None,
    temperature: float = 0.0,
) -> Runnable:
    """Return a Gemini chat model with LangChain tools bound."""
    llm = get_gemini_llm(model=model, temperature=temperature)
    return llm.bind_tools(list(tools))
