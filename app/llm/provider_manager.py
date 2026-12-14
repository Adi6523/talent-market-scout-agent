"""Multi-provider LLM management with automatic failover (Gemini -> OpenRouter -> OpenAI)."""

from __future__ import annotations

import logging
import re
from typing import Any, Optional, Sequence

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from pydantic import ConfigDict, Field

from app.llm.gemini import QuotaAwareChatGoogleGenerativeAI, verify_gemini_capabilities
from app.utils.config import Settings, load_settings

logger = logging.getLogger(__name__)


class LLMProviderChainError(RuntimeError):
    """Raised when all configured LLM providers fail during an invocation."""

    def __init__(self, message: str, *, provider_errors: Optional[list[str]] = None) -> None:
        super().__init__(message)
        self.provider_errors = list(provider_errors or [])


def sanitize_llm_exception(exc: Exception) -> str:
    """Return a concise exception string with API keys, tokens, and local paths redacted."""
    raw = str(exc) or type(exc).__name__
    sanitized = re.sub(r"AIza[0-9A-Za-z_\-]+", "[REDACTED]", raw)
    sanitized = re.sub(r"sk-[A-Za-z0-9_\-]+", "[REDACTED]", sanitized)
    sanitized = re.sub(
        r"(?i)(api[_-]?key|app[_-]?key|key|token|secret|authorization|bearer)\s*[:=]\s*[^\s,;\"'&]+",
        r"\1=[REDACTED]",
        sanitized,
    )
    sanitized = re.sub(r"[A-Za-z]:\\[^\s\"']+", "[LOCAL_PATH]", sanitized)
    sanitized = re.sub(r"/(?:Users|home|var|opt|tmp|etc)/[^\s\"']+", "[LOCAL_PATH]", sanitized)
    if len(sanitized) > 240:
        sanitized = sanitized[:237] + "..."
    return sanitized


def is_auth_or_config_error(exc: Exception) -> bool:
    """Return True if an exception indicates invalid credentials or provider misconfiguration."""
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "401",
            "403",
            "invalid_api_key",
            "invalid api key",
            "api key not valid",
            "authentication",
            "unauthorized",
            "permission_denied",
            "permission denied",
        )
    )


def _build_provider_entry(
    name: str,
    settings: Settings,
    *,
    temperature: float = 0.0,
) -> tuple[Optional[BaseChatModel], Optional[str]]:
    """Construct a single provider BaseChatModel or return a safe skip reason."""
    norm = name.strip().lower()
    if norm == "gemini":
        if not settings.google_api_key:
            return None, "gemini skipped: GOOGLE_API_KEY is not configured."
        llm = QuotaAwareChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.google_api_key,
            temperature=temperature,
            max_retries=1,
        )
        verify_gemini_capabilities(llm, settings.gemini_model)
        return llm, None

    if norm == "openrouter":
        if not settings.openrouter_api_key:
            return None, "openrouter skipped: OPENROUTER_API_KEY is not configured."
        if not settings.openrouter_model:
            return None, "openrouter skipped: OPENROUTER_MODEL is not configured."
        llm = ChatOpenAI(
            model=settings.openrouter_model,
            api_key=settings.openrouter_api_key,
            base_url=settings.openrouter_base_url,
            temperature=temperature,
            timeout=settings.llm_timeout_seconds,
            max_retries=0,
        )
        return llm, None

    if norm == "openai":
        if not settings.openai_api_key:
            return None, "openai skipped: OPENAI_API_KEY is not configured."
        if not settings.openai_model:
            return None, "openai skipped: OPENAI_MODEL is not configured."
        llm = ChatOpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            temperature=temperature,
            timeout=settings.llm_timeout_seconds,
            max_retries=0,
        )
        return llm, None

    return None, f"{norm} skipped: unsupported LLM provider."


class _FailoverRunnable(Runnable[Any, Any]):
    """Runnable wrapper that invokes a provider-specific transform across failover providers."""

    def __init__(
        self,
        providers: Sequence[tuple[str, BaseChatModel]],
        transform_name: str,
        transform_args: tuple[Any, ...],
        transform_kwargs: dict[str, Any],
        skipped_reasons: Optional[list[str]] = None,
    ) -> None:
        self._providers = list(providers)
        self._transform_name = transform_name
        self._transform_args = transform_args
        self._transform_kwargs = dict(transform_kwargs)
        self._skipped_reasons = list(skipped_reasons or [])

    def invoke(
        self,
        input: Any,
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> Any:
        if not self._providers:
            raise LLMProviderChainError(
                "No LLM providers are configured or available.",
                provider_errors=self._skipped_reasons,
            )

        attempt_errors: list[str] = []
        last_exc: Optional[Exception] = None
        for provider_name, provider_model in self._providers:
            try:
                logger.info("Invoking LLM provider '%s' via %s.", provider_name, self._transform_name)
                target_fn = getattr(provider_model, self._transform_name)
                runnable = target_fn(*self._transform_args, **self._transform_kwargs)
                return runnable.invoke(input, config=config, **kwargs)
            except Exception as exc:
                last_exc = exc
                safe_msg = sanitize_llm_exception(exc)
                if is_auth_or_config_error(exc):
                    logger.error(
                        "LLM provider '%s' failed due to invalid credentials/configuration: %s",
                        provider_name,
                        safe_msg,
                    )
                    attempt_errors.append(f"{provider_name} (configuration/auth error): {safe_msg}")
                else:
                    logger.warning(
                        "LLM provider '%s' failed; failing over if another provider is configured: %s",
                        provider_name,
                        safe_msg,
                    )
                    attempt_errors.append(f"{provider_name}: {safe_msg}")

        summary = "; ".join(attempt_errors)
        raise LLMProviderChainError(
            f"All configured LLM providers failed ({summary}).",
            provider_errors=attempt_errors,
        ) from last_exc


class FailoverChatModel(BaseChatModel):
    """LangChain BaseChatModel with ordered multi-provider failover."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    providers: list[tuple[str, BaseChatModel]] = Field(default_factory=list)
    skipped_reasons: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "failover-chat-model"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        if not self.providers:
            raise LLMProviderChainError(
                "No LLM providers are configured or available.",
                provider_errors=self.skipped_reasons,
            )

        attempt_errors: list[str] = []
        last_exc: Optional[Exception] = None
        for provider_name, provider_model in self.providers:
            try:
                logger.info("Invoking LLM provider '%s'.", provider_name)
                return provider_model._generate(
                    messages,
                    stop=stop,
                    run_manager=run_manager,
                    **kwargs,
                )
            except Exception as exc:
                last_exc = exc
                safe_msg = sanitize_llm_exception(exc)
                if is_auth_or_config_error(exc):
                    logger.error(
                        "LLM provider '%s' failed due to invalid credentials/configuration: %s",
                        provider_name,
                        safe_msg,
                    )
                    attempt_errors.append(f"{provider_name} (configuration/auth error): {safe_msg}")
                else:
                    logger.warning(
                        "LLM provider '%s' failed; failing over if another provider is configured: %s",
                        provider_name,
                        safe_msg,
                    )
                    attempt_errors.append(f"{provider_name}: {safe_msg}")

        summary = "; ".join(attempt_errors)
        raise LLMProviderChainError(
            f"All configured LLM providers failed ({summary}).",
            provider_errors=attempt_errors,
        ) from last_exc

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Runnable[Any, Any]:
        """Return a failover-capable structured-output Runnable."""
        return _FailoverRunnable(
            self.providers,
            "with_structured_output",
            (schema,),
            kwargs,
            skipped_reasons=self.skipped_reasons,
        )

    def bind_tools(self, tools: Sequence[BaseTool], **kwargs: Any) -> Runnable[Any, Any]:
        """Return a failover-capable tool-bound Runnable."""
        return _FailoverRunnable(
            self.providers,
            "bind_tools",
            (list(tools),),
            kwargs,
            skipped_reasons=self.skipped_reasons,
        )


class LLMProviderManager:
    """Builds an ordered FailoverChatModel from Settings without live startup probes."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        *,
        temperature: float = 0.0,
        providers_override: Optional[Sequence[tuple[str, BaseChatModel]]] = None,
    ) -> None:
        self.settings = settings or load_settings(require_api_key=False)
        self.temperature = temperature
        self.skipped_reasons: list[str] = []
        if providers_override is not None:
            self.providers = list(providers_override)
        else:
            self.providers = self._build_ordered_providers()

    def _build_ordered_providers(self) -> list[tuple[str, BaseChatModel]]:
        ordered_names = list(
            dict.fromkeys(
                [self.settings.llm_primary_provider, *self.settings.llm_fallback_providers]
            )
        )
        active: list[tuple[str, BaseChatModel]] = []
        for name in ordered_names:
            if not name:
                continue
            model, skip_reason = _build_provider_entry(
                name,
                self.settings,
                temperature=self.temperature,
            )
            if model is not None:
                active.append((name, model))
            elif skip_reason:
                logger.info(skip_reason)
                self.skipped_reasons.append(skip_reason)
        return active

    def get_model(self) -> FailoverChatModel:
        """Return a FailoverChatModel wrapping active providers in priority order."""
        return FailoverChatModel(
            providers=self.providers,
            skipped_reasons=self.skipped_reasons,
        )


def get_llm_with_failover(
    *,
    settings: Optional[Settings] = None,
    temperature: float = 0.0,
) -> FailoverChatModel:
    """Factory returning the configured multi-provider FailoverChatModel."""
    return LLMProviderManager(settings=settings, temperature=temperature).get_model()
