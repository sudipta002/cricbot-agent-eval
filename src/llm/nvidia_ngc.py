"""NVIDIA NGC LLM provider — concrete Strategy implementation.

Uses the OpenAI-compatible SDK pointed at NVIDIA's ``integrate.api.nvidia.com``
endpoint.  Handles tool-calling, structured output, and retry-with-backoff for
rate-limit errors.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from openai import OpenAI, APIError, RateLimitError

from src.config import NGCConfig
from src.llm.base import LLMProvider, LLMResponse, ToolCall, TokenUsage

logger = logging.getLogger(__name__)

_DEFAULT_MAX_RETRIES = 3
_BACKOFF_BASE_SECONDS = 2.0


class NvidiaNGCProvider(LLMProvider):
    """Concrete LLM provider backed by NVIDIA NGC inference APIs.

    Parameters
    ----------
    config : NGCConfig
        Connection and model configuration.
    max_retries : int
        Number of retry attempts on transient errors (rate-limit, server error).
    """

    def __init__(self, config: NGCConfig, *, max_retries: int = _DEFAULT_MAX_RETRIES) -> None:
        config.validate()
        self._config = config
        self._max_retries = max_retries
        self._client = OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
        )

    # ── public interface ────────────────────────────────────────────────

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        """Send messages to NGC and return an ``LLMResponse``."""
        kwargs: dict[str, Any] = {
            "model": self._config.model,
            "messages": messages,
            "temperature": self._config.temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        raw = self._call_with_retry(**kwargs)

        choice = raw.choices[0]
        message = choice.message

        tool_calls: list[ToolCall] = []
        if message.tool_calls:
            tool_calls = [ToolCall.from_openai(tc) for tc in message.tool_calls]

        usage = TokenUsage()
        if raw.usage:
            usage = TokenUsage(
                prompt_tokens=raw.usage.prompt_tokens,
                completion_tokens=raw.usage.completion_tokens,
            )

        return LLMResponse(
            content=message.content,
            tool_calls=tool_calls,
            usage=usage,
        )

    def complete_structured(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
    ) -> dict[str, Any]:
        """Request a JSON-conformant completion from NGC.

        Falls back to prompt-based enforcement if the endpoint does not
        support ``response_format`` with a JSON schema.
        """
        try:
            return self._try_structured_native(messages, schema)
        except (APIError, KeyError, TypeError):
            logger.warning(
                "Structured output not natively supported; "
                "falling back to prompt-based enforcement."
            )
            return self._try_structured_prompt(messages, schema)

    # ── private helpers ─────────────────────────────────────────────────

    def _try_structured_native(
        self, messages: list[dict[str, Any]], schema: dict[str, Any]
    ) -> dict[str, Any]:
        """Attempt native ``response_format`` schema enforcement."""
        raw = self._call_with_retry(
            model=self._config.model,
            messages=messages,
            temperature=self._config.temperature,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "response", "schema": schema},
            },
        )
        return json.loads(raw.choices[0].message.content)

    def _try_structured_prompt(
        self, messages: list[dict[str, Any]], schema: dict[str, Any]
    ) -> dict[str, Any]:
        """Enforce JSON output via few-shot prompt instructions."""
        enforcement_msg = {
            "role": "system",
            "content": (
                "You MUST respond with valid JSON that conforms to this schema:\n"
                f"```json\n{json.dumps(schema, indent=2)}\n```\n"
                "Output ONLY the JSON object, no markdown fences, no extra text."
            ),
        }
        augmented = [enforcement_msg] + list(messages)
        raw = self._call_with_retry(
            model=self._config.model,
            messages=augmented,
            temperature=self._config.temperature,
        )
        import re
        
        content = raw.choices[0].message.content or ""
        content = content.strip()
        
        # Strip markdown fences if model included them despite instructions
        fence_pattern = re.compile(r"^```(?:json|JSON)?\s*(.*?)\s*```$", re.DOTALL)
        if match := fence_pattern.search(content):
            content = match.group(1)
            
        return json.loads(content)

    def _call_with_retry(self, **kwargs: Any) -> Any:
        """Call the OpenAI client with exponential backoff on transient errors."""
        last_exc: Exception | None = None
        for attempt in range(1, self._max_retries + 1):
            try:
                return self._client.chat.completions.create(**kwargs)
            except RateLimitError as exc:
                last_exc = exc
                wait = _BACKOFF_BASE_SECONDS ** attempt
                logger.warning(
                    "Rate-limited (attempt %d/%d). Retrying in %.1fs …",
                    attempt,
                    self._max_retries,
                    wait,
                )
                time.sleep(wait)
            except APIError as exc:
                if exc.status_code and exc.status_code >= 500:
                    last_exc = exc
                    wait = _BACKOFF_BASE_SECONDS ** attempt
                    logger.warning(
                        "Server error %s (attempt %d/%d). Retrying in %.1fs …",
                        exc.status_code,
                        attempt,
                        self._max_retries,
                        wait,
                    )
                    time.sleep(wait)
                else:
                    raise
        raise RuntimeError(
            f"NGC API call failed after {self._max_retries} retries"
        ) from last_exc
