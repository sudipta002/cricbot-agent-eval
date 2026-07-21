"""Abstract LLM provider interface — Strategy Pattern.

Any LLM backend (NVIDIA NGC, OpenAI, local models) can be swapped in by
implementing the ``LLMProvider`` abstract class.  The agent core depends
only on this interface, never on a concrete implementation.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TokenUsage:
    """Token accounting for a single LLM call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class ToolCall:
    """A tool invocation requested by the LLM."""

    id: str
    name: str
    arguments: dict[str, Any]

    @classmethod
    def from_openai(cls, raw: Any) -> ToolCall:
        """Parse an OpenAI-compatible tool_call object."""
        args = raw.function.arguments
        if isinstance(args, str):
            args = json.loads(args)
        return cls(id=raw.id, name=raw.function.name, arguments=args)


@dataclass
class LLMResponse:
    """Unified response from any LLM provider."""

    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=TokenUsage)

    @property
    def has_tool_calls(self) -> bool:
        return len(self.tool_calls) > 0


class LLMProvider(ABC):
    """Abstract interface that every LLM backend must implement.

    Methods
    -------
    complete(messages, tools)
        Standard completion that may return tool-call intents.
    complete_structured(messages, schema)
        Completion that enforces a JSON schema on the output.
    """

    @abstractmethod
    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        """Send *messages* to the LLM, optionally with *tools* schemas.

        Returns an ``LLMResponse`` which may contain either textual content,
        tool-call requests, or both.
        """

    @abstractmethod
    def complete_structured(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
    ) -> dict[str, Any]:
        """Request a completion whose output conforms to *schema*.

        The provider should use ``response_format`` or equivalent mechanism
        to enforce JSON schema output.
        """
