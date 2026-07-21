"""Abstract base class for all agent tools.

Every tool must subclass ``BaseTool`` and implement:
- ``name`` / ``description`` — identity used by the LLM to decide which tool to call.
- ``parameters`` — JSON Schema describing accepted arguments.
- ``execute(**kwargs)`` — the deterministic logic that runs when the tool is invoked.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseTool(ABC):
    """Base class for deterministic, read-only agent tools."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Machine-readable tool name (e.g. ``get_top_scorer``)."""

    @property
    @abstractmethod
    def description(self) -> str:
        """Human-readable description shown to the LLM."""

    @property
    @abstractmethod
    def parameters(self) -> dict[str, Any]:
        """JSON Schema for the tool's input parameters."""

    @abstractmethod
    def execute(self, **kwargs: Any) -> Any:
        """Run the tool and return a JSON-serialisable result.

        Implementations must be **read-only** and **deterministic** — no
        side-effects on the database or external state.
        """

    def to_openai_schema(self) -> dict[str, Any]:
        """Convert this tool into an OpenAI-compatible function schema.

        Used by the ``ToolRegistry`` to build the ``tools`` list sent
        alongside messages to the LLM.
        """
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }
