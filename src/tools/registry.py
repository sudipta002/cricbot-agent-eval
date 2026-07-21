"""Tool Registry — Registry Pattern.

Tools self-register via the ``@registry.register`` decorator or by calling
``registry.add(tool_instance)``.  The agent driver discovers all tools
through this registry and dispatches calls by name.
"""

from __future__ import annotations

import logging
from typing import Any

from src.tools.base import BaseTool

logger = logging.getLogger(__name__)


class ToolRegistry:
    """Central registry for all available agent tools.

    Usage
    -----
    >>> registry = ToolRegistry()
    >>> registry.add(GetTopScorer(db))
    >>> tool = registry.get("get_top_scorer")
    >>> result = tool.execute(season="2024")
    """

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def add(self, tool: BaseTool) -> None:
        """Register a tool instance.  Raises if the name is already taken."""
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered.")
        self._tools[tool.name] = tool
        logger.debug("Registered tool: %s", tool.name)

    def get(self, name: str) -> BaseTool | None:
        """Look up a tool by name.  Returns ``None`` if not found."""
        return self._tools.get(name)

    def execute(self, name: str, **kwargs: Any) -> Any:
        """Look up and execute a tool by name.

        Raises ``KeyError`` if the tool is not registered.
        """
        tool = self._tools.get(name)
        if tool is None:
            raise KeyError(f"No tool registered with name '{name}'.")
        return tool.execute(**kwargs)

    def list_tools(self) -> list[str]:
        """Return a sorted list of registered tool names."""
        return sorted(self._tools.keys())

    def get_openai_schemas(self) -> list[dict[str, Any]]:
        """Return OpenAI-compatible function schemas for all registered tools.

        This list is passed directly to the LLM so it can decide which tool
        to invoke.
        """
        return [tool.to_openai_schema() for tool in self._tools.values()]

    def get_tool_descriptions(self) -> str:
        """Return a human-readable summary of all tools (for system prompt)."""
        lines: list[str] = []
        for tool in self._tools.values():
            lines.append(f"- **{tool.name}**: {tool.description}")
        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools
