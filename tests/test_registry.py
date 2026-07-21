"""Unit tests for the ToolRegistry."""

from __future__ import annotations

import pytest
from typing import Any

from src.tools.base import BaseTool
from src.tools.registry import ToolRegistry


class _DummyTool(BaseTool):
    """Minimal tool for testing."""

    def __init__(self, tool_name: str = "dummy_tool") -> None:
        self._name = tool_name

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return "A dummy tool for testing."

    @property
    def parameters(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}, "required": []}

    def execute(self, **kwargs: Any) -> Any:
        return {"status": "ok", "kwargs": kwargs}


class TestToolRegistry:
    """Test suite for ToolRegistry."""

    def test_add_and_get(self) -> None:
        registry = ToolRegistry()
        tool = _DummyTool()
        registry.add(tool)
        assert registry.get("dummy_tool") is tool

    def test_get_missing_returns_none(self) -> None:
        registry = ToolRegistry()
        assert registry.get("nonexistent") is None

    def test_duplicate_name_raises(self) -> None:
        registry = ToolRegistry()
        registry.add(_DummyTool("alpha"))
        with pytest.raises(ValueError, match="already registered"):
            registry.add(_DummyTool("alpha"))

    def test_execute(self) -> None:
        registry = ToolRegistry()
        registry.add(_DummyTool())
        result = registry.execute("dummy_tool", key="value")
        assert result == {"status": "ok", "kwargs": {"key": "value"}}

    def test_execute_missing_raises(self) -> None:
        registry = ToolRegistry()
        with pytest.raises(KeyError):
            registry.execute("nonexistent")

    def test_list_tools(self) -> None:
        registry = ToolRegistry()
        registry.add(_DummyTool("beta"))
        registry.add(_DummyTool("alpha"))
        assert registry.list_tools() == ["alpha", "beta"]

    def test_openai_schemas(self) -> None:
        registry = ToolRegistry()
        registry.add(_DummyTool())
        schemas = registry.get_openai_schemas()
        assert len(schemas) == 1
        assert schemas[0]["type"] == "function"
        assert schemas[0]["function"]["name"] == "dummy_tool"

    def test_contains(self) -> None:
        registry = ToolRegistry()
        registry.add(_DummyTool())
        assert "dummy_tool" in registry
        assert "other" not in registry

    def test_len(self) -> None:
        registry = ToolRegistry()
        assert len(registry) == 0
        registry.add(_DummyTool())
        assert len(registry) == 1
