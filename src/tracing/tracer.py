"""Interaction tracer — Observer Pattern.

Records every tool call, token count, and timing without coupling to the
agent core.  The tracer is injected into the ``AgentDriver`` and passively
collects data that the evaluation harness later consumes.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class ToolCallRecord:
    """A single tool invocation within an interaction."""

    tool_name: str
    arguments: dict[str, Any]
    result: Any
    iteration: int


@dataclass
class InteractionTrace:
    """Complete trace of one user query → agent response cycle."""

    interaction_id: str
    user_query: str
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_seconds: float = 0.0
    raw_response: str = ""

    @property
    def tools_called(self) -> list[str]:
        """Return an ordered list of tool names invoked."""
        return [tc.tool_name for tc in self.tool_calls]

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain dict for JSON export."""
        return {
            "interaction_id": self.interaction_id,
            "user_query": self.user_query,
            "timestamp": self.timestamp,
            "tool_calls": [
                {
                    "tool_name": tc.tool_name,
                    "arguments": tc.arguments,
                    "result": tc.result,
                    "iteration": tc.iteration,
                }
                for tc in self.tool_calls
            ],
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "latency_seconds": round(self.latency_seconds, 4),
            "raw_response": self.raw_response,
        }


class Tracer:
    """Collects and exports interaction traces.

    Usage
    -----
    >>> tracer = Tracer()
    >>> iid = tracer.start_interaction("Who is the top scorer?")
    >>> tracer.record_tool_call(iid, ToolCallRecord(...))
    >>> tracer.finish_interaction(iid, prompt_tokens=100, ...)
    >>> tracer.export_json("traces.json")
    """

    def __init__(self) -> None:
        self._traces: dict[str, InteractionTrace] = {}

    def start_interaction(self, user_query: str) -> str:
        """Begin tracing a new interaction.  Returns a unique interaction ID."""
        interaction_id = uuid.uuid4().hex[:12]
        self._traces[interaction_id] = InteractionTrace(
            interaction_id=interaction_id,
            user_query=user_query,
        )
        return interaction_id

    def record_tool_call(self, interaction_id: str, record: ToolCallRecord) -> None:
        """Append a tool-call record to the given interaction."""
        trace = self._traces.get(interaction_id)
        if trace is None:
            import logging
            logging.getLogger(__name__).warning("Unknown interaction_id: %s", interaction_id)
            return
        trace.tool_calls.append(record)

    def finish_interaction(
        self,
        interaction_id: str,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        latency_seconds: float,
        raw_response: str,
    ) -> None:
        """Finalise an interaction with aggregate metrics."""
        trace = self._traces.get(interaction_id)
        if trace is None:
            return
        trace.prompt_tokens = prompt_tokens
        trace.completion_tokens = completion_tokens
        trace.total_tokens = prompt_tokens + completion_tokens
        trace.latency_seconds = latency_seconds
        trace.raw_response = raw_response

    def get_trace(self, interaction_id: str) -> InteractionTrace | None:
        """Retrieve a single trace by ID."""
        return self._traces.get(interaction_id)

    def get_all_traces(self) -> list[InteractionTrace]:
        """Return all recorded traces in chronological order."""
        return list(self._traces.values())

    def get_last_trace(self) -> InteractionTrace | None:
        """Return the most recently completed trace."""
        traces = self.get_all_traces()
        return traces[-1] if traces else None

    def clear(self) -> None:
        """Remove all recorded traces."""
        self._traces.clear()

    def export_json(self, path: str | Path) -> None:
        """Write all traces to a JSON file."""
        data = [t.to_dict() for t in self._traces.values()]
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, default=str))
