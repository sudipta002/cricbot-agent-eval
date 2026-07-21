"""Structured response parser and enforcer.

The agent is instructed to include a ``json_answer`` block in every
response.  This module extracts that block and validates it, producing
an ``AgentResponse`` that separates conversational prose from the
machine-readable answer for easy grading.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class AgentResponse:
    """Parsed agent output with separated prose and structured answer."""

    conversational_text: str = ""
    structured_answer: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    source_tool: str | None = None
    raw_content: str = ""

    @property
    def has_structured_answer(self) -> bool:
        return bool(self.structured_answer)

    @property
    def answer_value(self) -> Any:
        """Return just the ``answer`` field from the structured block."""
        return self.structured_answer.get("answer")


# Regex to capture ```json_answer ... ``` blocks
_JSON_BLOCK_PATTERN = re.compile(
    r"```json_answer\s*\n(.*?)\n\s*```",
    re.DOTALL,
)

# Fallback: also try standard ```json blocks
_JSON_FALLBACK_PATTERN = re.compile(
    r"```json\s*\n(.*?)\n\s*```",
    re.DOTALL,
)


def parse_agent_response(content: str) -> AgentResponse:
    """Extract the structured JSON block from the LLM's raw output.

    Parameters
    ----------
    content : str
        The full text content returned by the LLM.

    Returns
    -------
    AgentResponse
        Parsed response with prose and structured answer separated.
    """
    if not content:
        return AgentResponse(raw_content="")

    # Try to find the json_answer block
    match = _JSON_BLOCK_PATTERN.search(content)
    if match is None:
        # Fallback to standard json block
        match = _JSON_FALLBACK_PATTERN.search(content)

    if match is None:
        # No structured block found — return raw content as conversational
        return AgentResponse(
            conversational_text=content.strip(),
            raw_content=content,
        )

    json_str = match.group(1).strip()
    # Everything outside the JSON block is conversational text
    conversational = content[: match.start()].strip()
    if trailing := content[match.end():].strip():
        conversational = f"{conversational}\n{trailing}" if conversational else trailing

    try:
        parsed = json.loads(json_str)
    except json.JSONDecodeError:
        # JSON was malformed — treat entire content as conversational
        return AgentResponse(
            conversational_text=content.strip(),
            raw_content=content,
        )

    return AgentResponse(
        conversational_text=conversational,
        structured_answer=parsed,
        confidence=float(parsed.get("confidence", 0.0)),
        source_tool=parsed.get("source_tool"),
        raw_content=content,
    )
