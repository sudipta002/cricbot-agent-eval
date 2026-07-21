"""Unit tests for the AgentResponse parser."""

from __future__ import annotations

import pytest

from src.agent.response import parse_agent_response, AgentResponse


class TestParseAgentResponse:
    """Test suite for the response parser."""

    def test_with_json_answer_block(self) -> None:
        content = (
            "The top scorer is Aarav Sharma with 650 runs.\n\n"
            "```json_answer\n"
            '{"answer": {"name": "Aarav Sharma", "runs": 650}, "confidence": 1.0, "source_tool": "get_top_scorer"}\n'
            "```"
        )
        resp = parse_agent_response(content)
        assert resp.has_structured_answer
        assert resp.structured_answer["answer"]["name"] == "Aarav Sharma"
        assert resp.confidence == 1.0
        assert resp.source_tool == "get_top_scorer"
        assert "Aarav Sharma" in resp.conversational_text

    def test_with_standard_json_block_fallback(self) -> None:
        content = (
            "Here is the result.\n\n"
            "```json\n"
            '{"answer": 42, "confidence": 0.9, "source_tool": null}\n'
            "```"
        )
        resp = parse_agent_response(content)
        assert resp.has_structured_answer
        assert resp.answer_value == 42
        assert resp.confidence == 0.9
        assert resp.source_tool is None

    def test_no_json_block(self) -> None:
        content = "I'm sorry, I don't understand the question."
        resp = parse_agent_response(content)
        assert not resp.has_structured_answer
        assert resp.conversational_text == content

    def test_empty_content(self) -> None:
        resp = parse_agent_response("")
        assert not resp.has_structured_answer
        assert resp.conversational_text == ""

    def test_malformed_json(self) -> None:
        content = "Some text\n\n```json_answer\n{invalid json}\n```"
        resp = parse_agent_response(content)
        assert not resp.has_structured_answer
        assert "Some text" in resp.conversational_text

    def test_answer_value_property(self) -> None:
        content = '```json_answer\n{"answer": [1, 2, 3], "confidence": 0.5}\n```'
        resp = parse_agent_response(content)
        assert resp.answer_value == [1, 2, 3]

    def test_trailing_text_after_block(self) -> None:
        content = (
            "Before.\n\n"
            "```json_answer\n"
            '{"answer": "yes", "confidence": 1.0}\n'
            "```\n\n"
            "After the block."
        )
        resp = parse_agent_response(content)
        assert resp.has_structured_answer
        assert "Before" in resp.conversational_text
        assert "After the block" in resp.conversational_text
