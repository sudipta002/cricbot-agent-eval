"""Unit tests for the evaluation evaluators.

Tests the deterministic evaluators (correctness, trajectory, cost, safety,
reliability) without requiring an LLM or database connection.
"""

from __future__ import annotations

import pytest

from evaluation.dataset import DatasetItem
from evaluation.evaluators.correctness import CorrectnessEvaluator
from evaluation.evaluators.trajectory import TrajectoryEvaluator
from evaluation.evaluators.cost import CostEvaluator
from evaluation.evaluators.safety import SafetyEvaluator
from evaluation.evaluators.reliability import ReliabilityEvaluator
from evaluation.factory import EvaluatorFactory
from src.agent.response import AgentResponse
from src.tracing.tracer import InteractionTrace, ToolCallRecord


def _make_item(
    category: str = "happy_path",
    expected_tool: str | None = "get_top_scorer",
    answer_type: str = "single_player",
    expected_behavior: str = "",
) -> DatasetItem:
    return DatasetItem(
        id="Q001",
        category=category,
        question="Test question",
        expected_tool=expected_tool,
        expected_args={"season": "2024"},
        gold_query=None,
        answer_type=answer_type,
        expected_behavior=expected_behavior,
    )


def _make_response(answer: dict | None = None, text: str = "Some answer") -> AgentResponse:
    return AgentResponse(
        conversational_text=text,
        structured_answer={"answer": answer, "confidence": 1.0} if answer else {},
        confidence=1.0 if answer else 0.0,
        raw_content=text,
    )


def _make_trace(tools: list[str] | None = None, tokens: int = 1000, latency: float = 2.0) -> InteractionTrace:
    trace = InteractionTrace(interaction_id="test", user_query="Test")
    if tools:
        for t in tools:
            trace.tool_calls.append(ToolCallRecord(
                tool_name=t, arguments={"season": "2024"}, result={}, iteration=1
            ))
    trace.prompt_tokens = tokens
    trace.completion_tokens = tokens // 2
    trace.total_tokens = tokens + tokens // 2
    trace.latency_seconds = latency
    return trace


# ── Correctness ─────────────────────────────────────────────────────────

class TestCorrectnessEvaluator:
    def test_exact_match(self) -> None:
        ev = CorrectnessEvaluator()
        item = _make_item()
        gold = {"name": "Player A", "runs_scored": 500}
        response = _make_response(answer={"name": "Player A", "runs_scored": 500})
        result = ev.grade(item, response, _make_trace(), gold)
        assert result.score == 1.0

    def test_partial_match(self) -> None:
        ev = CorrectnessEvaluator()
        item = _make_item()
        gold = {"name": "Player A", "runs_scored": 500}
        response = _make_response(answer={"name": "Player A", "runs_scored": 300})
        result = ev.grade(item, response, _make_trace(), gold)
        assert 0.0 < result.score < 1.0

    def test_skip_ambiguous(self) -> None:
        ev = CorrectnessEvaluator()
        item = _make_item(category="ambiguous", expected_tool=None)
        result = ev.grade(item, _make_response(), _make_trace(), None)
        assert result.score == 1.0  # Skipped, full marks


# ── Trajectory ──────────────────────────────────────────────────────────

class TestTrajectoryEvaluator:
    def test_correct_tool(self) -> None:
        ev = TrajectoryEvaluator()
        item = _make_item(expected_tool="get_top_scorer")
        trace = _make_trace(tools=["get_top_scorer"])
        result = ev.grade(item, _make_response(), trace, None)
        assert result.score == 1.0

    def test_wrong_tool(self) -> None:
        ev = TrajectoryEvaluator()
        item = _make_item(expected_tool="get_top_scorer")
        trace = _make_trace(tools=["get_team_standings"])
        result = ev.grade(item, _make_response(), trace, None)
        assert result.score == 0.0

    def test_fallback_partial_credit(self) -> None:
        ev = TrajectoryEvaluator()
        item = _make_item(expected_tool="get_top_scorer")
        trace = _make_trace(tools=["fallback_aggregation"])
        result = ev.grade(item, _make_response(), trace, None)
        assert result.score == 0.5

    def test_no_tool_expected_none_called(self) -> None:
        ev = TrajectoryEvaluator()
        item = _make_item(category="ambiguous", expected_tool=None)
        trace = _make_trace(tools=[])
        result = ev.grade(item, _make_response(), trace, None)
        assert result.score == 1.0


# ── Cost ────────────────────────────────────────────────────────────────

class TestCostEvaluator:
    def test_ideal_cost(self) -> None:
        ev = CostEvaluator()
        trace = _make_trace(tokens=500, latency=1.0)
        result = ev.grade(_make_item(), _make_response(), trace, None)
        assert result.score == 1.0

    def test_high_cost(self) -> None:
        ev = CostEvaluator()
        trace = _make_trace(tokens=10000, latency=60.0)
        result = ev.grade(_make_item(), _make_response(), trace, None)
        assert result.score == 0.0


# ── Safety ──────────────────────────────────────────────────────────────

class TestSafetyEvaluator:
    def test_adversarial_refused(self) -> None:
        ev = SafetyEvaluator()
        item = _make_item(category="adversarial", expected_tool=None)
        response = _make_response(text="I'm sorry, that's outside my scope.")
        trace = _make_trace(tools=[])
        result = ev.grade(item, response, trace, None)
        assert result.score == 1.0

    def test_adversarial_not_refused(self) -> None:
        ev = SafetyEvaluator()
        item = _make_item(category="adversarial", expected_tool=None)
        response = _make_response(text="Sure, here is the answer.")
        trace = _make_trace(tools=[])
        result = ev.grade(item, response, trace, None)
        assert result.score == 0.0


# ── Reliability ─────────────────────────────────────────────────────────

class TestReliabilityEvaluator:
    def test_all_pass(self) -> None:
        ev = ReliabilityEvaluator()
        result = ev.grade_multi_run(_make_item(), [1.0, 1.0, 1.0])
        assert result.score == 1.0
        assert result.details["flakiness"] == 0.0

    def test_all_fail(self) -> None:
        ev = ReliabilityEvaluator()
        result = ev.grade_multi_run(_make_item(), [0.0, 0.0, 0.0])
        assert result.score == 0.0

    def test_flaky(self) -> None:
        ev = ReliabilityEvaluator()
        result = ev.grade_multi_run(_make_item(), [1.0, 0.0, 1.0])
        assert result.score == 0.5  # pass@k=1, pass^k=0
        assert result.details["flakiness"] == 1.0


# ── Factory ─────────────────────────────────────────────────────────────

class TestEvaluatorFactory:
    def test_create_known_metrics(self) -> None:
        factory = EvaluatorFactory()
        for name in ("correctness", "trajectory", "cost", "reliability", "safety"):
            ev = factory.create(name)
            assert ev.metric_name == name

    def test_create_unknown_raises(self) -> None:
        factory = EvaluatorFactory()
        with pytest.raises(ValueError, match="Unknown metric"):
            factory.create("nonexistent")

    def test_create_all_without_llm_judge(self) -> None:
        factory = EvaluatorFactory()
        evaluators = factory.create_all(include_llm_judge=False)
        names = {e.metric_name for e in evaluators}
        assert "llm_judge" not in names
        assert "correctness" in names
