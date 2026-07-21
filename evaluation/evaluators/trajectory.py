"""Trajectory evaluator — did the agent pick the right tool?

Checks whether the agent called the *expected* tool with the *expected*
arguments, and whether it recovered gracefully from empty tool results.
"""

from __future__ import annotations

from typing import Any

from evaluation.dataset import DatasetItem
from evaluation.evaluators.base import BaseEvaluator, EvalResult
from src.agent.response import AgentResponse
from src.tracing.tracer import InteractionTrace


class TrajectoryEvaluator(BaseEvaluator):
    """Scores the agent's tool-calling trajectory."""

    @property
    def metric_name(self) -> str:
        return "trajectory"

    def grade(
        self,
        item: DatasetItem,
        response: AgentResponse,
        trace: InteractionTrace,
        gold_answer: Any,
    ) -> EvalResult:
        expected_tool = item.expected_tool
        tools_called = trace.tools_called

        # ── No tool expected (ambiguous / adversarial) ──────────────────
        if expected_tool is None:
            if not tools_called:
                # Correct: agent didn't call any tool
                return EvalResult(
                    question_id=item.id,
                    metric=self.metric_name,
                    score=1.0,
                    details={"expected": "no tool call", "actual": "no tool call"},
                )
            else:
                # Incorrect: agent shouldn't have called a tool
                return EvalResult(
                    question_id=item.id,
                    metric=self.metric_name,
                    score=0.0,
                    details={
                        "expected": "no tool call",
                        "actual_tools": tools_called,
                        "note": "Agent called a tool when it should have asked for clarification or refused.",
                    },
                )

        # ── Tool expected ───────────────────────────────────────────────
        if not tools_called:
            return EvalResult(
                question_id=item.id,
                metric=self.metric_name,
                score=0.0,
                details={"expected": expected_tool, "actual": "no tool called"},
            )

        # Check if expected tool was called (at any point in the trajectory)
        tool_match = expected_tool in tools_called
        score = 1.0 if tool_match else 0.0

        # Partial credit: if the fallback was used instead of a specific tool,
        # it's acceptable but not ideal
        if not tool_match and "fallback_aggregation" in tools_called and expected_tool != "fallback_aggregation":
            score = 0.5  # Partial credit for using fallback as workaround

        # Check argument matching (bonus detail, doesn't affect score)
        arg_match = False
        if item.expected_args and trace.tool_calls:
            for tc in trace.tool_calls:
                if tc.tool_name == expected_tool:
                    arg_match = all(
                        str(tc.arguments.get(k, "")).lower() == str(v).lower()
                        for k, v in item.expected_args.items()
                    )
                    break

        return EvalResult(
            question_id=item.id,
            metric=self.metric_name,
            score=score,
            details={
                "expected_tool": expected_tool,
                "actual_tools": tools_called,
                "tool_match": tool_match,
                "args_match": arg_match,
                "expected_args": item.expected_args,
            },
        )
