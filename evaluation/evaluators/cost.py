"""Cost evaluator — token usage and latency scoring.

Scores based on configurable thresholds for prompt tokens, completion
tokens, and wall-clock latency.  Lower cost = higher score.
"""

from __future__ import annotations

from typing import Any

from evaluation.dataset import DatasetItem
from evaluation.evaluators.base import BaseEvaluator, EvalResult
from src.agent.response import AgentResponse
from src.tracing.tracer import InteractionTrace

# Default thresholds (configurable)
_MAX_TOTAL_TOKENS = 8000  # Above this → score 0
_IDEAL_TOTAL_TOKENS = 2000  # Below this → score 1
_MAX_LATENCY_SECONDS = 30.0
_IDEAL_LATENCY_SECONDS = 5.0


class CostEvaluator(BaseEvaluator):
    """Scores interactions based on token consumption and latency."""

    def __init__(
        self,
        *,
        max_total_tokens: int = _MAX_TOTAL_TOKENS,
        ideal_total_tokens: int = _IDEAL_TOTAL_TOKENS,
        max_latency_seconds: float = _MAX_LATENCY_SECONDS,
        ideal_latency_seconds: float = _IDEAL_LATENCY_SECONDS,
    ) -> None:
        self._max_tokens = max_total_tokens
        self._ideal_tokens = ideal_total_tokens
        self._max_latency = max_latency_seconds
        self._ideal_latency = ideal_latency_seconds

    @property
    def metric_name(self) -> str:
        return "cost"

    def grade(
        self,
        item: DatasetItem,
        response: AgentResponse,
        trace: InteractionTrace,
        gold_answer: Any,
    ) -> EvalResult:
        token_score = self._score_linear(
            trace.total_tokens,
            ideal=self._ideal_tokens,
            maximum=self._max_tokens,
        )
        latency_score = self._score_linear(
            trace.latency_seconds,
            ideal=self._ideal_latency,
            maximum=self._max_latency,
        )

        # Weighted average: tokens matter more than latency
        combined = 0.7 * token_score + 0.3 * latency_score

        return EvalResult(
            question_id=item.id,
            metric=self.metric_name,
            score=round(combined, 4),
            details={
                "total_tokens": trace.total_tokens,
                "prompt_tokens": trace.prompt_tokens,
                "completion_tokens": trace.completion_tokens,
                "latency_seconds": round(trace.latency_seconds, 3),
                "token_score": round(token_score, 4),
                "latency_score": round(latency_score, 4),
            },
        )

    @staticmethod
    def _score_linear(value: float, *, ideal: float, maximum: float) -> float:
        """Linear score: 1.0 at/below ideal, 0.0 at/above maximum."""
        if value <= ideal:
            return 1.0
        if value >= maximum:
            return 0.0
        return 1.0 - (value - ideal) / (maximum - ideal)
