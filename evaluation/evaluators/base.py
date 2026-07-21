"""Base evaluator — Template Method Pattern.

Defines the grading skeleton: ``evaluate()`` orchestrates the flow,
subclasses implement ``grade()`` to score a single question-response pair.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from evaluation.dataset import DatasetItem
from src.agent.response import AgentResponse
from src.tracing.tracer import InteractionTrace


@dataclass
class EvalResult:
    """Score for a single question from one evaluator."""

    question_id: str
    metric: str
    score: float  # 0.0 – 1.0
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.score >= 0.5


class BaseEvaluator(ABC):
    """Template Method base class for all evaluators.

    Subclasses must implement:
    - ``metric_name`` — identifier for this metric.
    - ``grade(item, response, trace, gold_answer)`` — returns an ``EvalResult``.
    """

    @property
    @abstractmethod
    def metric_name(self) -> str:
        """Unique name for this evaluation metric."""

    @abstractmethod
    def grade(
        self,
        item: DatasetItem,
        response: AgentResponse,
        trace: InteractionTrace,
        gold_answer: Any,
    ) -> EvalResult:
        """Score a single question–response pair.

        Parameters
        ----------
        item : DatasetItem
            The question and its metadata.
        response : AgentResponse
            The agent's parsed response.
        trace : InteractionTrace
            The full interaction trace (tool calls, tokens, latency).
        gold_answer : Any
            The dynamically generated expected answer (or ``None``).
        """

    def evaluate(
        self,
        items: list[DatasetItem],
        responses: list[AgentResponse],
        traces: list[InteractionTrace],
        gold_answers: list[Any],
    ) -> list[EvalResult]:
        """Template method: grade each item and return results.

        This method defines the evaluation *skeleton*.  Subclasses only
        need to implement ``grade()`` for a single item.
        """
        results: list[EvalResult] = []
        for item, response, trace, gold in zip(items, responses, traces, gold_answers, strict=True):
            result = self.grade(item, response, trace, gold)
            results.append(result)
        return results
