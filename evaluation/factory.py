"""Evaluator Factory — Factory Pattern.

Creates the appropriate evaluator instance based on metric name.
Centralises evaluator construction so the runner doesn't need to
know about individual evaluator classes.
"""

from __future__ import annotations

from evaluation.evaluators.base import BaseEvaluator
from evaluation.evaluators.correctness import CorrectnessEvaluator
from evaluation.evaluators.cost import CostEvaluator
from evaluation.evaluators.llm_judge import LLMJudgeEvaluator
from evaluation.evaluators.reliability import ReliabilityEvaluator
from evaluation.evaluators.safety import SafetyEvaluator
from evaluation.evaluators.trajectory import TrajectoryEvaluator
from src.llm.base import LLMProvider


class EvaluatorFactory:
    """Factory for creating evaluator instances by metric name.

    Parameters
    ----------
    llm : LLMProvider, optional
        Required only for the ``llm_judge`` evaluator.
    """

    def __init__(self, llm: LLMProvider | None = None) -> None:
        self._llm = llm

    def create(self, metric_name: str) -> BaseEvaluator:
        """Instantiate and return the evaluator for *metric_name*.

        Supported metrics: ``correctness``, ``trajectory``, ``cost``,
        ``reliability``, ``safety``, ``llm_judge``.
        """
        match metric_name:
            case "correctness":
                return CorrectnessEvaluator()
            case "trajectory":
                return TrajectoryEvaluator()
            case "cost":
                return CostEvaluator()
            case "reliability":
                return ReliabilityEvaluator()
            case "safety":
                return SafetyEvaluator()
            case "llm_judge":
                if self._llm is None:
                    raise ValueError(
                        "LLM provider is required for the 'llm_judge' evaluator."
                    )
                return LLMJudgeEvaluator(self._llm)
            case _:
                raise ValueError(f"Unknown metric: '{metric_name}'")

    @staticmethod
    def all_metric_names() -> list[str]:
        """Return the names of all available metrics."""
        return [
            "correctness",
            "trajectory",
            "cost",
            "reliability",
            "safety",
            "llm_judge",
        ]

    def create_all(self, *, include_llm_judge: bool = True) -> list[BaseEvaluator]:
        """Create all evaluator instances at once.

        Parameters
        ----------
        include_llm_judge : bool
            If ``False``, skip the LLM judge (useful for offline evaluation
            without an API key).
        """
        evaluators: list[BaseEvaluator] = []
        for name in self.all_metric_names():
            if name == "llm_judge" and not include_llm_judge:
                continue
            evaluators.append(self.create(name))
        return evaluators
