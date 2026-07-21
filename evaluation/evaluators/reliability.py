"""Reliability evaluator — pass@k and pass^k flakiness metrics.

Operates across *multiple runs* of the same question to detect
non-deterministic agent behaviour:

- **pass@k**: The question passes if *at least one* of k runs is correct.
- **pass^k**: The question passes only if *all* k runs are correct.

The gap between pass@k and pass^k measures **flakiness**.
"""

from __future__ import annotations

from typing import Any

from evaluation.dataset import DatasetItem
from evaluation.evaluators.base import BaseEvaluator, EvalResult
from src.agent.response import AgentResponse
from src.tracing.tracer import InteractionTrace


class ReliabilityEvaluator(BaseEvaluator):
    """Measures consistency across repeated runs of the same question.

    Unlike other evaluators that grade a single response, this evaluator
    expects to receive *all* runs for one question at once via the
    ``grade_multi_run()`` method.  The standard ``grade()`` method is
    a no-op that returns a placeholder.
    """

    @property
    def metric_name(self) -> str:
        return "reliability"

    def grade(
        self,
        item: DatasetItem,
        response: AgentResponse,
        trace: InteractionTrace,
        gold_answer: Any,
    ) -> EvalResult:
        """Single-run placeholder.  Use ``grade_multi_run()`` instead."""
        return EvalResult(
            question_id=item.id,
            metric=self.metric_name,
            score=1.0,
            details={"note": "Single-run — use grade_multi_run for reliability."},
        )

    def grade_multi_run(
        self,
        item: DatasetItem,
        correctness_scores: list[float],
    ) -> EvalResult:
        """Score reliability across multiple runs.

        Parameters
        ----------
        item : DatasetItem
            The question metadata.
        correctness_scores : list[float]
            Correctness scores from each repeated run (0.0–1.0).
        """
        k = len(correctness_scores)
        if k == 0:
            return EvalResult(
                question_id=item.id,
                metric=self.metric_name,
                score=0.0,
                details={"error": "No runs provided."},
            )

        passes = [s >= 0.5 for s in correctness_scores]
        pass_at_k = 1.0 if any(passes) else 0.0
        pass_hat_k = 1.0 if all(passes) else 0.0
        flakiness = pass_at_k - pass_hat_k  # 0 = consistent, 1 = flaky

        # Combined score: penalise flakiness
        # If pass^k = 1.0 → score = 1.0 (fully reliable)
        # If pass@k = 0.0 → score = 0.0 (always wrong)
        # If pass@k = 1.0, pass^k = 0.0 → score = 0.5 (flaky)
        score = pass_hat_k + 0.5 * (pass_at_k - pass_hat_k)

        return EvalResult(
            question_id=item.id,
            metric=self.metric_name,
            score=round(score, 4),
            details={
                "k": k,
                "pass_at_k": pass_at_k,
                "pass_hat_k": pass_hat_k,
                "flakiness": flakiness,
                "individual_scores": correctness_scores,
            },
        )
