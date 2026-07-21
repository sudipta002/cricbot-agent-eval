"""Evaluation runner — orchestrates repeated dataset runs and grading.

Runs each question ``k`` times, collects agent responses + traces,
then feeds everything through the evaluator pipeline.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from evaluation.dataset import DatasetItem, generate_gold_answer, load_dataset
from evaluation.evaluators.base import BaseEvaluator, EvalResult
from evaluation.evaluators.reliability import ReliabilityEvaluator
from evaluation.evaluators.correctness import CorrectnessEvaluator
from evaluation.factory import EvaluatorFactory
from src.agent.driver import AgentDriver
from src.agent.response import AgentResponse
from src.tracing.tracer import InteractionTrace, Tracer

from pymongo.database import Database

logger = logging.getLogger(__name__)


@dataclass
class RunRecord:
    """Result of a single question run (one of k)."""

    item: DatasetItem
    response: AgentResponse
    trace: InteractionTrace
    gold_answer: Any


@dataclass
class EvalSuiteResult:
    """Aggregated results from a full evaluation suite run."""

    results_by_metric: dict[str, list[EvalResult]] = field(default_factory=dict)
    run_records: list[list[RunRecord]] = field(default_factory=list)  # [question_idx][run_idx]

    def get_average_score(self, metric: str) -> float:
        """Return the mean score for a given metric."""
        results = self.results_by_metric.get(metric, [])
        if not results:
            return 0.0
        return sum(r.score for r in results) / len(results)

    def get_all_averages(self) -> dict[str, float]:
        """Return mean scores for all metrics."""
        return {
            metric: self.get_average_score(metric)
            for metric in self.results_by_metric
        }


class EvalRunner:
    """Runs the full evaluation suite.

    Parameters
    ----------
    agent : AgentDriver
        The agent to evaluate.
    db : Database
        MongoDB database for generating gold answers.
    factory : EvaluatorFactory
        Factory for creating evaluator instances.
    k : int
        Number of repeated runs per question (for reliability).
    """

    def __init__(
        self,
        agent: AgentDriver,
        db: Database,
        factory: EvaluatorFactory,
        *,
        k: int = 3,
        include_llm_judge: bool = True,
    ) -> None:
        self._agent = agent
        self._db = db
        self._factory = factory
        self._k = k
        self._include_llm_judge = include_llm_judge

    def run(self, dataset: list[DatasetItem] | None = None) -> EvalSuiteResult:
        """Execute the full evaluation pipeline.

        1. Load dataset.
        2. Run each question k times.
        3. Generate gold answers.
        4. Grade with all evaluators.
        5. Compute reliability across runs.
        """
        items = dataset or load_dataset()
        logger.info("Evaluation: %d questions × %d runs = %d total calls", len(items), self._k, len(items) * self._k)

        # ── Phase 1: Run all questions k times ──────────────────────────
        all_run_records: list[list[RunRecord]] = []

        for item in items:
            gold_answer = generate_gold_answer(item, self._db)
            item_runs: list[RunRecord] = []

            for run_idx in range(self._k):
                logger.info("Running Q%s run %d/%d: %s", item.id, run_idx + 1, self._k, item.question[:60])

                # Create a fresh tracer per run
                tracer = Tracer()
                # We need to inject the tracer into the agent for this run
                original_tracer = self._agent.set_tracer(tracer)

                try:
                    response = self._agent.run(item.question)
                finally:
                    self._agent.set_tracer(original_tracer)

                trace = tracer.get_last_trace()
                if trace is None:
                    # Shouldn't happen, but create a dummy trace
                    trace = InteractionTrace(
                        interaction_id="unknown",
                        user_query=item.question,
                    )

                item_runs.append(RunRecord(
                    item=item,
                    response=response,
                    trace=trace,
                    gold_answer=gold_answer,
                ))

            all_run_records.append(item_runs)

        # ── Phase 2: Grade with single-run evaluators (use first run) ───
        evaluators = self._factory.create_all(include_llm_judge=self._include_llm_judge)
        result = EvalSuiteResult(run_records=all_run_records)

        # Single-run metrics: grade the first run of each question
        for evaluator in evaluators:
            if isinstance(evaluator, ReliabilityEvaluator):
                continue  # Handled separately below

            metric_results: list[EvalResult] = []
            for runs in all_run_records:
                first_run = runs[0]
                eval_result = evaluator.grade(
                    first_run.item,
                    first_run.response,
                    first_run.trace,
                    first_run.gold_answer,
                )
                metric_results.append(eval_result)

            result.results_by_metric[evaluator.metric_name] = metric_results

        # ── Phase 3: Reliability (multi-run) ────────────────────────────
        reliability_eval = ReliabilityEvaluator()
        correctness_eval = CorrectnessEvaluator()
        reliability_results: list[EvalResult] = []

        for runs in all_run_records:
            # Get correctness score for each run
            correctness_scores = []
            for run_record in runs:
                c_result = correctness_eval.grade(
                    run_record.item,
                    run_record.response,
                    run_record.trace,
                    run_record.gold_answer,
                )
                correctness_scores.append(c_result.score)

            rel_result = reliability_eval.grade_multi_run(runs[0].item, correctness_scores)
            reliability_results.append(rel_result)

        result.results_by_metric["reliability"] = reliability_results

        return result
