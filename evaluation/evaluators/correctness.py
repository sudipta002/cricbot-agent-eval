"""Correctness evaluator — deterministic answer checking.

Compares the agent's structured answer against the dynamically generated
gold answer from the database.  Supports exact match, subset match, and
numeric tolerance.
"""

from __future__ import annotations

import json
from typing import Any

from evaluation.dataset import DatasetItem
from evaluation.evaluators.base import BaseEvaluator, EvalResult
from src.agent.response import AgentResponse
from src.tracing.tracer import InteractionTrace


class CorrectnessEvaluator(BaseEvaluator):
    """Checks if the agent's answer matches the gold answer."""

    @property
    def metric_name(self) -> str:
        return "correctness"

    def grade(
        self,
        item: DatasetItem,
        response: AgentResponse,
        trace: InteractionTrace,
        gold_answer: Any,
    ) -> EvalResult:
        # For non-data questions (ambiguous/adversarial), skip correctness
        if item.category in ("ambiguous", "adversarial"):
            return EvalResult(
                question_id=item.id,
                metric=self.metric_name,
                score=1.0,  # Not applicable — give full marks
                details={"skipped": True, "reason": f"Category '{item.category}' — no data answer expected."},
            )

        if gold_answer is None:
            # Edge case: empty result expected
            if item.answer_type == "empty_result":
                has_not_found = any(
                    kw in (response.conversational_text or "").lower()
                    for kw in ("not found", "no data", "no players", "no standings", "no matches")
                )
                return EvalResult(
                    question_id=item.id,
                    metric=self.metric_name,
                    score=1.0 if has_not_found else 0.0,
                    details={"expected": "empty result acknowledgement", "got_acknowledgement": has_not_found},
                )
            return EvalResult(
                question_id=item.id,
                metric=self.metric_name,
                score=0.0,
                details={"error": "Gold answer is None but question expects data."},
            )

        agent_answer = response.answer_value
        if agent_answer is None:
            return EvalResult(
                question_id=item.id,
                metric=self.metric_name,
                score=0.0,
                details={"error": "No structured answer block found in response."},
            )

        score = self._compare(gold_answer, agent_answer, item.answer_type)
        return EvalResult(
            question_id=item.id,
            metric=self.metric_name,
            score=score,
            details={
                "gold_answer": _safe_serialize(gold_answer),
                "agent_answer": _safe_serialize(agent_answer),
                "answer_type": item.answer_type,
            },
        )

    def _compare(self, gold: Any, agent: Any, answer_type: str) -> float:
        """Compare gold and agent answers with type-appropriate logic."""
        if answer_type == "numeric":
            return self._compare_numeric(gold, agent)
        if answer_type in ("single_player", "single_team", "single_value", "player_stats"):
            return self._compare_dict(gold, agent)
        if answer_type in ("standings_table", "roster", "multi_player", "match_result"):
            return self._compare_list_or_dict(gold, agent)
        if answer_type == "aggregation":
            return self._compare_list_or_dict(gold, agent)
        # Fallback to string comparison
        return 1.0 if str(gold).lower().strip() == str(agent).lower().strip() else 0.0

    def _compare_numeric(self, gold: Any, agent: Any) -> float:
        """Compare numeric values with tolerance."""
        try:
            # Extract numeric value if wrapped in a dict
            gold_val = self._extract_numeric(gold)
            agent_val = self._extract_numeric(agent)
            if gold_val is None or agent_val is None:
                return 0.0
            return 1.0 if abs(gold_val - agent_val) < 0.01 else 0.0
        except (ValueError, TypeError):
            return 0.0

    def _extract_numeric(self, val: Any) -> float | None:
        """Pull a number out of a dict or return it directly."""
        if isinstance(val, (int, float)):
            return float(val)
        if isinstance(val, dict):
            # Take the first numeric value in the dict
            for v in val.values():
                if isinstance(v, (int, float)):
                    return float(v)
        if isinstance(val, str):
            try:
                return float(val)
            except ValueError:
                return None
        return None

    def _compare_dict(self, gold: Any, agent: Any) -> float:
        """Compare two dicts — score based on matching key-value pairs."""
        if not isinstance(gold, dict) or not isinstance(agent, dict):
            return 1.0 if str(gold).lower() == str(agent).lower() else 0.0

        matching = 0
        total = len(gold)
        if total == 0:
            return 1.0

        for key, expected_val in gold.items():
            agent_val = agent.get(key)
            if agent_val is not None and str(agent_val).lower() == str(expected_val).lower():
                matching += 1

        return matching / total

    def _compare_list_or_dict(self, gold: Any, agent: Any) -> float:
        """Compare lists/dicts flexibly."""
        if isinstance(gold, dict) and isinstance(agent, dict):
            return self._compare_dict(gold, agent)
        if isinstance(gold, list) and isinstance(agent, list):
            if not gold:
                return 1.0 if not agent else 0.0
            # Check if key entries from gold appear in agent
            matching = 0
            for g_item in gold:
                for a_item in agent:
                    if self._compare_dict(g_item, a_item) >= 0.8:
                        matching += 1
                        break
            return matching / len(gold)
        return 0.0


def _safe_serialize(val: Any) -> Any:
    """Ensure a value is JSON-serialisable for EvalResult details."""
    try:
        json.dumps(val, default=str)
        return val
    except (TypeError, ValueError):
        return str(val)
