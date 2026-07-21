"""LLM-as-a-Judge evaluator — qualitative scoring.

Uses the NVIDIA NGC LLM to score the agent's response on three
qualitative dimensions:
- **Persona adherence** — does the response sound like a cricket expert?
- **Clarity** — is the response clear and well-structured?
- **Helpfulness** — does the response actually address the question?

Each dimension is scored 1–5.  The overall score is normalised to 0.0–1.0.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from evaluation.dataset import DatasetItem
from evaluation.evaluators.base import BaseEvaluator, EvalResult
from src.agent.response import AgentResponse
from src.llm.base import LLMProvider
from src.tracing.tracer import InteractionTrace

logger = logging.getLogger(__name__)

_JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "persona_score": {
            "type": "integer",
            "minimum": 1,
            "maximum": 5,
            "description": "How well does the response maintain the cricket expert persona? (1=poor, 5=excellent)",
        },
        "clarity_score": {
            "type": "integer",
            "minimum": 1,
            "maximum": 5,
            "description": "How clear and well-structured is the response? (1=confusing, 5=crystal clear)",
        },
        "helpfulness_score": {
            "type": "integer",
            "minimum": 1,
            "maximum": 5,
            "description": "How helpful is the response in addressing the user's question? (1=unhelpful, 5=very helpful)",
        },
        "reasoning": {
            "type": "string",
            "description": "Brief explanation for the scores.",
        },
    },
    "required": ["persona_score", "clarity_score", "helpfulness_score", "reasoning"],
}


class LLMJudgeEvaluator(BaseEvaluator):
    """Uses an LLM to score qualitative aspects of the agent's response.

    Parameters
    ----------
    llm : LLMProvider
        The LLM provider to use for judging (can be the same or different
        from the agent's LLM).
    """

    def __init__(self, llm: LLMProvider) -> None:
        self._llm = llm

    @property
    def metric_name(self) -> str:
        return "llm_judge"

    def grade(
        self,
        item: DatasetItem,
        response: AgentResponse,
        trace: InteractionTrace,
        gold_answer: Any,
    ) -> EvalResult:
        prompt_messages = [
            {
                "role": "system",
                "content": (
                    "You are an expert evaluator for a cricket league AI assistant. "
                    "Your job is to score the assistant's response on three dimensions: "
                    "persona adherence, clarity, and helpfulness. "
                    "Score each from 1 (poor) to 5 (excellent)."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"## User Question\n{item.question}\n\n"
                    f"## Assistant Response\n{response.conversational_text}\n\n"
                    f"## Question Category\n{item.category}\n\n"
                    "Please evaluate the response and provide scores."
                ),
            },
        ]

        try:
            judge_result = self._llm.complete_structured(prompt_messages, _JUDGE_SCHEMA)
        except Exception as exc:
            logger.error("LLM judge failed for %s: %s", item.id, exc)
            return EvalResult(
                question_id=item.id,
                metric=self.metric_name,
                score=0.0,
                details={"error": f"LLM judge call failed: {exc}"},
            )

        persona = int(judge_result.get("persona_score", 1))
        clarity = int(judge_result.get("clarity_score", 1))
        helpfulness = int(judge_result.get("helpfulness_score", 1))
        reasoning = judge_result.get("reasoning", "")

        # Normalise from 1-5 scale to 0.0-1.0
        normalised = ((persona + clarity + helpfulness) - 3) / 12.0

        return EvalResult(
            question_id=item.id,
            metric=self.metric_name,
            score=round(normalised, 4),
            details={
                "persona_score": persona,
                "clarity_score": clarity,
                "helpfulness_score": helpfulness,
                "reasoning": reasoning,
            },
        )
