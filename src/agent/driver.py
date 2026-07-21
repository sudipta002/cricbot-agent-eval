"""Agent Drive Loop — the core reasoning engine.

Implements the cycle:  User Query → LLM → Tool Call → Execute → Feed Back → Final Answer.

The driver is deliberately **stateless between queries** — each call to
``run()`` starts a fresh message list (system prompt + user message) and
iterates until the LLM produces a final answer or hits the iteration cap.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from src.agent.prompts import build_system_prompt
from src.agent.response import AgentResponse, parse_agent_response
from src.llm.base import LLMProvider, LLMResponse
from src.tools.registry import ToolRegistry
from src.tracing.tracer import Tracer, ToolCallRecord

logger = logging.getLogger(__name__)


class AgentDriver:
    """Orchestrates the LLM ↔ Tool loop for a single user query.

    Parameters
    ----------
    llm : LLMProvider
        The LLM backend to use.
    registry : ToolRegistry
        All available tools.
    tracer : Tracer
        Observability recorder (token usage, tool calls, latency).
    max_iterations : int
        Safety cap on tool-calling rounds to prevent infinite loops.
    """

    def __init__(
        self,
        llm: LLMProvider,
        registry: ToolRegistry,
        tracer: Tracer,
        *,
        max_iterations: int = 10,
    ) -> None:
        self._llm = llm
        self._registry = registry
        self._tracer = tracer
        self._max_iterations = max_iterations
        self._system_prompt = build_system_prompt(registry)

    def set_tracer(self, tracer: Tracer) -> Tracer:
        """Replace the current tracer and return the old one."""
        old_tracer = self._tracer
        self._tracer = tracer
        return old_tracer

    def run(self, user_query: str) -> AgentResponse:
        """Process a single user query through the full drive loop.

        Returns
        -------
        AgentResponse
            The parsed final response with conversational text and
            structured answer.
        """
        start_time = time.perf_counter()
        interaction_id = self._tracer.start_interaction(user_query)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": user_query},
        ]
        tool_schemas = self._registry.get_openai_schemas()

        total_prompt_tokens = 0
        total_completion_tokens = 0

        for iteration in range(1, self._max_iterations + 1):
            logger.debug("Drive loop iteration %d/%d", iteration, self._max_iterations)

            llm_response: LLMResponse = self._llm.complete(messages, tools=tool_schemas)
            total_prompt_tokens += llm_response.usage.prompt_tokens
            total_completion_tokens += llm_response.usage.completion_tokens

            if not llm_response.has_tool_calls:
                # LLM produced a final answer — we're done
                elapsed = time.perf_counter() - start_time
                self._tracer.finish_interaction(
                    interaction_id,
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                    latency_seconds=elapsed,
                    raw_response=llm_response.content or "",
                )
                return parse_agent_response(llm_response.content or "")

            # Process each tool call
            # Add assistant message with tool_calls to conversation
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": llm_response.content}
            assistant_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments),
                    },
                }
                for tc in llm_response.tool_calls
            ]
            messages.append(assistant_msg)

            for tool_call in llm_response.tool_calls:
                logger.info("Tool call: %s(%s)", tool_call.name, tool_call.arguments)

                tool = self._registry.get(tool_call.name)
                if tool is None:
                    result = {"error": f"Unknown tool '{tool_call.name}'."}
                else:
                    try:
                        result = tool.execute(**tool_call.arguments)
                    except Exception as exc:
                        logger.error("Tool '%s' raised: %s", tool_call.name, exc)
                        result = {"error": f"Tool execution failed: {exc}"}

                # Record in tracer
                self._tracer.record_tool_call(
                    interaction_id,
                    ToolCallRecord(
                        tool_name=tool_call.name,
                        arguments=tool_call.arguments,
                        result=result,
                        iteration=iteration,
                    ),
                )

                # Feed tool result back to the LLM
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result, default=str),
                })

        # Exhausted iterations — return whatever we have
        elapsed = time.perf_counter() - start_time
        logger.warning("Max iterations (%d) reached without a final answer.", self._max_iterations)
        self._tracer.finish_interaction(
            interaction_id,
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            latency_seconds=elapsed,
            raw_response="[MAX ITERATIONS REACHED]",
        )
        return AgentResponse(
            conversational_text=(
                "I'm sorry, I wasn't able to produce a final answer within "
                "the allowed number of steps. Please try rephrasing your question."
            ),
            raw_content="[MAX ITERATIONS REACHED]",
        )
