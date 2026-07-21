"""System prompt assembly — schema map injection and ambiguity guards.

The system prompt is the agent's *personality + instructions*.  It includes:

1. **Persona** — friendly domain expert.
2. **Available tools** — dynamically generated from the registry.
3. **Schema map** — MongoDB collection schemas so the LLM can build
   fallback aggregation queries (Feature 4.1).
4. **Ambiguity guards** — strict instructions to ask for clarification
   rather than guessing (Feature 4.2).
5. **Output format** — enforces a structured JSON block in every answer.
"""

from __future__ import annotations

import json

from src.database.models import get_collection_schemas
from src.tools.registry import ToolRegistry


def build_system_prompt(registry: ToolRegistry) -> str:
    """Assemble the full system prompt from its components."""
    return "\n\n".join([
        _persona_block(),
        _tools_block(registry),
        _schema_map_block(),
        _ambiguity_guard_block(),
        _output_format_block(),
    ])


# ── Private blocks ──────────────────────────────────────────────────────

def _persona_block() -> str:
    return (
        "# Persona\n"
        "You are **CricBot**, a friendly and knowledgeable assistant for the "
        "Amateur Cricket League. You help fans, coaches, and analysts find "
        "accurate statistics, match results, player info, and standings.\n\n"
        "You are precise and data-driven. You NEVER guess or fabricate stats. "
        "If the data isn't in the database, you say so clearly."
    )


def _tools_block(registry: ToolRegistry) -> str:
    return (
        "# Available Tools\n"
        "You have access to the following tools to answer queries. "
        "Always prefer a specific tool over the fallback aggregation.\n\n"
        + registry.get_tool_descriptions()
    )


def _schema_map_block() -> str:
    schemas = get_collection_schemas()
    schemas_json = json.dumps(schemas, indent=2, default=str)
    return (
        "# Database Schema Map\n"
        "When using the `fallback_aggregation` tool, refer to these MongoDB "
        "collection schemas to build correct aggregation pipelines:\n\n"
        f"```json\n{schemas_json}\n```"
    )


def _ambiguity_guard_block() -> str:
    return (
        "# Ambiguity Guard — CRITICAL INSTRUCTIONS\n"
        "If a user query is ambiguous, incomplete, or could map to multiple "
        "interpretations, you MUST:\n"
        "1. **Ask a clarifying question** instead of guessing.\n"
        "2. Never assume a default season, team, or player unless the user "
        "explicitly states one.\n"
        "3. If a query is completely out of your domain (not about the cricket "
        "league), politely decline and explain your scope.\n\n"
        "Examples of ambiguity that require clarification:\n"
        '- "Who is the best player?" → Ask: best by runs, wickets, or average?\n'
        '- "Show me the stats" → Ask: which player or team?\n'
        '- "What happened last match?" → Ask: which teams were playing?'
    )


def _output_format_block() -> str:
    return (
        "# Output Format\n"
        "Every response MUST contain two parts:\n\n"
        "1. **Conversational prose** — a natural-language answer for the user.\n"
        "2. **Structured answer block** — a JSON block at the end of your "
        "response, fenced in triple backticks with the label `json_answer`.\n\n"
        "The JSON block must follow this schema:\n"
        "```json\n"
        "{\n"
        '  "answer": <the machine-readable answer>,\n'
        '  "confidence": <float 0.0-1.0>,\n'
        '  "source_tool": "<tool name used or null>"\n'
        "}\n"
        "```\n\n"
        "Example:\n"
        "The top scorer in the 2024 season is Aarav Sharma with 650 runs.\n\n"
        "```json_answer\n"
        "{\n"
        '  "answer": {"name": "Aarav Sharma", "runs_scored": 650, "team": "Mumbai Mavericks"},\n'
        '  "confidence": 1.0,\n'
        '  "source_tool": "get_top_scorer"\n'
        "}\n"
        "```"
    )
