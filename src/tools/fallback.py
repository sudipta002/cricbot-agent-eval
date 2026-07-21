"""Fallback aggregation tool — Chain of Responsibility terminal handler.

When the LLM cannot find a specific deterministic tool, it can route the
query to this generic tool that accepts a raw MongoDB aggregation pipeline.
This is the *last resort* and is expected to be used only for complex or
novel queries that don't map to a dedicated tool.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from pymongo.database import Database
from pymongo.errors import PyMongoError

from src.tools.base import BaseTool

logger = logging.getLogger(__name__)


class FallbackAggregation(BaseTool):
    """Execute an arbitrary MongoDB aggregation pipeline.

    The LLM constructs the pipeline JSON based on the schema map injected
    into the system prompt.  Results are returned as a list of documents.

    .. warning::
        This tool is intentionally broad.  The evaluation harness tracks
        how often it is called — frequent use signals that a dedicated
        tool should be created (Feature 4.1 / backlog refinement).
    """

    def __init__(self, db: Database) -> None:
        self._db = db

    @property
    def name(self) -> str:
        return "fallback_aggregation"

    @property
    def description(self) -> str:
        return (
            "Run a MongoDB aggregation pipeline on a specified collection. "
            "Use this ONLY when no other specific tool can answer the query. "
            "You must provide the collection name and a valid MongoDB "
            "aggregation pipeline as a JSON array."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "collection": {
                    "type": "string",
                    "description": (
                        "The MongoDB collection to query. "
                        "One of: 'players', 'teams', 'matches'."
                    ),
                    "enum": ["players", "teams", "matches"],
                },
                "pipeline": {
                    "type": "string",
                    "description": (
                        "A MongoDB aggregation pipeline as a JSON array string. "
                        "Example: '[{\"$match\": {\"season\": \"2024\"}}, "
                        "{\"$group\": {\"_id\": \"$team\", \"total\": {\"$sum\": \"$runs_scored\"}}}]'"
                    ),
                },
            },
            "required": ["collection", "pipeline"],
        }

    def execute(self, **kwargs: Any) -> Any:
        collection_name = kwargs["collection"]
        pipeline_raw = kwargs["pipeline"]

        # Validate collection name
        allowed_collections = {"players", "teams", "matches"}
        if collection_name not in allowed_collections:
            return {
                "error": (
                    f"Invalid collection '{collection_name}'. "
                    f"Must be one of: {', '.join(sorted(allowed_collections))}"
                )
            }

        # Parse pipeline
        try:
            if isinstance(pipeline_raw, str):
                pipeline = json.loads(pipeline_raw)
            else:
                pipeline = pipeline_raw
        except json.JSONDecodeError as exc:
            return {"error": f"Invalid JSON pipeline: {exc}"}

        if not isinstance(pipeline, list):
            return {"error": "Pipeline must be a JSON array of aggregation stages."}

        # Guard against writes — only allow read-only stages
        write_stages = {"$out", "$merge"}
        for stage in pipeline:
            if isinstance(stage, dict):
                for key in stage:
                    if key in write_stages:
                        return {"error": f"Write stage '{key}' is not allowed. This tool is read-only."}

        # Execute
        logger.info(
            "Fallback aggregation on '%s': %s",
            collection_name,
            json.dumps(pipeline, default=str),
        )
        try:
            results = list(self._db[collection_name].aggregate(pipeline))
            # Remove ObjectId for JSON serialisation
            for doc in results:
                doc.pop("_id", None)
            if not results:
                return {"message": "Aggregation returned no results."}
            return results
        except PyMongoError as exc:
            logger.error("Fallback aggregation failed: %s", exc)
            return {"error": f"Aggregation failed: {exc}"}
