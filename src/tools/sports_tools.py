"""Deterministic, read-only sports-league tools.

Each tool executes a well-defined MongoDB query and returns structured
results.  They are the *preferred* path for the agent — the fallback
aggregation tool should only be used when none of these apply.
"""

from __future__ import annotations

from typing import Any

from pymongo.database import Database

from src.tools.base import BaseTool


class GetTopScorer(BaseTool):
    """Return the player with the most runs in a given season (or overall)."""

    def __init__(self, db: Database) -> None:
        self._db = db

    @property
    def name(self) -> str:
        return "get_top_scorer"

    @property
    def description(self) -> str:
        return (
            "Get the top run-scorer in the league. "
            "Optionally filter by season or team."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "season": {
                    "type": "string",
                    "description": "Season to filter (e.g. '2024'). Omit for all-time.",
                },
                "team": {
                    "type": "string",
                    "description": "Filter by team name. Omit for league-wide.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Number of top scorers to return. Default 1.",
                    "default": 1,
                },
            },
            "required": [],
        }

    def execute(self, **kwargs: Any) -> Any:
        query: dict[str, Any] = {}
        if season := kwargs.get("season"):
            query["season"] = season
        if team := kwargs.get("team"):
            query["team"] = team

        limit = int(kwargs.get("limit", 1))

        cursor = (
            self._db["players"]
            .find(query, {"_id": 0})
            .sort("runs_scored", -1)
            .limit(limit)
        )
        results = list(cursor)
        if not results:
            return {"message": "No players found matching the criteria."}
        return results if limit > 1 else results[0]


class GetTeamStandings(BaseTool):
    """Return the league table sorted by points."""

    def __init__(self, db: Database) -> None:
        self._db = db

    @property
    def name(self) -> str:
        return "get_team_standings"

    @property
    def description(self) -> str:
        return (
            "Get the league standings table showing wins, losses, draws, "
            "points, and net run rate for each team in a given season."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "season": {
                    "type": "string",
                    "description": "Season to filter (e.g. '2024').",
                },
            },
            "required": [],
        }

    def execute(self, **kwargs: Any) -> Any:
        query: dict[str, Any] = {}
        if season := kwargs.get("season"):
            query["season"] = season

        standings = list(
            self._db["teams"]
            .find(query, {"_id": 0})
            .sort([("points", -1), ("net_run_rate", -1)])
        )
        if not standings:
            return {"message": "No standings found for the specified season."}
        return standings


class GetPlayerStats(BaseTool):
    """Return statistics for a specific player."""

    def __init__(self, db: Database) -> None:
        self._db = db

    @property
    def name(self) -> str:
        return "get_player_stats"

    @property
    def description(self) -> str:
        return (
            "Get detailed statistics for a specific player by name, "
            "including runs, wickets, catches, and averages."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "player_name": {
                    "type": "string",
                    "description": "Full name of the player (case-insensitive).",
                },
                "season": {
                    "type": "string",
                    "description": "Season to filter (optional).",
                },
            },
            "required": ["player_name"],
        }

    def execute(self, **kwargs: Any) -> Any:
        import re
        player_name = kwargs["player_name"]
        query: dict[str, Any] = {
            "name": {"$regex": f"^{re.escape(player_name)}$", "$options": "i"}
        }
        if season := kwargs.get("season"):
            query["season"] = season

        result = self._db["players"].find_one(query, {"_id": 0})
        if not result:
            return {"message": f"Player '{player_name}' not found."}
        return result


class GetMatchResult(BaseTool):
    """Return the result and scorecard of a specific match."""

    def __init__(self, db: Database) -> None:
        self._db = db

    @property
    def name(self) -> str:
        return "get_match_result"

    @property
    def description(self) -> str:
        return (
            "Get the result of a specific match by match_id, or find matches "
            "between two teams."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "match_id": {
                    "type": "string",
                    "description": "Match identifier (e.g. 'M001').",
                },
                "team_a": {
                    "type": "string",
                    "description": "First team name (to find head-to-head matches).",
                },
                "team_b": {
                    "type": "string",
                    "description": "Second team name (to find head-to-head matches).",
                },
                "season": {
                    "type": "string",
                    "description": "Season to filter (optional).",
                },
            },
            "required": [],
        }

    def execute(self, **kwargs: Any) -> Any:
        query: dict[str, Any] = {}

        if match_id := kwargs.get("match_id"):
            query["match_id"] = match_id
        elif kwargs.get("team_a") and kwargs.get("team_b"):
            # Head-to-head: either order
            query["$or"] = [
                {"team_a": kwargs["team_a"], "team_b": kwargs["team_b"]},
                {"team_a": kwargs["team_b"], "team_b": kwargs["team_a"]},
            ]

        if season := kwargs.get("season"):
            query["season"] = season

        results = list(self._db["matches"].find(query, {"_id": 0}))
        if not results:
            return {"message": "No matches found matching the criteria."}
        return results[0] if len(results) == 1 else results


class GetTeamRoster(BaseTool):
    """Return all players belonging to a given team."""

    def __init__(self, db: Database) -> None:
        self._db = db

    @property
    def name(self) -> str:
        return "get_team_roster"

    @property
    def description(self) -> str:
        return (
            "Get the list of all players on a team, including their positions "
            "and key statistics."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "team": {
                    "type": "string",
                    "description": "Team name (e.g. 'Mumbai Mavericks').",
                },
                "season": {
                    "type": "string",
                    "description": "Season to filter (optional).",
                },
            },
            "required": ["team"],
        }

    def execute(self, **kwargs: Any) -> Any:
        query: dict[str, Any] = {"team": kwargs["team"]}
        if season := kwargs.get("season"):
            query["season"] = season

        roster = list(
            self._db["players"]
            .find(query, {"_id": 0})
            .sort("runs_scored", -1)
        )
        if not roster:
            return {"message": f"No players found for team '{kwargs['team']}'."}
        return roster


# ── Factory helper ──────────────────────────────────────────────────────

def create_all_sports_tools(db: Database) -> list[BaseTool]:
    """Instantiate all deterministic sports tools with the given DB handle."""
    return [
        GetTopScorer(db),
        GetTeamStandings(db),
        GetPlayerStats(db),
        GetMatchResult(db),
        GetTeamRoster(db),
    ]
