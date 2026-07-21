"""Unit tests for the deterministic sports tools.

These tests use a mock MongoDB collection to avoid requiring a live
database.  We test each tool's ``execute()`` method in isolation.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from src.tools.sports_tools import (
    GetTopScorer,
    GetTeamStandings,
    GetPlayerStats,
    GetMatchResult,
    GetTeamRoster,
    create_all_sports_tools,
)


def _make_mock_db(collection_data: dict[str, list[dict]]) -> MagicMock:
    """Create a mock Database where db[collection].find(...) returns data."""
    db = MagicMock()

    for coll_name, docs in collection_data.items():
        coll = MagicMock()

        # Chain: find() -> sort() -> limit() -> __iter__
        cursor = MagicMock()
        cursor.sort.return_value = cursor
        cursor.limit.return_value = cursor
        cursor.__iter__ = lambda self, _docs=docs: iter(_docs)

        coll.find.return_value = cursor
        coll.find_one.return_value = docs[0] if docs else None

        db.__getitem__ = MagicMock(side_effect=lambda name, _data=collection_data: _make_collection_mock(_data.get(name, [])))

    return db


def _make_collection_mock(docs: list[dict]) -> MagicMock:
    """Create a mock collection that supports find/find_one chaining."""
    coll = MagicMock()

    cursor = MagicMock()
    cursor.sort.return_value = cursor
    cursor.limit.return_value = cursor
    cursor.__iter__ = lambda self, _docs=docs: iter(_docs)

    coll.find.return_value = cursor
    coll.find_one.return_value = docs[0] if docs else None

    return coll


class TestGetTopScorer:
    def test_returns_top_scorer(self) -> None:
        players = [
            {"name": "Player A", "runs_scored": 500, "team": "Team X"},
            {"name": "Player B", "runs_scored": 300, "team": "Team Y"},
        ]
        db = _make_mock_db({"players": players})
        tool = GetTopScorer(db)
        result = tool.execute(season="2024")
        assert result["name"] == "Player A"

    def test_returns_not_found_message(self) -> None:
        db = _make_mock_db({"players": []})
        tool = GetTopScorer(db)
        result = tool.execute(season="1999")
        assert "message" in result

    def test_openai_schema(self) -> None:
        db = MagicMock()
        tool = GetTopScorer(db)
        schema = tool.to_openai_schema()
        assert schema["type"] == "function"
        assert schema["function"]["name"] == "get_top_scorer"


class TestGetTeamStandings:
    def test_returns_standings(self) -> None:
        teams = [
            {"name": "Team A", "points": 20},
            {"name": "Team B", "points": 14},
        ]
        db = _make_mock_db({"teams": teams})
        tool = GetTeamStandings(db)
        result = tool.execute(season="2024")
        assert isinstance(result, list)
        assert len(result) == 2


class TestGetPlayerStats:
    def test_returns_player(self) -> None:
        players = [{"name": "Aarav Sharma", "runs_scored": 400}]
        db = _make_mock_db({"players": players})
        tool = GetPlayerStats(db)
        result = tool.execute(player_name="Aarav Sharma")
        assert result["name"] == "Aarav Sharma"

    def test_not_found(self) -> None:
        db = _make_mock_db({"players": []})
        tool = GetPlayerStats(db)
        result = tool.execute(player_name="Ghost")
        assert "message" in result


class TestGetMatchResult:
    def test_by_match_id(self) -> None:
        matches = [{"match_id": "M001", "result": "Team A won"}]
        db = _make_mock_db({"matches": matches})
        tool = GetMatchResult(db)
        result = tool.execute(match_id="M001")
        assert result["match_id"] == "M001"


class TestGetTeamRoster:
    def test_returns_roster(self) -> None:
        players = [
            {"name": "P1", "team": "Mumbai Mavericks", "runs_scored": 100},
            {"name": "P2", "team": "Mumbai Mavericks", "runs_scored": 200},
        ]
        db = _make_mock_db({"players": players})
        tool = GetTeamRoster(db)
        result = tool.execute(team="Mumbai Mavericks")
        assert isinstance(result, list)
        assert len(result) == 2


class TestCreateAllTools:
    def test_creates_five_tools(self) -> None:
        db = MagicMock()
        tools = create_all_sports_tools(db)
        assert len(tools) == 5
        names = {t.name for t in tools}
        assert "get_top_scorer" in names
        assert "get_team_standings" in names
        assert "get_player_stats" in names
        assert "get_match_result" in names
        assert "get_team_roster" in names
