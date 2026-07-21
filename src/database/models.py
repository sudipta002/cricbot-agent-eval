"""Pydantic domain models for the sports-league database.

These models serve two purposes:
1. **Validation** during data seeding.
2. **Schema documentation** — the agent's system prompt includes these
   schemas so the LLM understands the data shape when building fallback
   aggregation pipelines.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


class Player(BaseModel):
    """A player in the amateur sports league."""

    name: str
    team: str
    position: Literal["Batsman", "Bowler", "All-Rounder", "Wicket-Keeper"]
    matches_played: int = Field(ge=0)
    runs_scored: int = Field(ge=0)
    wickets_taken: int = Field(ge=0)
    catches: int = Field(ge=0)
    batting_average: float = Field(ge=0.0)
    bowling_average: float = Field(ge=0.0, default=0.0)
    season: str = Field(description="e.g. '2024'")


class Team(BaseModel):
    """A team in the league standings."""

    name: str
    matches_played: int = Field(ge=0)
    wins: int = Field(ge=0)
    losses: int = Field(ge=0)
    draws: int = Field(ge=0)
    points: int = Field(ge=0)
    net_run_rate: float = 0.0
    season: str


class Match(BaseModel):
    """A completed match record."""

    match_id: str = Field(description="Unique identifier, e.g. 'M001'")
    date: date
    team_a: str
    team_b: str
    venue: str
    result: str = Field(description="e.g. 'Team A won by 5 wickets'")
    team_a_score: str = Field(description="e.g. '185/6 (20 ov)'")
    team_b_score: str = Field(description="e.g. '180/9 (20 ov)'")
    player_of_the_match: str
    season: str


# ── schema export utility ───────────────────────────────────────────────

def get_collection_schemas() -> dict[str, dict]:
    """Return JSON Schema representations for each collection.

    Used by the system prompt's *schema map* so the LLM can reason about
    data relationships when constructing fallback aggregation queries.
    """
    return {
        "players": Player.model_json_schema(),
        "teams": Team.model_json_schema(),
        "matches": Match.model_json_schema(),
    }
