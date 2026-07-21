"""Database seeder — populates MongoDB with realistic sample data.

Generates an 8-team amateur cricket league with 40+ players, 28 matches
(round-robin), and pre-computed standings.
"""

from __future__ import annotations

import logging
import random
from datetime import date, timedelta

from pymongo.database import Database

logger = logging.getLogger(__name__)

# ── Constants ───────────────────────────────────────────────────────────

SEASON = "2024"

TEAMS = [
    "Mumbai Mavericks",
    "Delhi Dynamos",
    "Bangalore Blazers",
    "Chennai Chargers",
    "Kolkata Knights",
    "Hyderabad Hawks",
    "Pune Panthers",
    "Jaipur Jaguars",
]

VENUES = [
    "Wankhede Stadium",
    "Feroz Shah Kotla",
    "M. Chinnaswamy Stadium",
    "MA Chidambaram Stadium",
    "Eden Gardens",
    "Rajiv Gandhi Intl Stadium",
    "MCA Stadium",
    "SMS Stadium",
]

POSITIONS = ["Batsman", "Bowler", "All-Rounder", "Wicket-Keeper"]

# Realistic first/last names for generating players
FIRST_NAMES = [
    "Aarav", "Vivaan", "Aditya", "Rohan", "Arjun", "Sai", "Karan",
    "Dhruv", "Ishaan", "Kabir", "Yash", "Pranav", "Aniket", "Shaurya",
    "Dev", "Reyansh", "Vihaan", "Atharv", "Ayaan", "Kartik",
    "Ravi", "Suresh", "Amit", "Nikhil", "Rahul", "Deepak", "Manish",
    "Akash", "Tarun", "Vikram", "Sachin", "Gaurav", "Rajesh", "Mohit",
    "Vishal", "Harsh", "Ankur", "Kunal", "Siddharth", "Pradeep",
    "Ajay", "Naveen", "Pankaj", "Ashish", "Lokesh",
]

LAST_NAMES = [
    "Sharma", "Patel", "Kumar", "Singh", "Reddy", "Nair", "Gupta",
    "Verma", "Iyer", "Joshi", "Rao", "Das", "Choudhury", "Malhotra",
    "Mehta", "Kapoor", "Pandey", "Mishra", "Desai", "Bhat",
    "Saxena", "Trivedi", "Khanna", "Kulkarni", "Pillai",
]


# ── Generator helpers ───────────────────────────────────────────────────

def _generate_players() -> list[dict]:
    """Generate 5-6 players per team with realistic stats."""
    rng = random.Random(42)  # deterministic for reproducibility
    used_names: set[str] = set()
    players: list[dict] = []

    for team in TEAMS:
        squad_size = rng.choice([5, 6])
        # Ensure each team has at least 1 WK, 1 bowler, 1 all-rounder
        positions = ["Wicket-Keeper", "Bowler", "All-Rounder"]
        positions += [rng.choice(["Batsman", "Bowler", "All-Rounder"]) for _ in range(squad_size - 3)]
        rng.shuffle(positions)

        for pos in positions:
            # Generate unique name
            while True:
                name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
                if name not in used_names:
                    used_names.add(name)
                    break

            matches_played = rng.randint(5, 14)

            if pos in ("Batsman", "Wicket-Keeper", "All-Rounder"):
                runs = rng.randint(80, 650)
                bat_avg = round(runs / max(matches_played, 1), 2)
            else:
                runs = rng.randint(10, 120)
                bat_avg = round(runs / max(matches_played, 1), 2)

            if pos in ("Bowler", "All-Rounder"):
                wickets = rng.randint(5, 25)
                bowl_avg = round(rng.uniform(12.0, 35.0), 2)
            else:
                wickets = rng.randint(0, 3)
                bowl_avg = 0.0

            players.append({
                "name": name,
                "team": team,
                "position": pos,
                "matches_played": matches_played,
                "runs_scored": runs,
                "wickets_taken": wickets,
                "catches": rng.randint(0, 12),
                "batting_average": bat_avg,
                "bowling_average": bowl_avg,
                "season": SEASON,
            })

    return players


def _generate_matches(players: list[dict]) -> list[dict]:
    """Generate a round-robin schedule (each pair plays once → 28 matches)."""
    rng = random.Random(42)
    matches: list[dict] = []
    match_id = 1
    start_date = date(2024, 3, 1)

    for i, team_a in enumerate(TEAMS):
        for team_b in TEAMS[i + 1:]:
            match_date = start_date + timedelta(days=match_id * 3)
            venue = rng.choice(VENUES)

            a_score_runs = rng.randint(120, 220)
            b_score_runs = rng.randint(120, 220)
            a_wickets = rng.randint(3, 10)
            b_wickets = rng.randint(3, 10)

            if a_score_runs > b_score_runs:
                result = f"{team_a} won by {10 - b_wickets} wickets"
            elif b_score_runs > a_score_runs:
                result = f"{team_b} won by {b_score_runs - a_score_runs} runs"
            else:
                result = "Match tied"

            # Pick player-of-the-match from either team
            team_players = [p["name"] for p in players if p["team"] in (team_a, team_b)]
            potm = rng.choice(team_players) if team_players else "Unknown"

            matches.append({
                "match_id": f"M{match_id:03d}",
                "date": match_date.isoformat(),
                "team_a": team_a,
                "team_b": team_b,
                "venue": venue,
                "result": result,
                "team_a_score": f"{a_score_runs}/{a_wickets} (20 ov)",
                "team_b_score": f"{b_score_runs}/{b_wickets} (20 ov)",
                "player_of_the_match": potm,
                "season": SEASON,
            })
            match_id += 1

    return matches


def _compute_standings(matches: list[dict]) -> list[dict]:
    """Derive league standings from match results."""
    stats: dict[str, dict] = {
        team: {"name": team, "matches_played": 0, "wins": 0, "losses": 0,
               "draws": 0, "points": 0, "net_run_rate": 0.0, "season": SEASON}
        for team in TEAMS
    }

    for m in matches:
        ta, tb = m["team_a"], m["team_b"]
        stats[ta]["matches_played"] += 1
        stats[tb]["matches_played"] += 1

        result: str = m["result"]
        if result == "Match tied":
            stats[ta]["draws"] += 1
            stats[tb]["draws"] += 1
            stats[ta]["points"] += 1
            stats[tb]["points"] += 1
        elif ta in result and "won" in result:
            stats[ta]["wins"] += 1
            stats[ta]["points"] += 2
            stats[tb]["losses"] += 1
        elif tb in result and "won" in result:
            stats[tb]["wins"] += 1
            stats[tb]["points"] += 2
            stats[ta]["losses"] += 1

    # Assign net run rate (simplified random for seeding purposes)
    rng = random.Random(42)
    for s in stats.values():
        s["net_run_rate"] = round(rng.uniform(-1.5, 2.0), 3)

    return sorted(stats.values(), key=lambda x: (-x["points"], -x["net_run_rate"]))


# ── Public API ──────────────────────────────────────────────────────────

def seed_database(db: Database, *, drop_existing: bool = True) -> dict[str, int]:
    """Populate the database with sample sports-league data.

    Returns a dict of ``{collection_name: document_count}`` inserted.
    """
    if drop_existing:
        for coll_name in ("players", "teams", "matches"):
            db.drop_collection(coll_name)
            logger.info("Dropped collection: %s", coll_name)

    players = _generate_players()
    matches = _generate_matches(players)
    standings = _compute_standings(matches)

    db["players"].insert_many(players)
    db["teams"].insert_many(standings)
    db["matches"].insert_many(matches)

    counts = {
        "players": len(players),
        "teams": len(standings),
        "matches": len(matches),
    }
    logger.info("Seeded database: %s", counts)
    return counts
