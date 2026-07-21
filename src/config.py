"""Centralized configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Load .env from project root (two levels up from src/config.py)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_PROJECT_ROOT / ".env")

_SETTINGS_CACHE: Settings | None = None

@dataclass(frozen=True)
class NGCConfig:
    """NVIDIA NGC LLM inference settings."""

    api_key: str = field(repr=False, default_factory=lambda: os.getenv("NGC_API_KEY", ""))
    model: str = field(default_factory=lambda: os.getenv("NGC_MODEL", "meta/llama-3.1-70b-instruct"))
    base_url: str = field(
        default_factory=lambda: os.getenv("NGC_BASE_URL", "https://integrate.api.nvidia.com/v1")
    )
    temperature: float = field(
        default_factory=lambda: float(os.getenv("AGENT_TEMPERATURE", "0.1"))
    )

    def validate(self) -> None:
        """Fail fast if the API key is missing."""
        if not self.api_key:
            raise EnvironmentError(
                "NGC_API_KEY is not set. "
                "Export it or add it to your .env file. "
                "See .env.example for the template."
            )


@dataclass(frozen=True)
class MongoConfig:
    """MongoDB connection settings."""

    uri: str = field(default_factory=lambda: os.getenv("MONGODB_URI", "mongodb://localhost:27017"))
    database: str = field(default_factory=lambda: os.getenv("MONGODB_DATABASE", "sports_league"))


@dataclass(frozen=True)
class AgentConfig:
    """Agent behaviour settings."""

    max_iterations: int = field(
        default_factory=lambda: int(os.getenv("AGENT_MAX_ITERATIONS", "10"))
    )


@dataclass(frozen=True)
class EvalConfig:
    """Evaluation harness settings."""

    runs_per_question: int = field(
        default_factory=lambda: int(os.getenv("EVAL_RUNS_PER_QUESTION", "3"))
    )


@dataclass(frozen=True)
class Settings:
    """Aggregate settings object — single source of truth."""

    ngc: NGCConfig = field(default_factory=NGCConfig)
    mongo: MongoConfig = field(default_factory=MongoConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)


def get_settings() -> Settings:
    """Return a fully-initialised Settings instance."""
    global _SETTINGS_CACHE
    if _SETTINGS_CACHE is None:
        _SETTINGS_CACHE = Settings()
    return _SETTINGS_CACHE
