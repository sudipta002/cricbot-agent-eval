"""MongoDB client singleton.

Provides a reusable ``Database`` handle so every module shares the same
connection pool without creating new clients on every call.
"""

from __future__ import annotations

import logging
from typing import Any

from mongomock import MongoClient
from pymongo.database import Database

from src.config import MongoConfig

logger = logging.getLogger(__name__)

_client: MongoClient | None = None
_database: Database | None = None


def get_database(config: MongoConfig | None = None) -> Database:
    """Return the MongoDB ``Database`` handle (lazy-initialised singleton).

    Parameters
    ----------
    config : MongoConfig, optional
        Override the default config.  Only the first call's config is used.
    """
    global _client, _database  # noqa: PLW0603

    if _database is not None:
        return _database

    if config is None:
        config = MongoConfig()

    logger.info("Connecting to MongoDB at %s / %s", config.uri, config.database)
    _client = MongoClient(config.uri, serverSelectionTimeoutMS=5_000)

    # Verify connectivity
    _client.admin.command("ping")
    logger.info("MongoDB connection established.")

    _database = _client[config.database]

    # Auto-seed the mock database if it's empty
    if "players" not in _database.list_collection_names() or _database["players"].count_documents({}) == 0:
        logger.info("Auto-seeding mock database...")
        from src.database.seeder import seed_database
        seed_database(_database, drop_existing=False)

    return _database


def reset_connection() -> None:
    """Tear down the singleton — mainly useful for tests."""
    global _client, _database  # noqa: PLW0603
    if _client is not None:
        _client.close()
    _client = None
    _database = None
