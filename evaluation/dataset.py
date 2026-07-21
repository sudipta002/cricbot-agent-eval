"""Golden dataset loader.

Loads the 25-item evaluation dataset and provides utilities for
dynamic gold-answer generation from the live database.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pymongo.database import Database

_DATASET_PATH = Path(__file__).parent / "golden_dataset.json"


@dataclass
class DatasetItem:
    """A single evaluation question with its expected behaviour."""

    id: str
    category: str  # happy_path | ambiguous | adversarial | edge_case
    question: str
    expected_tool: str | None
    expected_args: dict[str, Any]
    gold_query: dict[str, Any] | None
    answer_type: str
    expected_behavior: str = ""


def load_dataset(path: Path | None = None) -> list[DatasetItem]:
    """Load the golden dataset from JSON.

    Parameters
    ----------
    path : Path, optional
        Override the default dataset file location.
    """
    p = path or _DATASET_PATH
    raw = json.loads(p.read_text())
    items: list[DatasetItem] = []
    for entry in raw:
        items.append(DatasetItem(
            id=entry["id"],
            category=entry["category"],
            question=entry["question"],
            expected_tool=entry.get("expected_tool"),
            expected_args=entry.get("expected_args", {}),
            gold_query=entry.get("gold_query"),
            answer_type=entry.get("answer_type", ""),
            expected_behavior=entry.get("expected_behavior", ""),
        ))
    return items


def generate_gold_answer(item: DatasetItem, db: Database) -> Any:
    """Dynamically generate the gold answer by querying the database.

    Instead of hardcoding expected answers, we run the gold_query against
    the live database so the evaluation stays accurate even if the seed
    data changes.
    """
    if item.gold_query is None:
        return None  # Ambiguous / adversarial — no DB answer expected

    gq = item.gold_query

    # Aggregation pipeline queries
    if "aggregate" in gq:
        results = list(db[gq["collection"]].aggregate(gq["aggregate"]))
        for doc in results:
            doc.pop("_id", None)
        return results

    # Standard find queries
    collection = db[gq["collection"]]
    query_filter = gq.get("filter", {})
    projection = {f: 1 for f in gq.get("fields", [])}
    projection["_id"] = 0

    cursor = collection.find(query_filter, projection)

    if sort := gq.get("sort"):
        sort_list = [(k, v) for k, v in sort.items()]
        cursor = cursor.sort(sort_list)

    if limit := gq.get("limit"):
        cursor = cursor.limit(limit)

    results = list(cursor)

    if not results:
        return None
    if len(results) == 1:
        return results[0]
    return results
