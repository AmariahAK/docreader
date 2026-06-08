"""Loading of the reference document corpus from local JSON."""

from __future__ import annotations

import json
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "documents.json"


def load_documents(path: Path = DATA_PATH) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)
