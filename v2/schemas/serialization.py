"""
Lightweight JSON serialization helpers for artifacts.

All artifacts are persisted as plain JSON files in the job workspace.
This keeps everything file-driven and auditable — no database required.
"""

from __future__ import annotations

import dataclasses
import json
from enum import Enum
from pathlib import Path
from typing import Any


def _serialize(obj: Any) -> Any:
    """Recursively convert dataclass / enum trees to JSON-serializable dicts."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {k: _serialize(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, list):
        return [_serialize(i) for i in obj]
    if isinstance(obj, dict):
        return {k: _serialize(v) for k, v in obj.items()}
    return obj


def save_artifact(artifact: Any, path: Path) -> Path:
    """Serialize a dataclass artifact to JSON and write to *path*."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = _serialize(artifact)
    path.write_text(json.dumps(data, indent=2) + "\n")
    return path


def load_json(path: Path) -> dict | list:
    """Read a JSON artifact file. Returns the parsed data."""
    return json.loads(Path(path).read_text())
