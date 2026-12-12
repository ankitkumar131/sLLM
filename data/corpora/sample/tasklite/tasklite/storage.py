"""JSON persistence for TaskLite with atomic writes."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from tasklite.models import Task


class TaskStore:
    """Loads and saves tasks as a JSON document.

    Writes go to a temporary file in the same directory, which is then renamed
    over the target. On POSIX and Windows, os.replace is atomic, so a crash can
    never leave a half-written tasks.json behind.
    """

    def __init__(self, path: str | Path = "tasks.json"):
        self.path = Path(path)

    def load(self) -> list[Task]:
        if not self.path.exists():
            return []
        with self.path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return [Task.from_dict(item) for item in payload.get("tasks", [])]

    def save(self, tasks: list[Task]) -> None:
        payload = {"version": 1, "tasks": [task.to_dict() for task in tasks]}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(
            prefix=".tasks-", suffix=".json", dir=str(self.path.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
                handle.write("\n")
            os.replace(temporary, self.path)
        except Exception:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise
