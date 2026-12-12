"""Domain models for TaskLite."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime


@dataclass
class Task:
    """A single task.

    Attributes:
        id: Stable numeric identifier assigned by TaskManager.
        title: Short human-readable description.
        due: Optional due date; dates are stored as ISO strings.
        done: Whether the task has been completed.
        created_at: ISO timestamp of creation.
        tags: Free-form labels for grouping.
    """

    id: int
    title: str
    due: str | None = None
    done: bool = False
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "due": self.due,
            "done": self.done,
            "created_at": self.created_at,
            "tags": list(self.tags),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "Task":
        return cls(
            id=int(payload["id"]),
            title=str(payload["title"]),
            due=payload.get("due"),
            done=bool(payload.get("done", False)),
            created_at=payload.get("created_at") or datetime.now().isoformat(timespec="seconds"),
            tags=list(payload.get("tags") or []),
        )

    def is_overdue(self, today: date | None = None) -> bool:
        """Return True when the task is open and its due date is in the past."""
        if self.done or not self.due:
            return False
        today = today or date.today()
        return date.fromisoformat(self.due) < today
