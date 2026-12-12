"""Task operations: add, list, complete, delete, filter."""

from __future__ import annotations

from datetime import date

from tasklite.models import Task
from tasklite.storage import TaskStore


class TaskManager:
    """High-level task operations backed by TaskStore.

    The manager owns the in-memory list and writes after every mutation so the
    JSON file stays consistent even if the process exits unexpectedly.
    """

    def __init__(self, store: TaskStore):
        self.store = store
        self.tasks: list[Task] = store.load()

    def add(self, title: str, due: str | None = None, tags: list[str] | None = None) -> Task:
        title = title.strip()
        if not title:
            raise ValueError("Task title cannot be empty")
        if due:
            date.fromisoformat(due)  # validate early; raises ValueError
        next_id = max((task.id for task in self.tasks), default=0) + 1
        task = Task(id=next_id, title=title, due=due, tags=tags or [])
        self.tasks.append(task)
        self._persist()
        return task

    def list(self, status: str = "open") -> list[Task]:
        """Filter by status: open, done, overdue, or all."""
        if status == "all":
            return list(self.tasks)
        if status == "done":
            return [task for task in self.tasks if task.done]
        if status == "overdue":
            return [task for task in self.tasks if task.is_overdue()]
        return [task for task in self.tasks if not task.done]

    def complete(self, task_id: int) -> Task:
        task = self._get(task_id)
        task.done = True
        self._persist()
        return task

    def delete(self, task_id: int) -> None:
        task = self._get(task_id)
        self.tasks.remove(task)
        self._persist()

    def _get(self, task_id: int) -> Task:
        for task in self.tasks:
            if task.id == task_id:
                return task
        raise KeyError(f"No task with id {task_id}")

    def _persist(self) -> None:
        self.store.save(self.tasks)
