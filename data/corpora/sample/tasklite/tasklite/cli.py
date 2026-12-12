"""Command-line interface for TaskLite."""

from __future__ import annotations

import argparse
import sys

from tasklite.manager import TaskManager
from tasklite.storage import TaskStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tasklite", description="Minimal task manager")
    parser.add_argument("--store", default="tasks.json", help="Path to the JSON store")
    sub = parser.add_subparsers(dest="command", required=True)

    add = sub.add_parser("add", help="Add a task")
    add.add_argument("title")
    add.add_argument("--due", default=None, help="Due date in YYYY-MM-DD format")
    add.add_argument("--tag", action="append", default=[])

    listing = sub.add_parser("list", help="List tasks")
    listing.add_argument(
        "--status", choices=["open", "done", "overdue", "all"], default="open"
    )

    complete = sub.add_parser("complete", help="Mark a task as done")
    complete.add_argument("id", type=int)

    delete = sub.add_parser("delete", help="Delete a task")
    delete.add_argument("id", type=int)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manager = TaskManager(TaskStore(args.store))

    try:
        if args.command == "add":
            task = manager.add(args.title, due=args.due, tags=args.tag)
            print(f"Added task {task.id}: {task.title}")
        elif args.command == "list":
            tasks = manager.list(args.status)
            if not tasks:
                print("No tasks.")
            for task in tasks:
                marker = "x" if task.done else " "
                due = f" (due {task.due})" if task.due else ""
                warning = " [overdue]" if task.is_overdue() else ""
                print(f"[{marker}] {task.id}. {task.title}{due}{warning}")
        elif args.command == "complete":
            task = manager.complete(args.id)
            print(f"Completed task {task.id}: {task.title}")
        elif args.command == "delete":
            manager.delete(args.id)
            print(f"Deleted task {args.id}")
    except (KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
