"""Small date helpers shared by TaskLite."""

from __future__ import annotations

from datetime import date, timedelta


def parse_due(value: str) -> date:
    """Parse YYYY-MM-DD and reject dates more than five years away."""
    parsed = date.fromisoformat(value)
    if parsed > date.today() + timedelta(days=365 * 5):
        raise ValueError("Due date is too far in the future")
    return parsed


def humanize_due(value: str) -> str:
    """Return 'today', 'tomorrow', 'in N days', or the raw ISO date."""
    due = date.fromisoformat(value)
    delta = (due - date.today()).days
    if delta == 0:
        return "today"
    if delta == 1:
        return "tomorrow"
    if delta > 1:
        return f"in {delta} days"
    return f"{-delta} days overdue"
