"""Render a :class:`Timeline` to human-readable text and structured JSON."""

from __future__ import annotations

import json

from .models import Event, Timeline


def _format_seconds(value: float) -> str:
    """Format a second value without a trailing ``.0`` for whole numbers."""
    if value == int(value):
        return str(int(value))
    return f"{value:.1f}"


def _format_timestamp(event: Event) -> str:
    """Return ``8s`` for instant events or ``14-18s`` for ranged events."""
    start = _format_seconds(event.start)
    if event.end is not None and event.end > event.start:
        end = _format_seconds(event.end)
        return f"{start}-{end}s"
    return f"{start}s"


def to_text(timeline: Timeline) -> str:
    """Render the timeline as lines like ``8s: gunshot``."""
    if not timeline.events:
        return "(no audible events detected)"
    lines = [f"{_format_timestamp(event)}: {event.description}" for event in timeline.events]
    return "\n".join(lines)


def to_json(timeline: Timeline, indent: int = 2) -> str:
    """Render the timeline as pretty-printed JSON."""
    return json.dumps(timeline.model_dump(mode="json"), indent=indent, ensure_ascii=False)
