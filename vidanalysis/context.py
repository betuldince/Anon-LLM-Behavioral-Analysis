"""Pluggable context providers.
 
"""
from dataclasses import dataclass
from typing import List, Protocol, runtime_checkable


@dataclass
class ContextEvent:
    t_seconds: float          # start time (seconds from video start; shared clock)
    kind: str                 # e.g. "audio", "game_event"
    text: str
    t_end: float | None = None  # end time for sustained events; None if instantaneous


@runtime_checkable
class ContextProvider(Protocol):
    def events(self, video_path: str, duration_s: float) -> List[ContextEvent]:
        ...


class FramesOnlyProvider:
    """Default no-op provider — the tool reasons purely from frames."""

    def events(self, video_path: str, duration_s: float) -> List[ContextEvent]:
        return []
