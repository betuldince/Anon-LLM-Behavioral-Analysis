"""Data models for audio timeline events."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class EventType(str, Enum):
    """Whether an event is spoken language or an environmental sound."""

    SPEECH = "speech"
    SOUND = "sound"


class Event(BaseModel):
    """A single audible event on the timeline."""

    start: float = Field(
        ...,
        description="Start time of the event in seconds from the beginning of the audio.",
    )
    end: float | None = Field(
        default=None,
        description=(
            "End time in seconds for sustained events (e.g. ongoing crying). "
            "Null for instantaneous events like a single gunshot."
        ),
    )
    type: EventType = Field(
        ...,
        description="'speech' for spoken words, 'sound' for non-speech sounds.",
    )
    description: str = Field(
        ...,
        description=(
            "Description of the event. For speech, quote the spoken words and "
            "note the speaker if clear (e.g. a woman says \"find a place to hide\"). "
            "For sounds, briefly name the sound (e.g. gunshot, scream, crying)."
        ),
    )


class Timeline(BaseModel):
    """The full ordered list of events for a piece of audio."""

    events: list[Event] = Field(default_factory=list)
