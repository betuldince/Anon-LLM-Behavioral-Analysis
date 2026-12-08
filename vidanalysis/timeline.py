"""Merge frames and context events into one time-ordered stream and render it
into Claude content blocks (frame = label + image; event = text line).
 
"""
from .context import ContextEvent
from .encode import image_block, to_jpeg_b64
from .frames import Frame


def build_timeline(frames, events):
    """Return frames + events sorted by start timestamp (stable on ties).

    Frames sort before events at an equal timestamp, so an event renders just
    after the frame at its start time.
    """
    items = list(frames) + list(events)
    items.sort(key=lambda x: (x.t_seconds, 0 if isinstance(x, Frame) else 1))
    return items


def event_time_label(ev: ContextEvent) -> str:
    """`12.0-14.3s` for a ranged event, `~t=12.0s` for an instantaneous one."""
    if ev.t_end is not None and ev.t_end > ev.t_seconds:
        return f"{ev.t_seconds:.1f}-{ev.t_end:.1f}s"
    return f"~t={ev.t_seconds:.1f}s"


def render_blocks(items, quality: int, frame_label: str = "t") -> list:
    """Render a list of Frame / ContextEvent items into content blocks.

    `frame_label` prefixes frame timestamps ("t" for the sampled stream,
    "Keyframe t" for the grounding keyframes at the synthesis step).
    """
    blocks = []
    for it in items:
        if isinstance(it, Frame):
            blocks.append({"type": "text", "text": f"{frame_label}={it.t_seconds:.1f}s"})
            blocks.append(image_block(to_jpeg_b64(it.image, quality)))
        elif isinstance(it, ContextEvent):
            blocks.append({"type": "text",
                           "text": f"[{it.kind} {event_time_label(it)}] {it.text}"})
    return blocks
