"""Audio context provider: turns the `audio_timeline` package's speech/sound
timeline into `ContextEvent`s that merge into the frame stream.

Implements the `ContextProvider` protocol. `events()` extracts the audio track,
sends it to Gemini, and returns timestamped events on the SAME clock as the
frames (seconds from the start of the video). 
"""
import sys
from pathlib import Path
from typing import List

from .context import ContextEvent


class AudioProvider:
    """Frames-plus-audio provider backed by `audio_timeline` (Gemini)."""

    kind = "audio"

    def __init__(self, cfg):
        self.model = cfg.audio_model
        self.verbose = cfg.verbose
        self.last_timeline = None   # raw Timeline from the most recent run, or None

    def events(self, video_path: str, duration_s: float) -> List[ContextEvent]:
        try:
            from audio_timeline.audio import (AudioExtractionError, extract_audio,
                                              has_audio_stream)
            from audio_timeline.analyze import AnalysisError, analyze_audio
            from audio_timeline import pricing
        except ImportError as exc:
            self._warn(f"audio deps unavailable ({exc}); install google-genai "
                       "to enable audio")
            return []

        # Auto-detect: no audio track -> skip audio entirely (frames-only), so a
        # silent/audioless export never pays for a (pointless) audio model call.
        if not has_audio_stream(Path(video_path)):
            if self.verbose:
                print("[stage2] no audio track detected; running frames-only",
                      file=sys.stderr)
            return []

        audio_path = None
        try:
            from audio_timeline.audio import get_duration
            try:
                duration_s = float(duration_s) if duration_s else 0.0
            except (TypeError, ValueError):
                duration_s = 0.0
            if duration_s <= 0:
                duration_s = get_duration(Path(video_path))
            audio_path = extract_audio(Path(video_path))
            timeline, usage = analyze_audio(
                audio_path, model=self.model, duration_s=duration_s)
        except (AudioExtractionError, AnalysisError) as exc:
            self._warn(f"audio unavailable ({exc}); continuing frames-only")
            return []
        except Exception as exc:  # noqa: BLE001 - never let audio abort the run
            self._warn(f"audio failed ({type(exc).__name__}: {exc}); "
                       "continuing frames-only")
            return []
        finally:
            self._cleanup_audio(audio_path)

        self.last_timeline = timeline

        if self.verbose:
            from audio_timeline.format import to_text
            print(f"[stage2] audio timeline ({self.model}, {len(timeline.events)} "
                  "events):", file=sys.stderr)
            for line in to_text(timeline).splitlines():
                print(f"[stage2]   {line}", file=sys.stderr)
            if usage is not None:
                in_tok, out_tok = usage
                print("[stage2] " + pricing.render_actual(self.model, in_tok, out_tok),
                      file=sys.stderr)

        return [
            ContextEvent(t_seconds=ev.start, kind=self.kind,
                         text=ev.description, t_end=ev.end)
            for ev in timeline.events
        ]

    @staticmethod
    def _cleanup_audio(audio_path) -> None:
        """Best-effort delete of the extracted WAV (Windows can lock briefly)."""
        if audio_path is None:
            return
        try:
            Path(audio_path).unlink(missing_ok=True)
        except OSError:
            # Antivirus / Gemini upload handle — leave for OS temp cleanup.
            pass

    def _warn(self, msg: str) -> None:
        if self.verbose:
            print(f"[stage2] WARNING: {msg}", file=sys.stderr)
