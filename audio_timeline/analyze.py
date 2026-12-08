"""Analyze an audio file with Google Gemini to build an event timeline."""

from __future__ import annotations

import math
import os
import struct
import sys
import time
import wave
from pathlib import Path

from .models import Timeline

DEFAULT_MODEL = "gemini-3.5-flash"

PROMPT_BASE = """\
You are an audio analyst. Listen to the entire audio track and produce a
chronological timeline of every distinct audible event.

For each event provide:
- start: the time in seconds (from the start of the audio) when it begins.
- end: the time in seconds when it ends, for sustained events such as ongoing
  crying, music, or background noise. Use null for near-instantaneous events
  like a single gunshot or a short scream.
- type: "speech" if it is spoken words, "sound" for any non-speech sound.
- description: for speech, quote the words spoken and note the speaker if it is
  clear (for example: a woman's voice says "find a place to hide"). For sounds,
  briefly name the sound (for example: gunshot, scream, background crying,
  footsteps, door slam).

CRITICAL TIMESTAMP RULES:
- Timestamps are ABSOLUTE seconds from the first sample of this audio file.
  t=0 is the very beginning of the file, even if that span is silence.
- NEVER rebase the clock so that the first loud event becomes t≈0.
- Quiet leading audio still occupies real time on the clock.
- Every start/end must fall inside [0, AUDIO_DURATION_SECONDS].
- Do not invent events that are not present in the audio.
- List events in chronological order by start time.
- Report overlapping events as separate entries.
- Only report non-speech sounds you are reasonably confident about.
"""


class AnalysisError(RuntimeError):
    """Raised when the Gemini analysis fails."""


def _get_client():
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise AnalysisError(
            "The 'google-genai' package is not installed. Run "
            "`pip install -r requirements.txt`."
        ) from exc

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise AnalysisError(
            "No API key found. Set the GEMINI_API_KEY environment variable "
            "(get a key at https://aistudio.google.com/apikey)."
        )
    # Cap retries so quota/billing errors surface promptly instead of hanging
    # for ~a minute on the SDK's default 5-attempt exponential backoff.
    http_options = types.HttpOptions(
        retry_options=types.HttpRetryOptions(attempts=2)
    )
    return genai.Client(api_key=api_key, http_options=http_options)


def _translate_api_error(exc: Exception) -> AnalysisError:
    """Convert a Gemini API error into a clearer :class:`AnalysisError`."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    message = str(getattr(exc, "message", "") or exc)
    if code == 429 or "RESOURCE_EXHAUSTED" in message:
        if "credit" in message.lower() or "billing" in message.lower():
            return AnalysisError(
                "Gemini rejected the request: your billing credits are "
                "depleted. Add credits or enable billing at "
                "https://ai.studio/projects, then try again."
            )
        return AnalysisError(
            "Gemini quota/rate limit hit (HTTP 429). On the free tier, wait a "
            "minute and retry; otherwise check your quota and billing at "
            "https://ai.studio/projects."
        )
    if code in (401, 403):
        return AnalysisError(
            "Gemini rejected your API key (HTTP {}). Check that GEMINI_API_KEY "
            "is valid and has access to the model.".format(code)
        )
    return AnalysisError(f"Gemini request failed: {message}")


def _wait_until_active(client, file, timeout: float = 120.0, interval: float = 1.0):
    """Poll an uploaded file until it becomes ACTIVE (or fails/times out)."""
    deadline = time.time() + timeout
    current = file
    while True:
        state = getattr(current.state, "name", str(current.state))
        if state == "ACTIVE":
            return current
        if state == "FAILED":
            raise AnalysisError("Gemini failed to process the uploaded audio file.")
        if time.time() > deadline:
            raise AnalysisError(
                "Timed out waiting for the uploaded audio to become ready."
            )
        time.sleep(interval)
        current = client.files.get(name=current.name)


def _extract_usage(response) -> tuple[int, int] | None:
    """Return (input_tokens, output_tokens) from a response, if available."""
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return None
    input_tokens = getattr(usage, "prompt_token_count", None)
    output_tokens = getattr(usage, "candidates_token_count", None)
    # Thinking tokens, when present, are billed as output.
    thoughts = getattr(usage, "thoughts_token_count", None) or 0
    if input_tokens is None or output_tokens is None:
        return None
    return int(input_tokens), int(output_tokens) + int(thoughts)


def wav_duration_seconds(audio_path: Path) -> float:
    """Duration of a WAV file from its header."""
    with wave.open(str(audio_path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def loud_onset_seconds(audio_path: Path, threshold: float = 0.15,
                       window_s: float = 0.025) -> float | None:
    """Return first time (s) where short-window RMS exceeds ``threshold``.

    Used as an acoustic landmark so Gemini is not free to rebase the first
    loud event (gunshot, scream, etc.) onto t≈0 when leading silence exists.
    """
    with wave.open(str(audio_path), "rb") as w:
        if w.getsampwidth() != 2 or w.getnchannels() != 1:
            return None
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
    samples = struct.unpack("<" + "h" * (len(raw) // 2), raw)
    win = max(1, int(sr * window_s))
    for i in range(0, len(samples) - win, win):
        chunk = samples[i:i + win]
        rms = math.sqrt(sum(x * x for x in chunk) / len(chunk)) / 32768.0
        if rms >= threshold:
            return i / float(sr)
    return None


def _build_prompt(duration_s: float, onset_s: float | None) -> str:
    parts = [
        PROMPT_BASE.replace("AUDIO_DURATION_SECONDS", f"{duration_s:.2f}"),
        f"\nAUDIO_DURATION_SECONDS = {duration_s:.2f}.",
    ]
    if onset_s is not None and onset_s >= 1.0:
        parts.append(
            f"\nACOUSTIC LANDMARK: independent energy analysis found the first "
            f"high-amplitude burst (typically a loud sound such as a gunshot) "
            f"at approximately t={onset_s:.2f}s. The FIRST loud / violent / "
            f"shouted event in your timeline MUST be near that landmark "
            f"(within ~1s), not near t=0. Treat [0, {onset_s:.2f}s) as quiet "
            f"or ambient unless a clearly audible quieter event is present."
        )
    return "".join(parts)


def timeline_clock_looks_wrong(timeline: Timeline, duration_s: float,
                               onset_s: float | None) -> str | None:
    """Return a reason string if the timeline's clock looks broken, else None."""
    if not timeline.events:
        return None
    starts = [float(e.start) for e in timeline.events]
    ends = [float(e.end) for e in timeline.events if e.end is not None]
    first = min(starts)
    last = max(starts + ends)

    # Events wholly outside the audio file.
    if first < -0.5 or last > duration_s + 2.0:
        return (f"events spill outside audio duration "
                f"(first={first:.2f}, last={last:.2f}, dur={duration_s:.2f})")

    # Classic Developer-API failure: compressed near t=0 while a real loud
    # onset exists several seconds later.
    if onset_s is not None and onset_s >= 2.0 and first < 1.0:
        return (f"first event at t={first:.2f}s but loud onset is ~{onset_s:.2f}s "
                f"(likely rebased to zero)")

    # Timeline covers a tiny fraction of a long file while claiming early start.
    if duration_s >= 20 and last < max(5.0, 0.25 * duration_s) and first < 1.0:
        return (f"timeline compressed into [0, {last:.1f}s] of a "
                f"{duration_s:.1f}s file")
    return None


def _clamp_timeline(timeline: Timeline, duration_s: float) -> Timeline:
    """Drop / clip events to [0, duration_s]."""
    kept = []
    for e in timeline.events:
        start = max(0.0, float(e.start))
        if start > duration_s:
            continue
        end = e.end
        if end is not None:
            end = min(float(end), duration_s)
            if end < start:
                end = None
        kept.append(e.model_copy(update={"start": start, "end": end}))
    timeline.events = kept
    timeline.events.sort(key=lambda e: e.start)
    return timeline


def _parse_response(response) -> Timeline:
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, Timeline):
        return parsed
    raw = getattr(response, "text", None)
    if not raw:
        raise AnalysisError("Gemini returned an empty response.")
    try:
        return Timeline.model_validate_json(raw)
    except Exception as exc:
        raise AnalysisError(
            f"Could not parse Gemini response as a timeline: {exc}\n"
            f"Raw response:\n{raw}"
        ) from exc


def _generate_timeline(client, uploaded, model: str, prompt: str) -> tuple:
    from google.genai import types
    from google.genai import errors as genai_errors

    config_kwargs = dict(
        response_mime_type="application/json",
        response_schema=Timeline,
    )
    # audio_timestamp is only accepted in Vertex AI mode; the Developer API
    # (AI Studio key) rejects it. Timestamps still come from the prompt/schema.
    if getattr(client, "vertexai", False):
        config_kwargs["audio_timestamp"] = True

    config = types.GenerateContentConfig(**config_kwargs)
    try:
        response = client.models.generate_content(
            model=model,
            contents=[prompt, uploaded],
            config=config,
        )
    except genai_errors.APIError as exc:
        raise _translate_api_error(exc) from exc
    return _parse_response(response), _extract_usage(response)


def analyze_audio(
    audio_path: Path, model: str = DEFAULT_MODEL,
    duration_s: float | None = None,
) -> tuple[Timeline, tuple[int, int] | None]:
    """Upload ``audio_path`` to Gemini and return a parsed :class:`Timeline`.

    Returns a tuple of ``(timeline, usage)`` where ``usage`` is
    ``(input_tokens, output_tokens)`` if the response reported it, else None.

    Pass ``duration_s`` when known (video duration); otherwise it is read from
    the WAV header. A local loud-onset landmark is included in the prompt so
    the model cannot quietly rebase the first gunshot/yell onto t≈0. If the
    returned clock still looks wrong, one retry is issued with a corrective
    prompt.
    """
    from google.genai import errors as genai_errors

    client = _get_client()
    audio_path = Path(audio_path)

    if duration_s is None or duration_s <= 0:
        duration_s = wav_duration_seconds(audio_path)
    onset_s = loud_onset_seconds(audio_path)
    prompt = _build_prompt(duration_s, onset_s)

    try:
        uploaded = client.files.upload(file=str(audio_path))
    except genai_errors.APIError as exc:
        raise _translate_api_error(exc) from exc
    uploaded = _wait_until_active(client, uploaded)

    usage_total = None
    try:
        timeline, usage = _generate_timeline(client, uploaded, model, prompt)
        usage_total = usage
        reason = timeline_clock_looks_wrong(timeline, duration_s, onset_s)
        if reason:
            print(f"[audio] WARNING: bad timeline clock ({reason}); retrying "
                  f"with corrective prompt", file=sys.stderr)
            retry_prompt = (
                prompt
                + "\n\nYOUR PREVIOUS TIMESTAMPS WERE WRONG (rebased/compressed). "
                + "Redo the entire timeline with ABSOLUTE timestamps only. "
                + (f"The first loud event must be near t={onset_s:.2f}s. "
                   if onset_s is not None else "")
            )
            timeline, usage2 = _generate_timeline(
                client, uploaded, model, retry_prompt)
            if usage2 and usage_total:
                usage_total = (usage_total[0] + usage2[0],
                               usage_total[1] + usage2[1])
            elif usage2:
                usage_total = usage2
            reason2 = timeline_clock_looks_wrong(timeline, duration_s, onset_s)
            if reason2:
                print(f"[audio] WARNING: timeline still suspicious after retry "
                      f"({reason2})", file=sys.stderr)
    finally:
        try:
            client.files.delete(name=uploaded.name)
        except Exception:
            pass

    timeline = _clamp_timeline(timeline, duration_s)
    timeline.events.sort(key=lambda e: e.start)
    return timeline, usage_total
