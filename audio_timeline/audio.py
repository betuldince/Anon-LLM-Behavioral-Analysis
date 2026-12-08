"""Extract an audio track from a video file using ffmpeg."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path


class AudioExtractionError(RuntimeError):
    """Raised when audio extraction fails."""


def ensure_ffmpeg() -> str:
    """Return the path to the ffmpeg binary or raise if it is missing."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        # frames.py also falls back to a macOS brew path; on Windows, winget
        # installs often land under LocalAppData but aren't always on PATH in
        # stale terminal sessions — probe common locations.
        candidates = []
        local = os.environ.get("LOCALAPPDATA", "")
        if local:
            winget = Path(local) / "Microsoft" / "WinGet" / "Packages"
            if winget.is_dir():
                candidates.extend(winget.glob("Gyan.FFmpeg*/ffmpeg-*/bin/ffmpeg.exe"))
        for c in candidates:
            if c.is_file():
                return str(c)
        raise AudioExtractionError(
            "ffmpeg was not found on your PATH. Install it first "
            "(macOS: `brew install ffmpeg`, Ubuntu: `sudo apt install ffmpeg`, "
            "Windows: `winget install Gyan.FFmpeg`)."
        )
    return ffmpeg


def ensure_ffprobe() -> str:
    """Return the path to the ffprobe binary or raise if it is missing."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            try:
                ffmpeg = ensure_ffmpeg()
            except AudioExtractionError:
                ffmpeg = None
        if ffmpeg:
            sibling = Path(ffmpeg).with_name(
                "ffprobe.exe" if os.name == "nt" else "ffprobe"
            )
            if sibling.is_file():
                return str(sibling)
        raise AudioExtractionError(
            "ffprobe was not found on your PATH. It ships with ffmpeg "
            "(macOS: `brew install ffmpeg`, Ubuntu: `sudo apt install ffmpeg`, "
            "Windows: `winget install Gyan.FFmpeg`)."
        )
    return ffprobe


def get_duration(media_path: Path) -> float:
    """Return the duration in seconds of a media file, via ffprobe.

    Works directly on the original video, so no audio extraction is needed for
    a dry-run cost estimate.
    """
    media_path = Path(media_path)
    if not media_path.exists():
        raise AudioExtractionError(f"File not found: {media_path}")

    ffprobe = ensure_ffprobe()
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(media_path),
    ]
    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        raise AudioExtractionError(
            f"ffprobe failed to read duration (exit code {result.returncode}).\n"
            f"{result.stderr.strip()}"
        )

    raw = result.stdout.strip()
    try:
        duration = float(raw)
    except ValueError as exc:
        raise AudioExtractionError(
            f"Could not parse duration from ffprobe output: {raw!r}"
        ) from exc

    if duration <= 0:
        raise AudioExtractionError(
            "ffprobe reported a non-positive duration; does the file contain "
            "media?"
        )
    return duration


def has_audio_stream(media_path: Path) -> bool:
    """Return True if the file contains at least one audio stream.

    Used to decide automatically whether to run audio analysis: if the video was
    exported without an audio track, we skip the (paid) audio model entirely and
    fall back to frames-only. Detection failures return True so we fall through
    to the normal extraction path (which degrades gracefully on its own).
    """
    media_path = Path(media_path)
    if not media_path.exists():
        return False
    try:
        ffprobe = ensure_ffprobe()
    except AudioExtractionError:
        return True  # can't probe -> let the normal path try and degrade
    cmd = [
        ffprobe, "-v", "error",
        "-select_streams", "a",
        "-show_entries", "stream=codec_type",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(media_path),
    ]
    try:
        result = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    except OSError:
        return True
    return "audio" in (result.stdout or "")


def extract_audio(video_path: Path, out_path: Path | None = None) -> Path:
    """Extract a mono 16 kHz WAV audio track from ``video_path``.

    Mono/16 kHz matches Gemini's recommended audio input and keeps the upload
    small. If ``out_path`` is not given, a temporary ``.wav`` file is created;
    the caller is responsible for deleting it.
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise AudioExtractionError(f"Video file not found: {video_path}")

    ffmpeg = ensure_ffmpeg()

    if out_path is None:
        # mkstemp opens the file. On Windows you CANNOT delete (or reliably
        # recreate) a path while that handle is still open — that is the
        # WinError 32 PermissionError we hit. Close first, then let ffmpeg
        # overwrite the empty placeholder with -y.
        fd, tmp_name = tempfile.mkstemp(suffix=".wav", prefix="audio_timeline_")
        os.close(fd)
        out_path = Path(tmp_name)
    else:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg,
        "-y",  # overwrite output if it exists
        "-i",
        str(video_path),
        "-vn",  # drop video
        "-ac",
        "1",  # mono
        "-ar",
        "16000",  # 16 kHz
        str(out_path),
    ]

    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    if result.returncode != 0:
        out_path.unlink(missing_ok=True)
        raise AudioExtractionError(
            f"ffmpeg failed to extract audio (exit code {result.returncode}).\n"
            f"{result.stderr.strip()}"
        )

    if not out_path.exists() or out_path.stat().st_size == 0:
        out_path.unlink(missing_ok=True)
        raise AudioExtractionError(
            "ffmpeg completed but produced no audio. Does the video have an "
            "audio track?"
        )

    return out_path
