"""Frame sampling: probe a video, then sample + resize frames with ffmpeg.

 
"""
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass

from PIL import Image


def _bin(name: str) -> str:
    return shutil.which(name) or f"/opt/homebrew/bin/{name}"


FFMPEG = _bin("ffmpeg")
FFPROBE = _bin("ffprobe")


@dataclass
class Frame:
    index: int          # position in the kept/sampled sequence
    t_seconds: float    # timestamp in the source video
    image: Image.Image  # RGB, already resized to <= long_edge


def probe(path: str) -> dict:
    """Return {width, height, duration, fps} via ffprobe."""
    cmd = [
        FFPROBE, "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,nb_frames",
        "-show_entries", "format=duration",
        "-of", "json", path,
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    data = json.loads(out)
    stream = data["streams"][0]
    fmt = data.get("format", {})
    w, h = int(stream["width"]), int(stream["height"])
    num, den = (stream.get("r_frame_rate") or "0/1").split("/")
    fps = float(num) / float(den) if float(den) else 0.0
    dur = float(fmt["duration"]) if fmt.get("duration") else 0.0
    if dur <= 0 and fps and stream.get("nb_frames"):
        dur = int(stream["nb_frames"]) / fps
    return {"width": w, "height": h, "duration": dur, "fps": fps}


def _target_dims(w: int, h: int, long_edge: int) -> tuple:
    """Resize so the long edge <= long_edge (never upscale); keep dims even."""
    scale = min(1.0, long_edge / float(max(w, h)))
    tw = max(2, int(round(w * scale)) // 2 * 2)
    th = max(2, int(round(h * scale)) // 2 * 2)
    return tw, th


def sample(path: str, fps: float, long_edge: int, scratch_base: str = None,
           start_s: float = None, end_s: float = None) -> tuple:
    """Sample the video at `fps`, resizing the long edge to `long_edge`.

    Returns (frames, meta). Rate reduction and resize both happen inside a
    single ffmpeg pass so full-resolution frames are never decoded in Python.

    When `start_s`/`end_s` are given, only that time window is sampled (used by
    the zoom pass to re-attend a short span at a higher fps). Frame timestamps
    are offset so they stay on the video's absolute clock: the i-th emitted
    frame is labeled t = start_s + i / fps.
    """
    meta = probe(path)
    tw, th = _target_dims(meta["width"], meta["height"], long_edge)
    tmpdir = tempfile.mkdtemp(prefix="vidframes_", dir=scratch_base)
    try:
        vf = f"fps={fps},scale={tw}:{th}:flags=area"
        pattern = os.path.join(tmpdir, "f_%05d.jpg")
        # Input seeking (-ss before -i) is fast; -t bounds the window length.
        trim, offset = [], 0.0
        if start_s is not None:
            trim += ["-ss", f"{max(0.0, float(start_s)):.3f}"]
            offset = max(0.0, float(start_s))
            if end_s is not None and end_s > start_s:
                trim += ["-t", f"{float(end_s) - float(start_s):.3f}"]
        subprocess.run(
            [FFMPEG, "-v", "error", *trim, "-i", path, "-vf", vf, "-q:v", "2", pattern],
            check=True,
        )
        files = sorted(f for f in os.listdir(tmpdir) if f.endswith(".jpg"))
        frames = []
        for i, fn in enumerate(files):
            with Image.open(os.path.join(tmpdir, fn)) as im:
                img = im.convert("RGB")
                img.load()
            frames.append(Frame(index=i, t_seconds=offset + i / float(fps), image=img))
        return frames, meta
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
