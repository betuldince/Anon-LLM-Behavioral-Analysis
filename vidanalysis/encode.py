"""JPEG re-encode + base64 wrapping into Claude image content blocks.
 
"""
import base64
import io


def to_jpeg_b64(image, quality: int) -> str:
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=quality)
    return base64.standard_b64encode(buf.getvalue()).decode("ascii")


def image_block(b64: str) -> dict:
    return {"type": "image",
            "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}}


def keyframe_blocks(frames, quality: int) -> list:
    """Label + image blocks for a small set of grounding keyframes."""
    blocks = []
    for f in frames:
        blocks.append({"type": "text", "text": f"Keyframe t={f.t_seconds:.1f}s"})
        blocks.append(image_block(to_jpeg_b64(f.image, quality)))
    return blocks


def estimate_image_tokens(frames) -> int:
    """Anthropic's estimate: tokens ~= (width * height) / 750 per image."""
    return sum(int(f.image.width * f.image.height / 750) for f in frames)
