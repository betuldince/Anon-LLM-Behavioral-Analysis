"""Command-line entry point for the audio event timeline tool."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import pricing
from .analyze import DEFAULT_MODEL, PROMPT, AnalysisError, analyze_audio
from .audio import AudioExtractionError, extract_audio, get_duration
from .format import to_json, to_text


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="audio_timeline",
        description=(
            "Extract the audio from a video and generate a timestamped timeline "
            "of what happens (speech + non-speech sounds) using Google Gemini."
        ),
    )
    parser.add_argument("video", type=Path, help="Path to the input video file.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory to write timeline.txt and timeline.json "
        "(default: the video's directory).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Gemini model to use (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--keep-audio",
        action="store_true",
        help="Keep the extracted audio file instead of deleting it.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Estimate token usage and cost, then exit without calling Gemini.",
    )
    parser.add_argument(
        "--assumed-output-tokens",
        type=int,
        default=1500,
        help="Assumed number of output tokens used for cost estimation "
        "(default: 1500).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    video_path: Path = args.video

    if args.dry_run:
        try:
            duration = get_duration(video_path)
        except AudioExtractionError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        estimate = pricing.estimate_cost(
            model=args.model,
            duration_seconds=duration,
            prompt_tokens=pricing.estimate_prompt_tokens(PROMPT),
            assumed_output_tokens=args.assumed_output_tokens,
        )
        print(pricing.render_estimate(estimate, video_path.name))
        return 0

    out_dir: Path = args.out_dir or video_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    audio_path = None
    try:
        print("Extracting audio...", file=sys.stderr)
        audio_path = extract_audio(video_path)

        print("Analyzing audio with Gemini (this may take a moment)...", file=sys.stderr)
        timeline, usage = analyze_audio(audio_path, model=args.model)
    except (AudioExtractionError, AnalysisError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        if audio_path is not None and not args.keep_audio:
            audio_path.unlink(missing_ok=True)
        elif audio_path is not None and args.keep_audio:
            print(f"Kept extracted audio at: {audio_path}", file=sys.stderr)

    text_output = to_text(timeline)
    json_output = to_json(timeline)

    txt_path = out_dir / "timeline.txt"
    json_path = out_dir / "timeline.json"
    txt_path.write_text(text_output + "\n", encoding="utf-8")
    json_path.write_text(json_output + "\n", encoding="utf-8")

    print()
    print(text_output)
    print()
    print(f"Wrote {txt_path}", file=sys.stderr)
    print(f"Wrote {json_path}", file=sys.stderr)
    if usage is not None:
        input_tokens, output_tokens = usage
        print(
            pricing.render_actual(args.model, input_tokens, output_tokens),
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
