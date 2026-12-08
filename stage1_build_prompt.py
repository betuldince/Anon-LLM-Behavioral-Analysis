#!/usr/bin/env python3
"""Stage 1 CLI: reverse-engineer a reusable analysis prompt.

Experiment mode (recommended):
  python stage1_build_prompt.py --experiment experiment-1 --goal "..."
    Reads input/*.mov (representative videos), input/*.txt (examples; excludes
    guidance*.txt and goal.txt), input/guidance.txt (optional), and
    input/goal.txt (optional goal). Writes experiment-1/analysis_prompt.json.

Explicit mode:
  python stage1_build_prompt.py --video a.mov [b.mov ...] \
      --examples a.txt [b.txt ...] --goal "..." [--guidance g.txt] --out out.json
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vidanalysis import Config, build_prompt  # noqa: E402
from vidanalysis.experiments import Experiment  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Build a reusable analysis prompt (Stage 1).")
    ap.add_argument("--experiment", help="experiment folder (uses input/ by convention)")
    ap.add_argument("--video", nargs="+", help="representative video(s) (explicit mode)")
    ap.add_argument("--examples", nargs="+", help="example-analysis text files (explicit mode)")
    ap.add_argument("--goal", help="one-line statement of what to analyze")
    ap.add_argument("--guidance", help="text file: what to focus on / what matters / what to ignore")
    ap.add_argument("--out", help="artifact output path")
    ap.add_argument("--dry-run", action="store_true",
                    help="sample input videos + estimate cost; no API calls, no artifact written")
    # overrides
    ap.add_argument("--stage1-fps", type=float)
    ap.add_argument("--stage1-model")
    ap.add_argument("--long-edge", type=int)
    ap.add_argument("--observer-model")
    ap.add_argument("--synth-model")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    cfg = Config().merged(
        stage1_fps=args.stage1_fps, stage1_model=args.stage1_model,
        long_edge=args.long_edge, observer_model=args.observer_model,
        synth_model=args.synth_model, verbose=False if args.quiet else None,
    )

    if args.experiment:
        exp = Experiment(args.experiment)
        videos = args.video or exp.input_videos()
        examples = args.examples or exp.example_texts()
        goal = args.goal or exp.goal()
        guidance = _read(args.guidance) if args.guidance else exp.guidance()
        out = args.out or exp.artifact
        if not videos:
            sys.exit(f"ERROR: no videos found in {exp.input_dir}")
        if not args.dry_run and not examples:
            sys.exit(f"ERROR: no example .txt files found in {exp.input_dir}")
        if not args.dry_run and not goal:
            sys.exit("ERROR: provide --goal, or put a one-liner in input/goal.txt")
    else:
        if not args.video:
            sys.exit("ERROR: without --experiment, --video is required.")
        if not args.dry_run and not (args.examples and args.goal):
            sys.exit("ERROR: --examples and --goal are required (unless --dry-run).")
        videos = args.video
        examples = args.examples or []
        goal = args.goal or ""
        guidance = _read(args.guidance) if args.guidance else ""
        out = args.out or "analysis_prompt.json"

    try:
        build_prompt(videos, examples, goal, cfg, out, guidance=guidance,
                     dry_run=args.dry_run)
    except Exception as exc:  # noqa: BLE001
        _fail(exc)
    if not args.dry_run:
        print(f"Saved reusable analysis prompt to {out}")


def _read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read().strip()


def _fail(exc):
    name = type(exc).__name__
    if "Authentication" in name or "ANTHROPIC_API_KEY" in str(exc):
        sys.exit("ERROR: no Anthropic credentials. Set ANTHROPIC_API_KEY (or run "
                 "`ant auth login`) and retry.")
    sys.exit(f"ERROR ({name}): {exc}")


if __name__ == "__main__":
    main()
