"""Stage 1 — reverse-engineer a reusable analysis prompt.

 
"""
import os
import sys

from . import frames as frames_mod
from . import pricing
from . import prompts
from .artifact import AnalysisPrompt
from .dedup import dedup
from .encode import estimate_image_tokens
from .llm import LLM
from .timeline import render_blocks


def build_prompt(videos, example_paths, goal, cfg, out_path, guidance="",
                 dry_run=False):
    if isinstance(videos, str):
        videos = [videos]
    if not videos:
        raise ValueError("Stage 1 needs at least one representative video.")

    example_paths = example_paths or []
    examples = [open(p, encoding="utf-8").read().strip() for p in example_paths]
    guidance = (guidance or "").strip()

    # Coarse sampling from each video (setting/context + behavior range).
    per_video_cap = max(2, cfg.stage1_max_kept // len(videos))
    scfg = cfg.merged(max_kept=per_video_cap,
                      min_kept=min(cfg.min_kept, per_video_cap))
    out = sys.stdout if dry_run else sys.stderr
    sampled = []  # (basename, meta, kept_frames)
    for vpath in videos:
        frames, meta = frames_mod.sample(vpath, cfg.stage1_fps, cfg.long_edge,
                                         cfg.scratchpad_dir)
        kept, manifest = dedup(frames, scfg)
        if cfg.verbose or dry_run:
            print(f"[stage1] {os.path.basename(vpath)}: sampled "
                  f"{manifest['sampled']} -> kept {manifest['kept']} frames",
                  file=out)
        sampled.append((os.path.basename(vpath), meta, kept))

    img_tokens = sum(estimate_image_tokens(k) for _, _, k in sampled)

    if dry_run:
        total_kept = sum(len(k) for _, _, k in sampled)
        ex_tokens = sum(len(e) for e in examples) // 4
        usd, detail = pricing.estimate_stage1_cost(img_tokens, ex_tokens, cfg)
        print(f"[stage1] {len(videos)} video(s), {len(examples)} example(s); "
              f"total kept {total_kept} frames (~{img_tokens} image tokens)", file=out)
        print(f"[stage1] estimated cost: ~${usd:.2f}  ({detail})", file=out)
        print("[stage1] rough estimate; real usage prints during an actual run",
              file=out)
        return None

    if not examples:
        raise ValueError("Stage 1 needs at least one example-analysis text file.")

    # Build the frame blocks (encode images) now that we're actually running.
    frame_blocks = []
    for i, (name, meta, kept) in enumerate(sampled, 1):
        frame_blocks.append({
            "type": "text",
            "text": (f"--- Frames from video {i}: {name} "
                     f"(duration ~{meta['duration']:.1f}s) ---")})
        frame_blocks += render_blocks(kept, cfg.jpeg_quality)

    llm = LLM(cfg)

    # Call 1 — rubric extraction (structured).
    examples_joined = "\n\n---\n\n".join(examples)
    guidance_txt = (f"Researcher guidance on what matters (authoritative):\n"
                    f"{guidance}\n\n" if guidance else "")
    rubric_user = frame_blocks + [{
        "type": "text",
        "text": (f"One-line goal: {goal}\n\n"
                 f"{guidance_txt}"
                 f"Example analyses (verbatim):\n{examples_joined}"),
    }]
    rubric = llm.structured(
        cfg.stage1_model, prompts.STAGE1_RUBRIC_INSTRUCTIONS, rubric_user,
        prompts.RUBRIC_SCHEMA, max_tokens=8000, effort="high", adaptive=True,
        tag="stage1-rubric")

    # Call 2 — style guide (prose).
    style_user = [{"type": "text",
                   "text": f"Example analyses (verbatim):\n{examples_joined}"}]
    style = llm.text(cfg.stage1_model, prompts.STAGE1_STYLE_INSTRUCTIONS,
                     style_user, max_tokens=2000, effort="high", adaptive=True,
                     tag="stage1-style")

    art = AnalysisPrompt(
        goal=goal,
        analysis_guidance=guidance,
        setting_summary=rubric["setting_summary"],
        rubric_dimensions=rubric["dimensions"],
        recheck_triggers=rubric.get("recheck_triggers", []),
        style_guide=style,
        output_format_spec=prompts.default_output_format_spec(
            rubric["timestamp_convention"], rubric["ends_with_overall"]),
        uncertainty_rules=prompts.DEFAULT_UNCERTAINTY_RULES,
        timestamp_convention=rubric["timestamp_convention"],
        few_shot_examples=examples,
        models={"observer": cfg.observer_model, "synth": cfg.synth_model},
    )
    art.save(out_path)
    if cfg.verbose:
        dims = ", ".join(d["name"] for d in art.rubric_dimensions)
        print(f"[stage1] rubric dimensions: {dims}", file=sys.stderr)
        if art.recheck_triggers:
            print(f"[stage1] recheck triggers: {', '.join(art.recheck_triggers)}",
                  file=sys.stderr)
        print(f"[stage1] saved artifact -> {out_path}", file=sys.stderr)
    return art
