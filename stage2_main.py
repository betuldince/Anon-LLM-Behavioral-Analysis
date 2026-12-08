#!/usr/bin/env python3
"""Stage 2 (lean) — full-frame Ollama pass with a cheap, targeted hallucination
re-check. No compositing, no zoom, no prose decomposition.
 

Writes <stem>.lean.txt (leaves .txt / .ollama.txt / .packed.txt intact).
"""
import argparse
import json
import os
import re
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vidanalysis import Config, prompts  # noqa: E402
from vidanalysis import frames as frames_mod  # noqa: E402
from vidanalysis.artifact import AnalysisPrompt  # noqa: E402
from vidanalysis.audio_provider import AudioProvider  # noqa: E402
from vidanalysis.dedup import dedup  # noqa: E402
from vidanalysis.encode import estimate_image_tokens, image_block, to_jpeg_b64  # noqa: E402
from vidanalysis.experiments import Experiment  # noqa: E402
from vidanalysis.local_observer import OllamaObserver, ollama_generate_text  # noqa: E402
from vidanalysis.timeline import build_timeline, render_blocks  # noqa: E402

DEFAULT_VISION_MODEL = "qwen3.5:9b"
DEFAULT_LOCAL_SYNTH_MODEL = "llama3:8b"

# ---- observer (scores each claim) ---------------------------------------- #
LEAN_OBSERVER_INSTRUCTIONS = (
    "You are an observation module in a video-analysis pipeline. You are shown a "
    "short, contiguous window of full-resolution frames from a first-person video "
    "(the camera is the subject's eyes), each labeled with its real timestamp. "
    "Using the researcher's rubric below, record compact, factual observations "
    "about THIS window only, and SCORE each one.\n\n"
    "Rules:\n"
    "- The rubric and setting below tell you what to LOOK FOR across many videos "
    "— they are NOT a description of THIS video, and naming an event or actor "
    "there does NOT mean it happened here. Never report an expected event or "
    "actor (an onset, someone entering, a weapon, an action) unless it is "
    "INDEPENDENTLY VISIBLE in THESE frames; expectation is not evidence. If the "
    "frames are uninformative, describe what they actually show and score it low.\n"
    "- Describe only what is visible. Motion between frames is unobserved — do "
    "not assume continuity you cannot see. Anchor each claim to a shown timestamp.\n"
    "- Absence is a valid, expected finding. Most windows contain no shooter, no "
    "fleeing crowd, and no notable event. Only assert a person, character, "
    "object, or specific location when you can actually point to it in a frame; a "
    "dark shape, shadow, doorway, furniture, or appliance is NOT a person. Never "
    "manufacture an entity or event to fill a rubric dimension.\n"
    "- When a moment does not bear on the rubric, still note briefly what the "
    "subject is doing / what is in front of them; give it a low relevance score.\n"
    "- confidence (1-5): how sure you are the claim is actually visible "
    "(5 = certain; 1 = barely a guess).\n"
    "- relevance (1-5): how much the claim bears on the researcher's rubric / the "
    "analysis (5 = decisive for a rubric dimension; 1 = incidental background)."
)
LEAN_OBS_HINT = (
    'Return ONLY JSON: {"observations":[{"t":"<seconds, e.g. 12.5>","claim":'
    '"<one short factual claim>","confidence":<1-5 integer>,"relevance":'
    '<1-5 integer>}],"uncertainty_notes":["<brief>"]}. Anchor every claim to a '
    "timestamp shown. Output JSON only — no prose, no markdown, no <think> blocks."
)

# ---- re-check (skeptical, RUBRIC-FREE on purpose) ------------------------- #
RECHECK_SYSTEM = (
    "You are a strict, skeptical fact-checker. You are shown one or a few still "
    "frames from a video (labeled with timestamps) and ONE claim a prior pass made "
    "about that moment. Judge ONLY from these frames — do not try to be consistent "
    "with the prior claim, judge the pixels:\n"
    "- 'confirmed' : the frames clearly show the claim is true.\n"
    "- 'rejected'  : the frames show something different, or the claimed person / "
    "character / object / action is NOT actually there.\n"
    "- 'corrected' : something is there but the claim overstates or mis-describes "
    "it; give a corrected claim of only what the frames support.\n"
    "If it genuinely cannot be judged from these frames, answer 'confirmed'."
)
RECHECK_HINT = (
    'Return ONLY JSON: {"verdict":"confirmed"|"corrected"|"rejected",'
    '"corrected_claim":"<the corrected claim if verdict is corrected, else empty>",'
    '"note":"<brief reason>"}. JSON only — no prose, no markdown, no <think>.'
)


# --------------------------------------------------------------------------- #
class LeanOpts:
    def __init__(self, args):
        self.vision_model = args.vision_model
        self.ollama_url = args.ollama_url
        self.observer_timeout = args.observer_timeout
        self.observer_workers = max(1, args.observer_workers)
        self.local_synth = args.local_synth
        self.local_synth_model = args.local_synth_model
        # None => auto-scale from video length/content (resolved in analyze_video_lean).
        self.synth_max_tokens = args.synth_max_tokens
        self.max_kept = args.max_kept
        self.recheck = not args.no_recheck
        self.recheck_relevance = args.recheck_relevance
        self.recheck_confidence = args.recheck_confidence
        self.max_rechecks = args.max_rechecks
        # Dense, full-res re-sampling of flagged moments (bypasses the 2fps dedup):
        self.recheck_fps = args.recheck_fps
        self.recheck_long_edge = args.recheck_long_edge      # None => native res
        self.recheck_window = args.recheck_window            # +/- seconds around t
        self.recheck_max_frames = args.recheck_max_frames    # cap frames sent
        self.recheck_model = args.recheck_model or args.vision_model
        # Spatial zoom: tile each re-sampled frame into a grid so a small/distant
        # figure is magnified enough for the (unchanged) general re-check to see.
        self.recheck_tile = not args.no_recheck_tile
        self.recheck_tile_grid = args.recheck_tile_grid       # e.g. "2x2"
        self.recheck_tile_frames = args.recheck_tile_frames   # frames to tile
        self.recheck_tile_overlap = args.recheck_tile_overlap
        # Motion-vs-claim mismatch re-sample (self-consistency where the scene
        # moved but pass 1 said nothing rubric-relevant = fingerprint of a miss):
        self.resample = not args.no_resample
        self.resample_passes = args.resample_passes
        self.resample_max = args.resample_max
        self.resample_motion_q = args.resample_motion_q
        self.resample_temp = args.resample_temp
        # Escalation: which model re-observes the suspicious (mismatch) segments.
        # Default = the observer model; point at a bigger model to get its accuracy
        # only where it matters (a few segments) instead of on the whole video.
        self.resample_model = args.resample_model or args.vision_model
        # Detect-then-describe grounding layer (Phase 1): object detector on
        # full-res frames -> grounded people detections fed to the synthesis.
        self.detector = args.detector
        self.detector_model = args.detector_model
        self.detector_conf = args.detector_conf
        self.detector_fps = args.detector_fps
        self.detector_imgsz = args.detector_imgsz
        # Codebook coding: second synthesizer pass that codes each field per video.
        self.codebook = args.codebook
        self.dump_scores = args.dump_scores


def main():
    ap = argparse.ArgumentParser(description="Lean full-frame Stage 2 with a "
                                             "targeted hallucination re-check.")
    ap.add_argument("--experiment")
    ap.add_argument("--video")
    ap.add_argument("--prompt")
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true")

    ap.add_argument("--vision-model", default=DEFAULT_VISION_MODEL)
    ap.add_argument("--ollama-url", default="http://localhost:11434")
    ap.add_argument("--observer-timeout", type=float, default=300.0)
    ap.add_argument("--observer-workers", type=int, default=4)

    ap.add_argument("--synth-model")
    ap.add_argument("--effort")
    ap.add_argument("--synth-max-tokens", type=int, default=None,
                    help="max output tokens for the synthesis; default AUTO-scales "
                         "with content (segments/duration), clamped to the 128000 "
                         "claude-opus-4-8 cap. A larger cap is free — output is billed "
                         "per token generated; the cap only prevents truncation. "
                         "Override to force.")
    ap.add_argument("--local-synth", action="store_true")
    ap.add_argument("--local-synth-model", default=DEFAULT_LOCAL_SYNTH_MODEL)

    ap.add_argument("--base-fps", type=float, default=2.0)
    ap.add_argument("--long-edge", type=int)
    ap.add_argument("--jpeg-quality", type=int)
    ap.add_argument("--drop-threshold", type=float)
    ap.add_argument("--max-kept", type=int, default=None,
                    help="frame ceiling; default AUTO (~fps×duration, so it never "
                         "clips a normal run) with a safety ceiling for multi-hour "
                         "video. Override to force.")
    ap.add_argument("--frames-per-segment", type=int)

    ap.add_argument("--no-recheck", action="store_true",
                    help="disable the targeted second pass (plain scored pass only)")
    ap.add_argument("--recheck-relevance", type=int, default=4,
                    help="re-check claims with relevance >= this (default 4)")
    ap.add_argument("--recheck-confidence", type=int, default=2,
                    help="re-check claims with confidence <= this (default 2)")
    ap.add_argument("--max-rechecks", type=int, default=None,
                    help="cap on close-up re-checks (default: auto-scales with "
                         "video duration, ~1 per 45s, min 12, max 60)")
    ap.add_argument("--recheck-fps", type=float, default=8.0,
                    help="re-sample the RAW video at this fps around each flagged "
                         "moment (bypasses the 2fps observe dedup so brief events "
                         "are visible; default 8)")
    ap.add_argument("--recheck-long-edge", type=int, default=None,
                    help="resolution for re-check re-sampling; default native "
                         "(full-res crop of the moment, free on local observers)")
    ap.add_argument("--recheck-window", type=float, default=1.25,
                    help="+/- seconds around a flagged timestamp to re-sample "
                         "(default 1.25)")
    ap.add_argument("--recheck-max-frames", type=int, default=6,
                    help="max frames sent per re-check (default 6)")
    ap.add_argument("--recheck-model", default=None,
                    help="vision model for the re-check pass; default = observer "
                         "model. Point at a bigger model to break correlated errors.")
    ap.add_argument("--recheck-tile-grid", default="2x2",
                    help="grid to split each re-check frame into (rows x cols), so "
                         "a small/distant figure is magnified when each tile fills "
                         "the model's pixel budget (default 2x2; '1x1' = whole frame)")
    ap.add_argument("--recheck-tile-frames", type=int, default=4,
                    help="how many frames spread across the flagged window to tile "
                         "(temporal coverage; default 4)")
    ap.add_argument("--recheck-tile-overlap", type=float, default=0.15,
                    help="fractional overlap between tiles so a figure on a seam "
                         "is not split (default 0.15)")
    ap.add_argument("--no-recheck-tile", action="store_true",
                    help="disable tiling; re-check on whole (downscaled) frames")
    ap.add_argument("--no-resample", action="store_true",
                    help="disable motion-vs-claim mismatch re-sampling")
    ap.add_argument("--resample-passes", type=int, default=1,
                    help="extra observe passes on each mismatch segment (default 1)")
    ap.add_argument("--resample-max", type=int, default=6,
                    help="cap on how many mismatch segments to re-sample (default 6)")
    ap.add_argument("--resample-motion-q", type=float, default=0.6,
                    help="a segment counts as high-motion if its motion is at/above "
                         "this quantile of all segments (default 0.6 = top 40%%)")
    ap.add_argument("--resample-temp", type=float, default=0.7,
                    help="observer temperature for re-sample passes; higher = more "
                         "diverse so a missed detection can surface (default 0.7)")
    ap.add_argument("--resample-model", default=None,
                    help="model that re-observes the suspicious (high-motion, "
                         "nothing-detected) segments; default = observer model. "
                         "Point at a bigger model to escalate ONLY the hard "
                         "segments to it instead of the whole video.")
    ap.add_argument("--dump-scores", action="store_true",
                    help="write <out>.scores.txt/.json listing every observation's "
                         "confidence, relevance, flag, and re-check verdict")

    ap.add_argument("--detector", action="store_true",
                    help="detect-then-describe: run an object detector on full-res "
                         "frames and feed grounded people detections (bodies, small "
                         "distant figures) to the synthesis, to catch what the "
                         "downscaled VLM observer misses")
    ap.add_argument("--detector-model", default="yolov8m.pt",
                    help="detector weights (default yolov8m.pt COCO 'person' — 13x "
                         "faster than yolov8x on CPU, same people; a *-world model "
                         "enables open-vocab classes)")
    ap.add_argument("--detector-conf", type=float, default=0.15,
                    help="detector confidence threshold (default 0.15)")
    ap.add_argument("--detector-fps", type=float, default=2.0,
                    help="fps to sample native-res frames for the detector (default 2)")
    ap.add_argument("--detector-imgsz", type=int, default=640,
                    help="detector inference resolution (default 640; higher = "
                         "slower but better recall on tiny figures)")
    ap.add_argument("--codebook", default=None,
                    help="path to codebook.json; enables a second synthesizer pass "
                         "that codes each codebook field for the video (value + "
                         "reasoning) and writes coding_sheet_llm.xlsx (values, "
                         "matching the researcher's sheet) + a per-video reasoning "
                         "JSON. Does not change the narrative analysis.")
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    cfg = Config().merged(
        synth_model=args.synth_model, effort=args.effort,
        base_fps=args.base_fps, long_edge=args.long_edge,
        jpeg_quality=args.jpeg_quality, drop_threshold=args.drop_threshold,
        max_kept=args.max_kept, frames_per_segment=args.frames_per_segment,
        audio_enabled=False if args.no_audio else None,
        verbose=False if args.quiet else None,
    )
    opts = LeanOpts(args)
    if args.experiment:
        _run_experiment(args, cfg, opts)
    else:
        _run_single(args, cfg, opts)


def _run_experiment(args, cfg, opts):
    exp = Experiment(args.experiment)
    videos = exp.process_videos()
    if not videos:
        sys.exit(f"ERROR: no videos found in {exp.process_dir}")
    if args.video:
        videos = _select_process_video(videos, args.video, exp.process_dir)
    if not args.dry_run and not os.path.isfile(exp.artifact):
        sys.exit(f"ERROR: missing recipe {exp.artifact}. Run Stage 1 first.")
    if not args.dry_run:
        os.makedirs(exp.output_dir, exist_ok=True)
    artifact = exp.artifact if os.path.isfile(exp.artifact) else None
    for v in videos:
        stem = os.path.splitext(os.path.basename(v))[0]
        out = None if args.dry_run else os.path.join(exp.output_dir, stem + ".lean.txt")
        print(f"\n=== {os.path.basename(v)} ===", file=sys.stderr)
        try:
            analyze_video_lean(v, artifact, cfg, opts, dry_run=args.dry_run, out_path=out)
        except Exception as exc:  # noqa: BLE001
            _fail(exc)
    if not args.dry_run:
        print(f"Wrote {len(videos)} lean analyses to {exp.output_dir} (*.lean.txt)",
              file=sys.stderr)


def _run_single(args, cfg, opts):
    if not args.video:
        sys.exit("ERROR: provide --video (or use --experiment).")
    if not args.dry_run and not args.prompt:
        sys.exit("ERROR: --prompt is required for a real run (use --dry-run to skip).")
    try:
        text = analyze_video_lean(args.video, args.prompt, cfg, opts,
                                  dry_run=args.dry_run, out_path=args.out)
    except Exception as exc:  # noqa: BLE001
        _fail(exc)
    if not args.dry_run and not args.out:
        print(text)


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def analyze_video_lean(video, artifact_path, cfg, opts, dry_run=False, out_path=None):
    art = AnalysisPrompt.load(artifact_path) if artifact_path else None

    frames, meta = frames_mod.sample(video, cfg.base_fps, cfg.long_edge,
                                     cfg.scratchpad_dir)
    # Auto-size the frame ceiling from length: keep it at/above what sampling
    # produces so it never clips a normal run; a safety ceiling bounds very long
    # video. (dedup keeps <= sampled, so cap >= sampled means no clipping.)
    if opts.max_kept is None:
        cfg = cfg.merged(max_kept=_auto_max_kept(cfg.base_fps, meta["duration"]))
    else:
        cfg = cfg.merged(max_kept=opts.max_kept)

    kept, manifest = dedup(frames, cfg)
    if not kept:
        raise ValueError("No frames sampled from video.")
    segs = _segments(kept, cfg.frames_per_segment, cfg.segment_overlap)

    # Auto-scale the length-derived budgets (override with the matching flag).
    if opts.max_rechecks is None:                    # ~1 re-check per 45s, [12,60]
        opts.max_rechecks = int(max(12, min(60, round(meta["duration"] / 45.0))))
    if opts.synth_max_tokens is None:                # truncation guard, not a target
        opts.synth_max_tokens = _auto_synth_tokens(meta["duration"], len(segs))
    opts.synth_max_tokens = int(min(opts.synth_max_tokens, 128000))

    if cfg.verbose or dry_run:
        print(f"[lean] video ~{meta['duration']:.1f}s; sampled {manifest['sampled']} "
              f"-> kept {manifest['kept']} frames (cap {cfg.max_kept}); {len(segs)} "
              f"segments; ~{estimate_image_tokens(kept)} image tokens; synth<= "
              f"{opts.synth_max_tokens} tok; recheck cap {opts.max_rechecks}",
              file=(sys.stdout if dry_run else sys.stderr))
    if dry_run:
        print(f"[lean] plan: {len(segs)} local observe calls -> targeted re-check "
              f"(relevance>={opts.recheck_relevance} or confidence<="
              f"{opts.recheck_confidence}, cap {opts.max_rechecks}) -> 1 synth "
              f"(<= {opts.synth_max_tokens} tok)",
              file=sys.stdout)
        print("[lean] dry run: no API/Ollama calls made", file=sys.stdout)
        return {"kept": len(kept), "segments": len(segs)}

    if art is None:
        raise ValueError("--prompt artifact is required for a real run.")

    events, audio_provider = _audio_events(video, cfg)
    observer = OllamaObserver(opts.vision_model, opts.ollama_url,
                              opts.observer_timeout, cfg.verbose)

    seg_ranges = [(s[0].t_seconds, s[-1].t_seconds) for s in segs]

    # Pass 0 — detect-then-describe (Phase 2): run the object detector FIRST on
    # full-res frames so its grounded people-detections steer the observer, the
    # verify step, and the synthesis. None when --detector is off.
    det_timeline = _detector_timeline(video, opts, cfg) if opts.detector else None
    seg_hints = None
    if det_timeline:
        from vidanalysis import detector as det_mod
        seg_hints = det_mod.segment_hints(det_timeline, seg_ranges)

    # Pass 1 — scored observation of full-resolution frames (grounded by detector).
    all_obs = _observe(observer, art, segs, opts, cfg, seg_hints=seg_hints)

    # Pass 1b — motion-vs-claim mismatch re-sample (self-consistency): re-observe
    # segments that moved a lot but produced no rubric-relevant claim, and union.
    if opts.resample:
        all_obs, n_rs_seg, n_rs_obs = _resample_mismatch(
            observer, art, segs, all_obs, manifest, opts, cfg)
        if cfg.verbose and n_rs_seg:
            print(f"[lean] motion-mismatch re-sample: {n_rs_seg} segment(s) x "
                  f"{opts.resample_passes} pass @T={opts.resample_temp} via "
                  f"{opts.resample_model} -> +{n_rs_obs} observations",
                  file=sys.stderr)

    # Pass 2 — targeted, skeptical re-check of flagged claims. Flagged by recipe
    # triggers (presence/absence of decision-critical entities) first, then by
    # self-score; re-judged on dense, full-res frames re-sampled from the raw clip.
    n_rechecked = n_rejected = n_corrected = 0
    if opts.recheck:
        targets = _select_targets(all_obs, opts, art)
        n_trig = sum(1 for o in targets if o.get("trigger"))
        recheck_observer = observer
        if opts.recheck_model and opts.recheck_model != opts.vision_model:
            recheck_observer = OllamaObserver(opts.recheck_model, opts.ollama_url,
                                              opts.observer_timeout, cfg.verbose)
        if cfg.verbose:
            tiles = (f"{opts.recheck_tile_frames} frames x {opts.recheck_tile_grid} "
                     f"tiles" if opts.recheck_tile and opts.recheck_tile_grid != "1x1"
                     else "whole frames")
            print(f"[lean] re-checking {len(targets)} flagged claim(s) "
                  f"({n_trig} recipe-trigger) of {len(all_obs)}; "
                  f"re-sample {opts.recheck_fps}fps native +/-{opts.recheck_window}s, "
                  f"{tiles} via {opts.recheck_model}", file=sys.stderr)
        n_rechecked, n_rejected, n_corrected = _recheck_targets(
            recheck_observer, targets, kept, cfg, opts, video)
        if cfg.verbose:
            print(f"[lean] re-check: {n_rejected} rejected, {n_corrected} corrected, "
                  f"{n_rechecked - n_rejected - n_corrected} confirmed", file=sys.stderr)

    if opts.dump_scores and out_path:
        _write_scores_sidecar(all_obs, opts, out_path)
        if cfg.verbose:
            print(f"[lean] wrote observation scores -> "
                  f"{os.path.splitext(out_path)[0]}.scores.txt", file=sys.stderr)

    # Phase 2 verify: inject persistent detector detections (body, doorway figure)
    # not covered by a surviving observation -- overrides VLM misses AND wrong
    # rejections. Then the synthesis also gets the grounded detection summary.
    detections = ""
    if det_timeline:
        from vidanalysis import detector as det_mod
        n_inj = _inject_unclaimed_detections(all_obs, det_timeline, seg_ranges)
        detections = det_mod.synth_section(det_timeline)
        if cfg.verbose and n_inj:
            print(f"[lean] detector-verify: injected {n_inj} unclaimed grounded "
                  f"detection(s)", file=sys.stderr)

    # Synthesis.
    digest = _digest(all_obs, seg_ranges)
    if opts.local_synth:
        text = _synth_local(art, digest, meta, opts, detections=detections)
    else:
        text = _synth_claude(art, digest, kept, manifest, events, meta, cfg,
                             opts.synth_max_tokens, detections=detections)

    if out_path:
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        _write_audio_sidecars(audio_provider, out_path)
        if cfg.verbose:
            print(f"[lean] wrote analysis -> {out_path}", file=sys.stderr)

    # Second synthesizer pass: code each codebook field for this video.
    if opts.codebook:
        try:
            _code_video(art, text, kept, manifest, events, meta, cfg, opts,
                        video, out_path)
        except Exception as exc:  # noqa: BLE001 -- coding is optional, never fatal
            if cfg.verbose:
                print(f"[coding] skipped ({type(exc).__name__}: {exc})",
                      file=sys.stderr)
    return text


def _code_video(art, analysis_text, kept, manifest, events, meta, cfg, opts,
                video, out_path):
    """Codebook-driven coding pass: an LLM answers every codebook field for this
    video (value + reasoning) from the written analysis + keyframes, then writes
    a values row to coding_sheet_llm.xlsx and a per-video reasoning JSON."""
    from vidanalysis import codebook as cbmod
    from vidanalysis.llm import LLM
    cb = cbmod.load(opts.codebook)
    schema = cbmod.build_schema(cb)
    keyframes = _select_keyframes(kept, manifest["motion"], cfg.synth_keyframes)
    user = [
        {"type": "text", "text": cbmod.render_codebook_text(cb)},
        {"type": "text", "text": "WRITTEN ANALYSIS OF THIS VIDEO (use it together "
         "with the keyframes to code each field):\n\n" + analysis_text},
        {"type": "text", "text": "Grounding keyframes follow (same clock as the "
         "analysis):"},
    ]
    user += render_blocks(build_timeline(keyframes, events), cfg.jpeg_quality,
                          frame_label="Keyframe t")
    user.append({"type": "text", "text": "Code every field now — one allowed value "
                 "per field plus a brief reasoning. JSON only."})
    coding = LLM(cfg).structured(cfg.synth_model, cbmod.CODING_SYSTEM, user, schema,
                                 max_tokens=4000, effort=cfg.effort, adaptive=True,
                                 tag="codebook-coding")
    coding = cbmod.enforce_dependencies(cb, coding)

    video_id = os.path.splitext(os.path.basename(video))[0]
    base = os.path.dirname(out_path) if out_path else os.getcwd()
    jpath = os.path.join(base, "coding", f"{video_id}.coding.json")
    # Write the per-video reasoning JSON FIRST -- it is the source of truth and is
    # never contended, so the coding survives even if the shared .xlsx is locked
    # (e.g. open in Excel). The .xlsx is a rebuildable aggregation of these JSONs.
    cbmod.write_reasoning_json(cb, coding, video_id, jpath)
    xlsx = os.path.join(base, "coding_sheet_llm.xlsx")
    row = cbmod.coding_to_row(cb, coding, video_id)
    try:
        cbmod.append_xlsx(cb, row, xlsx)
    except PermissionError:
        xlsx = os.path.join(base, "coding_sheet_llm.unlocked.xlsx")
        try:
            cbmod.append_xlsx(cb, row, xlsx)
        except Exception:  # noqa: BLE001
            xlsx = None
        print("[coding] coding_sheet_llm.xlsx is locked (open in Excel?); wrote "
              f"row to {xlsx or 'JSON only'} -- rebuild the sheet later with "
              "`python -m vidanalysis.codebook rebuild`", file=sys.stderr)
    if cfg.verbose:
        vals = ", ".join(f"{f['id']}={coding.get(f['id'],{}).get('value','?')}"
                         for f in cb["fields"])
        print(f"[coding] {video_id}: {vals}", file=sys.stderr)
        print(f"[coding] wrote -> {jpath}"
              + (f" + {xlsx}" if xlsx else ""), file=sys.stderr)
    return coding


def _segment_motions(segs, manifest):
    """Peak inter-frame motion within each segment, read from the dedup manifest
    (same signal that drives keep-more-on-change). Peak (not mean) so a brief
    high-motion event inside an otherwise-calm segment still scores high."""
    t2m = {round(t, 3): d for t, d in (manifest.get("motion") or [])}
    out = []
    for seg in segs:
        vals = [t2m.get(round(f.t_seconds, 3), 0.0) for f in seg]
        out.append(max(vals) if vals else 0.0)
    return out


def _resample_mismatch(observer, art, segs, all_obs, manifest, opts, cfg):
    """Motion-vs-claim MISMATCH gating (general self-consistency): re-observe the
    segments where the scene MOVED a lot (domain-free motion signal) but pass 1
    reported nothing RUBRIC-RELEVANT (the recipe's triggers / high relevance) --
    the fingerprint of a missed detection. Re-observe those at higher temperature
    and UNION the new observations in; the tiling re-check then verifies whatever
    surfaces. No domain terms in the code -- the only recipe-specific input is the
    triggers data. Returns (all_obs, n_segments_resampled, n_obs_added)."""
    motions = _segment_motions(segs, manifest)
    pos = [m for m in motions if m > 0]
    if not pos:
        return all_obs, 0, 0
    import numpy as _np
    thresh = max(float(_np.quantile(pos, opts.resample_motion_q)), cfg.drop_threshold)
    matchers = _build_trigger_matchers(
        [t for t in (getattr(art, "recheck_triggers", None) or []) if t])
    by_seg = {}
    for o in all_obs:
        by_seg.setdefault(o.get("seg"), []).append(o)

    def rubric_relevant(k):
        # A segment is "already covered" only if pass 1 POSITIVELY detected
        # something -- an absence claim ("no shooter", "no panic") mentions a
        # trigger but reports nothing happening, so it must NOT count as covered,
        # or a moved-but-missed segment full of "all calm" would never re-sample.
        for o in by_seg.get(k, []):
            claim = o.get("claim", "")
            if _is_absence(claim):
                continue
            if _trigger_hit(claim, matchers) \
                    or o.get("relevance", 0) >= opts.recheck_relevance:
                return True
        return False

    cand = [k for k in range(len(segs))
            if motions[k] >= thresh and not rubric_relevant(k)]
    cand.sort(key=lambda k: motions[k], reverse=True)
    cand = cand[:max(0, opts.resample_max)]
    if not cand:
        return all_obs, 0, 0

    hot = OllamaObserver(opts.resample_model, observer.base_url, observer.timeout,
                         cfg.verbose, temperature=opts.resample_temp)
    system = _lean_observer_system(art)
    n = len(segs)

    def work(k):
        seg = segs[k]
        t0, t1 = seg[0].t_seconds, seg[-1].t_seconds
        blocks = [{"type": "text",
                   "text": f"Segment {k+1}/{n} (t={t0:.1f}-{t1:.1f}s). Look "
                           "carefully across these frames and report EVERYTHING "
                           "visible, including small, distant, or brief things. "
                           "Frames follow:"}]
        blocks += render_blocks(seg, cfg.jpeg_quality)
        obj = hot.generate_json(system, blocks, LEAN_OBS_HINT, tag=f"resample[{k+1}]")
        return k, _coerce_obs(obj, k, t0, t1)

    tasks = [k for k in cand for _ in range(max(1, opts.resample_passes))]
    from concurrent.futures import ThreadPoolExecutor, as_completed
    if opts.observer_workers == 1 or len(tasks) <= 1:
        results = [work(k) for k in tasks]
    else:
        with ThreadPoolExecutor(max_workers=opts.observer_workers) as ex:
            futs = [ex.submit(work, k) for k in tasks]
            results = [f.result() for f in as_completed(futs)]

    next_id = 1 + max((o.get("id", 0) for o in all_obs), default=-1)
    added = 0
    for k, obs in results:
        for o in obs:
            o["id"] = next_id
            o["seg"] = k
            o["resampled"] = True
            all_obs.append(o)
            next_id += 1
            added += 1
    return all_obs, len(cand), added


def _observe(observer, art, segs, opts, cfg, seg_hints=None):
    system = _lean_observer_system(art)
    n = len(segs)
    seg_hints = seg_hints or {}

    def work(k):
        seg = segs[k]
        t0, t1 = seg[0].t_seconds, seg[-1].t_seconds
        blocks = [{"type": "text",
                   "text": f"Segment {k+1}/{n} (t={t0:.1f}-{t1:.1f}s). Frames follow:"}]
        blocks += render_blocks(seg, cfg.jpeg_quality)
        if seg_hints.get(k):  # Phase 2: full-res detector grounding for this window
            blocks.append({"type": "text", "text": seg_hints[k]})
        obj = observer.generate_json(system, blocks, LEAN_OBS_HINT, tag=f"observe[{k+1}]")
        return k, _coerce_obs(obj, k, t0, t1)

    results = [None] * n
    if opts.observer_workers == 1:
        for k in range(n):
            _, results[k] = work(k)
            if cfg.verbose:
                print(f"[lean] observed segment {k+1}/{n}", file=sys.stderr)
    else:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        if cfg.verbose:
            print(f"[lean] observing {n} segments with {opts.observer_workers} workers",
                  file=sys.stderr)
        with ThreadPoolExecutor(max_workers=opts.observer_workers) as ex:
            futs = [ex.submit(work, k) for k in range(n)]
            done = 0
            for fut in as_completed(futs):
                k, obs = fut.result()
                results[k] = obs
                done += 1
                if cfg.verbose:
                    print(f"[lean] observed {done}/{n} segments", file=sys.stderr)

    flat = []
    gid = 0
    for k in range(n):
        for o in (results[k] or []):
            o["id"] = gid
            o["seg"] = k
            flat.append(o)
            gid += 1
    return flat


_TRIG_STOP = {"in", "on", "of", "the", "a", "an", "and", "or", "to", "at",
              "near", "floor", "area", "spot", "behind", "with", "by", "into",
              # omnipresent, neutral nouns -> would match almost every claim:
              "npc", "npcs", "person", "people", "room"}


def _build_trigger_matchers(triggers):
    """Turn recipe trigger strings into (regex, original-term) matchers. Splits
    synonym groups / parentheticals ('dark-clad / black-shirt figure (hiding)')
    into atomic sub-phrases AND their salient words, each matched on word
    boundaries. Over-matching is deliberately tolerated: an extra skeptical
    re-check of a benign claim is cheap, a MISSED critical claim is not."""
    matchers, seen = [], set()
    for term in triggers:
        toks = set()
        for part in re.split(r"[\/,()]", term.lower()):
            part = part.strip()
            if not part:
                continue
            toks.add(part)                        # full sub-phrase
            for w in part.split():                # and its salient words
                w = w.strip("-").strip()
                if len(w) >= 3 and w not in _TRIG_STOP:
                    toks.add(w)
        for tok in toks:
            if tok in seen:
                continue
            seen.add(tok)
            try:
                matchers.append((re.compile(r"\b" + re.escape(tok) + r"\b", re.I),
                                 term))
            except re.error:
                continue
    return matchers


def _trigger_hit(claim, matchers):
    """First recipe trigger term the claim mentions, else None. Matches presence
    AND absence: 'a shooter ...' and 'no shooter ...' both hit 'shooter'."""
    c = claim or ""
    for rx, term in matchers:
        if rx.search(c):
            return term
    return None


_ABSENCE_RE = re.compile(
    r"\b(no|not|never|without|absent|none|nothing|empty|unoccupied)\b|n't", re.I)


def _is_absence(claim):
    """True if the claim reports nothing happening (a negation / 'empty' state)
    rather than a positive detection -- so 'no shooter is visible' does not count
    as having covered the shooter."""
    return bool(_ABSENCE_RE.search(claim or ""))


def _select_targets(all_obs, opts, art=None):
    """Pick claims to re-check. Priority order, most-critical first:

      1. RECIPE TRIGGERS (primary): any claim mentioning a decision-critical
         entity/event from the recipe's recheck_triggers -- presence OR absence --
         regardless of the observer's self-scores. Self-scores are uncalibrated,
         so a confident fabrication or a dismissed-but-real faint entity slips a
         score-only gate; the trigger gate catches both.
      2. Self-score fallback: rubric-critical (relevance high) OR shaky
         (confidence low).

    Persistence only PRIORITISES, never drops: a brief / single-window critical
    claim is the riskiest case (brief-real OR brief-hallucination), so it is
    re-checked before claims already corroborated across nearby windows. If the
    budget runs out, only the already-corroborated ones are skipped."""
    triggers = [t for t in (getattr(art, "recheck_triggers", None) or []) if t]
    matchers = _build_trigger_matchers(triggers)
    cand = []
    for o in all_obs:
        if _parse_t(o["t"]) is None:
            continue
        hit = _trigger_hit(o["claim"], matchers)
        o["trigger"] = hit
        if hit or o["relevance"] >= opts.recheck_relevance \
                or o["confidence"] <= opts.recheck_confidence:
            o["_critical"] = bool(hit)
            cand.append(o)

    # Corroboration: count OTHER candidates near in time sharing the trigger term.
    # 0 => brief/uncorroborated => higher priority.
    for o in cand:
        t = _parse_t(o["t"])
        o["_corrob"] = sum(1 for p in cand if p is not o and p.get("trigger")
                           and p["trigger"] == o.get("trigger")
                           and abs(_parse_t(p["t"]) - t) <= 2.0)

    # critical (trigger) first; then most decisive (high relevance); then brief
    # (low corroboration) as a risk tiebreaker; then shaky (low confidence).
    cand.sort(key=lambda o: (not o["_critical"], -o["relevance"],
                             o["_corrob"], o["confidence"]))
    picked, seen = [], []
    for o in cand:
        t = _parse_t(o["t"])
        if any(abs(t - s) < 0.75 for s in seen):
            continue
        o["flagged"] = True
        picked.append(o)
        seen.append(t)
        if len(picked) >= opts.max_rechecks:
            break
    return picked


def _parse_grid(s):
    """'2x2' -> (2, 2). Falls back to (2, 2) on anything unparseable."""
    try:
        r, c = str(s).lower().split("x")
        return max(1, int(r)), max(1, int(c))
    except Exception:  # noqa: BLE001
        return 2, 2


def _tile_image(img, rows, cols, overlap, upscale_edge=1024):
    """Split a PIL image into rows*cols overlapping tiles (spatial zoom), then
    UPSCALE each tile so its long edge >= upscale_edge. The crop keeps only the
    tile's native pixels; the upscale then presents them large enough that the
    model's vision encoder spends real patches on a small/distant figure instead
    of collapsing it. Overlap keeps a figure on a seam from being sliced out of
    every tile. Returns [(label, tile_image)]."""
    if rows <= 1 and cols <= 1:
        return [("full", img)]
    W, H = img.size
    tw, th = W / cols, H / rows
    ox, oy = tw * overlap, th * overlap
    tiles = []
    for r in range(rows):
        for c in range(cols):
            box = (max(0, int(c * tw - ox)), max(0, int(r * th - oy)),
                   min(W, int((c + 1) * tw + ox)), min(H, int((r + 1) * th + oy)))
            crop = img.crop(box)
            long_edge = max(crop.size)
            if upscale_edge and long_edge < upscale_edge:
                s = upscale_edge / float(long_edge)
                crop = crop.resize((max(1, round(crop.size[0] * s)),
                                    max(1, round(crop.size[1] * s))), Image.LANCZOS)
            tiles.append((f"r{r + 1}c{c + 1}", crop))
    return tiles


def _recheck_frames(video, kept, t, cfg, opts, max_frames=None):
    """Densely re-sample the RAW video around t at full resolution, bypassing the
    2fps observe dedup so brief events (a shooter flashing in a doorway) are
    actually visible. Falls back to the kept deduped frames if re-sampling fails
    (e.g. a timestamp past the clip end)."""
    max_frames = max_frames or opts.recheck_max_frames
    w = max(0.1, opts.recheck_window)
    le = opts.recheck_long_edge or 100000    # native res (sample() never upscales)
    frames = []
    if video:
        try:
            frames, _ = frames_mod.sample(video, opts.recheck_fps, le,
                                          cfg.scratchpad_dir,
                                          start_s=max(0.0, t - w), end_s=t + w)
        except Exception:  # noqa: BLE001 -- fall back to deduped frames
            frames = []
    if not frames:
        return _frames_near(kept, t, 1.0, max_frames)
    if len(frames) > max_frames:
        # Spread the kept frames EVENLY across the whole window (incl. both edges)
        # -- do NOT collapse to the centre timestamp, or an entity entering at a
        # window edge (a shooter appearing ~1s after a "no shooter" claim) is
        # dropped before the re-check ever sees it.
        if max_frames <= 1:
            frames = [min(frames, key=lambda f: abs(f.t_seconds - t))]
        else:
            last = len(frames) - 1
            idx = sorted({round(i * last / (max_frames - 1))
                          for i in range(max_frames)})
            frames = [frames[j] for j in idx]
    return frames


def _recheck_targets(observer, targets, kept, cfg, opts, video=None):
    rows, cols = _parse_grid(opts.recheck_tile_grid)
    tile = opts.recheck_tile and (rows > 1 or cols > 1)
    n_frames = opts.recheck_tile_frames if tile else opts.recheck_max_frames

    def work(o):
        t = _parse_t(o["t"])
        frames = _recheck_frames(video, kept, t, cfg, opts, max_frames=n_frames)
        if not frames:
            return o, None
        blocks = [{"type": "text",
                   "text": f'Claim made about t={t:.1f}s: "{o["claim"]}"'}]
        if tile:
            # Spatial zoom: each frame is shown as native-res CROPS so a small,
            # distant figure is magnified. This only sharpens the exhibit; the
            # skeptical judgement rule (RECHECK_SYSTEM) is unchanged.
            blocks.append({"type": "text", "text":
                           "Frames around this moment, each shown as high-resolution "
                           f"CROPS ({rows}x{cols} tiles, labelled rNcN) zoomed in so "
                           "small or distant details are legible; the tiles together "
                           "cover the whole frame."})
            for f in frames:
                blocks.append({"type": "text", "text": f"--- t={f.t_seconds:.1f}s ---"})
                for label, tileimg in _tile_image(f.image, rows, cols,
                                                   opts.recheck_tile_overlap):
                    blocks.append({"type": "text", "text": label})
                    blocks.append(image_block(to_jpeg_b64(tileimg, cfg.jpeg_quality)))
        else:
            blocks.append({"type": "text", "text": "Frame(s) for this exact moment "
                           "(re-sampled densely at full resolution):"})
            for f in frames:
                blocks.append({"type": "text", "text": f"t={f.t_seconds:.1f}s"})
                blocks.append(image_block(to_jpeg_b64(f.image, cfg.jpeg_quality)))
        res = observer.generate_json(RECHECK_SYSTEM, blocks, RECHECK_HINT,
                                     tag=f"recheck@{t:.0f}s")
        return o, res

    pairs = []
    if opts.observer_workers == 1 or len(targets) <= 1:
        pairs = [work(o) for o in targets]
    else:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(max_workers=opts.observer_workers) as ex:
            futs = [ex.submit(work, o) for o in targets]
            pairs = [f.result() for f in as_completed(futs)]

    n = rej = cor = 0
    for o, res in pairs:
        if not isinstance(res, dict):
            continue
        n += 1
        verdict = str(res.get("verdict", "")).lower().strip()
        if verdict == "rejected":
            o["verdict"] = "rejected"
            rej += 1
        elif verdict == "corrected":
            cc = str(res.get("corrected_claim", "")).strip()
            if cc:
                o["claim"] = cc
                o["verdict"] = "corrected"
                cor += 1
        else:
            o["verdict"] = "confirmed"
    return n, rej, cor


# --------------------------------------------------------------------------- #
# Synthesis
# --------------------------------------------------------------------------- #
def _auto_max_kept(base_fps, duration_s, ceiling=8000, floor=200):
    """Frame ceiling that tracks fps*duration, so it never clips a normal run;
    a hard ceiling bounds multi-hour video (dedup keeps <= sampled, so a cap at
    or above the sampled count means no clipping)."""
    sampled = float(base_fps) * max(1.0, float(duration_s))
    return int(min(ceiling, max(floor, round(sampled * 1.1))))


def _auto_synth_tokens(duration_s, n_segments, cap=128000, floor=8000):
    """Output-token budget for synthesis — a TRUNCATION GUARD, not a length
    target. The model bills only tokens it actually writes, so headroom is free;
    size it comfortably above the expected narrative (~1-2 sentences per segment,
    with a per-minute floor), clamped to the model's output cap."""
    by_segments = n_segments * 140
    by_minutes = (float(duration_s) / 60.0) * 1800
    return int(min(cap, max(floor, by_segments, by_minutes)))


def _detector_timeline(video, opts, cfg):
    """Sample native-res frames and run the object detector; return the per-frame
    people timeline (or None on any failure -- the detector is an optional
    grounding aid, never fatal to the run)."""
    try:
        from vidanalysis import detector as det_mod
        frames, _ = frames_mod.sample(video, opts.detector_fps, 100000,
                                      cfg.scratchpad_dir)
        if cfg.verbose:
            print(f"[detector] {opts.detector_model} @imgsz={opts.detector_imgsz} on "
                  f"{len(frames)} native frames @{opts.detector_fps}fps", file=sys.stderr)
        timeline = det_mod.run(frames, model_path=opts.detector_model,
                               conf=opts.detector_conf, imgsz=opts.detector_imgsz,
                               verbose=cfg.verbose)
        if cfg.verbose:
            prone = sum(1 for e in timeline for p in e["people"] if p["prone"])
            mx = max((e["n"] for e in timeline), default=0)
            print(f"[detector] max people/frame={mx}; prone(body) detections={prone}",
                  file=sys.stderr)
        return timeline
    except Exception as exc:  # noqa: BLE001
        if cfg.verbose:
            print(f"[detector] skipped ({type(exc).__name__}: {exc})", file=sys.stderr)
        return None


def _inject_unclaimed_detections(all_obs, det_timeline, seg_ranges):
    """Phase 2 verify: any persistent detector detection of a rubric-critical
    entity (a body on the floor, a distant doorway figure) NOT already covered by
    a surviving observation is injected as a grounded observation, so the detector
    overrides both a VLM miss and a wrong VLM rejection. Returns count added."""
    from vidanalysis import detector as det_mod
    spans = det_mod.notable_spans(det_timeline)
    kw = {"body": ("body", "lying", "floor", "prone", "fallen", "casualt", "corpse"),
          "figure": ("figure", "doorway", "shooter", "gunman", "person", "someone",
                     "entering", "dark-clad")}
    next_id = 1 + max((o.get("id", 0) for o in all_obs), default=-1)
    added = 0
    for kind, side, a, b in spans:
        mid = (a + b) / 2.0
        covered = False
        for o in all_obs:
            if o.get("verdict") == "rejected":
                continue  # a rejected VLM claim is NOT coverage -- detector wins
            t = _parse_t(o["t"])
            if t is None or not (a - 1.5 <= t <= b + 1.5):
                continue
            if any(w in o["claim"].lower() for w in kw[kind]):
                covered = True
                break
        if covered:
            continue
        if kind == "body":
            claim = (f"A person is lying on the floor ({side}) — a possible "
                     "casualty/body (verified on full-resolution frames).")
        else:
            claim = (f"A small, distant person is at the {side}, possibly a figure "
                     "in a doorway/entrance (verified on full-resolution frames).")
        seg_idx = next((k for k, (t0, t1) in enumerate(seg_ranges)
                        if t0 <= mid <= t1), len(seg_ranges) - 1)
        all_obs.append({"t": f"{mid:.1f}", "claim": claim, "confidence": 4,
                        "relevance": 5, "flagged": False, "verdict": None,
                        "seg": seg_idx, "id": next_id, "detector": True})
        next_id += 1
        added += 1
    return added


def _synth_claude(art, digest, kept, manifest, events, meta, cfg,
                  synth_max_tokens=16000, detections=""):
    from vidanalysis.llm import LLM
    keyframes = _select_keyframes(kept, manifest["motion"], cfg.synth_keyframes)
    user = [
        {"type": "text", "text": f"Video duration ~{meta['duration']:.1f}s."},
        {"type": "text", "text": digest},
    ]
    if detections:
        user.append({"type": "text", "text": detections})
    cov = _coverage_block(manifest)
    if cov:
        user.append(cov)
    if events:
        user.append({"type": "text",
                     "text": ("Grounding keyframes and the audio track follow, in "
                              "time order on the same clock as the observations:")})
    user += render_blocks(build_timeline(keyframes, events), cfg.jpeg_quality,
                          frame_label="Keyframe t")
    user.append({"type": "text", "text": "Write the analysis now."})
    llm = LLM(cfg)
    return llm.synth(cfg.synth_model, prompts.synth_system(art), user,
                     max_tokens=synth_max_tokens, effort=cfg.effort, tag="synth-lean")


def _synth_local(art, digest, meta, opts, detections=""):
    system = prompts.synth_system(art)
    extra = f"\n\n{detections}" if detections else ""
    prompt = (f"{system}\n\nVideo duration ~{meta['duration']:.1f}s.\n\n"
              f"{digest}{extra}\n\nWrite the analysis now.")
    return ollama_generate_text(opts.local_synth_model, prompt, opts.ollama_url)


def _digest(all_obs, seg_ranges):
    # NOTE: everything here is an INTERNAL note for the writer. The synthesis
    # prompt forbids echoing scores or any review step, and the "not present"
    # list below is framed as fact-of-absence (not "rejected") so the writer
    # states absence plainly instead of narrating the pipeline.
    parts = ["Ordered per-segment observations (the c/r numbers are internal "
             "confidence/relevance notes — do not mention them or any review step "
             "in your writing):"]
    not_present = []
    by_seg = {}
    for o in all_obs:
        by_seg.setdefault(o["seg"], []).append(o)
    for k in sorted(by_seg):
        t0, t1 = seg_ranges[k]
        lines = [f"[{t0:.1f}-{t1:.1f}s]"]
        kept_any = False
        for o in by_seg[k]:
            if o.get("verdict") == "rejected":
                not_present.append((o["t"], o["claim"]))
                continue
            lines.append(f"  - (c{o['confidence']}/r{o['relevance']}) "
                         f"t={o['t']}: {o['claim']}")
            kept_any = True
        if kept_any:
            parts.append("\n".join(lines))
    if not_present:
        items = "\n".join(f"  - around t={t}: {c}" for t, c in not_present)
        parts.append("ESTABLISHED ABSENCES — the following were looked for and are "
                     "NOT present in the video; treat them as things that did NOT "
                     "happen. State the absence plainly where the rubric calls for "
                     "it (e.g. no shooter was visible), and never mention that "
                     "anything was checked or removed:\n" + items)
    return "\n\n".join(parts)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _write_scores_sidecar(all_obs, opts, out_path):
    """Dump every observation's confidence/relevance, flag, and verdict so the
    thresholds can be inspected and tuned."""
    base = os.path.splitext(out_path)[0]
    rows = sorted(all_obs, key=lambda o: (_parse_t(o["t"]) if _parse_t(o["t"])
                                          is not None else 1e9))
    header = (f"Observation scores — re-check routing: recipe-trigger (T) OR "
              f"relevance>={opts.recheck_relevance} OR "
              f"confidence<={opts.recheck_confidence} "
              f"(cap {opts.max_rechecks}, {'ON' if opts.recheck else 'OFF'}); "
              f"T = mentions a decision-critical recipe trigger")
    lines = [header, f"{'time':>8}  conf rel  T  flag/verdict      claim", "-" * 104]
    for o in rows:
        t = _parse_t(o["t"])
        tstr = f"{t:6.1f}s" if t is not None else "     ?  "
        flag = f"FLAG->{o.get('verdict') or 'no-verdict'}" if o.get("flagged") else ""
        tmark = "T" if o.get("trigger") else " "
        claim = " ".join(str(o.get("claim", "")).split())  # full text, one line
        lines.append(f"{tstr:>8}   c{o['confidence']}  r{o['relevance']}  {tmark}  "
                     f"{flag:16} {claim}")
    fl = sum(1 for o in all_obs if o.get("flagged"))
    rej = sum(1 for o in all_obs if o.get("verdict") == "rejected")
    cor = sum(1 for o in all_obs if o.get("verdict") == "corrected")
    lines += ["-" * 104,
              f"total {len(all_obs)} observations; flagged {fl}; "
              f"rejected {rej}; corrected {cor}"]
    with open(base + ".scores.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(base + ".scores.json", "w", encoding="utf-8") as fh:
        json.dump([{k: o.get(k) for k in
                    ("t", "confidence", "relevance", "trigger", "flagged",
                     "verdict", "seg", "claim")}
                   for o in rows], fh, indent=2, ensure_ascii=False)


def _lean_observer_system(art):
    rub = json.dumps({"goal": art.goal, "setting_summary": art.setting_summary,
                      "rubric_dimensions": art.rubric_dimensions},
                     ensure_ascii=False, indent=2, sort_keys=True)
    guidance = (getattr(art, "analysis_guidance", "") or "").strip()
    g = f"RESEARCHER GUIDANCE (prioritize this):\n{guidance}\n\n" if guidance else ""
    return f"{LEAN_OBSERVER_INSTRUCTIONS}\n\n{g}RUBRIC:\n{rub}"


def _coerce_obs(obj, seg_idx, t0, t1):
    out = []
    if not isinstance(obj, dict):
        return out
    for o in obj.get("observations", []) or []:
        if not isinstance(o, dict):
            continue
        claim = str(o.get("claim", "")).strip()
        if not claim:
            continue
        out.append({
            "t": str(o.get("t", "")).strip() or f"{t0:.1f}",
            "claim": claim,
            "confidence": _clamp15(o.get("confidence"), 3),
            "relevance": _clamp15(o.get("relevance"), 3),
            "flagged": False,
            "verdict": None,
        })
    return out


def _clamp15(v, default):
    try:
        return max(1, min(5, int(round(float(v)))))
    except (TypeError, ValueError):
        return default


def _frames_near(kept, t, window, max_n):
    near = [f for f in kept if abs(f.t_seconds - t) <= window]
    if not near and kept:
        near = [min(kept, key=lambda f: abs(f.t_seconds - t))]
    if len(near) > max_n:
        near.sort(key=lambda f: abs(f.t_seconds - t))
        near = sorted(near[:max_n], key=lambda f: f.t_seconds)
    return near


def _segments(kept, step, overlap):
    n, segs, a = len(kept), [], 0
    while a < n:
        b = min(n, a + step)
        segs.append(kept[max(0, a - overlap):min(n, b + overlap)])
        a = b
    return segs


def _select_keyframes(kept, motion, k):
    if not kept:
        return []
    diffs = [m[1] for m in motion]
    chosen = {0, len(kept) - 1}
    for i in sorted(range(len(kept)), key=lambda j: diffs[j], reverse=True):
        if len(chosen) >= k:
            break
        chosen.add(i)
    return [kept[i] for i in sorted(chosen)]


def _coverage_block(manifest):
    if not manifest["thin_ts"]:
        return None
    ts = ", ".join(f"{t:.1f}s" for t in manifest["thin_ts"])
    return {"type": "text",
            "text": (f"Coverage note: frames were sparse (kept only to satisfy the "
                     f"max-gap floor) near t=[{ts}]; hedge any claims in those spans.")}


def _parse_t(val):
    if val is None:
        return None
    m = re.search(r"[0-9]+(?:\.[0-9]+)?", str(val))
    return float(m.group(0)) if m else None


def _audio_events(video, cfg):
    if not cfg.audio_enabled:
        return [], None
    provider = AudioProvider(cfg)
    duration_s = 0.0
    try:
        from pathlib import Path
        from audio_timeline.audio import get_duration
        duration_s = get_duration(Path(video))
    except Exception:  # noqa: BLE001
        duration_s = 0.0
    try:
        events = list(provider.events(video, duration_s))
    except Exception as exc:  # noqa: BLE001
        if cfg.verbose:
            print(f"[lean] audio failed ({type(exc).__name__}: {exc}); "
                  "continuing frames-only", file=sys.stderr)
        events = []
    events.sort(key=lambda e: e.t_seconds)
    return events, provider


def _write_audio_sidecars(provider, out_path):
    timeline = getattr(provider, "last_timeline", None) if provider else None
    if timeline is None:
        return
    try:
        from audio_timeline.format import to_json, to_text
    except ImportError:
        return
    base = os.path.splitext(out_path)[0]
    with open(base + ".audio.txt", "w", encoding="utf-8") as fh:
        fh.write(to_text(timeline) + "\n")
    with open(base + ".audio.json", "w", encoding="utf-8") as fh:
        fh.write(to_json(timeline) + "\n")


def _select_process_video(videos, sel, process_dir):
    stem = os.path.splitext(os.path.basename(sel))[0]
    match = [v for v in videos
             if v == os.path.abspath(sel)
             or os.path.basename(v) == os.path.basename(sel)
             or os.path.splitext(os.path.basename(v))[0] == stem]
    if match:
        return match
    if os.path.isfile(sel):
        return [os.path.abspath(sel)]
    avail = ", ".join(os.path.basename(v) for v in videos)
    sys.exit(f"ERROR: '{sel}' not found in {process_dir}. Available: {avail}")


def _fail(exc):
    name = type(exc).__name__
    if "Authentication" in name or "ANTHROPIC_API_KEY" in str(exc):
        sys.exit("ERROR: no Anthropic credentials. Set ANTHROPIC_API_KEY and retry "
                 "(or use --local-synth for a fully-local run).")
    sys.exit(f"ERROR ({name}): {exc}")


if __name__ == "__main__":
    main()
