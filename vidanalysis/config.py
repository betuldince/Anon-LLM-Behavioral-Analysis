"""Central configuration for the video-analysis tool.
 
"""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Config:
    # --- frame sampling ---
    base_fps: float = 1.5          # Stage 2 base sampling rate (frames/sec)
    stage1_fps: float = 0.75       # coarser rate for Stage 1 (context only)
    long_edge: int = 768           # resize long edge (px); token cost ~ w*h/750
    jpeg_quality: int = 75         # affects payload bytes, not token count

    # --- motion-adaptive dedup ---
    sig_size: int = 32             # signature edge for the diff test (px)
    drop_threshold: float = 0.020  # < this mean-abs-diff vs last kept -> drop
    burst_threshold: float = 0.060 # >= this -> big change, force-keep next frame
    min_kept: int = 8              # floor; relax/backfill if fewer survive
    max_kept: int = 40             # ceiling; subsample if more survive
    stage1_max_kept: int = 12      # ceiling for the coarse Stage 1 pass
    max_gap_seconds: float = 2.0   # never let two kept frames be >this apart

    # --- routing / segmentation (Stage 2) ---
    single_pass_max: int = 45      # kept frames <= this -> single Opus call
    frames_per_segment: int = 6    # map-reduce window size (frames)
    segment_overlap: int = 1       # frames of overlap on each segment boundary
    running_state_chars: int = 600 # cap on the carried running-state summary
    synth_keyframes: int = 4       # keyframes handed to the final synthesis

    # --- models ---
    observer_model: str = "claude-sonnet-5"   # cheap per-segment observer
    synth_model: str = "claude-opus-4-8"       # final synthesis
    stage1_model: str = "claude-opus-4-8"      # rubric + style extraction

    # --- audio (Gemini via audio_timeline) ---
    audio_enabled: bool = True                 # analyze the audio track in parallel
    audio_model: str = "gemini-3.1-flash-lite"  # Gemini model for the audio timeline
    audio_assumed_output_tokens: int = 1500    # dry-run assumption for audio output
    provider_timeout_s: float = 240.0          # abandon a stuck context provider after this

    # --- llm ---
    effort: str = "high"           # synthesis effort (low|medium|high|xhigh|max)
    max_retries: int = 4           # SDK-level retry count
    verbose: bool = True           # log usage/progress to stderr

    # --- misc ---
    scratchpad_dir: str = None     # base dir for temp frames (None -> system tmp)

    def merged(self, **overrides) -> "Config":
        clean = {k: v for k, v in overrides.items() if v is not None}
        return replace(self, **clean)
