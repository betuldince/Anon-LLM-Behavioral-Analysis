"""Rough cost estimation for --dry-run (no API calls).

"""

PRICING = {  # model -> (input $/1M, output $/1M)
    "claude-fable-5": (10.0, 50.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-opus-4-7": (5.0, 25.0),
    "claude-opus-4-6": (5.0, 25.0),
    "claude-sonnet-5": (3.0, 15.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-4-5": (1.0, 5.0),
}
_DEFAULT_RATE = (5.0, 25.0)

# Rough, non-image token overheads (order-of-magnitude, not exact):
PREFIX_TOKENS = 2500        # instructions + rubric/style/examples prefix
FINAL_OUTPUT_TOKENS = 1200  # the written analysis paragraph
OBS_OUTPUT_TOKENS = 800     # one segment's observation JSON
OBS_TEXT_PER_SEG = 300      # text size of one segment's observations at reduce
KEYFRAME_TOKENS = 680       # ~one 768px keyframe
STAGE1_RUBRIC_OUTPUT = 1500 # rubric-extraction output
STAGE1_STYLE_OUTPUT = 600   # style-guide output


def rate(model):
    return PRICING.get(model, _DEFAULT_RATE)


def estimate_cost(route, image_tokens, n_segments, cfg):
    """Return (usd_total, human_readable_breakdown). Rough estimate only."""
    if route == "single":
        ci, co = rate(cfg.synth_model)
        in_tok = image_tokens + PREFIX_TOKENS
        out_tok = FINAL_OUTPUT_TOKENS
        usd = in_tok / 1e6 * ci + out_tok / 1e6 * co
        return usd, f"1 {cfg.synth_model} call (~{in_tok:,} in / ~{out_tok:,} out)"

    # map-reduce: cheap observers over images + one synthesis over text.
    oi, oo = rate(cfg.observer_model)
    si, so = rate(cfg.synth_model)
    # images (+~30% for segment overlap); prefix written once, cached-read after.
    obs_img = int(image_tokens * 1.3)
    obs_prefix = PREFIX_TOKENS * (1.25 + 0.1 * max(0, n_segments - 1))
    obs_out = n_segments * OBS_OUTPUT_TOKENS
    obs_usd = (obs_img + obs_prefix) / 1e6 * oi + obs_out / 1e6 * oo
    red_in = n_segments * OBS_TEXT_PER_SEG + cfg.synth_keyframes * KEYFRAME_TOKENS + PREFIX_TOKENS
    red_usd = red_in / 1e6 * si + FINAL_OUTPUT_TOKENS / 1e6 * so
    total = obs_usd + red_usd
    return total, (f"{n_segments} {cfg.observer_model} obs (~${obs_usd:.3f}) + "
                   f"1 {cfg.synth_model} reduce (~${red_usd:.3f})")


def estimate_stage1_cost(image_tokens, examples_tokens, cfg):
    """Rough estimate of Stage 1 (two calls on the stage1 model)."""
    ci, co = rate(cfg.stage1_model)
    rubric_in = image_tokens + examples_tokens + PREFIX_TOKENS
    rubric = rubric_in / 1e6 * ci + STAGE1_RUBRIC_OUTPUT / 1e6 * co
    style_in = examples_tokens + PREFIX_TOKENS
    style = style_in / 1e6 * ci + STAGE1_STYLE_OUTPUT / 1e6 * co
    return rubric + style, (f"rubric ~${rubric:.3f} + style ~${style:.3f} "
                            f"on {cfg.stage1_model}")
