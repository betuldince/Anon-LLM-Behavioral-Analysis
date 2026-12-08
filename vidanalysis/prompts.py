"""Byte-stable instruction templates + JSON schemas + cached-prefix builders.

Everything here that goes into a `system` prefix must be deterministic across
calls (no timestamps, filenames, or per-call data) so prompt caching holds.
"""
import json

# --------------------------------------------------------------------------- #
# Stage 1
# --------------------------------------------------------------------------- #
STAGE1_RUBRIC_INSTRUCTIONS = (
"You are helping a researcher turn their hand-written example video analyses into a reusable rubric. You are shown sampled still frames (each labeled with its timestamp) from a representative video, the researcher’s one-line description of what they want analyzed, and one or more example analyses they wrote by hand. Reverse-engineer the IMPLICIT rubric behind the examples: the recurring dimensions the researcher judges, the concrete visual cues each dimension relies on, and the vocabulary and values they use. Read the setting and context directly from the frames. If the researcher provides explicit guidance on what matters, treat it as authoritative. CRITICAL — the recipe is applied to MANY different videos, so it must describe what to LOOK FOR, not what happened in any one video. Do not assert that specific events occurred or pin them to timestamps. setting_summary describes the STATIC scene and context — the place, the kinds of actors typically present, the UI/HUD. Phrase every cue as CONDITIONAL recognition criteria: “if X occurs, it looks like . . . ”, never as a narrative of a particular clip. ALSO produce recheck_triggers: a short list (typically 4–10) of the decision-critical entities and events whose presence or absence most affects the researcher’s conclusions and must always be double-checked — the things a wrong call about, hallucinated or missed, would corrupt the analysis. Give each as a few concrete lowercase terms an observer would actually write, so a later text match can catch any claim about them. Include the ones whose ABSENCE is itself a finding."
)

STAGE1_STYLE_INSTRUCTIONS = (
    "You are distilling the WRITING STYLE of a researcher's hand-written video "
    "analyses into a concise style guide another writer could follow to match "
    "their voice exactly. Capture: point of view and tense, sentence rhythm and "
    "paragraph structure, how timestamps are woven in, hedging/uncertainty "
    "vocabulary, level of detail, and any required opening/closing conventions. "
    "Output a compact prose style guide (roughly 150-250 words). Do not "
    "summarize the content of the examples; describe HOW they are written."
)

# --------------------------------------------------------------------------- #
# Stage 2
# --------------------------------------------------------------------------- #
OBSERVER_INSTRUCTIONS = (
"You are an observation module in a video-analysis pipeline. You are shown a short, contiguous window of sampled still frames (each labeled with its real timestamp in seconds) and a running-state summary of what happened before this window. Using the researcher’s rubric below, record compact, factual observations about THIS window only. Rules: — The rubric, setting, and guidance tell you what to LOOK FOR — they are NOT a description of THIS video, and naming an event or actor there does NOT mean it occurs here. Never report an expected event or actor unless it is INDEPENDENTLY VISIBLE in these frames; expectation is not evidence. — Describe only what is visible. — Anchor each observation to the timestamps shown. Never invent times. — When the subject is off-screen, occluded, or ambiguous, put it in uncertainty_notes rather than guessing. — The rubric guides what to EMPHASIZE, not the only thing you may record. The view is first-person. When a frame does not bear on any dimension, still note briefly what is happening from the subject’s point of view rather than forcing an unrelated label onto it. — carry_forward must be a ≤40-word factual state entailed by THIS window’s frames."
)

SYNTH_INSTRUCTIONS = (
"You are the synthesis module. Write the final analysis in the researcher’s voice, following their style guide and output-format spec exactly. You are given the researcher’s goal, setting summary, rubric dimensions, style guide, uncertainty rules, verbatim example analyses to match in voice, and ordered per-segment observations. You may also be given a timestamped audio track. Frame, observation, and audio timestamps all use the SAME clock — seconds from the start of the video. Cross-reference them. Audio timestamps are exact; frame timestamps land on the sampling cadence, so treat alignment as approximate to within about half a sampling interval. Rules: — Base every claim on the observations provided. Do not introduce unsupported specifics. — Account for significant audio events. Quote or paraphrase and anchor it to its timestamp. — Preserve hedging: anything marked low confidence or in an uncertainty note must be written with hedged language, never as flat fact. — Do not force every moment onto a rubric dimension. When a span does not bear on any dimension, keep the narrative continuous with a brief description of what the subject is doing, rather than inventing a rubric connection or falling silent. — Match the researcher’s voice, structure, and required opening and closing conventions. — Write ONLY the researcher-voice analysis. Never refer to the analysis process: do not mention frames, sampling, segments, observations, confidence scores, or that any reading was re-checked or corrected. If something was found not to be present, describe it as not happening."
)

DEFAULT_UNCERTAINTY_RULES = (
    "Describe only what is visible in the sampled frames. Frames are sampled a "
    "few times per second, so motion between them is unobserved — flag gaps "
    "rather than filling them. When something is off-screen, occluded, or "
    "ambiguous, say so instead of guessing. Never invent events, dialogue, "
    "motive, or off-frame action."
)

# --------------------------------------------------------------------------- #
# JSON schemas for structured outputs
# --------------------------------------------------------------------------- #
RUBRIC_SCHEMA = {
    "type": "object",
    "properties": {
        "goal_restated": {"type": "string"},
        "setting_summary": {"type": "string"},
        "dimensions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "description": {"type": "string"},
                    "cues": {"type": "array", "items": {"type": "string"}},
                    "typical_values": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["name", "description", "cues", "typical_values"],
                "additionalProperties": False,
            },
        },
        "timestamp_convention": {"type": "string"},
        "ends_with_overall": {"type": "boolean"},
        "recheck_triggers": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["goal_restated", "setting_summary", "dimensions",
                 "timestamp_convention", "ends_with_overall", "recheck_triggers"],
    "additionalProperties": False,
}

SEGMENT_OBS_SCHEMA = {
    "type": "object",
    "properties": {
        "time_range": {"type": "string"},
        "observations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "t": {"type": "string"},
                    "claim": {"type": "string"},
                    "confidence": {"type": "string", "enum": ["high", "med", "low"]},
                },
                "required": ["t", "claim", "confidence"],
                "additionalProperties": False,
            },
        },
        "salient_moments": {"type": "array", "items": {"type": "string"}},
        "uncertainty_notes": {"type": "array", "items": {"type": "string"}},
        "carry_forward": {"type": "string"},
    },
    "required": ["time_range", "observations", "salient_moments",
                 "uncertainty_notes", "carry_forward"],
    "additionalProperties": False,
}

# Packed observer output: SEGMENT_OBS_SCHEMA plus rubric-driven zoom requests.
RUBRIC_OBS_SCHEMA = {
    "type": "object",
    "properties": {
        **SEGMENT_OBS_SCHEMA["properties"],
        "zoom_requests": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "t": {"type": "string"},
                    "dimension": {"type": "string"},
                    "reason": {"type": "string"},
                    "region": {"type": "string"},
                },
                "required": ["t", "dimension", "reason", "region"],
                "additionalProperties": False,
            },
        },
    },
    "required": SEGMENT_OBS_SCHEMA["required"] + ["zoom_requests"],
    "additionalProperties": False,
}


# --------------------------------------------------------------------------- #
# Cached-prefix builders (deterministic strings)
# --------------------------------------------------------------------------- #
def default_output_format_spec(timestamp_convention: str, ends_with_overall: bool) -> str:
    spec = ("Write a single flowing paragraph in the researcher's voice, "
            f"anchored to timestamps ({timestamp_convention or 't=A-Bs ranges, ~t=Xs for moments'}).")
    if ends_with_overall:
        spec += " End with a sentence beginning 'Overall:' that gives a summary judgment."
    return spec


def _rubric_block(art) -> str:
    return json.dumps(
        {"goal": art.goal,
         "setting_summary": art.setting_summary,
         "rubric_dimensions": art.rubric_dimensions,
         "timestamp_convention": art.timestamp_convention},
        sort_keys=True, ensure_ascii=False, indent=2,
    )


def _guidance_section(art) -> str:
    g = (getattr(art, "analysis_guidance", "") or "").strip()
    return f"RESEARCHER GUIDANCE (prioritize this):\n{g}\n\n" if g else ""


def observer_system(art) -> str:
    """Stable prefix shared by every per-segment observer call of one run."""
    return (f"{OBSERVER_INSTRUCTIONS}\n\n{_guidance_section(art)}"
            f"RUBRIC:\n{_rubric_block(art)}")


def packed_observer_system(art) -> str:
    """Prefix for the packed (composite-image) rubric-aware observer."""
    return (f"{PACKED_OBSERVER_INSTRUCTIONS}\n\n{_guidance_section(art)}"
            f"RUBRIC:\n{_rubric_block(art)}")


def zoom_observer_system(art) -> str:
    """Prefix for the high-resolution zoom (close-up) observer."""
    return (f"{ZOOM_OBSERVER_INSTRUCTIONS}\n\n{_guidance_section(art)}"
            f"RUBRIC:\n{_rubric_block(art)}")


def synth_system(art) -> str:
    """Stable prefix for the final synthesis call."""
    examples = "\n\n---\n\n".join(art.few_shot_examples or [])
    return (
        f"{SYNTH_INSTRUCTIONS}\n\n"
        f"{_guidance_section(art)}"
        f"GOAL:\n{art.goal}\n\n"
        f"SETTING:\n{art.setting_summary}\n\n"
        f"RUBRIC DIMENSIONS:\n{json.dumps(art.rubric_dimensions, sort_keys=True, ensure_ascii=False, indent=2)}\n\n"
        f"STYLE GUIDE:\n{art.style_guide}\n\n"
        f"OUTPUT FORMAT:\n{art.output_format_spec}\n\n"
        f"UNCERTAINTY RULES:\n{art.uncertainty_rules}\n\n"
        f"EXAMPLE ANALYSES (match this voice):\n{examples}"
    )
