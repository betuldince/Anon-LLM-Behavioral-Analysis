"""Layer 2 — claim-level verification pass (entity-agnostic anti-hallucination).

 
"""
import re
import sys

from .encode import image_block, to_jpeg_b64

_DECOMPOSE_SYSTEM = (
    "You split a video analysis into atomic factual claims for fact-checking. "
    "A claim is ONE asserted fact, action, or observation, with its timestamp if "
    "the text gives one. Split compound sentences (clauses joined by 'and', "
    "em-dashes, semicolons) into separate claims. Ignore the final 'Overall:' "
    "summary sentence. Keep each claim short and self-contained (repeat the "
    "subject, e.g. 'the player', instead of 'he')."
)
_DECOMPOSE_HINT = (
    'Return ONLY JSON: {"claims":[{"t":"<seconds or range, e.g. 63 or 62-63.5, '
    'or empty if none>","text":"<the claim>"}]}. JSON only — no prose, no '
    "markdown, no <think> blocks."
)

_VERIFY_SYSTEM = (
    "You are a strict fact-checker for a video analysis. You are shown a few "
    "still frames from one moment of a video (each labeled with its timestamp) "
    "and a numbered list of statements the analysis made about that moment. Judge "
    "EACH statement using ONLY these frames:\n"
    "- 'supported'   : the frames clearly show it.\n"
    "- 'unsupported' : the frames contradict it, or show something else / nobody "
    "of the sort. If a statement claims a person, character, crowd, or object "
    "you do NOT actually see in the frames, mark it 'unsupported' — a dark shape, "
    "shadow, doorway, furniture, or appliance is NOT a person.\n"
    "- 'unverifiable': you genuinely cannot tell from these frames (off-screen, "
    "occluded, too small). Statements about SOUNDS, SPEECH, or AUDIO cannot be "
    "judged from frames — always mark those 'unverifiable'.\n"
    "Be skeptical and literal: do not assume continuity or fill in what is not "
    "shown. Judge only these frames."
)
_VERIFY_HINT = (
    'Return ONLY JSON: {"verdicts":[{"i":<statement number>,"verdict":'
    '"supported"|"unsupported"|"unverifiable","note":"<brief reason>"}]}. '
    "Include every statement number exactly once. JSON only — no prose, no "
    "markdown, no <think> blocks."
)

# A claim whose text is clearly about audio is never struck by a frame check.
_AUDIO_RE = re.compile(
    r"\b(audib|hear|heard|voice|says|shout|announc|PA\b|loudspeaker|gunshot|"
    r"shot|crying|scream|sound|said|dialogue|spoke|speak)", re.IGNORECASE)


def verify(text, kept, observer, jpeg_quality=80, window_s=1.5, bin_gap_s=3.0,
           max_frames_per_bin=6, verbose=True):
    """Return a report dict:

        {"checked": int, "unsupported": [claim_text, ...],
         "verdicts": [{"text","t","verdict","note"}, ...]}

    `observer` is an OllamaObserver (used for both the text decomposition and the
    vision grounding). Never raises — any failure degrades to "nothing flagged".
    """
    claims = _decompose(text, observer, verbose)
    if not claims:
        return {"checked": 0, "unsupported": [], "verdicts": []}

    anchored = [(c, t) for c in claims for t in [_parse_t(c.get("t"))] if t is not None]
    if verbose:
        print(f"[verify] {len(claims)} claims ({len(anchored)} timestamped) to check",
              file=sys.stderr)

    verdicts = []
    for group in _bin_claims(anchored, bin_gap_s):
        verdicts += _verify_bin(group, kept, observer, jpeg_quality,
                                window_s, max_frames_per_bin, verbose)

    unsupported = [v["text"] for v in verdicts if v["verdict"] == "unsupported"]
    if verbose:
        n_us = len(unsupported)
        print(f"[verify] checked {len(verdicts)} anchored claims -> "
              f"{n_us} unsupported, "
              f"{sum(1 for v in verdicts if v['verdict']=='unverifiable')} unverifiable",
              file=sys.stderr)
    return {"checked": len(verdicts), "unsupported": unsupported, "verdicts": verdicts}


# --------------------------------------------------------------------------- #
def _decompose(text, observer, verbose):
    blocks = [{"type": "text", "text": "Analysis to split:\n\n" + text}]
    obj = observer.generate_json(_DECOMPOSE_SYSTEM, blocks, _DECOMPOSE_HINT,
                                 tag="verify-decompose")
    claims = None
    if isinstance(obj, dict) and isinstance(obj.get("claims"), list):
        claims = [{"t": str(c.get("t", "")), "text": str(c.get("text", "")).strip()}
                  for c in obj["claims"]
                  if isinstance(c, dict) and str(c.get("text", "")).strip()]
    if not claims:                       # fall back to a deterministic split
        claims = _heuristic_split(text)
        if verbose:
            print("[verify] decomposition model returned nothing usable; "
                  "using heuristic clause split", file=sys.stderr)
    return claims


def _heuristic_split(text):
    """Deterministic fallback: split on sentence/clause boundaries, attach the
    nearest preceding 't=Xs' timestamp to each fragment."""
    body = re.split(r"\bOverall:", text)[0]           # drop the summary sentence
    frags = re.split(r"(?<=[.;])\s+|\s+—\s+", body)
    claims, last_t = [], ""
    for f in frags:
        f = f.strip()
        if len(f) < 8:
            continue
        m = re.findall(r"t[=~]?\s*([0-9]+(?:\.[0-9]+)?(?:\s*[-–]\s*[0-9]+(?:\.[0-9]+)?)?)\s*s", f)
        if m:
            last_t = m[0].replace(" ", "")
        claims.append({"t": last_t, "text": f})
    return claims


def _bin_claims(anchored, bin_gap_s):
    """Group timestamp-anchored claims into time-local bins so each verifier call
    covers one moment's worth of claims against that moment's frames."""
    groups, cur = [], []
    for claim, t in sorted(anchored, key=lambda ct: ct[1]):
        if cur and t - cur[0][1] > bin_gap_s:
            groups.append(cur)
            cur = []
        cur.append((claim, t))
    if cur:
        groups.append(cur)
    return groups


def _verify_bin(group, kept, observer, jpeg_quality, window_s, max_frames, verbose):
    lo = group[0][1] - window_s
    hi = group[-1][1] + window_s
    frames = [f for f in kept if lo <= f.t_seconds <= hi]
    if not frames:                       # nearest single frame as a fallback
        mid = (group[0][1] + group[-1][1]) / 2.0
        frames = [min(kept, key=lambda f: abs(f.t_seconds - mid))] if kept else []
    if len(frames) > max_frames:
        step = len(frames) / max_frames
        frames = [frames[int(i * step)] for i in range(max_frames)]

    blocks = [{"type": "text",
               "text": "Statements to check (judge each ONLY from the frames below):"}]
    for i, (claim, _t) in enumerate(group):
        blocks.append({"type": "text", "text": f"[{i}] {claim['text']}"})
    blocks.append({"type": "text", "text": "Frames for this moment:"})
    for f in frames:
        blocks.append({"type": "text", "text": f"t={f.t_seconds:.1f}s"})
        blocks.append(image_block(to_jpeg_b64(f.image, jpeg_quality)))

    t0, t1 = group[0][1], group[-1][1]
    obj = observer.generate_json(_VERIFY_SYSTEM, blocks, _VERIFY_HINT,
                                 tag=f"verify@{t0:.0f}-{t1:.0f}s")
    verdict_map = {}
    if isinstance(obj, dict) and isinstance(obj.get("verdicts"), list):
        for v in obj["verdicts"]:
            if isinstance(v, dict) and "i" in v:
                try:
                    verdict_map[int(v["i"])] = (str(v.get("verdict", "")).lower().strip(),
                                                str(v.get("note", "")))
                except (ValueError, TypeError):
                    continue

    out = []
    for i, (claim, t) in enumerate(group):
        verdict, note = verdict_map.get(i, ("unverifiable", "no verdict returned"))
        if verdict not in ("supported", "unsupported", "unverifiable"):
            verdict = "unverifiable"
        # Never strike an audio/speech/sound claim on a frames-only check.
        if verdict == "unsupported" and _AUDIO_RE.search(claim["text"]):
            verdict, note = "unverifiable", "audio claim — not judged from frames"
        out.append({"text": claim["text"], "t": claim.get("t", ""),
                    "verdict": verdict, "note": note})
    return out


def _parse_t(val):
    if val is None:
        return None
    m = re.search(r"[0-9]+(?:\.[0-9]+)?", str(val))
    return float(m.group(0)) if m else None
