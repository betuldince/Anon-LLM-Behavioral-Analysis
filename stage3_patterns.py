#!/usr/bin/env python
"""Stage 3 — inductive pattern discovery over Stage 2 analyses.
 
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vidanalysis import Config  # noqa: E402
from vidanalysis.llm import LLM  # noqa: E402


SYSTEM = (

    "You are a qualitative researcher finding pattern on a set of written descriptions, each labeled with an ID. Read the whole dataset and report the patterns actually in it: recurring behaviors, situations, sequences, or ways things unfold that show up across multiple descriptions. Rules: — Derive every category ONLY from what recurs in these texts. Do not impose any external framework, theory, or expected set of dimensions. — Every category must describe WHAT THE SUBJECT DID: their behavior, decisions, movements, or responses. Do NOT create categories describing fixed properties of the environment. — Where a pattern involves a spoken instruction or external event, define the category by HOW THE SUBJECT RESPONDED to it. — A description may belong to SEVERAL categories. Do not force each one into a single bucket. — Report as many categories as the corpus genuinely supports. — A category must appear in at least TWO descriptions. — For each category give a short title, a one-sentence definition grounded in what the texts say, every ID that exhibits it, and AT MOST TWO verbatim quotes (25 words or fewer) with the ID they came from. Never invent an ID or a quote."
    
    "Output JSON only."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "categories": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "definition": {"type": "string"},
                    "video_ids": {"type": "array", "items": {"type": "string"}},
                    "evidence": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "video_id": {"type": "string"},
                                "quote": {"type": "string"},
                            },
                            "required": ["video_id", "quote"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["title", "definition", "video_ids", "evidence"],
                "additionalProperties": False,
            },
        },
        "uncertain_observations": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["categories", "uncertain_observations"],
    "additionalProperties": False,
}


def _vid(path):
    """'#12.lean.txt' -> '12'."""
    base = os.path.basename(path)
    m = re.match(r"#?(\d+)", base)
    return m.group(1) if m else os.path.splitext(base)[0]


def collect(dirs, pattern="*.lean.txt", strip_after=None):
    """Read every analysis text under the given directories, keyed by video id.

    `strip_after` drops everything from that marker onward. Used to remove the
    closing 'Overall:' passage, which is the interpretive layer where the Stage 1
    guidance imposed its own vocabulary -- keeping only the observational body
    means a pattern found here rests on described events, not on our labels.
    """
    out = {}
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, pattern))):
            text = open(p, encoding="utf-8").read().strip()
            if strip_after:
                i = text.find(strip_after)
                if i >= 0:
                    text = text[:i].strip()
            if text:
                out[_vid(p)] = text
    return dict(sorted(out.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit()
                       else 1 << 30))


def build_user(texts):
    parts = [f"There are {len(texts)} descriptions in this corpus.\n"]
    for vid, t in texts.items():
        parts.append(f"===== DESCRIPTION {vid} =====\n{t}\n")
    parts.append(
        "Read the whole corpus, then report the recurring patterns you find. "
        "Remember: a description may fall under several categories, and the "
        "number of categories is whatever the corpus supports. JSON only."
    )
    return [{"type": "text", "text": "\n".join(parts)}]


def write_outputs(result, texts, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    jpath = os.path.join(out_dir, "patterns.json")
    with open(jpath, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)

    import openpyxl
    from openpyxl.styles import Alignment, Font, PatternFill
    hdr, fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="7030A0")

    def style(ws, widths):
        for c in ws[1]:
            c.font, c.fill = hdr, fill
            c.alignment = Alignment(vertical="center")
        for i, w in enumerate(widths, 1):
            ws.column_dimensions[openpyxl.utils.get_column_letter(i)].width = w
        ws.freeze_panes = "B2"

    cats = result.get("categories", [])
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "categories"
    ws.append(["category", "definition", "n_videos", "video_ids"])
    for c in cats:
        ids = [str(v) for v in c.get("video_ids", [])]
        ws.append([c.get("title", ""), c.get("definition", ""), len(ids),
                   ", ".join(ids)])
    style(ws, [38, 80, 10, 60])

    # video x category incidence matrix -- the multi-label view, and the thing
    # you can cross-tabulate against the codebook codes later.
    vids = list(texts.keys())
    wm = wb.create_sheet("matrix")
    wm.append(["video_id"] + [c.get("title", "") for c in cats] + ["n_categories"])
    for v in vids:
        row = [v]
        hits = 0
        for c in cats:
            hit = 1 if str(v) in {str(x) for x in c.get("video_ids", [])} else 0
            hits += hit
            row.append(hit)
        wm.append(row + [hits])
    style(wm, [10] + [22] * len(cats) + [14])

    we = wb.create_sheet("evidence")
    we.append(["category", "video_id", "quote"])
    for c in cats:
        for e in c.get("evidence", []):
            we.append([c.get("title", ""), str(e.get("video_id", "")),
                       e.get("quote", "")])
    style(we, [38, 10, 130])

    wu = wb.create_sheet("uncertain")
    wu.append(["uncertain_observation"])
    for u in result.get("uncertain_observations", []):
        wu.append([u])
    style(wu, [140])

    xpath = os.path.join(out_dir, "patterns.xlsx")
    wb.save(xpath)
    return jpath, xpath


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analyses", nargs="+", required=True,
                    help="directories holding Stage 2 analysis texts")
    ap.add_argument("--pattern", default="*.lean.txt",
                    help="filename glob within each directory")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--strip-after", default="Overall",
                    help="drop everything from this marker onward in each text "
                         "(default 'Overall': keeps the observational body and "
                         "discards the interpretive summary). Pass '' to keep all.")
    ap.add_argument("--model", default=None, help="override the synthesis model")
    ap.add_argument("--max-tokens", type=int, default=32000,
                    help="output cap; listing every video id plus quotes for an "
                         "unbounded number of categories is verbose, so this "
                         "needs plenty of headroom or the JSON truncates")
    ap.add_argument("--timeout", type=float, default=900.0,
                    help="explicit request timeout in seconds")
    ap.add_argument("--effort", default=None)
    args = ap.parse_args()

    texts = collect(args.analyses, args.pattern, strip_after=args.strip_after or None)
    if not texts:
        sys.exit("ERROR: no analysis texts found.")
    chars = sum(len(t) for t in texts.values())
    print(f"[stage3] {len(texts)} descriptions, ~{chars:,} chars "
          f"(~{chars // 4:,} tokens) -> one call", file=sys.stderr)

    cfg = Config()
    model = args.model or cfg.synth_model
    result = LLM(cfg).structured(model, SYSTEM, build_user(texts), SCHEMA,
                                 max_tokens=args.max_tokens, effort=args.effort,
                                 adaptive=True, tag="stage3-patterns",
                                 timeout=args.timeout)

    cats = result.get("categories", [])
    print(f"[stage3] {len(cats)} categories", file=sys.stderr)
    for c in cats:
        ids = [str(v) for v in c.get("video_ids", [])]
        print(f"  - {c.get('title','')}  (n={len(ids)}): {', '.join(ids)}",
              file=sys.stderr)
    jpath, xpath = write_outputs(result, texts, args.out)
    print(f"[stage3] wrote {jpath}\n[stage3] wrote {xpath}", file=sys.stderr)


if __name__ == "__main__":
    main()
