"""Codebook coding.  

Loads a machine-readable codebook (experiment-1/codebook.json, derived from the
researcher's Codebook.docx), turns it into a prompt + JSON schema so an LLM can
answer every field for one video with a value + reasoning, and writes the result
to an Excel sheet (values only, matching the researcher's coding_sheet format) and
a per-video reasoning JSON. 
"""
from __future__ import annotations

import json
import os


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


CODING_SYSTEM = (
    "You are a behavioral coder applying a FIXED codebook to ONE first-person "
    "active-shooter simulation video (the camera is the player's eyes). You are "
    "given the codebook, a written analysis of the video, and grounding keyframes. "
    "For EACH field, choose EXACTLY ONE value from that field's allowed set by "
    "applying its decision rules, and give a brief reasoning (1-3 sentences) "
    "grounded in the analysis and the frames. Respect dependencies (e.g. answer "
    "S3 only if S2 = yes, otherwise its not_applicable value). "
    "S6 and S7 use OVERALL part of the analysis. "
    "When the record genuinely does not allow a determination, use 'uncertain'. Do NOT invent "
    "events — code only what the analysis and frames actually support. Output "
    "JSON only."
)


def render_codebook_text(cb):
    """Human-readable rendering of the codebook for the prompt."""
    out = ["CODEBOOK — code every field below for this video."]
    if cb.get("npc_note"):
        out.append(cb["npc_note"])
    for f in cb["fields"]:
        out.append("")
        out.append(f"{f['id'].upper()} — {f['name']}  (type: {f['type']})")
        out.append(f"Question: {f['question']}")
        if f.get("context"):
            out.append(f"Context: {f['context']}")
        dep = f.get("depends_on")
        if dep:
            out.append(f"Dependency: answer only if {dep['field'].upper()} = "
                       f"{dep['equals']}; otherwise code {dep['else_value']}.")
        out.append("Allowed values:")
        for v, d in f["values"].items():
            out.append(f"  - {v}: {d}" if d else f"  - {v}")
        if f.get("decision_rules"):
            out.append("Decision rules:")
            for r in f["decision_rules"]:
                out.append(f"  * {r}")
    return "\n".join(out)


def build_schema(cb):
    """JSON schema: one object per field with {value: enum, reasoning: string}."""
    props, req = {}, []
    for f in cb["fields"]:
        props[f["id"]] = {
            "type": "object",
            "properties": {
                "value": {"type": "string", "enum": list(f["values"].keys())},
                "reasoning": {"type": "string"},
            },
            "required": ["value", "reasoning"],
            "additionalProperties": False,
        }
        req.append(f["id"])
    return {"type": "object", "properties": props, "required": req,
            "additionalProperties": False}


def enforce_dependencies(cb, coding):
    """Force a field to its dependency's else_value when the precondition fails
    (belt-and-suspenders on top of the prompt instruction)."""
    for f in cb["fields"]:
        dep = f.get("depends_on")
        if not dep:
            continue
        got = (coding.get(dep["field"]) or {}).get("value")
        if got != dep["equals"]:
            coding.setdefault(f["id"], {})["value"] = dep["else_value"]
    return coding


def coding_to_row(cb, coding, video_id):
    """Values-only row dict in the researcher's exact column order."""
    vals = {"video_id": video_id, "notes": ""}
    for f in cb["fields"]:
        vals[f["column"]] = (coding.get(f["id"]) or {}).get("value", "")
    return {c: vals.get(c, "") for c in cb["xlsx_columns"]}


def append_xlsx(cb, row, path, sheet="coder_llm"):
    """Append/update one video's row in an .xlsx that mirrors the coding sheet.
    Creates the file + header on first use; updates the row if video_id exists."""
    import openpyxl
    cols = cb["xlsx_columns"]
    need_header = False
    if os.path.exists(path):
        wb = openpyxl.load_workbook(path)
        if sheet in wb.sheetnames:
            ws = wb[sheet]
        else:
            ws = wb.create_sheet(sheet)
            need_header = True
    else:
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = sheet
        need_header = True
    if need_header:                              # do NOT probe cells first (shifts row)
        ws.append(cols)
    vid = str(row.get("video_id"))
    target = None
    for r in range(2, ws.max_row + 1):
        if str(ws.cell(r, 1).value) == vid:
            target = r
            break
    if target is None:
        ws.append([row.get(c, "") for c in cols])
    else:
        for ci, c in enumerate(cols, start=1):
            ws.cell(target, ci, row.get(c, ""))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    wb.save(path)


def write_reasoning_json(cb, coding, video_id, path):
    """Per-video value + reasoning for every field."""
    out = {"video_id": video_id, "fields": {}}
    for f in cb["fields"]:
        c = coding.get(f["id"]) or {}
        out["fields"][f["id"]] = {"name": f["name"], "value": c.get("value", ""),
                                  "reasoning": c.get("reasoning", "")}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)


def rebuild_xlsx(cb, coding_dir, xlsx_path, sheet="coder_llm"):
    """(Re)build the coding sheet from every <video>.coding.json in coding_dir.
    The per-video JSONs are the source of truth; this folds them into one sheet.
    Use it when the .xlsx was locked (open in Excel) during a run. Rows are keyed
    by video_id, so existing rows for other videos are preserved."""
    import glob
    rows = []
    for jp in sorted(glob.glob(os.path.join(coding_dir, "*.coding.json"))):
        with open(jp, encoding="utf-8") as fh:
            data = json.load(fh)
        coding = {fid: {"value": fv.get("value", "")}
                  for fid, fv in data.get("fields", {}).items()}
        append_xlsx(cb, coding_to_row(cb, coding, data.get("video_id", "")),
                    xlsx_path, sheet=sheet)
        rows.append(data.get("video_id", ""))
    return rows


if __name__ == "__main__":  # python -m vidanalysis.codebook rebuild <coding_dir> [codebook.json] [xlsx]
    import sys
    if len(sys.argv) >= 3 and sys.argv[1] == "rebuild":
        coding_dir = sys.argv[2]
        cb_path = sys.argv[3] if len(sys.argv) > 3 else "experiment-1/codebook.json"
        xlsx = (sys.argv[4] if len(sys.argv) > 4
                else os.path.join(os.path.dirname(coding_dir.rstrip("/\\")),
                                  "coding_sheet_llm.xlsx"))
        rows = rebuild_xlsx(load(cb_path), coding_dir, xlsx)
        print(f"rebuilt {xlsx} from {len(rows)} coding JSON(s): {', '.join(rows)}")
    else:
        print("usage: python -m vidanalysis.codebook rebuild <coding_dir> "
              "[codebook.json] [xlsx]")
