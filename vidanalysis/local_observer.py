"""Local Ollama vision observer (standalone helper for the Ollama Stage-2 processor).
 
"""
import json
import re
import sys
import urllib.request

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class OllamaObserver:
    """Per-segment vision observer backed by a local Ollama model."""

    def __init__(self, model, base_url="http://localhost:11434",
                 timeout=300.0, verbose=True, temperature=0.1):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.verbose = verbose
        self.temperature = temperature

    # -- public API ---------------------------------------------------------- #
    def observe(self, system_text, user_blocks, tag="observe", schema_hint=None):
        """Return a SEGMENT_OBS_SCHEMA-shaped dict for one window of frames.

        `schema_hint` overrides the default JSON-shape instruction — the packed
        observer passes one that also asks for a `zoom_requests` array.
        """
        images, text_lines = self._split_blocks(user_blocks)
        prompt = self._build_prompt(system_text, text_lines, schema_hint)
        raw = ""
        try:
            raw = self._generate(prompt, images)
            obs = self._parse(raw)
        except Exception as exc:  # noqa: BLE001 — never abort the run
            if self.verbose:
                print(f"[ollama-observer] {tag}: vision call failed "
                      f"({type(exc).__name__}: {exc}); empty observation",
                      file=sys.stderr)
            obs = None
        result = self._coerce(obs, text_lines)
        # Loud when parse yielded nothing usable — silent empties hide model issues.
        if self.verbose and not result["observations"]:
            sample = (raw or "")[:180].replace("\n", " ")
            print(f"[ollama-observer] {tag}: EMPTY observations "
                  f"(raw[:180]={sample!r})", file=sys.stderr)
        return result

    def generate_json(self, system_text, user_blocks, schema_hint, tag="gen"):
        """Raw JSON call: send text+image blocks, return the parsed dict (or None).

        Unlike observe(), this does NOT coerce to SEGMENT_OBS_SCHEMA — callers
        (claim decomposition, the verification pass) supply their own schema hint
        and interpret the result themselves.
        """
        images, text_lines = self._split_blocks(user_blocks)
        prompt = self._build_prompt(system_text, text_lines, schema_hint)
        try:
            raw = self._generate(prompt, images)
            return self._parse(raw)
        except Exception as exc:  # noqa: BLE001 — caller decides how to degrade
            if self.verbose:
                print(f"[ollama-observer] {tag}: call failed "
                      f"({type(exc).__name__}: {exc})", file=sys.stderr)
            return None

    # -- internals ----------------------------------------------------------- #
    @staticmethod
    def _split_blocks(user_blocks):
        images, text_lines = [], []
        for b in user_blocks:
            if b.get("type") == "image":
                data = b.get("source", {}).get("data")
                if data:
                    images.append(data)
            elif b.get("type") == "text":
                text_lines.append(b.get("text", ""))
        return images, text_lines

    _DEFAULT_SCHEMA_HINT = (
        "Return ONLY a JSON object with exactly these keys:\n"
        '  "time_range": string (e.g. "12.0-18.0s"),\n'
        '  "observations": array of objects '
        '{"t": string, "claim": string, "confidence": "high"|"med"|"low"},\n'
        '  "salient_moments": array of strings,\n'
        '  "uncertainty_notes": array of strings,\n'
        '  "carry_forward": string (<=40 words; factual state from THESE frames).\n'
        "Describe only what is visible. Anchor claims to the timestamps shown. "
        "Do not invent events. Output JSON only — no prose, no markdown fences, "
        "no <think> blocks."
    )

    @classmethod
    def _build_prompt(cls, system_text, text_lines, schema_hint=None):
        context = "\n".join(text_lines)
        return f"{system_text}\n\n{context}\n\n{schema_hint or cls._DEFAULT_SCHEMA_HINT}"

    def _generate(self, prompt, images):
        # think=false disables Qwen3.5 reasoning mode so "format":"json" returns
        # a parseable object instead of <think>…</think> + prose.
        payload = {
            "model": self.model,
            "prompt": prompt,
            "images": images,
            "stream": False,
            "format": "json",
            "think": False,
            "options": {"temperature": self.temperature},
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/generate", data=data,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return body.get("response", "") or ""

    @staticmethod
    def _strip_think(raw):
        return _THINK_RE.sub("", raw or "").strip()

    @classmethod
    def _parse(cls, raw):
        raw = cls._strip_think(raw)
        if not raw:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            start, end = raw.find("{"), raw.rfind("}")
            if start != -1 and end != -1 and end > start:
                try:
                    return json.loads(raw[start:end + 1])
                except json.JSONDecodeError:
                    return None
        return None

    def _coerce(self, obs, text_lines):
        time_range = self._infer_time_range(text_lines)
        if not isinstance(obs, dict):
            return self._empty(time_range)
        return {
            "time_range": str(obs.get("time_range") or time_range),
            "observations": self._coerce_observations(obs.get("observations")),
            "salient_moments": self._coerce_str_list(obs.get("salient_moments")),
            "uncertainty_notes": self._coerce_str_list(obs.get("uncertainty_notes")),
            "carry_forward": str(obs.get("carry_forward") or "")[:400],
            "zoom_requests": self._coerce_zoom_requests(obs.get("zoom_requests")),
        }

    @staticmethod
    def _coerce_zoom_requests(val):
        if not isinstance(val, list):
            return []
        out = []
        for z in val:
            if not isinstance(z, dict):
                continue
            reason = str(z.get("reason", "")).strip()
            dim = str(z.get("dimension", "")).strip()
            if not (reason or dim):
                continue
            out.append({
                "t": str(z.get("t", "")).strip(),
                "dimension": dim,
                "reason": reason,
                "region": str(z.get("region", "full")).strip().lower() or "full",
            })
        return out

    @staticmethod
    def _coerce_observations(val):
        if not isinstance(val, list):
            return []
        out = []
        for o in val:
            if isinstance(o, dict):
                conf = str(o.get("confidence", "low")).lower()
                if conf not in ("high", "med", "low"):
                    conf = "low"
                claim = str(o.get("claim", "")).strip()
                if claim:
                    out.append({"t": str(o.get("t", "")), "claim": claim,
                                "confidence": conf})
            elif isinstance(o, str) and o.strip():
                out.append({"t": "", "claim": o.strip(), "confidence": "low"})
        return out

    @staticmethod
    def _coerce_str_list(val):
        if isinstance(val, str):
            return [val] if val.strip() else []
        if not isinstance(val, list):
            return []
        return [str(x).strip() for x in val if str(x).strip()]

    @staticmethod
    def _infer_time_range(text_lines):
        ts = []
        for line in text_lines:
            ts += re.findall(r"t=([0-9]+(?:\.[0-9]+)?)s", line)
        if ts:
            return f"{ts[0]}-{ts[-1]}s"
        return "unknown"

    @staticmethod
    def _empty(time_range):
        return {
            "time_range": time_range,
            "observations": [],
            "salient_moments": [],
            "uncertainty_notes": ["local observer returned no parseable output"],
            "carry_forward": "",
            "zoom_requests": [],
        }


def ollama_generate_text(model, prompt, base_url="http://localhost:11434",
                         timeout=300.0):
    """Plain text generation via Ollama (used for the optional fully-local synth)."""
    payload = {"model": model, "prompt": prompt, "stream": False,
               "think": False, "options": {"temperature": 0.3}}
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/generate", data=data,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return (body.get("response") or "").strip()
