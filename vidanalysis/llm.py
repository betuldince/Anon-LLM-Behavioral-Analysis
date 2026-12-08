"""Thin Anthropic wrapper: cached prefixes, model tiering, structured output,
streamed synthesis, and usage logging.
 
"""
import json
import sys

import anthropic

_EFFORT_PREFIXES = (
    "claude-opus-4-5", "claude-opus-4-6", "claude-opus-4-7", "claude-opus-4-8",
    "claude-sonnet-5", "claude-sonnet-4-6", "claude-fable-5", "claude-mythos-5",
)


def _supports_effort(model: str) -> bool:
    return any(model.startswith(p) for p in _EFFORT_PREFIXES)


# Adaptive/disabled thinking config is available on the same 4.6+ tier.
_supports_thinking_cfg = _supports_effort


class LLM:
    def __init__(self, cfg):
        self.cfg = cfg
        self.client = anthropic.Anthropic(max_retries=cfg.max_retries)
        self.call_count = 0
        self.last_usage = None
        self.totals = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}

    # -- internals ----------------------------------------------------------- #
    def _cached_system(self, text: str) -> list:
        return [{"type": "text", "text": text,
                 "cache_control": {"type": "ephemeral"}}]

    def _record(self, usage, tag: str) -> None:
        self.call_count += 1
        self.last_usage = usage
        cr = getattr(usage, "cache_read_input_tokens", 0) or 0
        cw = getattr(usage, "cache_creation_input_tokens", 0) or 0
        self.totals["input"] += getattr(usage, "input_tokens", 0) or 0
        self.totals["output"] += getattr(usage, "output_tokens", 0) or 0
        self.totals["cache_read"] += cr
        self.totals["cache_write"] += cw
        if self.cfg.verbose:
            print(
                f"[llm] {tag}: in={getattr(usage,'input_tokens',0)} "
                f"out={getattr(usage,'output_tokens',0)} "
                f"cache_write={cw} cache_read={cr}",
                file=sys.stderr,
            )

    def _thinking(self, model: str, adaptive: bool):
        if not _supports_thinking_cfg(model):
            return None
        return {"type": "adaptive"} if adaptive else {"type": "disabled"}

    def _output_config(self, model, schema=None, effort=None):
        oc = {}
        if schema is not None:
            oc["format"] = {"type": "json_schema", "schema": schema}
        if effort and _supports_effort(model):
            oc["effort"] = effort
        return oc or None

    # -- public API ---------------------------------------------------------- #
    def structured(self, model, system_text, user_blocks, schema,
                   max_tokens=1500, effort=None, adaptive=False, tag="structured",
                   timeout=None):
        kwargs = dict(
            model=model,
            max_tokens=max_tokens,
            system=self._cached_system(system_text),
            messages=[{"role": "user", "content": user_blocks}],
        )
        if timeout is not None:      # large max_tokens makes the SDK's auto-timeout
            kwargs["timeout"] = timeout   # demand streaming; an explicit one opts out
        oc = self._output_config(model, schema=schema, effort=effort)
        if oc:
            kwargs["output_config"] = oc
        thinking = self._thinking(model, adaptive)
        if thinking:
            kwargs["thinking"] = thinking
        resp = self.client.messages.create(**kwargs)
        self._record(resp.usage, tag)
        text = next(b.text for b in resp.content if b.type == "text")
        return json.loads(text)

    def text(self, model, system_text, user_blocks, max_tokens=2000,
             effort=None, adaptive=True, tag="text"):
        """Non-structured, non-streaming (short outputs like the style guide)."""
        kwargs = dict(
            model=model,
            max_tokens=max_tokens,
            system=self._cached_system(system_text),
            messages=[{"role": "user", "content": user_blocks}],
        )
        oc = self._output_config(model, effort=effort)
        if oc:
            kwargs["output_config"] = oc
        thinking = self._thinking(model, adaptive)
        if thinking:
            kwargs["thinking"] = thinking
        resp = self.client.messages.create(**kwargs)
        self._record(resp.usage, tag)
        return "".join(b.text for b in resp.content if b.type == "text").strip()

    def synth(self, model, system_text, user_blocks, max_tokens=4000,
              effort="high", tag="synth"):
        """Final synthesis: adaptive thinking + streaming (avoids HTTP timeouts)."""
        kwargs = dict(
            model=model,
            max_tokens=max_tokens,
            system=self._cached_system(system_text),
            messages=[{"role": "user", "content": user_blocks}],
        )
        oc = self._output_config(model, effort=effort)
        if oc:
            kwargs["output_config"] = oc
        thinking = self._thinking(model, adaptive=True)
        if thinking:
            kwargs["thinking"] = thinking
        with self.client.messages.stream(**kwargs) as stream:
            msg = stream.get_final_message()
        self._record(msg.usage, tag)
        return "".join(b.text for b in msg.content if b.type == "text").strip()
