"""The reusable Stage-1 output: a human-editable JSON artifact.

Captures the researcher's implicit rubric, voice, output format, and uncertainty
rules. Stage 2 loads it and never needs the original examples again  
"""
import json
from dataclasses import asdict, dataclass, field, fields


@dataclass
class AnalysisPrompt:
    version: int = 1
    goal: str = ""
    analysis_guidance: str = ""
    setting_summary: str = ""
    rubric_dimensions: list = field(default_factory=list)
 
    recheck_triggers: list = field(default_factory=list)
    style_guide: str = ""
    output_format_spec: str = ""
    uncertainty_rules: str = ""
    timestamp_convention: str = ""
    few_shot_examples: list = field(default_factory=list)
    models: dict = field(default_factory=lambda: {
        "observer": "claude-sonnet-5", "synth": "claude-opus-4-8"})

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(asdict(self), fh, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "AnalysisPrompt":
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})
