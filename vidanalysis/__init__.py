"""Domain-agnostic video analysis tool.

Stage 1 reverse-engineers a reusable analysis prompt from a representative video
+ example analyses; Stage 2 (stage2_main.py) applies it to new videos.
"""
from .artifact import AnalysisPrompt
from .config import Config
from .experiments import Experiment
from .stage1 import build_prompt

__all__ = ["Config", "AnalysisPrompt", "Experiment", "build_prompt"]
