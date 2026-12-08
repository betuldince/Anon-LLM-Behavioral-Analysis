"""Experiment-folder conventions.

    experiment-N/
      input/                 Stage 1 feed:
        *.mov (+ mp4/…)      one or more representative videos
        *.txt                hand-written example analyses
                             (files named guidance*.txt and goal.txt are excluded)
        guidance.txt         optional freeform "what to focus on" doc
        goal.txt             optional one-line goal (overridden by --goal)
      analysis_prompt.json   Stage 1 output (the reusable recipe)
      process/               videos Stage 2 analyzes
      output/                Stage 2 writes <videoname>.txt here
"""
import os

VIDEO_EXTS = (".mov", ".mp4", ".m4v", ".avi", ".mkv", ".webm")


def _videos_in(d):
    if not os.path.isdir(d):
        return []
    return sorted(os.path.join(d, f) for f in os.listdir(d)
                  if f.lower().endswith(VIDEO_EXTS))


class Experiment:
    def __init__(self, root):
        self.root = os.path.abspath(root)
        self.input_dir = os.path.join(self.root, "input")
        self.process_dir = os.path.join(self.root, "process")
        self.output_dir = os.path.join(self.root, "output")
        self.artifact = os.path.join(self.root, "analysis_prompt.json")

    def input_videos(self):
        return _videos_in(self.input_dir)

    def process_videos(self):
        return _videos_in(self.process_dir)

    def example_texts(self):
        if not os.path.isdir(self.input_dir):
            return []
        out = []
        for f in sorted(os.listdir(self.input_dir)):
            low = f.lower()
            if low.endswith(".txt") and not low.startswith("guidance") and low != "goal.txt":
                out.append(os.path.join(self.input_dir, f))
        return out

    def guidance(self):
        p = os.path.join(self.input_dir, "guidance.txt")
        return open(p, encoding="utf-8").read().strip() if os.path.isfile(p) else ""

    def goal(self):
        p = os.path.join(self.input_dir, "goal.txt")
        return open(p, encoding="utf-8").read().strip() if os.path.isfile(p) else ""
