LLM-GUIDED QUALITATIVE VIDEO ANALYSIS (anonymized for review)

WHAT IT DOES:
- Stage 1 turns a researcher's hand-written example analyses into a reusable "recipe" (rubric, style, uncertainty rules).
- Stage 2 applies the recipe to each video: local vision model (Ollama, qwen3.5:9b) observes the frames, Claude writes a timestamped narrative, Gemini adds an audio timeline, and Claude codes the narrative against a codebook.
- Stage 3 reads all narratives together and finds recurring behavior patterns (one Claude call, no codebook or rubric).

FILES:
- stage1_build_prompt.py — Stage 1: builds experiment-1/analysis_prompt.json
- stage2_main.py — Stage 2: narrative (#N.lean.txt), audio timeline (#N.lean.audio.*), codebook coding (coding/#N.coding.json)
- stage3_patterns.py — Stage 3: patterns.json / patterns.xlsx
- vidanalysis/ — shared code (frame sampling, local observer, prompts, Claude wrapper, codebook pass)
- audio_timeline/ — audio extraction and Gemini event timeline

EXPERIMENT-1 (50 first-person clips of a virtual school-shooting scenario):
- input/ — example analysis, goal, guidance (Stage 1 inputs)
- analysis_prompt.json — the recipe
- codebook.json — the 9-field codebook
- output/stage2-results/IRB_v6run, IRB_v7run, IRB_v8run — Stage 2 outputs for videos 1–20, 21–40, 41–50
- llm_codes_1_50.xlsx — LLM codes for all 50 videos, with reasoning
- output/stage3-results/First run — Stage 3 patterns over the 50 narratives
- Not included: the study videos and the human coders' sheets (human-subjects data).

SETUP:
- Python 3.10+, ffmpeg/ffprobe on PATH, Ollama running with qwen3.5:9b
- pip install -r requirements.txt openpyxl
- Set ANTHROPIC_API_KEY (required) and GEMINI_API_KEY (audio; optional, add --no-audio to skip)

HOW TO RUN:
- Stage 1:
  python stage1_build_prompt.py --experiment experiment-1
- Stage 2 (videos in experiment-1/process/):
  python stage2_main.py --experiment experiment-1 --codebook experiment-1/codebook.json --vision-model qwen3.5:9b --observer-workers 4 --base-fps 4 --long-edge 1440 --frames-per-segment 6 --no-recheck --no-resample
- Stage 3:
  python stage3_patterns.py --analyses experiment-1/output/stage2-results/IRB_v6run experiment-1/output/stage2-results/IRB_v7run experiment-1/output/stage2-results/IRB_v8run --out experiment-1/output/stage3-results/new
- Add --dry-run to Stage 1 or 2 to see the cost estimate without calling any API.

NOTES:
- LLM outputs are not deterministic: re-running gives similar, not identical, text.
- The included Stage 3 result was made with an earlier version of stage3_patterns.py.
