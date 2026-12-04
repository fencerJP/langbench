# LangBench

Fast, reliable, **non-English-pivoted** benchmark for evaluating many-to-many text translation across **14 major world languages** (`en`, `zh`, `hi`, `es`, `ar`, `fr`, `pt`, `ru`, `id`, `ja`, `sw`, `tr`, `vi`, `ko`).

Evaluates three tracks without disclosing the source language:
- **T1 (Single) (`detect_single`)**: Auto-detect source language $\to$ 1 target language (`low` / `medium` difficulty).
- **T2 (Multi) (`detect_multi`)**: Auto-detect source language $\to$ 3 diverse target languages in a single JSON prompt (`low` / `medium` difficulty).
- **T3 (Hard) (`hard_challenge`)**: Auto-detect source language $\to$ 1 target language on `hard` slang, technical jargon, and complex syntax items.

## Installation

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

## Quickstart

```bash
# 1. Download FLORES, NTREX-128, and WMT24++ for all 14 languages
.venv/bin/langbench download --out /mnt/Media/Downloads/databank/translation

# 2. Build unified 14-way corpus and smoke/fast/full manifests
.venv/bin/langbench build-manifests --databank /mnt/Media/Downloads/databank/translation

# 3. Inspect or override prompt templates (--template, --disable-thinking/--enable-thinking, --no-system-prompt)
.venv/bin/langbench list-templates
.venv/bin/langbench run --tier smoke --model /opt/models/Hy-MT3-7B/Hy-MT3-7B-Q4_K_M.gguf
.venv/bin/langbench run --tier smoke --model /mnt/Scratch/model_testing/MiniTranslator-2B/MiniTranslator-2B-Q4_K_M.gguf --template direct_user_nothink --disable-thinking

# 4. Score semantic accuracy with google/gemini-4-hydrogen (or a local Judge Model)
.venv/bin/langbench judge results/smoke_*.jsonl \
  --base-url https://openrouter.ai/api/v1 \
  --api-key-file .secret/.openrouter-key \
  --remote-model google/gemini-4-hydrogen \
  --judge-name "google/gemini-4-hydrogen (OpenRouter)" \
  --concurrency 8

# Or run the full unattended 5-model benchmark (910 prompts / 1,190 targets each)
./scripts/run_full_benchmark.sh

# 5. Generate comparative report with 100% prompt parity, Final Overall Score & Judge Attribution
.venv/bin/langbench report results/smoke_*.jsonl --out-md results/smoke_report.md
```

## Multi-Model Consensus Gap-Filling

To fill missing references in an incomplete parallel dataset using $\ge 3$ models via Minimum Bayes Risk (chrF++ medoid):

```bash
.venv/bin/langbench fill-gaps incomplete.jsonl filled.jsonl \
  --model /path/to/model1.gguf \
  --model /path/to/model2.gguf \
  --model /path/to/model3.gguf
```

## Testing

```bash
.venv/bin/pytest -v
```
