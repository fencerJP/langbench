# LangBench

Fast, reliable, **non-English-pivoted** benchmark for evaluating many-to-many text translation across **14 major world languages** (`en`, `zh`, `hi`, `es`, `ar`, `fr`, `pt`, `ru`, `id`, `ja`, `sw`, `tr`, `vi`, `ko`).

Evaluates two tracks without disclosing the source language:
- **Track 1 (`detect_single`)**: Auto-detect source language $\to$ 1 target language.
- **Track 2 (`detect_multi`)**: Auto-detect source language $\to$ 3 diverse target languages in a single JSON prompt.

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

# 3. Run benchmark on a local GGUF model (tiers: smoke, hard, fast, full)
.venv/bin/langbench run --tier hard --model /opt/models/Hy-MT3-7B/Hy-MT3-7B-Q4_K_M.gguf

# 4. Score semantic accuracy with an explicit Judge Model (MQM 0-100)
.venv/bin/langbench judge results/hard_Hy-MT3-7B.jsonl \
  --model /opt/models/Qwen-3.5-4B/Qwen3.5-4B-IQ4_NL.gguf \
  --judge-name Qwen3.5-4B-IQ4_NL

# 5. Generate comparative report with Final Overall Score & Judge Attribution
.venv/bin/langbench report results/hard_*.jsonl --out-md results/hard_report.md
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
