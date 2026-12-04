#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

JUDGE_URL="https://openrouter.ai/api/v1"
KEY_FILE=".secret/.openrouter-key"
JUDGE_MODEL="google/gemini-4-hydrogen"
JUDGE_NAME="google/gemini-4-hydrogen (OpenRouter)"
CONCURRENCY=8

declare -a MODELS=(
  "MiniTranslator-2B|/mnt/Scratch/model_testing/MiniTranslator-2B/MiniTranslator-2B-Q4_K_M.gguf|direct_user_nothink"
  "plamo-3-translate-8B|/opt/models/plamo-3-translate-8B/plamo-3-translate-8b-Q4_K_M.gguf|pfml_header"
  "Hy-MT2-7B|/mnt/Scratch/model_testing/Hy-MT2-7B/Hy-MT2-7B-Q4_K_M.gguf|standard_chat"
  "Hy-MT3-7B|/opt/models/Hy-MT3-7B/Hy-MT3-7B-Q4_K_M.gguf|standard_chat"
  "Index-Translate-9B|/mnt/Scratch/model_testing/Index-Translate-9B/Index-Translate-9B.IQ4_XS.gguf|standard_nothink"
  "Confucius4-T3PO|/mnt/Scratch/model_testing/Confucious4-T3P0/Confucius4-T3PO-Q5_K_M.gguf|simul_streaming"
  "Hy-MT2-30B-A3B|/mnt/Scratch/model_testing/Hy-MT2-30B-A3B/Hy-MT2-30B-A3B-Q4_K_M.gguf|standard_chat"
  "Hy-MT3-30B-A3B|/opt/models/Hy-MT3-30B-A3B/Hy-MT3-30B-A3B-Q4_K_M.gguf|standard_chat"
  "translategemma-27B|/opt/models/translategemma-27B/translategemma-27b-it-Q4_K_S.gguf|gemma_raw"
  "Qwen3.8-27B-Cold-Fusion|/mnt/Scratch/model_testing/Qwen3.8-27B-Cold-Fusion/Qwen3.8-27B-Cold-Fusion-Q8_0.gguf|standard_nothink"
)

mkdir -p results

for entry in "${MODELS[@]}"; do
  IFS='|' read -r name path tmpl <<< "$entry"
  out_jsonl="results/full_${name}.jsonl"
  echo "[$(date -Is)] === Running FULL tier (910 prompts / 1190 targets, template=${tmpl}) on ${name} ==="
  .venv/bin/langbench run \
    --tier full \
    --model "$path" \
    --name "$name" \
    --template "$tmpl" \
    --threads 8 \
    --ctx-size 2048 \
    --out "$out_jsonl"

  echo "[$(date -Is)] === Judging ${out_jsonl} with ${JUDGE_NAME} (concurrency=${CONCURRENCY}) ==="
  .venv/bin/langbench judge "$out_jsonl" \
    --base-url "$JUDGE_URL" \
    --api-key-file "$KEY_FILE" \
    --remote-model "$JUDGE_MODEL" \
    --judge-name "$JUDGE_NAME" \
    --concurrency "$CONCURRENCY"

  echo "[$(date -Is)] === Updating results/full_report.md ==="
  .venv/bin/langbench report results/full_*.jsonl \
    --out-md results/full_report.md \
    --out-json results/full_report.json \
    --title "LangBench 10-Model Full 3-Track Translation Accuracy Report"
done

echo "[$(date -Is)] === ALL 10 MODELS COMPLETE ==="
