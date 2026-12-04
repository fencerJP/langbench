# Changelog

## [0.6.0] - 2026-12-04
### Added
- Structured `PROMPT_TEMPLATES` registry (`standard_chat`, `standard_nothink`, `direct_user_nothink`, `gemma_raw`, `pfml_header`, `simul_streaming`) with `langbench list-templates` CLI command.
- Explicit CLI switches on `langbench run`: `--template` (aliased `--adapter`), `--disable-thinking/--enable-thinking`, and `--no-system-prompt`.
- Fixed `MiniTranslator-2B` routing via `direct_user_nothink` (disabling thinking + official direct user prompt).
- Renamed report track labels to `T1 (Single)`, `T2 (Multi)`, and `T3 (Hard)` and added a **Metrics Glossary** explaining `Judge MQM`, `chrF++`, `Source LID Acc`, and `EN Leak`.

## [0.5.0] - 2026-12-04
### Added
- `confucius_simul` adapter and streaming `<STREAMING_HISTORY>` / `<CURRENT_INPUT>` `WAIT`/`WRITE` execution loop in `src/langbench/runner.py` for `Confucius4-T3PO`.
- `index-translate` auto-detection (`qwen_nothink`) and support for `MiniTranslator-2B`, `Hy-MT2-7B`, and `Hy-MT2-30B-A3B`.
- Updated `scripts/run_full_benchmark.sh` to benchmark all 10 models on the `full` tier (`910` prompts / `1,190` targets each).

## [0.4.0] - 2026-12-04
### Added
- Anchored MQM judge rubric (`100` exact, `85` minor flaw, `70` noticeable flaw, `50` major distortion, `<30` wrong language) in `src/langbench/judge.py`.
- Concurrent OpenRouter judging (`--concurrency`) with exponential-backoff retries and periodic atomic checkpointing; defaulted remote judge to `google/gemini-4-hydrogen`.
- Full GPU offload tuning (`reserve_mib=1500`) for 7B–8B models and transient retry handling in `LlamaCppClient.chat()`.
- Unattended full 5-model runner script (`scripts/run_full_benchmark.sh`).

## [0.3.0] - 2026-12-04
### Added
- Integrated `hard_challenge` as **Track 3** inside every manifest (`smoke`, `fast`, `full`) alongside Track 1 (`detect_single`) and Track 2 (`detect_multi`).
- Granular `low`, `medium`, and `hard` difficulty tier classification and reporting (`by_difficulty_tier`).
- Automated **Prompt Parity** verification in comparative reports (`check_prompt_parity`).
- OpenRouter / remote Bearer-token judge support (`--api-key-file`, `--remote-model`) and `llama-server --list-devices` VRAM fallback.
- Git ignore rules for `.secret/` and `.openrouter-key`.

## [0.2.0] - 2026-12-04
### Added
- Composite `Final Overall Score` (`0–100`) combining Track 1, Track 2, MQM judge accuracy, `chrF++`, target compliance, source LID accuracy, and English-leak penalty.
- Explicit `judge_model` attribution across JSONL predictions, JSON summaries, and Markdown leaderboard reports (including family-overlap disclosure).
- High-level `hard` benchmark tier (`data/manifests/hard.jsonl`, 28 prompts / 56 target evals) stratified across `slang_colloquial`, `technical_jargon`, and `complex_literary` (`src/langbench/hard_suite.py`), plus `CURATED_STRESS_SEEDS`.
- Reasoning-off flags (`--reasoning off --reasoning-budget 0`) for Qwen models and `--max-per-track` support in `langbench judge`.

## [0.1.0] - 2026-12-03
### Added
- 14-language registry covering 9 language families and 7 writing scripts (`en`, `zh`, `hi`, `es`, `ar`, `fr`, `pt`, `ru`, `id`, `ja`, `sw`, `tr`, `vi`, `ko`).
- Dataset downloader (`langbench download`) for FLORES, NTREX-128, and WMT24++ into `/mnt/Media/Downloads/databank/translation`.
- Unified 14-way corpus builder (`3,954` aligned segments) and deterministic stratified manifests (`smoke`, `fast`, `full`).
- Track 1 (`detect_single`) and Track 2 (`detect_multi` JSON) prompt builders, model-specific adapters (`plamo3`, `translategemma`, `qwen_nothink`, `default`), and response parsers.
- Cross-script metrics (`chrF++`, script-aware BLEU, source LID accuracy, Lingua + Unicode script target compliance, English-pivot leakage detection).
- Multi-model Minimum Bayes Risk (MBR) chrF++ medoid consensus gap-filler (`langbench fill-gaps`).
- Managed `llama-server` runner with `nvidia-smi` VRAM headroom safety checks and resumable JSONL outputs.
- Unit test suite (`tests/`), `DESIGN.md`, and `README.md`.
