# Changelog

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
