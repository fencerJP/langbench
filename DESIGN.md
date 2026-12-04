# LangBench Design Document

## 1. Motivation & Non-English Pivot Principle
Most multilingual translation benchmarks evaluate `en -> X` or `X -> en` separately and give models the source language explicitly. That hides three real-world failure modes:
1. **Language-ID errors** when source language is unspecified or mixed-script.
2. **English-pivot degradation** (loss of honorifics, grammatical gender, pro-drop pronouns, and lexical nuance when translating `ja -> ko`, `zh -> vi`, `es -> pt`, `ar -> tr`, or `ru -> hi` via an English bottleneck).
3. **Multi-target batching failure** when asked to translate a single input into multiple target languages in one prompt.

LangBench enforces:
- **Zero source-language hints** in every prompt.
- **Balanced non-English-to-non-English pairs** across 14 languages (182 directed pairs).
- **Three complementary tracks** (embedded in every tier manifest with 100% prompt parity):
  - **Track 1 (`detect_single`)**: Auto-detect source language and output a single target language (`low` and `medium` difficulty).
  - **Track 2 (`detect_multi`)**: Auto-detect source language and output 3 diverse target languages + `detected_language` in a single JSON prompt (`low` and `medium` difficulty).
  - **Track 3 (`hard_challenge`)**: Auto-detect source language and output a single target language on `hard` slang, technical jargon, and complex syntax items.

## 2. Language Selection (14 Languages, 9 Families, 7 Scripts)
Includes all 6 required languages (`es`, `en`, `zh`, `ko`, `ru`, `ja`) plus 8 high-speaker, typologically diverse languages (`hi`, `ar`, `fr`, `pt`, `id`, `sw`, `tr`, `vi`), spanning:
- **Families**: Indo-European (Germanic, Romance, Slavic, Indo-Aryan), Sino-Tibetan, Afro-Asiatic (Semitic), Austronesian, Japonic, Niger-Congo (Bantu), Turkic, Austroasiatic, Koreanic.
- **Scripts**: Latin, Latin+diacritics, Han (Simplified), Devanagari, Arabic (RTL), Cyrillic, Kanji+Kana, Hangul.

## 3. Base Datasets & Multi-Model Consensus Gap-Filling
Three complete, ungated, 14-way parallel datasets are stored in `/mnt/Media/Downloads/databank/translation`:
- **FLORES** (`tomasmajercik/flores-parquet`): 997 N-way parallel general/encyclopedic sentences.
- **NTREX-128** (`davidstap/NTREX`): 1,997 N-way parallel document-level news sentences.
- **WMT24++** (`google/wmt24pp`): 960 aligned N-way parallel segments across news, social, speech, and literary domains (canary and `is_bad_source` rows filtered out).
- *Note on `facebook/bouquet`*: Checked gracefully during download; gated behind `GatedRepoError (403)`, so excluded from the automated pipeline while keeping full 3,954-item 14-way coverage across FLORES + NTREX-128 + WMT24++.

For any future incomplete parallel dataset, `langbench fill-gaps` implements **Minimum Bayes Risk (MBR) chrF++ medoid consensus** across $M \ge 3$ translation models, preferring a non-English anchor text and recording full candidate provenance and pairwise agreement scores.

## 4. Multi-Perspective Review & Gap Resolutions
1. **Linguistics & Script-Agnostic Scoring**: `sacrebleu` **chrF++** (`word_order=2`) serves as the primary metric because BLEU tokenization varies sharply across whitespace vs. CJK/Hangul/Devanagari scripts; script-appropriate BLEU is reported alongside.
2. **Pivot-Leakage & Degenerate Output Detection**: `lingua-language-detector` + Unicode block verification checks every output for empty strings, source copying, wrong-language output, and **English-pivot leakage** (non-English targets accidentally emitted in English).
3. **Model Adapter Compatibility** (verified from GGUF embedded templates):
   - `plamo-3-translate-8b`: Uses PFML3 `[plamo-translate]\ntarget_lang=<code>\n---` (with `zh-hans` for Simplified Chinese) and omits `source_lang` for native auto-detection.
   - `translategemma-27b-it`: Embedded GGUF Jinja template rejects plain-text system/user messages unless wrapped in a `source_lang_code` object; launched with `--chat-template gemma` so standard auto-detect prompts execute cleanly.
   - `Qwen3.8-27B-Cold-Fusion`: Launched with `--chat-template-kwargs '{"enable_thinking": false}'` and `<think>` stripping in parser.
   - `Hy-MT3-30B-A3B` & `Hy-MT3-7B`: Standard chat completions with `<think>` stripping fallback.
4. **Hardware & VRAM Safety**: Pre-launch `nvidia-smi` free-memory check reserves 2500 MiB headroom on the 16 GB V100 (co-existing with active workloads), offloading $\le 5.5\text{ GB}$ models (`Hy-MT3-7B`, `plamo-3-translate-8b`) to GPU and running larger 15–28 GB models safely on the 24-thread AVX-512 CPU + 121 GB RAM.
5. **Statistical Tiering, Prompt Parity & Resumability**: Deterministic seeded `smoke` (18 prompts: 6 T1 + 6 T2 + 6 T3 = 30 target evals across `low`/`medium`/`hard`), `fast` (168 / 280), and `full` (910 / 1,190) manifests with append-only resumable JSONL output and automated prompt-parity verification in reports.

## 5. High-Level Hard Tier (Track 3), Low/Medium/Hard Tiers, Final Overall Score & Judge Attribution
- **Granular Difficulty Tiers (`low`, `medium`, `hard`)** (`src/langbench/hard_suite.py`):
  - `low`: Shorter, simpler segments (`25–99` chars in EN, low structural/lexical complexity).
  - `medium`: Moderate complexity or longer standard segments ($\ge 100$ chars or `score >= 1.5`).
  - `hard`: High-difficulty Track 3 (`hard_challenge`) items (`slang_colloquial`, `technical_jargon`, `complex_literary`, with uppercase-shouting guards).
  - Plus `CURATED_STRESS_SEEDS` (6 non-English-origin extreme slang/technical stress seeds expandable via `langbench fill-gaps`).
- **Final Overall Score (`0–100`)**: Composite deliverable combining all 3 tracks (`0.35 * Track1_Score + 0.35 * Track2_Score + 0.30 * Track3_Score - 0.50 * Mean_EN_Leak_Pct`; 50/50 fallback when Track 3 is absent):
  - *Hybrid mode (`hybrid_judge_lexical`)*: `Track1/Track3 = 0.55*Judge + 0.35*chrF++ + 0.10*Compliance`, `Track2 = 0.50*Judge + 0.30*chrF++ + 0.10*Source_LID + 0.10*Compliance`.
  - *Lexical-only fallback (`lexical_only`)*: `Track1/Track3 = 0.80*chrF++ + 0.20*Compliance`, `Track2 = 0.70*chrF++ + 0.15*Source_LID + 0.15*Compliance`.
- **Explicit Judge Attribution**: Every judged JSONL record and Markdown/JSON report explicitly records the `judge_model` name (supporting both local `llama-server` and remote OpenAI-compatible/OpenRouter judges via `--api-key-file` and `--remote-model`).

