# LangBench 10-Model Full 3-Track Translation Accuracy Report

## Benchmark Metadata & Scoring Formula

- **Prompt Parity**: ✅ 100% Prompt Parity (910 identical prompts across all 10 models)
- **Judge Model(s)**: `google/gemini-4-hydrogen (OpenRouter)`
- **Scoring Mode(s)**: `hybrid_judge_lexical`
- **Final Overall Score (`0–100`)**: `0.35 * T1 (Single) + 0.35 * T2 (Multi) + 0.30 * T3 (Hard) - 0.50 * Mean_EN_Leak_Pct`
  - *Hybrid (`hybrid_judge_lexical`)*: `T1 (Single)/T3 (Hard) = 0.55*Judge + 0.35*chrF++ + 0.10*Compliance`; `T2 (Multi) = 0.50*Judge + 0.30*chrF++ + 0.10*Source_LID + 0.10*Compliance`
  - *Lexical-only (`lexical_only`)*: `T1 (Single)/T3 (Hard) = 0.80*chrF++ + 0.20*Compliance`; `T2 (Multi) = 0.70*chrF++ + 0.15*Source_LID + 0.15*Compliance`

## Metrics Glossary

- **Judge MQM (`0–100`)**: Reference-guided semantic adequacy and fluency score assigned by the Judge LLM using anchored Multidimensional Quality Metrics (MQM) criteria (`100` = exact semantic/stylistic match; `85` = minor nuance/stylistic flaw; `70` = noticeable accuracy, register, or omission flaw; `50` = major distortion or missing clause; `<30` = wrong language or unintelligible).
- **chrF++ (`0–100`)**: Character and word n-gram F-score (`sacrebleu`, `word_order=2`) comparing the translation against the human reference. Unlike BLEU, it requires no language-specific word tokenizer and scores CJK, Hangul, Devanagari, Arabic, Cyrillic, and Latin scripts uniformly.
- **Source LID Acc (`%`)**: Percentage of `T2 (Multi)` prompts where the model correctly detected and reported the unspecified source language's ISO code in `detected_language`.
- **EN Leak (`%`)**: Percentage of non-English-to-non-English target translations where the model erroneously outputted English instead of the requested target language (penalized in the Final Overall Score).

## Overall Translation Accuracy Summary

| Model | Final Overall Score | Judge Model | Prompts / Targets | T1 (Single) | T2 (Multi) | T3 (Hard) | Judge MQM (T1 / T2 / T3) | chrF++ (T1 / T2 / T3) | Source LID Acc | EN Leak |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Hy-MT3-30B-A3B` | **76.88** | `google/gemini-4-hydrogen (OpenRouter)` | 910 / 1190 | 78.20 | 75.01 | 77.58 | 94.0 / 87.0 / 93.7 | 47.27 / 42.84 / 45.84 | 92.1% | 0.0% |
| `Qwen3.8-27B-Cold-Fusion` | **75.99** | `google/gemini-4-hydrogen (OpenRouter)` | 910 / 1190 | 75.64 | 77.57 | 74.60 | 90.0 / 89.1 / 88.9 | 46.28 / 43.42 / 44.89 | 100.0% | 0.0% |
| `translategemma-27B` | **74.27** | `google/gemini-4-hydrogen (OpenRouter)` | 910 / 1190 | 76.70 | 71.28 | 74.97 | 91.7 / 82.7 / 89.5 | 46.57 / 39.04 / 44.94 | 90.7% | 0.0% |
| `Hy-MT2-30B-A3B` | **73.07** | `google/gemini-4-hydrogen (OpenRouter)` | 910 / 1190 | 76.08 | 68.29 | 75.30 | 90.5 / 77.7 / 90.3 | 46.64 / 40.53 / 44.69 | 86.4% | 0.1% |
| `Hy-MT2-7B` | **71.82** | `google/gemini-4-hydrogen (OpenRouter)` | 910 / 1190 | 74.34 | 67.75 | 73.80 | 87.8 / 79.6 / 88.0 | 45.97 / 40.43 / 44.08 | 62.9% | 0.1% |
| `Hy-MT3-7B` | **71.81** | `google/gemini-4-hydrogen (OpenRouter)` | 910 / 1190 | 77.17 | 63.48 | 75.34 | 92.4 / 76.2 / 90.6 | 46.87 / 38.46 / 44.36 | 52.9% | 0.0% |
| `Index-Translate-9B` | **58.28** | `google/gemini-4-hydrogen (OpenRouter)` | 910 / 1190 | 76.22 | 26.09 | 74.94 | 90.8 / 31.1 / 89.5 | 46.69 / 15.21 / 44.83 | 25.0% | 0.0% |
| `Confucius4-T3PO` | **48.57** | `google/gemini-4-hydrogen (OpenRouter)` | 910 / 1190 | 55.13 | 45.67 | 54.75 | 63.2 / 50.2 / 60.9 | 34.36 / 26.50 / 37.00 | 62.1% | 6.3% |
| `plamo-3-translate-8B` | **44.78** | `google/gemini-4-hydrogen (OpenRouter)` | 910 / 1190 | 69.19 | 0.00 | 68.69 | 80.9 / 0.0 / 78.9 | 42.86 / 0.00 / 43.77 | 0.0% | 0.1% |
| `MiniTranslator-2B` | **39.87** | `google/gemini-4-hydrogen (OpenRouter)` | 910 / 1190 | 56.28 | 15.19 | 52.46 | 62.0 / 16.9 / 55.3 | 35.89 / 11.79 / 34.42 | 6.4% | 1.8% |

## T1 (Single): Auto-Detect Source -> Single Target (Low/Medium)

| Model | Template | Samples | T1 (Single) | Judge MQM | chrF++ (All) | chrF++ (Non-EN->Non-EN) | Macro BLEU | Target Compliance | Mean Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Hy-MT3-30B-A3B` | `standard_chat` | 728 | 78.20 | 94.0 | 47.27 | 45.89 | 24.66 | 99.6% | 4.93s |
| `Hy-MT3-7B` | `standard_chat` | 728 | 77.17 | 92.4 | 46.87 | 45.38 | 24.97 | 99.3% | 2.50s |
| `translategemma-27B` | `gemma_raw` | 728 | 76.70 | 91.7 | 46.57 | 45.30 | 24.09 | 99.9% | 17.10s |
| `Index-Translate-9B` | `standard_nothink` | 728 | 76.22 | 90.8 | 46.69 | 45.31 | 24.54 | 99.3% | 1.96s |
| `Hy-MT2-30B-A3B` | `standard_chat` | 728 | 76.08 | 90.5 | 46.64 | 45.43 | 25.24 | 99.5% | 5.31s |
| `Qwen3.8-27B-Cold-Fusion` | `standard_nothink` | 728 | 75.64 | 90.0 | 46.28 | 44.89 | 25.50 | 99.2% | 39.65s |
| `Hy-MT2-7B` | `standard_chat` | 728 | 74.34 | 87.8 | 45.97 | 44.64 | 24.33 | 99.3% | 2.35s |
| `plamo-3-translate-8B` | `pfml_header` | 728 | 69.19 | 80.9 | 42.86 | 41.21 | 22.25 | 97.1% | 3.14s |
| `MiniTranslator-2B` | `direct_user_nothink` | 728 | 56.28 | 62.0 | 35.89 | 34.43 | 15.57 | 95.9% | 2.04s |
| `Confucius4-T3PO` | `simul_streaming` | 728 | 55.13 | 63.2 | 34.36 | 32.30 | 16.73 | 83.4% | 11.84s |

## T2 (Multi): Auto-Detect Source -> 3 Targets in Single Prompt (JSON)

| Model | Samples | T2 (Multi) | Judge MQM | JSON Valid | Source LID Acc | chrF++ (All) | chrF++ (Non-EN->Non-EN) | Target Compliance | Targets/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3.8-27B-Cold-Fusion` | 420 | 77.57 | 89.1 | 100.0% | 100.0% | 43.42 | 42.80 | 100.0% | 0.033 |
| `Hy-MT3-30B-A3B` | 420 | 75.01 | 87.0 | 94.3% | 92.1% | 42.84 | 42.33 | 94.3% | 0.265 |
| `translategemma-27B` | 420 | 71.28 | 82.7 | 91.4% | 90.7% | 39.04 | 39.02 | 91.4% | 0.076 |
| `Hy-MT2-30B-A3B` | 420 | 68.29 | 77.7 | 86.4% | 86.4% | 40.53 | 39.93 | 86.4% | 0.246 |
| `Hy-MT2-7B` | 420 | 67.75 | 79.6 | 96.4% | 62.9% | 40.43 | 39.79 | 95.2% | 0.556 |
| `Hy-MT3-7B` | 420 | 63.48 | 76.2 | 87.9% | 52.9% | 38.46 | 37.31 | 85.7% | 0.523 |
| `Confucius4-T3PO` | 420 | 45.67 | 50.2 | 64.3% | 62.1% | 26.50 | 26.05 | 63.8% | 0.110 |
| `Index-Translate-9B` | 420 | 26.09 | 31.1 | 35.0% | 25.0% | 15.21 | 13.35 | 35.0% | 0.668 |
| `MiniTranslator-2B` | 420 | 15.19 | 16.9 | 38.6% | 6.4% | 11.79 | 11.05 | 25.7% | 0.642 |
| `plamo-3-translate-8B` | 420 | 0.00 | 0.0 | 0.0% | 0.0% | 0.00 | 0.00 | 0.0% | 0.416 |

## T3 (Hard): Slang, Technical Jargon, Complex Syntax

| Model | Samples | T3 (Hard) | Judge MQM | chrF++ (All) | chrF++ (Non-EN->Non-EN) | Macro BLEU | Target Compliance |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Hy-MT3-30B-A3B` | 42 | 77.58 | 93.7 | 45.84 | 42.88 | 24.31 | 100.0% |
| `Hy-MT3-7B` | 42 | 75.34 | 90.6 | 44.36 | 41.27 | 22.96 | 100.0% |
| `Hy-MT2-30B-A3B` | 42 | 75.30 | 90.3 | 44.69 | 42.40 | 22.01 | 100.0% |
| `translategemma-27B` | 42 | 74.97 | 89.5 | 44.94 | 41.92 | 23.93 | 100.0% |
| `Index-Translate-9B` | 42 | 74.94 | 89.5 | 44.83 | 41.79 | 22.38 | 100.0% |
| `Qwen3.8-27B-Cold-Fusion` | 42 | 74.60 | 88.9 | 44.89 | 41.46 | 23.93 | 100.0% |
| `Hy-MT2-7B` | 42 | 73.80 | 88.0 | 44.08 | 40.69 | 22.12 | 100.0% |
| `plamo-3-translate-8B` | 42 | 68.69 | 78.9 | 43.77 | 40.33 | 22.91 | 100.0% |
| `Confucius4-T3PO` | 42 | 54.75 | 60.9 | 37.00 | 32.64 | 14.88 | 83.3% |
| `MiniTranslator-2B` | 42 | 52.46 | 55.3 | 34.42 | 30.89 | 14.63 | 100.0% |

## Granular Difficulty Tier Breakdown (Low / Medium / Hard — chrF++ / Judge MQM)

| Model | low | medium | hard |
|---|---:|---:|---:|
| `Confucius4-T3PO` | 29.1 / 59.1 | 28.3 / 57.8 | 34.6 / 60.9 |
| `Hy-MT2-30B-A3B` | 39.2 / 83.0 | 40.9 / 88.7 | 43.0 / 90.3 |
| `Hy-MT2-7B` | 39.3 / 83.2 | 40.4 / 86.5 | 42.2 / 88.0 |
| `Hy-MT3-30B-A3B` | 40.9 / 89.5 | 41.9 / 93.4 | 43.8 / 93.7 |
| `Hy-MT3-7B` | 40.2 / 86.5 | 39.2 / 86.5 | 42.1 / 90.6 |
| `Index-Translate-9B` | 34.4 / 72.4 | 30.3 / 65.5 | 42.4 / 89.5 |
| `MiniTranslator-2B` | 23.3 / 44.7 | 25.1 / 46.4 | 33.9 / 55.3 |
| `plamo-3-translate-8B` | 24.9 / 50.9 | 25.3 / 51.7 | 41.1 / 78.9 |
| `Qwen3.8-27B-Cold-Fusion` | 41.4 / 89.4 | 41.2 / 90.0 | 42.4 / 88.9 |
| `translategemma-27B` | 40.6 / 89.6 | 40.0 / 87.2 | 43.2 / 89.5 |

## Hard Category Breakdown (chrF++ / Judge MQM)

| Model | complex_literary | slang_colloquial | technical_jargon |
|---|---:|---:|---:|
| `Confucius4-T3PO` | 29.1 / 51.7 | 36.3 / 69.6 | 38.3 / 61.3 |
| `Hy-MT2-30B-A3B` | 37.6 / 87.5 | 37.4 / 89.4 | 53.9 / 94.0 |
| `Hy-MT2-7B` | 36.2 / 84.9 | 40.3 / 87.4 | 50.2 / 91.5 |
| `Hy-MT3-30B-A3B` | 38.4 / 92.3 | 39.6 / 92.1 | 53.3 / 96.7 |
| `Hy-MT3-7B` | 37.8 / 89.9 | 36.9 / 86.1 | 51.6 / 95.7 |
| `Index-Translate-9B` | 38.1 / 88.1 | 39.8 / 86.5 | 49.1 / 94.0 |
| `MiniTranslator-2B` | 27.9 / 42.8 | 30.1 / 55.0 | 43.6 / 68.1 |
| `plamo-3-translate-8B` | 37.8 / 84.1 | 39.0 / 73.9 | 46.7 / 78.6 |
| `Qwen3.8-27B-Cold-Fusion` | 36.7 / 85.5 | 40.5 / 87.9 | 50.1 / 93.2 |
| `translategemma-27B` | 38.5 / 87.7 | 40.3 / 88.5 | 50.9 / 92.4 |

## Per-Source-Language Mean chrF++ (All Tracks Combined)

| Model | en | zh | hi | es | ar | fr | pt | ru | id | ja | sw | tr | vi | ko |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Confucius4-T3PO` | 38.8 | 26.8 | 27.6 | 31.6 | 29.1 | 34.0 | 27.8 | 27.7 | 36.0 | 27.5 | 19.8 | 26.3 | 25.0 | 26.9 |
| `Hy-MT2-30B-A3B` | 49.1 | 39.3 | 39.8 | 41.7 | 40.7 | 44.4 | 38.1 | 39.0 | 43.2 | 39.7 | 28.5 | 39.3 | 35.6 | 43.9 |
| `Hy-MT2-7B` | 48.1 | 39.9 | 37.0 | 41.1 | 41.1 | 43.2 | 39.7 | 38.7 | 41.8 | 37.8 | 29.3 | 42.2 | 38.3 | 40.9 |
| `Hy-MT3-30B-A3B` | 49.7 | 40.9 | 37.2 | 42.9 | 39.3 | 45.4 | 40.0 | 38.5 | 44.8 | 41.2 | 38.3 | 41.3 | 37.5 | 44.1 |
| `Hy-MT3-7B` | 50.8 | 39.0 | 36.4 | 39.3 | 39.9 | 42.6 | 37.5 | 37.2 | 42.8 | 38.6 | 36.2 | 39.3 | 38.4 | 39.1 |
| `Index-Translate-9B` | 46.1 | 33.9 | 31.6 | 34.1 | 35.5 | 33.4 | 33.1 | 27.4 | 38.1 | 27.3 | 27.3 | 29.3 | 30.8 | 29.9 |
| `MiniTranslator-2B` | 35.4 | 25.1 | 22.0 | 25.9 | 26.6 | 32.2 | 25.2 | 24.8 | 23.9 | 23.9 | 10.7 | 22.5 | 21.5 | 23.7 |
| `plamo-3-translate-8B` | 32.1 | 25.1 | 21.0 | 27.8 | 24.8 | 27.5 | 25.6 | 23.5 | 26.8 | 25.2 | 21.9 | 23.9 | 25.8 | 28.1 |
| `Qwen3.8-27B-Cold-Fusion` | 49.5 | 40.6 | 37.4 | 42.4 | 41.7 | 45.1 | 41.0 | 37.1 | 44.3 | 39.8 | 36.8 | 41.3 | 40.1 | 42.1 |
| `translategemma-27B` | 45.1 | 39.2 | 37.0 | 40.0 | 41.7 | 43.8 | 38.9 | 38.1 | 44.1 | 38.8 | 38.5 | 40.7 | 39.7 | 40.1 |

## Per-Target-Language Mean chrF++ (All Tracks Combined)

| Model | en | zh | hi | es | ar | fr | pt | ru | id | ja | sw | tr | vi | ko |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Confucius4-T3PO` | 48.6 | 19.0 | 12.8 | 43.9 | 27.6 | 41.2 | 41.9 | 33.6 | 34.7 | 20.1 | 19.9 | 28.0 | 36.7 | 16.1 |
| `Hy-MT2-30B-A3B` | 55.0 | 26.1 | 36.3 | 49.6 | 40.0 | 51.1 | 49.6 | 42.2 | 47.0 | 25.4 | 40.6 | 45.5 | 47.1 | 25.2 |
| `Hy-MT2-7B` | 55.7 | 24.7 | 37.2 | 51.0 | 38.7 | 52.2 | 50.4 | 41.6 | 48.7 | 27.4 | 36.4 | 43.1 | 46.7 | 24.9 |
| `Hy-MT3-30B-A3B` | 57.0 | 25.6 | 38.3 | 50.5 | 38.7 | 54.0 | 49.6 | 42.1 | 49.9 | 27.4 | 48.3 | 45.8 | 47.9 | 26.5 |
| `Hy-MT3-7B` | 57.5 | 24.2 | 36.2 | 50.9 | 37.1 | 53.7 | 47.4 | 39.8 | 46.9 | 24.8 | 44.4 | 43.8 | 46.3 | 25.7 |
| `Index-Translate-9B` | 53.8 | 15.4 | 31.4 | 45.4 | 25.6 | 44.5 | 40.5 | 34.2 | 40.5 | 19.5 | 40.0 | 39.2 | 32.6 | 20.3 |
| `MiniTranslator-2B` | 43.8 | 12.1 | 20.8 | 40.7 | 19.9 | 37.6 | 33.4 | 26.0 | 28.8 | 13.6 | 25.7 | 23.8 | 26.0 | 12.7 |
| `plamo-3-translate-8B` | 50.9 | 12.6 | 23.0 | 38.9 | 19.0 | 40.7 | 29.4 | 27.3 | 35.7 | 17.0 | 34.2 | 14.4 | 24.6 | 13.9 |
| `Qwen3.8-27B-Cold-Fusion` | 58.2 | 27.1 | 38.1 | 51.5 | 39.5 | 51.5 | 51.0 | 43.7 | 48.9 | 27.5 | 44.4 | 43.2 | 48.6 | 25.6 |
| `translategemma-27B` | 55.5 | 27.1 | 37.6 | 51.4 | 37.0 | 51.2 | 48.9 | 41.3 | 49.4 | 26.6 | 47.2 | 42.0 | 44.6 | 25.9 |

## Qualitative Sample Inspection

### `Confucius4-T3PO`
- **full_t1_zh_hi_1** (`zh->hi`, `medium/standard`, chrF++ `22.9`):  
  - Src: `洛基山队周五晚以 5:2 战胜国民队，这样至少取得一张外卡，但是仍然希望保住第一集团头衔。`
  - Ref: `शुक्रवार की रात को नेशनल्स पर 5-2 से जीत दर्ज़ करके रॉकीज ने एक वाइल्ड-कार्ड स्पॉट प्राप्त किया, लेकिन वे अभी भी पहला डिव`
  - Hyp: `रॉकी माउंटेन टीम फ्रिडे रात नेशनल्स को 5:2 से हरा दी, इससे कम से कम एक व्यापक खिताब प्राप्त हुआ, लेकिन फिर भी पहले स्थान`
- **full_t2_zh_1** (`zh->hi`, `medium/standard`, chrF++ `0.0`):  
  - Src: `看起来它陷入了重启循环，触发了塔斯莫塔的重置功能。`
  - Ref: `लगता है कि यह रीबूट लूप में है और टास्मोटास रीसेट फ़ीचर को शुरू कर रहा है.`
  - Hyp: `<EMPTY>`
- **full_t3_zh_fr_1** (`zh->fr`, `hard/technical_jargon`, chrF++ `58.6`):  
  - Src: `土耳其领土长 1,600 多公里（1,000 英里），宽 800 公里（500 英里），大致呈矩形。`
  - Ref: `Le territoire de la Turquie est long de plus de 1600 kilomètres (1000 miles) et large de 800 kilomètres (500 miles), ave`
  - Hyp: `La Turquie s'étend sur plus de 1 600 kilomètres (1 000 miles) de long et 800 kilomètres (500 miles) de large, formant un`
- **full_t3_hi_ru_2** (`hi->ru`, `hard/complex_literary`, chrF++ `46.4`):  
  - Src: `तुर्की का इलाका, झीलों सहित, 783,562 वर्ग किलोमीटर (300,948 वर्ग मील) पर हैं ,जिसमें से 755,688 वर्ग किलोमीटर (291,773 व`
  - Ref: `Территория Турции, включая озёра, занимает 783 562 кв. км (300 948 кв. миль), из которых 755 688 кв. км (291 773 кв. мил`
  - Hyp: `Территория Турции, включая озёра, составляет 783,562 квадратных километра (300,948 квадратных миль). Из этого 755,688 кв`

### `Hy-MT2-30B-A3B`
- **full_t1_zh_hi_1** (`zh->hi`, `medium/standard`, chrF++ `31.8`):  
  - Src: `洛基山队周五晚以 5:2 战胜国民队，这样至少取得一张外卡，但是仍然希望保住第一集团头衔。`
  - Ref: `शुक्रवार की रात को नेशनल्स पर 5-2 से जीत दर्ज़ करके रॉकीज ने एक वाइल्ड-कार्ड स्पॉट प्राप्त किया, लेकिन वे अभी भी पहला डिव`
  - Hyp: `शुक्रवार रात, रॉकीज़ ने नेशनल्स को 5-2 से हराकर कम से कम एक वाइल्ड कार्ड हासिल कर लिया है; हालांकि वे अभी भी पहले स्थान `
- **full_t2_zh_1** (`zh->hi`, `medium/standard`, chrF++ `28.0`):  
  - Src: `看起来它陷入了重启循环，触发了塔斯莫塔的重置功能。`
  - Ref: `लगता है कि यह रीबूट लूप में है और टास्मोटास रीसेट फ़ीचर को शुरू कर रहा है.`
  - Hyp: `ऐसा लगता है कि यह पुनः आरंभ के चक्र में फँस गया है, जिससे टैसमोटा की रीसेट सुविधा सक्रिय हो गई है।`
- **full_t3_zh_fr_1** (`zh->fr`, `hard/technical_jargon`, chrF++ `67.3`):  
  - Src: `土耳其领土长 1,600 多公里（1,000 英里），宽 800 公里（500 英里），大致呈矩形。`
  - Ref: `Le territoire de la Turquie est long de plus de 1600 kilomètres (1000 miles) et large de 800 kilomètres (500 miles), ave`
  - Hyp: `Le territoire de la Turquie s’étend sur plus de 1 600 kilomètres (1 000 miles) de long et 800 kilomètres (500 miles) de `
- **full_t3_hi_ru_2** (`hi->ru`, `hard/complex_literary`, chrF++ `47.1`):  
  - Src: `तुर्की का इलाका, झीलों सहित, 783,562 वर्ग किलोमीटर (300,948 वर्ग मील) पर हैं ,जिसमें से 755,688 वर्ग किलोमीटर (291,773 व`
  - Ref: `Территория Турции, включая озёра, занимает 783 562 кв. км (300 948 кв. миль), из которых 755 688 кв. км (291 773 кв. мил`
  - Hyp: `Площадь Турции, включая озёра, составляет 783 562 квадратных километра (300 948 квадратных миль); из этой площади 755 68`

### `Hy-MT2-7B`
- **full_t1_zh_hi_1** (`zh->hi`, `medium/standard`, chrF++ `31.0`):  
  - Src: `洛基山队周五晚以 5:2 战胜国民队，这样至少取得一张外卡，但是仍然希望保住第一集团头衔。`
  - Ref: `शुक्रवार की रात को नेशनल्स पर 5-2 से जीत दर्ज़ करके रॉकीज ने एक वाइल्ड-कार्ड स्पॉट प्राप्त किया, लेकिन वे अभी भी पहला डिव`
  - Hyp: `रॉकी माउंटेन्स ने शुक्रवार रात 5-2 से नेशनल्स को हराकर कम से कम एक वाइल्ड कार्ड हासिल कर लिया, लेकिन फिर भी पहले समूह का`
- **full_t2_zh_1** (`zh->hi`, `medium/standard`, chrF++ `42.2`):  
  - Src: `看起来它陷入了重启循环，触发了塔斯莫塔的重置功能。`
  - Ref: `लगता है कि यह रीबूट लूप में है और टास्मोटास रीसेट फ़ीचर को शुरू कर रहा है.`
  - Hyp: `लगता है कि यह रीस्टार्ट लूप में फंस गया है, जिससे टास्मोटा का रीसेट फीचर सक्रिय हो गया है।`
- **full_t3_zh_fr_1** (`zh->fr`, `hard/technical_jargon`, chrF++ `67.3`):  
  - Src: `土耳其领土长 1,600 多公里（1,000 英里），宽 800 公里（500 英里），大致呈矩形。`
  - Ref: `Le territoire de la Turquie est long de plus de 1600 kilomètres (1000 miles) et large de 800 kilomètres (500 miles), ave`
  - Hyp: `Le territoire de la Turquie s’étend sur plus de 1 600 kilomètres (1 000 miles) de long et 800 kilomètres (500 miles) de `
- **full_t3_hi_ru_2** (`hi->ru`, `hard/complex_literary`, chrF++ `51.4`):  
  - Src: `तुर्की का इलाका, झीलों सहित, 783,562 वर्ग किलोमीटर (300,948 वर्ग मील) पर हैं ,जिसमें से 755,688 वर्ग किलोमीटर (291,773 व`
  - Ref: `Территория Турции, включая озёра, занимает 783 562 кв. км (300 948 кв. миль), из которых 755 688 кв. км (291 773 кв. мил`
  - Hyp: `Площадь Турции, включая озера, составляет 783,562 квадратных километра (300,948 квадратных миль), из которых 755,688 ква`

### `Hy-MT3-30B-A3B`
- **full_t1_zh_hi_1** (`zh->hi`, `medium/standard`, chrF++ `37.0`):  
  - Src: `洛基山队周五晚以 5:2 战胜国民队，这样至少取得一张外卡，但是仍然希望保住第一集团头衔。`
  - Ref: `शुक्रवार की रात को नेशनल्स पर 5-2 से जीत दर्ज़ करके रॉकीज ने एक वाइल्ड-कार्ड स्पॉट प्राप्त किया, लेकिन वे अभी भी पहला डिव`
  - Hyp: `रॉकीज़ टीम ने शुक्रवार रात को नेशनल्स को 5:2 से हराकर कम से कम एक वाइल्ड-कार्ड स्थान हासिल कर लिया, लेकिन अभी भी शीर्ष स`
- **full_t2_zh_1** (`zh->hi`, `medium/standard`, chrF++ `42.1`):  
  - Src: `看起来它陷入了重启循环，触发了塔斯莫塔的重置功能。`
  - Ref: `लगता है कि यह रीबूट लूप में है और टास्मोटास रीसेट फ़ीचर को शुरू कर रहा है.`
  - Hyp: `ऐसा लगता है कि यह रीस्टार्ट लूप में फंस गया है, जिससे टास्मोटा का रीसेट फ़ंक्शन ट्रिगर हो गया है।`
- **full_t3_zh_fr_1** (`zh->fr`, `hard/technical_jargon`, chrF++ `68.1`):  
  - Src: `土耳其领土长 1,600 多公里（1,000 英里），宽 800 公里（500 英里），大致呈矩形。`
  - Ref: `Le territoire de la Turquie est long de plus de 1600 kilomètres (1000 miles) et large de 800 kilomètres (500 miles), ave`
  - Hyp: `Le territoire de la Turquie s'étend sur plus de 1 600 kilomètres (1 000 miles) de long et 800 kilomètres (500 miles) de `
- **full_t3_hi_ru_2** (`hi->ru`, `hard/complex_literary`, chrF++ `47.7`):  
  - Src: `तुर्की का इलाका, झीलों सहित, 783,562 वर्ग किलोमीटर (300,948 वर्ग मील) पर हैं ,जिसमें से 755,688 वर्ग किलोमीटर (291,773 व`
  - Ref: `Территория Турции, включая озёра, занимает 783 562 кв. км (300 948 кв. миль), из которых 755 688 кв. км (291 773 кв. мил`
  - Hyp: `Площадь Турции, включая озёра, составляет 783 562 квадратных километра (300 948 квадратных миль); из них 755 688 квадрат`

### `Hy-MT3-7B`
- **full_t1_zh_hi_1** (`zh->hi`, `medium/standard`, chrF++ `26.5`):  
  - Src: `洛基山队周五晚以 5:2 战胜国民队，这样至少取得一张外卡，但是仍然希望保住第一集团头衔。`
  - Ref: `शुक्रवार की रात को नेशनल्स पर 5-2 से जीत दर्ज़ करके रॉकीज ने एक वाइल्ड-कार्ड स्पॉट प्राप्त किया, लेकिन वे अभी भी पहला डिव`
  - Hyp: `लोकी माउंटेन टीम ने शुक्रवार रात नेशनल टीम को 5:2 से हराया, जिससे उसे कम से कम एक वाइल्ड कार्ड मिल गया, लेकिन वह फिर भी `
- **full_t2_zh_1** (`zh->hi`, `medium/standard`, chrF++ `39.1`):  
  - Src: `看起来它陷入了重启循环，触发了塔斯莫塔的重置功能。`
  - Ref: `लगता है कि यह रीबूट लूप में है और टास्मोटास रीसेट फ़ीचर को शुरू कर रहा है.`
  - Hyp: `ऐसा लगता है कि यह रीस्टार्ट लूप में फँस गया है, जिससे तास्मोटा की रीसेट सुविधा सक्रिय हो गई है।`
- **full_t3_zh_fr_1** (`zh->fr`, `hard/technical_jargon`, chrF++ `66.8`):  
  - Src: `土耳其领土长 1,600 多公里（1,000 英里），宽 800 公里（500 英里），大致呈矩形。`
  - Ref: `Le territoire de la Turquie est long de plus de 1600 kilomètres (1000 miles) et large de 800 kilomètres (500 miles), ave`
  - Hyp: `Le territoire de la Turquie s'étend sur plus de 1 600 kilomètres (1 000 miles) de long et 800 kilomètres (500 miles) de `
- **full_t3_hi_ru_2** (`hi->ru`, `hard/complex_literary`, chrF++ `61.3`):  
  - Src: `तुर्की का इलाका, झीलों सहित, 783,562 वर्ग किलोमीटर (300,948 वर्ग मील) पर हैं ,जिसमें से 755,688 वर्ग किलोमीटर (291,773 व`
  - Ref: `Территория Турции, включая озёра, занимает 783 562 кв. км (300 948 кв. миль), из которых 755 688 кв. км (291 773 кв. мил`
  - Hyp: `Площадь Турции, включая озёра, составляет 783 562 квадратных километра (300 948 квадратных миль), из которых 755 688 ква`

### `Index-Translate-9B`
- **full_t1_zh_hi_1** (`zh->hi`, `medium/standard`, chrF++ `33.9`):  
  - Src: `洛基山队周五晚以 5:2 战胜国民队，这样至少取得一张外卡，但是仍然希望保住第一集团头衔。`
  - Ref: `शुक्रवार की रात को नेशनल्स पर 5-2 से जीत दर्ज़ करके रॉकीज ने एक वाइल्ड-कार्ड स्पॉट प्राप्त किया, लेकिन वे अभी भी पहला डिव`
  - Hyp: `रॉकी माउंटेन टीम ने शुक्रवार रात नेशनल टीम को 5-2 से हरा दिया, जिससे उन्हें कम से कम एक वाइल्ड कार्ड मिल गया, लेकिन वे अ`
- **full_t2_zh_1** (`zh->hi`, `medium/standard`, chrF++ `0.0`):  
  - Src: `看起来它陷入了重启循环，触发了塔斯莫塔的重置功能。`
  - Ref: `लगता है कि यह रीबूट लूप में है और टास्मोटास रीसेट फ़ीचर को शुरू कर रहा है.`
  - Hyp: `<EMPTY>`
- **full_t3_zh_fr_1** (`zh->fr`, `hard/technical_jargon`, chrF++ `54.7`):  
  - Src: `土耳其领土长 1,600 多公里（1,000 英里），宽 800 公里（500 英里），大致呈矩形。`
  - Ref: `Le territoire de la Turquie est long de plus de 1600 kilomètres (1000 miles) et large de 800 kilomètres (500 miles), ave`
  - Hyp: `Le territoire turc mesure plus de 1 600 kilomètres (1 000 miles) de long et 800 kilomètres (500 miles) de large, formant`
- **full_t3_hi_ru_2** (`hi->ru`, `hard/complex_literary`, chrF++ `59.8`):  
  - Src: `तुर्की का इलाका, झीलों सहित, 783,562 वर्ग किलोमीटर (300,948 वर्ग मील) पर हैं ,जिसमें से 755,688 वर्ग किलोमीटर (291,773 व`
  - Ref: `Территория Турции, включая озёра, занимает 783 562 кв. км (300 948 кв. миль), из которых 755 688 кв. км (291 773 кв. мил`
  - Hyp: `Территория Турции, включая озера, составляет 783 562 квадратных километра (300 948 квадратных миль), из которых 755 688 `

### `MiniTranslator-2B`
- **full_t1_zh_hi_1** (`zh->hi`, `medium/standard`, chrF++ `23.4`):  
  - Src: `洛基山队周五晚以 5:2 战胜国民队，这样至少取得一张外卡，但是仍然希望保住第一集团头衔。`
  - Ref: `शुक्रवार की रात को नेशनल्स पर 5-2 से जीत दर्ज़ करके रॉकीज ने एक वाइल्ड-कार्ड स्पॉट प्राप्त किया, लेकिन वे अभी भी पहला डिव`
  - Hyp: `शुक्रवार रात को लोकीसाँटी की ओर से 5-2 से नेशनल टीम पर विजय हासिल की, जिससे कम से कम एक एक्सकार्ड स्थान हासिल हुआ; फिर भ`
- **full_t2_zh_1** (`zh->hi`, `medium/standard`, chrF++ `0.0`):  
  - Src: `看起来它陷入了重启循环，触发了塔斯莫塔的重置功能。`
  - Ref: `लगता है कि यह रीबूट लूप में है और टास्मोटास रीसेट फ़ीचर को शुरू कर रहा है.`
  - Hyp: `<EMPTY>`
- **full_t3_zh_fr_1** (`zh->fr`, `hard/technical_jargon`, chrF++ `54.0`):  
  - Src: `土耳其领土长 1,600 多公里（1,000 英里），宽 800 公里（500 英里），大致呈矩形。`
  - Ref: `Le territoire de la Turquie est long de plus de 1600 kilomètres (1000 miles) et large de 800 kilomètres (500 miles), ave`
  - Hyp: `Le territoire turc mesure plus de 1 600 kilomètres de long (1 000 miles) et 800 kilomètres de large (500 miles), formant`
- **full_t3_hi_ru_2** (`hi->ru`, `hard/complex_literary`, chrF++ `48.8`):  
  - Src: `तुर्की का इलाका, झीलों सहित, 783,562 वर्ग किलोमीटर (300,948 वर्ग मील) पर हैं ,जिसमें से 755,688 वर्ग किलोमीटर (291,773 व`
  - Ref: `Территория Турции, включая озёра, занимает 783 562 кв. км (300 948 кв. миль), из которых 755 688 кв. км (291 773 кв. мил`
  - Hyp: `Площадь территории Туркменистана, включая озера, составляет 783 562 квадратных километров (300 948 квадратных миль); из `

### `plamo-3-translate-8B`
- **full_t1_zh_hi_1** (`zh->hi`, `medium/standard`, chrF++ `33.3`):  
  - Src: `洛基山队周五晚以 5:2 战胜国民队，这样至少取得一张外卡，但是仍然希望保住第一集团头衔。`
  - Ref: `शुक्रवार की रात को नेशनल्स पर 5-2 से जीत दर्ज़ करके रॉकीज ने एक वाइल्ड-कार्ड स्पॉट प्राप्त किया, लेकिन वे अभी भी पहला डिव`
  - Hyp: `लॉकी माउंटेन्स ने शुक्रवार रात नेशनल्स को 5:2 से हराया, जिससे उन्होंने कम से कम एक वाइल्डकार्ड हासिल कर लिया है, लेकिन व`
- **full_t2_zh_1** (`zh->hi`, `medium/standard`, chrF++ `0.0`):  
  - Src: `看起来它陷入了重启循环，触发了塔斯莫塔的重置功能。`
  - Ref: `लगता है कि यह रीबूट लूप में है और टास्मोटास रीसेट फ़ीचर को शुरू कर रहा है.`
  - Hyp: `<EMPTY>`
- **full_t3_zh_fr_1** (`zh->fr`, `hard/technical_jargon`, chrF++ `57.7`):  
  - Src: `土耳其领土长 1,600 多公里（1,000 英里），宽 800 公里（500 英里），大致呈矩形。`
  - Ref: `Le territoire de la Turquie est long de plus de 1600 kilomètres (1000 miles) et large de 800 kilomètres (500 miles), ave`
  - Hyp: `Le territoire turc s'étend sur plus de 1 600 kilomètres (1 000 milles) de long et 800 kilomètres (500 milles) de large, `
- **full_t3_hi_ru_2** (`hi->ru`, `hard/complex_literary`, chrF++ `61.9`):  
  - Src: `तुर्की का इलाका, झीलों सहित, 783,562 वर्ग किलोमीटर (300,948 वर्ग मील) पर हैं ,जिसमें से 755,688 वर्ग किलोमीटर (291,773 व`
  - Ref: `Территория Турции, включая озёра, занимает 783 562 кв. км (300 948 кв. миль), из которых 755 688 кв. км (291 773 кв. мил`
  - Hyp: `Территория Турции, включая озера, составляет 783 562 квадратных километра (300 948 квадратных миль), из которых 755 688 `

### `Qwen3.8-27B-Cold-Fusion`
- **full_t1_zh_hi_1** (`zh->hi`, `medium/standard`, chrF++ `39.3`):  
  - Src: `洛基山队周五晚以 5:2 战胜国民队，这样至少取得一张外卡，但是仍然希望保住第一集团头衔。`
  - Ref: `शुक्रवार की रात को नेशनल्स पर 5-2 से जीत दर्ज़ करके रॉकीज ने एक वाइल्ड-कार्ड स्पॉट प्राप्त किया, लेकिन वे अभी भी पहला डिव`
  - Hyp: `लॉकी माउंटेन टीम ने शुक्रवार रात को नेशनल्स को 5-2 से हराया, जिससे उन्हें कम से कम एक वाइल्ड कार्ड मिला, लेकिन वे अभी भी`
- **full_t2_zh_1** (`zh->hi`, `medium/standard`, chrF++ `38.9`):  
  - Src: `看起来它陷入了重启循环，触发了塔斯莫塔的重置功能。`
  - Ref: `लगता है कि यह रीबूट लूप में है और टास्मोटास रीसेट फ़ीचर को शुरू कर रहा है.`
  - Hyp: `लगता है कि यह रीस्टार्ट लूप में फंस गया है, जिसने Tasmota के रीसेट फीचर को ट्रिगर किया।`
- **full_t3_zh_fr_1** (`zh->fr`, `hard/technical_jargon`, chrF++ `40.0`):  
  - Src: `土耳其领土长 1,600 多公里（1,000 英里），宽 800 公里（500 英里），大致呈矩形。`
  - Ref: `Le territoire de la Turquie est long de plus de 1600 kilomètres (1000 miles) et large de 800 kilomètres (500 miles), ave`
  - Hyp: `Le territoire turc s'étend sur plus de 1 600 km (1 000 miles) de long et 800 km (500 miles) de large, formant approximat`
- **full_t3_hi_ru_2** (`hi->ru`, `hard/complex_literary`, chrF++ `57.8`):  
  - Src: `तुर्की का इलाका, झीलों सहित, 783,562 वर्ग किलोमीटर (300,948 वर्ग मील) पर हैं ,जिसमें से 755,688 वर्ग किलोमीटर (291,773 व`
  - Ref: `Территория Турции, включая озёра, занимает 783 562 кв. км (300 948 кв. миль), из которых 755 688 кв. км (291 773 кв. мил`
  - Hyp: `Площадь Турции, включая озёра, составляет 783 562 квадратных километра (300 948 квадратных миль), из которых 755 688 ква`

### `translategemma-27B`
- **full_t1_zh_hi_1** (`zh->hi`, `medium/standard`, chrF++ `35.1`):  
  - Src: `洛基山队周五晚以 5:2 战胜国民队，这样至少取得一张外卡，但是仍然希望保住第一集团头衔。`
  - Ref: `शुक्रवार की रात को नेशनल्स पर 5-2 से जीत दर्ज़ करके रॉकीज ने एक वाइल्ड-कार्ड स्पॉट प्राप्त किया, लेकिन वे अभी भी पहला डिव`
  - Hyp: `रॉकी माउंटेन टीम ने शुक्रवार रात नेशनल टीम को 5-2 से हराया, जिससे उन्होंने कम से कम एक वाइल्ड कार्ड स्थान सुनिश्चित कर ल`
- **full_t2_zh_1** (`zh->hi`, `medium/standard`, chrF++ `47.0`):  
  - Src: `看起来它陷入了重启循环，触发了塔斯莫塔的重置功能。`
  - Ref: `लगता है कि यह रीबूट लूप में है और टास्मोटास रीसेट फ़ीचर को शुरू कर रहा है.`
  - Hyp: `ऐसा लगता है कि यह रीबूट लूप में फंस गया है, और इसने Tasmota के रीसेट फ़ंक्शन को ट्रिगर कर दिया है।`
- **full_t3_zh_fr_1** (`zh->fr`, `hard/technical_jargon`, chrF++ `47.0`):  
  - Src: `土耳其领土长 1,600 多公里（1,000 英里），宽 800 公里（500 英里），大致呈矩形。`
  - Ref: `Le territoire de la Turquie est long de plus de 1600 kilomètres (1000 miles) et large de 800 kilomètres (500 miles), ave`
  - Hyp: `Le territoire turc s'étend sur plus de 1 600 kilomètres de long et 800 kilomètres de large, et a une forme approximative`
- **full_t3_hi_ru_2** (`hi->ru`, `hard/complex_literary`, chrF++ `58.2`):  
  - Src: `तुर्की का इलाका, झीलों सहित, 783,562 वर्ग किलोमीटर (300,948 वर्ग मील) पर हैं ,जिसमें से 755,688 वर्ग किलोमीटर (291,773 व`
  - Ref: `Территория Турции, включая озёра, занимает 783 562 кв. км (300 948 кв. миль), из которых 755 688 кв. км (291 773 кв. мил`
  - Hyp: `Территория Турции, включая озера, составляет 783 562 квадратных километра (300 948 квадратных миль), из которых 755 688 `
