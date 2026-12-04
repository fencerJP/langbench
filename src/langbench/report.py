"""Aggregation, 3-track Final Overall Score, parity verification, and report generation."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from langbench.languages import ALL_ISOS
from langbench.metrics import corpus_bleu, corpus_chrf_pp, mean_or_zero


def load_predictions(jsonl_path: Path) -> list[dict[str, Any]]:
    """Load prediction records from a JSONL file."""
    rows: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _collect_qualitative_samples(records: list[dict[str, Any]], max_samples: int = 2) -> list[dict[str, str]]:
    """Extract representative Track 1, Track 2, and Track 3 samples for qualitative inspection."""
    samples: list[dict[str, str]] = []
    t1 = [r for r in records if r["track"] == "detect_single" and r["source_iso"] != "en"]
    t2 = [r for r in records if r["track"] == "detect_multi" and r["source_iso"] != "en"]
    t3 = [r for r in records if r["track"] == "hard_challenge" and r["source_iso"] != "en"]
    for rec in (t1[:1] + t2[:1] + t3[:max_samples]):
        for tgt, m in list(rec["per_target"].items())[:1]:
            samples.append(
                {
                    "item_id": rec["item_id"],
                    "track": rec["track"],
                    "difficulty_tier": rec.get("difficulty_tier", rec.get("difficulty", "medium")),
                    "category": rec.get("category", "standard"),
                    "pair": f"{rec['source_iso']}->{tgt}",
                    "chrf_pp": f"{m['chrf_pp']:.1f}",
                    "source": rec["source_text"][:120].replace("\n", " "),
                    "reference": m["reference"][:120].replace("\n", " "),
                    "hypothesis": (m["hypothesis"] or "<EMPTY>")[:120].replace("\n", " "),
                }
            )
    return samples


def compute_composite_scores(
    t1_stats: dict[str, Any],
    t2_stats: dict[str, Any],
    t3_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute Track 1, Track 2, optional Track 3, and Final Overall Score (0-100)."""
    has_t3 = t3_stats is not None and t3_stats.get("n_targets", 0) > 0
    t1_judge = t1_stats.get("mean_judge_overall")
    t2_judge = t2_stats.get("mean_judge_overall")
    t3_judge = t3_stats.get("mean_judge_overall") if has_t3 and t3_stats is not None else None

    has_hybrid = (t1_judge is not None and t2_judge is not None) and (not has_t3 or t3_judge is not None)

    if has_hybrid:
        scoring_mode = "hybrid_judge_lexical"
        t1_score = (
            0.55 * float(t1_judge)
            + 0.35 * float(t1_stats["corpus_chrf_pp"])
            + 0.10 * float(t1_stats["target_compliance_pct"])
        )
        t2_score = (
            0.50 * float(t2_judge)
            + 0.30 * float(t2_stats["corpus_chrf_pp"])
            + 0.10 * float(t2_stats["source_lid_pct"])
            + 0.10 * float(t2_stats["target_compliance_pct"])
        )
        t3_score = (
            0.55 * float(t3_judge)
            + 0.35 * float(t3_stats["corpus_chrf_pp"])
            + 0.10 * float(t3_stats["target_compliance_pct"])
        ) if has_t3 and t3_stats is not None else None
    else:
        scoring_mode = "lexical_only"
        t1_score = (
            0.80 * float(t1_stats["corpus_chrf_pp"])
            + 0.20 * float(t1_stats["target_compliance_pct"])
        )
        t2_score = (
            0.70 * float(t2_stats["corpus_chrf_pp"])
            + 0.15 * float(t2_stats["source_lid_pct"])
            + 0.15 * float(t2_stats["target_compliance_pct"])
        )
        t3_score = (
            0.80 * float(t3_stats["corpus_chrf_pp"])
            + 0.20 * float(t3_stats["target_compliance_pct"])
        ) if has_t3 and t3_stats is not None else None

    leak_vals = [float(t1_stats["english_leak_pct"]), float(t2_stats["english_leak_pct"])]
    if has_t3 and t3_stats is not None:
        leak_vals.append(float(t3_stats["english_leak_pct"]))
    mean_leak = sum(leak_vals) / len(leak_vals)

    if t3_score is not None:
        raw_overall = 0.35 * t1_score + 0.35 * t2_score + 0.30 * t3_score - 0.50 * mean_leak
    else:
        raw_overall = 0.50 * t1_score + 0.50 * t2_score - 0.50 * mean_leak

    final_score = max(0.0, min(100.0, raw_overall))
    out: dict[str, Any] = {
        "scoring_mode": scoring_mode,
        "track1_score": round(t1_score, 2),
        "track2_score": round(t2_score, 2),
        "final_overall_score": round(final_score, 2),
    }
    if t3_score is not None:
        out["track3_score"] = round(t3_score, 2)
    return out


def _collect_judge_models(records: list[dict[str, Any]]) -> list[str]:
    names: set[str] = set()
    for rec in records:
        if rec.get("judge_model"):
            names.add(str(rec["judge_model"]))
        for m in rec.get("per_target", {}).values():
            j = m.get("judge")
            if isinstance(j, dict) and j.get("judge_model"):
                names.add(str(j["judge_model"]))
    return sorted(names)


def summarize_model(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute 3-track metrics, Final Overall Score, difficulty tier breakdown, and judge info."""
    if not records:
        return {}

    model_name = records[0]["model"]
    adapter = records[0].get("adapter", "default")
    judge_models = _collect_judge_models(records)

    t1 = [r for r in records if r["track"] == "detect_single"]
    t2 = [r for r in records if r["track"] == "detect_multi"]
    t3 = [r for r in records if r["track"] == "hard_challenge"]

    def _agg_targets(subset: list[dict[str, Any]], non_en_only: bool = False) -> dict[str, Any]:
        hyps: list[str] = []
        refs: list[str] = []
        chrf_scores: list[float] = []
        judge_scores: list[float] = []
        compliant_flags: list[float] = []
        leak_flags: list[float] = []
        bleu_by_tgt: dict[str, tuple[list[str], list[str]]] = defaultdict(lambda: ([], []))

        for rec in subset:
            src = rec["source_iso"]
            for tgt, m in rec["per_target"].items():
                if non_en_only and (src == "en" or tgt == "en"):
                    continue
                hyps.append(m["hypothesis"])
                refs.append(m["reference"])
                chrf_scores.append(float(m["chrf_pp"]))
                if isinstance(m.get("judge"), dict) and m["judge"].get("overall") is not None:
                    judge_scores.append(float(m["judge"]["overall"]))
                compliant_flags.append(1.0 if m["compliant"] else 0.0)
                leak_flags.append(1.0 if m["english_leak"] else 0.0)
                bleu_by_tgt[tgt][0].append(m["hypothesis"])
                bleu_by_tgt[tgt][1].append(m["reference"])

        macro_bleu = mean_or_zero(
            corpus_bleu(h, r, tgt) for tgt, (h, r) in bleu_by_tgt.items() if h
        )
        res: dict[str, Any] = {
            "n_targets": len(hyps),
            "corpus_chrf_pp": round(corpus_chrf_pp(hyps, refs), 2),
            "mean_chrf_pp": round(mean_or_zero(chrf_scores), 2),
            "macro_bleu": round(macro_bleu, 2),
            "target_compliance_pct": round(100.0 * mean_or_zero(compliant_flags), 1),
            "english_leak_pct": round(100.0 * mean_or_zero(leak_flags), 1),
        }
        if judge_scores:
            res["mean_judge_overall"] = round(mean_or_zero(judge_scores), 2)
        return res

    t1_stats = _agg_targets(t1, non_en_only=False)
    t1_non_en = _agg_targets(t1, non_en_only=True)
    t2_stats = _agg_targets(t2, non_en_only=False)
    t2_non_en = _agg_targets(t2, non_en_only=True)
    t3_stats = _agg_targets(t3, non_en_only=False)
    t3_non_en = _agg_targets(t3, non_en_only=True)

    json_rate = 100.0 * mean_or_zero(1.0 if r["json_valid"] else 0.0 for r in t2)
    lid_rate = 100.0 * mean_or_zero(1.0 if r["source_lid_correct"] else 0.0 for r in t2)
    t2_full = {
        **t2_stats,
        "json_valid_pct": round(json_rate, 1),
        "source_lid_pct": round(lid_rate, 1),
    }

    composite = compute_composite_scores(t1_stats, t2_full, t3_stats if t3 else None)

    all_latencies = [float(r["latency_s"]) for r in records]
    total_time = sum(all_latencies)
    total_targets = sum(len(r["target_isos"]) for r in records)

    by_src: dict[str, list[float]] = defaultdict(list)
    by_tgt: dict[str, list[float]] = defaultdict(list)
    by_cat_chrf: dict[str, list[float]] = defaultdict(list)
    by_cat_judge: dict[str, list[float]] = defaultdict(list)
    by_tier_chrf: dict[str, list[float]] = defaultdict(list)
    by_tier_judge: dict[str, list[float]] = defaultdict(list)

    for rec in records:
        cat = rec.get("category", "standard")
        dtier = rec.get("difficulty_tier", rec.get("difficulty", "medium"))
        if dtier == "standard":
            dtier = "medium"
        for tgt, m in rec["per_target"].items():
            ch = float(m["chrf_pp"])
            by_src[rec["source_iso"]].append(ch)
            by_tgt[tgt].append(ch)
            by_cat_chrf[cat].append(ch)
            by_tier_chrf[dtier].append(ch)
            if isinstance(m.get("judge"), dict) and m["judge"].get("overall") is not None:
                jv = float(m["judge"]["overall"])
                by_cat_judge[cat].append(jv)
                by_tier_judge[dtier].append(jv)

    by_category: dict[str, dict[str, Any]] = {}
    for cat, vals in sorted(by_cat_chrf.items()):
        entry: dict[str, Any] = {"n_targets": len(vals), "mean_chrf_pp": round(mean_or_zero(vals), 2)}
        if by_cat_judge.get(cat):
            entry["mean_judge_overall"] = round(mean_or_zero(by_cat_judge[cat]), 2)
        by_category[cat] = entry

    by_difficulty_tier: dict[str, dict[str, Any]] = {}
    for dtier in ("low", "medium", "hard"):
        vals = by_tier_chrf.get(dtier)
        if vals:
            entry = {"n_targets": len(vals), "mean_chrf_pp": round(mean_or_zero(vals), 2)}
            if by_tier_judge.get(dtier):
                entry["mean_judge_overall"] = round(mean_or_zero(by_tier_judge[dtier]), 2)
            by_difficulty_tier[dtier] = entry

    return {
        "model": model_name,
        "adapter": adapter,
        "judge_models": judge_models,
        **composite,
        "prompts": len(records),
        "total_targets": total_targets,
        "item_ids": sorted(r["item_id"] for r in records),
        "total_time_s": round(total_time, 1),
        "mean_latency_s": round(mean_or_zero(all_latencies), 2),
        "targets_per_sec": round(total_targets / total_time, 3) if total_time > 0 else 0.0,
        "track1": t1_stats,
        "track1_non_en_to_non_en": t1_non_en,
        "track2": t2_full,
        "track2_non_en_to_non_en": t2_non_en,
        "track3": t3_stats,
        "track3_non_en_to_non_en": t3_non_en,
        "by_difficulty_tier": by_difficulty_tier,
        "by_category": by_category,
        "by_source_chrf": {iso: round(mean_or_zero(by_src[iso]), 2) for iso in ALL_ISOS if by_src[iso]},
        "by_target_chrf": {iso: round(mean_or_zero(by_tgt[iso]), 2) for iso in ALL_ISOS if by_tgt[iso]},
        "samples": _collect_qualitative_samples(records),
    }


def check_prompt_parity(summaries: list[dict[str, Any]]) -> tuple[bool, str]:
    """Verify that all summarized models ran on the exact same set of prompt IDs."""
    if len(summaries) <= 1:
        n = summaries[0]["prompts"] if summaries else 0
        return True, f"Single model ({n} prompts)"
    ref_ids = set(summaries[0].get("item_ids", []))
    all_equal = all(set(s.get("item_ids", [])) == ref_ids for s in summaries[1:])
    if all_equal:
        return True, f"100% Prompt Parity ({len(ref_ids)} identical prompts across all {len(summaries)} models)"
    counts = ", ".join(f"{s['model']}={s['prompts']}" for s in summaries)
    return False, f"WARNING: Unequal prompt sets ({counts})"


def generate_markdown_report(
    summaries: list[dict[str, Any]],
    title: str = "LangBench Translation Accuracy Report",
) -> str:
    """Render a comparative Markdown leaderboard across 3 tracks and low/medium/hard tiers."""
    lines: list[str] = [f"# {title}", ""]

    all_judges = sorted({jm for s in summaries for jm in s.get("judge_models", [])})
    judge_str = ", ".join(f"`{j}`" for j in all_judges) if all_judges else "None (lexical metrics only)"
    modes = sorted({s.get("scoring_mode", "lexical_only") for s in summaries})
    has_t3 = any("track3_score" in s for s in summaries)
    parity_ok, parity_msg = check_prompt_parity(summaries)

    lines.append("## Benchmark Metadata & Scoring Formula")
    lines.append("")
    lines.append(f"- **Prompt Parity**: {'✅ ' if parity_ok else '⚠️ '}{parity_msg}")
    lines.append(f"- **Judge Model(s)**: {judge_str}")
    lines.append(f"- **Scoring Mode(s)**: {', '.join(f'`{m}`' for m in modes)}")
    if has_t3:
        lines.append(
            "- **Final Overall Score (`0–100`)**: `0.35 * T1 (Single) + 0.35 * T2 (Multi) + 0.30 * T3 (Hard) - 0.50 * Mean_EN_Leak_Pct`"
        )
    else:
        lines.append(
            "- **Final Overall Score (`0–100`)**: `0.50 * T1 (Single) + 0.50 * T2 (Multi) - 0.50 * Mean_EN_Leak_Pct`"
        )
    lines.append(
        "  - *Hybrid (`hybrid_judge_lexical`)*: `T1 (Single)/T3 (Hard) = 0.55*Judge + 0.35*chrF++ + 0.10*Compliance`; "
        "`T2 (Multi) = 0.50*Judge + 0.30*chrF++ + 0.10*Source_LID + 0.10*Compliance`"
    )
    lines.append(
        "  - *Lexical-only (`lexical_only`)*: `T1 (Single)/T3 (Hard) = 0.80*chrF++ + 0.20*Compliance`; "
        "`T2 (Multi) = 0.70*chrF++ + 0.15*Source_LID + 0.15*Compliance`"
    )
    if any("qwen" in j.lower() for j in all_judges) and any("qwen" in s["model"].lower() for s in summaries):
        lines.append(
            "- **Bias Disclosure**: A Qwen-family judge evaluated models including a Qwen-family candidate; inspect Track chrF++ alongside Judge MQM scores."
        )
    lines.append("")

    lines.append("## Metrics Glossary")
    lines.append("")
    lines.append(
        "- **Judge MQM (`0–100`)**: Reference-guided semantic adequacy and fluency score assigned by the Judge LLM using anchored Multidimensional Quality Metrics (MQM) criteria (`100` = exact semantic/stylistic match; `85` = minor nuance/stylistic flaw; `70` = noticeable accuracy, register, or omission flaw; `50` = major distortion or missing clause; `<30` = wrong language or unintelligible)."
    )
    lines.append(
        "- **chrF++ (`0–100`)**: Character and word n-gram F-score (`sacrebleu`, `word_order=2`) comparing the translation against the human reference. Unlike BLEU, it requires no language-specific word tokenizer and scores CJK, Hangul, Devanagari, Arabic, Cyrillic, and Latin scripts uniformly."
    )
    lines.append(
        "- **Source LID Acc (`%`)**: Percentage of `T2 (Multi)` prompts where the model correctly detected and reported the unspecified source language's ISO code in `detected_language`."
    )
    lines.append(
        "- **EN Leak (`%`)**: Percentage of non-English-to-non-English target translations where the model erroneously outputted English instead of the requested target language (penalized in the Final Overall Score)."
    )
    lines.append("")

    lines.append("## Overall Translation Accuracy Summary")
    lines.append("")
    lines.append(
        "| Model | Final Overall Score | Judge Model | Prompts / Targets | T1 (Single) | T2 (Multi) | T3 (Hard) | Judge MQM (T1 / T2 / T3) | chrF++ (T1 / T2 / T3) | Source LID Acc | EN Leak |"
    )
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in sorted(summaries, key=lambda x: x["final_overall_score"], reverse=True):
        t1 = s["track1"]
        t2 = s["track2"]
        t3 = s.get("track3", {})
        jm = ", ".join(s.get("judge_models", [])) or "none"
        j_t1 = f"{t1['mean_judge_overall']:.1f}" if "mean_judge_overall" in t1 else "-"
        j_t2 = f"{t2['mean_judge_overall']:.1f}" if "mean_judge_overall" in t2 else "-"
        j_t3 = f"{t3['mean_judge_overall']:.1f}" if "mean_judge_overall" in t3 else "-"
        t3_sc = f"{s['track3_score']:.2f}" if "track3_score" in s else "-"
        t3_chrf = f"{t3.get('corpus_chrf_pp', 0.0):.2f}" if t3.get("n_targets") else "-"
        leaks = [t1["english_leak_pct"], t2["english_leak_pct"]]
        if t3.get("n_targets"):
            leaks.append(t3["english_leak_pct"])
        mean_leak = sum(leaks) / len(leaks)
        lines.append(
            f"| `{s['model']}` | **{s['final_overall_score']:.2f}** | `{jm}` | "
            f"{s['prompts']} / {s['total_targets']} | {s['track1_score']:.2f} | {s['track2_score']:.2f} | {t3_sc} | "
            f"{j_t1} / {j_t2} / {j_t3} | {t1['corpus_chrf_pp']:.2f} / {t2['corpus_chrf_pp']:.2f} / {t3_chrf} | "
            f"{t2['source_lid_pct']:.1f}% | {mean_leak:.1f}% |"
        )

    lines.extend(["", "## T1 (Single): Auto-Detect Source -> Single Target (Low/Medium)", ""])
    lines.append(
        "| Model | Template | Samples | T1 (Single) | Judge MQM | chrF++ (All) | chrF++ (Non-EN->Non-EN) | Macro BLEU | Target Compliance | Mean Latency |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in sorted(summaries, key=lambda x: x["track1_score"], reverse=True):
        t1 = s["track1"]
        t1ne = s["track1_non_en_to_non_en"]
        j_t1 = f"{t1['mean_judge_overall']:.1f}" if "mean_judge_overall" in t1 else "-"
        lines.append(
            f"| `{s['model']}` | `{s['adapter']}` | {t1['n_targets']} | {s['track1_score']:.2f} | {j_t1} | "
            f"{t1['corpus_chrf_pp']:.2f} | {t1ne['corpus_chrf_pp']:.2f} | {t1['macro_bleu']:.2f} | "
            f"{t1['target_compliance_pct']:.1f}% | {s['mean_latency_s']:.2f}s |"
        )

    lines.extend(["", "## T2 (Multi): Auto-Detect Source -> 3 Targets in Single Prompt (JSON)", ""])
    lines.append(
        "| Model | Samples | T2 (Multi) | Judge MQM | JSON Valid | Source LID Acc | chrF++ (All) | chrF++ (Non-EN->Non-EN) | Target Compliance | Targets/s |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in sorted(summaries, key=lambda x: x["track2_score"], reverse=True):
        t2 = s["track2"]
        t2ne = s["track2_non_en_to_non_en"]
        j_t2 = f"{t2['mean_judge_overall']:.1f}" if "mean_judge_overall" in t2 else "-"
        lines.append(
            f"| `{s['model']}` | {t2['n_targets']} | {s['track2_score']:.2f} | {j_t2} | "
            f"{t2['json_valid_pct']:.1f}% | {t2['source_lid_pct']:.1f}% | "
            f"{t2['corpus_chrf_pp']:.2f} | {t2ne['corpus_chrf_pp']:.2f} | "
            f"{t2['target_compliance_pct']:.1f}% | {s['targets_per_sec']:.3f} |"
        )

    if has_t3:
        lines.extend(["", "## T3 (Hard): Slang, Technical Jargon, Complex Syntax", ""])
        lines.append(
            "| Model | Samples | T3 (Hard) | Judge MQM | chrF++ (All) | chrF++ (Non-EN->Non-EN) | Macro BLEU | Target Compliance |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for s in sorted(summaries, key=lambda x: x.get("track3_score", 0.0), reverse=True):
            t3 = s["track3"]
            t3ne = s["track3_non_en_to_non_en"]
            j_t3 = f"{t3['mean_judge_overall']:.1f}" if "mean_judge_overall" in t3 else "-"
            lines.append(
                f"| `{s['model']}` | {t3['n_targets']} | {s.get('track3_score', 0.0):.2f} | {j_t3} | "
                f"{t3['corpus_chrf_pp']:.2f} | {t3ne['corpus_chrf_pp']:.2f} | {t3['macro_bleu']:.2f} | "
                f"{t3['target_compliance_pct']:.1f}% |"
            )

    if any(s.get("by_difficulty_tier") for s in summaries):
        lines.extend(["", "## Granular Difficulty Tier Breakdown (Low / Medium / Hard — chrF++ / Judge MQM)", ""])
        lines.append("| Model | low | medium | hard |")
        lines.append("|---|---:|---:|---:|")
        for s in summaries:
            cells = []
            for dt in ("low", "medium", "hard"):
                info = s.get("by_difficulty_tier", {}).get(dt)
                if not info:
                    cells.append("-")
                elif "mean_judge_overall" in info:
                    cells.append(f"{info['mean_chrf_pp']:.1f} / {info['mean_judge_overall']:.1f}")
                else:
                    cells.append(f"{info['mean_chrf_pp']:.1f}")
            lines.append(f"| `{s['model']}` | " + " | ".join(cells) + " |")

    all_cats = sorted({c for s in summaries for c in s.get("by_category", {}) if c != "standard"})
    if all_cats:
        lines.extend(["", "## Hard Category Breakdown (chrF++ / Judge MQM)", ""])
        cat_header = "| Model | " + " | ".join(all_cats) + " |"
        cat_sep = "|---|" + "|".join(["---:"] * len(all_cats)) + "|"
        lines.extend([cat_header, cat_sep])
        for s in summaries:
            cells = []
            for c in all_cats:
                info = s.get("by_category", {}).get(c)
                if not info:
                    cells.append("-")
                elif "mean_judge_overall" in info:
                    cells.append(f"{info['mean_chrf_pp']:.1f} / {info['mean_judge_overall']:.1f}")
                else:
                    cells.append(f"{info['mean_chrf_pp']:.1f}")
            lines.append(f"| `{s['model']}` | " + " | ".join(cells) + " |")

    lines.extend(["", "## Per-Source-Language Mean chrF++ (All Tracks Combined)", ""])
    src_header = "| Model | " + " | ".join(ALL_ISOS) + " |"
    src_sep = "|---|" + "|".join(["---:"] * len(ALL_ISOS)) + "|"
    lines.extend([src_header, src_sep])
    for s in summaries:
        vals = " | ".join(
            f"{s['by_source_chrf'][iso]:.1f}" if iso in s["by_source_chrf"] else "-"
            for iso in ALL_ISOS
        )
        lines.append(f"| `{s['model']}` | {vals} |")

    lines.extend(["", "## Per-Target-Language Mean chrF++ (All Tracks Combined)", ""])
    tgt_header = "| Model | " + " | ".join(ALL_ISOS) + " |"
    tgt_sep = "|---|" + "|".join(["---:"] * len(ALL_ISOS)) + "|"
    lines.extend([tgt_header, tgt_sep])
    for s in summaries:
        vals = " | ".join(
            f"{s['by_target_chrf'][iso]:.1f}" if iso in s["by_target_chrf"] else "-"
            for iso in ALL_ISOS
        )
        lines.append(f"| `{s['model']}` | {vals} |")

    lines.extend(["", "## Qualitative Sample Inspection", ""])
    for s in summaries:
        lines.append(f"### `{s['model']}`")
        for smp in s.get("samples", []):
            lines.append(
                f"- **{smp['item_id']}** (`{smp['pair']}`, `{smp['difficulty_tier']}/{smp['category']}`, chrF++ `{smp['chrf_pp']}`):  "
            )
            lines.append(f"  - Src: `{smp['source']}`")
            lines.append(f"  - Ref: `{smp['reference']}`")
            lines.append(f"  - Hyp: `{smp['hypothesis']}`")
        lines.append("")

    return "\n".join(lines)


def write_report(
    result_files: list[Path],
    out_md: Path,
    out_json: Path | None = None,
    title: str = "LangBench Translation Accuracy Report",
) -> list[dict[str, Any]]:
    """Summarize multiple result JSONL files and write Markdown + optional JSON report."""
    summaries = [summarize_model(load_predictions(p)) for p in result_files if p.exists()]
    summaries = [s for s in summaries if s]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(generate_markdown_report(summaries, title=title), encoding="utf-8")
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summaries
