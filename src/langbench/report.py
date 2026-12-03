"""Aggregation, composite Final Overall Score, and Markdown/JSON report generation."""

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
    """Extract representative Track 1 and Track 2 samples for qualitative inspection."""
    samples: list[dict[str, str]] = []
    t1 = [r for r in records if r["track"] == "detect_single" and r["source_iso"] != "en"]
    t2 = [r for r in records if r["track"] == "detect_multi" and r["source_iso"] != "en"]
    for rec in (t1[:max_samples] + t2[:1]):
        for tgt, m in list(rec["per_target"].items())[:1]:
            samples.append(
                {
                    "item_id": rec["item_id"],
                    "track": rec["track"],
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
) -> dict[str, Any]:
    """Compute Track 1, Track 2, and Final Overall Score (0-100) from track aggregates."""
    t1_judge = t1_stats.get("mean_judge_overall")
    t2_judge = t2_stats.get("mean_judge_overall")
    has_hybrid = t1_judge is not None and t2_judge is not None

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

    mean_leak = 0.5 * (float(t1_stats["english_leak_pct"]) + float(t2_stats["english_leak_pct"]))
    final_score = max(0.0, min(100.0, 0.50 * t1_score + 0.50 * t2_score - 0.50 * mean_leak))

    return {
        "scoring_mode": scoring_mode,
        "track1_score": round(t1_score, 2),
        "track2_score": round(t2_score, 2),
        "final_overall_score": round(final_score, 2),
    }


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
    """Compute Track 1, Track 2, Final Overall Score, judge attribution, and breakdowns."""
    if not records:
        return {}

    model_name = records[0]["model"]
    adapter = records[0].get("adapter", "default")
    judge_models = _collect_judge_models(records)

    t1 = [r for r in records if r["track"] == "detect_single"]
    t2 = [r for r in records if r["track"] == "detect_multi"]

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

    json_rate = 100.0 * mean_or_zero(1.0 if r["json_valid"] else 0.0 for r in t2)
    lid_rate = 100.0 * mean_or_zero(1.0 if r["source_lid_correct"] else 0.0 for r in t2)
    t2_full = {
        **t2_stats,
        "json_valid_pct": round(json_rate, 1),
        "source_lid_pct": round(lid_rate, 1),
    }

    composite = compute_composite_scores(t1_stats, t2_full)

    all_latencies = [float(r["latency_s"]) for r in records]
    total_time = sum(all_latencies)
    total_targets = sum(len(r["target_isos"]) for r in records)

    by_src: dict[str, list[float]] = defaultdict(list)
    by_tgt: dict[str, list[float]] = defaultdict(list)
    by_cat_chrf: dict[str, list[float]] = defaultdict(list)
    by_cat_judge: dict[str, list[float]] = defaultdict(list)
    for rec in records:
        cat = rec.get("category", "standard")
        for tgt, m in rec["per_target"].items():
            by_src[rec["source_iso"]].append(float(m["chrf_pp"]))
            by_tgt[tgt].append(float(m["chrf_pp"]))
            by_cat_chrf[cat].append(float(m["chrf_pp"]))
            if isinstance(m.get("judge"), dict) and m["judge"].get("overall") is not None:
                by_cat_judge[cat].append(float(m["judge"]["overall"]))

    by_category: dict[str, dict[str, Any]] = {}
    for cat, vals in sorted(by_cat_chrf.items()):
        entry: dict[str, Any] = {"n_targets": len(vals), "mean_chrf_pp": round(mean_or_zero(vals), 2)}
        if by_cat_judge.get(cat):
            entry["mean_judge_overall"] = round(mean_or_zero(by_cat_judge[cat]), 2)
        by_category[cat] = entry

    return {
        "model": model_name,
        "adapter": adapter,
        "judge_models": judge_models,
        **composite,
        "prompts": len(records),
        "total_targets": total_targets,
        "total_time_s": round(total_time, 1),
        "mean_latency_s": round(mean_or_zero(all_latencies), 2),
        "targets_per_sec": round(total_targets / total_time, 3) if total_time > 0 else 0.0,
        "track1": t1_stats,
        "track1_non_en_to_non_en": t1_non_en,
        "track2": t2_full,
        "track2_non_en_to_non_en": t2_non_en,
        "by_category": by_category,
        "by_source_chrf": {iso: round(mean_or_zero(by_src[iso]), 2) for iso in ALL_ISOS if by_src[iso]},
        "by_target_chrf": {iso: round(mean_or_zero(by_tgt[iso]), 2) for iso in ALL_ISOS if by_tgt[iso]},
        "samples": _collect_qualitative_samples(records),
    }


def generate_markdown_report(
    summaries: list[dict[str, Any]],
    title: str = "LangBench Translation Accuracy Report",
) -> str:
    """Render a comparative Markdown leaderboard foregrounding Final Overall Score and Judge Model."""
    lines: list[str] = [f"# {title}", ""]

    all_judges = sorted({jm for s in summaries for jm in s.get("judge_models", [])})
    judge_str = ", ".join(f"`{j}`" for j in all_judges) if all_judges else "None (lexical metrics only)"
    modes = sorted({s.get("scoring_mode", "lexical_only") for s in summaries})

    lines.append("## Benchmark Metadata & Scoring Formula")
    lines.append("")
    lines.append(f"- **Judge Model(s)**: {judge_str}")
    lines.append(f"- **Scoring Mode(s)**: {', '.join(f'`{m}`' for m in modes)}")
    lines.append(
        "- **Final Overall Score (`0–100`)**: `0.50 * Track1_Score + 0.50 * Track2_Score - 0.50 * Mean_EN_Leak_Pct`"
    )
    lines.append(
        "  - *Hybrid (`hybrid_judge_lexical`)*: `Track1 = 0.55*Judge + 0.35*chrF++ + 0.10*Compliance`; "
        "`Track2 = 0.50*Judge + 0.30*chrF++ + 0.10*Source_LID + 0.10*Compliance`"
    )
    lines.append(
        "  - *Lexical-only (`lexical_only`)*: `Track1 = 0.80*chrF++ + 0.20*Compliance`; "
        "`Track2 = 0.70*chrF++ + 0.15*Source_LID + 0.15*Compliance`"
    )
    # Surface family-overlap note if a Qwen judge scores a Qwen model
    if any("qwen" in j.lower() for j in all_judges) and any("qwen" in s["model"].lower() for s in summaries):
        lines.append(
            "- **Bias Disclosure**: A Qwen-family judge (`"
            + ", ".join(all_judges)
            + "`) evaluated models including a Qwen-family candidate; inspect Track 1/2 `chrF++` alongside Judge MQM scores."
        )
    lines.append("")

    lines.append("## Overall Translation Accuracy Summary")
    lines.append("")
    lines.append(
        "| Model | Final Overall Score | Judge Model | Prompts / Targets | T1 Score | T2 Score | Judge MQM (T1 / T2) | chrF++ (T1 / T2) | Non-EN->Non-EN chrF++ (T1 / T2) | Source LID Acc | EN Leak |"
    )
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in sorted(summaries, key=lambda x: x["final_overall_score"], reverse=True):
        t1 = s["track1"]
        t1ne = s["track1_non_en_to_non_en"]
        t2 = s["track2"]
        t2ne = s["track2_non_en_to_non_en"]
        jm = ", ".join(s.get("judge_models", [])) or "none"
        j_t1 = f"{t1['mean_judge_overall']:.1f}" if "mean_judge_overall" in t1 else "-"
        j_t2 = f"{t2['mean_judge_overall']:.1f}" if "mean_judge_overall" in t2 else "-"
        mean_leak = 0.5 * (t1["english_leak_pct"] + t2["english_leak_pct"])
        lines.append(
            f"| `{s['model']}` | **{s['final_overall_score']:.2f}** | `{jm}` | "
            f"{s['prompts']} / {s['total_targets']} | {s['track1_score']:.2f} | {s['track2_score']:.2f} | "
            f"{j_t1} / {j_t2} | {t1['corpus_chrf_pp']:.2f} / {t2['corpus_chrf_pp']:.2f} | "
            f"{t1ne['corpus_chrf_pp']:.2f} / {t2ne['corpus_chrf_pp']:.2f} | "
            f"{t2['source_lid_pct']:.1f}% | {mean_leak:.1f}% |"
        )

    lines.extend(["", "## Track 1: Auto-Detect Source -> Single Target (Pure Translation Accuracy)", ""])
    lines.append(
        "| Model | Adapter | Samples | T1 Score | Judge MQM | chrF++ (All) | chrF++ (Non-EN->Non-EN) | Macro BLEU | Target Compliance | Mean Latency |"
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

    lines.extend(["", "## Track 2: Auto-Detect Source -> 3 Targets in Single Prompt (JSON)", ""])
    lines.append(
        "| Model | Samples | T2 Score | Judge MQM | JSON Valid | Source LID Acc | chrF++ (All) | chrF++ (Non-EN->Non-EN) | Target Compliance | Targets/s |"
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

    all_cats = sorted({c for s in summaries for c in s.get("by_category", {})})
    if any(c != "standard" for c in all_cats):
        lines.extend(["", "## Difficulty Category Breakdown (Mean chrF++ / Judge MQM)", ""])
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

    lines.extend(["", "## Per-Source-Language Mean chrF++ (Track 1 + Track 2 Combined)", ""])
    src_header = "| Model | " + " | ".join(ALL_ISOS) + " |"
    src_sep = "|---|" + "|".join(["---:"] * len(ALL_ISOS)) + "|"
    lines.extend([src_header, src_sep])
    for s in summaries:
        vals = " | ".join(
            f"{s['by_source_chrf'][iso]:.1f}" if iso in s["by_source_chrf"] else "-"
            for iso in ALL_ISOS
        )
        lines.append(f"| `{s['model']}` | {vals} |")

    lines.extend(["", "## Per-Target-Language Mean chrF++ (Track 1 + Track 2 Combined)", ""])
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
                f"- **{smp['item_id']}** (`{smp['pair']}`, `{smp['category']}`, chrF++ `{smp['chrf_pp']}`):  "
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
