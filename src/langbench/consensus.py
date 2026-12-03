"""Multi-model Minimum Bayes Risk (MBR) consensus gap-filler."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from langbench.metrics import sentence_chrf_pp


def select_mbr_medoid(candidates: dict[str, str]) -> dict[str, Any]:
    """Select the candidate maximizing mean pairwise chrF++ against all other models."""
    cleaned = {model: text.strip() for model, text in candidates.items() if text and text.strip()}
    if not cleaned:
        return {
            "reference": "",
            "selected_model": None,
            "mean_agreement_chrf": 0.0,
            "model_scores": {},
            "candidates": {},
        }

    models = list(cleaned.keys())
    if len(models) == 1:
        m0 = models[0]
        return {
            "reference": cleaned[m0],
            "selected_model": m0,
            "mean_agreement_chrf": 100.0,
            "model_scores": {m0: 100.0},
            "candidates": cleaned,
        }

    model_scores: dict[str, float] = {}
    for m_i in models:
        peers = [m_j for m_j in models if m_j != m_i]
        scores = [sentence_chrf_pp(cleaned[m_i], cleaned[m_j]) for m_j in peers]
        model_scores[m_i] = round(sum(scores) / len(scores), 4)

    best_model = max(models, key=lambda m: (model_scores[m], len(cleaned[m])))
    return {
        "reference": cleaned[best_model],
        "selected_model": best_model,
        "mean_agreement_chrf": model_scores[best_model],
        "model_scores": model_scores,
        "candidates": cleaned,
    }


TranslateFn = Callable[[str, str, str], str]


def fill_dataset_gaps(
    input_jsonl: Path,
    output_jsonl: Path,
    target_isos: list[str],
    model_translators: dict[str, TranslateFn],
    min_models: int = 3,
) -> dict[str, int]:
    """Fill missing language translations in N-way JSONL via multi-model MBR consensus."""
    if len(model_translators) < min_models:
        raise ValueError(
            f"Consensus gap-filling requires at least {min_models} models, got {len(model_translators)}."
        )

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    records_total = 0
    gaps_filled = 0

    with input_jsonl.open("r", encoding="utf-8") as fin, output_jsonl.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            rec = json.loads(line)
            records_total += 1
            translations: dict[str, str] = dict(rec.get("translations", {}))
            provenance: dict[str, Any] = dict(rec.get("consensus_provenance", {}))

            # Prefer non-English pivot if available, else first present source language
            available_sources = [iso for iso in translations if translations[iso].strip()]
            if not available_sources:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                continue

            non_en = [iso for iso in available_sources if iso != "en"]
            anchor_iso = non_en[0] if non_en else available_sources[0]
            anchor_text = translations[anchor_iso]

            for tgt in target_isos:
                if translations.get(tgt, "").strip():
                    continue
                candidates = {
                    model_name: fn(anchor_text, anchor_iso, tgt)
                    for model_name, fn in model_translators.items()
                }
                consensus = select_mbr_medoid(candidates)
                if consensus["reference"]:
                    translations[tgt] = consensus["reference"]
                    provenance[tgt] = {
                        "anchor_iso": anchor_iso,
                        "selected_model": consensus["selected_model"],
                        "mean_agreement_chrf": consensus["mean_agreement_chrf"],
                        "model_scores": consensus["model_scores"],
                        "candidates": consensus["candidates"],
                    }
                    gaps_filled += 1

            rec["translations"] = translations
            if provenance:
                rec["consensus_provenance"] = provenance
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {"records": records_total, "gaps_filled": gaps_filled}
