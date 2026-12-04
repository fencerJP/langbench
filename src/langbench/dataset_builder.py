"""Build unified 14-way parallel corpus and stratified evaluation manifests."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from langbench.download import DEFAULT_DATABANK_DIR
from langbench.hard_suite import assign_difficulty_tier
from langbench.languages import ALL_ISOS, LANG_BY_ISO, LANGUAGES

DEFAULT_DATA_DIR = Path("data")
DEFAULT_MANIFEST_DIR = DEFAULT_DATA_DIR / "manifests"


def load_flores_records(databank_dir: Path) -> list[dict[str, Any]]:
    """Load and align FLORES validation records across all 14 languages."""
    flores_dir = databank_dir / "flores"
    per_lang: dict[str, dict[int, dict[str, Any]]] = {}
    for lang in LANGUAGES:
        path = flores_dir / f"{lang.flores_code}.parquet"
        table = pq.read_table(path)
        rows: dict[int, dict[str, Any]] = {}
        ids = table["id"].to_pylist()
        sentences = table["sentence"].to_pylist()
        domains = table["domain"].to_pylist()
        topics = table["topic"].to_pylist()
        for idx, sent, dom, top in zip(ids, sentences, domains, topics):
            rows[int(idx)] = {
                "sentence": (sent or "").strip(),
                "domain": dom or "general",
                "topic": top or "",
            }
        per_lang[lang.iso] = rows

    common_ids = sorted(set.intersection(*(set(m.keys()) for m in per_lang.values())))
    records: list[dict[str, Any]] = []
    for row_id in common_ids:
        translations = {iso: per_lang[iso][row_id]["sentence"] for iso in ALL_ISOS}
        if not all(translations.values()):
            continue
        meta = per_lang["en"][row_id]
        records.append(
            {
                "uid": f"flores:{row_id}",
                "dataset": "flores",
                "domain": str(meta["domain"]),
                "topic": str(meta["topic"]),
                "translations": translations,
            }
        )
    return records


def load_ntrex_records(databank_dir: Path) -> list[dict[str, Any]]:
    """Load and align NTREX-128 records across all 14 languages."""
    ntrex_dir = databank_dir / "ntrex"
    per_lang: dict[str, list[str]] = {}
    for lang in LANGUAGES:
        path = ntrex_dir / f"{lang.ntrex_dir}.txt"
        with path.open("r", encoding="utf-8") as f:
            per_lang[lang.iso] = [line.strip() for line in f]

    min_len = min(len(v) for v in per_lang.values())
    records: list[dict[str, Any]] = []
    for idx in range(min_len):
        translations = {iso: per_lang[iso][idx] for iso in ALL_ISOS}
        if not all(translations.values()):
            continue
        records.append(
            {
                "uid": f"ntrex:{idx}",
                "dataset": "ntrex",
                "domain": "news",
                "topic": "newstest2019",
                "translations": translations,
            }
        )
    return records


def load_wmt24pp_records(databank_dir: Path) -> list[dict[str, Any]]:
    """Load and align WMT24++ records across all 14 languages (filtering canary/bad source)."""
    wmt_dir = databank_dir / "wmt24pp"
    per_lang: dict[str, dict[tuple[str, int], dict[str, str]]] = {}
    en_by_key: dict[tuple[str, int], dict[str, str]] = {}

    for lang in LANGUAGES:
        if lang.wmt24pp_file is None:
            continue
        path = wmt_dir / lang.wmt24pp_file
        rows: dict[tuple[str, int], dict[str, str]] = {}
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                if obj.get("is_bad_source") or obj.get("domain") == "canary":
                    continue
                src = (obj.get("source") or "").strip()
                tgt = (obj.get("target") or "").strip()
                if not src or not tgt:
                    continue
                key = (str(obj["document_id"]), int(obj["segment_id"]))
                rows[key] = {"target": tgt, "domain": str(obj.get("domain") or "general")}
                if key not in en_by_key:
                    en_by_key[key] = {"source": src, "domain": str(obj.get("domain") or "general")}
        per_lang[lang.iso] = rows

    common_keys = sorted(set.intersection(*(set(m.keys()) for m in per_lang.values())))
    records: list[dict[str, Any]] = []
    for key in common_keys:
        translations = {"en": en_by_key[key]["source"]}
        for iso, m in per_lang.items():
            translations[iso] = m[key]["target"]
        if not all(translations.values()):
            continue
        records.append(
            {
                "uid": f"wmt24pp:{key[0]}:{key[1]}",
                "dataset": "wmt24pp",
                "domain": en_by_key[key]["domain"],
                "topic": key[0],
                "translations": translations,
            }
        )
    return records


def build_unified_corpus(
    databank_dir: Path = DEFAULT_DATABANK_DIR,
    out_jsonl: Path = DEFAULT_DATA_DIR / "unified_nway.jsonl",
) -> list[dict[str, Any]]:
    """Combine FLORES, NTREX-128, and WMT24++ into one unified 14-way parallel JSONL."""
    records = (
        load_flores_records(databank_dir)
        + load_ntrex_records(databank_dir)
        + load_wmt24pp_records(databank_dir)
    )
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return records


def _pick_diverse_triplet(src_iso: str, rng: random.Random, include_en: bool) -> list[str]:
    """Select 3 target languages maximizing family/script diversity for Track 2."""
    candidates = [iso for iso in ALL_ISOS if iso != src_iso]
    if not include_en:
        candidates = [iso for iso in candidates if iso != "en"]
    rng.shuffle(candidates)

    chosen: list[str] = []
    seen_families: set[str] = set()
    seen_scripts: set[str] = set()

    # First pass: maximize distinct family + script
    for iso in candidates:
        spec = LANG_BY_ISO[iso]
        base_fam = spec.family.split(" ")[0]
        if base_fam not in seen_families and spec.script not in seen_scripts:
            chosen.append(iso)
            seen_families.add(base_fam)
            seen_scripts.add(spec.script)
            if len(chosen) == 3:
                return chosen

    # Second pass: fill remaining slots
    for iso in candidates:
        if iso not in chosen:
            chosen.append(iso)
            if len(chosen) == 3:
                return chosen
    return chosen


def _eligible_pool(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group reasonably sized parallel records (25..420 chars in EN) by dataset with tier tags."""
    by_ds: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        en_len = len(rec["translations"]["en"])
        if 25 <= en_len <= 420:
            tier, cat, dscore = assign_difficulty_tier(rec)
            enriched = dict(rec)
            enriched["difficulty_tier"] = tier
            enriched["category"] = cat
            enriched["difficulty_score"] = dscore
            enriched["difficulty"] = tier
            by_ds[rec["dataset"]].append(enriched)
    return by_ds


def _eligible_hard_pools(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Collect highest-scoring hard records grouped by category."""
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        en_len = len(rec["translations"]["en"])
        if 30 <= en_len <= 420:
            tier, cat, dscore = assign_difficulty_tier(rec)
            if tier == "hard":
                enriched = dict(rec)
                enriched["difficulty_tier"] = "hard"
                enriched["category"] = cat
                enriched["difficulty_score"] = dscore
                enriched["difficulty"] = "hard"
                by_cat[cat].append(enriched)
    for cat in by_cat:
        by_cat[cat].sort(key=lambda r: (r["difficulty_score"], len(r["translations"]["en"])), reverse=True)
    return by_cat


def _sample_record_by_tier(
    by_ds: dict[str, list[dict[str, Any]]],
    ds_cycle: list[str],
    idx: int,
    desired_tier: str,
    used_uids: set[str],
    rng: random.Random,
) -> dict[str, Any]:
    ds_name = ds_cycle[idx % len(ds_cycle)]
    pool = by_ds[ds_name]
    tiered = [r for r in pool if r["difficulty_tier"] == desired_tier]
    candidates = tiered if tiered else pool
    for _ in range(len(candidates)):
        rec = rng.choice(candidates)
        if rec["uid"] not in used_uids:
            used_uids.add(rec["uid"])
            return rec
    return rng.choice(candidates)


def _sample_record(
    by_ds: dict[str, list[dict[str, Any]]],
    ds_cycle: list[str],
    idx: int,
    used_uids: set[str],
    rng: random.Random,
) -> dict[str, Any]:
    ds_name = ds_cycle[idx % len(ds_cycle)]
    pool = by_ds[ds_name]
    for _ in range(len(pool)):
        rec = rng.choice(pool)
        if rec["uid"] not in used_uids:
            used_uids.add(rec["uid"])
            return rec
    rec = rng.choice(pool)
    return rec


def generate_manifests(
    records: list[dict[str, Any]],
    manifest_dir: Path = DEFAULT_MANIFEST_DIR,
    seed: int = 20261203,
) -> dict[str, dict[str, int]]:
    """Create deterministic smoke, fast, and full manifests with all 3 tracks (low/medium/hard)."""
    manifest_dir.mkdir(parents=True, exist_ok=True)
    by_ds = _eligible_pool(records)
    ds_names = [ds for ds in ("flores", "ntrex", "wmt24pp") if by_ds.get(ds)]
    if not ds_names:
        raise ValueError("No eligible parallel records found in unified corpus.")

    hard_pools = _eligible_hard_pools(records)
    hard_cats = [c for c in ("slang_colloquial", "technical_jargon", "complex_literary") if hard_pools.get(c)]

    # Each tier includes Track 1 (low/medium), Track 2 (low/medium multi-target), Track 3 (hard_challenge).
    tier_configs = {
        "smoke": {"t1_total": 6, "t2_total": 6, "t3_total": 6},
        "fast": {"t1_total": 84, "t2_total": 56, "t3_total": 28},
        "full": {"t1_total": 728, "t2_total": 140, "t3_total": 42},
    }

    summary: dict[str, dict[str, int]] = {}
    for tier, cfg in tier_configs.items():
        rng = random.Random(f"{seed}:{tier}")
        used_uids: set[str] = set()
        items: list[dict[str, Any]] = []

        # Track 1: auto-detect -> 1 target language (low / medium difficulty)
        for idx in range(cfg["t1_total"]):
            src_idx = idx % len(ALL_ISOS)
            src_iso = ALL_ISOS[src_idx]
            other_isos = [iso for iso in ALL_ISOS if iso != src_iso]
            cycle = idx // len(ALL_ISOS)
            tgt_iso = other_isos[(src_idx + cycle) % len(other_isos)]
            desired_tier = "low" if idx % 2 == 0 else "medium"
            rec = _sample_record_by_tier(by_ds, ds_names, idx, desired_tier, used_uids, rng)
            items.append(
                {
                    "item_id": f"{tier}_t1_{src_iso}_{tgt_iso}_{idx}",
                    "track": "detect_single",
                    "source_uid": rec["uid"],
                    "dataset": rec["dataset"],
                    "domain": rec["domain"],
                    "difficulty_tier": rec["difficulty_tier"],
                    "difficulty": rec["difficulty_tier"],
                    "category": rec["category"],
                    "source_iso": src_iso,
                    "target_isos": [tgt_iso],
                    "source_text": rec["translations"][src_iso],
                    "references": {tgt_iso: rec["translations"][tgt_iso]},
                }
            )

        # Track 2: auto-detect -> 3 diverse target languages in a single JSON prompt (low / medium)
        for idx in range(cfg["t2_total"]):
            # Continue rotating source languages so smoke covers all 14 languages across tracks
            src_idx = (cfg["t1_total"] + idx) % len(ALL_ISOS)
            src_iso = ALL_ISOS[src_idx]
            include_en = src_iso != "en" and (idx % 4 == 0)
            targets = _pick_diverse_triplet(src_iso, rng, include_en=include_en)
            desired_tier = "low" if idx % 2 == 0 else "medium"
            rec = _sample_record_by_tier(by_ds, ds_names, idx + 1, desired_tier, used_uids, rng)
            items.append(
                {
                    "item_id": f"{tier}_t2_{src_iso}_{idx}",
                    "track": "detect_multi",
                    "source_uid": rec["uid"],
                    "dataset": rec["dataset"],
                    "domain": rec["domain"],
                    "difficulty_tier": rec["difficulty_tier"],
                    "difficulty": rec["difficulty_tier"],
                    "category": rec["category"],
                    "source_iso": src_iso,
                    "target_isos": targets,
                    "source_text": rec["translations"][src_iso],
                    "references": {t: rec["translations"][t] for t in targets},
                }
            )

        # Track 3: hard_challenge (slang_colloquial, technical_jargon, complex_literary)
        if hard_cats:
            for idx in range(cfg["t3_total"]):
                src_idx = (cfg["t1_total"] + cfg["t2_total"] + idx) % len(ALL_ISOS)
                src_iso = ALL_ISOS[src_idx]
                other_isos = [iso for iso in ALL_ISOS if iso != src_iso]
                tgt_iso = other_isos[(src_idx + idx + 2) % len(other_isos)]
                cat = hard_cats[idx % len(hard_cats)]
                pool = hard_pools[cat][:60]
                rec = None
                for cand in pool:
                    if cand["uid"] not in used_uids:
                        used_uids.add(cand["uid"])
                        rec = cand
                        break
                if rec is None:
                    rec = rng.choice(pool)
                items.append(
                    {
                        "item_id": f"{tier}_t3_{src_iso}_{tgt_iso}_{idx}",
                        "track": "hard_challenge",
                        "source_uid": rec["uid"],
                        "dataset": rec["dataset"],
                        "domain": rec["domain"],
                        "difficulty_tier": "hard",
                        "difficulty": "hard",
                        "category": rec["category"],
                        "source_iso": src_iso,
                        "target_isos": [tgt_iso],
                        "source_text": rec["translations"][src_iso],
                        "references": {tgt_iso: rec["translations"][tgt_iso]},
                    }
                )

        out_path = manifest_dir / f"{tier}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        summary[tier] = {
            "total_prompts": len(items),
            "track1_prompts": sum(1 for it in items if it["track"] == "detect_single"),
            "track2_prompts": sum(1 for it in items if it["track"] == "detect_multi"),
            "track3_prompts": sum(1 for it in items if it["track"] == "hard_challenge"),
            "total_target_evals": sum(len(it["target_isos"]) for it in items),
        }

    return summary
