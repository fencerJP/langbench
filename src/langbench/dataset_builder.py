"""Build unified 14-way parallel corpus and stratified evaluation manifests."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from langbench.download import DEFAULT_DATABANK_DIR
from langbench.hard_suite import score_difficulty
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
    """Group reasonably sized parallel records (25..420 chars in EN) by dataset with difficulty tags."""
    by_ds: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        en_len = len(rec["translations"]["en"])
        if 25 <= en_len <= 420:
            cat, dscore = score_difficulty(rec)
            enriched = dict(rec)
            enriched["category"] = cat
            enriched["difficulty_score"] = dscore
            enriched["difficulty"] = "hard" if cat != "standard" else "standard"
            by_ds[rec["dataset"]].append(enriched)
    return by_ds


def _eligible_hard_pools(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Collect highest-scoring hard records grouped by category."""
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        en_len = len(rec["translations"]["en"])
        if 30 <= en_len <= 420:
            cat, dscore = score_difficulty(rec)
            if cat != "standard":
                enriched = dict(rec)
                enriched["category"] = cat
                enriched["difficulty_score"] = dscore
                enriched["difficulty"] = "hard"
                by_cat[cat].append(enriched)
    for cat in by_cat:
        by_cat[cat].sort(key=lambda r: (r["difficulty_score"], len(r["translations"]["en"])), reverse=True)
    return by_cat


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
    """Create deterministic smoke, fast, and full evaluation manifests."""
    manifest_dir.mkdir(parents=True, exist_ok=True)
    by_ds = _eligible_pool(records)
    ds_names = [ds for ds in ("flores", "ntrex", "wmt24pp") if by_ds.get(ds)]
    if not ds_names:
        raise ValueError("No eligible parallel records found in unified corpus.")

    tier_configs = {
        "smoke": {"t1_per_src": 1, "t2_per_src": 1},
        "fast": {"t1_per_src": 6, "t2_per_src": 4},
        "full": {"t1_per_src": 52, "t2_per_src": 10},  # 52 = 4 * 13 directed pairs per src
    }

    summary: dict[str, dict[str, int]] = {}
    for tier, cfg in tier_configs.items():
        rng = random.Random(f"{seed}:{tier}")
        used_uids: set[str] = set()
        items: list[dict[str, Any]] = []

        # Track 1: auto-detect -> 1 target language (never English-pivoted)
        # Rotate target offsets so every language appears evenly as source and target.
        t1_per_src = cfg["t1_per_src"]
        for src_idx, src_iso in enumerate(ALL_ISOS):
            other_isos = [iso for iso in ALL_ISOS if iso != src_iso]
            # For smoke/fast, rotate with offset so all 14 languages appear as targets
            rotated = other_isos[src_idx % len(other_isos) :] + other_isos[: src_idx % len(other_isos)]
            for k in range(t1_per_src):
                tgt_iso = rotated[k % len(rotated)]
                rec = _sample_record(by_ds, ds_names, src_idx + k, used_uids, rng)
                items.append(
                    {
                        "item_id": f"{tier}_t1_{src_iso}_{tgt_iso}_{k}",
                        "track": "detect_single",
                        "source_uid": rec["uid"],
                        "dataset": rec["dataset"],
                        "domain": rec["domain"],
                        "difficulty": rec.get("difficulty", "standard"),
                        "category": rec.get("category", "standard"),
                        "source_iso": src_iso,
                        "target_isos": [tgt_iso],
                        "source_text": rec["translations"][src_iso],
                        "references": {tgt_iso: rec["translations"][tgt_iso]},
                    }
                )

        # Track 2: auto-detect -> 3 diverse target languages in a single prompt
        t2_per_src = cfg["t2_per_src"]
        for src_idx, src_iso in enumerate(ALL_ISOS):
            for k in range(t2_per_src):
                # Include English as one of the 3 targets only ~25% of the time when src != en
                include_en = src_iso != "en" and ((src_idx + k) % 4 == 0)
                targets = _pick_diverse_triplet(src_iso, rng, include_en=include_en)
                rec = _sample_record(by_ds, ds_names, src_idx + k + 1, used_uids, rng)
                items.append(
                    {
                        "item_id": f"{tier}_t2_{src_iso}_{k}",
                        "track": "detect_multi",
                        "source_uid": rec["uid"],
                        "dataset": rec["dataset"],
                        "domain": rec["domain"],
                        "difficulty": rec.get("difficulty", "standard"),
                        "category": rec.get("category", "standard"),
                        "source_iso": src_iso,
                        "target_isos": targets,
                        "source_text": rec["translations"][src_iso],
                        "references": {t: rec["translations"][t] for t in targets},
                    }
                )

        out_path = manifest_dir / f"{tier}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        t1_count = sum(1 for it in items if it["track"] == "detect_single")
        t2_count = sum(1 for it in items if it["track"] == "detect_multi")
        summary[tier] = {
            "total_prompts": len(items),
            "track1_prompts": t1_count,
            "track2_prompts": t2_count,
            "total_target_evals": sum(len(it["target_isos"]) for it in items),
        }

    # Generate high-level 'hard' benchmark tier (slang, technical jargon, complex literary)
    hard_pools = _eligible_hard_pools(records)
    hard_cats = [c for c in ("slang_colloquial", "technical_jargon", "complex_literary") if hard_pools.get(c)]
    if hard_cats:
        rng = random.Random(f"{seed}:hard")
        used_hard_uids: set[str] = set()
        hard_items: list[dict[str, Any]] = []

        def _pick_hard(cat_idx: int) -> dict[str, Any]:
            cat = hard_cats[cat_idx % len(hard_cats)]
            pool = hard_pools[cat][:60]  # top 60 hardest per category
            for candidate in pool:
                if candidate["uid"] not in used_hard_uids:
                    used_hard_uids.add(candidate["uid"])
                    return candidate
            return rng.choice(pool)

        for src_idx, src_iso in enumerate(ALL_ISOS):
            other_isos = [iso for iso in ALL_ISOS if iso != src_iso]
            tgt_iso = other_isos[src_idx % len(other_isos)]
            rec = _pick_hard(src_idx)
            hard_items.append(
                {
                    "item_id": f"hard_t1_{src_iso}_{tgt_iso}_0",
                    "track": "detect_single",
                    "source_uid": rec["uid"],
                    "dataset": rec["dataset"],
                    "domain": rec["domain"],
                    "difficulty": "hard",
                    "category": rec["category"],
                    "source_iso": src_iso,
                    "target_isos": [tgt_iso],
                    "source_text": rec["translations"][src_iso],
                    "references": {tgt_iso: rec["translations"][tgt_iso]},
                }
            )

        for src_idx, src_iso in enumerate(ALL_ISOS):
            include_en = src_iso != "en" and (src_idx % 4 == 0)
            targets = _pick_diverse_triplet(src_iso, rng, include_en=include_en)
            rec = _pick_hard(src_idx + 1)
            hard_items.append(
                {
                    "item_id": f"hard_t2_{src_iso}_0",
                    "track": "detect_multi",
                    "source_uid": rec["uid"],
                    "dataset": rec["dataset"],
                    "domain": rec["domain"],
                    "difficulty": "hard",
                    "category": rec["category"],
                    "source_iso": src_iso,
                    "target_isos": targets,
                    "source_text": rec["translations"][src_iso],
                    "references": {t: rec["translations"][t] for t in targets},
                }
            )

        hard_path = manifest_dir / "hard.jsonl"
        with hard_path.open("w", encoding="utf-8") as f:
            for item in hard_items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        summary["hard"] = {
            "total_prompts": len(hard_items),
            "track1_prompts": 14,
            "track2_prompts": 14,
            "total_target_evals": sum(len(it["target_isos"]) for it in hard_items),
        }

    return summary
