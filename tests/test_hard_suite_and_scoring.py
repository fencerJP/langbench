"""Unit tests for 3-track scoring, low/medium/hard tiers, parity check, and judge attribution."""

import json
from pathlib import Path

from langbench.dataset_builder import generate_manifests
from langbench.hard_suite import CURATED_STRESS_SEEDS, assign_difficulty_tier, score_difficulty
from langbench.languages import ALL_ISOS
from langbench.report import (
    check_prompt_parity,
    compute_composite_scores,
    generate_markdown_report,
    summarize_model,
)


def test_score_and_tier_assignment() -> None:
    slang_rec = {
        "domain": "social",
        "translations": {"en": "Dude, ain't no way y'all are gonna chill after that sketchy vibe!"},
    }
    tier, cat, sc = assign_difficulty_tier(slang_rec)
    assert tier == "hard"
    assert cat == "slang_colloquial"
    assert sc >= 3.5

    med_rec = {
        "domain": "news",
        "translations": {
            "en": "Officials met in Geneva on Tuesday morning to discuss regional trade agreements and customs modernization across several border checkpoints."
        },
    }
    tier, cat, _ = assign_difficulty_tier(med_rec)
    assert tier == "medium"
    assert cat == "standard"

    low_rec = {
        "domain": "wikinews",
        "translations": {"en": "The train arrived five minutes early at the central station."},
    }
    tier, cat, _ = assign_difficulty_tier(low_rec)
    assert tier == "low"
    assert cat == "standard"

    shout_rec = {
        "domain": "literary",
        "translations": {"en": "YES, VERY MUCH SO, THERE MAY BE MORE!"},
    }
    cat, _ = score_difficulty(shout_rec)
    assert cat != "technical_jargon"
    assert len(CURATED_STRESS_SEEDS) == 6


def test_generate_manifests_includes_track3_and_tiers(tmp_path: Path) -> None:
    records = []
    for i in range(30):
        mode = i % 3
        if mode == 0:
            dom = "wikinews"
            en = f"Short simple sentence number {i} here."
        elif mode == 1:
            dom = "news"
            en = (
                f"Regional delegates met on Wednesday morning to review item {i} concerning "
                f"cross-border infrastructure maintenance and funding allocations."
            )
        else:
            dom = "social"
            en = f"Bro, ain't no way this sketchy API works on attempt {i}!"
        records.append(
            {
                "uid": f"wmt24pp:doc:{i}",
                "dataset": "wmt24pp",
                "domain": dom,
                "topic": "test",
                "translations": {iso: en if iso == "en" else f"Sentence {i} in {iso}" for iso in ALL_ISOS},
            }
        )
    summary = generate_manifests(records, manifest_dir=tmp_path, seed=123)
    assert summary["smoke"]["track1_prompts"] == 6
    assert summary["smoke"]["track2_prompts"] == 6
    assert summary["smoke"]["track3_prompts"] == 6
    assert summary["smoke"]["total_prompts"] == 18

    smoke_rows = [json.loads(l) for l in (tmp_path / "smoke.jsonl").read_text().splitlines()]
    tiers = {r["difficulty_tier"] for r in smoke_rows}
    tracks = {r["track"] for r in smoke_rows}
    assert tracks == {"detect_single", "detect_multi", "hard_challenge"}
    assert "hard" in tiers


def test_three_track_composite_score_and_parity() -> None:
    t1 = {"corpus_chrf_pp": 50.0, "target_compliance_pct": 100.0, "english_leak_pct": 0.0, "mean_judge_overall": 80.0}
    t2 = {"corpus_chrf_pp": 40.0, "target_compliance_pct": 100.0, "source_lid_pct": 100.0, "english_leak_pct": 0.0, "mean_judge_overall": 90.0}
    t3 = {"n_targets": 6, "corpus_chrf_pp": 60.0, "target_compliance_pct": 100.0, "english_leak_pct": 0.0, "mean_judge_overall": 85.0}
    hyb = compute_composite_scores(t1, t2, t3)
    assert hyb["scoring_mode"] == "hybrid_judge_lexical"
    assert hyb["track1_score"] == 71.5
    assert hyb["track2_score"] == 77.0
    assert hyb["track3_score"] == 77.75
    assert hyb["final_overall_score"] == round(0.35 * 71.5 + 0.35 * 77.0 + 0.30 * 77.75, 2)

    fake_records = [
        {
            "model": "ModelA",
            "adapter": "default",
            "judge_model": "google/gemini-2.5-flash (OpenRouter)",
            "item_id": "smoke_t1_1",
            "track": "detect_single",
            "dataset": "flores",
            "domain": "wikinews",
            "difficulty_tier": "low",
            "category": "standard",
            "source_iso": "ja",
            "target_isos": ["es"],
            "source_text": "テスト",
            "raw_response": "Prueba",
            "latency_s": 1.0,
            "json_valid": True,
            "detected_source_iso": None,
            "source_lid_correct": None,
            "per_target": {
                "es": {
                    "hypothesis": "Prueba",
                    "reference": "Prueba",
                    "chrf_pp": 100.0,
                    "bleu": 100.0,
                    "compliant": True,
                    "english_leak": False,
                    "judge": {"judge_model": "google/gemini-2.5-flash (OpenRouter)", "judge_valid": True, "overall": 95.0},
                }
            },
        },
        {
            "model": "ModelA",
            "adapter": "default",
            "judge_model": "google/gemini-2.5-flash (OpenRouter)",
            "item_id": "smoke_t2_2",
            "track": "detect_multi",
            "dataset": "ntrex",
            "domain": "news",
            "difficulty_tier": "medium",
            "category": "standard",
            "source_iso": "ja",
            "target_isos": ["es"],
            "source_text": "テスト",
            "raw_response": "{}",
            "latency_s": 1.0,
            "json_valid": True,
            "detected_source_iso": "ja",
            "source_lid_correct": True,
            "per_target": {
                "es": {
                    "hypothesis": "Prueba",
                    "reference": "Prueba",
                    "chrf_pp": 100.0,
                    "bleu": 100.0,
                    "compliant": True,
                    "english_leak": False,
                    "judge": {"judge_model": "google/gemini-2.5-flash (OpenRouter)", "judge_valid": True, "overall": 90.0},
                }
            },
        },
        {
            "model": "ModelA",
            "adapter": "default",
            "judge_model": "google/gemini-2.5-flash (OpenRouter)",
            "item_id": "smoke_t3_3",
            "track": "hard_challenge",
            "dataset": "wmt24pp",
            "domain": "social",
            "difficulty_tier": "hard",
            "category": "slang_colloquial",
            "source_iso": "ja",
            "target_isos": ["es"],
            "source_text": "マジ草",
            "raw_response": "Prueba",
            "latency_s": 1.0,
            "json_valid": True,
            "detected_source_iso": None,
            "source_lid_correct": None,
            "per_target": {
                "es": {
                    "hypothesis": "Prueba",
                    "reference": "Prueba",
                    "chrf_pp": 100.0,
                    "bleu": 100.0,
                    "compliant": True,
                    "english_leak": False,
                    "judge": {"judge_model": "google/gemini-2.5-flash (OpenRouter)", "judge_valid": True, "overall": 85.0},
                }
            },
        },
    ]
    s = summarize_model(fake_records)
    assert "track3_score" in s
    assert set(s["by_difficulty_tier"].keys()) == {"low", "medium", "hard"}
    ok, msg = check_prompt_parity([s, s])
    assert ok is True
    assert "100% Prompt Parity" in msg
    md = generate_markdown_report([s])
    assert "google/gemini-2.5-flash (OpenRouter)" in md
    assert "T1 (Single)" in md
    assert "T2 (Multi)" in md
    assert "T3 (Hard)" in md
    assert "Metrics Glossary" in md
    assert "Granular Difficulty Tier Breakdown" in md
