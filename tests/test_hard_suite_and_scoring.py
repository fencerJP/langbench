"""Unit tests for hard suite classification, Final Overall Score, and judge attribution."""

import json
from pathlib import Path

from langbench.dataset_builder import generate_manifests
from langbench.hard_suite import CURATED_STRESS_SEEDS, score_difficulty
from langbench.languages import ALL_ISOS
from langbench.report import compute_composite_scores, generate_markdown_report, summarize_model


def test_score_difficulty_categories() -> None:
    slang_rec = {
        "domain": "social",
        "translations": {"en": "Dude, ain't no way y'all are gonna chill after that sketchy vibe!"},
    }
    cat, sc = score_difficulty(slang_rec)
    assert cat == "slang_colloquial"
    assert sc >= 3.5

    tech_rec = {
        "domain": "wikibooks",
        "translations": {"en": "Asynchronous cryptographic API protocols reduce quantum latency over TCP."},
    }
    cat, sc = score_difficulty(tech_rec)
    assert cat == "technical_jargon"
    assert sc >= 3.5

    shout_rec = {
        "domain": "literary",
        "translations": {"en": "YES, VERY MUCH SO, THERE MAY BE MORE!"},
    }
    cat, _ = score_difficulty(shout_rec)
    assert cat != "technical_jargon"
    assert len(CURATED_STRESS_SEEDS) == 6


def test_generate_manifests_includes_hard_tier(tmp_path: Path) -> None:
    records = []
    for i in range(20):
        records.append(
            {
                "uid": f"wmt24pp:doc:{i}",
                "dataset": "wmt24pp",
                "domain": "social" if i % 3 == 0 else "literary",
                "topic": "test",
                "translations": {
                    iso: (
                        "Bro, ain't no way this sketchy API works!"
                        if (iso == "en" and i % 3 == 0)
                        else (
                            "Asynchronous quantum cryptographic protocol latency analysis, whereas semiconductor eigenvalues converge."
                            if (iso == "en" and i % 3 == 1)
                            else f"Complex literary multi-clause statement number {i}; nevertheless, it persists in {iso}."
                        )
                    )
                    for iso in ALL_ISOS
                },
            }
        )
    summary = generate_manifests(records, manifest_dir=tmp_path, seed=123)
    assert "hard" in summary
    assert summary["hard"]["total_prompts"] == 28
    hard_rows = [json.loads(l) for l in (tmp_path / "hard.jsonl").read_text().splitlines()]
    assert all(r["difficulty"] == "hard" for r in hard_rows)


def test_composite_score_and_judge_attribution() -> None:
    t1 = {"corpus_chrf_pp": 50.0, "target_compliance_pct": 100.0, "english_leak_pct": 0.0, "mean_judge_overall": 80.0}
    t2 = {"corpus_chrf_pp": 40.0, "target_compliance_pct": 100.0, "source_lid_pct": 100.0, "english_leak_pct": 0.0, "mean_judge_overall": 90.0}
    hyb = compute_composite_scores(t1, t2)
    assert hyb["scoring_mode"] == "hybrid_judge_lexical"
    assert hyb["track1_score"] == 71.5
    assert hyb["track2_score"] == 77.0
    assert hyb["final_overall_score"] == 74.25

    t1_lex = {"corpus_chrf_pp": 50.0, "target_compliance_pct": 100.0, "english_leak_pct": 10.0}
    t2_lex = {"corpus_chrf_pp": 40.0, "target_compliance_pct": 100.0, "source_lid_pct": 100.0, "english_leak_pct": 10.0}
    lex = compute_composite_scores(t1_lex, t2_lex)
    assert lex["scoring_mode"] == "lexical_only"
    assert lex["final_overall_score"] == 54.0

    # Verify summarize_model and generate_markdown_report carry judge_model & Final Overall Score
    fake_records = [
        {
            "model": "TestModel",
            "adapter": "default",
            "judge_model": "Qwen3.5-4B-IQ4_NL",
            "item_id": "hard_t1_ja_es_0",
            "track": "detect_single",
            "dataset": "wmt24pp",
            "domain": "social",
            "difficulty": "hard",
            "category": "slang_colloquial",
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
                    "judge": {"judge_model": "Qwen3.5-4B-IQ4_NL", "judge_valid": True, "overall": 95.0},
                }
            },
        },
        {
            "model": "TestModel",
            "adapter": "default",
            "judge_model": "Qwen3.5-4B-IQ4_NL",
            "item_id": "hard_t2_ja_0",
            "track": "detect_multi",
            "dataset": "wmt24pp",
            "domain": "social",
            "difficulty": "hard",
            "category": "slang_colloquial",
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
                    "judge": {"judge_model": "Qwen3.5-4B-IQ4_NL", "judge_valid": True, "overall": 95.0},
                }
            },
        },
    ]
    s = summarize_model(fake_records)
    assert s["judge_models"] == ["Qwen3.5-4B-IQ4_NL"]
    assert s["final_overall_score"] > 90.0
    md = generate_markdown_report([s])
    assert "Qwen3.5-4B-IQ4_NL" in md
    assert "Final Overall Score" in md
    assert "slang_colloquial" in md
