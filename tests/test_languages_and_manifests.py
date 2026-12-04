"""Unit tests for language registry and dataset builder."""

from pathlib import Path
import json

from langbench.dataset_builder import generate_manifests
from langbench.languages import ALL_ISOS, LANGUAGES, normalize_lang_code


def test_language_registry_completeness() -> None:
    assert len(LANGUAGES) >= 12
    assert len(ALL_ISOS) == 14
    for required in ("es", "en", "zh", "ko", "ru", "ja"):
        assert required in ALL_ISOS


def test_normalize_lang_code() -> None:
    assert normalize_lang_code("en") == "en"
    assert normalize_lang_code("zh-CN") == "zh"
    assert normalize_lang_code("zho_Hans") == "zh"
    assert normalize_lang_code("Japanese") == "ja"
    assert normalize_lang_code("한국어") == "ko"
    assert normalize_lang_code("unknown-xyz") is None


def test_generate_manifests_non_english_pivot(tmp_path: Path) -> None:
    fake_records = []
    for ds in ("flores", "ntrex", "wmt24pp"):
        for idx in range(30):
            fake_records.append(
                {
                    "uid": f"{ds}:{idx}",
                    "dataset": ds,
                    "domain": "news",
                    "topic": "test",
                    "translations": {
                        iso: f"Sample sentence number {idx} in {iso} from {ds}."
                        for iso in ALL_ISOS
                    },
                }
            )
    summary = generate_manifests(fake_records, manifest_dir=tmp_path, seed=42)
    assert summary["smoke"]["track1_prompts"] == 6
    assert summary["smoke"]["track2_prompts"] == 6
    assert summary["smoke"]["track3_prompts"] == 0 or summary["smoke"]["total_prompts"] >= 12
    smoke_rows = [json.loads(l) for l in (tmp_path / "smoke.jsonl").read_text().splitlines()]
    for row in smoke_rows:
        assert row["source_iso"] not in row["target_isos"]
        assert set(row["target_isos"]) == set(row["references"].keys())
        assert row["difficulty_tier"] in {"low", "medium", "hard"}
