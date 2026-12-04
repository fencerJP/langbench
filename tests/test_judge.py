"""Unit tests for the anchored MQM LLM-judge semantic accuracy scorer."""

import json
from pathlib import Path
from types import SimpleNamespace

from langbench.judge import build_judge_messages, judge_predictions_file, parse_judge_response


def test_build_and_parse_judge() -> None:
    msgs = build_judge_messages(
        source_text="東京は日本の首都です。",
        source_iso="ja",
        target_iso="es",
        reference="Tokio es la capital de Japón.",
        hypothesis="Tokio es la capital de Japón.",
    )
    assert len(msgs) == 2
    assert "100 = exact" in msgs[0]["content"]
    assert "Japanese" in msgs[1]["content"]
    assert "Spanish" in msgs[1]["content"]

    parsed = parse_judge_response(
        '<think>checking</think>```json\n{"adequacy": 96, "fluency": 94, "overall": 95}\n```'
    )
    assert parsed["judge_valid"] is True
    assert parsed["adequacy"] == 96.0
    assert parsed["fluency"] == 94.0
    assert parsed["overall"] == 95.0


def test_parse_judge_computes_weighted_overall_when_omitted() -> None:
    parsed = parse_judge_response('{"adequacy": 80, "fluency": 90}')
    assert parsed["judge_valid"] is True
    assert parsed["overall"] == 84.0


def test_parse_judge_invalid() -> None:
    parsed = parse_judge_response("Unable to score.")
    assert parsed["judge_valid"] is False
    assert parsed["overall"] is None


def test_concurrent_resumable_judge_predictions(tmp_path: Path) -> None:
    p = tmp_path / "pred.jsonl"
    rec = {
        "model": "M",
        "item_id": "i1",
        "track": "detect_multi",
        "source_iso": "ja",
        "source_text": "テスト",
        "per_target": {
            "es": {"hypothesis": "Prueba", "reference": "Prueba"},
            "fr": {"hypothesis": "Test", "reference": "Test"},
            "ru": {"hypothesis": "", "reference": "Тест"},
        },
    }
    p.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    calls: list[int] = []

    class FakeClient:
        model_path = None
        remote_model = "google/gemini-4-hydrogen"

        def chat(self, msgs, max_tokens=64, temperature=0.0):
            calls.append(1)
            return SimpleNamespace(text='{"adequacy": 92, "fluency": 90, "overall": 91}')

    stats1 = judge_predictions_file(
        p,
        client=FakeClient(),  # type: ignore[arg-type]
        judge_model_name="google/gemini-4-hydrogen (OpenRouter)",
        concurrency=4,
    )
    assert stats1["targets_scored"] == 2
    assert stats1["targets_skipped_cached"] == 0
    # es=91, fr=91, ru=0 (empty) -> mean = 182 / 3 = 60.67
    assert stats1["mean_judge_overall"] == 60.67
    assert len(calls) == 2

    # Second run skips cached targets for the same judge model
    stats2 = judge_predictions_file(
        p,
        client=FakeClient(),  # type: ignore[arg-type]
        judge_model_name="google/gemini-4-hydrogen (OpenRouter)",
        concurrency=4,
    )
    assert stats2["targets_scored"] == 0
    assert stats2["targets_skipped_cached"] == 3
    assert len(calls) == 2
