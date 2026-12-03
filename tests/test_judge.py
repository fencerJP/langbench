"""Unit tests for the optional MQM LLM-judge semantic accuracy scorer."""

from langbench.judge import build_judge_messages, parse_judge_response


def test_build_and_parse_judge() -> None:
    msgs = build_judge_messages(
        source_text="東京は日本の首都です。",
        source_iso="ja",
        target_iso="es",
        reference="Tokio es la capital de Japón.",
        hypothesis="Tokio es la capital de Japón.",
    )
    assert len(msgs) == 2
    assert "Japanese" in msgs[1]["content"]
    assert "Spanish" in msgs[1]["content"]

    parsed = parse_judge_response(
        '<think>checking</think>```json\n{"adequacy": 96, "fluency": 94, "overall": 95, "notes": "Accurate"}\n```'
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
