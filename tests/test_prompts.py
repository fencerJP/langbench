"""Unit tests for prompt adapters and Track 1 / Track 2 response parsers."""

from langbench.prompts import (
    build_track1_messages,
    build_track2_messages,
    detect_adapter_name,
    parse_track1_response,
    parse_track2_response,
)


def test_detect_adapter_name() -> None:
    assert detect_adapter_name("Qwen3.8-27B-Cold-Fusion-Q8_0.gguf") == "qwen_nothink"
    assert detect_adapter_name("plamo-3-translate-8b-Q4_K_M.gguf") == "plamo3"
    assert detect_adapter_name("translategemma-27b-it-Q4_K_S.gguf") == "translategemma"
    assert detect_adapter_name("Hy-MT3-7B-Q4_K_M.gguf") == "default"


def test_plamo3_track1_prompt_omits_source_lang() -> None:
    msgs = build_track1_messages("こんにちは", "zh", adapter="plamo3")
    assert msgs[0]["role"] == "system"
    assert "target_lang=zh-hans" in msgs[0]["content"]
    assert "source_lang" not in msgs[0]["content"]
    assert msgs[1]["content"] == "こんにちは"


def test_track2_prompt_has_no_source_language_hint() -> None:
    msgs = build_track2_messages("Bonjour tout le monde", ["ja", "es", "ru"], adapter="default")
    joined = " ".join(m["content"] for m in msgs)
    assert "French" not in joined
    assert "ja" in joined and "es" in joined and "ru" in joined


def test_parse_track1_strips_think_and_fences() -> None:
    raw = "<think>internal reasoning</think>\n```\nHola mundo\n```"
    assert parse_track1_response(raw) == "Hola mundo"


def test_parse_track2_extracts_json_and_normalizes_codes() -> None:
    raw = (
        "<think>detecting...</think>\n```json\n"
        '{"detected_language": "French", "translations": {"ja": "こんにちは", "es": "Hola", "zh-CN": "你好"}}'
        "\n```"
    )
    parsed = parse_track2_response(raw, ["ja", "es", "zh"])
    assert parsed.json_valid is True
    assert parsed.detected_language == "fr"
    assert parsed.translations == {"ja": "こんにちは", "es": "Hola", "zh": "你好"}


def test_parse_track2_invalid_json() -> None:
    parsed = parse_track2_response("Here is the translation: Hola", ["es", "ja", "ru"])
    assert parsed.json_valid is False
    assert parsed.translations == {}


def test_parse_track2_rejects_echoed_schema_placeholders() -> None:
    raw = (
        "Traduisez ceci:\n"
        '{"detected_language": "<code ISO>", "translations": {"fr": "...", "vi": "...", "ja": "..."}}'
    )
    parsed = parse_track2_response(raw, ["fr", "vi", "ja"])
    assert parsed.json_valid is False
    assert parsed.translations == {}
