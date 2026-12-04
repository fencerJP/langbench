"""Unit tests for prompt adapters and Track 1 / Track 2 response parsers."""

from langbench.prompts import (
    PROMPT_TEMPLATES,
    build_confucius_simul_messages,
    build_track1_messages,
    build_track2_messages,
    clean_simul_chunk,
    detect_adapter_name,
    parse_track1_response,
    parse_track2_response,
    resolve_template_name,
    split_streaming_chunks,
)


def test_detect_adapter_name() -> None:
    assert detect_adapter_name("Qwen3.8-27B-Cold-Fusion-Q8_0.gguf") == "standard_nothink"
    assert detect_adapter_name("Index-Translate-9B.IQ4_XS.gguf") == "standard_nothink"
    assert detect_adapter_name("MiniTranslator-2B-Q4_K_M.gguf") == "direct_user_nothink"
    assert detect_adapter_name("Confucius4-T3PO-Q5_K_M.gguf") == "simul_streaming"
    assert detect_adapter_name("plamo-3-translate-8b-Q4_K_M.gguf") == "pfml_header"
    assert detect_adapter_name("translategemma-27b-it-Q4_K_S.gguf") == "gemma_raw"
    assert detect_adapter_name("Hy-MT3-7B-Q4_K_M.gguf") == "standard_chat"

    assert resolve_template_name("default") == "standard_chat"
    assert resolve_template_name("qwen_nothink") == "standard_nothink"
    assert resolve_template_name("minitranslator") == "direct_user_nothink"
    assert len(PROMPT_TEMPLATES) == 6


def test_minitranslator_and_no_system_prompt() -> None:
    msgs = build_track1_messages("こんにちは", "es", adapter="direct_user_nothink")
    assert len(msgs) == 1
    assert msgs[0]["role"] == "user"
    assert "Translate the following text into Spanish." in msgs[0]["content"]

    flat = build_track1_messages("Hola", "fr", adapter="standard_chat", no_system_prompt=True)
    assert len(flat) == 1
    assert flat[0]["role"] == "user"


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


def test_confucius_streaming_helpers() -> None:
    chunks_en = split_streaming_chunks("One two three four five six", num_chunks=3)
    assert len(chunks_en) == 3
    assert "".join(chunks_en) == "One two three four five six"

    chunks_ja = split_streaming_chunks("東京駅は日本で最も忙しい駅の一つです。", num_chunks=3)
    assert len(chunks_ja) == 3
    assert "".join(chunks_ja) == "東京駅は日本で最も忙しい駅の一つです。"

    assert clean_simul_chunk("<WAIT>") == ""
    assert clean_simul_chunk("[WAIT] Hola mundo") == "Hola mundo"

    msgs = build_confucius_simul_messages("es", [("東京", "Tokio")], "駅です。", is_final=True)
    assert "<STREAMING_HISTORY>\n東京|Tokio" in msgs[1]["content"]
    assert "<CURRENT_INPUT>\n駅です。" in msgs[1]["content"]
