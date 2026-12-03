"""Unit tests for metrics and multi-model MBR consensus merging."""

from pathlib import Path
import json

from langbench.consensus import fill_dataset_gaps, select_mbr_medoid
from langbench.metrics import (
    check_source_lid,
    check_target_compliance,
    sentence_bleu,
    sentence_chrf_pp,
)


def test_chrf_and_bleu_cross_script() -> None:
    ja_score = sentence_chrf_pp("東京は日本の首都です。", "東京は日本の首都です。")
    assert ja_score > 99.0
    zh_bleu = sentence_bleu("北京是中国的首都。", "北京是中国的首都。", "zh")
    assert zh_bleu > 99.0


def test_target_compliance_and_english_leak_detection() -> None:
    ok = check_target_compliance(
        "東京は日本の首都であり、非常に大きな都市です。",
        target_iso="ja",
        source_text="Токио — столица Японии и очень большой город.",
        source_iso="ru",
    )
    assert ok["compliant"] is True
    assert ok["english_leak"] is False

    leaked = check_target_compliance(
        "Tokyo is the capital of Japan and a very large city.",
        target_iso="ja",
        source_text="Токио — столица Японии и очень большой город.",
        source_iso="ru",
    )
    assert leaked["compliant"] is False
    assert leaked["english_leak"] is True

    copied = check_target_compliance(
        "Токио — столица Японии.",
        target_iso="ja",
        source_text="Токио — столица Японии.",
        source_iso="ru",
    )
    assert copied["compliant"] is False
    assert copied["source_copy"] is True


def test_source_lid() -> None:
    assert check_source_lid("Russian", "ru") is True
    assert check_source_lid("zh-Hans", "zh") is True
    assert check_source_lid("en", "ja") is False


def test_mbr_consensus_selects_agreeing_candidate(tmp_path: Path) -> None:
    # Two strong models agree closely; one outlier diverges.
    res = select_mbr_medoid(
        {
            "m1": "El rápido zorro marrón salta sobre el perro perezoso.",
            "m2": "El veloz zorro marrón salta sobre el perro perezoso.",
            "m3": "Completely unrelated English output.",
        }
    )
    assert res["selected_model"] in {"m1", "m2"}
    assert res["mean_agreement_chrf"] > 40.0

    inp = tmp_path / "in.jsonl"
    out = tmp_path / "out.jsonl"
    inp.write_text(
        json.dumps({"uid": "1", "translations": {"ja": "東京は日本の首都です。", "es": ""}}) + "\n",
        encoding="utf-8",
    )
    translators = {
        "m1": lambda t, s, tgt: "Tokio es la capital de Japón.",
        "m2": lambda t, s, tgt: "Tokio es la capital del Japón.",
        "m3": lambda t, s, tgt: "Banana helicopter.",
    }
    stats = fill_dataset_gaps(inp, out, target_isos=["ja", "es"], model_translators=translators)
    assert stats == {"records": 1, "gaps_filled": 1}
    filled = json.loads(out.read_text(encoding="utf-8").strip())
    assert "Tokio es la capital" in filled["translations"]["es"]
    assert filled["consensus_provenance"]["es"]["anchor_iso"] == "ja"
