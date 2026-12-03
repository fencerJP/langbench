"""Translation quality, language identification, and compliance metrics."""

from __future__ import annotations

import math
import statistics
from typing import Iterable

import sacrebleu
from lingua import Language, LanguageDetectorBuilder

from langbench.languages import LANG_BY_ISO, LanguageSpec, normalize_lang_code

_LINGUA_MAP: dict[str, Language] = {
    "en": Language.ENGLISH,
    "zh": Language.CHINESE,
    "hi": Language.HINDI,
    "es": Language.SPANISH,
    "ar": Language.ARABIC,
    "fr": Language.FRENCH,
    "pt": Language.PORTUGUESE,
    "ru": Language.RUSSIAN,
    "id": Language.INDONESIAN,
    "ja": Language.JAPANESE,
    "sw": Language.SWAHILI,
    "tr": Language.TURKISH,
    "vi": Language.VIETNAMESE,
    "ko": Language.KOREAN,
}

_LINGUA_REVERSE: dict[Language, str] = {v: k for k, v in _LINGUA_MAP.items()}

_DETECTOR = None


def get_detector():
    """Lazily build and cache the 14-language Lingua detector."""
    global _DETECTOR
    if _DETECTOR is None:
        _DETECTOR = (
            LanguageDetectorBuilder.from_languages(*_LINGUA_MAP.values())
            .with_minimum_relative_distance(0.05)
            .build()
        )
    return _DETECTOR


def sentence_chrf_pp(hypothesis: str, reference: str) -> float:
    """Compute sentence-level chrF++ (word_order=2) on a 0..100 scale."""
    hyp = (hypothesis or "").strip()
    ref = (reference or "").strip()
    if not hyp or not ref:
        return 0.0
    return float(sacrebleu.sentence_chrf(hyp, [ref], word_order=2).score)


def corpus_chrf_pp(hypotheses: list[str], references: list[str]) -> float:
    """Compute corpus-level chrF++ (word_order=2) on a 0..100 scale."""
    if not hypotheses or not references:
        return 0.0
    return float(sacrebleu.corpus_chrf(hypotheses, [references], word_order=2).score)


def _bleu_tokenizer_for(iso: str) -> str:
    spec = LANG_BY_ISO.get(iso)
    if spec is None:
        return "13a"
    if spec.sacrebleu_tokenize == "ko-mecab":
        # sacrebleu doesn't ship ko-mecab by default without external mecab
        return "char"
    return spec.sacrebleu_tokenize


def sentence_bleu(hypothesis: str, reference: str, target_iso: str) -> float:
    """Compute sentence-level BLEU with script-appropriate tokenization."""
    hyp = (hypothesis or "").strip()
    ref = (reference or "").strip()
    if not hyp or not ref:
        return 0.0
    tok = _bleu_tokenizer_for(target_iso)
    try:
        return float(sacrebleu.sentence_bleu(hyp, [ref], tokenize=tok).score)
    except Exception:
        return float(sacrebleu.sentence_bleu(hyp, [ref], tokenize="char").score)


def corpus_bleu(hypotheses: list[str], references: list[str], target_iso: str) -> float:
    """Compute corpus-level BLEU with script-appropriate tokenization."""
    if not hypotheses or not references:
        return 0.0
    tok = _bleu_tokenizer_for(target_iso)
    try:
        return float(sacrebleu.corpus_bleu(hypotheses, [references], tokenize=tok).score)
    except Exception:
        return float(sacrebleu.corpus_bleu(hypotheses, [references], tokenize="char").score)


def script_match_ratio(text: str, spec: LanguageSpec) -> float:
    """Fraction of alphabetic/ideographic characters matching the target script."""
    if not text:
        return 0.0
    alpha_chars = [ch for ch in text if ch.isalpha()]
    if not alpha_chars:
        return 0.0
    matched = 0
    for ch in alpha_chars:
        cp = ord(ch)
        if any(lo <= cp <= hi for lo, hi in spec.script_ranges):
            matched += 1
    return matched / len(alpha_chars)


def detect_text_language(text: str) -> str | None:
    """Detect which of the 14 supported languages a text is written in."""
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    det = get_detector()
    detected = det.detect_language_of(cleaned)
    if detected is None:
        return None
    return _LINGUA_REVERSE.get(detected)


def check_target_compliance(
    hypothesis: str,
    target_iso: str,
    source_text: str | None = None,
    source_iso: str | None = None,
) -> dict[str, object]:
    """Check whether output is in target_iso, matches script, and didn't leak English or source."""
    hyp = (hypothesis or "").strip()
    if not hyp:
        return {
            "non_empty": False,
            "detected_output_iso": None,
            "lingua_match": False,
            "script_ratio": 0.0,
            "script_ok": False,
            "english_leak": False,
            "source_copy": False,
            "compliant": False,
        }

    spec = LANG_BY_ISO[target_iso]
    s_ratio = script_match_ratio(hyp, spec)
    # Non-Latin scripts have strict high script thresholds; Latin scripts share Latin range.
    script_ok = s_ratio >= (0.60 if spec.script != "Latin" and spec.script != "Latin+diacritics" else 0.70)

    detected_iso = detect_text_language(hyp)
    # For very short outputs (< 20 chars), Lingua can be uncertain; fall back to script check for unique scripts.
    unique_script = target_iso in {"zh", "ja", "ko", "hi", "ar", "ru"}
    if len(hyp) < 20 and unique_script:
        lingua_match = script_ok
    else:
        lingua_match = detected_iso == target_iso

    english_leak = target_iso != "en" and source_iso != "en" and detected_iso == "en" and len(hyp) >= 20
    source_copy = (
        source_text is not None
        and source_iso != target_iso
        and hyp.lower() == source_text.strip().lower()
    )

    compliant = bool(script_ok and (lingua_match or (unique_script and s_ratio >= 0.75)) and not english_leak and not source_copy)
    return {
        "non_empty": True,
        "detected_output_iso": detected_iso,
        "lingua_match": lingua_match,
        "script_ratio": round(s_ratio, 4),
        "script_ok": script_ok,
        "english_leak": english_leak,
        "source_copy": source_copy,
        "compliant": compliant,
    }


def check_source_lid(predicted_lang: str | None, true_source_iso: str) -> bool:
    """Verify whether a model's reported detected_language matches the ground-truth source ISO."""
    norm = normalize_lang_code(predicted_lang)
    return norm == true_source_iso


def length_ratio(hypothesis: str, reference: str) -> float:
    """Character length ratio hyp / ref."""
    ref_len = len((reference or "").strip())
    hyp_len = len((hypothesis or "").strip())
    if ref_len == 0:
        return 0.0
    return hyp_len / ref_len


def mean_or_zero(values: Iterable[float]) -> float:
    vals = [v for v in values if not math.isnan(v)]
    return float(statistics.fmean(vals)) if vals else 0.0
