"""Language registry for LangBench (14 diverse major world languages)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LanguageSpec:
    """Metadata and dataset codes for a supported language."""

    iso: str
    name: str
    native_name: str
    family: str
    script: str
    bcp47: str
    flores_code: str
    ntrex_dir: str
    ntrex_file_code: str
    wmt24pp_file: str | None  # None for English (WMT24++ source language)
    sacrebleu_tokenize: str
    script_ranges: tuple[tuple[int, int], ...]


# Unicode block ranges used for lightweight script compliance checks.
_LATIN_RANGES = ((0x0041, 0x024F), (0x1E00, 0x1EFF))
_HAN_RANGES = ((0x4E00, 0x9FFF), (0x3400, 0x4DBF))
_DEVANAGARI_RANGES = ((0x0900, 0x097F),)
_ARABIC_RANGES = ((0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF))
_CYRILLIC_RANGES = ((0x0400, 0x04FF), (0x0500, 0x052F))
_JAPANESE_RANGES = ((0x3040, 0x309F), (0x30A0, 0x30FF), (0x4E00, 0x9FFF))
_HANGUL_RANGES = ((0xAC00, 0xD7AF), (0x1100, 0x11FF), (0x3130, 0x318F))


LANGUAGES: tuple[LanguageSpec, ...] = (
    LanguageSpec(
        iso="en",
        name="English",
        native_name="English",
        family="Indo-European (Germanic)",
        script="Latin",
        bcp47="en",
        flores_code="eng_Latn",
        ntrex_dir="eng_Latn",
        ntrex_file_code="eng",
        wmt24pp_file=None,
        sacrebleu_tokenize="13a",
        script_ranges=_LATIN_RANGES,
    ),
    LanguageSpec(
        iso="zh",
        name="Chinese (Simplified)",
        native_name="简体中文",
        family="Sino-Tibetan",
        script="Han (Hans)",
        bcp47="zh-CN",
        flores_code="zho_Hans",
        ntrex_dir="zho_Hans",
        ntrex_file_code="zho",
        wmt24pp_file="en-zh_CN.jsonl",
        sacrebleu_tokenize="zh",
        script_ranges=_HAN_RANGES,
    ),
    LanguageSpec(
        iso="hi",
        name="Hindi",
        native_name="हिन्दी",
        family="Indo-European (Indo-Aryan)",
        script="Devanagari",
        bcp47="hi",
        flores_code="hin_Deva",
        ntrex_dir="hin_Deva",
        ntrex_file_code="hin",
        wmt24pp_file="en-hi_IN.jsonl",
        sacrebleu_tokenize="intl",
        script_ranges=_DEVANAGARI_RANGES,
    ),
    LanguageSpec(
        iso="es",
        name="Spanish",
        native_name="Español",
        family="Indo-European (Romance)",
        script="Latin",
        bcp47="es",
        flores_code="spa_Latn",
        ntrex_dir="spa_Latn",
        ntrex_file_code="spa",
        wmt24pp_file="en-es_MX.jsonl",
        sacrebleu_tokenize="13a",
        script_ranges=_LATIN_RANGES,
    ),
    LanguageSpec(
        iso="ar",
        name="Arabic",
        native_name="العربية",
        family="Afro-Asiatic (Semitic)",
        script="Arabic",
        bcp47="ar",
        flores_code="arb_Arab",
        ntrex_dir="arb_Arab",
        ntrex_file_code="arb",
        wmt24pp_file="en-ar_SA.jsonl",
        sacrebleu_tokenize="intl",
        script_ranges=_ARABIC_RANGES,
    ),
    LanguageSpec(
        iso="fr",
        name="French",
        native_name="Français",
        family="Indo-European (Romance)",
        script="Latin",
        bcp47="fr",
        flores_code="fra_Latn",
        ntrex_dir="fra_Latn",
        ntrex_file_code="fra",
        wmt24pp_file="en-fr_FR.jsonl",
        sacrebleu_tokenize="13a",
        script_ranges=_LATIN_RANGES,
    ),
    LanguageSpec(
        iso="pt",
        name="Portuguese",
        native_name="Português",
        family="Indo-European (Romance)",
        script="Latin",
        bcp47="pt",
        flores_code="por_Latn",
        ntrex_dir="por_Latn",
        ntrex_file_code="por",
        wmt24pp_file="en-pt_BR.jsonl",
        sacrebleu_tokenize="13a",
        script_ranges=_LATIN_RANGES,
    ),
    LanguageSpec(
        iso="ru",
        name="Russian",
        native_name="Русский",
        family="Indo-European (Slavic)",
        script="Cyrillic",
        bcp47="ru",
        flores_code="rus_Cyrl",
        ntrex_dir="rus_Cyrl",
        ntrex_file_code="rus",
        wmt24pp_file="en-ru_RU.jsonl",
        sacrebleu_tokenize="intl",
        script_ranges=_CYRILLIC_RANGES,
    ),
    LanguageSpec(
        iso="id",
        name="Indonesian",
        native_name="Bahasa Indonesia",
        family="Austronesian",
        script="Latin",
        bcp47="id",
        flores_code="ind_Latn",
        ntrex_dir="ind_Latn",
        ntrex_file_code="ind",
        wmt24pp_file="en-id_ID.jsonl",
        sacrebleu_tokenize="13a",
        script_ranges=_LATIN_RANGES,
    ),
    LanguageSpec(
        iso="ja",
        name="Japanese",
        native_name="日本語",
        family="Japonic",
        script="Kanji+Kana",
        bcp47="ja",
        flores_code="jpn_Jpan",
        ntrex_dir="jpn_Jpan",
        ntrex_file_code="jpn",
        wmt24pp_file="en-ja_JP.jsonl",
        sacrebleu_tokenize="char",
        script_ranges=_JAPANESE_RANGES,
    ),
    LanguageSpec(
        iso="sw",
        name="Swahili",
        native_name="Kiswahili",
        family="Niger-Congo (Bantu)",
        script="Latin",
        bcp47="sw",
        flores_code="swh_Latn",
        ntrex_dir="swa_Latn",
        ntrex_file_code="swa",
        wmt24pp_file="en-sw_KE.jsonl",
        sacrebleu_tokenize="13a",
        script_ranges=_LATIN_RANGES,
    ),
    LanguageSpec(
        iso="tr",
        name="Turkish",
        native_name="Türkçe",
        family="Turkic",
        script="Latin",
        bcp47="tr",
        flores_code="tur_Latn",
        ntrex_dir="tur_Latn",
        ntrex_file_code="tur",
        wmt24pp_file="en-tr_TR.jsonl",
        sacrebleu_tokenize="intl",
        script_ranges=_LATIN_RANGES,
    ),
    LanguageSpec(
        iso="vi",
        name="Vietnamese",
        native_name="Tiếng Việt",
        family="Austroasiatic",
        script="Latin+diacritics",
        bcp47="vi",
        flores_code="vie_Latn",
        ntrex_dir="vie_Latn",
        ntrex_file_code="vie",
        wmt24pp_file="en-vi_VN.jsonl",
        sacrebleu_tokenize="intl",
        script_ranges=_LATIN_RANGES,
    ),
    LanguageSpec(
        iso="ko",
        name="Korean",
        native_name="한국어",
        family="Koreanic",
        script="Hangul",
        bcp47="ko",
        flores_code="kor_Hang",
        ntrex_dir="kor_Hang",
        ntrex_file_code="kor",
        wmt24pp_file="en-ko_KR.jsonl",
        sacrebleu_tokenize="ko-mecab",  # falls back to char if mecab missing
        script_ranges=_HANGUL_RANGES,
    ),
)

LANG_BY_ISO: dict[str, LanguageSpec] = {lang.iso: lang for lang in LANGUAGES}
ALL_ISOS: tuple[str, ...] = tuple(lang.iso for lang in LANGUAGES)
NON_EN_ISOS: tuple[str, ...] = tuple(lang.iso for lang in LANGUAGES if lang.iso != "en")

# Aliases models commonly emit when identifying source languages.
LANG_NAME_TO_ISO: dict[str, str] = {}
for _lang in LANGUAGES:
    LANG_NAME_TO_ISO[_lang.iso.lower()] = _lang.iso
    LANG_NAME_TO_ISO[_lang.name.lower()] = _lang.iso
    LANG_NAME_TO_ISO[_lang.native_name.lower()] = _lang.iso
    LANG_NAME_TO_ISO[_lang.bcp47.lower()] = _lang.iso
    LANG_NAME_TO_ISO[_lang.flores_code.lower()] = _lang.iso
LANG_NAME_TO_ISO.update(
    {
        "chinese": "zh",
        "mandarin": "zh",
        "simplified chinese": "zh",
        "zh-cn": "zh",
        "zh_cn": "zh",
        "zh-hans": "zh",
        "zho": "zh",
        "eng": "en",
        "spa": "es",
        "hin": "hi",
        "ara": "ar",
        "arb": "ar",
        "fra": "fr",
        "fre": "fr",
        "por": "pt",
        "pt-br": "pt",
        "rus": "ru",
        "ind": "id",
        "jpn": "ja",
        "swa": "sw",
        "swh": "sw",
        "tur": "tr",
        "vie": "vi",
        "kor": "ko",
    }
)


def normalize_lang_code(value: str | None) -> str | None:
    """Normalize a model-emitted language code or name to canonical 2-letter ISO."""
    if not value:
        return None
    cleaned = value.strip().lower().replace("_", "-")
    if cleaned in LANG_NAME_TO_ISO:
        return LANG_NAME_TO_ISO[cleaned]
    prefix = cleaned.split("-")[0]
    if prefix in LANG_NAME_TO_ISO:
        return LANG_NAME_TO_ISO[prefix]
    return None
