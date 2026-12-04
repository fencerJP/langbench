"""High-level difficulty classification for slang, technical jargon, and complex syntax."""

from __future__ import annotations

import re
from typing import Any

# Regex signals evaluated on the aligned English text (and structural punctuation across corpus)
_SLANG_RE = re.compile(
    r"\b(?:lol|lmao|wtf|omg|bro|dude|bruh|kinda|gonna|wanna|gotta|ain't|y'all|"
    r"crap|hell|damn|sucks|freaking|chill|vibe|lowkey|lit|sus|sketchy|legit|"
    r"bamboozle|hangover|screwed|pissed|messing|knock it off|no way|wtf|smh|tbh|imo|fyi|"
    r"af|asf|rn|ngl|fr|oof|yolo|cringe|toxic|ghosted|hype|flex|salty|shade)\b",
    flags=re.IGNORECASE,
)

_TECH_RE = re.compile(
    r"\b(?:algorithm|quantum|molecular|nucleotide|genome|mitochondria|isotope|spectroscopy|"
    r"pharmacokinetics|immunotherapy|neurotransmitter|electromagnetic|thermodynamic|"
    r"semiconductor|cryptographic|asynchronous|polymorphism|kubernetes|protocol|latency|"
    r"bandwidth|compiler|regression|stochastic|differential|eigenvalue|metabolite|"
    r"endothelial|cardiovascular|biosynthesis|catalyst|polymer|nanotube|microprocessor|"
    r"api|http|dna|rna|cpu|gpu|sql|tcp|udp|json|mri|ct|mhz|ghz|mg|ml|kg|km|°c)\b",
    flags=re.IGNORECASE,
)

_COMPLEX_MARKER_RE = re.compile(
    r"(?:;|—|--|\([^)]{10,}\)|\b(?:nevertheless|notwithstanding|albeit|whereas|consequently|"
    r"inasmuch|henceforth|paradoxically|ostensibly|juxtaposition|ubiquitous|ephemeral)\b)",
    flags=re.IGNORECASE,
)

# Curated non-English-origin stress seeds (idioms, internet slang, domain jargon)
# Expandable to 14-way parallel records via `langbench fill-gaps`.
CURATED_STRESS_SEEDS: tuple[dict[str, Any], ...] = (
    {
        "uid": "seed:ja_slang_tech_1",
        "category": "slang_colloquial",
        "source_iso": "ja",
        "source_text": "マジで草不可避なんだけど、本番デプロイ直前にAPIの仕様が丸ごとひっくり返ってて完全に詰んだわ。",
    },
    {
        "uid": "seed:zh_idiom_tech_1",
        "category": "technical_jargon",
        "source_iso": "zh",
        "source_text": "分布式事务在网络分区下若强行追求强一致性，往往会陷入“既要又要”的死胡同，最终导致尾部延迟飙升。",
    },
    {
        "uid": "seed:es_slang_1",
        "category": "slang_colloquial",
        "source_iso": "es",
        "source_text": "No te hagas bolas ni te pongas fresa: si el servidor se cae a medianoche, nos va a tocar chambear hasta el amanecer.",
    },
    {
        "uid": "seed:ru_complex_1",
        "category": "complex_literary",
        "source_iso": "ru",
        "source_text": "Несмотря на кажущуюся простоту квантовой телепортации состояний, декогеренция среды сводит на нет любые попытки масштабирования без коррекции ошибок.",
    },
    {
        "uid": "seed:ko_slang_1",
        "category": "slang_colloquial",
        "source_iso": "ko",
        "source_text": "야, 이번 패치 진짜 갓겜 각인데 렉 걸려서 눈물 날 뻔했잖아; 서버 증설 좀 제발 해줘.",
    },
    {
        "uid": "seed:ar_technical_1",
        "category": "technical_jargon",
        "source_iso": "ar",
        "source_text": "يتطلب التحقق من سلامة البروتوكولات التشفيرية غير المتماثلة تحليلًا دقيقًا لمقاومة خوارزميات التحليل الأولي أمام الحوسبة الكمية.",
    },
)


def score_difficulty(record: dict[str, Any]) -> tuple[str, float]:
    """Classify a unified 14-way record into a difficulty category and numeric score.

    Returns (category, score) where category is one of:
      - 'slang_colloquial'
      - 'technical_jargon'
      - 'complex_literary'
      - 'standard'
    """
    en_text = (record.get("translations", {}).get("en") or "").strip()
    domain = str(record.get("domain") or "").lower()
    if not en_text:
        return "standard", 0.0

    slang_hits = len(_SLANG_RE.findall(en_text))
    exclam_q = en_text.count("!") + en_text.count("?")
    contractions = len(re.findall(r"\b\w+'\w+\b", en_text))
    slang_score = (
        3.0 * slang_hits
        + 1.0 * exclam_q
        + 0.8 * contractions
        + (2.5 if domain in {"social", "speech"} else 0.0)
    )

    alpha_chars = [c for c in en_text if c.isalpha()]
    upper_ratio = (sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars)) if alpha_chars else 0.0
    tech_hits = len(_TECH_RE.findall(en_text))
    # Ignore ALL-CAPS shouting dialogue when counting technical acronyms.
    acronyms = len(re.findall(r"\b[A-Z]{2,6}\b", en_text)) if upper_ratio < 0.45 else 0
    numbers_units = len(re.findall(r"\b\d+(?:\.\d+)?%?\b", en_text))
    tech_score = (
        3.5 * tech_hits
        + 1.0 * acronyms
        + 0.5 * numbers_units
        + (1.5 if domain in {"wikibooks", "wikinews"} else 0.0)
    ) if tech_hits >= 1 else 0.0

    complex_hits = len(_COMPLEX_MARKER_RE.findall(en_text)) if domain not in {"social", "speech"} else 0
    clauses = en_text.count(",") + en_text.count(";") + en_text.count(":")
    len_bonus = 2.0 if len(en_text) >= 160 else (1.0 if len(en_text) >= 110 else 0.0)
    complex_score = (
        2.5 * complex_hits
        + 0.7 * clauses
        + len_bonus
        + (2.5 if domain == "literary" else 0.0)
    ) if domain not in {"social", "speech"} else 0.0

    best_cat = "standard"
    best_score = 0.0
    for cat, val in (
        ("slang_colloquial", slang_score),
        ("technical_jargon", tech_score),
        ("complex_literary", complex_score),
    ):
        if val > best_score:
            best_cat = cat
            best_score = val

    if best_score < 3.5:
        return "standard", round(best_score, 2)
    return best_cat, round(best_score, 2)


def assign_difficulty_tier(record: dict[str, Any]) -> tuple[str, str, float]:
    """Assign granular ('low', 'medium', 'hard') tier alongside category and numeric score."""
    en_text = (record.get("translations", {}).get("en") or "").strip()
    cat, dscore = score_difficulty(record)
    if cat != "standard":
        return "hard", cat, dscore
    if dscore >= 1.5 or len(en_text) >= 100:
        return "medium", "standard", dscore
    return "low", "standard", dscore
