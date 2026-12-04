"""Prompt builders, model adapters, and response parsers for LangBench."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from langbench.languages import LANG_BY_ISO, LanguageSpec, normalize_lang_code

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", flags=re.DOTALL | re.IGNORECASE)


def detect_adapter_name(model_name_or_path: str) -> str:
    """Infer the prompt adapter from a GGUF filename or model alias."""
    low = model_name_or_path.lower()
    if "plamo" in low:
        return "plamo3"
    if "translategemma" in low:
        return "translategemma"
    if "confucius" in low:
        return "confucius_simul"
    if "qwen" in low or "index-translate" in low:
        return "qwen_nothink"
    return "default"


def _plamo_lang_code(spec: LanguageSpec) -> str:
    if spec.iso == "zh":
        return "zh-hans"
    return spec.iso


def build_track1_messages(
    source_text: str,
    target_iso: str,
    adapter: str = "default",
) -> list[dict[str, str]]:
    """Build chat messages for Track 1: auto-detect source -> 1 target language."""
    target = LANG_BY_ISO[target_iso]
    if adapter == "plamo3":
        # PLaMo-3 PFML3 native auto-detect: omit source_lang, pass target_lang in system header,
        # and pass verbatim source text as the user message.
        tcode = _plamo_lang_code(target)
        return [
            {"role": "system", "content": f"[plamo-translate]\ntarget_lang={tcode}\n---"},
            {"role": "user", "content": source_text},
        ]

    if adapter == "translategemma":
        # When launched with `--chat-template gemma`, standard user-turn instructions work cleanly.
        return [
            {
                "role": "user",
                "content": (
                    f"Detect the language of the following text and translate it directly into "
                    f"{target.name} ({target.iso}). Output ONLY the {target.name} translation, "
                    f"with no explanations, labels, or commentary.\n\n{source_text}"
                ),
            }
        ]

    return [
        {
            "role": "system",
            "content": (
                "You are a professional multilingual translator. Automatically detect the "
                "source language and translate directly into the requested target language "
                "without pivoting through English. Output ONLY the translation itself, with "
                "no labels, explanations, or extra commentary."
            ),
        },
        {
            "role": "user",
            "content": f"Target language: {target.name} ({target.iso})\n\nText:\n{source_text}",
        },
    ]


def build_track2_messages(
    source_text: str,
    target_isos: list[str],
    adapter: str = "default",
) -> list[dict[str, str]]:
    """Build chat messages for Track 2: auto-detect source -> N target languages in one prompt."""
    target_specs = [LANG_BY_ISO[iso] for iso in target_isos]
    target_list = ", ".join(f"{s.name} ({s.iso})" for s in target_specs)
    keys_example = ", ".join(f'"{s.iso}": "..."' for s in target_specs)

    user_prompt = (
        "Detect the language of the source text below and translate it directly into ALL of "
        f"the following target languages in a single response: {target_list}.\n"
        "Respond strictly with valid JSON matching this schema (no markdown, no extra text):\n"
        f'{{"detected_language": "<2-letter ISO code>", "translations": {{{keys_example}}}}}\n\n'
        f"Source text:\n{source_text}"
    )

    if adapter == "plamo3":
        # PLaMo-3's embedded PFML3 template requires a valid target_lang or auto; pass the first
        # target_lang so the server does not throw a Jinja exception, testing whether it follows
        # the multi-target JSON instruction or falls back to single-target PFML3 behavior.
        first_code = _plamo_lang_code(target_specs[0])
        return [
            {"role": "system", "content": f"[plamo-translate]\ntarget_lang={first_code}\n---"},
            {"role": "user", "content": user_prompt},
        ]

    if adapter == "translategemma":
        return [{"role": "user", "content": user_prompt}]

    return [
        {
            "role": "system",
            "content": (
                "You are a professional multilingual translator. Automatically detect the "
                "input language and translate directly into all requested target languages "
                "without pivoting through English. Always respond with valid JSON only."
            ),
        },
        {"role": "user", "content": user_prompt},
    ]


_SIMUL_CONTROL_RE = re.compile(r"(?:<\|?(?:WAIT|READ|WRITE)\|?>|\[(?:WAIT|READ|WRITE)\])", flags=re.IGNORECASE)


def split_streaming_chunks(text: str, num_chunks: int = 3) -> list[str]:
    """Split source text into streaming chunks on word (whitespace) or character (CJK) boundaries."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    if num_chunks <= 1 or len(cleaned) < 12:
        return [cleaned]

    # Whitespace-delimited text: split on word boundaries preserving spaces.
    tokens = re.findall(r"\S+\s*", cleaned)
    if len(tokens) >= num_chunks:
        size = max(1, len(tokens) // num_chunks)
        chunks: list[str] = []
        for i in range(num_chunks):
            start = i * size
            part = "".join(tokens[start:] if i == num_chunks - 1 else tokens[start : start + size])
            if part:
                chunks.append(part)
        return chunks

    # Unsegmented CJK / Thai / etc.: split evenly by character count.
    step = max(1, len(cleaned) // num_chunks)
    chunks = []
    for i in range(num_chunks):
        start = i * step
        part = cleaned[start:] if i == num_chunks - 1 else cleaned[start : start + step]
        if part:
            chunks.append(part)
    return chunks


def clean_simul_chunk(text: str) -> str:
    """Strip simultaneous-translation control markers like <WAIT>, [WAIT], or <READ>."""
    cleaned = strip_thinking_and_fences(text)
    cleaned = _SIMUL_CONTROL_RE.sub("", cleaned).strip()
    if cleaned.upper() in {"WAIT", "READ", "NONE", "NULL"}:
        return ""
    return cleaned


def build_confucius_simul_messages(
    target_iso: str,
    history_pairs: list[tuple[str, str]],
    current_input: str,
    is_final: bool = False,
) -> list[dict[str, str]]:
    """Build Confucius4-T3PO <STREAMING_HISTORY> / <CURRENT_INPUT> prompt."""
    target = LANG_BY_ISO[target_iso]
    hist_str = "§".join(f"{src}|{tgt}" for src, tgt in history_pairs)
    end_hint = (
        " The input stream has ended; output the remaining translation now."
        if is_final
        else " Output nothing if the context is ambiguous; otherwise output only the next natural translation segment."
    )
    return [
        {"role": "system", "content": "You are a professional simultaneous translation assistant."},
        {
            "role": "user",
            "content": (
                f"Automatically detect the source language and simultaneously translate into {target.name} ({target.iso}).\n"
                "The committed source-target pairs are in <STREAMING_HISTORY>, and the latest uncommitted "
                f"source buffer is in <CURRENT_INPUT>.{end_hint}\n\n"
                f"<STREAMING_HISTORY>\n{hist_str}\n\n"
                f"<CURRENT_INPUT>\n{current_input}"
            ),
        },
    ]


def strip_thinking_and_fences(raw_text: str) -> str:
    """Remove <think>...</think> blocks and surrounding markdown code fences."""
    text = (raw_text or "").strip()
    text = _THINK_RE.sub("", text).strip()
    # Handle unclosed <think> prefix if model hit max_tokens inside reasoning
    if "<think>" in text and "</think>" not in text:
        text = text.split("<think>", 1)[0].strip()
    fence = _CODE_FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()
    return text.strip()


def parse_track1_response(raw_text: str) -> str:
    """Clean a single-target translation response."""
    cleaned = strip_thinking_and_fences(raw_text)
    # Strip common accidental prefixes like "Translation:" if single line
    cleaned = re.sub(r"^(?:Translation|Output)\s*:\s*", "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned


@dataclass
class Track2Parsed:
    """Structured parse result for Track 2 multi-target output."""

    json_valid: bool
    detected_language: str | None
    translations: dict[str, str]
    cleaned_raw: str


def parse_track2_response(raw_text: str, target_isos: list[str]) -> Track2Parsed:
    """Extract detected_language and per-target translations from Track 2 response."""
    cleaned = strip_thinking_and_fences(raw_text)

    # Attempt direct JSON parse, then substring {...} JSON parse
    candidates = [cleaned]
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidates.append(cleaned[start : end + 1])

    for cand in candidates:
        try:
            obj: Any = json.loads(cand)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue

        det_raw = (
            obj.get("detected_language")
            or obj.get("source_language")
            or obj.get("detected_lang")
            or obj.get("lang")
        )
        detected = normalize_lang_code(str(det_raw)) if det_raw is not None else None

        raw_trans = obj.get("translations")
        if not isinstance(raw_trans, dict):
            # Some models emit top-level ISO keys instead of nesting under "translations"
            raw_trans = obj

        translations: dict[str, str] = {}
        for k, v in raw_trans.items():
            if not isinstance(v, str):
                continue
            val = v.strip()
            if not val or val in {"...", "…"}:
                continue
            norm_k = normalize_lang_code(str(k))
            if norm_k in target_isos:
                translations[norm_k] = val

        if translations:
            return Track2Parsed(
                json_valid=True,
                detected_language=detected,
                translations=translations,
                cleaned_raw=cleaned,
            )

    return Track2Parsed(
        json_valid=False,
        detected_language=None,
        translations={},
        cleaned_raw=cleaned,
    )
