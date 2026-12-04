"""Prompt template registry, model auto-detection, builders, and response parsers."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any

from langbench.languages import LANG_BY_ISO, LanguageSpec, normalize_lang_code

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", flags=re.DOTALL | re.IGNORECASE)
_SIMUL_CONTROL_RE = re.compile(
    r"(?:<\|?(?:WAIT|READ|WRITE)\|?>|\[(?:WAIT|READ|WRITE)\])", flags=re.IGNORECASE
)


@dataclass(frozen=True)
class TemplateSpec:
    """Descriptor for a named prompt/inference template pattern."""

    name: str
    aliases: tuple[str, ...]
    disable_thinking_default: bool
    uses_system_role: bool
    description: str
    example_models: str


PROMPT_TEMPLATES: dict[str, TemplateSpec] = {
    "standard_chat": TemplateSpec(
        name="standard_chat",
        aliases=("default",),
        disable_thinking_default=False,
        uses_system_role=True,
        description="System + User chat completions prompt with zero source-language hints.",
        example_models="Hy-MT2-7B, Hy-MT3-7B, Hy-MT2-30B-A3B, Hy-MT3-30B-A3B",
    ),
    "standard_nothink": TemplateSpec(
        name="standard_nothink",
        aliases=("qwen_nothink",),
        disable_thinking_default=True,
        uses_system_role=True,
        description="System + User chat prompt with server reasoning disabled (--reasoning off).",
        example_models="Qwen3.8-27B-Cold-Fusion, Index-Translate-9B",
    ),
    "direct_user_nothink": TemplateSpec(
        name="direct_user_nothink",
        aliases=("minitranslator",),
        disable_thinking_default=True,
        uses_system_role=False,
        description="User-only direct translation prompt (full language name) + reasoning disabled.",
        example_models="MiniTranslator-2B",
    ),
    "gemma_raw": TemplateSpec(
        name="gemma_raw",
        aliases=("translategemma",),
        disable_thinking_default=False,
        uses_system_role=False,
        description="Direct Gemma3 <start_of_turn>user/model /completion formatting.",
        example_models="translategemma-27B",
    ),
    "pfml_header": TemplateSpec(
        name="pfml_header",
        aliases=("plamo3",),
        disable_thinking_default=False,
        uses_system_role=True,
        description="PFML3 [plamo-translate] target_lang=<code> system header omitting source_lang.",
        example_models="plamo-3-translate-8B",
    ),
    "simul_streaming": TemplateSpec(
        name="simul_streaming",
        aliases=("confucius_simul",),
        disable_thinking_default=False,
        uses_system_role=True,
        description="Interleaved <STREAMING_HISTORY> / <CURRENT_INPUT> WAIT/WRITE streaming loop.",
        example_models="Confucius4-T3PO",
    ),
}

_TEMPLATE_ALIAS_MAP: dict[str, str] = {}
for _name, _spec in PROMPT_TEMPLATES.items():
    _TEMPLATE_ALIAS_MAP[_name.lower()] = _name
    for _alias in _spec.aliases:
        _TEMPLATE_ALIAS_MAP[_alias.lower()] = _name


def resolve_template_name(name_or_alias: str) -> str:
    """Resolve a canonical template name or legacy alias, raising ValueError if unknown."""
    key = (name_or_alias or "").strip().lower()
    if key in _TEMPLATE_ALIAS_MAP:
        return _TEMPLATE_ALIAS_MAP[key]
    valid = ", ".join(PROMPT_TEMPLATES.keys())
    raise ValueError(f"Unknown prompt template '{name_or_alias}'. Valid templates: {valid}")


def detect_adapter_name(model_name_or_path: str) -> str:
    """Infer the canonical prompt template name from a GGUF filename or model alias."""
    low = model_name_or_path.lower()
    if "plamo" in low:
        return "pfml_header"
    if "translategemma" in low:
        return "gemma_raw"
    if "confucius" in low:
        return "simul_streaming"
    if "minitranslator" in low:
        return "direct_user_nothink"
    if "qwen" in low or "index-translate" in low:
        return "standard_nothink"
    return "standard_chat"


def _plamo_lang_code(spec: LanguageSpec) -> str:
    if spec.iso == "zh":
        return "zh-hans"
    return spec.iso


def _flatten_system_into_user(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """Collapse leading system message into the user turn when no_system_prompt is enabled."""
    if len(messages) >= 2 and messages[0]["role"] == "system" and messages[1]["role"] == "user":
        combined = f"{messages[0]['content']}\n\n{messages[1]['content']}".strip()
        return [{"role": "user", "content": combined}, *messages[2:]]
    return messages


def build_track1_messages(
    source_text: str,
    target_iso: str,
    adapter: str = "standard_chat",
    no_system_prompt: bool = False,
) -> list[dict[str, str]]:
    """Build chat messages for T1 (Single): auto-detect source -> 1 target language."""
    tmpl = resolve_template_name(adapter)
    target = LANG_BY_ISO[target_iso]

    if tmpl == "pfml_header":
        tcode = _plamo_lang_code(target)
        return [
            {"role": "system", "content": f"[plamo-translate]\ntarget_lang={tcode}\n---"},
            {"role": "user", "content": source_text},
        ]

    if tmpl == "direct_user_nothink":
        # Official Caldalis/MiniTranslator-2B template: full target language name, user-only.
        return [
            {
                "role": "user",
                "content": (
                    f"Translate the following text into {target.name}. Output only the translation:\n"
                    f"{source_text}"
                ),
            }
        ]

    if tmpl == "gemma_raw":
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

    msgs = [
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
    return _flatten_system_into_user(msgs) if no_system_prompt else msgs


def build_track2_messages(
    source_text: str,
    target_isos: list[str],
    adapter: str = "standard_chat",
    no_system_prompt: bool = False,
) -> list[dict[str, str]]:
    """Build chat messages for T2 (Multi): auto-detect source -> N targets in one prompt."""
    tmpl = resolve_template_name(adapter)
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

    if tmpl == "pfml_header":
        first_code = _plamo_lang_code(target_specs[0])
        return [
            {"role": "system", "content": f"[plamo-translate]\ntarget_lang={first_code}\n---"},
            {"role": "user", "content": user_prompt},
        ]

    if tmpl in {"gemma_raw", "direct_user_nothink"} or no_system_prompt:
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


def split_streaming_chunks(text: str, num_chunks: int = 3) -> list[str]:
    """Split source text into streaming chunks on word (whitespace) or character (CJK) boundaries."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    if num_chunks <= 1 or len(cleaned) < 12:
        return [cleaned]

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
    if "<think>" in text and "</think>" not in text:
        text = text.split("<think>", 1)[0].strip()
    fence = _CODE_FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()
    return text.strip()


def parse_track1_response(raw_text: str) -> str:
    """Clean a single-target translation response."""
    cleaned = strip_thinking_and_fences(raw_text)
    cleaned = re.sub(r"^(?:Translation|Output)\s*:\s*", "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned


@dataclass
class Track2Parsed:
    """Structured parse result for T2 (Multi) output."""

    json_valid: bool
    detected_language: str | None
    translations: dict[str, str]
    cleaned_raw: str


def parse_track2_response(raw_text: str, target_isos: list[str]) -> Track2Parsed:
    """Extract detected_language and per-target translations from T2 (Multi) response."""
    cleaned = strip_thinking_and_fences(raw_text)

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
