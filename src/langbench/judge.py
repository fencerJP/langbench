"""LLM-as-a-Judge semantic adequacy & fluency scorer (anchored MQM 0..100)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import re
import time
from pathlib import Path
from typing import Any

from langbench.backends.llama_cpp import LlamaCppClient
from langbench.languages import LANG_BY_ISO
from langbench.metrics import mean_or_zero
from langbench.prompts import strip_thinking_and_fences

_SCORE_RE = re.compile(r'"(?:overall|score|adequacy)"\s*:\s*(\d+(?:\.\d+)?)')


def build_judge_messages(
    source_text: str,
    source_iso: str,
    target_iso: str,
    reference: str,
    hypothesis: str,
) -> list[dict[str, str]]:
    """Build an anchored MQM semantic adequacy and fluency evaluation prompt."""
    src_name = LANG_BY_ISO[source_iso].name
    tgt_name = LANG_BY_ISO[target_iso].name
    return [
        {
            "role": "system",
            "content": (
                "You are an expert bilingual translation evaluator following MQM principles. "
                "Rate translation accuracy (semantic adequacy and target-language fluency) from 0 to 100 "
                "using these anchors: 100 = exact semantic and stylistic match; 85 = accurate with a minor "
                "stylistic or nuance flaw; 70 = understandable with a noticeable accuracy, register, or "
                "omission flaw; 50 = major meaning distortion or missing clause; <30 = wrong language, "
                "untranslated copy, or unintelligible. "
                "Respond strictly with compact JSON and no commentary: "
                '{"adequacy": <0-100>, "fluency": <0-100>, "overall": <0-100>}'
            ),
        },
        {
            "role": "user",
            "content": (
                f"Source ({src_name}): {source_text}\n"
                f"Reference ({tgt_name}): {reference}\n"
                f"Candidate ({tgt_name}): {hypothesis}\n\n"
                "Score semantic accuracy and fluency of the Candidate relative to the Source and Reference."
            ),
        },
    ]


def parse_judge_response(raw_text: str) -> dict[str, Any]:
    """Parse JSON MQM judge output into normalized 0..100 scores."""
    cleaned = strip_thinking_and_fences(raw_text)
    candidates = [cleaned]
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidates.append(cleaned[start : end + 1])

    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if isinstance(obj, dict):
            adequacy = _clamp_score(obj.get("adequacy"))
            fluency = _clamp_score(obj.get("fluency"))
            overall = _clamp_score(obj.get("overall"))
            if overall is None and adequacy is not None and fluency is not None:
                overall = round(0.6 * adequacy + 0.4 * fluency, 2)
            if overall is not None:
                return {
                    "judge_valid": True,
                    "adequacy": adequacy,
                    "fluency": fluency,
                    "overall": overall,
                    "notes": str(obj.get("notes") or "")[:200],
                }

    m = _SCORE_RE.search(cleaned)
    if m:
        val = _clamp_score(float(m.group(1)))
        if val is not None:
            return {
                "judge_valid": True,
                "adequacy": val,
                "fluency": val,
                "overall": val,
                "notes": "",
            }

    return {"judge_valid": False, "adequacy": None, "fluency": None, "overall": None, "notes": ""}


def _clamp_score(val: Any) -> float | None:
    if val is None:
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return round(max(0.0, min(100.0, num)), 2)


def _atomic_write_jsonl(jsonl_path: Path, rows: list[dict[str, Any]]) -> None:
    tmp_path = jsonl_path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for rec in rows:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_path.replace(jsonl_path)


def _judge_with_retry(
    client: LlamaCppClient,
    msgs: list[dict[str, str]],
    resolved_judge: str,
    max_attempts: int = 3,
) -> dict[str, Any]:
    last_exc: Exception | None = None
    last_parsed: dict[str, Any] | None = None
    for attempt in range(max_attempts):
        try:
            gen = client.chat(msgs, max_tokens=64, temperature=0.0)
            parsed = parse_judge_response(gen.text)
            parsed["judge_model"] = resolved_judge
            last_parsed = parsed
            if parsed["judge_valid"]:
                return parsed
        except Exception as exc:
            last_exc = exc
        if attempt + 1 < max_attempts:
            time.sleep(1.5 * (2**attempt))
    if last_parsed is not None:
        return last_parsed
    raise RuntimeError(f"Judge call failed after {max_attempts} attempts: {last_exc}") from last_exc


def judge_predictions_file(
    jsonl_path: Path,
    client: LlamaCppClient,
    judge_model_name: str | None = None,
    limit: int | None = None,
    max_per_track: int | None = None,
    concurrency: int = 1,
) -> dict[str, Any]:
    """Score existing prediction JSONL records using an OpenAI-compatible judge model."""
    resolved_judge = (
        judge_model_name
        or client.remote_model
        or (client.model_path.stem if client.model_path else "external-judge")
    )
    rows = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    evaluated = 0
    skipped = 0
    track_counts: dict[str, int] = {}
    pending_tasks: list[tuple[int, str, list[dict[str, str]]]] = []

    for row_idx, rec in enumerate(rows):
        if limit is not None and evaluated >= limit:
            break
        tr = rec.get("track", "detect_single")
        if max_per_track is not None and track_counts.get(tr, 0) >= max_per_track:
            continue
        track_counts[tr] = track_counts.get(tr, 0) + 1
        src_iso = rec["source_iso"]
        src_text = rec["source_text"]
        rec["judge_model"] = resolved_judge

        for tgt_iso, metrics in rec["per_target"].items():
            existing = metrics.get("judge")
            if (
                isinstance(existing, dict)
                and existing.get("judge_valid")
                and existing.get("judge_model") == resolved_judge
                and existing.get("overall") is not None
            ):
                skipped += 1
                continue

            hyp = metrics.get("hypothesis", "")
            if not hyp:
                metrics["judge"] = {
                    "judge_model": resolved_judge,
                    "judge_valid": True,
                    "adequacy": 0.0,
                    "fluency": 0.0,
                    "overall": 0.0,
                    "notes": "empty",
                }
                continue

            msgs = build_judge_messages(
                source_text=src_text,
                source_iso=src_iso,
                target_iso=tgt_iso,
                reference=metrics["reference"],
                hypothesis=hyp,
            )
            pending_tasks.append((row_idx, tgt_iso, msgs))
        evaluated += 1

    workers = max(1, int(concurrency))
    if pending_tasks:
        completed_since_flush = 0
        if workers == 1:
            for row_idx, tgt_iso, msgs in pending_tasks:
                rows[row_idx]["per_target"][tgt_iso]["judge"] = _judge_with_retry(
                    client, msgs, resolved_judge
                )
                completed_since_flush += 1
                if completed_since_flush >= 25:
                    _atomic_write_jsonl(jsonl_path, rows)
                    completed_since_flush = 0
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                future_map = {
                    pool.submit(_judge_with_retry, client, msgs, resolved_judge): (row_idx, tgt_iso)
                    for row_idx, tgt_iso, msgs in pending_tasks
                }
                for fut in as_completed(future_map):
                    row_idx, tgt_iso = future_map[fut]
                    rows[row_idx]["per_target"][tgt_iso]["judge"] = fut.result()
                    completed_since_flush += 1
                    if completed_since_flush >= 25:
                        _atomic_write_jsonl(jsonl_path, rows)
                        completed_since_flush = 0

    _atomic_write_jsonl(jsonl_path, rows)

    scores: list[float] = []
    for rec in rows:
        if rec.get("judge_model") != resolved_judge:
            continue
        for metrics in rec["per_target"].values():
            j = metrics.get("judge")
            if isinstance(j, dict) and j.get("judge_model") == resolved_judge and j.get("overall") is not None:
                scores.append(float(j["overall"]))

    return {
        "file": str(jsonl_path),
        "judge_model": resolved_judge,
        "records_judged": evaluated,
        "targets_scored": len(pending_tasks),
        "targets_skipped_cached": skipped,
        "mean_judge_overall": round(mean_or_zero(scores), 2),
    }
