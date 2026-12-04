"""Resumable benchmark runner for Track 1 and Track 2 evaluations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rich.progress import Progress

from langbench.backends.llama_cpp import LlamaCppClient
from langbench.metrics import (
    check_source_lid,
    check_target_compliance,
    length_ratio,
    sentence_bleu,
    sentence_chrf_pp,
)
from langbench.prompts import (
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


def load_manifest(manifest_path: Path) -> list[dict[str, Any]]:
    """Read manifest JSONL items."""
    items: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items


def load_existing_predictions(out_jsonl: Path) -> dict[str, dict[str, Any]]:
    """Load already-evaluated item records for resumability."""
    done: dict[str, dict[str, Any]] = {}
    if not out_jsonl.exists():
        return done
    with out_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if "item_id" in rec:
                    done[rec["item_id"]] = rec
            except Exception:
                continue
    return done


def score_from_raw(
    raw_response: str,
    track: str,
    src_iso: str,
    src_text: str,
    target_isos: list[str],
    refs: dict[str, str],
) -> dict[str, Any]:
    """Parse raw model text and compute per-target + Track 2 LID/JSON metrics."""
    if track in {"detect_single", "hard_challenge"}:
        tgt_iso = target_isos[0]
        hyp = parse_track1_response(raw_response)
        comp = check_target_compliance(hyp, tgt_iso, source_text=src_text, source_iso=src_iso)
        ref = refs[tgt_iso]
        return {
            "json_valid": True,
            "detected_source_iso": None,
            "source_lid_correct": None,
            "per_target": {
                tgt_iso: {
                    "hypothesis": hyp,
                    "reference": ref,
                    "chrf_pp": round(sentence_chrf_pp(hyp, ref), 4),
                    "bleu": round(sentence_bleu(hyp, ref, tgt_iso), 4),
                    "length_ratio": round(length_ratio(hyp, ref), 4),
                    **comp,
                }
            },
        }

    parsed = parse_track2_response(raw_response, target_isos)
    lid_ok = check_source_lid(parsed.detected_language, src_iso)
    per_target = {}
    for tgt_iso in target_isos:
        hyp = parsed.translations.get(tgt_iso, "")
        ref = refs[tgt_iso]
        comp = check_target_compliance(hyp, tgt_iso, source_text=src_text, source_iso=src_iso)
        per_target[tgt_iso] = {
            "hypothesis": hyp,
            "reference": ref,
            "chrf_pp": round(sentence_chrf_pp(hyp, ref), 4),
            "bleu": round(sentence_bleu(hyp, ref, tgt_iso), 4),
            "length_ratio": round(length_ratio(hyp, ref), 4),
            **comp,
        }
    return {
        "json_valid": parsed.json_valid,
        "detected_source_iso": parsed.detected_language,
        "source_lid_correct": lid_ok,
        "per_target": per_target,
    }


def _run_confucius_streaming(
    client: LlamaCppClient,
    src_text: str,
    target_iso: str,
    max_tokens: int,
) -> tuple[str, float, int | None, int | None]:
    """Run Confucius4-T3PO simultaneous <STREAMING_HISTORY>/<CURRENT_INPUT> chunk loop."""
    chunks = split_streaming_chunks(src_text, num_chunks=3)
    history_pairs: list[tuple[str, str]] = []
    outputs: list[str] = []
    buf = ""
    total_latency = 0.0
    total_prompt = 0
    total_comp = 0
    saw_tokens = False

    for idx, chunk in enumerate(chunks):
        buf += chunk
        is_final = idx == len(chunks) - 1
        msgs = build_confucius_simul_messages(
            target_iso=target_iso,
            history_pairs=history_pairs,
            current_input=buf,
            is_final=is_final,
        )
        gen = client.chat(msgs, max_tokens=max_tokens, temperature=0.0)
        total_latency += gen.latency_s
        if gen.prompt_tokens is not None and gen.completion_tokens is not None:
            saw_tokens = True
            total_prompt += gen.prompt_tokens
            total_comp += gen.completion_tokens

        seg = clean_simul_chunk(gen.text)
        if seg:
            history_pairs.append((buf, seg))
            outputs.append(seg)
            buf = ""

    # If the streaming buffer ended uncommitted (e.g. WAIT on final chunk), run one direct fallback.
    if not outputs:
        msgs = build_track1_messages(src_text, target_iso, adapter="default")
        gen = client.chat(msgs, max_tokens=max_tokens, temperature=0.0)
        total_latency += gen.latency_s
        if gen.prompt_tokens is not None and gen.completion_tokens is not None:
            saw_tokens = True
            total_prompt += gen.prompt_tokens
            total_comp += gen.completion_tokens
        seg = clean_simul_chunk(gen.text)
        if seg:
            outputs.append(seg)

    combined = " ".join(outputs).strip()
    return (
        combined,
        total_latency,
        total_prompt if saw_tokens else None,
        total_comp if saw_tokens else None,
    )


def evaluate_item(
    item: dict[str, Any],
    client: LlamaCppClient,
    model_label: str,
    adapter: str,
    max_tokens_t1: int = 512,
    max_tokens_t2: int = 1024,
    no_system_prompt: bool = False,
) -> dict[str, Any]:
    """Run inference and compute per-target metrics for a single manifest item."""
    track = item["track"]
    src_iso = item["source_iso"]
    src_text = item["source_text"]
    target_isos: list[str] = item["target_isos"]
    refs: dict[str, str] = item["references"]
    tmpl = resolve_template_name(adapter)

    if track in {"detect_single", "hard_challenge"} and tmpl == "simul_streaming":
        raw_text, latency_s, p_toks, c_toks = _run_confucius_streaming(
            client=client,
            src_text=src_text,
            target_iso=target_isos[0],
            max_tokens=max_tokens_t1,
        )
    elif track in {"detect_single", "hard_challenge"}:
        messages = build_track1_messages(
            src_text, target_isos[0], adapter=tmpl, no_system_prompt=no_system_prompt
        )
        gen = client.chat(messages, max_tokens=max_tokens_t1, temperature=0.0)
        raw_text, latency_s, p_toks, c_toks = (
            gen.text,
            gen.latency_s,
            gen.prompt_tokens,
            gen.completion_tokens,
        )
    else:
        messages = build_track2_messages(
            src_text, target_isos, adapter=tmpl, no_system_prompt=no_system_prompt
        )
        gen = client.chat(messages, max_tokens=max_tokens_t2, temperature=0.0)
        raw_text, latency_s, p_toks, c_toks = (
            gen.text,
            gen.latency_s,
            gen.prompt_tokens,
            gen.completion_tokens,
        )

    scored = score_from_raw(
        raw_response=raw_text,
        track=track,
        src_iso=src_iso,
        src_text=src_text,
        target_isos=target_isos,
        refs=refs,
    )
    return {
        "model": model_label,
        "adapter": tmpl,
        "item_id": item["item_id"],
        "track": track,
        "dataset": item["dataset"],
        "domain": item["domain"],
        "difficulty_tier": item.get("difficulty_tier", item.get("difficulty", "medium")),
        "difficulty": item.get("difficulty", "medium"),
        "category": item.get("category", "standard"),
        "source_iso": src_iso,
        "target_isos": target_isos,
        "source_text": src_text,
        "raw_response": raw_text,
        "latency_s": round(latency_s, 4),
        "prompt_tokens": p_toks,
        "completion_tokens": c_toks,
        **scored,
    }


def rescore_predictions(jsonl_path: Path) -> list[dict[str, Any]]:
    """Re-parse raw_response and re-compute metrics in-place for an existing results JSONL."""
    rows = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    updated: list[dict[str, Any]] = []
    for rec in rows:
        refs = {tgt: m["reference"] for tgt, m in rec["per_target"].items()}
        scored = score_from_raw(
            raw_response=rec["raw_response"],
            track=rec["track"],
            src_iso=rec["source_iso"],
            src_text=rec["source_text"],
            target_isos=rec["target_isos"],
            refs=refs,
        )
        rec.update(scored)
        updated.append(rec)

    tmp_path = jsonl_path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for rec in updated:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_path.replace(jsonl_path)
    return updated


def _filter_max_per_track(items: list[dict[str, Any]], max_per_track: int) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    selected: list[dict[str, Any]] = []
    for it in items:
        tr = it["track"]
        if counts.get(tr, 0) < max_per_track:
            selected.append(it)
            counts[tr] = counts.get(tr, 0) + 1
    return selected


def run_benchmark(
    manifest_path: Path,
    out_jsonl: Path,
    model_path: Path | None = None,
    base_url: str | None = None,
    model_label: str | None = None,
    adapter: str | None = None,
    ngl: int | None = None,
    ctx_size: int = 4096,
    threads: int = 8,
    limit: int | None = None,
    max_per_track: int | None = None,
    disable_thinking: bool | None = None,
    no_system_prompt: bool = False,
) -> list[dict[str, Any]]:
    """Run benchmark manifest against a model with resumable JSONL persistence."""
    items = load_manifest(manifest_path)
    if max_per_track is not None:
        items = _filter_max_per_track(items, max_per_track)
    if limit is not None:
        items = items[:limit]

    label = model_label or (model_path.stem if model_path else "external-server")
    resolved_adapter = resolve_template_name(
        adapter
        or detect_adapter_name(f"{label} {model_path.name if model_path else ''}")
    )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    existing = load_existing_predictions(out_jsonl)
    pending = [it for it in items if it["item_id"] not in existing]

    results_by_id = dict(existing)
    if pending:
        with LlamaCppClient(
            model_path=model_path,
            base_url=base_url,
            adapter=resolved_adapter,
            ctx_size=ctx_size,
            threads=threads,
            ngl=ngl,
            disable_thinking=disable_thinking,
        ) as client:
            with out_jsonl.open("a", encoding="utf-8") as fout, Progress() as progress:
                task = progress.add_task(f"Evaluating {label}", total=len(pending))
                for item in pending:
                    rec = evaluate_item(
                        item=item,
                        client=client,
                        model_label=label,
                        adapter=resolved_adapter,
                        no_system_prompt=no_system_prompt,
                    )
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    results_by_id[item["item_id"]] = rec
                    progress.advance(task)

    return [results_by_id[it["item_id"]] for it in items if it["item_id"] in results_by_id]
