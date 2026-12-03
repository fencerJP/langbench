"""Download base parallel translation datasets to the local databank."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

from langbench.languages import LANGUAGES

DEFAULT_DATABANK_DIR = Path("/mnt/Media/Downloads/databank/translation")

FLORES_REPO = "tomasmajercik/flores-parquet"
NTREX_REPO = "davidstap/NTREX"
WMT24PP_REPO = "google/wmt24pp"
BOUQUET_REPO = "facebook/bouquet"


def _copy_hf_file(repo_id: str, remote_path: str, dest_path: Path) -> Path:
    """Download a file from Hugging Face Hub and copy it to dest_path."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return dest_path
    cached = Path(hf_hub_download(repo_id=repo_id, filename=remote_path, repo_type="dataset"))
    shutil.copy2(cached, dest_path)
    return dest_path


def download_flores(out_dir: Path) -> dict[str, Any]:
    """Download FLORES validation parquet files for all 14 languages."""
    target_root = out_dir / "flores"
    counts: dict[str, int] = {}
    for lang in LANGUAGES:
        remote = f"data/{lang.flores_code}/validation.parquet"
        local = target_root / f"{lang.flores_code}.parquet"
        _copy_hf_file(FLORES_REPO, remote, local)
        table = pq.read_table(local)
        counts[lang.iso] = table.num_rows
    return {"repo": FLORES_REPO, "path": str(target_root), "row_counts": counts}


def download_ntrex(out_dir: Path) -> dict[str, Any]:
    """Download NTREX-128 text files for all 14 languages."""
    target_root = out_dir / "ntrex"
    counts: dict[str, int] = {}
    for lang in LANGUAGES:
        remote = f"data/{lang.ntrex_dir}/newstest2019-ref.{lang.ntrex_file_code}.txt"
        local = target_root / f"{lang.ntrex_dir}.txt"
        _copy_hf_file(NTREX_REPO, remote, local)
        with local.open("r", encoding="utf-8") as f:
            counts[lang.iso] = sum(1 for _ in f)
    return {"repo": NTREX_REPO, "path": str(target_root), "row_counts": counts}


def download_wmt24pp(out_dir: Path) -> dict[str, Any]:
    """Download WMT24++ JSONL files for all 13 non-English target languages."""
    target_root = out_dir / "wmt24pp"
    counts: dict[str, int] = {}
    for lang in LANGUAGES:
        if lang.wmt24pp_file is None:
            continue
        local = target_root / lang.wmt24pp_file
        _copy_hf_file(WMT24PP_REPO, lang.wmt24pp_file, local)
        with local.open("r", encoding="utf-8") as f:
            counts[lang.iso] = sum(1 for _ in f)
    return {"repo": WMT24PP_REPO, "path": str(target_root), "row_counts": counts}


def check_bouquet_access() -> dict[str, Any]:
    """Gracefully check whether gated facebook/bouquet access is available."""
    api = HfApi()
    try:
        info = api.dataset_info(BOUQUET_REPO)
        if info.gated:
            # Verify whether the current token actually has accepted the gate.
            try:
                hf_hub_download(
                    repo_id=BOUQUET_REPO,
                    filename="README.md",
                    repo_type="dataset",
                )
            except Exception as exc:
                return {"repo": BOUQUET_REPO, "accessible": False, "reason": str(exc)}
        return {"repo": BOUQUET_REPO, "accessible": True, "file_count": len(info.siblings or [])}
    except Exception as exc:
        return {"repo": BOUQUET_REPO, "accessible": False, "reason": str(exc)}


def download_all(out_dir: Path = DEFAULT_DATABANK_DIR) -> dict[str, Any]:
    """Download all base datasets into out_dir and write download_manifest.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "out_dir": str(out_dir),
        "flores": download_flores(out_dir),
        "ntrex": download_ntrex(out_dir),
        "wmt24pp": download_wmt24pp(out_dir),
        "bouquet_check": check_bouquet_access(),
    }
    manifest_path = out_dir / "download_manifest.json"
    manifest_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary
