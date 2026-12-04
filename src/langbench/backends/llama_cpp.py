"""Managed llama-server backend with VRAM safety checks and OpenAI-compatible client."""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from langbench.prompts import PROMPT_TEMPLATES, resolve_template_name

DEFAULT_LLAMA_SERVER_BIN = Path("/opt/docker/llama-nv100/bin/llama-server")
DEFAULT_LLAMA_LIB_DIR = Path("/opt/docker/llama-nv100/bin")
_CUDA_FREE_RE = re.compile(r"CUDA0:.*?\((\d+)\s*MiB,\s*(\d+)\s*MiB\s+free\)", re.IGNORECASE)


def query_free_vram_mib(
    server_bin: Path = DEFAULT_LLAMA_SERVER_BIN,
    lib_dir: Path = DEFAULT_LLAMA_LIB_DIR,
) -> int | None:
    """Query free VRAM in MiB via nvidia-smi, falling back to llama-server --list-devices."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        lines = [line.strip() for line in out.splitlines() if line.strip()]
        if lines and lines[0].isdigit():
            return int(lines[0])
    except Exception:
        pass

    try:
        env = os.environ.copy()
        existing_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{lib_dir}:{existing_ld}" if existing_ld else str(lib_dir)
        out = subprocess.check_output(
            [str(server_bin), "--list-devices"],
            text=True,
            stderr=subprocess.STDOUT,
            env=env,
            timeout=10,
        )
        m = _CUDA_FREE_RE.search(out)
        if m:
            return int(m.group(2))
    except Exception:
        pass
    return None


def pick_safe_ngl(model_path: Path, reserve_mib: int = 1500) -> tuple[int, list[str], int | None]:
    """Select safe -ngl and tensor overrides based on model size, MoE structure, and free VRAM."""
    free_mib = query_free_vram_mib()
    size_mib = model_path.stat().st_size // (1024 * 1024)
    if free_mib is None:
        return 0, [], None

    # Full offload when model + KV/compute buffer (~600 MiB at ctx 2048) + reserve headroom fit.
    if free_mib >= (size_mib + 600 + reserve_mib):
        return 99, [], free_mib

    # MoE hybrid offload: keep attention/shared tensors on GPU, experts on CPU.
    low_name = model_path.name.lower()
    if ("a3b" in low_name or "moe" in low_name) and free_mib >= 4500:
        return 99, [".ffn_.*_exps.=CPU"], free_mib

    # Conservative partial offload for large dense models without risking OOM.
    if free_mib >= 5000 and size_mib > 0:
        budget = min(3500, free_mib - 2500)
        if budget > 500:
            est_ngl = max(0, min(14, int((budget / size_mib) * 48)))
            return est_ngl, [], free_mib

    return 0, [], free_mib


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@dataclass
class GenerationResult:
    """Result from a single chat completion call."""

    text: str
    latency_s: float
    prompt_tokens: int | None
    completion_tokens: int | None


class LlamaCppClient:
    """Client for an OpenAI-compatible llama-server endpoint, optionally managing its process."""

    def __init__(
        self,
        model_path: Path | None = None,
        base_url: str | None = None,
        adapter: str = "standard_chat",
        ctx_size: int = 4096,
        threads: int = 8,
        ngl: int | None = None,
        request_timeout_s: float = 600.0,
        server_bin: Path = DEFAULT_LLAMA_SERVER_BIN,
        lib_dir: Path = DEFAULT_LLAMA_LIB_DIR,
        api_key: str | None = None,
        remote_model: str | None = None,
        disable_thinking: bool | None = None,
    ) -> None:
        if model_path is None and base_url is None:
            raise ValueError("Provide either model_path or base_url.")
        self.model_path = model_path
        self.base_url = base_url.rstrip("/") if base_url else None
        self.adapter = resolve_template_name(adapter)
        if disable_thinking is None:
            self.disable_thinking = PROMPT_TEMPLATES[self.adapter].disable_thinking_default
        else:
            self.disable_thinking = disable_thinking
        self.ctx_size = ctx_size
        self.threads = threads
        self.ngl = ngl
        self.request_timeout_s = request_timeout_s
        self.server_bin = server_bin
        self.lib_dir = lib_dir
        self.api_key = api_key
        self.remote_model = remote_model
        self._proc: subprocess.Popen[str] | None = None
        self._http: httpx.Client | None = None
        self.active_ngl: int | None = None
        self.active_tensor_overrides: list[str] = []
        self.free_vram_mib_at_start: int | None = None
        self._log_file = None

    def __enter__(self) -> LlamaCppClient:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def start(self) -> None:
        """Start managed llama-server if base_url was not supplied, then wait for /health."""
        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        self._http = httpx.Client(
            timeout=self.request_timeout_s,
            headers=headers,
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        )
        if self.base_url is not None:
            # Skip local /health probe for remote OpenAI-compatible APIs like OpenRouter.
            if self.base_url.startswith("http://127.0.0.1") or self.base_url.startswith("http://localhost"):
                self._wait_healthy(timeout_s=30.0)
            return

        assert self.model_path is not None
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        port = _find_free_port()
        self.base_url = f"http://127.0.0.1:{port}"

        if self.ngl is None:
            chosen_ngl, tensor_overrides, free_mib = pick_safe_ngl(self.model_path)
        else:
            chosen_ngl = self.ngl
            tensor_overrides = []
            free_mib = query_free_vram_mib()
        self.active_ngl = chosen_ngl
        self.active_tensor_overrides = tensor_overrides
        self.free_vram_mib_at_start = free_mib

        cmd = [
            str(self.server_bin),
            "--model",
            str(self.model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--ctx-size",
            str(self.ctx_size),
            "--n-gpu-layers",
            str(chosen_ngl),
            "--threads",
            str(self.threads),
            "--parallel",
            "1",
        ]
        for ov in tensor_overrides:
            cmd.extend(["-ot", ov])

        if self.disable_thinking:
            cmd.extend(["--reasoning", "off", "--reasoning-budget", "0"])

        env = os.environ.copy()
        existing_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{self.lib_dir}:{existing_ld}" if existing_ld else str(self.lib_dir)

        log_path = Path(f"/tmp/langbench_{self.model_path.stem}_{port}.log")
        self._log_file = log_path.open("w", encoding="utf-8")
        self._proc = subprocess.Popen(
            cmd,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            env=env,
            text=True,
        )
        self._wait_healthy(timeout_s=180.0, log_path=log_path)

    def _wait_healthy(self, timeout_s: float = 180.0, log_path: Path | None = None) -> None:
        assert self._http is not None and self.base_url is not None
        deadline = time.monotonic() + timeout_s
        last_err = ""
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                tail = ""
                if log_path and log_path.exists():
                    tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
                raise RuntimeError(
                    f"llama-server exited early with code {self._proc.returncode}.\n{tail}"
                )
            try:
                resp = self._http.get(f"{self.base_url}/health")
                if resp.status_code == 200:
                    data = resp.json()
                    if data.get("status") == "ok":
                        return
                last_err = f"status={resp.status_code} body={resp.text[:200]}"
            except Exception as exc:
                last_err = str(exc)
            time.sleep(0.5)
        raise TimeoutError(f"llama-server did not become healthy within {timeout_s}s: {last_err}")

    def chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> GenerationResult:
        """Send a chat completion request (or formatted /completion for translategemma)."""
        assert self._http is not None and self.base_url is not None
        if self.adapter == "gemma_raw":
            user_text = "\n\n".join(m["content"] for m in messages if m.get("content"))
            prompt = f"<start_of_turn>user\n{user_text}<end_of_turn>\n<start_of_turn>model\n"
            t0 = time.perf_counter()
            resp = self._http.post(
                f"{self.base_url}/completion",
                json={
                    "prompt": prompt,
                    "n_predict": max_tokens,
                    "temperature": temperature,
                    "stop": ["<end_of_turn>", "<eos>"],
                    "stream": False,
                },
            )
            elapsed = time.perf_counter() - t0
            resp.raise_for_status()
            data = resp.json()
            timings = data.get("timings") or {}
            return GenerationResult(
                text=data.get("content") or "",
                latency_s=elapsed,
                prompt_tokens=timings.get("prompt_n") or data.get("tokens_evaluated"),
                completion_tokens=timings.get("predicted_n") or data.get("tokens_predicted"),
            )

        payload: dict[str, Any] = {
            "model": self.remote_model or (self.model_path.name if self.model_path else "local-model"),
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if "openrouter.ai" in self.base_url:
            # Avoid depleted BYOK Google AI Studio keys by routing via OpenRouter providers.
            payload["provider"] = {"ignore": ["Google AI Studio"]}
            low_rm = (self.remote_model or "").lower()
            if "gemini-4" in low_rm or "hydrogen" in low_rm:
                payload["reasoning"] = {"effort": "minimal"}
                payload["response_format"] = {"type": "json_object"}
                payload["max_tokens"] = max(max_tokens, 1536)
        chat_url = (
            f"{self.base_url}/chat/completions"
            if self.base_url.endswith("/v1")
            else f"{self.base_url}/v1/chat/completions"
        )
        t0 = time.perf_counter()
        resp = None
        for attempt in range(2):
            try:
                resp = self._http.post(chat_url, json=payload)
                break
            except (httpx.TimeoutException, httpx.ConnectError):
                if attempt == 1:
                    raise
                time.sleep(2.0)
        assert resp is not None
        elapsed = time.perf_counter() - t0
        resp.raise_for_status()
        data = resp.json()
        choice = data["choices"][0]["message"]
        text = choice.get("content") or ""
        usage = data.get("usage") or {}
        return GenerationResult(
            text=text,
            latency_s=elapsed,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )

    def stop(self) -> None:
        """Terminate managed llama-server process and close HTTP client."""
        if self._http is not None:
            self._http.close()
            self._http = None
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=5)
            self._proc = None
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None
