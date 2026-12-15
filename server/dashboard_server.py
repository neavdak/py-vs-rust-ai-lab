"""Stdlib HTTP + SSE server for Py vs Rust AI Lab."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

from python_engine.hw_info import collect_hardware_info

ROOT_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT_DIR / "web"
CORPUS_PATH = ROOT_DIR / "data" / "corpus.txt"
CKPT_DIR = ROOT_DIR / ".checkpoints"


def find_rust_binary() -> Optional[Path]:
    exe = "rust_engine.exe" if platform.system() == "Windows" else "rust_engine"
    candidates = [
        ROOT_DIR / "rust_engine" / "target" / "release" / exe,
        ROOT_DIR / "rust_engine" / "target" / "debug" / exe,
    ]
    for c in candidates:
        if c.exists() and c.is_file():
            return c
    return None


def probe_rust_info() -> Dict[str, Any]:
    bin_path = find_rust_binary()
    if bin_path is None:
        return {
            "built": False,
            "binary": None,
            "rayon_threads": 0,
            "candle": {"compiled": False, "active_device": "none"},
        }
    try:
        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(bin_path), "info"],
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            timeout=5,
        )
        cold_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            ev = json.loads(line)
            if ev.get("type") == "result":
                data = ev.get("data", {})
                data["built"] = True
                data["binary"] = str(bin_path)
                data["probe_ms"] = cold_ms
                return data
    except Exception as exc:
        return {"built": False, "error": str(exc)}
    return {"built": False}


def get_full_system_info() -> Dict[str, Any]:
    hw = collect_hardware_info()
    rust = probe_rust_info()
    torch_info = hw["python"]["torch"]
    candle_info = rust.get("candle", {})

    engines = {
        "py_scratch": {
            "id": "py_scratch",
            "label": "Pure Python",
            "available": True,
            "device": "cpu",
            "detail": f"CPython {hw['python']['version']} (zero deps)",
        },
        "py_torch": {
            "id": "py_torch",
            "label": "Python + PyTorch",
            "available": bool(torch_info.get("installed")),
            "device": torch_info.get("device", "none"),
            "detail": (
                f"PyTorch {torch_info.get('version')} ({torch_info.get('device', 'cpu').upper()})"
                if torch_info.get("installed")
                else "Optional — run setup_rtx4000 script on college PC"
            ),
        },
        "rust_scratch": {
            "id": "rust_scratch",
            "label": "Rust Scratch (Rayon)",
            "available": bool(rust.get("built")),
            "device": "cpu",
            "detail": (
                f"Native release + Rayon ({rust.get('rayon_threads', hw['cpu_cores'])} threads)"
                if rust.get("built")
                else "Build with: cargo build --release"
            ),
        },
        "rust_candle": {
            "id": "rust_candle",
            "label": "Rust + Candle",
            "available": bool(rust.get("built") and candle_info.get("compiled")),
            "device": candle_info.get("active_device", "none"),
            "detail": (
                f"Candle 0.9 ({str(candle_info.get('active_device', 'cpu')).upper()})"
                if rust.get("built") and candle_info.get("compiled")
                else "Requires Candle feature build"
            ),
        },
    }

    is_cuda = hw["gpu"]["backend"] == "cuda"
    return {
        "hardware": hw,
        "rust": rust,
        "engines": engines,
        "recommended_preset": "rtx4000" if is_cuda else "laptop",
        "presets": {
            "gpt": {
                "laptop": {
                    "label": "Laptop / Quick Live Demo",
                    "embed_dim": 24,
                    "heads": 4,
                    "block_size": 24,
                    "layers": 1,
                    "batch_size": 4,
                    "steps": 30,
                    "max_new_tokens": 64,
                },
                "rtx4000": {
                    "label": "RTX 4000 High-End Showcase",
                    "embed_dim": 64,
                    "heads": 4,
                    "block_size": 48,
                    "layers": 2,
                    "batch_size": 16,
                    "steps": 50,
                    "max_new_tokens": 96,
                },
            },
            "stress": {
                "tiny": {
                    "label": "Tiny (256x256)",
                    "matrix_size": 256,
                    "attn_batch": 4,
                    "attn_heads": 4,
                    "attn_seq": 128,
                    "attn_dim": 64,
                    "iters": 5,
                },
                "medium": {
                    "label": "Medium (1024x1024)",
                    "matrix_size": 1024,
                    "attn_batch": 8,
                    "attn_heads": 8,
                    "attn_seq": 256,
                    "attn_dim": 64,
                    "iters": 3,
                },
                "rtx4000": {
                    "label": "RTX 4000 Beast (4096x4096)",
                    "matrix_size": 4096,
                    "attn_batch": 16,
                    "attn_heads": 8,
                    "attn_seq": 512,
                    "attn_dim": 64,
                    "iters": 3,
                },
            },
        },
    }


def _read_slice(rel_path: str, needle_start: str, line_count: int) -> Dict[str, Any]:
    path = ROOT_DIR / rel_path
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        return {"file": rel_path, "start_line": 1, "code": f"// Error reading {rel_path}: {exc}"}

    start_idx = 0
    for idx, line in enumerate(lines):
        if needle_start in line:
            start_idx = idx
            break
    end_idx = min(len(lines), start_idx + line_count)
    return {
        "file": rel_path,
        "start_line": start_idx + 1,
        "code": "\n".join(lines[start_idx:end_idx]),
    }


def get_code_comparisons() -> List[Dict[str, Any]]:
    return [
        {
            "id": "attention",
            "title": "Causal Self-Attention Forward",
            "takeaway": (
                "Pure Python allocates lists and boxed floats on every inner dot product; "
                "Rust walks contiguous f32 slices directly in L1 CPU cache."
            ),
            "python": _read_slice("python_engine/scratch_gpt.py", "attn_out = _zeros_2d", 34),
            "rust": _read_slice("rust_engine/src/scratch_gpt.rs", "let mut attn_out = vec![0.0f32", 38),
        },
        {
            "id": "training",
            "title": "Transformer Batch Step & Parallelism",
            "takeaway": (
                "Python runs batch samples sequentially under the GIL. Rust's Rayon `par_iter()` "
                "computes gradients across all CPU cores simultaneously with zero data races."
            ),
            "python": _read_slice("python_engine/scratch_gpt.py", "def train_step(", 38),
            "rust": _read_slice("rust_engine/src/scratch_gpt.rs", "pub fn train_step(", 42),
        },
        {
            "id": "rag_gil",
            "title": "Vector Cosine Search (GIL vs Rayon)",
            "takeaway": (
                "Adding Python ThreadPoolExecutor threads for pure-Python dot products gives ~1x (or slower) "
                "due to GIL contention. Rust Rayon scales across every hardware thread."
            ),
            "python": _read_slice("python_engine/bpe_rag.py", "def benchmark_vector_search(", 38),
            "rust": _read_slice("rust_engine/src/bpe_rag.rs", "pub fn benchmark_vector_search(", 42),
        },
        {
            "id": "gpu_kernel",
            "title": "GPU Tensor Kernel & Stream Sync",
            "takeaway": (
                "Both PyTorch and Rust Candle dispatch native CUDA/Metal kernels and synchronize the device "
                "before stopping timers—giving comparable peak GFLOP/s with lower Rust host overhead."
            ),
            "python": _read_slice("python_engine/torch_engine.py", "def stress_torch_gpu(", 45),
            "rust": _read_slice("rust_engine/src/candle_engine.rs", "pub fn stress_candle_gpu(", 48),
        },
    ]


def build_worker_command(engine: str, subcmd: str, extra_args: List[str]) -> List[str]:
    if engine in ("py_scratch", "py_torch"):
        cmd = [sys.executable, "-m", "python_engine.cli", subcmd]
        if subcmd in ("train-gpt", "stress-gpu"):
            cmd.extend(["--engine", engine])
        cmd.extend(extra_args)
        return cmd

    bin_path = find_rust_binary()
    if bin_path is None:
        raise RuntimeError("Rust binary not built. Run: cargo build --release --manifest-path rust_engine/Cargo.toml")
    cmd = [str(bin_path), subcmd]
    if subcmd in ("train-gpt", "stress-gpu"):
        cmd.extend(["--engine", engine])
    cmd.extend(extra_args)
    return cmd


def run_worker_stream(
    engine: str,
    subcmd: str,
    extra_args: List[str],
    on_event: Callable[[Dict[str, Any]], None],
    proc_holder: Optional[List[subprocess.Popen]] = None,
) -> Optional[Dict[str, Any]]:
    """Run one worker process, compute cold_start_ms, and forward NDJSON events."""
    cmd = build_worker_command(engine, subcmd, extra_args)
    t_spawn = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    if proc_holder is not None:
        proc_holder.append(proc)

    cold_start_ms: Optional[float] = None
    final_result: Optional[Dict[str, Any]] = None

    assert proc.stdout is not None
    try:
        for raw_line in proc.stdout:
            line = raw_line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue

            ev_type = ev.get("type")
            if ev_type == "ready" and cold_start_ms is None:
                cold_start_ms = round((time.perf_counter() - t_spawn) * 1000.0, 2)
                ev["cold_start_ms"] = cold_start_ms
                on_event(ev)
            elif ev_type == "result":
                data = ev.get("data", {})
                if cold_start_ms is not None:
                    data["cold_start_ms"] = cold_start_ms
                ev["engine"] = engine
                ev["data"] = data
                final_result = data
                on_event(ev)
            else:
                ev.setdefault("engine", engine)
                on_event(ev)

        rc = proc.wait()
        if rc != 0 and final_result is None:
            err_txt = (proc.stderr.read() if proc.stderr else "").strip()
            on_event(
                {
                    "type": "error",
                    "engine": engine,
                    "message": err_txt or f"{engine} exited with status {rc}",
                }
            )
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
        if proc_holder is not None and proc in proc_holder:
            proc_holder.remove(proc)

    return final_result


class DashboardHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # Keep terminal clean unless debugging
        return

    def _send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_static(self, rel: str, content_type: str) -> None:
        file_path = (WEB_DIR / rel).resolve()
        if not str(file_path).startswith(str(WEB_DIR.resolve())) or not file_path.exists():
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return
        data = file_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _begin_sse(self) -> None:
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

    def _send_sse(self, event_name: str, payload: Dict[str, Any]) -> bool:
        try:
            msg = f"event: {event_name}\ndata: {json.dumps(payload)}\n\n".encode("utf-8")
            self.wfile.write(msg)
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError, OSError):
            return False

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            self._send_static("index.html", "text/html; charset=utf-8")
            return
        if path == "/styles.css":
            self._send_static("styles.css", "text/css; charset=utf-8")
            return
        if path == "/app.js":
            self._send_static("app.js", "application/javascript; charset=utf-8")
            return
        if path == "/api/info":
            self._send_json(get_full_system_info())
            return
        if path == "/api/code":
            self._send_json({"comparisons": get_code_comparisons()})
            return

        if path.startswith("/api/stream/"):
            self._handle_sse(path, qs)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Unknown endpoint")

    def _parse_engines(self, qs: Dict[str, List[str]], default: List[str]) -> List[str]:
        raw = qs.get("engines", [",".join(default)])[0]
        allowed = {"py_scratch", "py_torch", "rust_scratch", "rust_candle"}
        out = [e.strip() for e in raw.split(",") if e.strip() in allowed]
        return out or default

    def _int_param(self, qs: Dict[str, List[str]], key: str, default: int, lo: int, hi: int) -> int:
        try:
            val = int(qs.get(key, [str(default)])[0])
            return max(lo, min(hi, val))
        except ValueError:
            return default

    def _handle_sse(self, path: str, qs: Dict[str, List[str]]) -> None:
        self._begin_sse()
        active_procs: List[subprocess.Popen] = []
        disconnected = False

        def emit_sse(ev: Dict[str, Any]) -> None:
            nonlocal disconnected
            if disconnected:
                return
            ok = self._send_sse("message", ev)
            if not ok:
                disconnected = True
                for p in list(active_procs):
                    if p.poll() is None:
                        p.terminate()

        try:
            info = get_full_system_info()
            avail = info["engines"]

            if path == "/api/stream/train-gpt":
                engines = self._parse_engines(qs, ["py_scratch", "rust_scratch", "rust_candle"])
                embed_dim = self._int_param(qs, "embed_dim", 24, 16, 256)
                heads = self._int_param(qs, "heads", 4, 1, 16)
                if embed_dim % heads != 0:
                    heads = 4 if embed_dim % 4 == 0 else 2
                block_size = self._int_param(qs, "block_size", 24, 8, 128)
                layers = self._int_param(qs, "layers", 1, 1, 4)
                batch_size = self._int_param(qs, "batch_size", 4, 1, 64)
                steps = self._int_param(qs, "steps", 30, 5, 200)
                max_new_tokens = self._int_param(qs, "max_new_tokens", 64, 16, 256)
                prompt = qs.get("prompt", ["Neural "])[0][:120]

                CKPT_DIR.mkdir(parents=True, exist_ok=True)
                custom_corpus = qs.get("corpus_text", [""])[0]
                corpus_file = CORPUS_PATH
                if custom_corpus.strip():
                    custom_path = CKPT_DIR / "custom_corpus.txt"
                    custom_path.write_text(custom_corpus, encoding="utf-8")
                    corpus_file = custom_path

                for eng in engines:
                    if disconnected:
                        break
                    if not avail.get(eng, {}).get("available"):
                        emit_sse(
                            {
                                "type": "skipped",
                                "engine": eng,
                                "message": avail.get(eng, {}).get("detail", "Unavailable"),
                            }
                        )
                        continue
                    emit_sse({"type": "start", "engine": eng})
                    args = [
                        "--corpus", str(corpus_file),
                        "--embed-dim", str(embed_dim),
                        "--heads", str(heads),
                        "--block-size", str(block_size),
                        "--layers", str(layers),
                        "--batch-size", str(batch_size),
                        "--steps", str(steps),
                        "--prompt", prompt,
                        "--max-new-tokens", str(max_new_tokens),
                    ]
                    if eng in ("py_scratch", "rust_scratch"):
                        args.extend(["--save-checkpoint", str(CKPT_DIR / f"{eng}.json")])
                    run_worker_stream(eng, "train-gpt", args, emit_sse, active_procs)

            elif path == "/api/stream/generate":
                prompt = qs.get("prompt", ["Rust and Python "])[0][:120]
                max_new_tokens = self._int_param(qs, "max_new_tokens", 64, 16, 200)
                for eng in ["py_scratch", "rust_scratch"]:
                    if disconnected:
                        break
                    if not avail.get(eng, {}).get("available"):
                        continue
                    emit_sse({"type": "start", "engine": eng})
                    ckpt = CKPT_DIR / f"{eng}.json"
                    args = [
                        "--corpus", str(CORPUS_PATH),
                        "--prompt", prompt,
                        "--max-new-tokens", str(max_new_tokens),
                    ]
                    if ckpt.exists():
                        args.extend(["--checkpoint", str(ckpt)])
                    run_worker_stream(eng, "generate", args, emit_sse, active_procs)

            elif path == "/api/stream/stress-gpu":
                preset_name = qs.get("preset", ["medium"])[0]
                presets = info["presets"]["stress"]
                cfg = presets.get(preset_name, presets["medium"])
                engines = self._parse_engines(
                    qs, ["py_scratch", "py_torch", "rust_scratch", "rust_candle"]
                )
                for eng in engines:
                    if disconnected:
                        break
                    if not avail.get(eng, {}).get("available"):
                        emit_sse(
                            {
                                "type": "skipped",
                                "engine": eng,
                                "message": avail.get(eng, {}).get("detail", "Unavailable"),
                            }
                        )
                        continue
                    emit_sse({"type": "start", "engine": eng})
                    args = [
                        "--matrix-size", str(cfg["matrix_size"]),
                        "--attn-batch", str(cfg["attn_batch"]),
                        "--attn-heads", str(cfg["attn_heads"]),
                        "--attn-seq", str(cfg["attn_seq"]),
                        "--attn-dim", str(cfg["attn_dim"]),
                        "--iters", str(cfg["iters"]),
                    ]
                    run_worker_stream(eng, "stress-gpu", args, emit_sse, active_procs)

            elif path == "/api/stream/bpe-rag":
                merges = self._int_param(qs, "merges", 100, 20, 400)
                num_docs = self._int_param(qs, "num_docs", 10000, 200, 30000)
                vec_dim = self._int_param(qs, "vec_dim", 128, 32, 512)
                num_queries = self._int_param(qs, "num_queries", 20, 5, 100)
                for eng in ["py_scratch", "rust_scratch"]:
                    if disconnected:
                        break
                    if not avail.get(eng, {}).get("available"):
                        emit_sse(
                            {
                                "type": "skipped",
                                "engine": eng,
                                "message": avail.get(eng, {}).get("detail", "Unavailable"),
                            }
                        )
                        continue
                    emit_sse({"type": "start", "engine": eng})
                    args = [
                        "--corpus", str(CORPUS_PATH),
                        "--merges", str(merges),
                        "--num-docs", str(num_docs),
                        "--vec-dim", str(vec_dim),
                        "--num-queries", str(num_queries),
                    ]
                    run_worker_stream(eng, "bpe-rag", args, emit_sse, active_procs)

            if not disconnected:
                self._send_sse("done", {"type": "done"})
        except Exception as exc:
            if not disconnected:
                self._send_sse("message", {"type": "error", "engine": "server", "message": str(exc)})
                self._send_sse("done", {"type": "done"})


def serve_dashboard(port: int = 8765, open_browser: bool = True) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", port), DashboardHandler)
    url = f"http://127.0.0.1:{port}"
    print(f"Py vs Rust AI Lab Dashboard running at {url}")
    print("Press Ctrl+C to stop.")
    if open_browser:
        try:
            import webbrowser

            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server...")
    finally:
        server.server_close()
