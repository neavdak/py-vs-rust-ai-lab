"""Unified Stdlib HTTP + SSE server for Py-Rust CLV & AI Studio."""

from __future__ import annotations

import csv
import json
import mimetypes
import platform
import subprocess
import sys
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import parse_qs, unquote, urlparse

from python_engine.hw_info import collect_hardware_info

ROOT_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT_DIR / "web"
CORPUS_PATH = ROOT_DIR / "data" / "corpus.txt"
TELCO_CSV_PATH = ROOT_DIR / "data" / "raw" / "Telco-Customer-Churn.csv"
CKPT_DIR = ROOT_DIR / ".checkpoints"
DOCS_IMAGES_DIR = ROOT_DIR / "docs" / "images"
DOCS_CHARTS_DIR = ROOT_DIR / "docs" / "charts"
OUTPUTS_DIR = ROOT_DIR / "outputs"

# Verified Telco baseline reference snapshot from the 5-stage Deep Learning CLV pipeline
VERIFIED_TELCO_BASELINE: Dict[str, Any] = {
    "source": "verified_reference",
    "dataset": "telco",
    "currency": "₹",
    "runtime_s": 24.85,
    "total_test_accounts": 1057,
    "mean_clv_12m": 644.33,
    "median_clv_12m": 700.29,
    "ablation": [
        {
            "model": "Baseline Tabular ResNet",
            "roc_auc": 0.8378,
            "pr_auc": 0.6265,
            "precision_at_10": 0.717,
            "f1": 0.5624,
            "log_loss": 0.4247,
            "brier": 0.1396,
        },
        {
            "model": "XGBoost (CPU)",
            "roc_auc": 0.8425,
            "pr_auc": 0.6498,
            "precision_at_10": 0.755,
            "f1": 0.5898,
            "log_loss": 0.4222,
            "brier": 0.1377,
        },
        {
            "model": "Hybrid Conv1D + BiGRU + 8-Head Attention + ResNet",
            "roc_auc": 0.8502,
            "pr_auc": 0.6637,
            "precision_at_10": 0.783,
            "f1": 0.5608,
            "log_loss": 0.4094,
            "brier": 0.1340,
        },
    ],
    "executive_summary": {
        "dataset": "telco",
        "currency": "₹",
        "total_test_accounts": 1057,
        "clv_median_cutoff": 701.89,
        "churn_prob_median_cutoff": 0.2087,
        "top_10pct_highest_churn_prob": {
            "accounts": 106,
            "total_clv_12m": 45855.12,
            "expected_revenue_at_risk": 32981.34,
            "retention_discount_cost": 6878.27,
            "gross_revenue_saved": 13192.54,
            "net_revenue_saved": 6314.27,
        },
        "top_10pct_highest_revenue_at_risk": {
            "accounts": 106,
            "total_clv_12m": 100002.54,
            "expected_revenue_at_risk": 60232.77,
            "retention_discount_cost": 15000.38,
            "gross_revenue_saved": 24093.11,
            "net_revenue_saved": 9092.73,
        },
        "optimal_targeting_pct": 20.0,
        "optimal_net_revenue_saved": 12339.50,
        "quadrant_counts": {
            "High CLV / High Churn Risk": 278,
            "Low CLV / Low Churn Risk": 277,
            "High CLV / Low Churn Risk": 251,
            "Low CLV / High Churn Risk": 251,
        },
        "action_playbook_counts": {
            "Payment friction fix: Offer auto-pay switch bonus & retry outreach": 49,
            "Price relief: Targeted 15% retention discount on next billing cycle": 37,
            "Lifecycle check-in: VIP milestone reward or onboarding concierge": 20,
        },
    },
}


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
    clv_stack = hw["python"].get("clv_stack", {})
    candle_info = rust.get("candle", {})

    clv_pkgs = clv_stack.get("packages", {})
    clv_ready_count = sum(1 for k in ("polars", "tensorflow", "xgboost", "lifetimes", "shap") if clv_pkgs.get(k))

    engines = {
        "py_scratch": {
            "id": "py_scratch",
            "label": "Pure Python",
            "available": True,
            "device": "cpu",
            "detail": f"CPython {hw['python']['version']} (zero-dep GPT + CLV + RAG)",
        },
        "py_torch": {
            "id": "py_torch",
            "label": "Python + PyTorch",
            "available": bool(torch_info.get("installed")),
            "device": torch_info.get("device", "none"),
            "detail": (
                f"PyTorch {torch_info.get('version')} ({torch_info.get('device', 'cpu').upper()})"
                if torch_info.get("installed")
                else "Optional — run scripts/setup_studio.ps1 for CUDA"
            ),
        },
        "rust_scratch": {
            "id": "rust_scratch",
            "label": "Rust + Rayon",
            "available": bool(rust.get("built")),
            "device": "cpu",
            "detail": (
                f"Native release + Rayon ({rust.get('rayon_threads', hw['cpu_cores'])}T GPT/CLV/RAG)"
                if rust.get("built")
                else "Build with: cargo build --release --manifest-path rust_engine/Cargo.toml"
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
                else "Requires Rust + Candle feature build"
            ),
        },
        "clv_deep": {
            "id": "clv_deep",
            "label": "CLV Deep Pipeline",
            "available": bool(clv_stack.get("full_pipeline_ready")),
            "device": hw["gpu"]["backend"] if clv_stack.get("full_pipeline_ready") else "ref",
            "detail": (
                "TF + Polars + XGBoost + Lifetimes + SHAP ready"
                if clv_stack.get("full_pipeline_ready")
                else f"{clv_ready_count}/5 DL packages installed (Reference charts + Live Py/Rs CLV ready)"
            ),
        },
    }

    is_cuda = hw["gpu"]["backend"] == "cuda"
    return {
        "hardware": hw,
        "rust": rust,
        "engines": engines,
        "telco_ready": TELCO_CSV_PATH.exists(),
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
                    "label": "RTX PRO 4000 High-End Showcase",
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


def get_clv_pipeline_status(dataset: str = "telco") -> Dict[str, Any]:
    """Return live outputs/<dataset> artifacts if present, else verified Telco reference data."""
    out_dir = OUTPUTS_DIR / dataset
    live_state_path = out_dir / "live_state.json"
    summary_path = out_dir / "executive_summary.json"
    ablation_path = out_dir / "model_ablation.json"
    targets_path = out_dir / "top_10pct_targets.csv"

    chart_specs = [
        ("model_comparison.png", "Stage 2: 3-Way Model Ablation & Platt Calibration"),
        ("shap_summary.png", "Stage 4: Global Tabular SHAP Churn Triggers"),
        ("shap_temporal_heatmap.png", "Stage 4: Temporal Behavioral SHAP Heatmap"),
        ("prioritization_matrix.png", "Stage 5: 2x2 CLV vs Churn Prioritization Matrix"),
        ("roi_sensitivity_curve.png", "Stage 5: Retention Campaign ROI Sensitivity (5%-50%)"),
    ]

    charts: List[Dict[str, Any]] = []
    has_live_charts = False
    for fname, title in chart_specs:
        live_file = out_dir / fname
        ref_file = DOCS_IMAGES_DIR / fname
        if live_file.exists():
            has_live_charts = True
            charts.append(
                {
                    "name": fname,
                    "title": title,
                    "url": f"/outputs/{dataset}/{fname}?t={int(live_file.stat().st_mtime)}",
                    "source": "live",
                }
            )
        elif ref_file.exists():
            charts.append(
                {
                    "name": fname,
                    "title": title,
                    "url": f"/docs/images/{fname}",
                    "source": "verified_reference",
                }
            )

    live_state = None
    if live_state_path.exists():
        try:
            live_state = json.loads(live_state_path.read_text(encoding="utf-8"))
        except Exception:
            live_state = None

    exec_summary = None
    if summary_path.exists():
        try:
            exec_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            exec_summary = None

    ablation_live = None
    if ablation_path.exists():
        try:
            ablation_live = json.loads(ablation_path.read_text(encoding="utf-8"))
        except Exception:
            ablation_live = None

    top_targets_preview: List[Dict[str, str]] = []
    if targets_path.exists():
        try:
            with open(targets_path, "r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for idx, row in enumerate(reader):
                    if idx >= 10:
                        break
                    top_targets_preview.append(dict(row))
        except Exception:
            pass

    return {
        "dataset": dataset,
        "mode": "live" if (live_state or exec_summary or has_live_charts) else "verified_reference",
        "live_state": live_state,
        "executive_summary": exec_summary or VERIFIED_TELCO_BASELINE["executive_summary"],
        "ablation_live": ablation_live,
        "ablation_reference": VERIFIED_TELCO_BASELINE["ablation"],
        "charts": charts,
        "top_targets_preview": top_targets_preview,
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
            "id": "clv_monte_carlo",
            "title": "CLV Monte Carlo ROI Stress-Test",
            "takeaway": (
                "Identical xorshift64* retention portfolio simulation on Telco Top-10% targets: "
                "Python ThreadPoolExecutor stalls under the GIL while Rust Rayon fans out across all CPU cores with exact numerical parity."
            ),
            "python": _read_slice("python_engine/clv_engine.py", "def _simulate_mc_chunk(", 34),
            "rust": _read_slice("rust_engine/src/clv_engine.rs", "fn simulate_one_scenario(", 36),
        },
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
        raise RuntimeError(
            "Rust binary not built. Run: cargo build --release --manifest-path rust_engine/Cargo.toml"
        )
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
        return

    def _send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file_safe(self, base_dir: Path, rel: str, default_ct: Optional[str] = None) -> None:
        clean_rel = unquote(rel).lstrip("/")
        file_path = (base_dir / clean_rel).resolve()
        if not str(file_path).startswith(str(base_dir.resolve())) or not file_path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return
        ct = default_ct or mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
        data = file_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ct)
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
            self._send_file_safe(WEB_DIR, "index.html", "text/html; charset=utf-8")
            return
        if path == "/styles.css":
            self._send_file_safe(WEB_DIR, "styles.css", "text/css; charset=utf-8")
            return
        if path == "/app.js":
            self._send_file_safe(WEB_DIR, "app.js", "application/javascript; charset=utf-8")
            return
        if path.startswith("/docs/images/"):
            self._send_file_safe(DOCS_IMAGES_DIR, path[len("/docs/images/") :])
            return
        if path.startswith("/docs/charts/"):
            self._send_file_safe(DOCS_CHARTS_DIR, path[len("/docs/charts/") :])
            return
        if path.startswith("/outputs/"):
            self._send_file_safe(OUTPUTS_DIR, path[len("/outputs/") :])
            return
        if path == "/api/info":
            self._send_json(get_full_system_info())
            return
        if path == "/api/code":
            self._send_json({"comparisons": get_code_comparisons()})
            return
        if path == "/api/clv/pipeline":
            ds = qs.get("dataset", ["telco"])[0]
            if ds not in ("telco", "kkbox"):
                ds = "telco"
            self._send_json(get_clv_pipeline_status(ds))
            return
        if path == "/api/blackwell/status":
            bw_dir = OUTPUTS_DIR / "blackwell_training"
            clv_rep = None
            gpt_rep = None
            gpt500_rep = None
            qwen3b_rep = None
            for fname, target in (
                ("clv_training_report.json", "clv"),
                ("gpt_training_report.json", "gpt"),
                ("gpt_500m_report.json", "gpt500"),
                ("qwen3b_finetune_report.json", "qwen3b"),
            ):
                p = bw_dir / fname
                if p.exists():
                    try:
                        obj = json.loads(p.read_text(encoding="utf-8"))
                        if target == "clv":
                            clv_rep = obj
                        elif target == "gpt":
                            gpt_rep = obj
                        elif target == "gpt500":
                            gpt500_rep = obj
                        else:
                            qwen3b_rep = obj
                    except Exception:
                        pass
            clv_chart = bw_dir / "clv_blackwell_dashboard.png"
            gpt_chart = bw_dir / "gpt_blackwell_curves.png"
            gpt500_chart = bw_dir / "gpt_500m_curves.png"
            qwen3b_chart = bw_dir / "qwen3b_finetune_curves.png"
            self._send_json(
                {
                    "clv_report": clv_rep,
                    "gpt_report": gpt_rep,
                    "gpt500_report": gpt500_rep,
                    "qwen3b_report": qwen3b_rep,
                    "clv_chart_url": f"/outputs/blackwell_training/clv_blackwell_dashboard.png?t={int(clv_chart.stat().st_mtime)}"
                    if clv_chart.exists()
                    else None,
                    "gpt_chart_url": f"/outputs/blackwell_training/gpt_blackwell_curves.png?t={int(gpt_chart.stat().st_mtime)}"
                    if gpt_chart.exists()
                    else None,
                    "gpt500_chart_url": f"/outputs/blackwell_training/gpt_500m_curves.png?t={int(gpt500_chart.stat().st_mtime)}"
                    if gpt500_chart.exists()
                    else None,
                    "qwen3b_chart_url": f"/outputs/blackwell_training/qwen3b_finetune_curves.png?t={int(qwen3b_chart.stat().st_mtime)}"
                    if qwen3b_chart.exists()
                    else None,
                }
            )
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

    def _float_param(
        self, qs: Dict[str, List[str]], key: str, default: float, lo: float, hi: float
    ) -> float:
        try:
            val = float(qs.get(key, [str(default)])[0])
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

            if path == "/api/stream/clv-bench":
                scale = self._int_param(qs, "scale", 1, 1, 20)
                epochs = self._int_param(qs, "epochs", 80, 10, 300)
                discount_rate = self._float_param(qs, "discount_rate", 0.15, 0.01, 0.50)
                retention_lift = self._float_param(qs, "retention_lift", 0.40, 0.05, 0.90)
                mc_scenarios = self._int_param(qs, "mc_scenarios", 1500, 100, 10000)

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
                        "--csv", str(TELCO_CSV_PATH),
                        "--scale", str(scale),
                        "--epochs", str(epochs),
                        "--discount-rate", str(discount_rate),
                        "--retention-lift", str(retention_lift),
                        "--mc-scenarios", str(mc_scenarios),
                    ]
                    run_worker_stream(eng, "clv-bench", args, emit_sse, active_procs)

            elif path == "/api/stream/train-gpt":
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
    print(f"Py-Rust CLV & AI Studio Dashboard running at {url}")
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
        print("\nShutting down Studio dashboard server...")
    finally:
        server.server_close()
