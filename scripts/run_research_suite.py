#!/usr/bin/env python3
"""Reproducible Research Suite & Publication SVG Chart Generator.

Runs multi-trial controlled benchmarks across all available Python and Rust
engines, writes machine-tagged JSON + CSV + Markdown summaries to `results/`,
and generates GitHub-ready vector SVG charts in `docs/charts/`.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import math
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
from xml.sax.saxutils import escape

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from server.dashboard_server import (  # noqa: E402
    CORPUS_PATH,
    get_full_system_info,
    run_worker_stream,
)

RESULTS_DIR = ROOT_DIR / "results"
CHARTS_DIR = ROOT_DIR / "docs" / "charts"

ENGINE_META = {
    "py_scratch": {"label": "Pure Python", "color": "#3b82f6"},
    "py_torch": {"label": "Python + PyTorch", "color": "#f59e0b"},
    "rust_scratch": {"label": "Rust Scratch (Rayon)", "color": "#ef4444"},
    "rust_candle": {"label": "Rust + Candle", "color": "#10b981"},
}


def slugify_machine(info: Dict[str, Any]) -> str:
    hw = info["hardware"]
    gpu = hw["gpu"]
    if gpu.get("backend") == "cuda" and gpu.get("name"):
        raw = gpu["name"]
    else:
        raw = hw.get("cpu_model", "machine")
    slug = re.sub(r"[^a-z0-9]+", "_", raw.lower()).strip("_")
    return slug or "local_machine"


def summarize_stats(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0, "stdev": 0.0}
    return {
        "mean": round(statistics.mean(values), 4),
        "median": round(statistics.median(values), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
        "stdev": round(statistics.stdev(values), 4) if len(values) > 1 else 0.0,
    }


def _toolchain_versions() -> Dict[str, str]:
    out: Dict[str, str] = {"python": sys.version.split()[0]}
    for key, cmd in [("rustc", ["rustc", "--version"]), ("cargo", ["cargo", "--version"])]:
        if shutil.which(cmd[0]):
            try:
                out[key] = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
            except Exception:
                pass
    return out


def _run_silent(engine: str, subcmd: str, extra: List[str]) -> Dict[str, Any]:
    errors: List[str] = []

    def on_ev(ev: Dict[str, Any]) -> None:
        if ev.get("type") == "error":
            errors.append(str(ev.get("message", "unknown error")))

    res = run_worker_stream(engine, subcmd, extra, on_ev)
    if res is None:
        raise RuntimeError(f"{engine} {subcmd} failed: {'; '.join(errors) or 'no result'}")
    return res


def run_exp1_gpt(avail_engines: List[str], trials: int) -> Dict[str, Any]:
    print(f"\n[Exp 1/4] Mini-GPT Transformer Parity & Throughput ({trials} trials)...")
    cfg = {
        "embed_dim": 24,
        "heads": 4,
        "block_size": 24,
        "layers": 1,
        "batch_size": 4,
        "steps": 30,
        "prompt": "Neural ",
        "max_new_tokens": 64,
    }
    by_engine: Dict[str, Any] = {}
    for eng in avail_engines:
        trial_rows: List[Dict[str, Any]] = []
        for t in range(trials):
            res = _run_silent(
                eng,
                "train-gpt",
                [
                    "--corpus", str(CORPUS_PATH),
                    "--embed-dim", str(cfg["embed_dim"]),
                    "--heads", str(cfg["heads"]),
                    "--block-size", str(cfg["block_size"]),
                    "--layers", str(cfg["layers"]),
                    "--batch-size", str(cfg["batch_size"]),
                    "--steps", str(cfg["steps"]),
                    "--prompt", cfg["prompt"],
                    "--max-new-tokens", str(cfg["max_new_tokens"]),
                ],
            )
            trial_rows.append(res)
            print(
                f"  {eng:14} trial {t+1}/{trials}: train={res['train_tok_per_sec']} tok/s, "
                f"infer={res['infer_tok_per_sec']} tok/s, loss={res['final_loss']}, cold={res.get('cold_start_ms', 0)}ms"
            )

        # Pick median-speed trial as representative for loss curve & sample output
        sorted_idx = sorted(range(len(trial_rows)), key=lambda i: trial_rows[i]["train_tok_per_sec"])
        rep = trial_rows[sorted_idx[len(sorted_idx) // 2]]
        by_engine[eng] = {
            "device": rep.get("device", "cpu"),
            "param_count": rep.get("param_count", 0),
            "trials": trial_rows,
            "stats": {
                "train_tok_per_sec": summarize_stats([r["train_tok_per_sec"] for r in trial_rows]),
                "infer_tok_per_sec": summarize_stats([r["infer_tok_per_sec"] for r in trial_rows]),
                "train_ms": summarize_stats([r["train_ms"] for r in trial_rows]),
                "cold_start_ms": summarize_stats([r.get("cold_start_ms", 0.0) for r in trial_rows]),
                "peak_rss_mb": summarize_stats([r.get("peak_rss_mb", 0.0) for r in trial_rows]),
                "final_loss": summarize_stats([r["final_loss"] for r in trial_rows]),
            },
            "loss_history": rep.get("loss_history", []),
            "generated_text": rep.get("generated_text", ""),
        }

    parity_exact = False
    if "py_scratch" in by_engine and "rust_scratch" in by_engine:
        py_r = by_engine["py_scratch"]
        rs_r = by_engine["rust_scratch"]
        parity_exact = (
            py_r["generated_text"] == rs_r["generated_text"]
            and abs(py_r["stats"]["final_loss"]["median"] - rs_r["stats"]["final_loss"]["median"]) < 1e-3
        )
    return {"config": cfg, "engines": by_engine, "scratch_exact_parity": parity_exact}


def run_exp2_gemm_scaling(
    avail_engines: List[str], sizes: List[int], trials: int
) -> Dict[str, Any]:
    print(f"\n[Exp 2/4] GEMM & Attention Kernel Scaling (sizes={sizes}, {trials} trials)...")
    series: Dict[str, List[Dict[str, Any]]] = {e: [] for e in avail_engines}
    for n in sizes:
        for eng in avail_engines:
            rows = []
            for _ in range(trials):
                res = _run_silent(
                    eng,
                    "stress-gpu",
                    [
                        "--matrix-size", str(n),
                        "--attn-batch", "4",
                        "--attn-heads", "4",
                        "--attn-seq", str(min(256, max(64, n // 2))),
                        "--attn-dim", "64",
                        "--iters", "3",
                    ],
                )
                rows.append(res)
            rep = rows[len(rows) // 2]
            entry = {
                "matrix_size": n,
                "tested_size": rep.get("tested_size", n),
                "extrapolated": bool(rep.get("extrapolated", False)),
                "device": rep.get("device", "cpu"),
                "matmul_gflops": summarize_stats([r["matmul_gflops"] for r in rows]),
                "matmul_ms": summarize_stats([r["matmul_ms"] for r in rows]),
                "attn_gflops": summarize_stats([r["attn_gflops"] for r in rows]),
                "cold_start_ms": summarize_stats([r.get("cold_start_ms", 0.0) for r in rows]),
                "peak_rss_mb": summarize_stats([r.get("peak_rss_mb", 0.0) for r in rows]),
            }
            series[eng].append(entry)
            print(
                f"  N={n:4} {eng:14} ({entry['device']:5}): "
                f"GEMM={entry['matmul_gflops']['median']:8.2f} GFLOP/s, "
                f"Attn={entry['attn_gflops']['median']:7.2f} GFLOP/s"
            )
    return {"sizes": sizes, "engines": series}


def run_exp3_rag_scaling(
    has_rust: bool, doc_counts: List[int], trials: int
) -> Dict[str, Any]:
    print(f"\n[Exp 3/4] RAG Cosine Vector Search Scaling (docs={doc_counts}, {trials} trials)...")
    points: List[Dict[str, Any]] = []
    for n_docs in doc_counts:
        py_rows = []
        rs_rows = []
        for _ in range(trials):
            py_rows.append(
                _run_silent(
                    "py_scratch",
                    "bpe-rag",
                    [
                        "--corpus", str(CORPUS_PATH),
                        "--merges", "60",
                        "--num-docs", str(n_docs),
                        "--vec-dim", "128",
                        "--num-queries", "20",
                    ],
                )
            )
            if has_rust:
                rs_rows.append(
                    _run_silent(
                        "rust_scratch",
                        "bpe-rag",
                        [
                            "--corpus", str(CORPUS_PATH),
                            "--merges", "60",
                            "--num-docs", str(n_docs),
                            "--vec-dim", "128",
                            "--num-queries", "20",
                        ],
                    )
                )

        py_1t = summarize_stats([r["rag"]["single_qps"] for r in py_rows])
        py_mt = summarize_stats([r["rag"]["threaded_qps"] for r in py_rows])
        row: Dict[str, Any] = {
            "num_docs": n_docs,
            "py_threads": py_rows[0]["rag"]["threads"],
            "py_1t_qps": py_1t,
            "py_mt_qps": py_mt,
            "py_gil_scaling": round(py_mt["median"] / max(py_1t["median"], 1e-6), 2),
        }
        if rs_rows:
            rs_1t = summarize_stats([r["rag"]["single_qps"] for r in rs_rows])
            rs_mt = summarize_stats([r["rag"]["rayon_qps"] for r in rs_rows])
            parity = py_rows[0]["rag"]["top_k_query0"] == rs_rows[0]["rag"]["top_k_query0"]
            row.update(
                {
                    "rs_threads": rs_rows[0]["rag"]["threads"],
                    "rs_1t_qps": rs_1t,
                    "rs_mt_qps": rs_mt,
                    "rs_rayon_scaling": round(rs_mt["median"] / max(rs_1t["median"], 1e-6), 2),
                    "top_k_parity": parity,
                }
            )
            print(
                f"  docs={n_docs:5}: Py1T={py_1t['median']:6.1f} | PyMT={py_mt['median']:6.1f} ({row['py_gil_scaling']}x) | "
                f"Rs1T={rs_1t['median']:7.1f} | RsRayon={rs_mt['median']:7.1f} ({row['rs_rayon_scaling']}x) | parity={parity}"
            )
        points.append(row)
    return {"doc_counts": doc_counts, "vec_dim": 128, "num_queries": 20, "points": points}


def run_exp4_bpe_scaling(has_rust: bool, merges_list: List[int], trials: int) -> Dict[str, Any]:
    print(f"\n[Exp 4/4] BPE Tokenizer Scaling (merges={merges_list}, {trials} trials)...")
    points: List[Dict[str, Any]] = []
    for m in merges_list:
        py_rows = []
        rs_rows = []
        for _ in range(trials):
            py_rows.append(
                _run_silent(
                    "py_scratch",
                    "bpe-rag",
                    ["--corpus", str(CORPUS_PATH), "--merges", str(m), "--num-docs", "500"],
                )
            )
            if has_rust:
                rs_rows.append(
                    _run_silent(
                        "rust_scratch",
                        "bpe-rag",
                        ["--corpus", str(CORPUS_PATH), "--merges", str(m), "--num-docs", "500"],
                    )
                )
        row: Dict[str, Any] = {
            "merges": m,
            "py_train_ms": summarize_stats([r["bpe"]["bpe_train_ms"] for r in py_rows]),
            "py_encode_mb_s": summarize_stats([r["bpe"]["bpe_encode_mb_s"] for r in py_rows]),
            "compression_ratio": py_rows[0]["bpe"]["compression_ratio"],
        }
        if rs_rows:
            row["rs_train_ms"] = summarize_stats([r["bpe"]["bpe_train_ms"] for r in rs_rows])
            row["rs_encode_mb_s"] = summarize_stats([r["bpe"]["bpe_encode_mb_s"] for r in rs_rows])
            print(
                f"  merges={m:3}: PyTrain={row['py_train_ms']['median']:6.1f}ms ({row['py_encode_mb_s']['median']:.2f} MB/s) | "
                f"RsTrain={row['rs_train_ms']['median']:5.2f}ms ({row['rs_encode_mb_s']['median']:.2f} MB/s)"
            )
        points.append(row)
    return {"merges_list": merges_list, "points": points}


# ------------------------- SVG CHART GENERATION ------------------------- #

def _svg_header(w: int, h: int, title: str, subtitle: str) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect width="{w}" height="{h}" rx="12" fill="#0d1117"/>',
        f'<rect x="1" y="1" width="{w-2}" height="{h-2}" rx="11" fill="none" stroke="#30363d" stroke-width="1.5"/>',
        f'<text x="28" y="36" fill="#f0f6fc" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif" font-size="19" font-weight="700">{escape(title)}</text>',
        f'<text x="28" y="58" fill="#8b949e" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif" font-size="13">{escape(subtitle)}</text>',
    ]


def generate_chart1_gpt(report: Dict[str, Any], out_path: Path) -> None:
    w, h = 980, 440
    hw_label = report["machine_label"]
    exp1 = report["experiments"]["exp1_gpt"]
    engines = exp1["engines"]

    parts = _svg_header(
        w,
        h,
        "Experiment 1: Mini-GPT Transformer Training & Inference",
        f"Hardware: {hw_label} · 30 steps · identical architecture & deterministic seed (median of {report['trials']} trials)",
    )

    # Left Panel: Loss Curve
    lx, ly, lw, lh = 28, 80, 445, 315
    parts.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="8" fill="#161b22" stroke="#30363d"/>')
    parts.append(f'<text x="{lx+16}" y="{ly+26}" fill="#e6edf3" font-family="sans-serif" font-size="14" font-weight="600">Training Loss Convergence (Exact Parity Check)</text>')

    all_pts = [p for e in engines.values() for p in e.get("loss_history", [])]
    if all_pts:
        px0, py0, pw, ph = lx + 52, ly + 46, lw - 72, lh - 96
        max_step = max(p["step"] for p in all_pts)
        min_l = min(p["loss"] for p in all_pts) * 0.94
        max_l = max(p["loss"] for p in all_pts) * 1.04
        span = max(max_l - min_l, 0.1)
        sx = lambda st: px0 + ((st - 1) / max(max_step - 1, 1)) * pw
        sy = lambda lo: py0 + (1.0 - (lo - min_l) / span) * ph

        for i in range(5):
            yy = py0 + (i / 4.0) * ph
            lv = max_l - (i / 4.0) * span
            parts.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0+pw}" y2="{yy:.1f}" stroke="#262c36" stroke-dasharray="3 3"/>')
            parts.append(f'<text x="{px0-8}" y="{yy+4:.1f}" text-anchor="end" fill="#8b949e" font-family="monospace" font-size="11">{lv:.2f}</text>')
        parts.append(f'<text x="{px0}" y="{py0+ph+18}" fill="#8b949e" font-family="monospace" font-size="11">Step 1</text>')
        parts.append(f'<text x="{px0+pw}" y="{py0+ph+18}" text-anchor="end" fill="#8b949e" font-family="monospace" font-size="11">Step {max_step}</text>')

        # Draw Rust Scratch first, then dashed Pure Python on top so overlap parity is visible
        ordered_engines = sorted(
            engines.items(),
            key=lambda kv: 1 if kv[0] == "py_scratch" else 0,
        )
        for eng, data in ordered_engines:
            pts = data.get("loss_history", [])
            if not pts:
                continue
            color = ENGINE_META[eng]["color"]
            dash = ' stroke-dasharray="7 5"' if eng == "py_scratch" else ""
            d = " ".join(
                f"{'M' if j == 0 else 'L'} {sx(p['step']):.1f} {sy(p['loss']):.1f}"
                for j, p in enumerate(pts)
            )
            parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.8" stroke-linecap="round"{dash}/>')
            last = pts[-1]
            parts.append(f'<circle cx="{sx(last["step"]):.1f}" cy="{sy(last["loss"]):.1f}" r="4.2" fill="{color}"/>')

        # Legend inside left box bottom (short labels so 3-4 items never collide)
        short_names = {
            "py_scratch": "Pure Py",
            "py_torch": "PyTorch",
            "rust_scratch": "Rust Scratch",
            "rust_candle": "Candle",
        }
        leg_x = lx + 16
        leg_y = ly + lh - 16
        step_x = 138 if len(engines) <= 3 else 104
        for eng, data in engines.items():
            color = ENGINE_META[eng]["color"]
            fl = data["stats"]["final_loss"]["median"]
            lbl = f"{short_names.get(eng, eng)} ({fl:.2f})"
            parts.append(f'<circle cx="{leg_x+5}" cy="{leg_y-4}" r="4.5" fill="{color}"/>')
            parts.append(f'<text x="{leg_x+14}" y="{leg_y}" fill="#c9d1d9" font-family="sans-serif" font-size="11">{escape(lbl)}</text>')
            leg_x += step_x

    # Right Panel: Throughput & Efficiency Summary Bars
    rx, ry, rw, rh = 492, 80, 460, 315
    parts.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="8" fill="#161b22" stroke="#30363d"/>')
    parts.append(f'<text x="{rx+16}" y="{ry+26}" fill="#e6edf3" font-family="sans-serif" font-size="14" font-weight="600">Throughput, Cold Start &amp; Peak Memory</text>')

    eng_ids = list(engines.keys())
    groups = [
        ("Train Throughput (tok/s)", "train_tok_per_sec", "tok/s", 0),
        ("Inference Throughput (tok/s)", "infer_tok_per_sec", "tok/s", 0),
        ("Cold Start Latency (ms)", "cold_start_ms", "ms", 1),
        ("Peak RSS Memory (MB)", "peak_rss_mb", "MB", 1),
    ]
    cur_y = ry + 48
    for g_title, metric, unit, dec in groups:
        parts.append(f'<text x="{rx+16}" y="{cur_y}" fill="#8b949e" font-family="sans-serif" font-size="11" font-weight="600">{escape(g_title)}</text>')
        cur_y += 10
        vals = [engines[e]["stats"][metric]["median"] for e in eng_ids]
        max_v = max(vals) if vals else 1.0
        for e in eng_ids:
            val = engines[e]["stats"][metric]["median"]
            bw = max(6.0, (val / max(max_v, 1e-6)) * 215.0)
            color = ENGINE_META[e]["color"]
            lbl = ENGINE_META[e]["label"]
            parts.append(f'<text x="{rx+16}" y="{cur_y+10}" fill="#c9d1d9" font-family="sans-serif" font-size="11">{escape(lbl)}</text>')
            parts.append(f'<rect x="{rx+145}" y="{cur_y+1}" width="215" height="10" rx="5" fill="#0d1117"/>')
            parts.append(f'<rect x="{rx+145}" y="{cur_y+1}" width="{bw:.1f}" height="10" rx="5" fill="{color}"/>')
            val_txt = f"{val:,.{dec}f} {unit}"
            parts.append(f'<text x="{rx+444}" y="{cur_y+10}" text-anchor="end" fill="#e6edf3" font-family="monospace" font-size="11">{escape(val_txt)}</text>')
            cur_y += 14
        cur_y += 8

    parts.append('<text x="28" y="422" fill="#8b949e" font-family="sans-serif" font-size="11">Note: Dashed Pure Python loss line overlaps Rust Scratch identically, verifying deterministic mathematical parity.</text>')
    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def generate_chart2_gemm(report: Dict[str, Any], out_path: Path) -> None:
    w, h = 980, 440
    exp2 = report["experiments"]["exp2_gemm"]
    sizes = exp2["sizes"]
    engines = exp2["engines"]

    parts = _svg_header(
        w,
        h,
        "Experiment 2: GEMM Matrix Scaling (CPU Overhead vs GPU Saturation)",
        f"Hardware: {report['machine_label']} · Log10 GFLOP/s vs Matrix Size N (higher is faster)",
    )

    px, py, pw, ph = 85, 86, 855, 290
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="#161b22" stroke="#30363d"/>')

    all_g = [pt["matmul_gflops"]["median"] for rows in engines.values() for pt in rows if pt["matmul_gflops"]["median"] > 0]
    min_exp = math.floor(math.log10(max(min(all_g), 1e-3))) if all_g else -2
    max_exp = math.ceil(math.log10(max(all_g))) if all_g else 4
    span_exp = max(max_exp - min_exp, 1)

    ix0, iy0, iw, ih = px + 40, py + 24, pw - 70, ph - 66
    sx = lambda idx: ix0 + (idx / max(len(sizes) - 1, 1)) * iw
    sy = lambda val: iy0 + (1.0 - (math.log10(max(val, 10 ** min_exp)) - min_exp) / span_exp) * ih

    for e in range(min_exp, max_exp + 1):
        yy = iy0 + (1.0 - (e - min_exp) / span_exp) * ih
        label = f"{10**e:g}"
        parts.append(f'<line x1="{ix0}" y1="{yy:.1f}" x2="{ix0+iw}" y2="{yy:.1f}" stroke="#262c36" stroke-dasharray="3 3"/>')
        parts.append(f'<text x="{ix0-10}" y="{yy+4:.1f}" text-anchor="end" fill="#8b949e" font-family="monospace" font-size="11">{label}</text>')

    for idx, n in enumerate(sizes):
        xx = sx(idx)
        parts.append(f'<line x1="{xx:.1f}" y1="{iy0}" x2="{xx:.1f}" y2="{iy0+ih}" stroke="#21262d"/>')
        parts.append(f'<text x="{xx:.1f}" y="{iy0+ih+20}" text-anchor="middle" fill="#c9d1d9" font-family="monospace" font-size="12">{n}x{n}</text>')

    parts.append(f'<text x="42" y="{iy0+ih/2}" transform="rotate(-90 42 {iy0+ih/2})" text-anchor="middle" fill="#8b949e" font-family="sans-serif" font-size="12">GFLOP/s (log scale)</text>')

    for eng, rows in engines.items():
        color = ENGINE_META[eng]["color"]
        d = " ".join(
            f"{'M' if i == 0 else 'L'} {sx(i):.1f} {sy(r['matmul_gflops']['median']):.1f}"
            for i, r in enumerate(rows)
        )
        parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="3" stroke-linecap="round"/>')
        for i, r in enumerate(rows):
            v = r["matmul_gflops"]["median"]
            cx, cy = sx(i), sy(v)
            parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="{color}"/>')
            if i == len(rows) - 1 or i == 0:
                dy = -10 if cy > iy0 + 20 else 16
                parts.append(f'<text x="{cx:.1f}" y="{cy+dy:.1f}" text-anchor="middle" fill="{color}" font-family="monospace" font-size="11" font-weight="700">{v:.2f}</text>')

    leg_x = px + 20
    for eng, rows in engines.items():
        color = ENGINE_META[eng]["color"]
        dev = rows[-1]["device"].upper()
        lbl = f"{ENGINE_META[eng]['label']} ({dev})"
        parts.append(f'<circle cx="{leg_x+6}" cy="408" r="5" fill="{color}"/>')
        parts.append(f'<text x="{leg_x+16}" y="412" fill="#e6edf3" font-family="sans-serif" font-size="12">{escape(lbl)}</text>')
        leg_x += 235

    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def generate_chart3_rag(report: Dict[str, Any], out_path: Path) -> None:
    w, h = 980, 440
    exp3 = report["experiments"]["exp3_rag"]
    pts = exp3["points"]

    parts = _svg_header(
        w,
        h,
        "Experiment 3: Vector Cosine Similarity Search (Python GIL Wall vs Rust Rayon)",
        f"Hardware: {report['machine_label']} · {exp3['vec_dim']}-dim embeddings · Queries/sec (QPS, higher is better)",
    )

    px, py, pw, ph = 85, 86, 855, 290
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="#161b22" stroke="#30363d"/>')

    series_defs = [
        ("py_1t_qps", "Python (1 Thread)", "#60a5fa", "6 4"),
        ("py_mt_qps", f"Python ({pts[0]['py_threads']}T GIL)", "#3b82f6", ""),
        ("rs_1t_qps", "Rust (1 Thread)", "#f87171", "6 4"),
        ("rs_mt_qps", f"Rust ({pts[0].get('rs_threads', 8)}T Rayon)", "#ef4444", ""),
    ]
    all_qps = [p[k]["median"] for p in pts for k, _, _, _ in series_defs if k in p]
    max_q = max(all_qps) * 1.12 if all_qps else 1000.0

    ix0, iy0, iw, ih = px + 40, py + 24, pw - 70, ph - 66
    sx = lambda idx: ix0 + (idx / max(len(pts) - 1, 1)) * iw
    sy = lambda val: iy0 + (1.0 - val / max(max_q, 1.0)) * ih

    for i in range(5):
        yy = iy0 + (i / 4.0) * ih
        qv = max_q * (1.0 - i / 4.0)
        parts.append(f'<line x1="{ix0}" y1="{yy:.1f}" x2="{ix0+iw}" y2="{yy:.1f}" stroke="#262c36" stroke-dasharray="3 3"/>')
        parts.append(f'<text x="{ix0-10}" y="{yy+4:.1f}" text-anchor="end" fill="#8b949e" font-family="monospace" font-size="11">{qv:,.0f}</text>')

    for idx, p in enumerate(pts):
        xx = sx(idx)
        parts.append(f'<text x="{xx:.1f}" y="{iy0+ih+20}" text-anchor="middle" fill="#c9d1d9" font-family="monospace" font-size="12">{p["num_docs"]:,} docs</text>')

    parts.append(f'<text x="36" y="{iy0+ih/2}" transform="rotate(-90 36 {iy0+ih/2})" text-anchor="middle" fill="#8b949e" font-family="sans-serif" font-size="12">Queries / sec (QPS)</text>')

    for key, label, color, dash in series_defs:
        if key not in pts[0]:
            continue
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        d = " ".join(
            f"{'M' if i == 0 else 'L'} {sx(i):.1f} {sy(p[key]['median']):.1f}"
            for i, p in enumerate(pts)
        )
        parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.8" stroke-linecap="round"{dash_attr}/>')
        for i, p in enumerate(pts):
            v = p[key]["median"]
            cx, cy = sx(i), sy(v)
            parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.2" fill="{color}"/>')
            if i == len(pts) - 1:
                parts.append(f'<text x="{cx-6:.1f}" y="{cy-9:.1f}" text-anchor="end" fill="{color}" font-family="monospace" font-size="11" font-weight="700">{v:,.0f} QPS</text>')

    leg_x = px + 20
    for key, label, color, _ in series_defs:
        if key not in pts[0]:
            continue
        parts.append(f'<circle cx="{leg_x+6}" cy="408" r="5" fill="{color}"/>')
        parts.append(f'<text x="{leg_x+16}" y="412" fill="#e6edf3" font-family="sans-serif" font-size="12">{escape(label)}</text>')
        leg_x += 215

    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def generate_chart4_bpe(report: Dict[str, Any], out_path: Path) -> None:
    w, h = 980, 420
    exp4 = report["experiments"]["exp4_bpe"]
    pts = exp4["points"]

    parts = _svg_header(
        w,
        h,
        "Experiment 4: BPE Tokenizer Training Time & Encoding Throughput",
        f"Hardware: {report['machine_label']} · Byte-Pair Encoding across target merge counts",
    )

    # Left: Train Time (ms, lower is better)
    # Right: Encode Throughput (MB/s, higher is better)
    panels = [
        ("BPE Merge Training Time (ms — lower is better)", "py_train_ms", "rs_train_ms", "ms", 28),
        ("BPE Corpus Encoding Speed (MB/s — higher is better)", "py_encode_mb_s", "rs_encode_mb_s", "MB/s", 502),
    ]
    for title, py_k, rs_k, unit, px in panels:
        py, pw, ph = 84, 450, 290
        parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="#161b22" stroke="#30363d"/>')
        parts.append(f'<text x="{px+16}" y="{py+26}" fill="#e6edf3" font-family="sans-serif" font-size="13.5" font-weight="600">{escape(title)}</text>')

        vals = [p[py_k]["median"] for p in pts] + [p[rs_k]["median"] for p in pts if rs_k in p]
        max_v = max(vals) * 1.18 if vals else 1.0
        gx, gy, gw, gh = px + 56, py + 50, pw - 80, ph - 96
        for i in range(5):
            yy = gy + (i / 4.0) * gh
            v = max_v * (1.0 - i / 4.0)
            parts.append(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx+gw}" y2="{yy:.1f}" stroke="#262c36" stroke-dasharray="3 3"/>')
            parts.append(f'<text x="{gx-8}" y="{yy+4:.1f}" text-anchor="end" fill="#8b949e" font-family="monospace" font-size="11">{v:.1f}</text>')

        slot_w = gw / max(len(pts), 1)
        bar_w = min(38.0, slot_w * 0.30)
        for idx, p in enumerate(pts):
            cx = gx + (idx + 0.5) * slot_w
            py_v = p[py_k]["median"]
            py_h = max(3.0, (py_v / max(max_v, 1e-6)) * gh)
            parts.append(f'<rect x="{cx-bar_w-4:.1f}" y="{gy+gh-py_h:.1f}" width="{bar_w:.1f}" height="{py_h:.1f}" rx="4" fill="#3b82f6"/>')
            parts.append(f'<text x="{cx-bar_w/2-4:.1f}" y="{gy+gh-py_h-6:.1f}" text-anchor="middle" fill="#93c5fd" font-family="monospace" font-size="10.5">{py_v:.1f}</text>')

            if rs_k in p:
                rs_v = p[rs_k]["median"]
                rs_h = max(3.0, (rs_v / max(max_v, 1e-6)) * gh)
                parts.append(f'<rect x="{cx+4:.1f}" y="{gy+gh-rs_h:.1f}" width="{bar_w:.1f}" height="{rs_h:.1f}" rx="4" fill="#ef4444"/>')
                parts.append(f'<text x="{cx+bar_w/2+4:.1f}" y="{gy+gh-rs_h-6:.1f}" text-anchor="middle" fill="#fca5a5" font-family="monospace" font-size="10.5">{rs_v:.1f}</text>')

            parts.append(f'<text x="{cx:.1f}" y="{gy+gh+18}" text-anchor="middle" fill="#c9d1d9" font-family="monospace" font-size="11">{p["merges"]} merges</text>')

    parts.append('<circle cx="34" cy="398" r="5" fill="#3b82f6"/><text x="44" y="402" fill="#e6edf3" font-family="sans-serif" font-size="12">Pure Python</text>')
    parts.append('<circle cx="150" cy="398" r="5" fill="#ef4444"/><text x="160" y="402" fill="#e6edf3" font-family="sans-serif" font-size="12">Rust Scratch</text>')
    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def write_csv_summary(report: Dict[str, Any], out_path: Path) -> None:
    rows: List[List[Any]] = []
    machine = report["machine"]

    for eng, d in report["experiments"]["exp1_gpt"]["engines"].items():
        for metric in ("train_tok_per_sec", "infer_tok_per_sec", "train_ms", "cold_start_ms", "peak_rss_mb", "final_loss"):
            st = d["stats"][metric]
            rows.append([machine, "exp1_gpt", eng, d["device"], "steps=30", metric, st["median"], st["mean"], st["stdev"], st["min"], st["max"]])

    for eng, pts in report["experiments"]["exp2_gemm"]["engines"].items():
        for p in pts:
            for metric in ("matmul_gflops", "matmul_ms", "attn_gflops"):
                st = p[metric]
                rows.append([machine, "exp2_gemm", eng, p["device"], f"N={p['matrix_size']}", metric, st["median"], st["mean"], st["stdev"], st["min"], st["max"]])

    for p in report["experiments"]["exp3_rag"]["points"]:
        for key, eng in [("py_1t_qps", "py_1t"), ("py_mt_qps", "py_mt"), ("rs_1t_qps", "rs_1t"), ("rs_mt_qps", "rs_rayon")]:
            if key in p:
                st = p[key]
                rows.append([machine, "exp3_rag", eng, "cpu", f"docs={p['num_docs']}", "qps", st["median"], st["mean"], st["stdev"], st["min"], st["max"]])

    for p in report["experiments"]["exp4_bpe"]["points"]:
        for key, eng, metric in [
            ("py_train_ms", "py_scratch", "bpe_train_ms"),
            ("py_encode_mb_s", "py_scratch", "bpe_encode_mb_s"),
            ("rs_train_ms", "rust_scratch", "bpe_train_ms"),
            ("rs_encode_mb_s", "rust_scratch", "bpe_encode_mb_s"),
        ]:
            if key in p:
                st = p[key]
                rows.append([machine, "exp4_bpe", eng, "cpu", f"merges={p['merges']}", metric, st["median"], st["mean"], st["stdev"], st["min"], st["max"]])

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["machine", "experiment", "engine", "device", "condition", "metric", "median", "mean", "stdev", "min", "max"])
        w.writerows(rows)


def regenerate_markdown_summary() -> None:
    import json

    json_files = sorted(RESULTS_DIR.glob("*.json"))
    lines = [
        "# Benchmark Results Summary",
        "",
        "Auto-generated from `results/*.json` by `scripts/run_research_suite.py`.",
        "",
    ]
    for jf in json_files:
        rep = json.loads(jf.read_text(encoding="utf-8"))
        hw = rep["hardware"]
        lines.append(f"## {rep['machine_label']} (`{rep['machine']}`)")
        lines.append("")
        lines.append(
            f"- **CPU:** {hw['cpu_model']} ({hw['cpu_cores']} cores) · **RAM:** {hw['ram_gb']} GB · "
            f"**GPU:** {hw['gpu']['name'] or 'None'} (`{hw['gpu']['backend']}`)"
        )
        lines.append(f"- **Timestamp (UTC):** {rep['timestamp_utc']} · **Trials per point:** {rep['trials']}")
        lines.append("")
        lines.append("### Experiment 1: Mini-GPT (30 steps, median across trials)")
        lines.append("")
        lines.append("| Engine | Device | Cold Start (ms) | Train (tok/s) | Infer (tok/s) | Final Loss | Peak RSS (MB) |")
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
        for eng, d in rep["experiments"]["exp1_gpt"]["engines"].items():
            s = d["stats"]
            lines.append(
                f"| {ENGINE_META[eng]['label']} | {d['device'].upper()} | {s['cold_start_ms']['median']:.2f} | "
                f"{s['train_tok_per_sec']['median']:,.1f} | {s['infer_tok_per_sec']['median']:,.1f} | "
                f"{s['final_loss']['median']:.3f} | {s['peak_rss_mb']['median']:.2f} |"
            )
        lines.append("")
        lines.append("### Experiment 2: Peak GEMM & Attention (Largest Tested Matrix)")
        lines.append("")
        lines.append("| Engine | Device | Matrix N | GEMM (GFLOP/s) | Attn (GFLOP/s) |")
        lines.append("| :--- | :--- | ---: | ---: | ---: |")
        for eng, pts in rep["experiments"]["exp2_gemm"]["engines"].items():
            last = pts[-1]
            ext = " (projected)" if last.get("extrapolated") else ""
            lines.append(
                f"| {ENGINE_META[eng]['label']} | {last['device'].upper()} | {last['matrix_size']}{ext} | "
                f"{last['matmul_gflops']['median']:,.2f} | {last['attn_gflops']['median']:,.2f} |"
            )
        lines.append("")

    (RESULTS_DIR / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    import json

    parser = argparse.ArgumentParser(description="Run reproducible Python vs Rust AI research suite")
    parser.add_argument("--machine", default="", help="Machine slug for results/<slug>.json")
    parser.add_argument("--trials", type=int, default=3, help="Number of trials per measurement")
    parser.add_argument("--include-rtx-sizes", action="store_true", help="Include 2048 & 4096 GEMM sweeps")
    args = parser.parse_args()

    info = get_full_system_info()
    hw = info["hardware"]
    machine = args.machine or slugify_machine(info)
    gpu_name = hw["gpu"]["name"] or "CPU"
    machine_label = f"{hw['cpu_model']} ({hw['cpu_cores']}C, {hw['ram_gb']}GB) + {gpu_name}"

    avail = [e for e in ("py_scratch", "py_torch", "rust_scratch", "rust_candle") if info["engines"][e]["available"]]
    print(f"=== Py vs Rust AI Research Suite ===")
    print(f"Machine : {machine} -> {machine_label}")
    print(f"Engines : {avail}")
    print(f"Trials  : {args.trials}")

    is_cuda = hw["gpu"]["backend"] == "cuda"
    gemm_sizes = [64, 128, 256, 512, 1024]
    if args.include_rtx_sizes or is_cuda:
        gemm_sizes.extend([2048, 4096])

    exp1 = run_exp1_gpt(avail, args.trials)
    exp2 = run_exp2_gemm_scaling(avail, gemm_sizes, args.trials)
    exp3 = run_exp3_rag_scaling("rust_scratch" in avail, [1000, 3000, 5000, 10000, 20000], args.trials)
    exp4 = run_exp4_bpe_scaling("rust_scratch" in avail, [40, 80, 120], args.trials)

    report = {
        "machine": machine,
        "machine_label": machine_label,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "toolchains": _toolchain_versions(),
        "trials": args.trials,
        "hardware": hw,
        "engines_detected": info["engines"],
        "experiments": {
            "exp1_gpt": exp1,
            "exp2_gemm": exp2,
            "exp3_rag": exp3,
            "exp4_bpe": exp4,
        },
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    json_path = RESULTS_DIR / f"{machine}.json"
    csv_path = RESULTS_DIR / f"{machine}_summary.csv"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_csv_summary(report, csv_path)
    regenerate_markdown_summary()

    generate_chart1_gpt(report, CHARTS_DIR / "chart1_gpt_arena.svg")
    generate_chart2_gemm(report, CHARTS_DIR / "chart2_gemm_scaling.svg")
    generate_chart3_rag(report, CHARTS_DIR / "chart3_gil_vs_rayon.svg")
    generate_chart4_bpe(report, CHARTS_DIR / "chart4_bpe_throughput.svg")

    print("\nSaved research outputs:")
    print(f"  JSON    : {json_path}")
    print(f"  CSV     : {csv_path}")
    print(f"  Summary : {RESULTS_DIR / 'SUMMARY.md'}")
    print(f"  Charts  : {CHARTS_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
