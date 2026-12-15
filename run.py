#!/usr/bin/env python3
"""Unified CLI & Web Dashboard launcher for Py vs Rust AI Lab."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from server.dashboard_server import (  # noqa: E402
    CKPT_DIR,
    CORPUS_PATH,
    get_full_system_info,
    run_worker_stream,
    serve_dashboard,
)


def _banner(title: str) -> None:
    print(f"\n=== {title} ===")


def cmd_info(_args: argparse.Namespace) -> int:
    info = get_full_system_info()
    hw = info["hardware"]
    gpu = hw["gpu"]
    _banner("Hardware & Runtime Environment")
    print(f"OS / Arch   : {hw['os']} ({hw['arch']})")
    print(f"CPU         : {hw['cpu_model']} ({hw['cpu_cores']} cores)")
    print(f"System RAM  : {hw['ram_gb']} GB")
    print(f"GPU         : {gpu['name'] or 'None'} [backend={gpu['backend']}]")
    print(f"Recommended : {info['recommended_preset']} preset")
    _banner("AI Engines Status")
    for eng_id, meta in info["engines"].items():
        status = "READY" if meta["available"] else "SKIPPED"
        print(f"  [{status:7}] {meta['label']:22} ({eng_id:12}) -> {meta['detail']}")
    return 0


def _collect_engines(raw: str | None, info: Dict[str, Any], default: List[str]) -> List[str]:
    if raw:
        chosen = [e.strip() for e in raw.split(",") if e.strip()]
    else:
        chosen = default
    return chosen


def cmd_train(args: argparse.Namespace) -> int:
    info = get_full_system_info()
    preset = info["presets"]["gpt"].get(args.preset, info["presets"]["gpt"]["laptop"])
    steps = args.steps or preset["steps"]
    engines = _collect_engines(
        args.engines, info, ["py_scratch", "py_torch", "rust_scratch", "rust_candle"]
    )

    _banner(f"Mini-GPT Arena ({args.preset} preset, steps={steps})")
    results: Dict[str, Dict[str, Any]] = {}
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    for eng in engines:
        meta = info["engines"].get(eng)
        if not meta or not meta["available"]:
            print(f"- {eng}: skipped ({meta['detail'] if meta else 'unknown engine'})")
            continue
        extra = [
            "--corpus", str(CORPUS_PATH),
            "--embed-dim", str(preset["embed_dim"]),
            "--heads", str(preset["heads"]),
            "--block-size", str(preset["block_size"]),
            "--layers", str(preset["layers"]),
            "--batch-size", str(preset["batch_size"]),
            "--steps", str(steps),
            "--prompt", args.prompt,
            "--max-new-tokens", str(preset["max_new_tokens"]),
        ]
        if eng in ("py_scratch", "rust_scratch"):
            extra.extend(["--save-checkpoint", str(CKPT_DIR / f"{eng}.json")])

        def on_ev(ev: Dict[str, Any]) -> None:
            if ev.get("type") == "error":
                print(f"  [error:{eng}] {ev.get('message')}")

        res = run_worker_stream(eng, "train-gpt", extra, on_ev)
        if res is not None:
            results[eng] = res

    if not results:
        print("No engines ran.")
        return 1

    print(
        f"\n{'Engine':14} {'Dev':6} {'Cold(ms)':>9} {'Train(ms)':>10} "
        f"{'Train tok/s':>12} {'Infer tok/s':>12} {'Loss':>12} {'RSS(MB)':>9}"
    )
    print("-" * 92)
    for eng, r in results.items():
        loss_str = f"{r['initial_loss']:.2f}->{r['final_loss']:.2f}"
        print(
            f"{eng:14} {r['device']:6} {r.get('cold_start_ms', 0):>9.2f} {r['train_ms']:>10.2f} "
            f"{r['train_tok_per_sec']:>12.1f} {r['infer_tok_per_sec']:>12.1f} "
            f"{loss_str:>12} {r.get('peak_rss_mb', 0):>9.2f}"
        )

    if "py_scratch" in results and "rust_scratch" in results:
        py_ms = max(results["py_scratch"]["train_ms"], 1e-6)
        rs_ms = max(results["rust_scratch"]["train_ms"], 1e-6)
        print(f"\nPure Scratch Speedup (Rust vs Python): {py_ms / rs_ms:.1f}x faster training")

    print("\nSample Generations:")
    for eng, r in results.items():
        snippet = repr(r.get("generated_text", "")[:70])
        print(f"  {eng:14}: {snippet}")
    return 0


def cmd_stress(args: argparse.Namespace) -> int:
    info = get_full_system_info()
    cfg = info["presets"]["stress"].get(args.preset, info["presets"]["stress"]["tiny"])
    engines = _collect_engines(
        args.engines, info, ["py_scratch", "py_torch", "rust_scratch", "rust_candle"]
    )
    _banner(f"Kernel Lab ({cfg['label']})")
    results: Dict[str, Dict[str, Any]] = {}

    for eng in engines:
        meta = info["engines"].get(eng)
        if not meta or not meta["available"]:
            print(f"- {eng}: skipped ({meta['detail'] if meta else 'unknown'})")
            continue
        extra = [
            "--matrix-size", str(cfg["matrix_size"]),
            "--attn-batch", str(cfg["attn_batch"]),
            "--attn-heads", str(cfg["attn_heads"]),
            "--attn-seq", str(cfg["attn_seq"]),
            "--attn-dim", str(cfg["attn_dim"]),
            "--iters", str(cfg["iters"]),
        ]
        res = run_worker_stream(
            eng,
            "stress-gpu",
            extra,
            lambda ev: print(f"  [err:{eng}] {ev.get('message')}") if ev.get("type") == "error" else None,
        )
        if res is not None:
            results[eng] = res

    print(
        f"\n{'Engine':14} {'Dev':6} {'Cold(ms)':>9} {'MatMul(ms)':>11} "
        f"{'MM GFLOP/s':>11} {'Attn(ms)':>10} {'Attn GFLOP/s':>13} {'RSS(MB)':>9}"
    )
    print("-" * 92)
    for eng, r in results.items():
        ext = "*" if r.get("extrapolated") else ""
        print(
            f"{eng:14} {r['device']:6} {r.get('cold_start_ms', 0):>9.2f} "
            f"{str(r['matmul_ms']) + ext:>11} {r['matmul_gflops']:>11.2f} "
            f"{str(r['attn_ms']) + ext:>10} {r['attn_gflops']:>13.2f} {r.get('peak_rss_mb', 0):>9.2f}"
        )
    if any(r.get("extrapolated") for r in results.values()):
        print("* Pure CPU fallback capped matrix size and projected time cleanly for live demo safety.")
    return 0


def cmd_bpe_rag(args: argparse.Namespace) -> int:
    info = get_full_system_info()
    _banner(f"BPE Tokenizer ({args.merges} merges) & RAG Vector Search ({args.num_docs} docs)")
    results: Dict[str, Dict[str, Any]] = {}
    for eng in ["py_scratch", "rust_scratch"]:
        meta = info["engines"].get(eng)
        if not meta or not meta["available"]:
            print(f"- {eng}: skipped")
            continue
        extra = [
            "--corpus", str(CORPUS_PATH),
            "--merges", str(args.merges),
            "--num-docs", str(args.num_docs),
            "--vec-dim", str(args.vec_dim),
            "--num-queries", str(args.num_queries),
        ]
        res = run_worker_stream(eng, "bpe-rag", extra, lambda _ev: None)
        if res is not None:
            results[eng] = res

    if "py_scratch" in results and "rust_scratch" in results:
        py_b, rs_b = results["py_scratch"]["bpe"], results["rust_scratch"]["bpe"]
        py_r, rs_r = results["py_scratch"]["rag"], results["rust_scratch"]["rag"]
        print(
            f"\nBPE Train+Encode : Python={py_b['bpe_train_ms']}ms / {py_b['bpe_encode_mb_s']} MB/s | "
            f"Rust={rs_b['bpe_train_ms']}ms / {rs_b['bpe_encode_mb_s']} MB/s "
            f"({py_b['bpe_train_ms'] / max(rs_b['bpe_train_ms'], 1e-6):.1f}x train speedup)"
        )
        print(
            f"Vector Search    : Python 1T={py_r['single_qps']} QPS | Python {py_r['threads']}T(GIL)={py_r['threaded_qps']} QPS ({py_r['gil_scaling']}x)"
        )
        print(
            f"                   Rust 1T={rs_r['single_qps']} QPS | Rust {rs_r['threads']}T(Rayon)={rs_r['rayon_qps']} QPS ({rs_r['rayon_scaling']}x)"
        )
        match = py_r["top_k_query0"] == rs_r["top_k_query0"]
        print(f"Top-K Parity     : match={match} (top5={rs_r['top_k_query0']})")
    else:
        print(json.dumps(results, indent=2))
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    info = get_full_system_info()
    _banner(f"Autoregressive Generation (prompt={args.prompt!r})")
    for eng in ["py_scratch", "rust_scratch"]:
        if not info["engines"].get(eng, {}).get("available"):
            continue
        ckpt = CKPT_DIR / f"{eng}.json"
        extra = [
            "--corpus", str(CORPUS_PATH),
            "--prompt", args.prompt,
            "--max-new-tokens", str(args.max_new_tokens),
        ]
        if ckpt.exists():
            extra.extend(["--checkpoint", str(ckpt)])
        res = run_worker_stream(eng, "generate", extra, lambda _ev: None)
        if res:
            print(
                f"{eng:14} ({res.get('infer_tok_per_sec', 0):>7.1f} tok/s, "
                f"cold={res.get('cold_start_ms', 0):.1f}ms): {res.get('generated_text')!r}"
            )
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    cmd_info(args)
    ns_train = argparse.Namespace(preset="laptop", steps=20, prompt="Neural ", engines=None)
    cmd_train(ns_train)
    ns_stress = argparse.Namespace(preset=args.preset, engines=None)
    cmd_stress(ns_stress)
    ns_bpe = argparse.Namespace(merges=80, num_docs=2000, vec_dim=128, num_queries=20)
    cmd_bpe_rag(ns_bpe)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Py vs Rust AI Lab Orchestrator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="Show hardware & engine status")

    tr = sub.add_parser("train", help="Race Mini-GPT training & inference across engines")
    tr.add_argument("--preset", choices=["laptop", "rtx4000"], default="laptop")
    tr.add_argument("--steps", type=int, default=0)
    tr.add_argument("--prompt", default="Neural ")
    tr.add_argument("--engines", default="")

    gen = sub.add_parser("generate", help="Stream autoregressive text generation")
    gen.add_argument("--prompt", default="Rust and Python ")
    gen.add_argument("--max-new-tokens", type=int, default=64)

    st = sub.add_parser("stress", help="Run GPU/CPU MatMul & Attention Kernel Lab")
    st.add_argument("--preset", choices=["tiny", "medium", "rtx4000"], default="medium")
    st.add_argument("--engines", default="")

    br = sub.add_parser("bpe-rag", help="Run BPE Tokenizer & Vector Search GIL vs Rayon benchmark")
    br.add_argument("--merges", type=int, default=100)
    br.add_argument("--num-docs", type=int, default=10000)
    br.add_argument("--vec-dim", type=int, default=128)
    br.add_argument("--num-queries", type=int, default=20)

    bn = sub.add_parser("bench", help="Run full CLI benchmark suite")
    bn.add_argument("--preset", choices=["tiny", "medium", "rtx4000"], default="tiny")

    sv = sub.add_parser("serve", help="Start interactive web dashboard")
    sv.add_argument("--port", type=int, default=8765)
    sv.add_argument("--no-browser", action="store_true")

    args = parser.parse_args()
    if args.cmd == "info":
        return cmd_info(args)
    if args.cmd == "train":
        return cmd_train(args)
    if args.cmd == "generate":
        return cmd_generate(args)
    if args.cmd == "stress":
        return cmd_stress(args)
    if args.cmd == "bpe-rag":
        return cmd_bpe_rag(args)
    if args.cmd == "bench":
        return cmd_bench(args)
    if args.cmd == "serve":
        serve_dashboard(port=args.port, open_browser=not args.no_browser)
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
