#!/usr/bin/env python3
"""Unified CLI & Web Studio launcher for Py-Rust CLV & AI Studio.

Combines:
  1. Py vs Rust AI Lab (Mini-GPT Arena, RTX 4000 Kernel Lab, BPE/RAG GIL vs Rayon)
  2. Customer Lifetime Value (CLV) & Churn Prevention Strategy (5-Stage Deep Pipeline)
  3. Cross-Project CLV & Churn Python vs Rust + Rayon Benchmark Engine (`clv-bench`)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from server.dashboard_server import (  # noqa: E402
    CKPT_DIR,
    CORPUS_PATH,
    TELCO_CSV_PATH,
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
    print(f"GPU         : {gpu['name'] or 'None'} [backend={gpu['backend']}, vram={gpu.get('vram_gb')} GB]")
    print(f"Telco Data  : {'READY' if info['telco_ready'] else 'MISSING'} ({TELCO_CSV_PATH.name})")
    print(f"Recommended : {info['recommended_preset']} preset")
    _banner("Unified Studio Engines & Pipelines")
    for eng_id, meta in info["engines"].items():
        status = "READY" if meta["available"] else "SKIPPED"
        print(f"  [{status:7}] {meta['label']:20} ({eng_id:12}) -> {meta['detail']}")
    return 0


def _collect_engines(raw: str | None, default: List[str]) -> List[str]:
    if raw:
        return [e.strip() for e in raw.split(",") if e.strip()]
    return default


def cmd_clv_bench(args: argparse.Namespace) -> int:
    info = get_full_system_info()
    _banner(
        f"CLV & Churn Python vs Rust Arena (scale={args.scale}x, epochs={args.epochs}, "
        f"discount={args.discount_rate:.0%}, lift={args.retention_lift:.0%}, MC={args.mc_scenarios})"
    )
    results: Dict[str, Dict[str, Any]] = {}
    for eng in ["py_scratch", "rust_scratch"]:
        meta = info["engines"].get(eng)
        if not meta or not meta["available"]:
            print(f"- {eng}: skipped ({meta['detail'] if meta else 'unavailable'})")
            continue
        extra = [
            "--csv", str(TELCO_CSV_PATH),
            "--scale", str(args.scale),
            "--epochs", str(args.epochs),
            "--discount-rate", str(args.discount_rate),
            "--retention-lift", str(args.retention_lift),
            "--mc-scenarios", str(args.mc_scenarios),
        ]
        res = run_worker_stream(
            eng,
            "clv-bench",
            extra,
            lambda ev: print(f"  [err:{eng}] {ev.get('message')}") if ev.get("type") == "error" else None,
        )
        if res is not None:
            results[eng] = res

    if not results:
        print("No CLV benchmark engines ran.")
        return 1

    print(
        f"\n{'Engine':14} {'Rows':>7} {'ETL(ms)':>9} {'Train(ms)':>10} {'Score(ms)':>10} "
        f"{'MC 1T/MT(ms)':>14} {'ROC-AUC':>8} {'Top10 Net':>11} {'RSS(MB)':>8}"
    )
    print("-" * 102)
    for eng, r in results.items():
        mc = r["monte_carlo"]
        mc_str = f"{mc['single_ms']:.1f}/{mc['parallel_ms']:.1f}"
        net = r["top_10pct_value_risk"]["net_revenue_saved"]
        print(
            f"{eng:14} {r['accounts_total']:>7} {r['etl_ms']:>9.2f} {r['train_ms']:>10.2f} "
            f"{r['score_ms']:>10.2f} {mc_str:>14} {r['roc_auc']:>8.4f} {net:>11.2f} "
            f"{r.get('peak_rss_mb', 0):>8.1f}"
        )

    sample = results.get("rust_scratch") or results.get("py_scratch")
    if sample:
        mc = sample["monte_carlo"]
        top_v = sample["top_10pct_value_risk"]
        top_c = sample["top_10pct_churn_only"]
        print(
            f"\nBusiness Decision Summary ({sample['accounts_test']} test accounts, Mean 12m CLV = {sample['mean_clv_12m']:.2f}):"
        )
        print(
            f"  Top 10% Value-at-Risk Net Saved : {top_v['net_revenue_saved']:,.2f} "
            f"(vs {top_c['net_revenue_saved']:,.2f} ranking by churn prob alone)"
        )
        print(
            f"  Optimal Targeting Depth         : {sample['optimal_targeting_pct']}% "
            f"-> Net Saved {sample['optimal_net_revenue_saved']:,.2f}"
        )
        print(
            f"  Monte Carlo Risk ({mc['scenarios']} runs)   : Mean={mc['mean_net_saved']:,.2f} | "
            f"P5 VaR={mc['p5_var']:,.2f} | P95={mc['p95_upside']:,.2f} | Prob(+ROI)={mc['prob_positive_roi']}%"
        )

    if "py_scratch" in results and "rust_scratch" in results:
        py_r, rs_r = results["py_scratch"], results["rust_scratch"]
        sp_total = py_r["total_ms"] / max(rs_r["total_ms"], 1e-6)
        sp_mc = rs_r["monte_carlo"]["parallel_scen_per_sec"] / max(
            py_r["monte_carlo"]["parallel_scen_per_sec"], 1e-6
        )
        auc_match = abs(py_r["roc_auc"] - rs_r["roc_auc"]) < 1e-3
        mc_match = abs(py_r["monte_carlo"]["checksum"] - rs_r["monte_carlo"]["checksum"]) < 1.0
        print(
            f"\nRust vs Python CLV Speedup : {sp_total:.1f}x end-to-end | {sp_mc:.1f}x Monte Carlo MT "
            f"(Parity: AUC={auc_match}, MC_Checksum={mc_match})"
        )
    return 0


def cmd_clv_pipeline(extra_args: List[str]) -> int:
    script = ROOT_DIR / "clv_pipeline" / "run_pipeline.py"
    cmd = [sys.executable, str(script), *extra_args]
    return subprocess.call(cmd, cwd=str(ROOT_DIR))


def cmd_train_blackwell(args: argparse.Namespace) -> int:
    from blackwell_trainer.clv_multitask import train_blackwell_clv_multitask
    from blackwell_trainer.gpt_blackwell import train_blackwell_gpt
    from blackwell_trainer.hw_profile import configure_blackwell_runtime

    hw = configure_blackwell_runtime()
    _banner(
        f"Blackwell RTX PRO 4000 Model Training Suite "
        f"[{hw['device_name']} | {hw['precision']} | {hw['vram_total_gb']} GB VRAM | {hw['cpu_cores']}C CPU]"
    )

    if args.target in ("all", "clv"):
        _banner(f"1. Multi-Task CLV + Churn Hybrid Net (epochs={args.clv_epochs}, batch={args.clv_batch})")

        def on_clv(ev: Dict[str, Any]) -> None:
            if ev["epoch"] == 1 or ev["epoch"] % 5 == 0 or ev["epoch"] == args.clv_epochs:
                print(
                    f"  Epoch {ev['epoch']:3d}/{args.clv_epochs} | "
                    f"train_loss={ev['train_loss']:.4f} | val_loss={ev['val_loss']:.4f} | "
                    f"val_AUC={ev['val_auc']:.4f} | val_CLV_MAE=Rs.{ev['val_clv_mae']:.2f}"
                )

        clv_rep = train_blackwell_clv_multitask(
            epochs=args.clv_epochs,
            batch_size=args.clv_batch,
            on_progress=on_clv,
        )
        print(
            f"\n  Trained {clv_rep['param_count']:,} params in {clv_rep['train_seconds']}s "
            f"({clv_rep['samples_per_sec']:,.0f} samples/s, peak VRAM={clv_rep['peak_vram_mb']} MB)"
        )
        print(
            f"  12m CLV Head : R2={clv_rep['clv_regression']['r2']} | "
            f"MAE={clv_rep['clv_regression']['mae']} | RMSE={clv_rep['clv_regression']['rmse']}"
        )
        print("\n  3-Way Ablation (Test Set):")
        for row in clv_rep["ablation"]:
            print(
                f"    {row['model']:52} | AUC={row['roc_auc']:.4f} | PR-AUC={row['pr_auc']:.4f} | "
                f"P@10%={row['precision_at_10pct']*100:5.1f}% | Brier={row['brier_score']:.4f} | {row['train_ms']:.0f}ms"
            )
        roi = clv_rep["business_roi"]
        print(
            f"  Business ROI : Top-10% Net Saved = {roi['top_10pct_value_risk']['net_saved']:,.2f} | "
            f"Optimal {roi['optimal_pct']}% = {roi['optimal_net_saved']:,.2f}"
        )
        print(f"  Saved        : {clv_rep['checkpoint']} & {clv_rep['chart']}")

    if args.target in ("all", "gpt"):
        _banner(f"2. Blackwell-Scaled GPT Transformer (preset={args.gpt_preset})")

        def on_gpt(ev: Dict[str, Any]) -> None:
            print(
                f"  Step {ev['step']:3d} | train_loss={ev['train_loss']:.4f} | "
                f"val_loss={ev['val_loss']:.4f} | ppl={ev['perplexity']:6.2f} | "
                f"{ev['tok_per_sec']:,.0f} tok/s"
            )

        gpt_rep = train_blackwell_gpt(
            preset=args.gpt_preset,
            steps=args.gpt_steps,
            on_progress=on_gpt,
        )
        print(
            f"\n  Trained {gpt_rep['param_count']:,} params ({gpt_rep['total_tokens']:,} tokens) in "
            f"{gpt_rep['train_seconds']}s -> {gpt_rep['train_tok_per_sec']:,.0f} tok/s "
            f"({gpt_rep['achieved_tflops']} TFLOP/s, peak VRAM={gpt_rep['peak_vram_mb']} MB)"
        )
        print(f"  Inference    : {gpt_rep['infer_tok_per_sec']:,.1f} tok/s | Final Val PPL={gpt_rep['final_perplexity']}")
        for g in gpt_rep["generations"]:
            print(f"  Prompt {g['prompt']!r} -> {g['completion'][:90]!r}")
        print(f"  Saved        : {gpt_rep['checkpoint']} & {gpt_rep['chart']}")

    return 0


def cmd_train(args: argparse.Namespace) -> int:
    info = get_full_system_info()
    preset = info["presets"]["gpt"].get(args.preset, info["presets"]["gpt"]["laptop"])
    steps = args.steps or preset["steps"]
    engines = _collect_engines(
        args.engines, ["py_scratch", "py_torch", "rust_scratch", "rust_candle"]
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

        res = run_worker_stream(
            eng,
            "train-gpt",
            extra,
            lambda ev: print(f"  [error:{eng}] {ev.get('message')}") if ev.get("type") == "error" else None,
        )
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
    return 0


def cmd_stress(args: argparse.Namespace) -> int:
    info = get_full_system_info()
    cfg = info["presets"]["stress"].get(args.preset, info["presets"]["stress"]["tiny"])
    engines = _collect_engines(
        args.engines, ["py_scratch", "py_torch", "rust_scratch", "rust_candle"]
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
            f"Rust={rs_b['bpe_train_ms']}ms / {rs_b['bpe_encode_mb_s']} MB/s"
        )
        print(
            f"Vector Search    : Python 1T={py_r['single_qps']} QPS | Python {py_r['threads']}T(GIL)={py_r['threaded_qps']} QPS ({py_r['gil_scaling']}x)"
        )
        print(
            f"                   Rust 1T={rs_r['single_qps']} QPS | Rust {rs_r['threads']}T(Rayon)={rs_r['rayon_qps']} QPS ({rs_r['rayon_scaling']}x)"
        )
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
    cmd_clv_bench(
        argparse.Namespace(
            scale=1, epochs=60, discount_rate=0.15, retention_lift=0.40, mc_scenarios=600
        )
    )
    cmd_train(argparse.Namespace(preset="laptop", steps=15, prompt="Neural ", engines=None))
    cmd_stress(argparse.Namespace(preset=args.preset, engines=None))
    cmd_bpe_rag(argparse.Namespace(merges=60, num_docs=1500, vec_dim=128, num_queries=12))
    return 0


def main() -> int:
    if len(sys.argv) >= 2 and sys.argv[1] == "clv-pipeline":
        return cmd_clv_pipeline(sys.argv[2:])

    parser = argparse.ArgumentParser(description="Py-Rust CLV & AI Studio Unified Orchestrator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="Show hardware, AI Lab engines & CLV stack status")

    clv = sub.add_parser("clv-bench", help="Race Python vs Rust on Telco CLV, Churn & Monte Carlo ROI")
    clv.add_argument("--scale", type=int, default=1)
    clv.add_argument("--epochs", type=int, default=80)
    clv.add_argument("--discount-rate", type=float, default=0.15)
    clv.add_argument("--retention-lift", type=float, default=0.40)
    clv.add_argument("--mc-scenarios", type=int, default=1500)

    sub.add_parser("clv-pipeline", help="Run the 5-stage Deep Learning CLV pipeline (forwards all flags)")

    bw = sub.add_parser("train-blackwell", help="Run RTX PRO 4000 Blackwell GPU trainers (CLV Multi-Task + Scaled GPT)")
    bw.add_argument("--target", choices=["all", "clv", "gpt"], default="all")
    bw.add_argument("--clv-epochs", type=int, default=35)
    bw.add_argument("--clv-batch", type=int, default=512)
    bw.add_argument("--gpt-preset", choices=["blackwell_fast", "blackwell_pro", "blackwell_xl"], default="blackwell_fast")
    bw.add_argument("--gpt-steps", type=int, default=0)

    g500 = sub.add_parser("train-500m", help="Train the 500.8M-parameter Blackwell GPT Transformer (24 GB VRAM)")
    g500.add_argument("--corpus", type=str, default=None)
    g500.add_argument("--steps", type=int, default=1000)
    g500.add_argument("--seq-len", type=int, default=512)
    g500.add_argument("--micro-batch", type=int, default=8)
    g500.add_argument("--grad-accum", type=int, default=4)
    g500.add_argument("--lr", type=float, default=2.5e-4)
    g500.add_argument("--save-every", type=int, default=250)
    g500.add_argument("--no-save", action="store_true")

    c500 = sub.add_parser("chat-500m", help="Generate text from the trained 500.8M Blackwell GPT checkpoint")
    c500.add_argument("--prompt", type=str, default="Q: What is Py-Rust CLV & AI Studio?\nA:")
    c500.add_argument("--max-new-tokens", type=int, default=200)
    c500.add_argument("--temperature", type=float, default=0.7)

    fq = sub.add_parser("finetune-qwen3b", help="Rust-first 24-core SFT synthesis + Qwen2.5-3B Blackwell bf16 LoRA fine-tuning")
    fq.add_argument("--epochs", type=int, default=2)
    fq.add_argument("--seq-len", type=int, default=1024)
    fq.add_argument("--batch-size", type=int, default=4)
    fq.add_argument("--grad-accum", type=int, default=4)
    fq.add_argument("--lora-r", type=int, default=32)
    fq.add_argument("--max-examples", type=int, default=4000)

    cq = sub.add_parser("chat-qwen3b", help="Query your fine-tuned Qwen2.5-3B CLV & Systems Copilot")
    cq.add_argument("--prompt", type=str, default="Why does ranking retention targets by Expected Revenue at Risk beat Churn Probability alone?")
    cq.add_argument("--max-new-tokens", type=int, default=256)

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

    bn = sub.add_parser("bench", help="Run full combined CLI benchmark suite")
    bn.add_argument("--preset", choices=["tiny", "medium", "rtx4000"], default="tiny")

    sv = sub.add_parser("serve", help="Start unified interactive web studio")
    sv.add_argument("--port", type=int, default=8765)
    sv.add_argument("--no-browser", action="store_true")

    args = parser.parse_args()
    if args.cmd == "info":
        return cmd_info(args)
    if args.cmd == "clv-bench":
        return cmd_clv_bench(args)
    if args.cmd == "train-blackwell":
        return cmd_train_blackwell(args)
    if args.cmd == "train-500m":
        from blackwell_trainer.gpt_500m_blackwell import train_gpt_500m

        train_gpt_500m(
            corpus_path=args.corpus,
            steps=args.steps,
            seq_len=args.seq_len,
            micro_batch=args.micro_batch,
            grad_accum=args.grad_accum,
            lr=args.lr,
            save_every=args.save_every,
            save_checkpoint=not args.no_save,
        )
        return 0
    if args.cmd == "chat-500m":
        from blackwell_trainer.gpt_500m_blackwell import run_prompt_500m

        run_prompt_500m(
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
        return 0
    if args.cmd == "finetune-qwen3b":
        from blackwell_trainer.finetune_qwen3b import finetune_qwen3b_blackwell

        sft_path = ROOT_DIR / "data" / "rust_sft_dataset.jsonl"
        run_worker_stream(
            "rust_scratch",
            "prepare-sft",
            ["--csv", str(TELCO_CSV_PATH), "--out-jsonl", str(sft_path), "--max-examples", str(args.max_examples)],
            lambda ev: print(f"  [rust:sft] {ev.get('data', ev.get('message', ''))}") if ev.get("type") in ("result", "error") else None,
        )
        finetune_qwen3b_blackwell(
            sft_jsonl=str(sft_path),
            epochs=args.epochs,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lora_r=args.lora_r,
        )
        return 0
    if args.cmd == "chat-qwen3b":
        from blackwell_trainer.finetune_qwen3b import chat_qwen3b

        chat_qwen3b(prompt=args.prompt, max_new_tokens=args.max_new_tokens)
        return 0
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
