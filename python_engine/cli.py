"""Python worker CLI emitting NDJSON events for orchestrator & dashboard."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict

from .bpe_rag import benchmark_vector_search, train_bpe_and_encode
from .clv_engine import run_clv_benchmark
from .hw_info import collect_hardware_info, get_peak_rss_mb
from .scratch_gpt import (
    DeterministicRng,
    ScratchGPT,
    build_vocab,
    encode_text,
    stress_matmul_and_attention,
)
from .torch_engine import stress_torch_gpu, train_and_eval_torch_gpt


def emit(event: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(event) + "\n")
    sys.stdout.flush()


def read_corpus(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def cmd_info(_args: argparse.Namespace) -> int:
    emit({"type": "ready", "engine": "python"})
    info = collect_hardware_info()
    emit({"type": "result", "engine": "python", "data": info, "peak_rss_mb": get_peak_rss_mb()})
    return 0


def cmd_train_gpt(args: argparse.Namespace) -> int:
    emit({"type": "ready", "engine": args.engine})
    corpus = read_corpus(args.corpus)

    if args.engine == "py_torch":
        t0 = time.perf_counter()
        res = train_and_eval_torch_gpt(
            corpus_text=corpus,
            embed_dim=args.embed_dim,
            num_heads=args.heads,
            block_size=args.block_size,
            n_layer=args.layers,
            batch_size=args.batch_size,
            steps=args.steps,
            lr=args.lr,
            seed=args.seed,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            on_progress=lambda p: emit({"type": "progress", "engine": "py_torch", **p}),
        )
        res["total_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        res["peak_rss_mb"] = get_peak_rss_mb()
        emit({"type": "result", "engine": "py_torch", "data": res})
        return 0

    # Pure Python ScratchGPT
    _, vocab = build_vocab(corpus)
    stoi = {ch: i for i, ch in enumerate(vocab)}
    data = encode_text(corpus, stoi)

    model = ScratchGPT(
        vocab=vocab,
        embed_dim=args.embed_dim,
        num_heads=args.heads,
        block_size=args.block_size,
        n_layer=args.layers,
        seed=args.seed,
    )
    rng = DeterministicRng(args.seed + 1)

    loss_history = []
    t_train0 = time.perf_counter()
    report_every = max(1, args.steps // 10)
    for step in range(1, args.steps + 1):
        loss = model.train_step(data, batch_size=args.batch_size, rng=rng, lr=args.lr)
        if step == 1 or step % report_every == 0 or step == args.steps:
            elapsed_ms = (time.perf_counter() - t_train0) * 1000.0
            entry = {
                "step": step,
                "loss": round(loss, 4),
                "elapsed_ms": round(elapsed_ms, 2),
            }
            loss_history.append(entry)
            emit({"type": "progress", "engine": "py_scratch", **entry})

    train_s = max(time.perf_counter() - t_train0, 1e-9)
    tokens_processed = args.steps * args.batch_size * args.block_size
    train_tok_s = tokens_processed / train_s

    if args.save_checkpoint:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_checkpoint)), exist_ok=True)
        model.save_checkpoint(args.save_checkpoint)

    generated, infer_tok_s = model.generate(
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=0.8,
        top_k=8,
        seed=args.seed + 99,
    )

    res = {
        "device": "cpu",
        "param_count": model.param_count(),
        "train_ms": round(train_s * 1000.0, 2),
        "train_tok_per_sec": round(train_tok_s, 1),
        "infer_ms": round((args.max_new_tokens / max(infer_tok_s, 1e-9)) * 1000.0, 2),
        "infer_tok_per_sec": round(infer_tok_s, 1),
        "initial_loss": loss_history[0]["loss"] if loss_history else 0.0,
        "final_loss": loss_history[-1]["loss"] if loss_history else 0.0,
        "loss_history": loss_history,
        "generated_text": generated,
        "checksum": model.checksum(),
        "peak_rss_mb": get_peak_rss_mb(),
    }
    emit({"type": "result", "engine": "py_scratch", "data": res})
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    emit({"type": "ready", "engine": "py_scratch"})
    if args.checkpoint and os.path.exists(args.checkpoint):
        model = ScratchGPT.load_checkpoint(args.checkpoint)
    else:
        corpus = read_corpus(args.corpus)
        _, vocab = build_vocab(corpus)
        stoi = {ch: i for i, ch in enumerate(vocab)}
        data = encode_text(corpus, stoi)
        model = ScratchGPT(
            vocab=vocab,
            embed_dim=args.embed_dim,
            num_heads=args.heads,
            block_size=args.block_size,
            n_layer=args.layers,
            seed=args.seed,
        )
        rng = DeterministicRng(args.seed + 1)
        for _ in range(args.quick_steps):
            model.train_step(data, batch_size=args.batch_size, rng=rng, lr=args.lr)

    tokens_out = []

    def on_tok(ch: str) -> None:
        tokens_out.append(ch)
        emit({"type": "token", "engine": "py_scratch", "token": ch})

    generated, infer_tok_s = model.generate(
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=0.8,
        top_k=8,
        seed=args.seed + 77,
        on_token=on_tok,
    )
    emit(
        {
            "type": "result",
            "engine": "py_scratch",
            "data": {
                "generated_text": generated,
                "infer_tok_per_sec": round(infer_tok_s, 1),
                "peak_rss_mb": get_peak_rss_mb(),
            },
        }
    )
    return 0


def cmd_stress_gpu(args: argparse.Namespace) -> int:
    emit({"type": "ready", "engine": args.engine})
    if args.engine == "py_torch":
        res = stress_torch_gpu(
            matrix_size=args.matrix_size,
            attn_batch=args.attn_batch,
            attn_heads=args.attn_heads,
            attn_seq=args.attn_seq,
            attn_dim=args.attn_dim,
            iters=args.iters,
            seed=args.seed,
        )
    else:
        res = stress_matmul_and_attention(
            matrix_size=args.matrix_size,
            attn_seq=args.attn_seq,
            attn_dim=args.attn_dim,
            iters=1,
            seed=args.seed,
        )
        res["device"] = "cpu"
    res["peak_rss_mb"] = get_peak_rss_mb()
    emit({"type": "result", "engine": args.engine, "data": res})
    return 0


def cmd_bpe_rag(args: argparse.Namespace) -> int:
    emit({"type": "ready", "engine": "py_scratch"})
    corpus = read_corpus(args.corpus)
    bpe_res = train_bpe_and_encode(
        corpus_text=corpus, merges=args.merges, repeat_encode=args.repeat_encode
    )
    rag_res = benchmark_vector_search(
        num_docs=args.num_docs,
        dim=args.vec_dim,
        num_queries=args.num_queries,
        top_k=args.top_k,
        threads=args.threads,
    )
    emit(
        {
            "type": "result",
            "engine": "py_scratch",
            "data": {
                "bpe": bpe_res,
                "rag": rag_res,
                "peak_rss_mb": get_peak_rss_mb(),
            },
        }
    )
    return 0


def cmd_clv_bench(args: argparse.Namespace) -> int:
    emit({"type": "ready", "engine": "py_scratch"})
    res = run_clv_benchmark(
        csv_path=args.csv,
        scale_factor=args.scale,
        epochs=args.epochs,
        discount_rate=args.discount_rate,
        retention_lift=args.retention_lift,
        mc_scenarios=args.mc_scenarios,
        threads=args.threads,
        seed=args.seed,
    )
    res["peak_rss_mb"] = get_peak_rss_mb()
    emit({"type": "result", "engine": "py_scratch", "data": res})
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Python AI Benchmark Worker CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info")

    tr = sub.add_parser("train-gpt")
    tr.add_argument("--engine", choices=["py_scratch", "py_torch"], default="py_scratch")
    tr.add_argument("--corpus", default="data/corpus.txt")
    tr.add_argument("--embed-dim", type=int, default=24)
    tr.add_argument("--heads", type=int, default=4)
    tr.add_argument("--block-size", type=int, default=24)
    tr.add_argument("--layers", type=int, default=1)
    tr.add_argument("--batch-size", type=int, default=4)
    tr.add_argument("--steps", type=int, default=30)
    tr.add_argument("--lr", type=float, default=3e-3)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--prompt", default="Neural ")
    tr.add_argument("--max-new-tokens", type=int, default=64)
    tr.add_argument("--save-checkpoint", default="")

    gen = sub.add_parser("generate")
    gen.add_argument("--corpus", default="data/corpus.txt")
    gen.add_argument("--checkpoint", default="")
    gen.add_argument("--embed-dim", type=int, default=24)
    gen.add_argument("--heads", type=int, default=4)
    gen.add_argument("--block-size", type=int, default=24)
    gen.add_argument("--layers", type=int, default=1)
    gen.add_argument("--batch-size", type=int, default=4)
    gen.add_argument("--quick-steps", type=int, default=15)
    gen.add_argument("--lr", type=float, default=3e-3)
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--prompt", default="Neural ")
    gen.add_argument("--max-new-tokens", type=int, default=64)

    st = sub.add_parser("stress-gpu")
    st.add_argument("--engine", choices=["py_scratch", "py_torch"], default="py_scratch")
    st.add_argument("--matrix-size", type=int, default=256)
    st.add_argument("--attn-batch", type=int, default=4)
    st.add_argument("--attn-heads", type=int, default=4)
    st.add_argument("--attn-seq", type=int, default=128)
    st.add_argument("--attn-dim", type=int, default=64)
    st.add_argument("--iters", type=int, default=3)
    st.add_argument("--seed", type=int, default=42)

    br = sub.add_parser("bpe-rag")
    br.add_argument("--corpus", default="data/corpus.txt")
    br.add_argument("--merges", type=int, default=120)
    br.add_argument("--repeat-encode", type=int, default=8)
    br.add_argument("--num-docs", type=int, default=3000)
    br.add_argument("--vec-dim", type=int, default=128)
    br.add_argument("--num-queries", type=int, default=20)
    br.add_argument("--top-k", type=int, default=5)
    br.add_argument("--threads", type=int, default=0)

    clv = sub.add_parser("clv-bench")
    clv.add_argument("--csv", default="data/raw/Telco-Customer-Churn.csv")
    clv.add_argument("--scale", type=int, default=1)
    clv.add_argument("--epochs", type=int, default=80)
    clv.add_argument("--discount-rate", type=float, default=0.15)
    clv.add_argument("--retention-lift", type=float, default=0.40)
    clv.add_argument("--mc-scenarios", type=int, default=1500)
    clv.add_argument("--threads", type=int, default=0)
    clv.add_argument("--seed", type=int, default=42)

    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.cmd == "info":
            return cmd_info(args)
        if args.cmd == "train-gpt":
            return cmd_train_gpt(args)
        if args.cmd == "generate":
            return cmd_generate(args)
        if args.cmd == "stress-gpu":
            return cmd_stress_gpu(args)
        if args.cmd == "bpe-rag":
            return cmd_bpe_rag(args)
        if args.cmd == "clv-bench":
            return cmd_clv_bench(args)
    except Exception as exc:
        emit({"type": "error", "engine": getattr(args, "engine", "python"), "message": str(exc)})
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
