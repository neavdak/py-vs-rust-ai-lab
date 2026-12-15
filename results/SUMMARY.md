# Benchmark Results Summary

Auto-generated from `results/*.json` by `scripts/run_research_suite.py`.

## Apple M1 Pro (8C, 16.0GB) + Apple M1 Pro Integrated GPU (Metal / MPS) (`apple_m1_pro`)

- **CPU:** Apple M1 Pro (8 cores) · **RAM:** 16.0 GB · **GPU:** Apple M1 Pro Integrated GPU (Metal / MPS) (`metal`)
- **Timestamp (UTC):** 2026-12-15T17:42:22+00:00 · **Trials per point:** 3

### Experiment 1: Mini-GPT (30 steps, median across trials)

| Engine | Device | Cold Start (ms) | Train (tok/s) | Infer (tok/s) | Final Loss | Peak RSS (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Pure Python | CPU | 46.21 | 1,160.5 | 149.5 | 2.984 | 23.97 |
| Rust Scratch (Rayon) | CPU | 5.76 | 316,831.7 | 27,581.7 | 2.984 | 8.20 |
| Rust + Candle | METAL | 5.68 | 65,785.1 | 1,725.2 | 4.261 | 38.66 |

### Experiment 2: Peak GEMM & Attention (Largest Tested Matrix)

| Engine | Device | Matrix N | GEMM (GFLOP/s) | Attn (GFLOP/s) |
| :--- | :--- | ---: | ---: | ---: |
| Pure Python | CPU | 1024 (projected) | 0.07 | 0.12 |
| Rust Scratch (Rayon) | CPU | 1024 | 145.88 | 48.62 |
| Rust + Candle | METAL | 1024 | 1,591.65 | 497.04 |
