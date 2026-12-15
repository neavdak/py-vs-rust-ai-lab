# Py vs Rust AI Lab

> **Empirical AI Systems Research & Live Showcase** comparing **Pure Python**, **Python + PyTorch (CUDA/MPS)**, **Rust + Rayon (CPU)**, and **Rust + Candle (CUDA/Metal GPU)** across identical Transformer math, GPU matrix/attention kernels, BPE tokenization, and concurrent vector search.

📄 **Read the full study:** [RESEARCH.md](RESEARCH.md) · 📊 **Raw multi-trial data:** [results/SUMMARY.md](results/SUMMARY.md) · 🚀 **Live Dashboard:** `python3 run.py serve`

---

## Headline Research Outcomes (Apple M1 Pro, 3-Trial Medians)

| Benchmark | Pure Python (CPU) | Rust Scratch (CPU + Rayon) | Rust + Candle (Metal GPU) | Outcome |
| :--- | ---: | ---: | ---: | :--- |
| **Mini-GPT Train (30 steps)** | `1,160.5 tok/s` | **`316,831.7 tok/s`** | `65,785.1 tok/s` | **273.0× faster** in Rust (exact loss parity `2.9842`) |
| **Mini-GPT Inference** | `149.5 tok/s` | **`27,581.7 tok/s`** | `1,725.2 tok/s` | **184.5× faster** decoding in Rust |
| **Cold Start & Peak RSS** | `46.21 ms` · `23.97 MB` | **`5.76 ms`** · **`8.20 MB`** | **`5.68 ms`** · `38.66 MB` | **8.0× faster** startup · **2.9× less RAM** |
| **GEMM (`1024 × 1024`)** | `0.07 GFLOP/s` | `145.88 GFLOP/s` | **`1,591.65 GFLOP/s`** | **10.9×** GPU over Rust CPU (**24,411×** over pure Py) |
| **RAG Search (`20K` docs, 8T)** | `13.6 QPS` (`1.05×` GIL) | **`1,437.3 QPS`** (`2.25×` Rayon) | — | **105.4× faster** than threaded Python (exact Top-K) |
| **BPE Encoding (`120` merges)** | `0.25 MB/s` | **`13.45 MB/s`** | — | **54.2× faster** encoding (`12.8×` faster training) |

<p align="center">
  <img src="docs/charts/chart1_gpt_arena.svg" alt="Experiment 1: Mini-GPT Training and Inference" width="100%" />
</p>

<p align="center">
  <img src="docs/charts/chart2_gemm_scaling.svg" alt="Experiment 2: GEMM Matrix Scaling CPU vs GPU" width="100%" />
</p>

More charts & analysis in **[RESEARCH.md](RESEARCH.md)** ([GIL vs Rayon](docs/charts/chart3_gil_vs_rayon.svg) · [BPE Tokenizer](docs/charts/chart4_bpe_throughput.svg)).

---

## Architecture: Four Engines, One Fair Protocol

1. **Pure Python (`python_engine/scratch_gpt.py`, `bpe_rag.py`)** — Zero dependencies. Reveals interpreter overhead, `PyFloat` heap boxing, and the Global Interpreter Lock (GIL).
2. **Python + PyTorch (`python_engine/torch_engine.py`)** — Optional GPU/CPU engine (`CUDA` on your RTX 4000 PC, `MPS` on Apple Silicon). Shows how Python delegates heavy tensor ops to compiled C++/CUDA kernels.
3. **Rust Scratch + Rayon (`rust_engine/src/scratch_gpt.rs`, `bpe_rag.rs`)** — Exact same math, PRNG (`xorshift64*`), and checkpoints compiled to native code with contiguous `f32` slices and Rayon multi-core parallelism.
4. **Rust + Candle (`rust_engine/src/candle_engine.rs`)** — Hugging Face's native Rust ML framework running on **CUDA** (NVIDIA RTX 4000), **Metal** (Apple Silicon), or CPU with `device.synchronize()` timing.

---

## Quickstart

### 1. Run Immediately (Zero Pip Dependencies Required)
```bash
# Check detected hardware & engines
python3 run.py info

# Launch the interactive offline Web Dashboard (http://127.0.0.1:8765)
python3 run.py serve

# Run the full CLI benchmark suite
python3 run.py bench

# Reproduce the full multi-trial research study & regenerate SVG charts
python3 scripts/run_research_suite.py --trials 3
```

### 2. Platform GPU Setup
- **macOS (Apple Silicon Metal GPU):**
  ```bash
  ./scripts/setup_mac.sh
  ```
- **College PC with NVIDIA RTX 4000 (Windows PowerShell):**
  ```powershell
  .\scripts\setup_rtx4000.ps1
  python scripts\run_research_suite.py --machine nvidia_rtx4000 --trials 3
  ```
- **College PC with NVIDIA RTX 4000 (Linux):**
  ```bash
  chmod +x scripts/setup_rtx4000.sh && ./scripts/setup_rtx4000.sh
  .venv/bin/python scripts/run_research_suite.py --machine nvidia_rtx4000 --trials 3
  ```

> **Note:** Running `run_research_suite.py` on your college RTX 4000 PC automatically detects CUDA, unlocks the `2048×2048` and `4096×4096` GEMM sweeps, writes `results/nvidia_rtx4000.json` + CSV, and updates `results/SUMMARY.md` alongside the Apple M1 Pro baseline!

---

## Repository Structure

```text
py-vs-rust-ai-lab/
├── RESEARCH.md                 # Full empirical technical report with charts & tables
├── README.md                   # Project overview, headline results & quickstart
├── LICENSE                     # MIT License
├── run.py                      # Unified CLI & web dashboard launcher
├── data/corpus.txt             # Self-contained AI & systems training corpus
├── python_engine/              # Pure Python + optional PyTorch engines
├── rust_engine/                # Rust Scratch (Rayon) + Candle (CUDA/Metal/CPU)
├── server/dashboard_server.py  # Stdlib HTTP + SSE streaming server
├── web/                        # Zero-CDN offline interactive dashboard
├── scripts/
│   ├── run_research_suite.py   # Multi-trial benchmark & SVG chart generator
│   ├── setup_rtx4000.ps1       # Windows RTX 4000 setup
│   ├── setup_rtx4000.sh        # Linux RTX 4000 setup
│   └── setup_mac.sh            # macOS Metal setup
├── results/                    # Committed JSON, CSV, and SUMMARY.md results
└── docs/charts/                # Committed GitHub-ready vector SVG charts
```

---

## 3-Minute Live Showcase Script (College RTX 4000 PC)

1. **Launch `python run.py serve`** and highlight the top Hardware Bar showing the RTX 4000 GPU and all 4 green engine pills.
2. **Tab 1 — Mini-GPT Arena:** Click **Race Engines**. Pure Python steps slowly while Rust Scratch finishes in milliseconds with the exact same loss curve (`2.984`) and output text.
3. **Tab 2 — RTX 4000 Kernel Lab:** Run `Tiny (256×256)` to show Python/PyTorch dispatch overhead, then switch to **`RTX 4000 Beast (4096×4096)`** to show PyTorch CUDA and Rust Candle CUDA both saturating Tensor Cores—while Rust keeps cold start & host RAM dramatically lower.
4. **Tab 3 — BPE & RAG Concurrency:** Show Python frozen at `~1.0×` by the GIL across 8+ threads while Rust Rayon scales linearly with exact Top-K parity.
5. **Tab 4 — Side-by-Side Code:** Contrast the live `.py` and `.rs` files running under the hood.
