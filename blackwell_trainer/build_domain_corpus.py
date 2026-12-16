"""Build a clean, structured Project & Domain Training Corpus for the 500M Blackwell GPT."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = ROOT_DIR.parent
OUT_CORPUS = ROOT_DIR / "data" / "project_domain_corpus.txt"


def build_project_domain_corpus(out_path: Path = OUT_CORPUS) -> Tuple[Path, int, int]:
    """Collect studio docs, research studies, CLV strategy docs, and Python/Rust source into one UTF-8 corpus."""
    sources: List[Tuple[str, Path]] = [
        ("ai_systems_corpus", ROOT_DIR / "data" / "corpus.txt"),
        ("studio_readme", ROOT_DIR / "README.md"),
        ("studio_architecture", ROOT_DIR / "ARCHITECTURE.md"),
        ("ai_lab_research_study", ROOT_DIR / "RESEARCH.md"),
        ("ai_lab_benchmark_summary", ROOT_DIR / "results" / "SUMMARY.md"),
        (
            "clv_churn_strategy_readme",
            WORKSPACE_DIR
            / "1.-Customer-Lifetime-Value--CLV----Churn-Prevention-Strategy"
            / "README.md",
        ),
        ("unified_cli_run_py", ROOT_DIR / "run.py"),
        ("dashboard_server_py", ROOT_DIR / "server" / "dashboard_server.py"),
    ]

    for folder, glob_pat in [
        (ROOT_DIR / "python_engine", "*.py"),
        (ROOT_DIR / "rust_engine" / "src", "*.rs"),
        (ROOT_DIR / "clv_pipeline" / "src", "*.py"),
        (ROOT_DIR / "blackwell_trainer", "*.py"),
    ]:
        if folder.exists():
            for p in sorted(folder.glob(glob_pat)):
                rel = p.relative_to(ROOT_DIR).as_posix()
                sources.append((rel, p))

    blocks: List[str] = []
    seen: set[Path] = set()
    for tag, path in sources:
        if not path.exists() or path.resolve() in seen:
            continue
        seen.add(path.resolve())
        try:
            content = path.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            continue
        if content:
            blocks.append(f"### DOCUMENT: {tag}\n{content}\n")

    # Add curated Q&A and executive domain knowledge pairs to reinforce coherent summaries
    qa_block = """### DOCUMENT: domain_qa_knowledge
Q: What is Py-Rust CLV & AI Studio?
A: Py-Rust CLV & AI Studio is a unified AI systems benchmarking and customer retention intelligence platform combining Py vs Rust AI Lab with the Customer Lifetime Value (CLV) & Churn Prevention Strategy pipeline on NVIDIA RTX PRO 4000 Blackwell (24 GB GDDR7 VRAM, 24-Core CPU, 64 GB RAM).

Q: Why does Rust Rayon outperform multi-threaded Pure Python on RAG vector search and Monte Carlo CLV simulations?
A: CPython's Global Interpreter Lock (GIL) serializes Python bytecode across threads, yielding ~1.0x scaling even on 16+ cores. Rust compiles directly to native machine code over contiguous f32/f64 slices and uses Rayon work-stealing across all CPU cores with zero data races, delivering 50x-270x speedups with bit-exact deterministic parity.

Q: How does the CLV & Churn Prevention Strategy prioritize retention budgets?
A: Instead of offering blanket discounts or ranking by churn probability alone, the system multiplies Platt-calibrated next-month churn probability by predicted 12-month CLV to compute Expected Revenue at Risk, segments accounts into a median-split 2x2 CLV-vs-Risk matrix, simulates 5%-50% ROI curves, and maps per-customer SHAP drivers to automated CRM playbooks (payment friction fixes, targeted price relief, contract upgrades, and VIP lifecycle check-ins).

Q: What architecture powers the 500M-parameter Blackwell GPT model?
A: BlackwellGPT500M has 500,825,600 parameters across 25 Pre-Norm Transformer blocks, hidden dimension 1280, 16 Flash/SDPA attention heads, 5120-wide GELU MLP, weight-tied 6144 embeddings, native bfloat16 Tensor Core mixed precision, TF32, fused CUDA AdamW, and per-block activation checkpointing fitting comfortably inside 24 GB GDDR7 VRAM.
"""
    blocks.append(qa_block)

    full_text = "\n\n".join(blocks)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(full_text, encoding="utf-8")
    return out_path, len(blocks), len(full_text.encode("utf-8"))


if __name__ == "__main__":
    p, n_docs, n_bytes = build_project_domain_corpus()
    print(f"Built domain corpus: {p} ({n_docs} documents, {n_bytes:,} bytes)")
