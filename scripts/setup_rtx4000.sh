#!/usr/bin/env bash
set -euo pipefail

echo "=== Py vs Rust AI Lab — Linux RTX 4000 Setup ==="

command -v python3 >/dev/null 2>&1 || { echo "python3 is required"; exit 1; }
command -v cargo >/dev/null 2>&1 || { echo "cargo is required (install via https://rustup.rs)"; exit 1; }

echo ""
echo "[1/4] Checking NVIDIA GPU..."
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
  echo "Warning: nvidia-smi not found."
fi

echo ""
echo "[2/4] Setting up Python venv + PyTorch CUDA (cu124)..."
if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cu124

echo ""
echo "[3/4] Building Rust Engine..."
if command -v nvcc >/dev/null 2>&1; then
  echo "CUDA Toolkit (nvcc) detected — building Rust with --features cuda"
  cargo build --release --manifest-path rust_engine/Cargo.toml --features cuda
else
  echo "Warning: nvcc not found — building Rust with default CPU Candle fallback."
  cargo build --release --manifest-path rust_engine/Cargo.toml
fi

echo ""
echo "[4/4] Verifying setup..."
.venv/bin/python run.py info
echo ""
echo "Ready! Launch the dashboard with:"
echo "  .venv/bin/python run.py serve"
