#!/usr/bin/env bash
set -euo pipefail

echo "=== Py vs Rust AI Lab — macOS Apple Silicon Setup ==="
cargo build --release --manifest-path rust_engine/Cargo.toml --features metal
python3 run.py info
echo ""
echo "Ready! Launch the dashboard with:"
echo "  python3 run.py serve"
