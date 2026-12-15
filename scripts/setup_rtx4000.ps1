$ErrorActionPreference = "Stop"

Write-Host "=== Py vs Rust AI Lab — Windows RTX 4000 Setup ===" -ForegroundColor Cyan

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Error "Python 3.10+ not found in PATH."
}
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    Write-Error "Rust/Cargo not found in PATH. Install via https://rustup.rs"
}

Write-Host "`n[1/4] Checking NVIDIA GPU..." -ForegroundColor Yellow
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
} else {
    Write-Warning "nvidia-smi not found. Continuing with CPU fallback if CUDA is missing."
}

Write-Host "`n[2/4] Setting up Python virtual environment + PyTorch CUDA (cu124)..." -ForegroundColor Yellow
if (-not (Test-Path ".venv")) {
    python -m venv .venv
}
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu124

Write-Host "`n[3/4] Building Rust Engine..." -ForegroundColor Yellow
if (Get-Command nvcc -ErrorAction SilentlyContinue) {
    Write-Host "CUDA Toolkit (nvcc) detected — building Rust with --features cuda" -ForegroundColor Green
    cargo build --release --manifest-path rust_engine\Cargo.toml --features cuda
} else {
    Write-Warning "nvcc (CUDA Toolkit) not found in PATH — building Rust with CPU Candle fallback. Install CUDA Toolkit 12.x to enable Candle CUDA."
    cargo build --release --manifest-path rust_engine\Cargo.toml
}

Write-Host "`n[4/4] Verifying setup..." -ForegroundColor Yellow
& .\.venv\Scripts\python.exe run.py info
Write-Host "`nReady! Launch the dashboard with:" -ForegroundColor Green
Write-Host "  .\.venv\Scripts\python.exe run.py serve" -ForegroundColor White
