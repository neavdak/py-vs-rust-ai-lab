"""PyTorch Mini-GPT & GPU Kernel Stress Engine (CUDA / Apple MPS / CPU).

Gracefully reports unavailable when PyTorch is not installed so Pure Python
and Rust engines still run seamlessly. When run on an RTX 4000 workstation
with PyTorch CUDA installed, automatically selects CUDA and synchronizes GPU
streams before stopping timers.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional, Tuple


def _try_import_torch():
    try:
        import torch  # type: ignore
        import torch.nn as nn  # type: ignore
        import torch.nn.functional as F  # type: ignore

        return torch, nn, F
    except Exception:
        return None, None, None


def select_device(torch) -> Tuple[Any, str]:
    if torch.cuda.is_available():
        return torch.device("cuda"), "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps"), "mps"
    return torch.device("cpu"), "cpu"


def sync_device(torch, device_kind: str) -> None:
    if device_kind == "cuda":
        torch.cuda.synchronize()
    elif device_kind == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def train_and_eval_torch_gpt(
    corpus_text: str,
    embed_dim: int = 32,
    num_heads: int = 4,
    block_size: int = 24,
    n_layer: int = 1,
    batch_size: int = 8,
    steps: int = 40,
    lr: float = 3e-3,
    seed: int = 42,
    prompt: str = "Neural ",
    max_new_tokens: int = 80,
    on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    torch, nn, F = _try_import_torch()
    if torch is None:
        raise RuntimeError(
            "PyTorch is not installed. Run scripts/setup_rtx4000.ps1 (Windows) or "
            "scripts/setup_rtx4000.sh (Linux) to enable Python + PyTorch CUDA."
        )

    device, device_kind = select_device(torch)
    torch.manual_seed(seed)
    if device_kind == "cuda":
        torch.cuda.manual_seed_all(seed)

    chars = sorted(set(corpus_text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    vocab_size = len(chars)
    data = torch.tensor([stoi[ch] for ch in corpus_text], dtype=torch.long, device=device)

    class CausalSelfAttention(nn.Module):
        def __init__(self, d: int, nh: int, blk: int) -> None:
            super().__init__()
            self.nh = nh
            self.hd = d // nh
            self.wq = nn.Linear(d, d, bias=False)
            self.wk = nn.Linear(d, d, bias=False)
            self.wv = nn.Linear(d, d, bias=False)
            self.wo = nn.Linear(d, d, bias=False)
            self.register_buffer(
                "mask", torch.tril(torch.ones(blk, blk)).view(1, 1, blk, blk)
            )

        def forward(self, x):
            bsz, t_len, d = x.shape
            q = self.wq(x).view(bsz, t_len, self.nh, self.hd).transpose(1, 2)
            k = self.wk(x).view(bsz, t_len, self.nh, self.hd).transpose(1, 2)
            v = self.wv(x).view(bsz, t_len, self.nh, self.hd).transpose(1, 2)
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.hd))
            att = att.masked_fill(self.mask[:, :, :t_len, :t_len] == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            y = (att @ v).transpose(1, 2).contiguous().view(bsz, t_len, d)
            return self.wo(y)

    class Block(nn.Module):
        def __init__(self, d: int, nh: int, blk: int) -> None:
            super().__init__()
            self.ln1 = nn.LayerNorm(d)
            self.attn = CausalSelfAttention(d, nh, blk)
            self.ln2 = nn.LayerNorm(d)
            self.fc1 = nn.Linear(d, 4 * d)
            self.fc2 = nn.Linear(4 * d, d)

        def forward(self, x):
            x = x + self.attn(self.ln1(x))
            x = x + self.fc2(F.relu(self.fc1(self.ln2(x))))
            return x

    class MiniGPT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.wte = nn.Embedding(vocab_size, embed_dim)
            self.wpe = nn.Embedding(block_size, embed_dim)
            self.blocks = nn.ModuleList(
                [Block(embed_dim, num_heads, block_size) for _ in range(n_layer)]
            )
            self.ln_f = nn.LayerNorm(embed_dim)
            self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)

        def forward(self, idx):
            _, t_len = idx.shape
            pos = torch.arange(0, t_len, dtype=torch.long, device=idx.device)
            x = self.wte(idx) + self.wpe(pos)
            for b in self.blocks:
                x = b(x)
            x = self.ln_f(x)
            return self.lm_head(x)

    model = MiniGPT().to(device)
    param_count = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    max_start = len(data) - block_size - 1
    if max_start <= 0:
        raise ValueError("Corpus too short for block_size")

    # Warmup 1 step if GPU so kernel compilation isn't conflated with steady loop
    if device_kind in ("cuda", "mps"):
        ix = torch.randint(0, max_start, (batch_size,), device=device)
        xb = torch.stack([data[i : i + block_size] for i in ix])
        yb = torch.stack([data[i + 1 : i + 1 + block_size] for i in ix])
        logits = model(xb)
        loss = F.cross_entropy(logits.view(-1, vocab_size), yb.view(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        sync_device(torch, device_kind)

    loss_history: List[Dict[str, Any]] = []
    sync_device(torch, device_kind)
    t_train0 = time.perf_counter()

    for step in range(1, steps + 1):
        ix = torch.randint(0, max_start, (batch_size,), device=device)
        xb = torch.stack([data[i : i + block_size] for i in ix])
        yb = torch.stack([data[i + 1 : i + 1 + block_size] for i in ix])

        logits = model(xb)
        loss = F.cross_entropy(logits.view(-1, vocab_size), yb.view(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step == 1 or step % max(1, steps // 10) == 0 or step == steps:
            sync_device(torch, device_kind)
            loss_val = float(loss.item())
            elapsed_ms = (time.perf_counter() - t_train0) * 1000.0
            entry = {
                "step": step,
                "loss": round(loss_val, 4),
                "elapsed_ms": round(elapsed_ms, 2),
            }
            loss_history.append(entry)
            if on_progress is not None:
                on_progress(entry)

    sync_device(torch, device_kind)
    train_s = max(time.perf_counter() - t_train0, 1e-9)
    tokens_processed = steps * batch_size * block_size
    train_tok_s = tokens_processed / train_s

    # Autoregressive generation
    model.eval()
    prompt_ids = [stoi[ch] for ch in prompt if ch in stoi] or [0]
    ctx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated_ids: List[int] = []

    sync_device(torch, device_kind)
    t_gen0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            idx_cond = ctx[:, -block_size:]
            logits = model(idx_cond)[:, -1, :] / 0.8
            top_v, _ = torch.topk(logits, min(8, logits.size(-1)))
            logits[logits < top_v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            ctx = torch.cat((ctx, next_id), dim=1)
            generated_ids.append(int(next_id.item()))
    sync_device(torch, device_kind)
    gen_s = max(time.perf_counter() - t_gen0, 1e-9)
    infer_tok_s = max_new_tokens / gen_s

    generated_text = "".join(chars[i] for i in generated_ids)
    return {
        "device": device_kind,
        "param_count": param_count,
        "train_ms": round(train_s * 1000.0, 2),
        "train_tok_per_sec": round(train_tok_s, 1),
        "infer_ms": round(gen_s * 1000.0, 2),
        "infer_tok_per_sec": round(infer_tok_s, 1),
        "initial_loss": loss_history[0]["loss"] if loss_history else 0.0,
        "final_loss": loss_history[-1]["loss"] if loss_history else 0.0,
        "loss_history": loss_history,
        "generated_text": generated_text,
    }


def stress_torch_gpu(
    matrix_size: int,
    attn_batch: int = 8,
    attn_heads: int = 8,
    attn_seq: int = 256,
    attn_dim: int = 64,
    iters: int = 3,
    seed: int = 42,
) -> Dict[str, Any]:
    torch, _, F = _try_import_torch()
    if torch is None:
        raise RuntimeError(
            "PyTorch is not installed. Install PyTorch CUDA on your RTX 4000 PC to run this kernel benchmark."
        )

    device, device_kind = select_device(torch)
    torch.manual_seed(seed)

    a = torch.randn((matrix_size, matrix_size), dtype=torch.float32, device=device)
    b = torch.randn((matrix_size, matrix_size), dtype=torch.float32, device=device)

    # Warmup
    _ = a @ b
    sync_device(torch, device_kind)

    t0 = time.perf_counter()
    c = None
    for _ in range(iters):
        c = a @ b
    sync_device(torch, device_kind)
    matmul_s = max(time.perf_counter() - t0, 1e-9)
    matmul_flops = 2.0 * (matrix_size ** 3) * iters
    matmul_gflops = (matmul_flops / matmul_s) / 1e9

    # Batched Multi-Head Scaled Dot-Product Attention
    q = torch.randn(
        (attn_batch, attn_heads, attn_seq, attn_dim), dtype=torch.float32, device=device
    )
    k = torch.randn(
        (attn_batch, attn_heads, attn_seq, attn_dim), dtype=torch.float32, device=device
    )
    v = torch.randn(
        (attn_batch, attn_heads, attn_seq, attn_dim), dtype=torch.float32, device=device
    )

    scale = 1.0 / math.sqrt(attn_dim)
    # Warmup
    _ = F.softmax((q @ k.transpose(-2, -1)) * scale, dim=-1) @ v
    sync_device(torch, device_kind)

    t1 = time.perf_counter()
    attn_out = None
    for _ in range(iters):
        scores = (q @ k.transpose(-2, -1)) * scale
        probs = F.softmax(scores, dim=-1)
        attn_out = probs @ v
    sync_device(torch, device_kind)
    attn_s = max(time.perf_counter() - t1, 1e-9)

    attn_flops = 4.0 * attn_batch * attn_heads * (attn_seq ** 2) * attn_dim * iters
    attn_gflops = (attn_flops / attn_s) / 1e9

    checksum = float(c.abs().mean().item() + attn_out.abs().mean().item())
    return {
        "device": device_kind,
        "matrix_size": matrix_size,
        "tested_size": matrix_size,
        "extrapolated": False,
        "matmul_ms": round(matmul_s * 1000.0, 3),
        "matmul_gflops": round(matmul_gflops, 2),
        "attn_ms": round(attn_s * 1000.0, 3),
        "attn_gflops": round(attn_gflops, 2),
        "checksum": round(checksum, 6),
    }
