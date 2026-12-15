"""Pure Python BPE Tokenizer & Vector Cosine Similarity RAG Benchmark.

Demonstrates both single-threaded Python performance and multi-threaded
ThreadPoolExecutor behavior under CPython's Global Interpreter Lock (GIL),
paired against Rust's single-threaded and Rayon multi-core implementations.
"""

from __future__ import annotations

import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Tuple


def _deterministic_vec(seed_idx: int, dim: int) -> List[float]:
    # Deterministic xorshift64* matching rust_engine/src/bpe_rag.rs
    state = ((seed_idx + 1) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    if state == 0:
        state = 0x2545F4914F6CDD1D
    vec = [0.0] * dim
    norm_sq = 0.0
    for i in range(dim):
        x = state
        x ^= (x >> 12) & 0xFFFFFFFFFFFFFFFF
        x ^= (x << 25) & 0xFFFFFFFFFFFFFFFF
        x ^= (x >> 27) & 0xFFFFFFFFFFFFFFFF
        state = x
        val = ((x * 0x2545F4914F6CDD1D) & 0xFFFFFFFFFFFFFFFF) >> 11
        f = (val * (1.0 / 9007199254740992.0)) - 0.5
        vec[i] = f
        norm_sq += f * f
    inv_n = 1.0 / math.sqrt(norm_sq if norm_sq > 0.0 else 1.0)
    for i in range(dim):
        vec[i] *= inv_n
    return vec


def train_bpe_and_encode(
    corpus_text: str, merges: int = 120, repeat_encode: int = 8
) -> Dict[str, Any]:
    """Train byte-level BPE merges from scratch and encode the corpus."""
    raw_bytes = corpus_text.encode("utf-8")
    # Limit training slice so pure Python stays snappy in live demos
    train_slice = list(raw_bytes[:24000])
    ids = list(train_slice)
    merge_rules: List[Tuple[int, int, int]] = []

    t0 = time.perf_counter()
    next_id = 256
    for _ in range(merges):
        counts: Dict[Tuple[int, int], int] = {}
        for i in range(len(ids) - 1):
            pair = (ids[i], ids[i + 1])
            counts[pair] = counts.get(pair, 0) + 1
        if not counts:
            break
        best_pair = max(counts.items(), key=lambda kv: kv[1])[0]
        if counts[best_pair] < 2:
            break
        a, b = best_pair
        new_ids: List[int] = []
        i = 0
        n = len(ids)
        while i < n:
            if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                new_ids.append(next_id)
                i += 2
            else:
                new_ids.append(ids[i])
                i += 1
        ids = new_ids
        merge_rules.append((a, b, next_id))
        next_id += 1
    train_s = max(time.perf_counter() - t0, 1e-9)

    # Encode benchmark
    encode_input = list(raw_bytes) * repeat_encode
    total_bytes = len(encode_input)
    pair_to_id = {(a, b): nid for (a, b, nid) in merge_rules}

    t1 = time.perf_counter()
    # Fast rule-order pass over chunked text
    enc_ids = list(encode_input)
    for a, b, nid in merge_rules:
        out: List[int] = []
        i = 0
        n = len(enc_ids)
        while i < n:
            if i + 1 < n and enc_ids[i] == a and enc_ids[i + 1] == b:
                out.append(nid)
                i += 2
            else:
                out.append(enc_ids[i])
                i += 1
        enc_ids = out
    encode_s = max(time.perf_counter() - t1, 1e-9)

    compression_ratio = len(encode_input) / max(len(enc_ids), 1)
    return {
        "merges_learned": len(merge_rules),
        "bpe_train_ms": round(train_s * 1000.0, 2),
        "bpe_encode_ms": round(encode_s * 1000.0, 2),
        "bpe_encode_mb_s": round((total_bytes / (1024.0 * 1024.0)) / encode_s, 3),
        "encoded_token_count": len(enc_ids),
        "compression_ratio": round(compression_ratio, 2),
    }


def _cosine_search_chunk(
    docs: List[List[float]], query: List[float], start_idx: int
) -> List[Tuple[int, float]]:
    scores: List[Tuple[int, float]] = []
    q_len = len(query)
    for offset, doc in enumerate(docs):
        dot = 0.0
        for j in range(q_len):
            dot += doc[j] * query[j]
        scores.append((start_idx + offset, dot))
    return scores


def benchmark_vector_search(
    num_docs: int = 3000,
    dim: int = 128,
    num_queries: int = 20,
    top_k: int = 5,
    threads: int = 0,
) -> Dict[str, Any]:
    """Compare single-threaded vs multi-threaded (GIL-bound) cosine retrieval."""
    if threads <= 0:
        threads = min(os.cpu_count() or 4, 8)

    docs = [_deterministic_vec(i, dim) for i in range(num_docs)]
    queries = [_deterministic_vec(100000 + q, dim) for q in range(num_queries)]

    # Single-threaded
    t0 = time.perf_counter()
    st_top: List[List[int]] = []
    for q in queries:
        scores = _cosine_search_chunk(docs, q, 0)
        scores.sort(key=lambda item: item[1], reverse=True)
        st_top.append([idx for idx, _ in scores[:top_k]])
    st_s = max(time.perf_counter() - t0, 1e-9)

    # Multi-threaded via ThreadPoolExecutor (shows GIL contention on pure-Python math)
    chunk_size = max(1, (num_docs + threads - 1) // threads)
    chunks = [
        (docs[i : i + chunk_size], i) for i in range(0, num_docs, chunk_size)
    ]

    t1 = time.perf_counter()
    mt_top: List[List[int]] = []
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for q in queries:
            futures = [
                pool.submit(_cosine_search_chunk, ch, q, start)
                for ch, start in chunks
            ]
            combined: List[Tuple[int, float]] = []
            for fut in futures:
                combined.extend(fut.result())
            combined.sort(key=lambda item: item[1], reverse=True)
            mt_top.append([idx for idx, _ in combined[:top_k]])
    mt_s = max(time.perf_counter() - t1, 1e-9)

    return {
        "num_docs": num_docs,
        "dim": dim,
        "num_queries": num_queries,
        "threads": threads,
        "single_ms": round(st_s * 1000.0, 2),
        "single_qps": round(num_queries / st_s, 2),
        "threaded_ms": round(mt_s * 1000.0, 2),
        "threaded_qps": round(num_queries / mt_s, 2),
        "gil_scaling": round(st_s / mt_s, 2),
        "top_k_query0": st_top[0] if st_top else [],
        "internal_match": st_top == mt_top,
    }
