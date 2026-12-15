"""Pure Python Mini-GPT Character Transformer (zero external dependencies).

Implements an identical Transformer architecture, deterministic xorshift PRNG,
analytical backpropagation, AdamW optimizer, and JSON checkpoint format as
rust_engine/src/scratch_gpt.rs for apples-to-apples comparison.
"""

from __future__ import annotations

import json
import math
import time
from typing import Any, Callable, Dict, List, Optional, Tuple


class DeterministicRng:
    """SplitMix64 + xorshift64* PRNG matching Rust's scratch_gpt.rs."""

    def __init__(self, seed: int = 42) -> None:
        self.state = (seed & 0xFFFFFFFFFFFFFFFF) or 0x9E3779B97F4A7C15

    def next_u64(self) -> int:
        x = self.state
        x ^= (x >> 12) & 0xFFFFFFFFFFFFFFFF
        x ^= (x << 25) & 0xFFFFFFFFFFFFFFFF
        x ^= (x >> 27) & 0xFFFFFFFFFFFFFFFF
        self.state = x
        return (x * 0x2545F4914F6CDD1D) & 0xFFFFFFFFFFFFFFFF

    def next_f64(self) -> float:
        # Uniform in [0, 1)
        return (self.next_u64() >> 11) * (1.0 / 9007199254740992.0)

    def normal(self, std: float = 0.02) -> float:
        # Box-Muller transform
        u1 = max(self.next_f64(), 1e-12)
        u2 = self.next_f64()
        z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
        return z * std

    def randint(self, high: int) -> int:
        if high <= 1:
            return 0
        return self.next_u64() % high


def build_vocab(text: str) -> Tuple[Dict[str, int], List[str]]:
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    return stoi, chars


def encode_text(text: str, stoi: Dict[str, int]) -> List[int]:
    return [stoi[ch] for ch in text if ch in stoi]


def decode_tokens(tokens: List[int], itos: List[str]) -> str:
    n = len(itos)
    return "".join(itos[t] for t in tokens if 0 <= t < n)


def _zeros_1d(n: int) -> List[float]:
    return [0.0] * n


def _zeros_2d(rows: int, cols: int) -> List[List[float]]:
    return [[0.0] * cols for _ in range(rows)]


def _rand_2d(rows: int, cols: int, std: float, rng: DeterministicRng) -> List[List[float]]:
    return [[rng.normal(std) for _ in range(cols)] for _ in range(rows)]


def _ones_1d(n: int) -> List[float]:
    return [1.0] * n


def _layernorm_forward(
    x: List[float], gamma: List[float], beta: List[float], eps: float = 1e-5
) -> Tuple[List[float], List[float], float]:
    d = len(x)
    mean = sum(x) / d
    var = sum((v - mean) * (v - mean) for v in x) / d
    inv_std = 1.0 / math.sqrt(var + eps)
    x_hat = [(v - mean) * inv_std for v in x]
    out = [gamma[i] * x_hat[i] + beta[i] for i in range(d)]
    return out, x_hat, inv_std


def _layernorm_backward(
    dy: List[float],
    x_hat: List[float],
    inv_std: float,
    gamma: List[float],
    d_gamma: List[float],
    d_beta: List[float],
) -> List[float]:
    d = len(dy)
    dx_hat = [0.0] * d
    sum_dxh = 0.0
    sum_dxh_xh = 0.0
    for i in range(d):
        d_gamma[i] += dy[i] * x_hat[i]
        d_beta[i] += dy[i]
        v = dy[i] * gamma[i]
        dx_hat[i] = v
        sum_dxh += v
        sum_dxh_xh += v * x_hat[i]
    scale = inv_std / d
    return [
        scale * (d * dx_hat[i] - sum_dxh - x_hat[i] * sum_dxh_xh)
        for i in range(d)
    ]


class ScratchGPT:
    """1-layer (or N-layer) Causal Transformer in pure Python."""

    def __init__(
        self,
        vocab: List[str],
        embed_dim: int = 32,
        num_heads: int = 4,
        block_size: int = 24,
        n_layer: int = 1,
        seed: int = 42,
    ) -> None:
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.vocab = vocab
        self.stoi = {ch: i for i, ch in enumerate(vocab)}
        self.vocab_size = len(vocab)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.block_size = block_size
        self.n_layer = n_layer

        rng = DeterministicRng(seed)
        d = embed_dim
        mlp_dim = 4 * d
        proj_std = 0.02 / math.sqrt(2.0 * n_layer)

        self.wte = _rand_2d(self.vocab_size, d, 0.02, rng)
        self.wpe = _rand_2d(block_size, d, 0.02, rng)

        self.blocks: List[Dict[str, Any]] = []
        for _ in range(n_layer):
            self.blocks.append(
                {
                    "ln1_g": _ones_1d(d),
                    "ln1_b": _zeros_1d(d),
                    "wq": _rand_2d(d, d, 0.02, rng),
                    "wk": _rand_2d(d, d, 0.02, rng),
                    "wv": _rand_2d(d, d, 0.02, rng),
                    "wo": _rand_2d(d, d, proj_std, rng),
                    "ln2_g": _ones_1d(d),
                    "ln2_b": _zeros_1d(d),
                    "w1": _rand_2d(d, mlp_dim, 0.02, rng),
                    "b1": _zeros_1d(mlp_dim),
                    "w2": _rand_2d(mlp_dim, d, proj_std, rng),
                    "b2": _zeros_1d(d),
                }
            )

        self.ln_f_g = _ones_1d(d)
        self.ln_f_b = _zeros_1d(d)
        self.lm_head = _rand_2d(d, self.vocab_size, 0.02, rng)

        # AdamW state
        self.adam_step = 0
        self.m_state: Dict[str, Any] = {}
        self.v_state: Dict[str, Any] = {}

    def param_count(self) -> int:
        total = len(self.wte) * len(self.wte[0]) + len(self.wpe) * len(self.wpe[0])
        for b in self.blocks:
            d = self.embed_dim
            total += 4 * d + 4 * d * d + d * (4 * d) + (4 * d) + (4 * d) * d + d
        total += 2 * self.embed_dim + self.embed_dim * self.vocab_size
        return total

    def checksum(self) -> float:
        s = 0.0
        for row in self.wte:
            s += sum(abs(v) for v in row)
        for row in self.lm_head:
            s += sum(abs(v) for v in row)
        return round(s, 6)

    def _named_params(self) -> List[Tuple[str, Any, bool]]:
        # Returns (name, tensor, is_2d)
        items: List[Tuple[str, Any, bool]] = [
            ("wte", self.wte, True),
            ("wpe", self.wpe, True),
        ]
        for idx, b in enumerate(self.blocks):
            p = f"b{idx}_"
            items.extend(
                [
                    (p + "ln1_g", b["ln1_g"], False),
                    (p + "ln1_b", b["ln1_b"], False),
                    (p + "wq", b["wq"], True),
                    (p + "wk", b["wk"], True),
                    (p + "wv", b["wv"], True),
                    (p + "wo", b["wo"], True),
                    (p + "ln2_g", b["ln2_g"], False),
                    (p + "ln2_b", b["ln2_b"], False),
                    (p + "w1", b["w1"], True),
                    (p + "b1", b["b1"], False),
                    (p + "w2", b["w2"], True),
                    (p + "b2", b["b2"], False),
                ]
            )
        items.extend(
            [
                ("ln_f_g", self.ln_f_g, False),
                ("ln_f_b", self.ln_f_b, False),
                ("lm_head", self.lm_head, True),
            ]
        )
        return items

    def _zero_grads(self) -> Dict[str, Any]:
        grads: Dict[str, Any] = {}
        for name, param, is_2d in self._named_params():
            if is_2d:
                grads[name] = _zeros_2d(len(param), len(param[0]))
            else:
                grads[name] = _zeros_1d(len(param))
        return grads

    def _forward_seq(
        self, idx_seq: List[int], need_cache: bool = False
    ) -> Tuple[List[List[float]], Optional[Dict[str, Any]]]:
        t_len = len(idx_seq)
        d = self.embed_dim
        h_cnt = self.num_heads
        hd = self.head_dim
        inv_sqrt_hd = 1.0 / math.sqrt(hd)

        x = [
            [self.wte[tok][j] + self.wpe[t][j] for j in range(d)]
            for t, tok in enumerate(idx_seq)
        ]

        block_caches: List[Dict[str, Any]] = []
        for blk in self.blocks:
            ln1_out = []
            ln1_xhat = []
            ln1_invstd = []
            for t in range(t_len):
                y, xh, istd = _layernorm_forward(x[t], blk["ln1_g"], blk["ln1_b"])
                ln1_out.append(y)
                ln1_xhat.append(xh)
                ln1_invstd.append(istd)

            wq, wk, wv, wo = blk["wq"], blk["wk"], blk["wv"], blk["wo"]
            q = _zeros_2d(t_len, d)
            k = _zeros_2d(t_len, d)
            v = _zeros_2d(t_len, d)
            for t in range(t_len):
                inp = ln1_out[t]
                qt = q[t]
                kt = k[t]
                vt = v[t]
                for i in range(d):
                    inp_i = inp[i]
                    wqi = wq[i]
                    wki = wk[i]
                    wvi = wv[i]
                    for j in range(d):
                        qt[j] += inp_i * wqi[j]
                        kt[j] += inp_i * wki[j]
                        vt[j] += inp_i * wvi[j]

            attn_out = _zeros_2d(t_len, d)
            probs_all: List[List[List[float]]] = []
            for head in range(h_cnt):
                off = head * hd
                head_probs: List[List[float]] = []
                for t in range(t_len):
                    qt = q[t]
                    scores = []
                    max_s = -1e30
                    for s in range(t + 1):
                        ks = k[s]
                        dot = 0.0
                        for m in range(hd):
                            dot += qt[off + m] * ks[off + m]
                        sc = dot * inv_sqrt_hd
                        scores.append(sc)
                        if sc > max_s:
                            max_s = sc
                    exps = [math.exp(sc - max_s) for sc in scores]
                    sum_e = sum(exps)
                    inv_e = 1.0 / sum_e
                    pr = [e * inv_e for e in exps]
                    head_probs.append(pr)
                    ao = attn_out[t]
                    for s in range(t + 1):
                        p_ts = pr[s]
                        vs = v[s]
                        for m in range(hd):
                            ao[off + m] += p_ts * vs[off + m]
                if need_cache:
                    probs_all.append(head_probs)

            # Output projection + residual 1
            x_mid = [[x[t][j] for j in range(d)] for t in range(t_len)]
            for t in range(t_len):
                ao = attn_out[t]
                xm = x_mid[t]
                for i in range(d):
                    aoi = ao[i]
                    woi = wo[i]
                    for j in range(d):
                        xm[j] += aoi * woi[j]

            # LN2
            ln2_out = []
            ln2_xhat = []
            ln2_invstd = []
            for t in range(t_len):
                y, xh, istd = _layernorm_forward(x_mid[t], blk["ln2_g"], blk["ln2_b"])
                ln2_out.append(y)
                ln2_xhat.append(xh)
                ln2_invstd.append(istd)

            # MLP: Linear -> ReLU -> Linear + residual 2
            mlp_dim = 4 * d
            w1, b1, w2, b2 = blk["w1"], blk["b1"], blk["w2"], blk["b2"]
            h_pre = _zeros_2d(t_len, mlp_dim)
            h_act = _zeros_2d(t_len, mlp_dim)
            x_next = [[x_mid[t][j] + b2[j] for j in range(d)] for t in range(t_len)]
            for t in range(t_len):
                inp = ln2_out[t]
                hp = h_pre[t]
                for j in range(mlp_dim):
                    hp[j] = b1[j]
                for i in range(d):
                    v_i = inp[i]
                    w1i = w1[i]
                    for j in range(mlp_dim):
                        hp[j] += v_i * w1i[j]
                ha = h_act[t]
                for j in range(mlp_dim):
                    ha[j] = hp[j] if hp[j] > 0.0 else 0.0
                xn = x_next[t]
                for i in range(mlp_dim):
                    ai = ha[i]
                    if ai > 0.0:
                        w2i = w2[i]
                        for j in range(d):
                            xn[j] += ai * w2i[j]

            if need_cache:
                block_caches.append(
                    {
                        "x_in": x,
                        "ln1_out": ln1_out,
                        "ln1_xhat": ln1_xhat,
                        "ln1_invstd": ln1_invstd,
                        "q": q,
                        "k": k,
                        "v": v,
                        "probs": probs_all,
                        "attn_out": attn_out,
                        "x_mid": x_mid,
                        "ln2_out": ln2_out,
                        "ln2_xhat": ln2_xhat,
                        "ln2_invstd": ln2_invstd,
                        "h_pre": h_pre,
                        "h_act": h_act,
                    }
                )
            x = x_next

        # Final LayerNorm + lm_head
        ln_f_out = []
        ln_f_xhat = []
        ln_f_invstd = []
        for t in range(t_len):
            y, xh, istd = _layernorm_forward(x[t], self.ln_f_g, self.ln_f_b)
            ln_f_out.append(y)
            ln_f_xhat.append(xh)
            ln_f_invstd.append(istd)

        logits = _zeros_2d(t_len, self.vocab_size)
        for t in range(t_len):
            inp = ln_f_out[t]
            lt = logits[t]
            for i in range(d):
                vi = inp[i]
                lhi = self.lm_head[i]
                for j in range(self.vocab_size):
                    lt[j] += vi * lhi[j]

        if not need_cache:
            return logits, None
        return logits, {
            "idx_seq": idx_seq,
            "blocks": block_caches,
            "ln_f_out": ln_f_out,
            "ln_f_xhat": ln_f_xhat,
            "ln_f_invstd": ln_f_invstd,
        }

    def _backward_seq(
        self,
        d_logits: List[List[float]],
        cache: Dict[str, Any],
        grads: Dict[str, Any],
    ) -> None:
        idx_seq = cache["idx_seq"]
        t_len = len(idx_seq)
        d = self.embed_dim
        h_cnt = self.num_heads
        hd = self.head_dim
        inv_sqrt_hd = 1.0 / math.sqrt(hd)
        v_sz = self.vocab_size

        # lm_head backward
        d_ln_f = _zeros_2d(t_len, d)
        g_lm = grads["lm_head"]
        ln_f_out = cache["ln_f_out"]
        for t in range(t_len):
            dl = d_logits[t]
            inp = ln_f_out[t]
            dx = d_ln_f[t]
            for i in range(d):
                vi = inp[i]
                lhi = self.lm_head[i]
                gli = g_lm[i]
                acc = 0.0
                for j in range(v_sz):
                    dlj = dl[j]
                    gli[j] += vi * dlj
                    acc += lhi[j] * dlj
                dx[i] = acc

        # Final LayerNorm backward
        d_x = [
            _layernorm_backward(
                d_ln_f[t],
                cache["ln_f_xhat"][t],
                cache["ln_f_invstd"][t],
                self.ln_f_g,
                grads["ln_f_g"],
                grads["ln_f_b"],
            )
            for t in range(t_len)
        ]

        # Transformer blocks backward
        for b_idx in range(self.n_layer - 1, -1, -1):
            blk = self.blocks[b_idx]
            bc = cache["blocks"][b_idx]
            p = f"b{b_idx}_"

            # Residual 2 + MLP backward
            mlp_dim = 4 * d
            w2 = blk["w2"]
            w1 = blk["w1"]
            g_w2 = grads[p + "w2"]
            g_b2 = grads[p + "b2"]
            g_w1 = grads[p + "w1"]
            g_b1 = grads[p + "b1"]

            d_x_mid = [[d_x[t][j] for j in range(d)] for t in range(t_len)]
            d_ln2_out = _zeros_2d(t_len, d)

            for t in range(t_len):
                dx_t = d_x[t]
                for j in range(d):
                    g_b2[j] += dx_t[j]
                ha = bc["h_act"][t]
                hp = bc["h_pre"][t]
                d_hp = [0.0] * mlp_dim
                for i in range(mlp_dim):
                    if hp[i] > 0.0:
                        ai = ha[i]
                        w2i = w2[i]
                        gw2i = g_w2[i]
                        acc = 0.0
                        for j in range(d):
                            dxj = dx_t[j]
                            gw2i[j] += ai * dxj
                            acc += w2i[j] * dxj
                        d_hp[i] = acc

                inp = bc["ln2_out"][t]
                d_l2 = d_ln2_out[t]
                for j in range(mlp_dim):
                    g_b1[j] += d_hp[j]
                for i in range(d):
                    vi = inp[i]
                    w1i = w1[i]
                    gw1i = g_w1[i]
                    acc = 0.0
                    for j in range(mlp_dim):
                        dhj = d_hp[j]
                        gw1i[j] += vi * dhj
                        acc += w1i[j] * dhj
                    d_l2[i] = acc

            # LN2 backward + merge into d_x_mid
            for t in range(t_len):
                dx_ln2 = _layernorm_backward(
                    d_ln2_out[t],
                    bc["ln2_xhat"][t],
                    bc["ln2_invstd"][t],
                    blk["ln2_g"],
                    grads[p + "ln2_g"],
                    grads[p + "ln2_b"],
                )
                for j in range(d):
                    d_x_mid[t][j] += dx_ln2[j]

            # Residual 1 + wo backward
            wo = blk["wo"]
            g_wo = grads[p + "wo"]
            d_attn_out = _zeros_2d(t_len, d)
            for t in range(t_len):
                dxm = d_x_mid[t]
                ao = bc["attn_out"][t]
                da = d_attn_out[t]
                for i in range(d):
                    aoi = ao[i]
                    woi = wo[i]
                    gwoi = g_wo[i]
                    acc = 0.0
                    for j in range(d):
                        dxj = dxm[j]
                        gwoi[j] += aoi * dxj
                        acc += woi[j] * dxj
                    da[i] = acc

            # Attention backward
            d_q = _zeros_2d(t_len, d)
            d_k = _zeros_2d(t_len, d)
            d_v = _zeros_2d(t_len, d)
            q = bc["q"]
            k = bc["k"]
            v = bc["v"]
            for head in range(h_cnt):
                off = head * hd
                h_probs = bc["probs"][head]
                for t in range(t_len):
                    pr = h_probs[t]
                    da = d_attn_out[t]
                    d_pr = [0.0] * (t + 1)
                    dot_p = 0.0
                    for s in range(t + 1):
                        p_ts = pr[s]
                        vs = v[s]
                        dvs = d_v[s]
                        dp = 0.0
                        for m in range(hd):
                            dam = da[off + m]
                            dp += dam * vs[off + m]
                            dvs[off + m] += p_ts * dam
                        d_pr[s] = dp
                        dot_p += p_ts * dp
                    qt = q[t]
                    dqt = d_q[t]
                    for s in range(t + 1):
                        ds = pr[s] * (d_pr[s] - dot_p) * inv_sqrt_hd
                        ks = k[s]
                        dks = d_k[s]
                        for m in range(hd):
                            dqt[off + m] += ds * ks[off + m]
                            dks[off + m] += ds * qt[off + m]

            # Q, K, V projections backward
            wq, wk, wv = blk["wq"], blk["wk"], blk["wv"]
            g_wq, g_wk, g_wv = grads[p + "wq"], grads[p + "wk"], grads[p + "wv"]
            d_ln1_out = _zeros_2d(t_len, d)
            for t in range(t_len):
                inp = bc["ln1_out"][t]
                dqt, dkt, dvt = d_q[t], d_k[t], d_v[t]
                dl1 = d_ln1_out[t]
                for i in range(d):
                    vi = inp[i]
                    wqi, wki, wvi = wq[i], wk[i], wv[i]
                    gwqi, gwki, gwvi = g_wq[i], g_wk[i], g_wv[i]
                    acc = 0.0
                    for j in range(d):
                        dqj, dkj, dvj = dqt[j], dkt[j], dvt[j]
                        gwqi[j] += vi * dqj
                        gwki[j] += vi * dkj
                        gwvi[j] += vi * dvj
                        acc += wqi[j] * dqj + wki[j] * dkj + wvi[j] * dvj
                    dl1[i] = acc

            # LN1 backward + Residual 1
            d_x_prev = [[d_x_mid[t][j] for j in range(d)] for t in range(t_len)]
            for t in range(t_len):
                dx_ln1 = _layernorm_backward(
                    d_ln1_out[t],
                    bc["ln1_xhat"][t],
                    bc["ln1_invstd"][t],
                    blk["ln1_g"],
                    grads[p + "ln1_g"],
                    grads[p + "ln1_b"],
                )
                for j in range(d):
                    d_x_prev[t][j] += dx_ln1[j]
            d_x = d_x_prev

        # Embeddings backward
        g_wte = grads["wte"]
        g_wpe = grads["wpe"]
        for t, tok in enumerate(idx_seq):
            dxt = d_x[t]
            gwte_t = g_wte[tok]
            gwpe_t = g_wpe[t]
            for j in range(d):
                gwte_t[j] += dxt[j]
                gwpe_t[j] += dxt[j]

    def _step_adamw(
        self,
        grads: Dict[str, Any],
        lr: float = 3e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        self.adam_step += 1
        bc1 = 1.0 - (beta1 ** self.adam_step)
        bc2 = 1.0 - (beta2 ** self.adam_step)

        for name, param, is_2d in self._named_params():
            g = grads[name]
            if name not in self.m_state:
                if is_2d:
                    self.m_state[name] = _zeros_2d(len(param), len(param[0]))
                    self.v_state[name] = _zeros_2d(len(param), len(param[0]))
                else:
                    self.m_state[name] = _zeros_1d(len(param))
                    self.v_state[name] = _zeros_1d(len(param))

            m = self.m_state[name]
            v = self.v_state[name]
            wd = weight_decay if is_2d else 0.0

            if is_2d:
                for i in range(len(param)):
                    pi = param[i]
                    gi = g[i]
                    mi = m[i]
                    vi = v[i]
                    for j in range(len(pi)):
                        grad = gi[j]
                        mi[j] = beta1 * mi[j] + (1.0 - beta1) * grad
                        vi[j] = beta2 * vi[j] + (1.0 - beta2) * (grad * grad)
                        m_hat = mi[j] / bc1
                        v_hat = vi[j] / bc2
                        pi[j] -= lr * (m_hat / (math.sqrt(v_hat) + eps) + wd * pi[j])
            else:
                for i in range(len(param)):
                    grad = g[i]
                    m[i] = beta1 * m[i] + (1.0 - beta1) * grad
                    v[i] = beta2 * v[i] + (1.0 - beta2) * (grad * grad)
                    m_hat = m[i] / bc1
                    v_hat = v[i] / bc2
                    param[i] -= lr * (m_hat / (math.sqrt(v_hat) + eps))

    def train_step(
        self,
        data: List[int],
        batch_size: int,
        rng: DeterministicRng,
        lr: float = 3e-3,
    ) -> float:
        t_len = self.block_size
        max_start = len(data) - t_len - 1
        if max_start <= 0:
            raise ValueError("Corpus is too small for the configured block_size")

        grads = self._zero_grads()
        total_loss = 0.0
        inv_bt = 1.0 / (batch_size * t_len)
        v_sz = self.vocab_size

        for _ in range(batch_size):
            start = rng.randint(max_start)
            x_seq = data[start : start + t_len]
            y_seq = data[start + 1 : start + 1 + t_len]
            logits, cache = self._forward_seq(x_seq, need_cache=True)
            assert cache is not None
            d_logits = _zeros_2d(t_len, v_sz)
            for t in range(t_len):
                lt = logits[t]
                max_l = max(lt)
                exps = [math.exp(val - max_l) for val in lt]
                sum_e = sum(exps)
                inv_e = 1.0 / sum_e
                probs = [e * inv_e for e in exps]
                tgt = y_seq[t]
                total_loss += -math.log(max(probs[tgt], 1e-12))
                dl = d_logits[t]
                for j in range(v_sz):
                    dl[j] = probs[j] * inv_bt
                dl[tgt] -= inv_bt
            self._backward_seq(d_logits, cache, grads)

        self._step_adamw(grads, lr=lr)
        return total_loss * inv_bt

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 80,
        temperature: float = 0.8,
        top_k: int = 8,
        seed: int = 123,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> Tuple[str, float]:
        rng = DeterministicRng(seed)
        tokens = encode_text(prompt, self.stoi)
        if not tokens:
            tokens = [0]

        t0 = time.perf_counter()
        generated: List[int] = []
        for _ in range(max_new_tokens):
            ctx = tokens[-self.block_size :]
            logits, _ = self._forward_seq(ctx, need_cache=False)
            last_logits = logits[-1]
            temp = max(temperature, 1e-3)
            scaled = [val / temp for val in last_logits]

            if 0 < top_k < len(scaled):
                indexed = sorted(
                    enumerate(scaled), key=lambda pair: pair[1], reverse=True
                )[:top_k]
                max_v = indexed[0][1]
                exps = [(idx, math.exp(val - max_v)) for idx, val in indexed]
                total_e = sum(e for _, e in exps)
                r = rng.next_f64() * total_e
                acc = 0.0
                chosen = exps[-1][0]
                for idx, e in exps:
                    acc += e
                    if acc >= r:
                        chosen = idx
                        break
            else:
                max_v = max(scaled)
                exps_full = [math.exp(val - max_v) for val in scaled]
                total_e = sum(exps_full)
                r = rng.next_f64() * total_e
                acc = 0.0
                chosen = len(exps_full) - 1
                for idx, e in enumerate(exps_full):
                    acc += e
                    if acc >= r:
                        chosen = idx
                        break

            tokens.append(chosen)
            generated.append(chosen)
            if on_token is not None:
                on_token(self.vocab[chosen])

        elapsed = max(time.perf_counter() - t0, 1e-9)
        return decode_tokens(generated, self.vocab), max_new_tokens / elapsed

    def save_checkpoint(self, path: str) -> None:
        payload = {
            "vocab": self.vocab,
            "embed_dim": self.embed_dim,
            "num_heads": self.num_heads,
            "block_size": self.block_size,
            "n_layer": self.n_layer,
            "wte": self.wte,
            "wpe": self.wpe,
            "blocks": self.blocks,
            "ln_f_g": self.ln_f_g,
            "ln_f_b": self.ln_f_b,
            "lm_head": self.lm_head,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

    @classmethod
    def load_checkpoint(cls, path: str) -> "ScratchGPT":
        with open(path, "r", encoding="utf-8") as f:
            p = json.load(f)
        model = cls(
            vocab=p["vocab"],
            embed_dim=p["embed_dim"],
            num_heads=p["num_heads"],
            block_size=p["block_size"],
            n_layer=p["n_layer"],
        )
        model.wte = p["wte"]
        model.wpe = p["wpe"]
        model.blocks = p["blocks"]
        model.ln_f_g = p["ln_f_g"]
        model.ln_f_b = p["ln_f_b"]
        model.lm_head = p["lm_head"]
        return model


def stress_matmul_and_attention(
    matrix_size: int,
    attn_seq: int = 32,
    attn_dim: int = 32,
    iters: int = 1,
    seed: int = 42,
) -> Dict[str, Any]:
    """Pure-Python GEMM + Causal Attention microbenchmark.

    Caps extremely large presets cleanly with a calibration slice so live demos
    never hang for minutes, while reporting exact measured vs extrapolated state.
    """
    rng = DeterministicRng(seed)
    actual_n = min(matrix_size, 128)
    extrapolated = actual_n < matrix_size

    a = [[(rng.next_f64() - 0.5) for _ in range(actual_n)] for _ in range(actual_n)]
    b = [[(rng.next_f64() - 0.5) for _ in range(actual_n)] for _ in range(actual_n)]

    t0 = time.perf_counter()
    c_sum = 0.0
    for _ in range(iters):
        c = _zeros_2d(actual_n, actual_n)
        for i in range(actual_n):
            ai = a[i]
            ci = c[i]
            for k in range(actual_n):
                aik = ai[k]
                bk = b[k]
                for j in range(actual_n):
                    ci[j] += aik * bk[j]
        c_sum = sum(abs(v) for row in c for v in row)
    matmul_s = max(time.perf_counter() - t0, 1e-9)

    flops_actual = 2.0 * (actual_n ** 3) * iters
    gflops = (flops_actual / matmul_s) / 1e9
    # Scale projected time for full matrix_size if capped
    if extrapolated:
        scale_factor = (matrix_size / actual_n) ** 3
        matmul_ms = matmul_s * 1000.0 * scale_factor
    else:
        matmul_ms = matmul_s * 1000.0

    # Small Causal Attention slice
    s_len = min(attn_seq, 64)
    d_dim = min(attn_dim, 64)
    attn_extrapolated = (s_len < attn_seq) or (d_dim < attn_dim)
    q = [[(rng.next_f64() - 0.5) for _ in range(d_dim)] for _ in range(s_len)]
    k_mat = [[(rng.next_f64() - 0.5) for _ in range(d_dim)] for _ in range(s_len)]
    v_mat = [[(rng.next_f64() - 0.5) for _ in range(d_dim)] for _ in range(s_len)]
    inv_sqrt = 1.0 / math.sqrt(d_dim)

    t1 = time.perf_counter()
    out_sum = 0.0
    for t in range(s_len):
        qt = q[t]
        scores = []
        max_s = -1e30
        for s in range(t + 1):
            ks = k_mat[s]
            dot = sum(qt[m] * ks[m] for m in range(d_dim)) * inv_sqrt
            scores.append(dot)
            if dot > max_s:
                max_s = dot
        exps = [math.exp(sc - max_s) for sc in scores]
        se = sum(exps)
        probs = [e / se for e in exps]
        out_row = [0.0] * d_dim
        for s in range(t + 1):
            p_ts = probs[s]
            vs = v_mat[s]
            for m in range(d_dim):
                out_row[m] += p_ts * vs[m]
        out_sum += sum(abs(x) for x in out_row)
    attn_s = max(time.perf_counter() - t1, 1e-9)
    attn_flops = 4.0 * s_len * s_len * d_dim
    attn_gflops = (attn_flops / attn_s) / 1e9
    attn_ms = attn_s * 1000.0
    if attn_extrapolated:
        attn_ms *= ((attn_seq / s_len) ** 2) * (attn_dim / d_dim)

    return {
        "matrix_size": matrix_size,
        "tested_size": actual_n,
        "extrapolated": extrapolated,
        "matmul_ms": round(matmul_ms, 3),
        "matmul_gflops": round(gflops, 4),
        "attn_ms": round(attn_ms, 3),
        "attn_gflops": round(attn_gflops, 4),
        "checksum": round(c_sum + out_sum, 4),
    }
