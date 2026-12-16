"""Zero-dependency Pure Python CLV, Churn Risk, Linear SHAP & Monte Carlo ROI Engine.

Shares the exact deterministic feature engineering, L2-regularized Logistic Regression,
discounted 12-month CLV model, 2x2 prioritization matrix, ROI curve, and xorshift64*
Monte Carlo simulation protocol with `rust_engine/src/clv_engine.rs`.
"""

from __future__ import annotations

import csv
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Tuple

FEATURE_NAMES = [
    "tenure",
    "monthly_charges",
    "total_charges",
    "avg_monthly_spend",
    "spend_ratio",
    "senior_citizen",
    "has_partner",
    "has_dependents",
    "contract_m2m",
    "contract_two_year",
    "internet_fiber",
    "internet_none",
    "payment_echeck",
    "paperless_billing",
    "security_support_count",
    "streaming_count",
]

NUM_FEATURES = len(FEATURE_NAMES)
MASK64 = (1 << 64) - 1


def _xorshift64_next(state: int) -> Tuple[int, float]:
    """Deterministic xorshift64* PRNG returning (next_state, float in [0, 1))."""
    x = state & MASK64
    if x == 0:
        x = 0x9E3779B97F4A7C15
    x ^= (x >> 12) & MASK64
    x ^= (x << 25) & MASK64
    x ^= (x >> 27) & MASK64
    out = (x * 2685821657736338717) & MASK64
    return x, ((out >> 11) * (1.0 / (1 << 53)))


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _median(vals: List[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def _compute_roc_auc(y_true: List[int], y_score: List[float]) -> float:
    pairs = sorted(zip(y_score, y_true), key=lambda p: p[0], reverse=True)
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    tp = 0
    fp = 0
    prev_tp = 0
    prev_fp = 0
    auc = 0.0
    for _, y in pairs:
        if y == 1:
            tp += 1
        else:
            fp += 1
        auc += (fp - prev_fp) * (tp + prev_tp) * 0.5
        prev_tp = tp
        prev_fp = fp
    return auc / (n_pos * n_neg)


def _map_crm_action(top1: str, top2: str) -> str:
    drivers = {top1, top2}
    if drivers & {"payment_echeck", "paperless_billing"}:
        return "Payment friction fix: Offer auto-pay switch bonus & retry outreach"
    if drivers & {"monthly_charges", "internet_fiber", "spend_ratio", "avg_monthly_spend"}:
        return "Price relief: Targeted retention discount on next billing cycle"
    if drivers & {"contract_m2m", "tenure", "security_support_count"}:
        return "Contract upgrade: Annual plan bundle + free security/support add-on"
    return "Lifecycle check-in: VIP milestone reward or onboarding concierge"


def load_telco_records(
    csv_path: str, scale_factor: int = 1
) -> Tuple[List[str], List[List[float]], List[int], List[Tuple[float, float, int, int]]]:
    """Parse Telco-Customer-Churn.csv into feature matrix, labels, and raw CLV metadata."""
    base_ids: List[str] = []
    base_feats: List[List[float]] = []
    base_labels: List[int] = []
    base_meta: List[Tuple[float, float, int, int]] = []  # (tenure, monthly, is_m2m, is_two_yr)

    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            raise ValueError("Empty CSV file")
        for row in reader:
            if len(row) < 21:
                continue
            cid = row[0].strip()
            senior = 1.0 if row[2].strip() == "1" else 0.0
            partner = 1.0 if row[3].strip() == "Yes" else 0.0
            dependents = 1.0 if row[4].strip() == "Yes" else 0.0
            tenure = float(row[5].strip() or "0")
            internet = row[8].strip()
            internet_fiber = 1.0 if internet == "Fiber optic" else 0.0
            internet_none = 1.0 if internet == "No" else 0.0
            sec_sup = sum(1.0 for idx in (9, 10, 11, 12) if row[idx].strip() == "Yes")
            streaming = sum(1.0 for idx in (13, 14) if row[idx].strip() == "Yes")
            contract = row[15].strip()
            contract_m2m = 1.0 if contract == "Month-to-month" else 0.0
            contract_two = 1.0 if contract == "Two year" else 0.0
            paperless = 1.0 if row[16].strip() == "Yes" else 0.0
            payment_echeck = 1.0 if row[17].strip() == "Electronic check" else 0.0
            monthly = float(row[18].strip() or "0")
            tot_raw = row[19].strip()
            total = float(tot_raw) if tot_raw else monthly * max(tenure, 1.0)
            avg_spend = total / max(tenure, 1.0)
            spend_ratio = monthly / max(avg_spend, 1.0)
            churn = 1 if row[20].strip() == "Yes" else 0

            base_ids.append(cid)
            base_feats.append(
                [
                    tenure,
                    monthly,
                    total,
                    avg_spend,
                    spend_ratio,
                    senior,
                    partner,
                    dependents,
                    contract_m2m,
                    contract_two,
                    internet_fiber,
                    internet_none,
                    payment_echeck,
                    paperless,
                    sec_sup,
                    streaming,
                ]
            )
            base_labels.append(churn)
            base_meta.append((tenure, monthly, int(contract_m2m), int(contract_two)))

    scale = max(1, scale_factor)
    if scale == 1:
        return base_ids, base_feats, base_labels, base_meta

    ids: List[str] = []
    feats: List[List[float]] = []
    labels: List[int] = []
    meta: List[Tuple[float, float, int, int]] = []
    for rep in range(scale):
        m_mult = 1.0 if rep == 0 else (1.0 + ((rep % 7) - 3) * 0.015)
        t_delta = 0.0 if rep == 0 else float((rep % 5) - 2)
        for i in range(len(base_ids)):
            cid = base_ids[i] if rep == 0 else f"{base_ids[i]}-R{rep}"
            row = list(base_feats[i])
            if rep > 0:
                ten = max(0.0, row[0] + t_delta)
                mon = max(5.0, row[1] * m_mult)
                tot = max(mon, row[2] * m_mult)
                avg = tot / max(ten, 1.0)
                row[0] = ten
                row[1] = mon
                row[2] = tot
                row[3] = avg
                row[4] = mon / max(avg, 1.0)
                meta.append((ten, mon, base_meta[i][2], base_meta[i][3]))
            else:
                meta.append(base_meta[i])
            ids.append(cid)
            feats.append(row)
            labels.append(base_labels[i])
    return ids, feats, labels, meta


def _simulate_mc_chunk(
    probs: List[float],
    clvs: List[float],
    discount_rate: float,
    retention_lift: float,
    start_s: int,
    end_s: int,
    seed: int,
) -> List[float]:
    """Run Monte Carlo retention campaign scenarios [start_s, end_s) deterministically."""
    results: List[float] = []
    n = len(probs)
    for s in range(start_s, end_s):
        st = (seed ^ ((s + 1) * 0x9E3779B97F4A7C15)) & MASK64
        st, u0 = _xorshift64_next(st)
        st, u1 = _xorshift64_next(st)
        lift_s = retention_lift * (0.70 + 0.60 * u0)
        shock_s = 0.85 + 0.30 * u1
        gross = 0.0
        cost = 0.0
        for i in range(n):
            st, u = _xorshift64_next(st)
            p_eff = probs[i] * shock_s
            if p_eff > 1.0:
                p_eff = 1.0
            c_val = clvs[i]
            cost += c_val * discount_rate
            if u < p_eff:
                gross += c_val * lift_s
        results.append(gross - cost)
    return results


def run_clv_benchmark(
    csv_path: str,
    scale_factor: int = 1,
    epochs: int = 80,
    discount_rate: float = 0.15,
    retention_lift: float = 0.40,
    mc_scenarios: int = 1500,
    threads: int = 0,
    seed: int = 42,
) -> Dict[str, Any]:
    """End-to-end Pure Python CLV + Churn + Linear SHAP + Monte Carlo GIL benchmark."""
    n_threads = threads if threads > 0 else max(2, min(os.cpu_count() or 4, 16))

    # Stage 1: CSV ETL & Leak-Free Standardization
    t_etl0 = time.perf_counter()
    ids, feats, labels, meta = load_telco_records(csv_path, scale_factor=scale_factor)
    n_total = len(ids)

    train_idx: List[int] = []
    test_idx: List[int] = []
    for i in range(n_total):
        if i % 5 == 0:
            test_idx.append(i)
        else:
            train_idx.append(i)

    n_train = len(train_idx)
    n_test = len(test_idx)

    means = [0.0] * NUM_FEATURES
    for idx in train_idx:
        row = feats[idx]
        for j in range(NUM_FEATURES):
            means[j] += row[j]
    for j in range(NUM_FEATURES):
        means[j] /= max(n_train, 1)

    stds = [0.0] * NUM_FEATURES
    for idx in train_idx:
        row = feats[idx]
        for j in range(NUM_FEATURES):
            d = row[j] - means[j]
            stds[j] += d * d
    for j in range(NUM_FEATURES):
        s = math.sqrt(stds[j] / max(n_train, 1))
        stds[j] = s if s > 1e-6 else 1.0

    x_train = [
        [(feats[idx][j] - means[j]) / stds[j] for j in range(NUM_FEATURES)]
        for idx in train_idx
    ]
    y_train = [labels[idx] for idx in train_idx]

    x_test = [
        [(feats[idx][j] - means[j]) / stds[j] for j in range(NUM_FEATURES)]
        for idx in test_idx
    ]
    y_test = [labels[idx] for idx in test_idx]
    etl_ms = (time.perf_counter() - t_etl0) * 1000.0

    # Stage 2: L2-Regularized Logistic Regression Training
    t_train0 = time.perf_counter()
    weights = [0.0] * NUM_FEATURES
    bias = 0.0
    lr = 0.35
    l2 = 0.005
    inv_n = 1.0 / max(n_train, 1)

    for _ in range(epochs):
        grad_w = [0.0] * NUM_FEATURES
        grad_b = 0.0
        for i in range(n_train):
            row = x_train[i]
            z = bias
            for j in range(NUM_FEATURES):
                z += weights[j] * row[j]
            err = _sigmoid(z) - y_train[i]
            grad_b += err
            for j in range(NUM_FEATURES):
                grad_w[j] += err * row[j]
        bias -= lr * (grad_b * inv_n)
        for j in range(NUM_FEATURES):
            weights[j] -= lr * (grad_w[j] * inv_n + l2 * weights[j])
    train_ms = (time.perf_counter() - t_train0) * 1000.0

    # Stage 3: Churn Scoring, 12-Month CLV, Linear SHAP, 2x2 Matrix & ROI Curve
    t_score0 = time.perf_counter()
    test_probs: List[float] = []
    test_clvs: List[float] = []
    test_rar: List[float] = []
    brier_sum = 0.0

    for i in range(n_test):
        row = x_test[i]
        z = bias
        for j in range(NUM_FEATURES):
            z += weights[j] * row[j]
        p = _sigmoid(z)
        test_probs.append(p)
        diff = p - y_test[i]
        brier_sum += diff * diff

        tenure, monthly, is_m2m, is_two = meta[test_idx[i]]
        # Baseline 12-month discounted CLV if retained (independent of next-month churn risk)
        base_r = 0.90 + 0.08 * (tenure / (tenure + 12.0))
        c_adj = -0.02 if is_m2m else (0.03 if is_two else 0.01)
        r = min(0.992, max(0.84, base_r + c_adj))
        clv = 0.0
        r_pow = 1.0
        d_pow = 1.0
        for _m in range(12):
            r_pow *= r
            d_pow *= 1.01
            clv += monthly * (r_pow / d_pow)
        test_clvs.append(clv)
        test_rar.append(p * clv)

    roc_auc = _compute_roc_auc(y_test, test_probs)
    brier_score = brier_sum / max(n_test, 1)

    clv_cutoff = _median(test_clvs)
    risk_cutoff = _median(test_probs)

    quadrant_counts = {
        "High CLV / High Churn Risk": 0,
        "High CLV / Low Churn Risk": 0,
        "Low CLV / High Churn Risk": 0,
        "Low CLV / Low Churn Risk": 0,
    }
    for i in range(n_test):
        c_lbl = "High CLV" if test_clvs[i] >= clv_cutoff else "Low CLV"
        r_lbl = "High Churn Risk" if test_probs[i] >= risk_cutoff else "Low Churn Risk"
        quadrant_counts[f"{c_lbl} / {r_lbl}"] += 1

    order_rar = sorted(range(n_test), key=lambda i: test_rar[i], reverse=True)
    order_prob = sorted(range(n_test), key=lambda i: test_probs[i], reverse=True)

    n_top10 = max(1, int(math.ceil(n_test * 0.10)))
    precision_at_10 = sum(y_test[i] for i in order_prob[:n_top10]) / n_top10

    def _roi_for(indices: List[int]) -> Dict[str, Any]:
        tot_clv = sum(test_clvs[i] for i in indices)
        rar = sum(test_rar[i] for i in indices)
        cost = tot_clv * discount_rate
        gross = rar * retention_lift
        net = gross - cost
        return {
            "accounts": len(indices),
            "total_clv_12m": round(tot_clv, 2),
            "expected_revenue_at_risk": round(rar, 2),
            "retention_discount_cost": round(cost, 2),
            "gross_revenue_saved": round(gross, 2),
            "net_revenue_saved": round(net, 2),
        }

    roi_curve: List[Dict[str, Any]] = []
    for pct in (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50):
        k = max(1, int(math.ceil(n_test * pct)))
        m = _roi_for(order_rar[:k])
        m["target_pct"] = round(pct * 100.0, 1)
        roi_curve.append(m)

    optimal_row = max(roi_curve, key=lambda r: r["net_revenue_saved"])
    top10_value = _roi_for(order_rar[:n_top10])
    top10_churn = _roi_for(order_prob[:n_top10])

    # Linear SHAP feature attribution & CRM playbook for Top 10%
    playbook_counts: Dict[str, int] = {}
    top_targets: List[Dict[str, Any]] = []
    for rank, i in enumerate(order_rar[:n_top10]):
        row = x_test[i]
        contribs = [(weights[j] * row[j], FEATURE_NAMES[j]) for j in range(NUM_FEATURES)]
        contribs.sort(key=lambda x: x[0], reverse=True)
        d1 = contribs[0][1]
        d2 = contribs[1][1]
        action = _map_crm_action(d1, d2)
        playbook_counts[action] = playbook_counts.get(action, 0) + 1
        if rank < 12:
            top_targets.append(
                {
                    "customer_id": ids[test_idx[i]],
                    "churn_prob": round(test_probs[i], 4),
                    "predicted_clv_12m": round(test_clvs[i], 2),
                    "revenue_at_risk": round(test_rar[i], 2),
                    "top_drivers": f"{d1}, {d2}",
                    "recommended_action": action,
                }
            )

    # Global feature importance (mean |w_j * x_j|)
    global_shap = []
    for j in range(NUM_FEATURES):
        mean_abs = sum(abs(weights[j] * x_test[i][j]) for i in range(n_test)) / max(n_test, 1)
        global_shap.append(
            {
                "feature": FEATURE_NAMES[j],
                "mean_abs_shap": round(mean_abs, 4),
                "weight": round(weights[j], 4),
            }
        )
    global_shap.sort(key=lambda r: r["mean_abs_shap"], reverse=True)

    # Sample up to 320 scatter points for the dashboard 2x2 matrix SVG
    step = max(1, n_test // 320)
    scatter_points = []
    for i in range(0, n_test, step):
        if len(scatter_points) >= 320:
            break
        scatter_points.append(
            {
                "p": round(test_probs[i], 4),
                "clv": round(test_clvs[i], 2),
                "q": (
                    ("H" if test_clvs[i] >= clv_cutoff else "L")
                    + ("H" if test_probs[i] >= risk_cutoff else "L")
                ),
            }
        )

    score_ms = (time.perf_counter() - t_score0) * 1000.0

    # Stage 4: Monte Carlo Portfolio ROI Stress-Test (1T vs Multi-Thread GIL)
    mc_probs = [test_probs[i] for i in order_rar[:n_top10]]
    mc_clvs = [test_clvs[i] for i in order_rar[:n_top10]]

    t_mc1 = time.perf_counter()
    mc_vals_1t = _simulate_mc_chunk(
        mc_probs, mc_clvs, discount_rate, retention_lift, 0, mc_scenarios, seed
    )
    mc_single_s = max(time.perf_counter() - t_mc1, 1e-9)

    chunk_sz = max(1, (mc_scenarios + n_threads - 1) // n_threads)
    ranges = [
        (s, min(mc_scenarios, s + chunk_sz))
        for s in range(0, mc_scenarios, chunk_sz)
    ]

    t_mc_mt = time.perf_counter()
    mc_vals_mt: List[float] = []
    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        futs = [
            ex.submit(
                _simulate_mc_chunk,
                mc_probs,
                mc_clvs,
                discount_rate,
                retention_lift,
                a,
                b,
                seed,
            )
            for a, b in ranges
        ]
        for fut in futs:
            mc_vals_mt.extend(fut.result())
    mc_mt_s = max(time.perf_counter() - t_mc_mt, 1e-9)

    mc_sorted = sorted(mc_vals_1t)
    mc_mean = sum(mc_sorted) / max(len(mc_sorted), 1)
    p5_idx = max(0, min(len(mc_sorted) - 1, int(0.05 * len(mc_sorted))))
    p95_idx = max(0, min(len(mc_sorted) - 1, int(0.95 * len(mc_sorted))))
    prob_pos = sum(1 for v in mc_sorted if v > 0.0) / max(len(mc_sorted), 1)
    mc_checksum = round(sum(mc_vals_1t), 2)

    single_sps = mc_scenarios / mc_single_s
    mt_sps = mc_scenarios / mc_mt_s
    total_ms = etl_ms + train_ms + score_ms + (mc_mt_s * 1000.0)

    return {
        "device": "cpu",
        "accounts_total": n_total,
        "accounts_train": n_train,
        "accounts_test": n_test,
        "scale_factor": scale_factor,
        "epochs": epochs,
        "etl_ms": round(etl_ms, 2),
        "train_ms": round(train_ms, 2),
        "score_ms": round(score_ms, 2),
        "total_ms": round(total_ms, 2),
        "roc_auc": round(roc_auc, 4),
        "brier_score": round(brier_score, 4),
        "precision_at_10pct": round(precision_at_10, 4),
        "mean_clv_12m": round(sum(test_clvs) / max(n_test, 1), 2),
        "clv_median_cutoff": round(clv_cutoff, 2),
        "churn_prob_median_cutoff": round(risk_cutoff, 4),
        "top_10pct_value_risk": top10_value,
        "top_10pct_churn_only": top10_churn,
        "optimal_targeting_pct": optimal_row["target_pct"],
        "optimal_net_revenue_saved": optimal_row["net_revenue_saved"],
        "quadrant_counts": quadrant_counts,
        "playbook_counts": playbook_counts,
        "roi_curve": roi_curve,
        "top_targets": top_targets,
        "global_shap": global_shap[:8],
        "scatter_points": scatter_points,
        "monte_carlo": {
            "scenarios": mc_scenarios,
            "threads": n_threads,
            "single_ms": round(mc_single_s * 1000.0, 2),
            "parallel_ms": round(mc_mt_s * 1000.0, 2),
            "single_scen_per_sec": round(single_sps, 1),
            "parallel_scen_per_sec": round(mt_sps, 1),
            "scaling": round(mt_sps / max(single_sps, 1e-9), 2),
            "mean_net_saved": round(mc_mean, 2),
            "p5_var": round(mc_sorted[p5_idx], 2),
            "p95_upside": round(mc_sorted[p95_idx], 2),
            "prob_positive_roi": round(prob_pos * 100.0, 1),
            "checksum": mc_checksum,
        },
    }
