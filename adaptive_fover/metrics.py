"""Metrics and statistics: accuracy with bootstrap CIs, paired tests, FLOPs, calibration, error detection."""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Optional

import numpy as np

# ----------------------------------------------------------------------------- accuracy
def per_problem_accuracy(records: Iterable[dict]) -> dict[str, float]:
    """avg@k: mean correctness over the samples of each problem."""
    by = defaultdict(list)
    for r in records:
        by[r["id"]].append(float(r["correct"]))
    return {k: float(np.mean(v)) for k, v in by.items()}


def bootstrap_ci(values: np.ndarray, n_boot: int = 10000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(values.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], n_boot: int = 10000, seed: int = 0) -> dict:
    """Difference mean(a) - mean(b) over shared problems, 95% CI and two-sided p-value."""
    keys = sorted(set(a) & set(b))
    d = np.array([a[k] - b[k] for k in keys])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return {"n": len(keys), "diff": float(d.mean()), "ci_low": float(np.quantile(boots, 0.025)),
            "ci_high": float(np.quantile(boots, 0.975)), "p_value": float(min(1.0, p))}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


# ----------------------------------------------------------------------------- compute
def flops(record: dict, n_policy: float, n_prm: float = 0.0, n_translator: float = 0.0) -> float:
    """Approximate inference FLOPs = 2 * params * tokens processed, per model (Kaplan-style)."""
    return (2 * n_policy * record.get("policy_forward_tokens", 0)
            + 2 * n_prm * record.get("prm_forward_tokens", 0)
            + 2 * n_translator * record.get("translator_tokens", 0))


PARAMS = {  # parameter counts, used for FLOPs
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B": 1.78e9,
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B": 7.62e9,
    "ryokamoi/Qwen-2.5-7B-FoVer-PRM-2026": 7.62e9,
    "ryokamoi/Llama-3.1-8B-FoVer-PRM-2026": 8.03e9,
    "Qwen/Qwen2.5-Math-PRM-7B": 7.62e9,
    "Qwen/Qwen2.5-0.5B-Instruct": 0.49e9,
    "Qwen/Qwen2.5-Coder-7B-Instruct": 7.62e9,
}


# ----------------------------------------------------------------------------- calibration
def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    probs, labels = np.asarray(probs, float), np.asarray(labels, float)
    bins = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (probs > lo) & (probs <= hi) if lo > 0 else (probs >= lo) & (probs <= hi)
        if m.any():
            total += m.mean() * abs(probs[m].mean() - labels[m].mean())
    return float(total)


# ----------------------------------------------------------------------------- Tier-1 error detection
def error_detection(step_scores: list[float], step_correct: list[bool], threshold: Optional[float] = None,
                    max_far: float = 0.15) -> dict:
    """Treat 'wrong step' as the positive class. Score of wrongness = 1 - v."""
    from sklearn.metrics import roc_auc_score
    s = 1 - np.asarray(step_scores, float)
    y = 1 - np.asarray(step_correct, int)          # 1 = wrong step
    out = {"n_steps": int(len(y)), "n_wrong": int(y.sum())}
    if 0 < y.sum() < len(y):
        out["auroc_wrong"] = float(roc_auc_score(y, s))
        # best recall with false-alarm rate <= max_far
        neg = np.sort(s[y == 0])[::-1]
        k = int(np.floor(max_far * len(neg)))
        thr_far = neg[k] if k < len(neg) else -np.inf
        out[f"recall_at_far{max_far}"] = float((s[y == 1] > thr_far).mean())
        out["threshold_v_at_far"] = float(1 - thr_far) if np.isfinite(thr_far) else None
    if threshold is not None:
        pred_wrong = (np.asarray(step_scores) < threshold).astype(int)
        tp = int(((pred_wrong == 1) & (y == 1)).sum()); fp = int(((pred_wrong == 1) & (y == 0)).sum())
        out.update({"threshold_v": threshold,
                    "recall_wrong": tp / max(1, int(y.sum())),
                    "false_alarm_rate": fp / max(1, int((y == 0).sum()))})
    return out


def processbench_f1(pred_first_error: list[int], gold_first_error: list[int]) -> dict:
    """ProcessBench metric: harmonic mean of accuracy on erroneous (label>=0) and correct (label=-1) samples."""
    p, g = np.asarray(pred_first_error), np.asarray(gold_first_error)
    err, cor = g >= 0, g == -1
    acc_err = float((p[err] == g[err]).mean()) if err.any() else float("nan")
    acc_cor = float((p[cor] == -1).mean()) if cor.any() else float("nan")
    f1 = 2 * acc_err * acc_cor / (acc_err + acc_cor) if (acc_err + acc_cor) > 0 else 0.0
    return {"acc_erroneous": acc_err, "acc_correct": acc_cor, "f1": f1, "n": int(len(g))}


def first_error_from_scores(scores: list[float], threshold: float) -> int:
    for i, v in enumerate(scores):
        if v < threshold:
            return i
    return -1
