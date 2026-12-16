"""Repeated-seed summaries, paired tests and class-stratified bootstrap (paper Section 4.9)."""
from __future__ import annotations

import numpy as np
from scipy import stats as sps

from .evaluation import THRESHOLD_GRID  # noqa: F401  (re-exported for convenience)


# ----------------------------------------------------------------------------- five-seed summaries
def summary(values) -> dict:
    v = np.asarray(values, dtype=float)
    n = len(v)
    mean, sd = float(v.mean()), float(v.std(ddof=1)) if n > 1 else 0.0
    half = float(sps.t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else 0.0
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return {"n": n, "mean": mean, "sd": sd, "ci95_low": mean - half, "ci95_high": mean + half,
            "median": float(med), "q1": float(q1), "q3": float(q3), "iqr": float(q3 - q1)}


def holm(pvalues) -> np.ndarray:
    """Holm step-down adjusted p-values (family = all values passed)."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def paired(a, b) -> dict:
    """Paired comparison of matched seeds, difference = a - b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    if np.allclose(d, 0):
        t_p, w_p = 1.0, 1.0
    else:
        t_p = float(sps.ttest_rel(a, b).pvalue)
        w_p = float(sps.wilcoxon(a, b, method="exact", zero_method="wilcox").pvalue) if np.all(d != 0) else \
            float(sps.wilcoxon(a, b, zero_method="wilcox").pvalue)
    s = summary(d)
    return {"mean_diff": s["mean"], "sd_diff": s["sd"], "ci95_low": s["ci95_low"], "ci95_high": s["ci95_high"],
            "t_p": t_p, "wilcoxon_p": w_p, "n_positive": int((d > 0).sum()), "n": int(len(d))}


# ----------------------------------------------------------------------------- weighted metrics for bootstrap
class _Ranked:
    """Pre-sorted scores so that weighted AUROC/AUPRC of any resample is O(n) via group sums."""

    def __init__(self, p: np.ndarray, y: np.ndarray):
        order = np.argsort(-p, kind="mergesort")  # descending
        ps = p[order]
        new_group = np.r_[True, ps[1:] != ps[:-1]]
        self.group = np.empty(len(p), dtype=np.int64)
        self.group[order] = np.cumsum(new_group) - 1
        self.n_groups = int(new_group.sum())
        self.y = y.astype(bool)

    def auroc_auprc(self, w: np.ndarray) -> tuple[float, float]:
        pos = np.bincount(self.group, weights=w * self.y, minlength=self.n_groups)
        neg = np.bincount(self.group, weights=w * ~self.y, minlength=self.n_groups)
        P, N = pos.sum(), neg.sum()
        neg_below = N - np.cumsum(neg)  # negatives with strictly lower score (groups are descending)
        auroc = float(np.sum(pos * (neg_below + 0.5 * neg)) / (P * N))
        tp, fp = np.cumsum(pos), np.cumsum(neg)
        keep = (pos + neg) > 0
        prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        rec_diff = np.diff(np.r_[0.0, tp[keep] / P])
        auprc = float(np.sum(rec_diff * prec[keep]))
        return auroc, auprc


def bootstrap(y: np.ndarray, probs: dict[str, np.ndarray], thresholds: dict[str, float], reference: str,
              n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[list[dict], list[dict]]:
    """Shared class-stratified bootstrap of the test records for one training seed.

    The same resamples are applied to every model; thresholds stay fixed. Returns per-model
    percentile intervals and intervals for the paired difference (reference - model).
    """
    y = np.asarray(y).astype(int)
    rng = np.random.default_rng(seed)
    idx = [np.flatnonzero(y == c) for c in (0, 1)]
    ranked = {m: _Ranked(p, y) for m, p in probs.items()}
    preds = {m: (p >= thresholds[m]).astype(float) for m, p in probs.items()}
    sq = {m: (p - y) ** 2 for m, p in probs.items()}
    out = {m: np.empty((n_boot, 4)) for m in probs}
    for b in range(n_boot):
        w = np.zeros(len(y))
        for ix in idx:
            w[ix] = np.bincount(rng.integers(0, len(ix), len(ix)), minlength=len(ix))
        wy = w * y
        for m in probs:
            auroc, auprc = ranked[m].auroc_auprc(w)
            tp = float(np.sum(wy * preds[m]))
            fp = float(np.sum(w * (1 - y) * preds[m]))
            fn = float(np.sum(wy * (1 - preds[m])))
            f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
            out[m][b] = (auroc, auprc, f1, float(np.sum(w * sq[m]) / w.sum()))
    names = ("auroc", "auprc", "f1", "brier")
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    per_model, diffs = [], []
    for m, arr in out.items():
        for j, k in enumerate(names):
            per_model.append({"model": m, "metric": k, "ci_low": float(np.percentile(arr[:, j], lo)),
                              "ci_high": float(np.percentile(arr[:, j], hi))})
            if m != reference:
                d = out[reference][:, j] - arr[:, j]
                diffs.append({"model": m, "reference": reference, "metric": k, "reference_minus_model": float(d.mean()),
                              "ci_low": float(np.percentile(d, lo)), "ci_high": float(np.percentile(d, hi))})
    return per_model, diffs
