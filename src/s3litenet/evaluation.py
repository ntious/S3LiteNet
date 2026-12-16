"""Threshold selection and predictive metrics (paper Sections 4.5 and 4.6)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, f1_score, roc_auc_score

THRESHOLD_GRID = np.round(np.linspace(0.01, 0.99, 99), 2)


def select_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    """Threshold maximising validation F1 over {0.01, ..., 0.99}; the first maximiser wins ties.

    Applied identically to every model, including LightGBM. Test labels are never used.
    """
    scores = [f1_score(y_val, (p_val >= t).astype(int), zero_division=0) for t in THRESHOLD_GRID]
    return float(THRESHOLD_GRID[int(np.argmax(scores))])


def metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    y = np.asarray(y).astype(int)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "brier": float(brier_score_loss(y, p)),
        "accuracy": float((tp + tn) / len(y)),
        "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def calibration(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> dict:
    """ECE / MCE with equal-width bins, plus logistic calibration slope and intercept.

    Slope/intercept: unpenalised logistic regression of y on logit(p) (Cox calibration).
    """
    y = np.asarray(y).astype(float)
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    ece, mce, bins = 0.0, 0.0, []
    for b in range(n_bins):
        sel = idx == b
        if not sel.any():
            bins.append({"bin": b, "n": 0, "mean_pred": None, "frac_pos": None})
            continue
        conf, acc = float(p[sel].mean()), float(y[sel].mean())
        gap = abs(acc - conf)
        ece += sel.mean() * gap
        mce = max(mce, gap)
        bins.append({"bin": b, "n": int(sel.sum()), "mean_pred": conf, "frac_pos": acc})
    slope, intercept = _logistic_fit(np.log(p / (1 - p)), y)
    return {"ece": float(ece), "mce": float(mce), "slope": slope, "intercept": intercept, "bins": bins}


def _logistic_fit(x: np.ndarray, y: np.ndarray, iters: int = 100) -> tuple[float, float]:
    """Newton-Raphson for y ~ Bernoulli(sigmoid(a + b x)); returns (b, a)."""
    a, b = 0.0, 1.0
    for _ in range(iters):
        z = np.clip(a + b * x, -30, 30)
        mu = 1.0 / (1.0 + np.exp(-z))
        w = mu * (1 - mu) + 1e-12
        g = np.array([np.sum(y - mu), np.sum((y - mu) * x)])
        H = np.array([[np.sum(w), np.sum(w * x)], [np.sum(w * x), np.sum(w * x * x)]])
        step = np.linalg.solve(H, g)
        a, b = a + step[0], b + step[1]
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(b), float(a)
