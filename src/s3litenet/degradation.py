"""Controlled, non-adversarial input degradation (paper Section 4.8).

Applied to the processed, min-max-scaled test features, for every model, dataset and seed:

    missingness  x_ij <- 0 with probability r          r     in {0, .05, .10, .20, .30}
    gaussian     x_ij <- x_ij + N(0, sigma^2)           sigma in {0, .01, .02, .05, .10}
    jitter       x_ij <- x_ij * (1 + u),  u ~ U(-e, e)   e     in {0, .02, .05, .10}

No clamping is applied. The clean validation-selected threshold is reused at every severity.
The random draws depend only on (dataset, seed, perturbation, severity), so every model evaluated
with the same seed sees exactly the same corrupted test matrix.

Summary per (perturbation, metric): clean value, value and decrease at the maximum severity, minimum
observed value, and the normalised area under the performance-severity curve
    nAUC = (1 / (s_max - s_min)) * integral metric(s) ds   (trapezoidal rule).
"""
from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

from .evaluation import metrics

SEVERITIES = {
    "missingness": (0.0, 0.05, 0.10, 0.20, 0.30),
    "gaussian": (0.0, 0.01, 0.02, 0.05, 0.10),
    "jitter": (0.0, 0.02, 0.05, 0.10),
}
SUMMARY_METRICS = ("auroc", "auprc", "f1", "brier")


def _rng(dataset: str, seed: int, kind: str, level: float) -> np.random.Generator:
    key = [zlib.crc32(dataset.encode()), int(seed), zlib.crc32(kind.encode()), int(round(level * 1e6))]
    return np.random.default_rng(key)


def perturb(X: np.ndarray, kind: str, level: float, rng: np.random.Generator) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    if level == 0:
        return X.copy()
    if kind == "missingness":
        return np.where(rng.random(X.shape) < level, np.float32(0), X).astype(np.float32)
    if kind == "gaussian":
        return (X + rng.normal(0.0, level, X.shape)).astype(np.float32)
    if kind == "jitter":
        return (X * (1.0 + rng.uniform(-level, level, X.shape))).astype(np.float32)
    raise ValueError(kind)


def evaluate(predict, X: np.ndarray, y: np.ndarray, threshold: float, dataset: str, seed: int) -> pd.DataFrame:
    """``predict(X) -> probabilities``. Returns one row per (perturbation, severity)."""
    rows = []
    for kind, levels in SEVERITIES.items():
        for level in levels:
            Xp = perturb(X, kind, level, _rng(dataset, seed, kind, level))
            m = metrics(y, predict(Xp), threshold)
            rows.append({"perturbation": kind, "severity": level, **{k: m[k] for k in (*SUMMARY_METRICS, "precision",
                                                                                        "recall")}})
    return pd.DataFrame(rows)


def summarise(curve: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for kind, g in curve.groupby("perturbation", sort=False):
        g = g.sort_values("severity")
        s = g["severity"].to_numpy(float)
        for metric in SUMMARY_METRICS:
            v = g[metric].to_numpy(float)
            area = float(np.sum((v[1:] + v[:-1]) * np.diff(s)) / 2.0)
            rows.append({
                "perturbation": kind, "metric": metric, "max_severity": float(s[-1]),
                "clean": float(v[0]), "at_max": float(v[-1]),
                "decrease_at_max": float(v[0] - v[-1]),  # for brier a negative value means worse
                "min_observed": float(v.min()), "max_observed": float(v.max()),
                "normalised_auc": area / float(s[-1] - s[0]),
            })
    return pd.DataFrame(rows)
