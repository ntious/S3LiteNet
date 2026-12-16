import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from s3litenet import degradation, stats
from s3litenet.evaluation import THRESHOLD_GRID, calibration, select_threshold


def test_threshold_grid_and_first_maximiser():
    assert THRESHOLD_GRID[0] == 0.01 and THRESHOLD_GRID[-1] == 0.99 and len(THRESHOLD_GRID) == 99
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    assert select_threshold(y, p) == 0.21  # every t in (0.20, 0.80] gives F1 = 1; the first wins


def test_weighted_bootstrap_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = np.round(rng.random(500), 2)  # ties on purpose
    w = rng.integers(0, 4, 500).astype(float)
    auroc, auprc = stats._Ranked(p, y).auroc_auprc(w)
    assert np.isclose(auroc, roc_auc_score(y, p, sample_weight=w))
    assert np.isclose(auprc, average_precision_score(y, p, sample_weight=w))


def test_calibration_perfect_model():
    rng = np.random.default_rng(1)
    p = rng.random(200_000)
    y = (rng.random(200_000) < p).astype(int)
    c = calibration(y, p)
    assert c["ece"] < 0.01 and abs(c["slope"] - 1) < 0.05 and abs(c["intercept"]) < 0.05


def test_degradation_is_shared_across_models_and_zero_severity_is_identity():
    X = np.random.default_rng(2).random((50, 12)).astype(np.float32)
    for kind, levels in degradation.SEVERITIES.items():
        assert np.array_equal(degradation.perturb(X, kind, 0.0, None), X)
        a = degradation.perturb(X, kind, levels[-1], degradation._rng("d", 13, kind, levels[-1]))
        b = degradation.perturb(X, kind, levels[-1], degradation._rng("d", 13, kind, levels[-1]))
        assert np.array_equal(a, b) and not np.array_equal(a, X)


def test_holm():
    assert np.allclose(stats.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
