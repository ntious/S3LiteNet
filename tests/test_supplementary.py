"""Supplementary analyses: mask folding is an exact rewrite, and the overlap counts are correct."""
import copy

import numpy as np
import pytest
import torch
from scipy import stats as sps

from s3litenet.efficiency import dense_linear_macs
from s3litenet.models import S3LiteNet, build_torch_model
from s3litenet.models.folding import fold, precompute, stored_coefficients, verify_fold
from s3litenet.supplementary import MIN_EXACT_WILCOXON_P_5, overlap_composition


def _trained_like(seed: int = 0) -> S3LiteNet:
    torch.manual_seed(seed)
    net = S3LiteNet(12, (12, 6), dropout=0.031)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.3 * torch.randn_like(p))
        for b in net.blocks:
            b.alpha.copy_(torch.linspace(-4, 4, b.alpha.numel()))
    return net.eval()


def test_folded_counts_macs_and_structure():
    net = _trained_like()
    f = fold(net)
    assert stored_coefficients(net) == 313 and stored_coefficients(f) == 313 - (12 + 6) == 295
    assert dense_linear_macs(f, 12) == dense_linear_macs(net, 12) == 222
    assert len(net.state_dict()) - len(f.state_dict()) == 2
    assert all(verify_fold(net, f).values())
    assert not any(p.requires_grad for p in f.parameters())


def test_fold_is_exact_in_float64_and_close_in_float32():
    net = _trained_like(1)
    x = torch.rand(512, 12, dtype=torch.float64) * 4 - 2
    n64 = copy.deepcopy(net).double()
    with torch.no_grad():
        assert torch.allclose(n64(x), fold(n64, torch.float64)(x), atol=1e-12, rtol=0)
        assert torch.allclose(net(x.float()), fold(net)(x.float()), atol=1e-5, rtol=1e-5)


def test_precomputed_mask_is_bitwise_identical_and_source_untouched():
    net = _trained_like(2)
    before = copy.deepcopy(net.state_dict())
    x = torch.rand(256, 12)
    with torch.no_grad():
        assert torch.equal(precompute(net)(x), net(x))
        fold(net)
    assert all(torch.equal(before[k], v) for k, v in net.state_dict().items())


def test_fold_rejects_ablations_and_training_mode():
    with pytest.raises(ValueError):
        fold(build_torch_model("s3litenet_no_ssa", 12, {"h1": 12, "h2": 6}).eval())
    with pytest.raises(ValueError):
        fold(S3LiteNet(12, (12, 6)).train())


def test_overlap_composition_counts():
    X_tr = np.array([[0.0] * 12, [1.0] * 12, [1.0] * 12, [2.0] * 12], dtype=np.float32)
    y_tr = np.array([0, 1, 0, 1])                       # vector [1]*12 has conflicting training labels
    X_te = np.array([[0.0] * 12, [1.0] * 12, [2.0] * 12, [3.0] * 12, [0.0] * 12], dtype=np.float32)
    y_te = np.array([1, 1, 1, 0, 0])
    c, ov = overlap_composition(X_tr, y_tr, X_te, y_te)
    assert ov.tolist() == [True, True, True, False, True]
    assert (c["overlap_rows"], c["unseen_rows"], c["unseen_positives"]) == (4, 1, 0)
    assert c["overlap_rows_with_conflicting_train_labels"] == 1
    assert c["overlap_rows_with_only_opposite_train_label"] == 1   # first test row: label 1, training label 0 only


def test_minimum_exact_wilcoxon_p_with_five_seeds():
    p = sps.wilcoxon([1.0, 2, 3, 4, 5], [0.0] * 5, method="exact", zero_method="wilcox").pvalue
    assert p == pytest.approx(MIN_EXACT_WILCOXON_P_5) == 0.0625
