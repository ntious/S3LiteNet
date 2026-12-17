"""Inference-only representations of a trained S3LiteNet (mask folding study).

FoldedS3LiteNet       W_fold = diag(sigmoid(alpha)) W,  b_fold = diag(sigmoid(alpha)) b;  no mask at run time.
PrecomputedMaskS3LiteNet  mask = sigmoid(alpha) computed once (buffer); still multiplied in every forward call.

Both keep the original module layout (block list, dropout call after each block, classifier, squeeze), the
original SSA parameters and the original classifier, so that the only difference from the original forward
path is the handling of the channel mask. Neither calls the original model internally. The original
S3LiteNet class and checkpoints are not modified.
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn

from s3litenet.models import AdaptiveSparseBlock, S3LiteNet, SelfShapingActivation


class FoldedBlock(nn.Module):
    def __init__(self, linear: nn.Linear, activation: nn.Module):
        super().__init__()
        self.linear = linear
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.linear(x))


class PrecomputedMaskBlock(nn.Module):
    def __init__(self, linear: nn.Linear, activation: nn.Module, mask: torch.Tensor):
        super().__init__()
        self.linear = linear
        self.activation = activation
        self.register_buffer("mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.linear(x) * self.mask)


class _Shell(nn.Module):
    def __init__(self, blocks, dropout, classifier):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        self.dropout = dropout
        self.classifier = classifier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x)
            x = self.dropout(x)
        return self.classifier(x).squeeze(-1)


class FoldedS3LiteNet(_Shell):
    pass


class PrecomputedMaskS3LiteNet(_Shell):
    pass


def _check_source(src: S3LiteNet):
    assert isinstance(src, S3LiteNet) and not src.training, "source must be an S3LiteNet in eval mode"
    assert all(isinstance(b, AdaptiveSparseBlock) for b in src.blocks), "source must use ASBs"
    assert all(isinstance(b.activation, SelfShapingActivation) for b in src.blocks), "source must use SSA"


def fold(src: S3LiteNet, dtype=torch.float32) -> FoldedS3LiteNet:
    """Fold each soft mask into its preceding affine map. Done once, outside any timed interval."""
    _check_source(src)
    blocks = []
    with torch.no_grad():
        for b in src.blocks:
            lin = nn.Linear(b.linear.in_features, b.linear.out_features).to(dtype)
            mask = torch.sigmoid(b.alpha.to(dtype))
            lin.weight.copy_(b.linear.weight.to(dtype) * mask[:, None])
            lin.bias.copy_(b.linear.bias.to(dtype) * mask)
            blocks.append(FoldedBlock(lin, copy.deepcopy(b.activation).to(dtype)))
    m = FoldedS3LiteNet(blocks, copy.deepcopy(src.dropout), copy.deepcopy(src.classifier).to(dtype)).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def precompute(src: S3LiteNet, dtype=torch.float32) -> PrecomputedMaskS3LiteNet:
    """Diagnostic: mask computed once before timing, still multiplied explicitly in every forward call."""
    _check_source(src)
    blocks = []
    with torch.no_grad():
        for b in src.blocks:
            lin = copy.deepcopy(b.linear).to(dtype)
            blocks.append(PrecomputedMaskBlock(lin, copy.deepcopy(b.activation).to(dtype),
                                               torch.sigmoid(b.alpha.to(dtype)).clone()))
    m = PrecomputedMaskS3LiteNet(blocks, copy.deepcopy(src.dropout), copy.deepcopy(src.classifier).to(dtype)).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def verify_fold(src: S3LiteNet, folded: FoldedS3LiteNet) -> dict:
    """Structural checks: transformed weights stored and used, SSA/classifier preserved, no mask parameters."""
    out = {}
    names = [n for n, _ in folded.named_parameters()] + [n for n, _ in folded.named_buffers()]
    out["no_mask_parameters"] = not any("alpha" in n or "mask" in n for n in names)
    with torch.no_grad():
        ok_w, ok_b, ok_ssa = True, True, True
        for b, f in zip(src.blocks, folded.blocks):
            mk = torch.sigmoid(b.alpha)
            ok_w &= torch.equal(f.linear.weight, b.linear.weight * mk[:, None])
            ok_b &= torch.equal(f.linear.bias, b.linear.bias * mk)
            for n in ("w", "b", "beta"):
                ok_ssa &= torch.equal(getattr(f.activation, n), getattr(b.activation, n))
        out["weights_folded"] = bool(ok_w)
        out["biases_folded"] = bool(ok_b)
        out["ssa_preserved"] = bool(ok_ssa)
        out["classifier_preserved"] = bool(torch.equal(folded.classifier.weight, src.classifier.weight)
                                           and torch.equal(folded.classifier.bias, src.classifier.bias))
        # the folded forward really uses the stored folded weights: perturb a copy and observe the output change
        probe = torch.linspace(0, 1, 12).reshape(1, 12)
        base = folded(probe)
        pert = copy.deepcopy(folded)
        pert.blocks[0].linear.weight.mul_(0.0)
        out["forward_uses_folded_weights"] = bool(not torch.equal(pert(probe), base))
        out["folded_differs_from_unmasked_weights"] = bool(not all(
            torch.equal(f.linear.weight, b.linear.weight) for b, f in zip(src.blocks, folded.blocks)))
    out["coefficients"] = sum(p.numel() for p in folded.parameters()) + sum(b.numel() for b in folded.buffers())
    return out


def coefficient_count(m: nn.Module) -> int:
    return sum(p.numel() for p in m.state_dict().values())


def tensor_count(m: nn.Module) -> int:
    return len(m.state_dict())
