"""Inference-only re-parameterisations of a trained S3LiteNet (supplementary analysis).

Folding uses the identity  m * (W x + b) = (diag(m) W) x + diag(m) b,  m = sigmoid(alpha),  so the soft
channel mask (Eqs. 7-8) can be absorbed into the preceding affine map after training:

    fold(net)        W' = diag(m) W, b' = diag(m) b; no mask at run time (313 -> 295 stored coefficients,
                     dense linear MACs unchanged at 222).
    precompute(net)  diagnostic: m is computed once and stored, but still multiplied in every forward call.

Both keep the original layout (blocks, dropout call after each block, classifier, squeeze) and copy the SSA
parameters and the classifier unchanged, so the only difference from the clean-evaluation path is how the mask
is applied. The source model is never modified. Neither form is a newly trained or pruned model: both are
exact algebraic rewrites whose outputs differ from the original only by floating-point rounding order.
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn

from .s3litenet import AdaptiveSparseBlock, S3LiteNet, SelfShapingActivation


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


class _InferenceShell(nn.Module):
    def __init__(self, blocks: list[nn.Module], dropout: nn.Module, classifier: nn.Linear):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        self.dropout = dropout
        self.classifier = classifier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = self.dropout(blk(x))
        return self.classifier(x).squeeze(-1)


class FoldedS3LiteNet(_InferenceShell):
    """Mask-folded S3LiteNet (inference only)."""


class PrecomputedMaskS3LiteNet(_InferenceShell):
    """S3LiteNet with the soft mask precomputed but still applied explicitly (diagnostic arm)."""


def _check_source(src: nn.Module) -> None:
    if not isinstance(src, S3LiteNet) or src.training:
        raise ValueError("source must be an S3LiteNet in eval mode")
    if not all(isinstance(b, AdaptiveSparseBlock) and isinstance(b.activation, SelfShapingActivation)
               for b in src.blocks):
        raise ValueError("source must use ASBs with SSA (the full S3LiteNet, not an ablation)")


def _freeze(m: nn.Module) -> nn.Module:
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def fold(src: S3LiteNet, dtype: torch.dtype = torch.float32) -> FoldedS3LiteNet:
    """Fold every soft mask into its preceding affine map. Done once, outside any timed interval."""
    _check_source(src)
    blocks = []
    with torch.no_grad():
        for b in src.blocks:
            lin = nn.Linear(b.linear.in_features, b.linear.out_features).to(dtype)
            mask = torch.sigmoid(b.alpha.to(dtype))
            lin.weight.copy_(b.linear.weight.to(dtype) * mask[:, None])
            lin.bias.copy_(b.linear.bias.to(dtype) * mask)
            blocks.append(FoldedBlock(lin, copy.deepcopy(b.activation).to(dtype)))
    return _freeze(FoldedS3LiteNet(blocks, copy.deepcopy(src.dropout), copy.deepcopy(src.classifier).to(dtype)))


def precompute(src: S3LiteNet, dtype: torch.dtype = torch.float32) -> PrecomputedMaskS3LiteNet:
    """Diagnostic: the mask is computed once, then multiplied explicitly in every forward call."""
    _check_source(src)
    blocks = []
    with torch.no_grad():
        for b in src.blocks:
            blocks.append(PrecomputedMaskBlock(copy.deepcopy(b.linear).to(dtype), copy.deepcopy(b.activation).to(dtype),
                                               torch.sigmoid(b.alpha.to(dtype)).clone()))
    return _freeze(PrecomputedMaskS3LiteNet(blocks, copy.deepcopy(src.dropout),
                                            copy.deepcopy(src.classifier).to(dtype)))


def stored_coefficients(m: nn.Module) -> int:
    """Number of stored values in the state dict (parameters and buffers)."""
    return sum(t.numel() for t in m.state_dict().values())


def verify_fold(src: S3LiteNet, folded: FoldedS3LiteNet) -> dict:
    """Structural checks: folded tensors stored exactly and used, SSA and classifier unchanged, no mask left."""
    names = list(folded.state_dict())
    out = {"no_mask_tensors": not any("alpha" in n or "mask" in n for n in names)}
    with torch.no_grad():
        ok_w = ok_b = ok_ssa = True
        for b, f in zip(src.blocks, folded.blocks):
            m = torch.sigmoid(b.alpha)
            ok_w &= torch.equal(f.linear.weight, b.linear.weight * m[:, None])
            ok_b &= torch.equal(f.linear.bias, b.linear.bias * m)
            ok_ssa &= all(torch.equal(getattr(f.activation, k), getattr(b.activation, k)) for k in ("w", "b", "beta"))
        out["weights_folded"], out["biases_folded"], out["ssa_unchanged"] = bool(ok_w), bool(ok_b), bool(ok_ssa)
        out["classifier_unchanged"] = bool(torch.equal(folded.classifier.weight, src.classifier.weight)
                                           and torch.equal(folded.classifier.bias, src.classifier.bias))
        probe = torch.linspace(0, 1, src.blocks[0].linear.in_features).reshape(1, -1)
        pert = copy.deepcopy(folded)
        pert.blocks[0].linear.weight.zero_()
        out["forward_uses_folded_weights"] = bool(not torch.equal(pert(probe), folded(probe)))
    return out
