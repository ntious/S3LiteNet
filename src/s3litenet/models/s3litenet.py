"""S3LiteNet: Adaptive Sparse Blocks (ASB) with Self-Shaping Activations (SSA).

Paper references (Section 3):
    Eq. (6)  dense affine transform        h = W x + b
    Eq. (7)  soft channel mask             m = sigmoid(alpha)
    Eq. (8)  channel modulation            h~ = m * h
    Eq. (9)  thresholded mask (optional)   m* = 1[m >= tau]
    Eq. (10) mask regulariser              R = sum_k m_k
    Eq. (11)-(12) SSA                      f(z) = sigmoid(w z + b) * z + beta * sigmoid(z)

Three forward paths are distinguished (Section 3.6):
    training             soft masks, dropout active   -> model.train(); model(x)
    clean evaluation     soft masks, dropout off      -> model.eval();  model(x)
    thresholded masks    binary masks, dropout off    -> model.eval();  model(x, hard_masks=True)
All reported predictive metrics and latencies use the clean-evaluation (soft-mask) path unless a
result is explicitly labelled as thresholded.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


class SelfShapingActivation(nn.Module):
    """Per-channel f(z) = sigmoid(w*z + b) * z + beta * sigmoid(z); init w=1, b=0, beta=1."""

    def __init__(self, num_features: int):
        super().__init__()
        self.w = nn.Parameter(torch.ones(num_features))
        self.b = nn.Parameter(torch.zeros(num_features))
        self.beta = nn.Parameter(torch.ones(num_features))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.w * z + self.b) * z + self.beta * torch.sigmoid(z)


class AdaptiveSparseBlock(nn.Module):
    """Linear -> global learned channel mask -> SSA (or ReLU when ``use_ssa=False``)."""

    def __init__(self, in_features: int, out_features: int, *, use_ssa: bool = True,
                 alpha_init: float = 2.0, tau: float = 0.5):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.alpha = nn.Parameter(torch.full((out_features,), float(alpha_init)))
        self.activation = SelfShapingActivation(out_features) if use_ssa else nn.ReLU()
        self.tau = float(tau)

    def soft_mask(self) -> torch.Tensor:
        return torch.sigmoid(self.alpha)

    def hard_mask(self) -> torch.Tensor:
        return (self.soft_mask() >= self.tau).to(self.alpha.dtype)

    def forward(self, x: torch.Tensor, hard_masks: bool = False) -> torch.Tensor:
        m = self.hard_mask() if hard_masks else self.soft_mask()
        return self.activation(self.linear(x) * m)

    def sparsity_loss(self) -> torch.Tensor:
        return self.soft_mask().sum()


class S3LiteNet(nn.Module):
    """Shallow ASB network returning one logit per record (shape [B]).

    ``use_asb=False`` gives the No-ASB ablation (each block becomes Linear -> ReLU);
    ``use_ssa=False`` gives the No-SSA ablation (the ASB mask is kept, SSA is replaced by ReLU).
    """

    def __init__(self, input_dim: int, hidden_dims: Sequence[int] = (12, 6), *, use_asb: bool = True,
                 use_ssa: bool = True, tau: float = 0.5, dropout: float = 0.0):
        super().__init__()
        dims = [int(input_dim), *map(int, hidden_dims)]
        blocks: list[nn.Module] = []
        for d_in, d_out in zip(dims[:-1], dims[1:]):
            if use_asb:
                blocks.append(AdaptiveSparseBlock(d_in, d_out, use_ssa=use_ssa, tau=tau))
            else:
                blocks.append(nn.Sequential(nn.Linear(d_in, d_out), nn.ReLU()))
        self.blocks = nn.ModuleList(blocks)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(dims[-1], 1)

    def forward(self, x: torch.Tensor, hard_masks: bool = False) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x, hard_masks) if isinstance(blk, AdaptiveSparseBlock) else blk(x)
            x = self.dropout(x)
        return self.classifier(x).squeeze(-1)

    def sparsity_loss(self) -> torch.Tensor:
        terms = [b.sparsity_loss() for b in self.blocks if isinstance(b, AdaptiveSparseBlock)]
        return torch.stack(terms).sum() if terms else self.classifier.weight.new_zeros(())


class LearnableCompanding(nn.Module):
    """Per-feature learnable log companding  g_j(x) = sign(x) * log1p(k_j |x|) / log1p(k_j),  k_j = exp(c_j).

    Min-max-scaled flow features (bytes, rates, inter-arrival times) are heavy-tailed, so most records sit
    close to 0. g_j fixes 0 and 1 and is monotone; k_j -> 0 recovers the identity, larger k_j expands the
    low range. The odd extension keeps it defined for negative inputs produced by the degradation tests.
    Adds one parameter per input feature.
    """

    def __init__(self, num_features: int, init_log_k: float = 0.0):
        super().__init__()
        self.log_k = nn.Parameter(torch.full((num_features,), float(init_log_k)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = torch.exp(self.log_k)
        return torch.sign(x) * torch.log1p(k * x.abs()) / torch.log1p(k)


class S3LiteNetPlus(S3LiteNet):
    """Improved variant (reported separately from S3LiteNet): learnable input companding before the ASBs.

    Developed and selected on validation data only; 12 -> 12 -> 6 -> 1 with 12 inputs has 325 parameters.
    """

    def __init__(self, input_dim: int, hidden_dims: Sequence[int] = (12, 6), *, companding_init_log_k: float = 0.0,
                 **kw):
        super().__init__(input_dim, hidden_dims, **kw)
        self.companding = LearnableCompanding(input_dim, companding_init_log_k)

    def forward(self, x: torch.Tensor, hard_masks: bool = False) -> torch.Tensor:
        return super().forward(self.companding(x), hard_masks)
