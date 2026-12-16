"""Baseline classifiers: dense ReLU MLPs, TabNet and LightGBM."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn


class MLP(nn.Module):
    """Dense ReLU MLP with dropout after each hidden layer; returns logits of shape [B].

    The MLP, Compact MLP and Parameter-matched MLP baselines all use this class and differ only in the
    trainable-parameter budget imposed during hyperparameter selection (see configs/search_spaces.yaml).
    """

    def __init__(self, input_dim: int, hidden_dims: Sequence[int], dropout: float = 0.0):
        super().__init__()
        dims = [int(input_dim), *map(int, hidden_dims)]
        layers: list[nn.Module] = []
        for d_in, d_out in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(d_in, d_out), nn.ReLU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(dims[-1], 1))
        self.net = nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class TabNetBinary(nn.Module):
    """pytorch-tabnet's TabNet network trained with the shared BCE loop; returns logits [B]."""

    def __init__(self, input_dim: int, n_d: int = 8, n_a: int = 8, n_steps: int = 3, gamma: float = 1.3,
                 n_independent: int = 2, n_shared: int = 2, virtual_batch_size: int = 128,
                 lambda_sparse: float = 1e-3):
        super().__init__()
        from pytorch_tabnet.tab_network import TabNet

        self.lambda_sparse = float(lambda_sparse)
        self.tabnet = TabNet(
            input_dim=input_dim, output_dim=1, n_d=n_d, n_a=n_a, n_steps=n_steps, gamma=gamma,
            n_independent=n_independent, n_shared=n_shared, virtual_batch_size=virtual_batch_size,
            momentum=0.02, mask_type="sparsemax", group_attention_matrix=torch.eye(input_dim),
        )
        self._m_loss: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # pytorch-tabnet keeps these matrices as plain attributes; keep them on the input's device.
        emb, enc = self.tabnet.embedder, self.tabnet.tabnet.encoder
        if emb.embedding_group_matrix.device != x.device:
            emb.embedding_group_matrix = emb.embedding_group_matrix.to(x.device)
        if enc.group_attention_matrix.device != x.device:
            enc.group_attention_matrix = enc.group_attention_matrix.to(x.device)
        out, m_loss = self.tabnet(x)
        self._m_loss = m_loss
        return out.view(-1)

    def sparsity_loss(self) -> torch.Tensor:
        """TabNet's attention-sparsity term, already scaled by ``lambda_sparse`` (coefficient 1 in the loop)."""
        if self._m_loss is None:
            return next(self.parameters()).new_zeros(())
        return self.lambda_sparse * self._m_loss


class LightGBMBinary:
    """Thin wrapper so LightGBM exposes the same predict_proba(X) -> P(y=1) interface."""

    def __init__(self, seed: int, **params):
        import lightgbm as lgb

        self.params = dict(params)
        self.model = lgb.LGBMClassifier(objective="binary", random_state=int(seed), n_jobs=1, verbose=-1,
                                        deterministic=True, force_row_wise=True, **self.params)

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "LightGBMBinary":
        self.model.fit(X, y, sample_weight=sample_weight)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        import warnings

        with warnings.catch_warnings():  # LightGBM names NumPy columns "Column_i"; sklearn then warns spuriously
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            return self.model.predict_proba(X)[:, 1]
