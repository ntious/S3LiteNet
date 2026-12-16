"""Training loops (paper Sections 3.7 and 4.4).

Neural models: Adam, binary cross-entropy with logits and the training-derived positive-class weight
w+ = N_benign / N_anomaly, plus ``reg_scale * model.sparsity_loss()`` when the model defines one
(S3LiteNet mask L1 term; TabNet attention-sparsity term). At most ``epochs`` epochs; early stopping on
validation loss with ``patience``; the minimum-validation-loss checkpoint is restored.

LightGBM: native binary objective with ``scale_pos_weight = w+`` so every model sees the same class weighting.
"""
from __future__ import annotations

import copy
import math
from typing import Any, Callable, Mapping

import numpy as np
import torch
import torch.nn as nn

from .models import LightGBMBinary, build_torch_model
from .utils import set_seed


def pos_weight(y: np.ndarray) -> float:
    n_pos = int((y == 1).sum())
    return float((y == 0).sum()) / max(n_pos, 1)


@torch.no_grad()
def predict_logits(model: nn.Module, X: np.ndarray, batch_size: int = 16384, **forward_kwargs) -> np.ndarray:
    """Clean-evaluation path: eval mode (dropout off), soft masks unless ``hard_masks=True`` is passed."""
    model.eval()
    xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    return torch.cat([model(xt[i:i + batch_size], **forward_kwargs) for i in range(0, len(xt), batch_size)]).numpy()


def predict_proba(model: Any, X: np.ndarray, **forward_kwargs) -> np.ndarray:
    if isinstance(model, LightGBMBinary):
        return model.predict_proba(X).astype(np.float64)
    return torch.sigmoid(torch.from_numpy(predict_logits(model, X, **forward_kwargs))).numpy().astype(np.float64)


def train_torch(name: str, hp: Mapping[str, Any], X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray,
                y_va: np.ndarray, seed: int, epochs: int = 12, patience: int = 4,
                on_epoch: Callable[[int, nn.Module], None] | None = None) -> tuple[nn.Module, list[dict]]:
    """Train one neural model; returns the best (min validation loss) model and the epoch history."""
    set_seed(seed)
    model = build_torch_model(name, X_tr.shape[1], hp)
    opt = torch.optim.Adam(model.parameters(), lr=float(hp["lr"]), weight_decay=float(hp.get("weight_decay", 0.0)))
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight(y_tr), dtype=torch.float32))
    reg_scale = float(hp.get("reg_scale", 1.0 if name == "tabnet" else 0.0))
    bs = int(hp["batch_size"])

    Xt, yt = torch.from_numpy(np.ascontiguousarray(X_tr, dtype=np.float32)), torch.from_numpy(y_tr.astype(np.float32))
    Xv, yv = torch.from_numpy(np.ascontiguousarray(X_va, dtype=np.float32)), torch.from_numpy(y_va.astype(np.float32))
    gen = torch.Generator().manual_seed(seed)

    best_loss, best_state, best_epoch, stale, history = math.inf, None, 0, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(Xt), generator=gen)
        total, n = 0.0, 0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            if name == "tabnet" and len(idx) < 2:  # batch-norm needs >1 sample
                continue
            opt.zero_grad(set_to_none=True)
            loss = crit(model(Xt[idx]), yt[idx])
            if reg_scale > 0 and hasattr(model, "sparsity_loss"):
                loss = loss + reg_scale * model.sparsity_loss()
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
            n += len(idx)

        model.eval()
        with torch.no_grad():
            val_loss = float(sum(crit(model(Xv[i:i + 16384]), yv[i:i + 16384]) * len(Xv[i:i + 16384])
                                 for i in range(0, len(Xv), 16384)) / len(Xv))
        history.append({"epoch": epoch, "train_loss": total / max(n, 1), "val_loss": val_loss})
        if val_loss < best_loss:
            best_loss, best_state, best_epoch, stale = val_loss, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            stale += 1
        if on_epoch is not None:
            on_epoch(epoch, model)
        if stale >= patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    history.append({"best_epoch": best_epoch, "best_val_loss": best_loss})
    return model, history


def train_lightgbm(hp: Mapping[str, Any], X_tr: np.ndarray, y_tr: np.ndarray, seed: int) -> LightGBMBinary:
    params = {k: v for k, v in hp.items() if k not in ("threshold",)}
    params["scale_pos_weight"] = pos_weight(y_tr)
    return LightGBMBinary(seed=seed, **params).fit(X_tr, y_tr)
