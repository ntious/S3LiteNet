"""Model construction from a model name and a hyperparameter dictionary."""
from __future__ import annotations

from typing import Any, Mapping

import torch.nn as nn

from .baselines import MLP, LightGBMBinary, TabNetBinary
from .s3litenet import AdaptiveSparseBlock, LearnableCompanding, S3LiteNet, S3LiteNetPlus, SelfShapingActivation

# Model families evaluated in the paper. "s3litenet_no_asb" / "s3litenet_no_ssa" are ablations.
NEURAL_MODELS = ("s3litenet", "s3litenet_no_asb", "s3litenet_no_ssa", "mlp", "compact_mlp", "param_matched_mlp",
                 "tabnet", "s3litenet_plus")
ALL_MODELS = (*NEURAL_MODELS, "lightgbm")

DISPLAY_NAMES = {
    "s3litenet": "S3LiteNet",
    "s3litenet_no_asb": "S3LiteNet (No-ASB)",
    "s3litenet_no_ssa": "S3LiteNet (No-SSA)",
    "mlp": "MLP",
    "compact_mlp": "Compact MLP",
    "param_matched_mlp": "Param-matched MLP",
    "tabnet": "TabNet",
    "lightgbm": "LightGBM",
    "s3litenet_plus": "S3LiteNet+ (companding)",
}


def build_torch_model(name: str, input_dim: int, hp: Mapping[str, Any]) -> nn.Module:
    """Instantiate a neural model. ``hp`` holds architecture hyperparameters (see configs/selected/)."""
    if name == "s3litenet_plus":
        return S3LiteNetPlus(input_dim, hidden_dims=(int(hp["h1"]), int(hp["h2"])), tau=float(hp.get("tau", 0.5)),
                             dropout=float(hp.get("dropout", 0.0)),
                             companding_init_log_k=float(hp.get("companding_init_log_k", 0.0)))
    if name.startswith("s3litenet"):
        return S3LiteNet(
            input_dim,
            hidden_dims=(int(hp["h1"]), int(hp["h2"])),
            use_asb=name != "s3litenet_no_asb",
            use_ssa=name not in ("s3litenet_no_asb", "s3litenet_no_ssa"),
            tau=float(hp.get("tau", 0.5)),
            dropout=float(hp.get("dropout", 0.0)),
        )
    if name in ("mlp", "compact_mlp", "param_matched_mlp"):
        return MLP(input_dim, (int(hp["h1"]), int(hp["h2"])), dropout=float(hp.get("dropout", 0.0)))
    if name == "tabnet":
        keys = ("n_d", "n_a", "n_steps", "gamma", "n_independent", "n_shared", "virtual_batch_size", "lambda_sparse")
        return TabNetBinary(input_dim, **{k: hp[k] for k in keys if k in hp})
    raise ValueError(f"Unknown neural model '{name}'")


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


__all__ = ["S3LiteNet", "S3LiteNetPlus", "LearnableCompanding", "AdaptiveSparseBlock", "SelfShapingActivation",
           "MLP", "TabNetBinary", "LightGBMBinary",
           "build_torch_model", "count_trainable_parameters", "NEURAL_MODELS", "ALL_MODELS", "DISPLAY_NAMES"]
