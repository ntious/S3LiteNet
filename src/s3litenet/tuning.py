"""Optuna hyperparameter selection on UNSW-NB15 train/validation (paper Section 4.2)."""
from __future__ import annotations

import itertools
import logging
from typing import Any

import numpy as np
import optuna
from sklearn.metrics import roc_auc_score

from .data import load_split
from .models import build_torch_model, count_trainable_parameters
from .training import predict_proba, train_lightgbm, train_torch
from .utils import CONFIGS, load_yaml

LOG = logging.getLogger(__name__)


def feasible_widths(model: str, spec: dict, input_dim: int) -> list[str]:
    """All (h1, h2) pairs on the grid whose trainable-parameter count respects ``max_params``."""
    out = []
    for h1, h2 in itertools.product(spec["widths"]["h1"], spec["widths"]["h2"]):
        m = build_torch_model(model, input_dim, {"h1": h1, "h2": h2})
        if count_trainable_parameters(m) <= int(spec["max_params"]):
            out.append(f"{h1}x{h2}")
    if not out:
        raise ValueError(f"no feasible widths for {model}")
    return out


def _suggest(trial: optuna.Trial, params: dict) -> dict:
    hp: dict[str, Any] = {}
    for key, p in params.items():
        if "if" in p and not hp.get(p["if"]):
            continue
        if p["type"] == "categorical":
            hp[key] = trial.suggest_categorical(key, p["choices"])
        elif p["type"] == "int":
            hp[key] = trial.suggest_int(key, p["low"], p["high"], step=p.get("step", 1))
        else:
            hp[key] = trial.suggest_float(key, p["low"], p["high"], log=p.get("log", False))
    if "use_weight_decay" in hp:
        hp["weight_decay"] = float(hp.get("weight_decay", 0.0)) if hp.pop("use_weight_decay") else 0.0
    return hp


def tune(model: str, n_trials: int | None = None) -> tuple[dict, optuna.Study]:
    space = load_yaml(CONFIGS / "search_spaces.yaml")
    t, spec = space["tuning"], space["models"][model]
    X_tr, y_tr, _ = load_split(t["dataset"], "train")
    X_va, y_va, _ = load_split(t["dataset"], "val")
    widths = feasible_widths(model, spec, X_tr.shape[1]) if "widths" in spec else None

    def objective(trial: optuna.Trial) -> float:
        hp = _suggest(trial, spec["params"])
        if widths:
            h1, h2 = map(int, trial.suggest_categorical("widths", widths).split("x"))
            hp.update(h1=h1, h2=h2)
        if model == "lightgbm":
            hp.update(spec.get("fixed", {}))
            clf = train_lightgbm(hp, X_tr, y_tr, seed=int(t["seed"]))
            return float(roc_auc_score(y_va, clf.predict_proba(X_va)))
        if model == "tabnet":
            n = count_trainable_parameters(build_torch_model(model, X_tr.shape[1], hp))
            if n > int(spec["max_params"]):
                raise optuna.TrialPruned(f"{n} parameters exceeds cap")

        def report(epoch: int, net) -> None:
            trial.report(float(roc_auc_score(y_va, predict_proba(net, X_va))), epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        net, _ = train_torch(model, hp, X_tr, y_tr, X_va, y_va, seed=int(t["seed"]), epochs=int(t["epochs"]),
                             patience=int(t["patience"]), on_epoch=report)
        return float(roc_auc_score(y_va, predict_proba(net, X_va)))  # value of the restored best checkpoint

    study = optuna.create_study(
        direction="maximize", study_name=f"{model}_{t['dataset']}",
        sampler=optuna.samplers.TPESampler(seed=int(t["sampler_seed"])),
        pruner=optuna.pruners.MedianPruner(**t["pruner"]),
    )
    study.optimize(objective, n_trials=int(n_trials or t["n_trials"]))
    best = dict(study.best_trial.params)
    if "widths" in best:
        h1, h2 = map(int, best.pop("widths").split("x"))
        best.update(h1=h1, h2=h2)
    best["weight_decay"] = float(best.pop("weight_decay", 0.0)) if best.pop("use_weight_decay", 0) else 0.0
    if model == "lightgbm":
        best.update(spec.get("fixed", {}))
        best.pop("weight_decay", None)
    best = {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in best.items()}
    return best, study
