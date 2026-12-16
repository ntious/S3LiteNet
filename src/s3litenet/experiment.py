"""One training run = (dataset, model, seed): train, select threshold on validation, evaluate on test,
run the input-degradation protocol, and write every artefact needed to recompute the paper's numbers.

Layout: results/runs/<dataset>/<model>/seed<seed>/
    checkpoint.pt | checkpoint.txt   trained weights (LightGBM: native text model)
    hyperparameters.json             the frozen configuration used
    history.json                     per-epoch losses (neural models)
    predictions.npz                  y/p for validation and test (float64)
    metrics.json                     threshold, test metrics, calibration, parameter count
    degradation.csv                  metric per (perturbation, severity)
    thresholded_masks.json           S3LiteNet variants with masks only: secondary hard-mask evaluation
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import torch

from . import degradation
from .data import load_split
from .evaluation import calibration, metrics, select_threshold
from .models import NEURAL_MODELS, count_trainable_parameters
from .training import predict_proba, train_lightgbm, train_torch
from .utils import CONFIGS, RESULTS_DIR, load_yaml, set_seed, write_json

LOG = logging.getLogger(__name__)
TAU_GRID = np.round(np.arange(0.40, 0.701, 0.05), 2)
TUNED_FAMILY = {"s3litenet_no_asb": "s3litenet", "s3litenet_no_ssa": "s3litenet"}  # ablations reuse S3LiteNet


def selected_hyperparameters(model: str) -> dict:
    path = CONFIGS / "selected" / f"{TUNED_FAMILY.get(model, model)}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `s3litenet tune` first")
    return dict(load_yaml(path)["hyperparameters"])


def run_dir(dataset: str, model: str, seed: int, root: Path | None = None) -> Path:
    return (root or RESULTS_DIR / "runs") / dataset / model / f"seed{seed}"


def run(dataset: str, model: str, seed: int, root: Path | None = None, overwrite: bool = False) -> dict:
    out = run_dir(dataset, model, seed, root)
    if (out / "metrics.json").exists() and not overwrite:
        LOG.info("skip %s (exists)", out)
        from .utils import read_json
        return read_json(out / "metrics.json")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    set_seed(seed)

    t = load_yaml(CONFIGS / "search_spaces.yaml")["tuning"]
    hp = selected_hyperparameters(model)
    X_tr, y_tr, feats = load_split(dataset, "train")
    X_va, y_va, _ = load_split(dataset, "val")
    X_te, y_te, _ = load_split(dataset, "test")

    t0 = time.perf_counter()
    if model in NEURAL_MODELS:
        net, history = train_torch(model, hp, X_tr, y_tr, X_va, y_va, seed=seed, epochs=int(t["epochs"]),
                                   patience=int(t["patience"]))
        torch.save(net.state_dict(), out / "checkpoint.pt")
        write_json(out / "history.json", history)
        n_params = count_trainable_parameters(net)
        clf = net
    elif model == "lightgbm":
        clf = train_lightgbm(hp, X_tr, y_tr, seed=seed)
        clf.model.booster_.save_model(str(out / "checkpoint.txt"))
        n_params = None
    else:
        raise ValueError(model)
    train_seconds = time.perf_counter() - t0

    p_va, p_te = predict_proba(clf, X_va), predict_proba(clf, X_te)
    thr = select_threshold(y_va, p_va)
    np.savez_compressed(out / "predictions.npz", y_val=y_va.astype(np.int8), p_val=p_va,
                        y_test=y_te.astype(np.int8), p_test=p_te)
    result = {
        "dataset": dataset, "model": model, "seed": seed, "features": feats, "threshold": thr,
        "trainable_parameters": n_params, "train_seconds": train_seconds,
        "test": metrics(y_te, p_te, thr),
        "validation": metrics(y_va, p_va, thr),
        "calibration": calibration(y_te, p_te),
    }
    write_json(out / "hyperparameters.json", hp)

    curve = degradation.evaluate(lambda X: predict_proba(clf, X), X_te, y_te, thr, dataset, seed)
    curve.to_csv(out / "degradation.csv", index=False)

    if model in NEURAL_MODELS and model != "s3litenet_no_asb" and model.startswith("s3litenet"):
        write_json(out / "thresholded_masks.json", thresholded_mask_evaluation(net, X_va, y_va, X_te, y_te))

    write_json(out / "metrics.json", result)
    return result


def thresholded_mask_evaluation(net, X_va, y_va, X_te, y_te) -> dict:
    """Secondary analysis: binarised masks m* = 1[sigmoid(alpha) >= tau], with tau and the decision
    threshold both chosen on validation data only (tau maximises validation AUROC)."""
    from sklearn.metrics import roc_auc_score

    from .models import AdaptiveSparseBlock

    blocks = [b for b in net.blocks if isinstance(b, AdaptiveSparseBlock)]
    original = [b.tau for b in blocks]
    scores = {}
    for tau in TAU_GRID:
        for b in blocks:
            b.tau = float(tau)
        scores[float(tau)] = float(roc_auc_score(y_va, predict_proba(net, X_va, hard_masks=True)))
    tau = max(scores, key=lambda k: (scores[k], -k))  # highest AUROC; smallest tau on ties
    for b in blocks:
        b.tau = tau
    p_va, p_te = predict_proba(net, X_va, hard_masks=True), predict_proba(net, X_te, hard_masks=True)
    thr = select_threshold(y_va, p_va)
    active = [int(b.hard_mask().sum()) for b in blocks]
    for b, t0 in zip(blocks, original):
        b.tau = t0
    return {"tau": tau, "validation_auroc_by_tau": scores, "threshold": thr, "active_channels": active,
            "soft_mask_values": [b.soft_mask().detach().tolist() for b in blocks],
            "test": metrics(y_te, p_te, thr)}
