"""Implementation-efficiency evidence (paper Sections 4.7 and 4.9).

* trainable parameters (neural models only);
* dense linear multiply-accumulates per record, counted with forward hooks on ``nn.Linear``
  (bias additions, activations, masks and memory movement excluded);
* serialised state-dict size (bytes, ``torch.save`` to memory);
* batch-one host-CPU forward-call latency on the five UNSW-NB15 checkpoints of each model;
* dynamic INT8 quantisation of the linear layers (predictive change, size change, latency). Dynamic
  quantisation computes activation scales per call, so INT8 predictive metrics are scored with batch-one
  calls, the setting that is timed.

Latency protocol: CPU, float32, eval mode, ``torch.inference_mode()``, one intra-op and one inter-op
thread, batch size one, the same preloaded sequence of 1 x 12 test inputs for every model. For every
(seed, round) block, the order of all arms is randomised and saved; each arm gets ``gc.collect()``,
100 warm-up calls and 1,000 individually timed calls. The timed interval is ``perf_counter_ns``
immediately around the forward call that returns the logit. S3LiteNet is timed on the same soft-mask
path that produced its predictive scores; the thresholded-mask path and INT8 models are separate,
labelled arms. LightGBM ``predict(raw_score=True)`` on a 1 x 12 NumPy row is a separate
interface-comparability group and is not ranked against the neural forward calls.
"""
from __future__ import annotations

import ctypes
import gc
import io
import logging
import os
import platform
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .data import load_split
from .evaluation import metrics
from .experiment import run_dir
from .models import AdaptiveSparseBlock, build_torch_model, count_trainable_parameters
from .training import predict_proba
from .utils import RESULTS_DIR, SEEDS, environment, read_json, write_json

LOG = logging.getLogger(__name__)
LATENCY_MODELS = ("s3litenet", "mlp", "compact_mlp", "param_matched_mlp", "tabnet", "s3litenet_plus")
QUANTISED_MODELS = ("s3litenet", "mlp", "compact_mlp", "param_matched_mlp")


# ----------------------------------------------------------------------------- static measures
def dense_linear_macs(model: nn.Module, input_dim: int, **forward_kwargs) -> int:
    total = 0

    def hook(mod, inp, out):
        nonlocal total
        total += mod.in_features * mod.out_features * (inp[0].numel() // mod.in_features)

    handles = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, nn.Linear)]
    model.eval()
    with torch.inference_mode():
        model(torch.zeros(1, input_dim), **forward_kwargs)
    for h in handles:
        h.remove()
    return int(total)


def state_dict_bytes(model: nn.Module) -> int:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes


def load_checkpoint(dataset: str, model: str, seed: int) -> nn.Module:
    d = run_dir(dataset, model, seed)
    hp = read_json(d / "hyperparameters.json")
    feats = read_json(d / "metrics.json")["features"]
    net = build_torch_model(model, len(feats), hp)
    net.load_state_dict(torch.load(d / "checkpoint.pt", map_location="cpu", weights_only=True))
    return net.eval()


def quantise(net: nn.Module) -> nn.Module:
    return torch.ao.quantization.quantize_dynamic(net, {nn.Linear}, dtype=torch.qint8).eval()


@torch.inference_mode()
def predict_proba_batch_one(net: nn.Module, X: np.ndarray) -> np.ndarray:
    """Score record by record. Required for dynamically quantised models: their activation scale is
    computed per call, so outputs depend on batch composition. Batch one matches the timed setting."""
    xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    logits = torch.cat([net(xt[i:i + 1]) for i in range(len(xt))])
    return torch.sigmoid(logits).double().numpy()


# ----------------------------------------------------------------------------- latency
if os.name == "nt":
    _cpu_now = ctypes.WinDLL("kernel32").GetCurrentProcessorNumber
else:  # pragma: no cover
    _cpu_now = getattr(os, "sched_getcpu", lambda: -1)


@dataclass
class Arm:
    group: str          # primary | mask_mode | int8 | lightgbm
    model: str
    variant: str        # soft | thresholded | float32 | int8 | native
    seed: int
    fn: Callable
    p_test: np.ndarray = field(repr=False)


def _time(fn, xs, n_warmup, n_timed):
    pc, lat, cpus, outs = time.perf_counter_ns, np.empty(n_timed, np.int64), np.empty(n_timed, np.int16), []
    gc.collect()
    gc.disable()
    try:
        with torch.inference_mode():
            for i in range(n_warmup):
                fn(xs[i])
            for i in range(n_timed):
                x = xs[n_warmup + i]
                t0 = pc()
                out = fn(x)                      # timed: forward call through the returned logit
                t1 = pc()
                lat[i] = t1 - t0
                outs.append(out)
                cpus[i] = _cpu_now()
    finally:
        gc.enable()
    logits = np.concatenate([np.asarray(o, dtype=np.float64).reshape(-1) for o in outs])
    return lat, cpus, logits


def build_arms(dataset: str, X_te: np.ndarray, y_te: np.ndarray, seeds=SEEDS) -> tuple[list[Arm], list[dict]]:
    arms, static = [], []
    for seed in seeds:
        for model in LATENCY_MODELS:
            net = load_checkpoint(dataset, model, seed)
            m = read_json(run_dir(dataset, model, seed) / "metrics.json")
            p = predict_proba(net, X_te)
            static.append({"model": model, "variant": "float32", "seed": seed,
                           "trainable_parameters": count_trainable_parameters(net),
                           "dense_linear_macs": dense_linear_macs(net, X_te.shape[1]),
                           "state_dict_bytes": state_dict_bytes(net), **_pred(y_te, p, m["threshold"])})
            arms.append(Arm("primary", model, "soft" if model == "s3litenet" else "float32", seed, net, p))
            if model == "s3litenet":
                hard = read_json(run_dir(dataset, model, seed) / "thresholded_masks.json")
                net_h = load_checkpoint(dataset, model, seed)
                for b in net_h.modules():
                    if isinstance(b, AdaptiveSparseBlock):
                        b.tau = float(hard["tau"])
                arms.append(Arm("mask_mode", model, "soft", seed, net, p))
                arms.append(Arm("mask_mode", model, "thresholded", seed, lambda x, n=net_h: n(x, hard_masks=True),
                                predict_proba(net_h, X_te, hard_masks=True)))
            if model in QUANTISED_MODELS:
                q = quantise(load_checkpoint(dataset, model, seed))
                pq = predict_proba_batch_one(q, X_te)
                static.append({"model": model, "variant": "int8_dynamic", "seed": seed,
                               "trainable_parameters": None, "dense_linear_macs": None,
                               "state_dict_bytes": state_dict_bytes(q), **_pred(y_te, pq, m["threshold"])})
                arms.append(Arm("int8", model, "float32", seed, net, p))
                arms.append(Arm("int8", model, "int8", seed, q, pq))
        lgb_path = run_dir(dataset, "lightgbm", seed) / "checkpoint.txt"
        if lgb_path.exists():
            import lightgbm as lgb

            booster = lgb.Booster(model_file=str(lgb_path))
            arms.append(Arm("lightgbm", "lightgbm", "native", seed,
                            lambda x, b=booster: b.predict(x, raw_score=True, num_threads=1),
                            1.0 / (1.0 + np.exp(-booster.predict(X_te, raw_score=True, num_threads=1)))))
    return arms, static


def _pred(y, p, thr):
    m = metrics(y, p, thr)
    return {k: m[k] for k in ("auroc", "auprc", "f1", "brier")}


def latency(dataset: str = "unsw_nb15", n_rounds: int = 10, n_warmup: int = 100, n_timed: int = 1000,
            schedule_seed: int = 20261216, input_seed: int = 20261215, out_dir=None) -> dict:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out_dir = out_dir or RESULTS_DIR / "efficiency"
    out_dir.mkdir(parents=True, exist_ok=True)
    X_te, y_te, _ = load_split(dataset, "test")
    arms, static = build_arms(dataset, X_te, y_te)
    pd.DataFrame(static).to_csv(out_dir / "static_and_quantisation.csv", index=False)

    rows = np.random.default_rng(input_seed).choice(len(X_te), n_warmup + n_timed, replace=False)
    xt = [torch.from_numpy(np.ascontiguousarray(X_te[i:i + 1], dtype=np.float32)) for i in rows]
    xn = [np.ascontiguousarray(X_te[i:i + 1], dtype=np.float64) for i in rows]

    rng = np.random.default_rng(schedule_seed)
    blocks = [s for s in sorted({a.seed for a in arms}) for _ in range(n_rounds)]
    rng.shuffle(blocks)
    next_round: dict[int, int] = {}
    per_round, raw, identity = [], [], {}
    for b, seed in enumerate(blocks):
        r = next_round.get(seed, 0)
        next_round[seed] = r + 1
        members = [i for i, a in enumerate(arms) if a.seed == seed]
        for pos, i in enumerate(rng.permutation(members)):
            a = arms[i]
            lat, cpus, logits = _time(a.fn, xn if a.group == "lightgbm" else xt, n_warmup, n_timed)
            us = lat / 1e3
            per_round.append({"block": b, "seed": seed, "round": r, "position": pos, "group": a.group,
                              "model": a.model, "variant": a.variant, "p50_us": float(np.percentile(us, 50)),
                              "p95_us": float(np.percentile(us, 95)), "mean_us": float(us.mean())})
            raw.append(pd.DataFrame({"block": b, "seed": seed, "round": r, "group": a.group, "model": a.model,
                                     "variant": a.variant, "call": np.arange(n_timed), "latency_ns": lat,
                                     "cpu": cpus}))
            p_timed = 1.0 / (1.0 + np.exp(-logits))
            key = f"{a.group}/{a.model}/{a.variant}/seed{seed}"
            identity[key] = max(identity.get(key, 0.0),
                                float(np.max(np.abs(p_timed - a.p_test[rows[n_warmup:]]))))
        LOG.info("latency block %d/%d done", b + 1, len(blocks))

    pd.DataFrame(per_round).to_csv(out_dir / "latency_per_round.csv", index=False)
    pd.concat(raw, ignore_index=True).to_csv(out_dir / "latency_raw_per_call.csv.gz", index=False)
    pd.DataFrame({"position": np.arange(len(rows)), "test_row": rows}).to_csv(out_dir / "latency_inputs.csv",
                                                                               index=False)
    manifest = {
        "label": "batch-one host-CPU forward-call latency", "dataset": dataset, "n_rounds": n_rounds,
        "n_warmup": n_warmup, "n_timed": n_timed, "schedule_seed": schedule_seed, "input_seed": input_seed,
        "timed_vs_scored_max_abs_prob_diff": identity,
        "environment": {**environment(), "cpu_model": _cpu_model(), "captured_utc":
                        datetime.now(timezone.utc).isoformat(), "torch_num_threads": torch.get_num_threads(),
                        "torch_num_interop_threads": torch.get_num_interop_threads()},
    }
    write_json(out_dir / "latency_manifest.json", manifest)
    return manifest


def _cpu_model() -> str | None:
    if os.name == "nt":
        try:
            import winreg

            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        except OSError:
            return None
    try:
        for line in open("/proc/cpuinfo", encoding="utf-8", errors="ignore"):
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None
