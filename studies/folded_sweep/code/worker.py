"""Folded-sweep worker: one fresh process per intra-op thread setting.

Usage: worker.py <plan.json> <worker_key> <out_dir>

Thread limits are set from the plan before numpy/torch are imported. For every batch size the worker first checks
original vs folded S3LiteNet on the whole UNSW-NB15 test set in input order (and each arm against its saved
predictions), then runs the timed blocks. Timing uses the repository's `efficiency._time`: the timed interval is the
forward call on a prebuilt contiguous float32 tensor through the returned logit.
"""
import hashlib
import json
import os
import sys
import time

plan_path, worker_key, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
plan = json.load(open(plan_path, encoding="utf-8"))
W = plan["workers"][worker_key]
T = int(W["threads"])
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = str(T)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(T)
torch.set_num_interop_threads(1)

from s3litenet.data import load_split  # noqa: E402
from s3litenet.efficiency import _time, load_checkpoint  # noqa: E402
from s3litenet.experiment import run_dir  # noqa: E402
from s3litenet.models.folding import fold  # noqa: E402
from s3litenet.utils import environment, read_json  # noqa: E402

DATASET = "unsw_nb15"
N_WARMUP, N_TIMED = int(plan["n_warmup"]), int(plan["n_timed"])
TOL = plan["tolerances"]
X_te, y_te, _ = load_split(DATASET, "test")
X_te = np.ascontiguousarray(X_te, dtype=np.float32)
n_test = len(X_te)


def index_sequence(B: int) -> np.ndarray:
    """Identical to studies/extended timing_worker.py: same inputs as the earlier sweep."""
    rng = np.random.default_rng(int(plan["input_seed"]))
    if B == 1:
        return rng.choice(n_test, N_WARMUP + N_TIMED, replace=False).reshape(-1, 1)
    need, parts, have = (N_WARMUP + N_TIMED) * B, [], 0
    while have < need:
        p = rng.permutation(n_test)
        parts.append(p)
        have += len(p)
    return np.concatenate(parts)[:need].reshape(N_WARMUP + N_TIMED, B)


def logits_in_order(net, B: int) -> np.ndarray:
    xt = torch.from_numpy(X_te)
    with torch.inference_mode():
        return torch.cat([net(xt[i:i + B]).reshape(-1) for i in range(0, n_test, B)]).numpy()


def proba(lo: np.ndarray) -> np.ndarray:  # float32 sigmoid, then float64 (as in training.predict_proba)
    return torch.sigmoid(torch.from_numpy(lo)).numpy().astype(np.float64)


seeds = sorted({b["seed"] for c in W["conditions"] for b in c["blocks"]})
nets, saved, thr = {}, {}, {}
for s in seeds:
    orig = load_checkpoint(DATASET, "s3litenet", s)
    nets[("s3litenet", s)] = orig
    nets[("s3litenet_folded", s)] = fold(orig)        # derived once, outside any timed interval
    nets[("compact_mlp", s)] = load_checkpoint(DATASET, "compact_mlp", s)
    for m in ("s3litenet", "compact_mlp"):
        with np.load(run_dir(DATASET, m, s) / "predictions.npz", allow_pickle=False) as z:
            saved[(m, s)] = z["p_test"].astype(np.float64)
        thr[(m, s)] = float(read_json(run_dir(DATASET, m, s) / "metrics.json")["threshold"])
saved.update({("s3litenet_folded", s): saved[("s3litenet", s)] for s in seeds})
thr.update({("s3litenet_folded", s): thr[("s3litenet", s)] for s in seeds})

# ----------------------------------------------------------------------------- correctness before timing
checks = []
for cond in sorted(W["conditions"], key=lambda c: c["batch"]):
    B = int(cond["batch"])
    for s in seeds:
        lo = {m: logits_in_order(nets[(m, s)], B) for m in ("s3litenet", "s3litenet_folded", "compact_mlp")}
        po, pf = proba(lo["s3litenet"]), proba(lo["s3litenet_folded"])
        dl, dp = np.abs(lo["s3litenet_folded"] - lo["s3litenet"]), np.abs(pf - po)
        t = thr[("s3litenet", s)]
        row = {"threads": T, "batch": B, "seed": s, "n_records": n_test,
               "max_abs_logit_diff": float(dl.max()), "max_abs_prob_diff": float(dp.max()),
               "identical_prob_pct": 100.0 * float((dp == 0).mean()),
               "logits_allclose": bool(np.allclose(lo["s3litenet_folded"], lo["s3litenet"], **TOL["logits"])),
               "probs_allclose": bool(np.allclose(pf, po, **TOL["probabilities"])),
               "logit_tol_exceedances": int((dl > TOL["logits"]["atol"] + TOL["logits"]["rtol"] * np.abs(lo["s3litenet"])).sum()),
               "prob_tol_exceedances": int((dp > TOL["probabilities"]["atol"] + TOL["probabilities"]["rtol"] * np.abs(po)).sum()),
               "decision_flips": int(((pf >= t) != (po >= t)).sum()), "threshold": t}
        for m in ("s3litenet", "s3litenet_folded", "compact_mlp"):
            p = proba(lo[m])
            row[f"{m}_max_abs_diff_vs_saved"] = float(np.abs(p - saved[(m, s)]).max())
            row[f"{m}_decisions_differ_from_saved"] = int(((p >= thr[(m, s)]) != (saved[(m, s)] >= thr[(m, s)])).sum())
        checks.append(row)
    print(f"{worker_key} correctness batch {B} done", flush=True)

# ----------------------------------------------------------------------------- timed blocks
eff = {"torch_num_threads": torch.get_num_threads(), "torch_num_interop_threads": torch.get_num_interop_threads(),
       "parallel_info": torch.__config__.parallel_info(), "environment": environment()}
rows, raw, seq_hashes = [], [], {}
for cond in W["conditions"]:
    B = int(cond["batch"])
    idx = index_sequence(B)
    seq_hashes[str(B)] = hashlib.sha256(np.ascontiguousarray(idx, dtype=np.int64).tobytes()).hexdigest()
    xs = [torch.from_numpy(np.ascontiguousarray(X_te[r])) for r in idx]   # prebuilt, contiguous, identical for all arms
    timed_rows = idx[N_WARMUP:].ravel()
    for blk in cond["blocks"]:
        t_block0 = time.perf_counter()
        for pos, a in enumerate(blk["order"]):
            m, s = a["model"], blk["seed"]
            wall0 = time.perf_counter()
            lat, cpus, logits = _time(nets[(m, s)], xs, N_WARMUP, N_TIMED)
            wall1 = time.perf_counter()
            p = proba(logits.astype(np.float32))
            us = lat / 1e3
            tot = float(us.sum())
            rows.append({"batch": B, "threads": T, "seed": s, "round": blk["round"], "model": m, "position": pos,
                         "block": blk["block"], "condition_index": cond["index"], "warmups": N_WARMUP,
                         "timed_calls": N_TIMED, "p50_us": float(np.percentile(us, 50)),
                         "p95_us": float(np.percentile(us, 95)), "mean_us": float(us.mean()),
                         "max_call_us": float(us.max()), "total_timed_us": tot,
                         "records_per_s": 1e6 * B * N_TIMED / tot,
                         "max_abs_prob_diff_vs_saved": float(np.max(np.abs(p - saved[(m, s)][timed_rows]))),
                         "distinct_cpus": int(len(np.unique(cpus))), "cpu_migrations": int((np.diff(cpus) != 0).sum()),
                         "arm_wall_s": wall1 - wall0, "wall_start_rel_s": wall0 - t_block0})
            raw.append(lat)
    print(f"{worker_key} timing batch {B} done", flush=True)

os.makedirs(out_dir, exist_ok=True)
pd.DataFrame(checks).to_csv(os.path.join(out_dir, f"correctness_{worker_key}.csv"), index=False, float_format="%.17g")
pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"rounds_{worker_key}.csv"), index=False, float_format="%.17g")
np.savez_compressed(os.path.join(out_dir, f"raw_calls_ns_{worker_key}.npz"), latency_ns=np.stack(raw))
with open(os.path.join(out_dir, f"worker_{worker_key}.json"), "w", encoding="utf-8") as f:
    json.dump({"effective": eff, "index_sequence_sha256": seq_hashes}, f, indent=2, default=str)
