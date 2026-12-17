"""Timing worker (investigations 4 and 6). One fresh process per (session, thread setting).

Usage: timing_worker.py <plan.json> <worker_key> <out_dir>
Thread limits are set from the plan BEFORE numpy/torch are imported.
"""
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

from common import INPUT_SEED, N_TIMED, N_WARMUP, REPO, environment, process_affinity_mask, repo_helpers  # noqa: E402

H = repo_helpers()
DATASET = "unsw_nb15"
X_te, y_te, _ = H["load_split"](DATASET, "test")
n_test = len(X_te)


def index_sequence(B):
    if B == 1:
        rows = np.random.default_rng(INPUT_SEED).choice(n_test, N_WARMUP + N_TIMED, replace=False)
        return rows.reshape(-1, 1)
    rng = np.random.default_rng(INPUT_SEED)
    need, parts, have = (N_WARMUP + N_TIMED) * B, [], 0
    while have < need:
        p = rng.permutation(n_test)
        parts.append(p)
        have += len(p)
    return np.concatenate(parts)[:need].reshape(N_WARMUP + N_TIMED, B)


models = sorted({a["model"] for c in W["conditions"] for b in c["blocks"] for a in b["order"]})
seeds = sorted({b["seed"] for c in W["conditions"] for b in c["blocks"]})
nets, saved = {}, {}
for m in models:
    for s in seeds:
        nets[(m, s)] = H["load_checkpoint"](DATASET, m, s)  # eval mode, soft-mask path, float32
        with np.load(H["run_dir"](DATASET, m, s) / "predictions.npz", allow_pickle=False) as z:
            saved[(m, s)] = z["p_test"]

eff = {"torch_num_threads": torch.get_num_threads(), "torch_num_interop_threads": torch.get_num_interop_threads(),
       "parallel_info": torch.__config__.parallel_info(), "affinity_mask": process_affinity_mask(),
       "environment": environment(), "pid_local_only": os.getpid()}
rows, raw, seq_hashes = [], [], {}
for cond in W["conditions"]:
    B = int(cond["batch"])
    idx = index_sequence(B)
    import hashlib
    seq_hashes[str(B)] = hashlib.sha256(np.ascontiguousarray(idx, dtype=np.int64).tobytes()).hexdigest()
    xs = [torch.from_numpy(np.ascontiguousarray(X_te[r], dtype=np.float32)) for r in idx]  # prebuilt, contiguous
    expected = {k: v[idx[N_WARMUP:].ravel()] for k, v in saved.items()}
    for blk in cond["blocks"]:
        t_block0 = time.perf_counter()
        for pos, a in enumerate(blk["order"]):
            m, s = a["model"], blk["seed"]
            wall0 = time.perf_counter()
            lat, cpus, logits = H["_time"](nets[(m, s)], xs, N_WARMUP, N_TIMED)
            wall1 = time.perf_counter()
            p = 1.0 / (1.0 + np.exp(-logits))
            us = lat / 1e3
            tot = float(us.sum())
            p50 = float(np.percentile(us, 50))
            rows.append({"session": W["session"], "batch": B, "threads": T, "seed": s, "round": blk["round"],
                         "model": m, "position": pos, "warmups": N_WARMUP, "timed_calls": N_TIMED, "p50_us": p50,
                         "p95_us": float(np.percentile(us, 95)), "total_timed_us": tot, "amortized_us": p50 / B,
                         "records_per_s": 1e6 * B * N_TIMED / tot,
                         "max_abs_prob_diff": float(np.max(np.abs(p - expected[(m, s)]))),
                         "block": blk["block"], "condition_index": cond["index"], "arm_wall_s": wall1 - wall0,
                         "distinct_cpus": int(len(np.unique(cpus))), "cpu_migrations": int((np.diff(cpus) != 0).sum()),
                         "max_call_us": float(us.max()), "mean_us": float(us.mean()),
                         "wall_start_rel_s": wall0 - t_block0})
            raw.append(lat)
    print(f"{worker_key} batch {B} done", flush=True)

os.makedirs(out_dir, exist_ok=True)
pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"rounds_{worker_key}.csv"), index=False, float_format="%.17g")
np.savez_compressed(os.path.join(out_dir, f"raw_calls_ns_{worker_key}.npz"), latency_ns=np.stack(raw))
json.dump({"effective": eff, "index_sequence_sha256": seq_hashes}, open(os.path.join(out_dir, f"worker_{worker_key}.json"),
          "w", encoding="utf-8"), indent=2, default=str)
