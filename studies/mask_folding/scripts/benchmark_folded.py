"""Experiment C: controlled batch-one CPU latency, one fresh process, one intra-op and one inter-op thread.

Reproduces the repository protocol (efficiency.latency): UNSW-NB15 test inputs, default_rng(20261215).choice of
1,100 rows without replacement, 100 warm-up + 1,000 individually timed calls via efficiency._time, ten rounds per
checkpoint for all five checkpoints, arm order randomised within each (seed, round) block with
default_rng(20261216). Folding / mask precomputation happen once per checkpoint before any timing.
"""
import os

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
import datetime  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
from s3litenet.data import load_split  # noqa: E402
from s3litenet.efficiency import _time, load_checkpoint  # noqa: E402
from s3litenet.experiment import run_dir  # noqa: E402

from fold_masks import fold, precompute  # noqa: E402

MF = Path(__file__).resolve().parents[1]
RES = MF / "results"
P = json.loads((RES / "protocol_frozen.json").read_text())["latency"]
tag = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
out_dir = MF / "logs" / f"benchmark_{tag}"
out_dir.mkdir(parents=True)

X_te, _, _ = load_split("unsw_nb15", "test")
rows = np.random.default_rng(P["input_seed"]).choice(len(X_te), P["warmups"] + P["timed_calls"], replace=False)
hist_rows = pd.read_csv(Path(os.environ["S3L_REPO"]) / "results/efficiency/latency_inputs.csv").test_row.to_numpy()
assert np.array_equal(rows, hist_rows), "input sequence differs from historical latency_inputs.csv"
xs = [torch.from_numpy(np.ascontiguousarray(X_te[i:i + 1], dtype=np.float32)) for i in rows]

ARMS = P["arms"]
nets, saved = {}, {}
for s in P["seeds"] if "seeds" in P else (13, 21, 42, 87, 101):
    orig = load_checkpoint("unsw_nb15", "s3litenet", s)
    nets[("s3litenet_original", s)] = orig
    nets[("s3litenet_precomputed_mask", s)] = precompute(orig)
    nets[("s3litenet_folded", s)] = fold(orig)
    for m in ("compact_mlp", "param_matched_mlp", "mlp"):
        nets[(m, s)] = load_checkpoint("unsw_nb15", m, s)
    for a in ARMS:
        src = "s3litenet" if a.startswith("s3litenet") else a
        with np.load(run_dir("unsw_nb15", src, s) / "predictions.npz", allow_pickle=False) as z:
            saved[(a, s)] = z["p_test"][rows[P["warmups"]:]]
seeds = sorted({s for _, s in nets})

rng = np.random.default_rng(P["schedule_seed"])
blocks = [s for s in seeds for _ in range(P["rounds_per_checkpoint"])]
rng.shuffle(blocks)
nxt, out, raw = {}, [], []
t_session0 = time.perf_counter()
for b, s in enumerate(blocks):
    r = nxt.get(s, 0)
    nxt[s] = r + 1
    for pos, i in enumerate(rng.permutation(len(ARMS))):
        a = ARMS[i]
        t_arm = time.perf_counter() - t_session0
        lat, cpus, logits = _time(nets[(a, s)], xs, P["warmups"], P["timed_calls"])
        us = lat / 1e3
        p = 1.0 / (1.0 + np.exp(-logits))
        q = np.percentile(us, [5, 25, 50, 75, 95, 99])
        out.append({"block": b, "seed": s, "round": r, "position": pos, "model": a, "mean_us": us.mean(),
                    "median_us": q[2], "sd_us": us.std(ddof=1), "min_us": us.min(), "max_us": us.max(), "p5_us": q[0],
                    "p25_us": q[1], "p75_us": q[3], "p95_us": q[4], "p99_us": q[5], "total_timed_us": us.sum(),
                    "max_abs_prob_diff_vs_saved_original": float(np.max(np.abs(p - saved[(a, s)]))),
                    "distinct_cpus": int(len(np.unique(cpus))), "cpu_migrations": int((np.diff(cpus) != 0).sum()),
                    "arm_start_s": t_arm})
        raw.append(lat)
    print("block", b, flush=True)
df = pd.DataFrame(out)
df.to_csv(out_dir / "latency_per_round.csv", index=False, float_format="%.17g")
np.savez_compressed(out_dir / "raw_calls_ns_local_only.npz", latency_ns=np.stack(raw))
info = {"tag": tag, "python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
        "os": f"{platform.system()} {platform.release()} {platform.version()}",
        "torch_threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
        "parallel_info": torch.__config__.parallel_info(), "input_rows_match_historical": True,
        "n_rows": len(df)}
(out_dir / "benchmark_info.json").write_text(json.dumps(info, indent=2))
print(out_dir.name)
