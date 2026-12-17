"""Experiment E: diagnostic operator profiling (separate from the latency benchmark), unannotated operators.

Arms: original, precomputed-mask and folded S3LiteNet; all five UNSW-NB15 checkpoints; 3 captures x 100 calls
on the first three 100-call slices of the timed inputs; arm order randomised per (seed, capture) block. Native
(unprofiled) wall time over the same 100 calls is recorded next to each capture to expose observer effects.
"""
import os

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
from s3litenet.data import load_split  # noqa: E402
from s3litenet.efficiency import load_checkpoint  # noqa: E402

from fold_masks import fold, precompute  # noqa: E402

MF = Path(__file__).resolve().parents[1]
RES = MF / "results"
X_te, _, _ = load_split("unsw_nb15", "test")
rows = np.random.default_rng(20261215).choice(len(X_te), 1100, replace=False)
xs = [torch.from_numpy(np.ascontiguousarray(X_te[i:i + 1], dtype=np.float32)) for i in rows]
warm, timed = xs[:100], xs[100:]
SEEDS = (13, 21, 42, 87, 101)
ARMS = ("s3litenet_original", "s3litenet_precomputed_mask", "s3litenet_folded")
nets = {}
for s in SEEDS:
    o = load_checkpoint("unsw_nb15", "s3litenet", s)
    nets[("s3litenet_original", s)], nets[("s3litenet_precomputed_mask", s)], nets[("s3litenet_folded", s)] = \
        o, precompute(o), fold(o)

GROUPS = {"linear_algebra": {"aten::linear", "aten::addmm", "aten::mm", "aten::matmul"}, "sigmoid": {"aten::sigmoid"},
          "multiplication": {"aten::mul"}, "addition": {"aten::add"},
          "copy_layout": {"aten::t", "aten::transpose", "aten::as_strided", "aten::view", "aten::squeeze",
                          "aten::expand", "aten::reshape", "aten::empty", "aten::empty_strided", "aten::resolve_conj",
                          "aten::copy_", "aten::detach", "aten::unsqueeze", "aten::alias"},
          "dropout_noop": {"aten::dropout"}}


def group(n):
    return next((g for g, s in GROUPS.items() if n in s), "other")


act = [ProfilerActivity.CPU]
with torch.inference_mode():
    for k in nets:
        for x in warm:
            nets[k](x)
    with profile(activities=act, record_shapes=False, with_stack=False, profile_memory=False):
        for x in warm:
            nets[("s3litenet_original", 13)](x)

rng = np.random.default_rng(20261216)
blocks = [(s, c) for s in SEEDS for c in range(3)]
out, counts, obs = [], [], []
for bi in rng.permutation(len(blocks)):
    s, c = blocks[bi]
    sl = timed[c * 100:(c + 1) * 100]
    for ai in rng.permutation(len(ARMS)):
        a = ARMS[ai]
        net = nets[(a, s)]
        order = ["native", "profiled"] if rng.random() < 0.5 else ["profiled", "native"]
        wall = {}
        for cond in order:
            outs = []
            with torch.inference_mode():
                if cond == "native":
                    t0 = time.perf_counter_ns()
                    for x in sl:
                        outs.append(net(x))
                    t1 = time.perf_counter_ns()
                else:
                    with profile(activities=act, record_shapes=False, with_stack=False, profile_memory=False) as prof:
                        t0 = time.perf_counter_ns()
                        for x in sl:
                            outs.append(net(x))
                        t1 = time.perf_counter_ns()
            wall[cond] = (t1 - t0) / 1e3
        ev = [(e.name, float(e.self_cpu_time_total)) for e in prof.events()]
        df = pd.DataFrame(ev, columns=["name", "self_us"])
        df["group"] = df.name.map(group)
        tot = df.groupby("group").self_us.sum()
        for g in [*GROUPS, "other"]:
            out.append({"seed": s, "capture": c + 1, "implementation": a, "group": g,
                        "self_us_per_call": float(tot.get(g, 0.0)) / 100})
        out.append({"seed": s, "capture": c + 1, "implementation": a, "group": "total_attributed_self",
                    "self_us_per_call": float(df.self_us.sum()) / 100})
        out.append({"seed": s, "capture": c + 1, "implementation": a, "group": "profiled_wall_per_call",
                    "self_us_per_call": wall["profiled"] / 100})
        out.append({"seed": s, "capture": c + 1, "implementation": a, "group": "unattributed_wall_minus_self",
                    "self_us_per_call": (wall["profiled"] - float(df.self_us.sum())) / 100})
        for n, k in df.name.value_counts().items():
            counts.append({"seed": s, "capture": c + 1, "implementation": a, "op": n, "events_per_call": k / 100})
        obs.append({"seed": s, "capture": c + 1, "implementation": a, "native_wall_us": wall["native"],
                    "profiled_wall_us": wall["profiled"], "profiled_over_native": wall["profiled"] / wall["native"],
                    "excluded_other_names": "|".join(sorted(set(df[df.group == "other"].name)))})
pd.DataFrame(out).to_csv(RES / "operator_profile_per_capture.csv", index=False)
pd.DataFrame(counts).to_csv(RES / "operator_event_counts.csv", index=False)
pd.DataFrame(obs).to_csv(RES / "profiler_observer.csv", index=False)
P = pd.DataFrame(out)
S = P.groupby(["group", "implementation"]).self_us_per_call.median().unstack()[list(ARMS)]
S["observed_change_folded_minus_original"] = S["s3litenet_folded"] - S["s3litenet_original"]
S["observed_change_precomputed_minus_original"] = S["s3litenet_precomputed_mask"] - S["s3litenet_original"]
S.to_csv(RES / "operator_profile.csv")
C = pd.DataFrame(counts).groupby(["op", "implementation"]).events_per_call.median().unstack()
C.to_csv(RES / "operator_event_counts_summary.csv")
print(S.round(3).to_string())
print(C.to_string())
