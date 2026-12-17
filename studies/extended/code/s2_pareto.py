"""Stage 2: investigation 2, resource-specific Pareto comparisons.

Usage: s2_pareto.py <s1_run_dir_name>
"""
import gzip
import sys

import numpy as np
import pandas as pd

from common import (DATASETS, METRICS, PRIMARY_NEURAL5, REPO, SEEDS, WORK, new_run_id, read_json, repo_helpers,
                    safe_csv, script_record, write_json)
from pareto import dominator_sets

H = repo_helpers()
S1 = WORK / "tables" / sys.argv[1]
rid = new_run_id("s2")
OUT = WORK / "tables" / rid
OUT.mkdir(parents=True)
checks = []


def chk(cid, ok, expected, observed, expl, status=None):
    checks.append({"check_id": cid, "status": status or ("PASS" if ok else "FLAG"), "expected": str(expected),
                   "observed": str(observed), "explanation": expl})


import torch  # noqa: E402
from s3litenet.models import count_trainable_parameters  # noqa: E402

torch.set_num_threads(1)
cost_rows = []
for d in DATASETS:
    for m in PRIMARY_NEURAL5:
        for s in SEEDS:
            net = H["load_checkpoint"](d, m, s)
            P = count_trainable_parameters(net)
            cost_rows.append({"dataset": d, "model": m, "seed": s, "parameters": P, "raw_bytes": 4 * P,
                              "dense_macs": H["dense_linear_macs"](net, 12),
                              "serialized_bytes": H["state_dict_bytes"](net),
                              "checkpoint_file_bytes": (H["run_dir"](d, m, s) / "checkpoint.pt").stat().st_size})
C = pd.DataFrame(cost_rows)
safe_csv(C, OUT / "costs_full.csv")
var = C.groupby(["dataset", "model"])[["parameters", "dense_macs", "serialized_bytes"]].nunique().max().max()
chk("costs_constant_across_seeds", var == 1, 1, var, "max distinct values of a cost across the five seeds")
chk("costs_rows", len(C) == 100, 100, len(C), "5 primary neural models x 4 datasets x 5 seeds")
ckdiff = int((C.checkpoint_file_bytes != C.serialized_bytes).sum())
chk("checkpoint_file_vs_serialized", True, "recorded separately", f"{ckdiff}/100 rows differ in size; "
    f"max |file - in-memory| = {int((C.checkpoint_file_bytes - C.serialized_bytes).abs().max())} bytes",
    "checkpoint archive on disk vs in-memory torch.save(state_dict) (repository convention); not equated",
    status="INFO")
spec_macs = {"s3litenet": 222, "compact_mlp": 248, "param_matched_mlp": 328, "mlp": 1808}
for m, v in spec_macs.items():
    obs = sorted(C[C.model == m].dense_macs.unique())
    chk(f"historical_macs_{m}", obs == [v], v, obs, "dense linear MACs at batch one")
hist_static = pd.read_csv(REPO / "results/efficiency/static_and_quantisation.csv")
hs = hist_static[hist_static.variant == "float32"].merge(C[C.dataset == "unsw_nb15"], on=["model", "seed"])
for col, hcol in (("parameters", "trainable_parameters"), ("dense_macs", "dense_linear_macs"),
                  ("serialized_bytes", "state_dict_bytes")):
    bad = int((hs[col] != hs[hcol]).sum())
    chk(f"historical_static_{col}", bad == 0 and len(hs) == 25, "25 matches", f"{len(hs) - bad} matches",
        f"UNSW-NB15 {col} vs historical static_and_quantisation.csv")

# quality
runs = pd.read_csv(S1 / "runs.csv")
Q = runs[runs.model.isin(PRIMARY_NEURAL5)]

# historical latency (UNSW-NB15 only), primary float32 / soft arms
lat = pd.read_csv(REPO / "results/efficiency/latency_per_round.csv")
lat = lat[(lat.group == "primary") & lat.model.isin(PRIMARY_NEURAL5)]
chk("historical_latency_rows", len(lat) == 250, 250, len(lat), "historical primary rounds for five neural models")
lat_mean = lat.groupby("model").p50_us.mean()
for m, v in {"s3litenet": 49.9, "compact_mlp": 25.1, "param_matched_mlp": 25.4, "mlp": 25.5}.items():
    chk(f"historical_latency_{m}", round(lat_mean[m], 1) == v, v, f"{lat_mean[m]:.6f}",
        "mean of 50 historical round medians (1 dp)")

VIEWS_ALL = {"parameters": ("parameters",), "raw_bytes": ("raw_bytes",), "dense_macs": ("dense_macs",),
             "serialized_bytes": ("serialized_bytes",)}
VIEWS_UNSW = {"latency": ("latency",), "parameters_latency": ("parameters", "latency"),
              "macs_latency": ("dense_macs", "latency")}


def points(d, metric, view_costs, seeds):
    pts = {}
    for m in PRIMARY_NEURAL5:
        q = Q[(Q.dataset == d) & (Q.model == m) & Q.seed.isin(seeds)][metric].mean()
        u = -q if metric == "brier" else q
        cs = []
        for c in view_costs:
            if c == "latency":
                cs.append(lat[(lat.model == m) & lat.seed.isin(seeds)].p50_us.mean())
            else:
                cs.append(C[(C.dataset == d) & (C.model == m) & C.seed.isin(seeds)][c].mean())
        pts[m] = (u, tuple(cs))
    return pts


front_rows = []
for d in DATASETS:
    views = dict(VIEWS_ALL, **(VIEWS_UNSW if d == "unsw_nb15" else {}))
    for metric in METRICS:
        for vname, vc in views.items():
            full = points(d, metric, vc, SEEDS)
            dom = dominator_sets(full)
            loo_counts = {m: 0 for m in full}
            for s in SEEDS:
                keep = [x for x in SEEDS if x != s]
                ld = dominator_sets(points(d, metric, vc, keep))
                for m in full:
                    loo_counts[m] += int(not ld[m])
            for m, (u, cs) in full.items():
                front_rows.append({"dataset": d, "metric": metric, "view": vname, "model": m, "utility": u,
                                   "primary_cost": cs[0], "secondary_cost": cs[1] if len(cs) > 1 else "NA",
                                   "frontier": int(not dom[m]), "dominators": "|".join(dom[m]) or "NONE",
                                   "loo_front_count": loo_counts[m]})
F = pd.DataFrame(front_rows)
safe_csv(F, OUT / "fronts.csv")
a = F[F.view == "parameters"].set_index(["dataset", "metric", "model"]).frontier
b = F[F.view == "raw_bytes"].set_index(["dataset", "metric", "model"]).frontier
chk("raw_vs_parameter_fronts", a.equals(b), "identical membership", "identical" if a.equals(b) else "DIFFER",
    "raw float32 bytes = 4P, so frontiers must agree")
chk("fronts_rows", len(F) == 4 * 4 * 4 * 5 + 4 * 3 * 5, 380, len(F), "eligible model x dataset x metric x view rows")
safe_csv(C[["dataset", "model", "seed", "parameters", "raw_bytes", "dense_macs", "serialized_bytes"]], OUT / "costs.csv")
pd.DataFrame(checks).to_csv(OUT / "checks.csv", index=False)
write_json(OUT / "meta.json", {"run_id": rid, "s1": sys.argv[1], "scripts": script_record(__file__, WORK / "code/pareto.py")})
print(rid)
print(pd.DataFrame(checks)[lambda x: x.status != "PASS"].to_string())
