"""Experiment D: paired latency analysis of round medians (unit = one timing round of one checkpoint on this host).

Usage: analyse_latency.py <benchmark_dir_name>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MF = Path(__file__).resolve().parents[1]
RES = MF / "results"
PROTO = json.loads((RES / "protocol_frozen.json").read_text())["paired_analysis"]
B_N, B_SEED, DEN_MIN = PROTO["bootstrap_resamples"], PROTO["bootstrap_seed"], PROTO["gap_fraction_min_denominator_us"]
bench = MF / "logs" / sys.argv[1]
L = pd.read_csv(bench / "latency_per_round.csv")
L.to_csv(RES / "latency_per_round.csv", index=False, float_format="%.17g")
arch = pd.read_csv(RES / "architecture_comparison.csv").set_index("implementation")

ORDER = ["s3litenet_original", "s3litenet_precomputed_mask", "s3litenet_folded", "compact_mlp", "param_matched_mlp", "mlp"]
COEF = {"s3litenet_original": int(arch.loc["original", "inference_coefficients"]),
        "s3litenet_precomputed_mask": int(arch.loc["precomputed_mask", "inference_coefficients"]),
        "s3litenet_folded": int(arch.loc["folded", "inference_coefficients"]),
        "compact_mlp": 269, "param_matched_mlp": 353, "mlp": 1889}
MACS = {"s3litenet_original": 222, "s3litenet_precomputed_mask": 222, "s3litenet_folded": 222, "compact_mlp": 248,
        "param_matched_mlp": 328, "mlp": 1808}

rows = []
for m in ORDER:
    g = L[L.model == m]
    rows.append({"model": m, "coefficients": COEF[m], "dense_linear_macs": MACS[m], "rounds": len(g),
                 "p50_mean_of_round_medians": g.median_us.mean(), "p50_sd_of_round_medians": g.median_us.std(ddof=1),
                 "p50_median_of_round_medians": g.median_us.median(), "p50_min_round": g.median_us.min(),
                 "p50_max_round": g.median_us.max(), "p95_mean": g.p95_us.mean(), "p95_sd": g.p95_us.std(ddof=1),
                 "p99_mean": g.p99_us.mean(), "p99_sd": g.p99_us.std(ddof=1), "mean_call_us_mean": g.mean_us.mean(),
                 "p5_mean": g.p5_us.mean(), "p25_mean": g.p25_us.mean(), "p75_mean": g.p75_us.mean(),
                 "min_call_us": g.min_us.min(), "max_call_us": g.max_us.max(),
                 "max_abs_prob_diff_vs_saved": g.max_abs_prob_diff_vs_saved_original.max()})
summ = pd.DataFrame(rows)
summ.to_csv(RES / "latency_summary.csv", index=False)
per_seed = L.groupby(["model", "seed"]).median_us.agg(["mean", "std", "median", "min", "max"]).reset_index()
per_seed.to_csv(RES / "latency_per_checkpoint.csv", index=False)

W = L.pivot_table(index=["seed", "round"], columns="model", values="median_us")
blk = L.groupby(["seed", "round"]).block.first()
W = W.join(blk).sort_values("block")
COMPS = [("s3litenet_original", "s3litenet_folded"), ("s3litenet_original", "s3litenet_precomputed_mask"),
         ("s3litenet_precomputed_mask", "s3litenet_folded"), ("compact_mlp", "s3litenet_folded"),
         ("param_matched_mlp", "s3litenet_folded"), ("mlp", "s3litenet_folded")]
pair_rows = []
for a, b in COMPS:
    for (s, r), x in W.iterrows():
        pair_rows.append({"comparison": f"{a} vs {b}", "reference": a, "candidate": b, "seed": s, "round": r,
                          "block": int(x.block), "L_reference": x[a], "L_candidate": x[b], "D_us": x[a] - x[b],
                          "R_pct": 100 * (x[a] - x[b]) / x[a], "S": x[a] / x[b]})
PR = pd.DataFrame(pair_rows)
# gap measures relative to the compact MLP
gap = W.reset_index()[["seed", "round", "block"]].copy()
gap["L_original"], gap["L_folded"], gap["L_compact"] = W["s3litenet_original"].values, W["s3litenet_folded"].values, W["compact_mlp"].values
gap["G"] = gap.L_folded / gap.L_compact
den = gap.L_original - gap.L_compact
gap["denominator_us"] = den
gap["C_pct"] = np.where(den >= DEN_MIN, 100 * (gap.L_original - gap.L_folded) / den, np.nan)
gap["C_defined"] = den >= DEN_MIN
PR.to_csv(RES / "paired_latency.csv", index=False, float_format="%.17g")
gap.to_csv(RES / "gap_vs_compact.csv", index=False, float_format="%.17g")


def stats_of(D, R, S):
    return {"mean_D": D.mean(), "median_D": np.median(D), "mean_R": R.mean(), "median_R": np.median(R),
            "mean_S": S.mean(), "median_S": np.median(S), "faster_pct": 100 * (D > 0).mean()}


def acf(x, k):
    x = np.asarray(x) - np.mean(x)
    return float(np.sum(x[k:] * x[:-k]) / np.sum(x * x))


rng = np.random.default_rng(B_SEED)
boot_rows, summ_rows = [], []
for comp, g in PR.groupby("comparison", sort=False):
    g = g.sort_values("block")
    D, R, S = g.D_us.to_numpy(), g.R_pct.to_numpy(), g.S.to_numpy()
    n = len(D)
    st = stats_of(D, R, S)
    q1, q3 = np.percentile(D, [25, 75])
    summ_rows.append({"comparison": comp, "n_rounds": n, **st, "sd_D": D.std(ddof=1), "q1_D": q1, "q3_D": q3,
                      "iqr_D": q3 - q1, "n_faster": int((D > 0).sum()), "n_ties": int((D == 0).sum()),
                      "lag1_autocorr_D": acf(D, 1), "lag2_autocorr_D": acf(D, 2)})
    seeds = g.seed.to_numpy()
    useeds = np.unique(seeds)
    for method in ("paired_iid", "moving_block_5", "seed_cluster"):
        res = []
        for _ in range(B_N):
            if method == "paired_iid":
                idx = rng.integers(0, n, n)
            elif method == "moving_block_5":
                starts = rng.integers(0, n - 5 + 1, int(np.ceil(n / 5)))
                idx = np.concatenate([np.arange(s0, s0 + 5) for s0 in starts])[:n]
            else:
                pick = rng.choice(useeds, len(useeds), replace=True)
                idx = np.concatenate([np.flatnonzero(seeds == u) for u in pick])
            res.append(list(stats_of(D[idx], R[idx], S[idx]).values()))
        res = np.asarray(res)
        for j, k in enumerate(st):
            lo, hi = np.percentile(res[:, j], [2.5, 97.5])
            boot_rows.append({"comparison": comp, "method": method, "statistic": k, "estimate": st[k], "ci95_low": lo,
                              "ci95_high": hi, "resamples": B_N, "seed": B_SEED})
pd.DataFrame(summ_rows).to_csv(RES / "paired_summary.csv", index=False)
pd.DataFrame(boot_rows).to_csv(RES / "bootstrap_results.csv", index=False)
# gap summaries with paired bootstrap
G, C = gap.G.to_numpy(), gap.C_pct.to_numpy()
cd = C[~np.isnan(C)]
gb = rng.integers(0, len(G), (B_N, len(G)))
cb = rng.integers(0, len(cd), (B_N, len(cd))) if len(cd) else None
gs = {"G_mean": G.mean(), "G_median": float(np.median(G)),
      "G_mean_ci": list(np.percentile(G[gb].mean(1), [2.5, 97.5])),
      "G_median_ci": list(np.percentile(np.median(G[gb], 1), [2.5, 97.5])),
      "C_defined": int(len(cd)), "C_undefined": int(np.isnan(C).sum()),
      "C_mean": float(cd.mean()) if len(cd) else None, "C_median": float(np.median(cd)) if len(cd) else None,
      "C_min": float(cd.min()) if len(cd) else None, "C_max": float(cd.max()) if len(cd) else None,
      "C_mean_ci": list(np.percentile(cd[cb].mean(1), [2.5, 97.5])) if len(cd) else None,
      "C_median_ci": list(np.percentile(np.median(cd[cb], 1), [2.5, 97.5])) if len(cd) else None,
      "denominator_min_us": float(den.min()), "folded_slower_than_compact_rounds": int((G > 1).sum())}
(RES / "gap_summary.json").write_text(json.dumps(gs, indent=2))
print(pd.DataFrame(summ_rows).round(3).to_string())
print(json.dumps(gs, indent=1))
