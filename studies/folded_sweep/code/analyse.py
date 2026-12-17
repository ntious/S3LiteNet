"""Analyse a folded-sweep session.

Usage: analyse.py <run_id>        (reads runs/<run_id>/, writes runs/<run_id>/analysis/)

Outputs
    correctness_summary.csv   original vs folded at each thread x batch: max |diff|, allclose, exceedances, flips
    latency_summary.csv       per thread x batch x arm: median and IQR of round medians, median round p95, throughput
    paired_ratios.csv         per thread x batch: within-block ratios (median, IQR, blocks favouring the numerator)
                              with 95% bootstrap intervals (blocks resampled; checkpoints resampled with their rounds)
    folding_saving.csv        folded vs original: median within-block saving in us and %, with the same intervals
    ranking.csv               arm order by median round-median latency and by paired ratios, per condition
    figures/                  primary (1 thread) latency/throughput by batch; paired ratios by batch and threads
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path(__file__).resolve().parents[1]
CFG = json.loads((WORK / "protocol.json").read_text(encoding="utf-8"))
RUN = WORK / "runs" / sys.argv[1]
OUT = RUN / "analysis"
OUT.mkdir(exist_ok=True)
NAMES = {"s3litenet": "S3LiteNet", "s3litenet_folded": "Folded S3LiteNet", "compact_mlp": "Compact MLP"}
RATIOS = [tuple(r.split("/")) for r in CFG["ratios"]]
NB, BSEED = CFG["bootstrap"]["resamples"], CFG["bootstrap"]["seed"]

R = pd.concat([pd.read_csv(f) for f in sorted(RUN.glob("rounds_t*.csv"))], ignore_index=True)
C = pd.concat([pd.read_csv(f) for f in sorted(RUN.glob("correctness_t*.csv"))], ignore_index=True)
assert len(R) == len(CFG["threads"]) * len(CFG["batch_sizes"]) * len(CFG["seeds"]) * CFG["n_rounds"] * len(CFG["arms"])

# ----------------------------------------------------------------------------- correctness
cs = C.groupby(["threads", "batch"]).agg(
    checkpoints=("seed", "nunique"), records_per_checkpoint=("n_records", "first"),
    max_abs_logit_diff=("max_abs_logit_diff", "max"), max_abs_prob_diff=("max_abs_prob_diff", "max"),
    min_identical_prob_pct=("identical_prob_pct", "min"),
    logits_allclose_ckpts=("logits_allclose", "sum"), probs_allclose_ckpts=("probs_allclose", "sum"),
    logit_tol_exceedances=("logit_tol_exceedances", "sum"), prob_tol_exceedances=("prob_tol_exceedances", "sum"),
    decision_flips=("decision_flips", "sum"),
    original_max_abs_diff_vs_saved=("s3litenet_max_abs_diff_vs_saved", "max"),
    original_decisions_differ_from_saved=("s3litenet_decisions_differ_from_saved", "sum"),
    folded_decisions_differ_from_saved=("s3litenet_folded_decisions_differ_from_saved", "sum"),
    compact_max_abs_diff_vs_saved=("compact_mlp_max_abs_diff_vs_saved", "max"),
    compact_decisions_differ_from_saved=("compact_mlp_decisions_differ_from_saved", "sum")).reset_index()
cs.to_csv(OUT / "correctness_summary.csv", index=False)

# ----------------------------------------------------------------------------- latency summary
q = lambda p: (lambda x: float(np.percentile(x, p)))  # noqa: E731
ls = R.groupby(["threads", "batch", "model"]).agg(
    rounds=("p50_us", "size"), median_us=("p50_us", "median"), q1_us=("p50_us", q(25)), q3_us=("p50_us", q(75)),
    median_p95_us=("p95_us", "median"), median_records_per_s=("records_per_s", "median"),
    q1_records_per_s=("records_per_s", q(25)), q3_records_per_s=("records_per_s", q(75)),
    max_abs_prob_diff_vs_saved=("max_abs_prob_diff_vs_saved", "max")).reset_index()
ls.to_csv(OUT / "latency_summary.csv", index=False)

# ----------------------------------------------------------------------------- paired contrasts
rng = np.random.default_rng(BSEED)
n_blocks = len(CFG["seeds"]) * CFG["n_rounds"]
IID = rng.integers(0, n_blocks, size=(NB, n_blocks))
CKPT = rng.integers(0, len(CFG["seeds"]), size=(NB, len(CFG["seeds"])))


def boot(values: np.ndarray, seeds: np.ndarray, stat=np.median) -> tuple[float, float, float, float]:
    iid = stat(values[IID], axis=1)
    by_seed = [values[seeds == s] for s in CFG["seeds"]]
    ck = np.array([stat(np.concatenate([by_seed[i] for i in row])) for row in CKPT])
    return (*np.percentile(iid, [2.5, 97.5]), *np.percentile(ck, [2.5, 97.5]))


pr, sv = [], []
for (t, b), g in R.groupby(["threads", "batch"]):
    w = g.pivot_table(index=["seed", "round"], columns="model", values="p50_us").reset_index()
    seeds = w.seed.to_numpy()
    for num, den in RATIOS:
        r = (w[num] / w[den]).to_numpy()
        lo, hi, clo, chi = boot(r, seeds)
        pr.append({"threads": t, "batch": b, "ratio": f"{num}/{den}", "blocks": len(r), "median_ratio": float(np.median(r)),
                   "q1": float(np.percentile(r, 25)), "q3": float(np.percentile(r, 75)),
                   "blocks_numerator_faster": int((r < 1).sum()), "blocks_tied": int((r == 1).sum()),
                   "ci95_blocks_low": lo, "ci95_blocks_high": hi, "ci95_checkpoints_low": clo, "ci95_checkpoints_high": chi})
    d = (w["s3litenet"] - w["s3litenet_folded"]).to_numpy()
    pct = 100 * d / w["s3litenet"].to_numpy()
    dl, dh, dcl, dch = boot(d, seeds)
    pl, ph, pcl, pch = boot(pct, seeds)
    sv.append({"threads": t, "batch": b, "median_saving_us": float(np.median(d)),
               "ci95_blocks_us_low": dl, "ci95_blocks_us_high": dh, "ci95_checkpoints_us_low": dcl, "ci95_checkpoints_us_high": dch,
               "median_saving_pct": float(np.median(pct)), "ci95_blocks_pct_low": pl, "ci95_blocks_pct_high": ph,
               "ci95_checkpoints_pct_low": pcl, "ci95_checkpoints_pct_high": pch,
               "blocks_folded_faster": int((d > 0).sum()), "blocks": len(d)})
PR, SV = pd.DataFrame(pr), pd.DataFrame(sv)
PR.to_csv(OUT / "paired_ratios.csv", index=False)
SV.to_csv(OUT / "folding_saving.csv", index=False)

# ----------------------------------------------------------------------------- ranking and crossovers
rk = []
for (t, b), g in ls.groupby(["threads", "batch"]):
    order = g.sort_values("median_us").model.tolist()
    p = PR[(PR.threads == t) & (PR.batch == b)].set_index("ratio").median_ratio
    rk.append({"threads": t, "batch": b, "order_by_median_latency": " < ".join(NAMES[m] for m in order),
               "folded_faster_than_original_paired": bool(p["s3litenet_folded/s3litenet"] < 1),
               "folded_faster_than_compact_paired": bool(p["s3litenet_folded/compact_mlp"] < 1),
               "original_faster_than_compact_paired": bool(p["s3litenet/compact_mlp"] < 1)})
RK = pd.DataFrame(rk)
RK.to_csv(OUT / "ranking.csv", index=False)

# ----------------------------------------------------------------------------- figures
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)
STYLE = {"s3litenet": ("#0072B2", "o"), "s3litenet_folded": ("#E69F00", "s"), "compact_mlp": ("#CC79A7", "D")}
fmt = FuncFormatter(lambda v, _: f"{v:g}")
bs = CFG["batch_sizes"]


def xaxis(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(bs)
    ax.set_xticklabels([str(b) for b in bs])
    ax.set_xlabel("Batch size (records per call)")
    ax.grid(True, linewidth=0.4, alpha=0.5)


fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))
t1 = ls[ls.threads == CFG["primary"]["threads"]]
for m, (c, mk) in STYLE.items():
    g = t1[t1.model == m].sort_values("batch")
    axes[0].errorbar(g.batch, g.median_us, yerr=[g.median_us - g.q1_us, g.q3_us - g.median_us], color=c, marker=mk,
                     ms=4.5, lw=1.2, capsize=2.5, label=NAMES[m])
    y = g.median_records_per_s / 1e6
    axes[1].errorbar(g.batch, y, yerr=[y - g.q1_records_per_s / 1e6, g.q3_records_per_s / 1e6 - y], color=c, marker=mk,
                     ms=4.5, lw=1.2, capsize=2.5, label=NAMES[m])
for ax, lab, title in ((axes[0], "Forward-call latency (µs, median)", "(a) Latency"),
                       (axes[1], "Throughput (million records/s)", "(b) Throughput")):
    xaxis(ax)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(fmt)
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel(lab)
    ax.set_title(title, fontsize=10, loc="left")
axes[0].set_yticks([20, 30, 40, 60, 100])
axes[1].set_yticks([0.01, 0.03, 0.1, 0.3, 1, 3])
axes[1].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "primary_one_thread.png", dpi=300)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), sharey=False)
TCOL = {1: "#000000", 2: "#0072B2", 4: "#009E73", 8: "#D55E00"}
for ax, ratio, title in ((axes[0], "s3litenet_folded/s3litenet", "(a) Folded / original"),
                         (axes[1], "s3litenet_folded/compact_mlp", "(b) Folded / compact MLP")):
    for t in CFG["threads"]:
        g = PR[(PR.threads == t) & (PR.ratio == ratio)].sort_values("batch")
        ax.errorbar(g.batch, g.median_ratio, yerr=[g.median_ratio - g.q1, g.q3 - g.median_ratio], color=TCOL[t],
                    marker="o", ms=4, lw=1.1 if t != 1 else 1.8, capsize=2.5, label=f"{t} thread{'s' if t > 1 else ''}")
    ax.axhline(1, color="grey", lw=0.8, ls="--")
    xaxis(ax)
    ax.set_ylabel("Within-block latency ratio (median)")
    ax.set_title(title, fontsize=10, loc="left")
axes[0].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "paired_ratios_by_threads.png", dpi=300)
plt.close(fig)
print(OUT)
