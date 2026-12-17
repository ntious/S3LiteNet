"""Figures A-C for the mask-folding study (white background, Okabe-Ito palette, PDF/SVG/600-dpi PNG)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MF = Path(__file__).resolve().parents[1]
RES, FIG = MF / "results", MF / "figures"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "figure.facecolor": "white",
                     "axes.facecolor": "white", "savefig.facecolor": "white", "pdf.fonttype": 42, "svg.fonttype": "none",
                     "axes.spines.top": False, "axes.spines.right": False})
COL = {"s3litenet_original": "#D55E00", "s3litenet_precomputed_mask": "#E69F00", "s3litenet_folded": "#0072B2",
       "compact_mlp": "#009E73", "param_matched_mlp": "#CC79A7", "mlp": "#56B4E9"}
LAB = {"s3litenet_original": "S3LiteNet\n(original)", "s3litenet_precomputed_mask": "S3LiteNet\n(precomputed\nmask)",
       "s3litenet_folded": "S3LiteNet\n(mask-\nfolded)", "compact_mlp": "Compact\nMLP", "param_matched_mlp": "Param-\nmatched\nMLP",
       "mlp": "MLP"}
ORDER = list(COL)


def save(fig, name):
    for ext, kw in (("pdf", {}), ("svg", {}), ("png", {"dpi": 600})):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)


# Figure A: distribution of round medians
L = pd.read_csv(RES / "latency_per_round.csv")
fig, ax = plt.subplots(figsize=(6.6, 3.2))
rng = np.random.default_rng(0)
for i, m in enumerate(ORDER):
    v = L[L.model == m].median_us.to_numpy()
    ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=9, color=COL[m], alpha=0.55, linewidths=0, zorder=2)
    ax.errorbar(i + 0.32, v.mean(), yerr=v.std(ddof=1), fmt="o", color="black", ms=3.5, capsize=2.5, lw=1, zorder=3)
    ax.hlines(np.median(v), i - 0.25, i + 0.25, color="black", lw=1.2, zorder=3)
ax.set_xticks(range(len(ORDER)), [LAB[m] for m in ORDER])
ax.set_ylabel("Round median latency (µs per call)")
ax.set_ylim(bottom=0)
ax.grid(axis="y", color="#DDDDDD", lw=0.6, zorder=0)
ax.set_title("Batch-one forward-call latency, UNSW-NB15, 1 thread (50 rounds per model)")
ax.text(0.99, 0.98, "Dots: round medians (5 checkpoints × 10 rounds)\nBar: median of round medians\n"
        "Black point ± error bar: mean ± SD of round medians", transform=ax.transAxes, ha="right", va="top", fontsize=7)
save(fig, "latency_comparison")

# Figure B: paired reduction per round
P = pd.read_csv(RES / "paired_latency.csv")
B = pd.read_csv(RES / "bootstrap_results.csv")
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9), sharey=True)
for ax, comp, cand in ((axes[0], "s3litenet_original vs s3litenet_folded", "s3litenet_folded"),
                       (axes[1], "s3litenet_original vs s3litenet_precomputed_mask", "s3litenet_precomputed_mask")):
    g = P[P.comparison == comp].sort_values("block")
    ax.axhline(0, color="black", lw=0.8)
    ax.scatter(np.arange(len(g)), g.D_us, s=12, color=COL[cand], zorder=3)
    b = B[(B.comparison == comp) & (B.method == "paired_iid") & (B.statistic == "mean_D")].iloc[0]
    ax.axhspan(b.ci95_low, b.ci95_high, color=COL[cand], alpha=0.15, lw=0)
    ax.axhline(b.estimate, color=COL[cand], lw=1, ls="--")
    ax.set_xlabel("Timing round (execution order)")
    ax.set_title("Original − mask-folded" if cand == "s3litenet_folded" else "Original − precomputed mask")
    ax.grid(axis="y", color="#DDDDDD", lw=0.6, zorder=0)
axes[0].set_ylabel("Paired difference in round median (µs)\n(positive = faster than original)")
fig.text(0.5, -0.06, "Dashed line: mean paired difference; band: 95% paired bootstrap CI of the mean (10,000 resamples)",
         ha="center", fontsize=7)
save(fig, "paired_reduction")

# Figure C: absolute probability differences per dataset (ECDF of non-zero values; zeros reported)
z = np.load(MF / "logs" / "prob_diffs_local_only.npz")
DS = [("unsw_nb15", "UNSW-NB15", "#0072B2"), ("nsl_kdd", "NSL-KDD", "#E69F00"), ("cic_ids2017", "CIC-IDS2017", "#009E73"),
      ("ton_iot", "TON-IoT", "#CC79A7")]
fig, ax = plt.subplots(figsize=(5.2, 3.2))
lines = []
for key, lab, c in DS:
    v = np.concatenate([z[k] for k in z.files if k.startswith(key + "__")])
    zero_pct = 100 * (v == 0).mean()
    xs = np.logspace(-12, -4, 400)
    ys = np.searchsorted(np.sort(v), xs, side="right") / len(v)
    ax.plot(xs, ys, color=c, lw=1.3, label=f"{lab}: {zero_pct:.1f}% exactly 0, max {v.max():.1e}")
for t in (1e-7, 1e-6, 1e-5):
    ax.axvline(t, color="#888888", lw=0.6, ls=":")
ax.set_xscale("log")
ax.set_xlim(1e-12, 1e-4)
ax.set_ylim(0, 1.02)
ax.set_xlabel("x: |p(original) − p(mask-folded)| (log scale)")
ax.set_ylabel("Share of test records with difference ≤ x\n(exact zeros and values < 1e-12 at left edge)")
ax.set_title("Probability agreement, all test records, 5 checkpoints per dataset")
ax.grid(color="#DDDDDD", lw=0.6)
ax.legend(frameon=False, loc="lower right", fontsize=7)
save(fig, "numerical_agreement")
print("figures written")
