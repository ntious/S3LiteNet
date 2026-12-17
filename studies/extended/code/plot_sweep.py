"""Batch sweep figure (manuscript Fig. 8): forward-call latency (a) and throughput (b) on UNSW-NB15, one CPU thread.

Reads the committed per-round sweep file and writes figures/sweep_latency_throughput.png. Each round contributes its
median call latency (p50_us) and its throughput (records_per_s) over all timed calls; markers are medians across the
50 rounds (5 seeds x 10 rounds) and bars span the interquartile range.

    bash studies/extended/code/run.sh studies/extended/code/plot_sweep.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

WORK = Path(__file__).resolve().parents[1]
SEL = json.loads((WORK / "selection.json").read_text(encoding="utf-8"))
ROUNDS = WORK / "timings" / SEL["sweep"] / "rounds_sweep_t1.csv"
OUT = WORK / "figures" / "sweep_latency_throughput.png"

MODELS = {"s3litenet": ("S3LiteNet", "#0072B2", "o"), "mlp": ("MLP", "#D55E00", "s"),
          "param_matched_mlp": ("PM-MLP", "#009E73", "^"), "compact_mlp": ("Compact MLP", "#CC79A7", "D")}


def summarise(df: pd.DataFrame, col: str) -> pd.DataFrame:
    g = df.groupby(["model", "batch"])[col]
    return pd.DataFrame({"median": g.median(), "q1": g.quantile(0.25), "q3": g.quantile(0.75), "n": g.size()}).reset_index()


def main() -> None:
    df = pd.read_csv(ROUNDS)
    assert (df.threads == 1).all()
    lat, thr = summarise(df, "p50_us"), summarise(df, "records_per_s")
    assert (lat.n == 50).all(), "expected 50 rounds per model and batch size"
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))
    for ax, s, scale, ylabel in ((axes[0], lat, 1.0, "Forward-call latency (µs, median)"),
                                 (axes[1], thr, 1e-6, "Throughput (million records/s)")):
        for m, (name, colour, marker) in MODELS.items():
            g = s[s.model == m].sort_values("batch")
            y = g["median"] * scale
            ax.errorbar(g.batch, y, yerr=[y - g.q1 * scale, g.q3 * scale - y], color=colour, marker=marker,
                        markersize=4.5, linewidth=1.2, capsize=2.5, label=name)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(sorted(df.batch.unique()))
        ax.set_xticklabels([str(b) for b in sorted(df.batch.unique())])
        ax.set_xlabel("Batch size (records per call)")
        ax.set_ylabel(ylabel)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(True, which="major", linewidth=0.4, alpha=0.5)
    axes[0].set_yticks([20, 30, 40, 60, 100])
    axes[1].set_yticks([0.01, 0.03, 0.1, 0.3, 1, 3])
    axes[0].set_title("(a) Latency", fontsize=10, loc="left")
    axes[1].set_title("(b) Throughput", fontsize=10, loc="left")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300)
    out_csv = OUT.with_suffix(".csv")
    lat.assign(metric="p50_us").merge(thr.assign(metric="records_per_s"), how="outer").to_csv(out_csv, index=False)
    print(OUT)


if __name__ == "__main__":
    main()
