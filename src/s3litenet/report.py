"""Aggregate run artefacts into the paper's tables and figures (results/tables, results/figures).

Every number is recomputed from the retained per-run predictions and metrics written by
``s3litenet run`` and ``s3litenet efficiency``; nothing is typed in by hand.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import degradation, stats
from .evaluation import calibration
from .experiment import run_dir
from .models import DISPLAY_NAMES
from .utils import DATASETS, RESULTS_DIR, SEEDS, read_json

LOG = logging.getLogger(__name__)
METRICS = ("auroc", "auprc", "f1", "brier")
REFERENCE = "s3litenet"
COMPARATORS = ("mlp", "compact_mlp", "param_matched_mlp", "tabnet", "lightgbm")
ABLATIONS = ("s3litenet_no_asb", "s3litenet_no_ssa")
VARIANT = "s3litenet_plus"  # improved variant, reported separately from the main comparison
DATASET_NAMES = {"unsw_nb15": "UNSW-NB15", "nsl_kdd": "NSL-KDD", "cic_ids2017": "CIC-IDS2017", "ton_iot": "TON-IoT"}


def _models_present(runs: pd.DataFrame) -> list[str]:
    order = ("s3litenet", *ABLATIONS, "mlp", "compact_mlp", "param_matched_mlp", "tabnet", "lightgbm", VARIANT)
    return [m for m in order if m in set(runs["model"])]


def collect() -> pd.DataFrame:
    rows = []
    for p in sorted((RESULTS_DIR / "runs").glob("*/*/seed*/metrics.json")):
        m = read_json(p)
        rows.append({"dataset": m["dataset"], "model": m["model"], "seed": m["seed"], "threshold": m["threshold"],
                     "trainable_parameters": m["trainable_parameters"], "train_seconds": m["train_seconds"],
                     **{k: m["test"][k] for k in (*METRICS, "precision", "recall", "specificity", "accuracy")},
                     **{f"cal_{k}": m["calibration"][k] for k in ("ece", "mce", "slope", "intercept")}})
    return pd.DataFrame(rows)


def _fmt(mean: float, sd: float, d: int = 4) -> str:
    return f"{mean:.{d}f} ± {sd:.{d}f}"


def _write(df: pd.DataFrame, name: str, out: Path, index: bool = False) -> None:
    df.to_csv(out / f"{name}.csv", index=index)
    (out / f"{name}.md").write_text(df.to_markdown(index=index) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- tables
def predictive_table(runs: pd.DataFrame, models: list[str], out: Path) -> None:
    long, wide = [], []
    for (d, m), g in runs.groupby(["dataset", "model"]):
        for k in (*METRICS, *(f"cal_{c}" for c in ("ece", "mce", "slope", "intercept"))):
            long.append({"dataset": d, "model": m, "metric": k, **stats.summary(g.sort_values("seed")[k])})
    long = pd.DataFrame(long)
    long.to_csv(out / "five_seed_summaries.csv", index=False)
    for d in [x for x in DATASETS if x in set(runs["dataset"])]:
        for m in models:
            s = long[(long.dataset == d) & (long.model == m)].set_index("metric")
            if s.empty:
                continue
            params = runs[(runs.dataset == d) & (runs.model == m)]["trainable_parameters"].iloc[0]
            wide.append({"Dataset": DATASET_NAMES[d], "Model": DISPLAY_NAMES[m],
                         "Params": "—" if pd.isna(params) else f"{int(params):,}",
                         **{k.upper(): _fmt(s.loc[k, "mean"], s.loc[k, "sd"]) for k in METRICS},
                         "ECE": _fmt(s.loc["cal_ece", "mean"], s.loc["cal_ece", "sd"])})
    _write(pd.DataFrame(wide), "table_predictive_five_seed", out)


def paired_table(runs: pd.DataFrame, others: tuple[str, ...], name: str, out: Path) -> None:
    """S3LiteNet minus comparator, matched by seed; Holm within each dataset across (comparator, metric)."""
    rows = []
    for d, gd in runs.groupby("dataset"):
        ref = gd[gd.model == REFERENCE].set_index("seed")
        for m in others:
            cmp_ = gd[gd.model == m].set_index("seed")
            seeds = sorted(set(ref.index) & set(cmp_.index))
            if len(seeds) < 2:
                continue
            for k in METRICS:
                rows.append({"dataset": d, "comparator": m, "metric": k,
                             **stats.paired(ref.loc[seeds, k], cmp_.loc[seeds, k])})
    df = pd.DataFrame(rows)
    if df.empty:
        return
    for d, idx in df.groupby("dataset").groups.items():
        df.loc[idx, "t_p_holm"] = stats.holm(df.loc[idx, "t_p"])
        df.loc[idx, "wilcoxon_p_holm"] = stats.holm(df.loc[idx, "wilcoxon_p"])
    df.insert(3, "difference", "S3LiteNet − comparator")
    _write(df, name, out)


def thresholded_table(runs: pd.DataFrame, out: Path) -> None:
    rows = []
    for (d, m), g in runs[runs.model.isin(["s3litenet", "s3litenet_no_ssa", VARIANT])].groupby(["dataset", "model"]):
        for seed in g.seed:
            h = read_json(run_dir(d, m, seed) / "thresholded_masks.json")
            soft = g[g.seed == seed].iloc[0]
            rows.append({"dataset": d, "model": m, "seed": seed, "tau": h["tau"],
                         "active_channels": "/".join(map(str, h["active_channels"])),
                         **{f"soft_{k}": soft[k] for k in METRICS}, **{f"thresholded_{k}": h["test"][k] for k in METRICS}})
    df = pd.DataFrame(rows)
    df.to_csv(out / "thresholded_masks_per_run.csv", index=False)
    summ = []
    for (d, m), g in df.groupby(["dataset", "model"]):
        summ.append({"Dataset": DATASET_NAMES[d], "Model": DISPLAY_NAMES[m],
                     **{f"{k.upper()} soft": _fmt(g[f"soft_{k}"].mean(), g[f"soft_{k}"].std(ddof=1)) for k in METRICS},
                     **{f"{k.upper()} thresholded": _fmt(g[f"thresholded_{k}"].mean(), g[f"thresholded_{k}"].std(ddof=1))
                        for k in METRICS}})
    _write(pd.DataFrame(summ), "table_thresholded_masks_secondary", out)


def bootstrap_table(runs: pd.DataFrame, models: list[str], out: Path, n_boot: int = 2000) -> None:
    per, diff = [], []
    for d in sorted(set(runs.dataset)):
        for seed in SEEDS:
            probs, thr, y = {}, {}, None
            for m in models:
                p = run_dir(d, m, seed) / "predictions.npz"
                if not p.exists():
                    continue
                z = np.load(p)
                y, probs[m] = z["y_test"].astype(int), z["p_test"]
                thr[m] = read_json(run_dir(d, m, seed) / "metrics.json")["threshold"]
            if REFERENCE not in probs:
                continue
            a, b = stats.bootstrap(y, probs, thr, REFERENCE, n_boot=n_boot, seed=seed)
            per += [{"dataset": d, "seed": seed, **r} for r in a]
            diff += [{"dataset": d, "seed": seed, **r} for r in b]
            LOG.info("bootstrap %s seed %d done", d, seed)
    pd.DataFrame(per).to_csv(out / "bootstrap_ci_per_seed.csv", index=False)
    pd.DataFrame(diff).to_csv(out / "bootstrap_paired_difference_per_seed.csv", index=False)


def novel_test_mask(dataset: str) -> np.ndarray:
    """True for test rows whose 12-feature vector does not occur in the training partition."""
    from .data import load_split

    X_tr, _, _ = load_split(dataset, "train")
    X_te, _, _ = load_split(dataset, "test")
    h = lambda X: pd.util.hash_pandas_object(pd.DataFrame(X), index=False).to_numpy()  # noqa: E731
    return ~np.isin(h(X_te), h(X_tr))


def novel_subset_table(runs: pd.DataFrame, models: list[str], out: Path) -> None:
    """Sensitivity analysis: metrics restricted to test rows with feature vectors unseen in training."""
    from .evaluation import metrics as compute

    rows = []
    for d in sorted(set(runs.dataset)):
        mask = novel_test_mask(d)
        for _, r in runs[runs.dataset == d].iterrows():
            z = np.load(run_dir(d, r.model, r.seed) / "predictions.npz")
            y, p = z["y_test"][mask].astype(int), z["p_test"][mask]
            m = compute(y, p, r.threshold) if len(np.unique(y)) == 2 else {k: np.nan for k in METRICS}
            rows.append({"dataset": d, "model": r.model, "seed": r.seed, "n_novel": int(mask.sum()),
                         "novel_fraction": float(mask.mean()), "novel_anomaly_rate": float(y.mean()),
                         **{k: m[k] for k in METRICS}})
    df = pd.DataFrame(rows)
    df.to_csv(out / "novel_test_subset_per_run.csv", index=False)
    wide = []
    for d in [x for x in DATASETS if x in set(df.dataset)]:
        for m in models:
            g = df[(df.dataset == d) & (df.model == m)]
            if g.empty:
                continue
            wide.append({"Dataset": DATASET_NAMES[d], "Novel test rows": f"{g.n_novel.iloc[0]:,} "
                         f"({100 * g.novel_fraction.iloc[0]:.1f}%)", "Model": DISPLAY_NAMES[m],
                         **{k.upper(): _fmt(g[k].mean(), g[k].std(ddof=1)) for k in METRICS}})
    _write(pd.DataFrame(wide), "table_novel_test_subset", out)


def degradation_table(runs: pd.DataFrame, models: list[str], out: Path) -> pd.DataFrame:
    curves, summ = [], []
    for _, r in runs.iterrows():
        c = pd.read_csv(run_dir(r.dataset, r.model, r.seed) / "degradation.csv")
        curves.append(c.assign(dataset=r.dataset, model=r.model, seed=r.seed))
        summ.append(degradation.summarise(c).assign(dataset=r.dataset, model=r.model, seed=r.seed))
    curves, summ = pd.concat(curves, ignore_index=True), pd.concat(summ, ignore_index=True)
    curves.to_csv(out / "degradation_curves_per_run.csv", index=False)
    summ.to_csv(out / "degradation_summary_per_run.csv", index=False)
    rows = []
    for (d, kind, m), g in summ[summ.metric.isin(["auroc", "f1"])].groupby(["dataset", "perturbation", "model"]):
        a, f = g[g.metric == "auroc"], g[g.metric == "f1"]
        rows.append({"Dataset": DATASET_NAMES[d], "Perturbation": kind, "Max severity": a.max_severity.iloc[0],
                     "Model": DISPLAY_NAMES[m],
                     "AUROC decrease": _fmt(a.decrease_at_max.mean(), a.decrease_at_max.std(ddof=1)),
                     "AUROC nAUC": _fmt(a.normalised_auc.mean(), a.normalised_auc.std(ddof=1)),
                     "F1 decrease": _fmt(f.decrease_at_max.mean(), f.decrease_at_max.std(ddof=1)),
                     "F1 nAUC": _fmt(f.normalised_auc.mean(), f.normalised_auc.std(ddof=1))})
    df = pd.DataFrame(rows)
    df["_o"] = df.Model.map({DISPLAY_NAMES[m]: i for i, m in enumerate(models)})
    _write(df.sort_values(["Dataset", "Perturbation", "_o"]).drop(columns="_o"), "table_degradation", out)
    return curves


def efficiency_table(out: Path) -> None:
    eff = RESULTS_DIR / "efficiency"
    if not (eff / "latency_per_round.csv").exists():
        LOG.warning("no latency results; run `s3litenet efficiency`")
        return
    pr = pd.read_csv(eff / "latency_per_round.csv")
    st = pd.read_csv(eff / "static_and_quantisation.csv")
    rows = []
    for (grp, m, v), g in pr.groupby(["group", "model", "variant"], sort=False):
        s = st[(st.model == m) & (st.variant == ("int8_dynamic" if v == "int8" else "float32"))]
        rows.append({"Group": grp, "Model": DISPLAY_NAMES[m], "Variant": v,
                     "Params": "—" if s.empty or pd.isna(s.trainable_parameters.iloc[0]) else int(s.trainable_parameters.iloc[0]),
                     "Dense linear MACs": "—" if s.empty or pd.isna(s.dense_linear_macs.iloc[0]) else int(s.dense_linear_macs.iloc[0]),
                     "State-dict bytes": "—" if s.empty else int(s.state_dict_bytes.median()),
                     "p50 µs (mean ± SD of rounds)": _fmt(g.p50_us.mean(), g.p50_us.std(ddof=1), 1),
                     "p95 µs (mean ± SD of rounds)": _fmt(g.p95_us.mean(), g.p95_us.std(ddof=1), 1),
                     "p50 µs median [min–max]": f"{g.p50_us.median():.1f} [{g.p50_us.min():.1f}–{g.p50_us.max():.1f}]"})
    eff_df = pd.DataFrame(rows)
    g_order = {g: i for i, g in enumerate(("primary", "mask_mode", "int8", "lightgbm"))}
    m_order = {DISPLAY_NAMES[m]: i for i, m in enumerate(("s3litenet", "s3litenet_plus", "mlp", "compact_mlp",
                                                         "param_matched_mlp", "tabnet", "lightgbm"))}
    eff_df = eff_df.sort_values(["Group", "Model", "Variant"], key=lambda c: c.map(g_order) if c.name == "Group"
                                else c.map(m_order) if c.name == "Model" else c).reset_index(drop=True)
    _write(eff_df, "table_efficiency_latency", out)

    # Within-block ratios against S3LiteNet (primary group only) and S3LiteNet thresholded vs soft.
    ratios = []
    prim = pr[pr.group == "primary"].pivot_table(index="block", columns="model", values="p50_us")
    for m in [c for c in prim.columns if c != "s3litenet"]:
        r = prim["s3litenet"] / prim[m]
        ratios.append({"comparison": f"S3LiteNet / {DISPLAY_NAMES[m]} (p50)", "median": r.median(), "min": r.min(),
                       "max": r.max(), "blocks_s3litenet_slower": int((r > 1).sum()), "blocks": int(r.notna().sum())})
    mm = pr[pr.group == "mask_mode"].pivot_table(index="block", columns="variant", values="p50_us")
    if {"soft", "thresholded"} <= set(mm.columns):
        r = mm["thresholded"] / mm["soft"]
        ratios.append({"comparison": "S3LiteNet thresholded / soft (p50)", "median": r.median(), "min": r.min(),
                       "max": r.max(), "blocks_s3litenet_slower": int((r > 1).sum()), "blocks": int(r.notna().sum())})
    q = pr[pr.group == "int8"].pivot_table(index=["block", "model"], columns="variant", values="p50_us").reset_index()
    for m, g in q.groupby("model"):
        r = g["int8"] / g["float32"]
        ratios.append({"comparison": f"{DISPLAY_NAMES[m]} INT8 / float32 (p50)", "median": r.median(), "min": r.min(),
                       "max": r.max(), "blocks_s3litenet_slower": None, "blocks": int(r.notna().sum())})
    _write(pd.DataFrame(ratios), "table_latency_ratios", out)

    qrows = []
    for m, g in st.groupby("model", sort=False):
        f, i = g[g.variant == "float32"].set_index("seed"), g[g.variant == "int8_dynamic"].set_index("seed")
        if i.empty:
            continue
        qrows.append({"Model": DISPLAY_NAMES[m], **{f"Δ{k.upper()} (INT8 − FP32)":
                      _fmt((i[k] - f.loc[i.index, k]).mean(), (i[k] - f.loc[i.index, k]).std(ddof=1)) for k in METRICS},
                      "State-dict bytes FP32 → INT8": f"{int(f.state_dict_bytes.median())} → {int(i.state_dict_bytes.median())}"})
    _write(pd.DataFrame(qrows), "table_quantisation", out)


# ----------------------------------------------------------------------------- figures
def figures(runs: pd.DataFrame, models: list[str], curves: pd.DataFrame, fig: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    main = [m for m in models if m not in ABLATIONS]
    colors = dict(zip(main, ["#1b6ca8", "#7f7f7f", "#b07aa1", "#59a14f", "#e15759", "#f28e2b", "#17becf"]))
    for d in sorted(set(runs.dataset)):
        figr, ax = plt.subplots(figsize=(5, 5))
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        for m in main:
            ys, ps = [], []
            for s in SEEDS:
                p = run_dir(d, m, s) / "predictions.npz"
                if p.exists():
                    z = np.load(p)
                    ys.append(z["y_test"]), ps.append(z["p_test"])
            if not ys:
                continue
            bins = [b for b in calibration(np.concatenate(ys), np.concatenate(ps))["bins"] if b["n"]]
            ax.plot([b["mean_pred"] for b in bins], [b["frac_pos"] for b in bins], marker="o", ms=3, lw=1.2,
                    label=DISPLAY_NAMES[m], color=colors[m])
        ax.set(xlabel="Mean predicted probability", ylabel="Observed positive fraction", xlim=(0, 1), ylim=(0, 1),
               title=f"Reliability, {DATASET_NAMES[d]} (5 seeds pooled, 15 bins)")
        ax.legend(fontsize=8, frameon=False)
        figr.tight_layout()
        figr.savefig(fig / f"reliability_{d}.png", dpi=200)
        plt.close(figr)

        kinds = list(degradation.SEVERITIES)
        figd, axes = plt.subplots(1, len(kinds), figsize=(4 * len(kinds), 3.4), sharey=True)
        cd = curves[curves.dataset == d]
        for ax, kind in zip(axes, kinds):
            for m in main:
                g = cd[(cd.perturbation == kind) & (cd.model == m)].groupby("severity").auroc
                if g.ngroups:
                    mu, sd = g.mean(), g.std(ddof=1)
                    ax.plot(mu.index, mu.values, marker="o", ms=3, label=DISPLAY_NAMES[m], color=colors[m])
                    ax.fill_between(mu.index, mu - sd, mu + sd, color=colors[m], alpha=0.12, lw=0)
            ax.set(title=kind, xlabel="severity")
        axes[0].set_ylabel("Test AUROC (mean ± SD, 5 seeds)")
        axes[-1].legend(fontsize=7, frameon=False)
        figd.suptitle(DATASET_NAMES[d])
        figd.tight_layout()
        figd.savefig(fig / f"degradation_{d}.png", dpi=200)
        plt.close(figd)


def readme_results(out: Path) -> None:
    """Copy the headline tables into README.md between the RESULTS markers (no hand-typed numbers)."""
    from .utils import ROOT

    readme = ROOT / "README.md"
    if not readme.exists():
        return
    pred = pd.read_csv(out / "table_predictive_five_seed.csv")
    parts = ["Five-seed mean ± SD on the held-out test split. Every model uses the validation-selected threshold. "
             "Generated by `s3litenet report`; the full tables are in `results/tables/`.\n"]
    for d in pred.Dataset.unique():
        parts += [f"**{d}**\n", pred[pred.Dataset == d].drop(columns="Dataset").to_markdown(index=False), ""]
    eff = out / "table_efficiency_latency.csv"
    if eff.exists():
        e = pd.read_csv(eff)
        e = e[e.Group.isin(["primary", "lightgbm"])].drop(columns=["Group"])
        parts += ["**Implementation measures (UNSW-NB15 checkpoints).** Latency is batch-one host-CPU forward-call "
                  "latency (µs), over 10 rounds × 5 checkpoints of 1,000 timed calls. LightGBM `predict` is a "
                  "separate interface group, not a like-for-like forward call.\n", e.to_markdown(index=False), ""]
    parts += ["Paired tests, ablations, calibration, bootstrap intervals, degradation, thresholded masks, novel-test-row "
              "and INT8 analyses: `results/tables/`. Figures: `results/figures/`."]
    text = readme.read_text(encoding="utf-8")
    a, b = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
    if a in text and b in text:
        head, rest = text.split(a, 1)
        readme.write_text(head + a + "\n" + "\n".join(parts) + "\n" + b + rest.split(b, 1)[1], encoding="utf-8")


def build(n_boot: int = 2000) -> None:
    out, fig = RESULTS_DIR / "tables", RESULTS_DIR / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.mkdir(parents=True, exist_ok=True)
    runs = collect()
    runs.to_csv(out / "all_runs.csv", index=False)
    models = _models_present(runs)
    predictive_table(runs, models, out)
    paired_table(runs, COMPARATORS, "table_paired_tests", out)
    paired_table(runs, ABLATIONS, "table_ablation_paired_tests", out)
    paired_table(runs, (VARIANT,), "table_variant_paired_tests", out)
    thresholded_table(runs, out)
    novel_subset_table(runs, models, out)
    curves = degradation_table(runs, models, out)
    efficiency_table(out)
    figures(runs, models, curves, fig)
    readme_results(out)
    bootstrap_table(runs, [m for m in models if m not in ABLATIONS], out, n_boot=n_boot)
    LOG.info("tables -> %s ; figures -> %s", out, fig)
