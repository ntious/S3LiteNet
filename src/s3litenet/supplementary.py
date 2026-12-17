"""Supplementary post-hoc analyses: ``s3litenet supplementary [--only PART ...]``.

Read-only over the trained checkpoints, saved metrics and processed data; nothing is retrained or re-tuned, and the
published outputs in ``results/tables``, ``results/figures`` and ``results/efficiency`` are never written. Every
output goes to ``results/supplementary/``. Settings are frozen in ``configs/supplementary.yaml``.

Parts
    seed_sensitivity  per-seed sign consistency of every published paired contrast, with paired-t and exact
                      Wilcoxon p-values (five seeds: the smallest attainable two-sided exact Wilcoxon p is 0.0625)
    overlap           exact feature-vector overlap between test and training rows, label conflicts among the
                      overlapping rows, and five-seed metrics on the full / overlapping / unseen test rows
    folding           agreement between each S3LiteNet checkpoint and its mask-folded rewrite (models/folding.py)

Timing studies (ablation and mask-folding latency sessions, batch/thread sweep, profiling, memory) are kept with
their scripts and per-round data under ``studies/``; see ``studies/README.md``.

These analyses were specified after the primary results were known and are reported as supplementary.
"""
from __future__ import annotations

import copy
import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from . import stats
from .data import load_split
from .efficiency import dense_linear_macs, load_checkpoint, state_dict_bytes
from .evaluation import metrics as eval_metrics
from .experiment import run_dir
from .models import DISPLAY_NAMES
from .models.folding import fold, precompute, stored_coefficients, verify_fold
from .training import predict_logits
from .utils import CONFIGS, DATASETS, RESULTS_DIR, SEEDS, environment, load_yaml, read_json, write_json

LOG = logging.getLogger(__name__)
PARTS = ("seed_sensitivity", "overlap", "folding")
DATASET_NAMES = {"unsw_nb15": "UNSW-NB15", "nsl_kdd": "NSL-KDD", "cic_ids2017": "CIC-IDS2017", "ton_iot": "TON-IoT"}


def _cfg() -> dict:
    return load_yaml(CONFIGS / "supplementary.yaml")


def _out() -> Path:
    tab = RESULTS_DIR / "supplementary" / "tables"
    tab.mkdir(parents=True, exist_ok=True)
    return tab


def _write(df: pd.DataFrame, name: str, out: Path, md: pd.DataFrame | None = None) -> None:
    df.to_csv(out / f"{name}.csv", index=False)
    (out / f"{name}.md").write_text((md if md is not None else df).to_markdown(index=False) + "\n", encoding="utf-8")


# ============================================================================= seed sensitivity
MIN_EXACT_WILCOXON_P_5 = 2 / 2 ** 5  # two-sided, n = 5, all differences of one sign


def seed_sensitivity(out: Path) -> pd.DataFrame:
    """Every published paired contrast (S3LiteNet − comparator), with how many of the five seeds favour S3LiteNet."""
    from .report import collect

    cfg = _cfg()["seed_sensitivity"]
    runs = collect()
    rows = []
    for d, gd in runs.groupby("dataset"):
        ref = gd[gd.model == "s3litenet"].set_index("seed")
        for fam, comps in cfg["families"].items():
            for m in comps:
                c = gd[gd.model == m].set_index("seed")
                seeds = sorted(set(ref.index) & set(c.index))
                if len(seeds) < 2:
                    continue
                for k in cfg["metrics"]:
                    a, b = ref.loc[seeds, k].to_numpy(), c.loc[seeds, k].to_numpy()
                    p = stats.paired(a, b)
                    better = (a < b) if k == "brier" else (a > b)
                    rows.append({"dataset": d, "family": fam, "comparator": m, "metric": k, "n_seeds": len(seeds),
                                 "mean_diff": p["mean_diff"], "ci95_low": p["ci95_low"], "ci95_high": p["ci95_high"],
                                 "ci_excludes_zero": bool(p["ci95_low"] > 0 or p["ci95_high"] < 0),
                                 "seeds_s3litenet_better": int(better.sum()), "seeds_tied": int((a == b).sum()),
                                 "sign_consistent": bool(better.all() or ((~better) & (a != b)).all()),
                                 "t_p": p["t_p"], "wilcoxon_p": p["wilcoxon_p"]})
    df = pd.DataFrame(rows)
    for _, idx in df.groupby(["dataset", "family"]).groups.items():
        df.loc[idx, "t_p_holm"] = stats.holm(df.loc[idx, "t_p"])
        df.loc[idx, "wilcoxon_p_holm"] = stats.holm(df.loc[idx, "wilcoxon_p"])
    df["min_attainable_exact_wilcoxon_p"] = np.where(df.n_seeds == 5, MIN_EXACT_WILCOXON_P_5, np.nan)
    df.to_csv(out / "seed_sensitivity_per_contrast.csv", index=False)

    summ = []
    for fam, g in df.groupby("family", sort=False):
        summ.append({"Family": fam, "Contrasts": len(g), "95% CI excludes 0": int(g.ci_excludes_zero.sum()),
                     "Same sign in all seeds": int(g.sign_consistent.sum()),
                     "S3LiteNet better in 5/5 seeds": int((g.seeds_s3litenet_better == g.n_seeds).sum()),
                     "Comparator better in 5/5 seeds": int(((g.seeds_s3litenet_better == 0) & (g.seeds_tied == 0)).sum()),
                     "Holm paired-t p < 0.05": int((g.t_p_holm < 0.05).sum()),
                     "Holm Wilcoxon p < 0.05": int((g.wilcoxon_p_holm < 0.05).sum()),
                     "Smallest Wilcoxon p": float(g.wilcoxon_p.min())})
    _write(pd.DataFrame(summ), "table_seed_sensitivity", out)
    return df


# ============================================================================= overlap
def _keys(X: np.ndarray) -> np.ndarray:
    """Exact row keys: the raw bytes of each float32 row (the representation the models score)."""
    X = np.ascontiguousarray(X, dtype=np.float32)
    return X.view(np.dtype((np.void, X.dtype.itemsize * X.shape[1]))).ravel()


def overlap_composition(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray) -> tuple[dict, np.ndarray]:
    """Counts describing test rows whose exact feature vector occurs in training, and the overlap mask."""
    k_tr, k_te = _keys(X_tr), _keys(X_te)
    _, inv = np.unique(np.concatenate([k_tr, k_te]), return_inverse=True)
    i_tr, i_te = inv[: len(k_tr)], inv[len(k_tr):]
    n = int(inv.max()) + 1
    pos = np.bincount(i_tr, weights=np.asarray(y_tr, float), minlength=n).astype(np.int64)
    neg = np.bincount(i_tr, minlength=n) - pos
    p_te, n_te = pos[i_te], neg[i_te]
    ov = (p_te + n_te) > 0
    y_te = np.asarray(y_te).astype(int)
    same = np.where(y_te == 1, p_te, n_te)
    return {"test_rows": len(y_te), "test_positives": int(y_te.sum()),
            "overlap_rows": int(ov.sum()), "overlap_pct": 100 * float(ov.mean()),
            "overlap_positives": int(y_te[ov].sum()),
            "overlap_rows_with_conflicting_train_labels": int((ov & (p_te > 0) & (n_te > 0)).sum()),
            "overlap_rows_with_only_opposite_train_label": int((ov & (same == 0)).sum()),
            "unseen_rows": int((~ov).sum()), "unseen_positives": int(y_te[~ov].sum())}, ov


def _score(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    two = 0 < y.sum() < len(y)
    return {"rows": len(y), "positives": int(y.sum()),
            "auroc": float(roc_auc_score(y, p)) if two else np.nan,
            "auprc": float(average_precision_score(y, p)) if two else np.nan,
            "f1": float(f1_score(y, (p >= thr).astype(int), zero_division=0)) if len(y) else np.nan,
            "brier": float(np.mean((p - y) ** 2)) if len(y) else np.nan}


def overlap(out: Path) -> None:
    from .report import novel_test_mask

    comp, per_run = [], []
    for d in DATASETS:
        X_tr, y_tr, _ = load_split(d, "train")
        X_te, y_te, _ = load_split(d, "test")
        c, ov = overlap_composition(X_tr, y_tr, X_te, y_te)
        if not np.array_equal(~ov, novel_test_mask(d)):
            raise RuntimeError(f"{d}: exact-byte overlap disagrees with report.novel_test_mask")
        c["overlap_conflicting_pct_of_overlap"] = 100 * c["overlap_rows_with_conflicting_train_labels"] / max(
            c["overlap_rows"], 1)
        comp.append({"dataset": d, **c})
        y = np.asarray(y_te).astype(int)
        pops = {"full": np.ones(len(y), bool), "overlap": ov, "unseen": ~ov}
        for p in sorted((RESULTS_DIR / "runs" / d).glob("*/seed*/predictions.npz")):
            m, s = p.parent.parent.name, int(p.parent.name[4:])
            thr = read_json(p.parent / "metrics.json")["threshold"]
            with np.load(p) as z:
                pt = z["p_test"]
                if not np.array_equal(z["y_test"].astype(int), y):
                    raise RuntimeError(f"{d}/{m}/seed{s}: saved labels differ from the processed test split")
            for pop, mask in pops.items():
                per_run.append({"dataset": d, "model": m, "seed": s, "population": pop, **_score(y[mask], pt[mask], thr)})
        LOG.info("overlap %s done", d)
    C = pd.DataFrame(comp)
    md = pd.DataFrame({"Dataset": C.dataset.map(DATASET_NAMES), "Test rows": C.test_rows.map("{:,}".format),
                       "Overlapping rows": [f"{r.overlap_rows:,} ({r.overlap_pct:.1f}%)" for r in C.itertuples()],
                       "…with conflicting training labels": [
                           f"{r.overlap_rows_with_conflicting_train_labels:,} ({r.overlap_conflicting_pct_of_overlap:.1f}%)"
                           for r in C.itertuples()],
                       "…training label only opposite": C.overlap_rows_with_only_opposite_train_label.map("{:,}".format),
                       "Unseen rows": C.unseen_rows.map("{:,}".format),
                       "Unseen positive rate": (C.unseen_positives / C.unseen_rows).map("{:.3f}".format),
                       "Full positive rate": (C.test_positives / C.test_rows).map("{:.3f}".format)})
    _write(C, "table_overlap_composition", out, md)
    if not per_run:
        LOG.warning("no saved predictions found (run `s3litenet run` first); population metrics skipped")
        return
    P = pd.DataFrame(per_run)
    P.to_csv(out / "overlap_populations_per_run.csv", index=False)
    wide = []
    order = [m for m in DISPLAY_NAMES if m in set(P.model)]
    for d in DATASETS:
        for m in order:
            g = P[(P.dataset == d) & (P.model == m)]
            if g.empty:
                continue
            row = {"Dataset": DATASET_NAMES[d], "Model": DISPLAY_NAMES[m]}
            for pop in ("full", "overlap", "unseen"):
                v = g[g.population == pop]
                row[f"AUROC {pop}"] = f"{v.auroc.mean():.4f} ± {v.auroc.std(ddof=1):.4f}"
                row[f"F1 {pop}"] = f"{v.f1.mean():.4f} ± {v.f1.std(ddof=1):.4f}"
            wide.append(row)
    (out / "table_overlap_populations.md").write_text(pd.DataFrame(wide).to_markdown(index=False) + "\n",
                                                      encoding="utf-8")


# ============================================================================= folding agreement
def _proba(logits: np.ndarray) -> np.ndarray:
    return torch.sigmoid(torch.from_numpy(logits)).numpy().astype(np.float64)  # as training.predict_proba


def folding(out: Path) -> None:
    cfg = _cfg()["folding"]
    ths = cfg["exceedance_thresholds"]
    rows, acct = [], None
    for d in DATASETS:
        X_te, y_te, _ = load_split(d, "test")
        y = np.asarray(y_te).astype(int)
        X_tr, y_tr, _ = load_split(d, "train")
        _, ov = overlap_composition(X_tr, y_tr, X_te, y_te)
        for s in SEEDS:
            rd = run_dir(d, "s3litenet", s)
            if not (rd / "checkpoint.pt").exists():
                continue
            net = load_checkpoint(d, "s3litenet", s)
            before = {k: v.clone() for k, v in net.state_dict().items()}
            fnet = fold(net)
            checks = verify_fold(net, fnet)
            lo, lf = predict_logits(net, X_te), predict_logits(fnet, X_te)
            po, pf = _proba(lo), _proba(lf)
            unchanged = all(torch.equal(before[k], v) for k, v in net.state_dict().items())
            pre_equal = bool(np.array_equal(predict_logits(precompute(net), X_te), lo))
            n64 = copy.deepcopy(net).double()
            x64 = torch.from_numpy(np.ascontiguousarray(X_te, dtype=np.float64))
            with torch.no_grad():
                d64 = float((n64(x64) - fold(n64, torch.float64)(x64)).abs().max())
            thr = read_json(rd / "metrics.json")["threshold"]
            saved = rd / "predictions.npz"
            matches_saved = None
            if saved.exists():
                with np.load(saved) as z:
                    matches_saved = bool(np.array_equal(z["p_test"], po))
            dl, dp = np.abs(lo.astype(np.float64) - lf), np.abs(po - pf)
            atol_p, rtol_p = cfg["allclose_probabilities"]["atol"], cfg["allclose_probabilities"]["rtol"]
            atol_l, rtol_l = cfg["allclose_logits"]["atol"], cfg["allclose_logits"]["rtol"]
            dec_o, dec_f = po >= thr, pf >= thr
            r = {"dataset": d, "seed": s, "test_rows": len(y), **checks, "source_unchanged": unchanged,
                 "original_matches_saved_predictions": matches_saved, "precomputed_mask_logits_identical": pre_equal,
                 "max_abs_logit_diff": float(dl.max()), "max_abs_prob_diff": float(dp.max()),
                 "p99_abs_prob_diff": float(np.percentile(dp, 99)), "identical_prob_pct": 100 * float((dp == 0).mean()),
                 **{f"rows_abs_prob_diff_gt_{t:g}": int((dp > t).sum()) for t in ths},
                 "allclose_logits": bool(np.allclose(lf, lo, atol=atol_l, rtol=rtol_l)),
                 "allclose_probs": bool(np.allclose(pf, po, atol=atol_p, rtol=rtol_p)),
                 "decisions_changed": int((dec_o != dec_f).sum()),
                 "benign_to_attack": int((~dec_o & dec_f).sum()), "attack_to_benign": int((dec_o & ~dec_f).sum()),
                 "float64_max_abs_logit_diff": d64}
            for pop, mask in (("full", np.ones(len(y), bool)), ("unseen", ~ov)):
                mo, mf = eval_metrics(y[mask], po[mask], thr), eval_metrics(y[mask], pf[mask], thr)
                for k in ("auroc", "auprc", "f1", "brier", "precision", "recall", "specificity", "accuracy"):
                    r[f"{pop}_abs_diff_{k}"] = abs(mo[k] - mf[k])
            rows.append(r)
            if acct is None:
                acct = [{"Representation": "S3LiteNet (trained)", "Stored coefficients": stored_coefficients(net),
                         "Mask coefficients": sum(b.alpha.numel() for b in net.blocks),
                         "Dense linear MACs": dense_linear_macs(net, X_te.shape[1]),
                         "Raw float32 bytes": 4 * stored_coefficients(net),
                         "Serialised state-dict bytes": state_dict_bytes(net), "Stored tensors": len(net.state_dict())},
                        {"Representation": "S3LiteNet (mask-folded)", "Stored coefficients": stored_coefficients(fnet),
                         "Mask coefficients": 0, "Dense linear MACs": dense_linear_macs(fnet, X_te.shape[1]),
                         "Raw float32 bytes": 4 * stored_coefficients(fnet),
                         "Serialised state-dict bytes": state_dict_bytes(fnet), "Stored tensors": len(fnet.state_dict())}]
        LOG.info("folding %s done", d)
    df = pd.DataFrame(rows)
    df.to_csv(out / "folding_agreement_per_checkpoint.csv", index=False)
    _write(pd.DataFrame(acct), "table_folding_accounting", out)
    struct = ["no_mask_tensors", "weights_folded", "biases_folded", "ssa_unchanged", "classifier_unchanged",
              "forward_uses_folded_weights", "source_unchanged"]
    summ = []
    for d, g in df.groupby("dataset", sort=False):
        summ.append({"Dataset": DATASET_NAMES[d], "Checkpoints": len(g), "Test rows (all ckpts)": f"{g.test_rows.sum():,}",
                     "Structural checks": f"{int(g[struct].all(axis=1).sum())}/{len(g)}",
                     "Max |Δ logit|": f"{g.max_abs_logit_diff.max():.2e}", "Max |Δ p|": f"{g.max_abs_prob_diff.max():.2e}",
                     "Identical p (%)": f"{np.average(g.identical_prob_pct, weights=g.test_rows):.1f}",
                     **{f"|Δp| > {t:g}": int(g[f"rows_abs_prob_diff_gt_{t:g}"].sum()) for t in ths},
                     "allclose p (ckpts)": f"{int(g.allclose_probs.sum())}/{len(g)}",
                     "Decisions changed": int(g.decisions_changed.sum()),
                     "Max |Δ AUROC| full / unseen": f"{g.full_abs_diff_auroc.max():.1e} / {g.unseen_abs_diff_auroc.max():.1e}",
                     "Max |Δ F1| full / unseen": f"{g.full_abs_diff_f1.max():.1e} / {g.unseen_abs_diff_f1.max():.1e}",
                     "float64 max |Δ logit|": f"{g.float64_max_abs_logit_diff.max():.1e}"})
    _write(pd.DataFrame(summ), "table_folding_agreement", out)


# ============================================================================= entry point
def build(parts=PARTS) -> None:
    # One intra-op and one inter-op thread throughout, as in `s3litenet run` and `efficiency`: multi-threaded
    # BLAS can change float32 rounding, and the saved predictions were scored single-threaded.
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    tab = _out()
    cfg_path = CONFIGS / "supplementary.yaml"
    write_json(RESULTS_DIR / "supplementary" / "manifest.json", {
        "parts": list(parts), "config": "configs/supplementary.yaml",
        "config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(), "environment": environment(),
        "captured_utc": datetime.now(timezone.utc).isoformat()})
    if "seed_sensitivity" in parts:
        seed_sensitivity(tab)
    if "overlap" in parts:
        overlap(tab)
    if "folding" in parts:
        folding(tab)
    LOG.info("supplementary outputs -> %s", tab.parent)
