"""Architectural accounting, Experiment A (numerical agreement + float64 diagnostic) and Experiment B
(predictive performance preservation) for mask folding. Reads repository artefacts only."""
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(1)
from s3litenet.data import load_split  # noqa: E402
from s3litenet.efficiency import dense_linear_macs, load_checkpoint, state_dict_bytes  # noqa: E402
from s3litenet.evaluation import calibration, metrics  # noqa: E402
from s3litenet.experiment import run_dir  # noqa: E402
from s3litenet.models import count_trainable_parameters  # noqa: E402
from s3litenet.report import novel_test_mask  # noqa: E402
from s3litenet.training import predict_logits  # noqa: E402

from fold_masks import coefficient_count, fold, precompute, tensor_count, verify_fold  # noqa: E402

MF = Path(__file__).resolve().parents[1]
RES = MF / "results"
REPO = Path(os.environ["S3L_REPO"])
PROTO = json.loads((RES / "protocol_frozen.json").read_text())
DATASETS, SEEDS = PROTO["datasets"], PROTO["seeds"]
TH = PROTO["probability_exceedance_thresholds"]


def sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def prob(logits):
    return torch.sigmoid(torch.from_numpy(logits)).numpy().astype(np.float64)


def stats(diff, prefix):
    return {f"{prefix}_max": float(diff.max()), f"{prefix}_mean": float(diff.mean()),
            f"{prefix}_median": float(np.median(diff)), f"{prefix}_p95": float(np.percentile(diff, 95)),
            f"{prefix}_p99": float(np.percentile(diff, 99)), f"{prefix}_rmsd": float(np.sqrt(np.mean(diff ** 2))),
            f"{prefix}_n_exact_identical": int((diff == 0).sum())}


hashes, arch, agree, perf, fold_checks, f64 = [], [], [], [], [], []
diff_store = {}
for d in DATASETS:
    X, y, _ = load_split(d, "test")
    novel = novel_test_mask(d)
    for s in SEEDS:
        rd = run_dir(d, "s3litenet", s)
        hashes.append({"dataset": d, "seed": s, "checkpoint_sha256": sha(rd / "checkpoint.pt"),
                       "hyperparameters_sha256": sha(rd / "hyperparameters.json"),
                       "predictions_sha256": sha(rd / "predictions.npz"), "checkpoint_bytes": (rd / "checkpoint.pt").stat().st_size})
        thr = json.loads((rd / "metrics.json").read_text())["threshold"]
        net = load_checkpoint(d, "s3litenet", s)
        fo, pc = fold(net), precompute(net)
        vf = verify_fold(net, fo)
        fold_checks.append({"dataset": d, "seed": s, **vf})
        for name, m in (("original", net), ("precomputed_mask", pc), ("folded", fo)):
            arch.append({"dataset": d, "seed": s, "implementation": name,
                         "training_parameters_source": count_trainable_parameters(net),
                         "trainable_parameters_of_module": sum(p.numel() for p in m.parameters() if p.requires_grad),
                         "inference_coefficients": coefficient_count(m), "stored_tensors": tensor_count(m),
                         "dtype": str(next(iter(m.state_dict().values())).dtype),
                         "raw_float32_bytes": 4 * coefficient_count(m), "serialized_bytes": state_dict_bytes(m),
                         "dense_linear_macs": dense_linear_macs(m, 12),
                         "ssa_coefficients": sum(v.numel() for k, v in m.state_dict().items() if "activation" in k),
                         "mask_coefficients": sum(v.numel() for k, v in m.state_dict().items()
                                                  if k.endswith("alpha") or k.endswith("mask"))})
        lo = predict_logits(net, X)
        lf = predict_logits(fo, X)
        lp = predict_logits(pc, X)
        with np.load(rd / "predictions.npz", allow_pickle=False) as z:
            p_saved = z["p_test"]
        po, pf, pp = prob(lo), prob(lf), prob(lp)
        dl, dp = np.abs(lo.astype(np.float64) - lf.astype(np.float64)), np.abs(po - pf)
        diff_store[f"{d}|{s}"] = dp
        yo, yf = (po >= thr).astype(int), (pf >= thr).astype(int)
        ch = yo != yf
        row = {"dataset": d, "seed": s, "test_records": len(y), "threshold": thr,
               "original_matches_saved_bitwise": bool(np.array_equal(po, p_saved)),
               "nonfinite_original": int((~np.isfinite(lo)).sum()), "nonfinite_folded": int((~np.isfinite(lf)).sum()),
               **stats(dl, "logit"), **stats(dp, "prob"),
               **{f"prob_gt_{t:g}": int((dp > t).sum()) for t in TH},
               **{f"prob_gt_{t:g}_pct": float(100 * (dp > t).mean()) for t in TH},
               "allclose_logits": bool(torch.allclose(torch.from_numpy(lf), torch.from_numpy(lo),
                                                      **PROTO["allclose_logits"])),
               "allclose_probs": bool(torch.allclose(torch.from_numpy(pf), torch.from_numpy(po),
                                                     **PROTO["allclose_probabilities"])),
               "identical_decisions": int((~ch).sum()), "changed_decisions": int(ch.sum()),
               "agreement_pct": float(100 * (~ch).mean()),
               "benign_to_attack": int(((yo == 0) & (yf == 1)).sum()), "attack_to_benign": int(((yo == 1) & (yf == 0)).sum()),
               "changed_max_dist_to_threshold": float(np.abs(po[ch] - thr).max()) if ch.any() else np.nan,
               "changed_min_dist_to_threshold": float(np.abs(po[ch] - thr).min()) if ch.any() else np.nan,
               "precomputed_logit_max_diff": float(np.abs(lo.astype(np.float64) - lp).max()),
               "precomputed_logits_bitwise_equal": bool(np.array_equal(lo, lp)),
               "precomputed_changed_decisions": int(((pp >= thr) != (po >= thr)).sum())}
        agree.append(row)
        # float64 diagnostic
        n64 = copy.deepcopy(net).double().eval()
        f64m = fold(n64, dtype=torch.float64)
        X64 = torch.from_numpy(X.astype(np.float64))
        with torch.no_grad():
            l64o, l64f = n64(X64).numpy(), f64m(X64).numpy()
        f64.append({"dataset": d, "seed": s, "f64_logit_max_diff_orig_vs_folded": float(np.abs(l64o - l64f).max()),
                    "f64_logit_mean_diff": float(np.abs(l64o - l64f).mean()),
                    "f32_orig_vs_f64_orig_logit_max_diff": float(np.abs(lo.astype(np.float64) - l64o).max()),
                    "f32_folded_vs_f64_orig_logit_max_diff": float(np.abs(lf.astype(np.float64) - l64o).max()),
                    "f32_orig_vs_f32_folded_logit_max_diff": float(dl.max())})
        # Experiment B
        for pop, mask in (("full", np.ones(len(y), bool)), ("unseen", novel)):
            for name, p in (("original", po), ("folded", pf)):
                mt = metrics(y[mask], p[mask], thr)
                perf.append({"dataset": d, "seed": s, "population": pop, "implementation": name, "rows": int(mask.sum()),
                             **{k: mt[k] for k in ("auroc", "auprc", "f1", "precision", "recall", "specificity",
                                                   "accuracy", "brier")},
                             "ece": calibration(y[mask], p[mask])["ece"], "decision_threshold": thr})
        print("done", d, s, flush=True)

pd.DataFrame(hashes).to_csv(MF / "checkpoint_hashes.csv", index=False)
A = pd.DataFrame(arch)
A.to_csv(RES / "architecture_per_checkpoint.csv", index=False)
var = A.groupby("implementation")[["inference_coefficients", "serialized_bytes", "dense_linear_macs", "stored_tensors"]].nunique()
summ = A.groupby("implementation").agg({c: "first" for c in A.columns if c not in ("dataset", "seed", "implementation")})
summ["serialized_bytes_min"] = A.groupby("implementation").serialized_bytes.min()
summ["serialized_bytes_max"] = A.groupby("implementation").serialized_bytes.max()
summ.reset_index().to_csv(RES / "architecture_comparison.csv", index=False)
pd.DataFrame(fold_checks).to_csv(RES / "fold_structural_checks.csv", index=False)
pd.DataFrame(agree).to_csv(RES / "numerical_agreement.csv", index=False)
pd.DataFrame(f64).to_csv(RES / "float64_diagnostic.csv", index=False)
P = pd.DataFrame(perf)
P.to_csv(RES / "predictive_metrics.csv", index=False)
k = ["dataset", "seed", "population"]
mcols = ["auroc", "auprc", "f1", "precision", "recall", "specificity", "accuracy", "brier", "ece"]
o = P[P.implementation == "original"].set_index(k)[mcols]
f = P[P.implementation == "folded"].set_index(k)[mcols]
D = (f - o).reset_index()
D.to_csv(RES / "metric_differences.csv", index=False)
np.savez_compressed(RES.parent / "logs" / "prob_diffs_local_only.npz", **{k_.replace("|", "__"): v for k_, v in diff_store.items()})
print("variation across checkpoints:\n", var)
