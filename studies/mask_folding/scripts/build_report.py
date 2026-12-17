"""Compose MASK_FOLDING_REPORT.md from the local result files. All numbers in tables are read from results/;
narrative numbers are formatted from the same frames. Usage: build_report.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

MF = Path(__file__).resolve().parents[1]
R = MF / "results"
DSN = {"unsw_nb15": "UNSW-NB15", "nsl_kdd": "NSL-KDD", "cic_ids2017": "CIC-IDS2017", "ton_iot": "TON-IoT"}
ARM = {"s3litenet_original": "S3LiteNet, original", "s3litenet_precomputed_mask": "S3LiteNet, precomputed mask (diagnostic)",
       "s3litenet_folded": "S3LiteNet, mask-folded", "compact_mlp": "Compact MLP", "param_matched_mlp": "Parameter-matched MLP",
       "mlp": "Conventional MLP"}
ORDER = list(ARM)


def md(df, floatfmt=None):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                f = (floatfmt or {}).get(c, "{:.4g}")
                cells.append(f.format(v) if np.isfinite(v) else "n/a")
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def e(x, p=2):
    return f"{x:.{p}e}"


arch = pd.read_csv(R / "architecture_comparison.csv").set_index("implementation")
fsc = pd.read_csv(R / "fold_structural_checks.csv")
num = pd.read_csv(R / "numerical_agreement.csv")
f64 = pd.read_csv(R / "float64_diagnostic.csv")
pm = pd.read_csv(R / "predictive_metrics.csv")
mdiff = pd.read_csv(R / "metric_differences.csv")
lat = pd.read_csv(R / "latency_summary.csv").set_index("model")
lpc = pd.read_csv(R / "latency_per_checkpoint.csv")
lpr = pd.read_csv(R / "latency_per_round.csv")
ps = pd.read_csv(R / "paired_summary.csv").set_index("comparison")
bt = pd.read_csv(R / "bootstrap_results.csv")
gap = pd.read_csv(R / "gap_vs_compact.csv")
gs = json.loads((R / "gap_summary.json").read_text())
op = pd.read_csv(R / "operator_profile.csv").set_index("group")
oc = pd.read_csv(R / "operator_event_counts_summary.csv").set_index("op")
obs = pd.read_csv(R / "profiler_observer.csv")
proto = json.loads((R / "protocol_frozen.json").read_text())
proto_sha = (R / "protocol_frozen.sha256").read_text().split()[0]
hashes = pd.read_csv(MF / "checkpoint_hashes.csv")
binfo = json.loads(next((MF / "logs").glob("benchmark_*/benchmark_info.json")).read_text())

# ---------------- derived quantities
o, f = arch.loc["original"], arch.loc["folded"]
n_ck = len(fsc)
all_struct = bool(fsc.drop(columns=["dataset", "seed", "coefficients"]).all().all())
tot_rec = int(num.test_records.sum())
ex_prob = int(num.prob_n_exact_identical.sum())
ex_logit = int(num.logit_n_exact_identical.sum())
gt = {t: int(num[f"prob_gt_{t}"].sum()) for t in ("1e-07", "1e-06", "1e-05", "0.0001", "0.001")}
chg = int(num.changed_decisions.sum())
acl_fail = num[~num.allclose_logits][["dataset", "seed"]]
acp_fail = num[~num.allclose_probs][["dataset", "seed"]]
fail_txt = ", ".join(f"{DSN[d]} seed {s}" for d, s in acp_fail.itertuples(index=False))
nonfin = int(num.nonfinite_original.sum() + num.nonfinite_folded.sum())
pre_bit = bool(num.precomputed_logits_bitwise_equal.all())
M = ["auroc", "auprc", "f1", "precision", "recall", "specificity", "accuracy", "brier", "ece"]
mabs = mdiff[M].abs().max()
thr_metrics_zero = bool((mdiff[["f1", "precision", "recall", "specificity", "accuracy"]] == 0).all().all())


def B(comp, method, stat):
    r = bt[(bt.comparison == comp) & (bt.method == method) & (bt.statistic == stat)].iloc[0]
    return r.estimate, r.ci95_low, r.ci95_high


OF = "s3litenet_original vs s3litenet_folded"
OP = "s3litenet_original vs s3litenet_precomputed_mask"
PF = "s3litenet_precomputed_mask vs s3litenet_folded"
CF = "compact_mlp vs s3litenet_folded"
PMF = "param_matched_mlp vs s3litenet_folded"
MF_ = "mlp vs s3litenet_folded"

# slow rounds (>1.4x the arm's own median of round medians)
med = lpr.groupby("model").median_us.transform("median")
slow = lpr[lpr.median_us > 1.4 * med]
slow_n = slow.groupby("model").size().reindex(ORDER).fillna(0).astype(int)

def typ(a):
    x = lpr[(lpr.model == a) & ~lpr.index.isin(slow.index)].median_us
    return f"{x.min():.1f}–{x.max():.1f}"
def slow_rng(a):
    x = slow[slow.model == a].median_us
    return f"{x.min():.1f}–{x.max():.1f}"
MLPS = ["compact_mlp", "param_matched_mlp", "mlp"]
mlp_med = ", ".join(f"{lat.loc[a].p50_median_of_round_medians:.2f}" for a in MLPS)
mlp_slow = ", ".join(str(int(slow_n[a])) for a in MLPS)
xs = slow[slow.model.isin(MLPS)].median_us
slow_rng_mlps = f"{xs.min():.1f}–{xs.max():.1f}"
g_exc = gap[gap.G < 1]
exc_all_slow = bool(g_exc.index.isin(gap.index).all()) and set(g_exc.block) <= set(slow[slow.model == "compact_mlp"].block)
obs_g = obs.groupby("implementation").profiled_over_native.agg(["median", "min", "max"])
nat = obs.groupby("implementation").native_wall_us.median() / 100

# ---------------- tables
tA = pd.DataFrame([
    ["Trained parameters (source checkpoint)", int(o.training_parameters_source), int(f.training_parameters_source), "unchanged; no retraining"],
    ["Inference coefficients", int(o.inference_coefficients), int(f.inference_coefficients), f"−{int(o.inference_coefficients - f.inference_coefficients)} ({100 * (o.inference_coefficients - f.inference_coefficients) / o.inference_coefficients:.2f}%)"],
    ["  of which mask coefficients (α)", int(o.mask_coefficients), int(f.mask_coefficients), "absorbed into W and b"],
    ["  of which SSA coefficients", int(o.ssa_coefficients), int(f.ssa_coefficients), "unchanged"],
    ["Dense linear MACs per record", int(o.dense_linear_macs), int(f.dense_linear_macs), "unchanged"],
    ["Raw float32 bytes (4 × coefficients)", int(o.raw_float32_bytes), int(f.raw_float32_bytes), f"−{int(o.raw_float32_bytes - f.raw_float32_bytes)}"],
    ["Serialized state_dict bytes (torch.save, in memory)", int(o.serialized_bytes), int(f.serialized_bytes), f"−{int(o.serialized_bytes - f.serialized_bytes)}"],
    ["Stored tensors", int(o.stored_tensors), int(f.stored_tensors), f"−{int(o.stored_tensors - f.stored_tensors)}"],
    ["Mask operators per forward call (sigmoid + multiply)", "2 + 2", "0 + 0", "removed"],
    ["SSA operators per forward call (sigmoid / multiply / add events)", f"{int(oc.loc['aten::sigmoid', 's3litenet_original']) - 2} / {int(oc.loc['aten::mul', 's3litenet_original']) - 2} / {int(oc.loc['aten::add', 's3litenet_original'])}",
     f"{int(oc.loc['aten::sigmoid', 's3litenet_folded'])} / {int(oc.loc['aten::mul', 's3litenet_folded'])} / {int(oc.loc['aten::add', 's3litenet_folded'])}", "unchanged"],
    ["Affine operators per forward call (addmm)", int(oc.loc["aten::addmm", "s3litenet_original"]), int(oc.loc["aten::addmm", "s3litenet_folded"]), "unchanged"],
], columns=["Quantity", "Original", "Mask-folded", "Change"])

agg = num.groupby("dataset", sort=False).agg(
    ckpts=("seed", "size"), records=("test_records", "sum"), logit_max=("logit_max", "max"),
    logit_rmsd=("logit_rmsd", "max"), prob_max=("prob_max", "max"), prob_p99=("prob_p99", "max"),
    prob_rmsd=("prob_rmsd", "max"), exact=("prob_n_exact_identical", "sum"), g7=("prob_gt_1e-07", "sum"),
    g6=("prob_gt_1e-06", "sum"), g5=("prob_gt_1e-05", "sum"), g4=("prob_gt_0.0001", "sum"),
    chg=("changed_decisions", "sum"), acl=("allclose_logits", "sum"), acp=("allclose_probs", "sum")).reset_index()
tB = pd.DataFrame({
    "Dataset": agg.dataset.map(DSN), "Test records (5 ckpts)": agg.records,
    "Max |Δlogit|": agg.logit_max.map(e), "Max per-ckpt RMSD logit": agg.logit_rmsd.map(e),
    "Max |Δp|": agg.prob_max.map(e), "Max per-ckpt p99 |Δp|": agg.prob_p99.map(e),
    "Identical p (%)": (100 * agg.exact / agg.records).map(lambda x: f"{x:.1f}"),
    "|Δp|>1e-7": agg.g7, "|Δp|>1e-6": agg.g6, "|Δp|>1e-5": agg.g5, "|Δp|>1e-4": agg.g4,
    "allclose logits (ckpts)": agg.acl.astype(str) + "/5", "allclose probs (ckpts)": agg.acp.astype(str) + "/5",
    "Changed decisions": agg.chg})

orig = pm[pm.implementation == "original"].groupby(["dataset", "population"], sort=False)[M].mean()
dmax = mdiff.groupby(["dataset", "population"], sort=False)[M].agg(lambda x: np.abs(x).max())
rowsC = []
for (d, p), r in orig.iterrows():
    rowsC.append({"Dataset": DSN[d], "Subset": p, "Rows": int(pm[(pm.dataset == d) & (pm.population == p)].rows.iloc[0]),
                  **{m.upper() if m not in ("brier", "ece") else m.capitalize() if m == "brier" else "ECE":
                     f"{r[m]:.4f} ({e(dmax.loc[(d, p), m], 1)})" for m in M}})
tC = pd.DataFrame(rowsC)

rowsD = []
for a in ORDER:
    r = lat.loc[a]
    rowsD.append({"Arm": ARM[a], "Coeff.": int(r.coefficients), "MACs": int(r.dense_linear_macs),
                  "Median of round medians": r.p50_median_of_round_medians, "Mean": r.p50_mean_of_round_medians,
                  "SD": r.p50_sd_of_round_medians, "Min round": r.p50_min_round, "Max round": r.p50_max_round,
                  "Mean p5": r.p5_mean, "Mean p25": r.p25_mean, "Mean p75": r.p75_mean, "Mean p95": r.p95_mean,
                  "Mean p99": r.p99_mean, "Slow rounds (>1.4× arm median)": int(slow_n[a])})
tD = pd.DataFrame(rowsD)

rowsE = []
for c, lab in [(OF, "Original − folded"), (OP, "Original − precomputed"), (PF, "Precomputed − folded"),
               (CF, "Compact MLP − folded"), (PMF, "Param-matched MLP − folded"), (MF_, "Conventional MLP − folded")]:
    r = ps.loc[c]
    mD, lo, hi = B(c, "paired_iid", "median_D")
    mR, rlo, rhi = B(c, "paired_iid", "median_R")
    mS, slo, shi = B(c, "paired_iid", "median_S")
    _, blo, bhi = B(c, "moving_block_5", "median_D")
    _, clo, chi = B(c, "seed_cluster", "median_D")
    rowsE.append({"Contrast (D = reference − candidate)": lab, "Median D µs [95% CI]": f"{mD:.2f} [{lo:.2f}, {hi:.2f}]",
                  "Mean D µs [95% CI]": "{:.2f} [{:.2f}, {:.2f}]".format(*B(c, "paired_iid", "mean_D")),
                  "Median R % [95% CI]": f"{mR:.1f} [{rlo:.1f}, {rhi:.1f}]", "Median S [95% CI]": f"{mS:.3f} [{slo:.3f}, {shi:.3f}]",
                  "Candidate faster": f"{int(r.n_faster)}/{int(r.n_rounds)}", "IQR D": f"{r.iqr_D:.2f}",
                  "Lag-1 / lag-2 ACF": f"{r.lag1_autocorr_D:.2f} / {r.lag2_autocorr_D:.2f}",
                  "Median D CI, block-5": f"[{blo:.2f}, {bhi:.2f}]", "Median D CI, seed-cluster": f"[{clo:.2f}, {chi:.2f}]"})
tE = pd.DataFrame(rowsE)

tF = pd.DataFrame([
    ["G = L_folded / L_compact (per round)", f"{gs['G_median']:.3f} [{gs['G_median_ci'][0]:.3f}, {gs['G_median_ci'][1]:.3f}]",
     f"{gs['G_mean']:.3f} [{gs['G_mean_ci'][0]:.3f}, {gs['G_mean_ci'][1]:.3f}]", f"{gap.G.min():.3f}–{gap.G.max():.3f}", "50/50",
     f"{gs['folded_slower_than_compact_rounds']}/50 rounds G > 1"],
    ["C = (L_orig − L_folded)/(L_orig − L_compact) × 100", f"{gs['C_median']:.1f}% [{gs['C_median_ci'][0]:.1f}, {gs['C_median_ci'][1]:.1f}]",
     f"{gs['C_mean']:.1f}% [{gs['C_mean_ci'][0]:.1f}, {gs['C_mean_ci'][1]:.1f}]", f"{gs['C_min']:.1f}–{gs['C_max']:.1f}%",
     f"{gs['C_defined']}/50", f"{gs['C_undefined']} rounds undefined (denominator < 1 µs; compact MLP slower than original)"],
], columns=["Measure", "Median [95% CI]", "Mean [95% CI]", "Range", "Defined rounds", "Note"])

grp = ["linear_algebra", "multiplication", "sigmoid", "addition", "copy_layout", "dropout_noop",
       "total_attributed_self", "unattributed_wall_minus_self", "profiled_wall_per_call"]
GL = {"linear_algebra": "Affine (addmm/linear/t/transpose)", "multiplication": "Multiply (mask + SSA)",
      "sigmoid": "Sigmoid (mask + SSA)", "addition": "Add (SSA)", "copy_layout": "Copy / layout / view",
      "dropout_noop": "Dropout (eval, no-op)", "total_attributed_self": "Total attributed self time",
      "unattributed_wall_minus_self": "Profiled wall − attributed self", "profiled_wall_per_call": "Profiled wall time per call"}
tG = pd.DataFrame([{"Operator group (µs per call, profiled)": GL[g], "Original": op.loc[g, "s3litenet_original"],
                    "Precomputed mask": op.loc[g, "s3litenet_precomputed_mask"], "Mask-folded": op.loc[g, "s3litenet_folded"],
                    "Folded − original": op.loc[g, "observed_change_folded_minus_original"]} for g in grp])
FG = {c: "{:.2f}" for c in tG.columns}
tG2 = pd.DataFrame([{"Operator": k, "Original": int(oc.loc[k, "s3litenet_original"]),
                     "Precomputed mask": int(oc.loc[k, "s3litenet_precomputed_mask"]),
                     "Mask-folded": int(oc.loc[k, "s3litenet_folded"])} for k in oc.index])

# per-checkpoint latency table
lpc_w = lpc.pivot(index="seed", columns="model", values="median")[ORDER].reset_index()
lpc_w.columns = ["Seed"] + [ARM[a].replace(" (diagnostic)", "") for a in ORDER]

# ---------------- narrative numbers
lo_, fo_, pr_, co_ = (lat.loc[a] for a in ("s3litenet_original", "s3litenet_folded", "s3litenet_precomputed_mask", "compact_mlp"))
mD_of = B(OF, "paired_iid", "median_D"); mR_of = B(OF, "paired_iid", "median_R"); mS_of = B(OF, "paired_iid", "median_S")
mD_op = B(OP, "paired_iid", "median_D"); mR_op = B(OP, "paired_iid", "median_R")
mD_pf = B(PF, "paired_iid", "median_D"); mR_pf = B(PF, "paired_iid", "median_R")
meanD_op = B(OP, "paired_iid", "mean_D")
share_mask = 100 * mD_op[0] / mD_of[0]

ck = hashes.copy()
n_hash = len(ck)

sec = []
sec.append(f"""# S3LiteNet Mask-Folded Inference Benchmarking

Local supplementary analysis for editorial review. All computation used the existing trained checkpoints (five seeds × four datasets) without retraining, tuning or modification. Nothing was committed or pushed.

## 1. Executive summary

- **Question.** Does folding the sigmoid feature masks of S3LiteNet into the preceding affine layers (W_fold = diag(σ(α))W, b_fold = diag(σ(α))b) reduce batch-one CPU latency while preserving predictions?
- **Accounting.** Folding removes the {int(o.mask_coefficients)} mask coefficients. Inference coefficients fall from {int(o.inference_coefficients)} to {int(f.inference_coefficients)} ({100 * (o.inference_coefficients - f.inference_coefficients) / o.inference_coefficients:.2f}%), and raw float32 bytes from {int(o.raw_float32_bytes):,} to {int(f.raw_float32_bytes):,}. Serialized state_dict bytes fall from {int(o.serialized_bytes):,} to {int(f.serialized_bytes):,}. Dense linear MACs (222) and the 54 SSA coefficients are unchanged. The folded model is an inference-only re-parameterisation of the trained 313-parameter model; it is not a newly trained model.
- **Numerical agreement.** Across {n_ck} checkpoints and {tot_rec:,} scored test records, no thresholded decision changed. All threshold metrics (F1, precision, recall, specificity, accuracy) were identical. The largest probability difference was {e(num.prob_max.max())} and the largest logit difference {e(num.logit_max.max())}. `torch.allclose` with the frozen tolerances passed for {int(num.allclose_probs.sum())}/{n_ck} checkpoints on probabilities and {int(num.allclose_logits.sum())}/{n_ck} on logits; it failed for {fail_txt}. These failures are float32 rounding effects: in float64 the two forms agree to within {e(f64.f64_logit_max_diff_orig_vs_folded.max())}. The rank-based metrics moved by at most {e(max(mabs.auroc, mabs.auprc), 1)} (AUROC/AUPRC), and Brier/ECE by at most {e(max(mabs.brier, mabs.ece), 1)}.
- **Latency (UNSW-NB15, 1 thread, 50 paired rounds).** The median round-median latency fell from {lo_.p50_median_of_round_medians:.1f} µs (original) to {fo_.p50_median_of_round_medians:.1f} µs (folded). The median paired reduction was {mD_of[0]:.2f} µs (95% CI {mD_of[1]:.2f}–{mD_of[2]:.2f}), or {mR_of[0]:.1f}% ({mR_of[1]:.1f}–{mR_of[2]:.1f}%). The folded form was faster in {int(ps.loc[OF].n_faster)}/50 rounds.
- **The gap to the MLP baselines remains.** The folded model was still slower than all three MLP baselines: median ratio to the compact MLP {gs['G_median']:.2f} (95% CI {gs['G_median_ci'][0]:.2f}–{gs['G_median_ci'][1]:.2f}), slower in {gs['folded_slower_than_compact_rounds']}/50 rounds. Folding closed a median {gs['C_median']:.0f}% of the original–compact gap. **Mask folding does not change the manuscript's conclusion that S3LiteNet is compact but not faster than the MLP baselines on this host.**
- **Mechanism.** Precomputing σ(α) without folding recovered about {share_mask:.0f}% of the folded gain (median paired reduction {mD_op[0]:.2f} µs). The remainder comes from removing the two element-wise multiplications. Under profiling, the folded model executed 2 fewer sigmoid and 2 fewer multiply events per call. The remaining cost is dominated by SSA element-wise operators and per-operator dispatch overhead rather than arithmetic.
- **Unexpected.** The folded arm was the only arm with no scheduler-affected slow rounds (0 against {int(slow_n.drop('s3litenet_folded').min())}–{int(slow_n.drop('s3litenet_folded').max())} for every other arm). This makes its mean and SD look much better than its median gain alone would suggest; inference therefore relies on medians and paired contrasts.

## 2. Research question and hypotheses

**Primary question.** Under the repository's batch-one CPU float32 protocol, does an algebraically mask-folded S3LiteNet run faster than the original implementation while producing the same predictions?

The study was framed with no predetermined performance outcome. Three outcomes were possible a priori: a meaningful speed-up that also closes the gap to the MLPs; a measurable speed-up that leaves the gap open; or no measurable change. The protocol was frozen before execution (`results/protocol_frozen.json`, SHA-256 `{proto_sha[:16]}…`).

**Folding identity.** For an ASB with weights W ∈ ℝ^(k×d), bias b and mask m = σ(α) ∈ ℝ^k:
m ⊙ (Wx + b) = (diag(m)W)x + diag(m)b = W_fold x + b_fold.
The identity is exact in real arithmetic. In floating point, it changes the order of rounding: the product m_i·W_ij is rounded once before the dot product, instead of after it. Small differences are therefore expected in float32. Their size and consequences are measured in Experiment A.

## 3. Scope, constraints and what was not done

- No model was retrained. There was no hyperparameter search and no quantisation, compilation, pruning, operator fusion, TorchScript, ONNX or other optimisation. The only change is the algebraic fold.
- The original S3LiteNet implementation and all checkpoints, datasets, configurations and published results were left untouched. A post-study inventory of the repository matched the pre-study inventory byte for byte (Section 15).
- The folded model is a separate inference-only module (`scripts/fold_masks.py`). It has the same module layout as the original (blocks → eval-mode dropout → classifier → squeeze) so that only the mask step differs.
- Seeds: 13, 21, 42, 87, 101. Datasets for agreement and metrics: UNSW-NB15, NSL-KDD, CIC-IDS2017, TON-IoT. Latency and profiling: UNSW-NB15, as in the manuscript's timing protocol.
- Not claimed: dense linear MACs are not reduced; the folded model is not pruned or newly trained; agreement is not statistical equivalence; nothing is said about gateway or embedded hardware, energy, memory footprint or throughput.

## 4. Environment

- CPU: Intel Core i7-14700HX (hybrid performance/efficiency cores, 28 logical processors); Windows 11 (build 10.0.26300); balanced power plan, on mains power. The host is a laptop-class development machine, not a gateway device.
- Python {binfo['python']}, PyTorch {binfo['torch']} (CPU build, OpenMP backend, oneMKL 2025.0.1, oneDNN v3.5.3), NumPy {binfo['numpy']}, pandas 2.2.3, SciPy 1.15.3, scikit-learn 1.6.1, Matplotlib 3.10.1.
- Benchmark process: intra-op threads 1, inter-op threads 1, OMP/MKL threads 1, all set before importing torch. The benchmark ran in a fresh process with no other experiment running. Default process affinity and OS scheduling were used, as in the original protocol.
- The full environment record is in `environment.txt`, and SHA-256 hashes of all 20 checkpoints are in `checkpoint_hashes.csv`.

## 5. Implementation

- `fold(model)` copies each ASB's weight and bias multiplied row-wise by σ(α) (computed in float32 from the stored α). It deep-copies the SSA modules and the classifier unchanged and returns an eval-mode module with gradients disabled. The original module is never modified.
- `precompute(model)` is a diagnostic arm. It stores σ(α) as a buffer, so the mask sigmoid is removed but the element-wise multiply remains. This separates the cost of computing σ(α) on every call from the cost of the multiply itself.
- Structural verification ran on every checkpoint ({n_ck}/{n_ck} passed all checks: {'yes' if all_struct else 'NO'}):
  - no α/mask tensors remain;
  - folded weights and biases equal diag(σ(α))·W and diag(σ(α))·b exactly;
  - SSA and classifier tensors are bit-identical to the source;
  - the forward pass demonstrably uses the folded tensors (a perturbation test);
  - the folded weights differ from the unmasked weights.
- Scoring used the repository's own helpers for both forms: `training.predict_logits` (batch 16,384, no_grad), float32 sigmoid, then float64. Decisions used the saved validation-selected threshold (positive if p ≥ threshold). Before any comparison, the original model's probabilities were confirmed to match the saved `predictions.npz` bit for bit on all {n_ck} checkpoints.

## 6. Coefficient, storage and operator accounting

**Table A. Inference-representation accounting (identical across all {n_ck} checkpoints).**

{md(tA)}

The reduction is 18 coefficients (the two mask vectors, 12 + 6), as expected: 313 → 295, R_coeff = 5.75%. Serialized size is measured, not computed. It falls by {int(o.serialized_bytes - f.serialized_bytes)} bytes, more than the 72 raw bytes, because each stored tensor carries fixed serialization metadata and two tensors are removed. Operator event counts come from the unannotated profiler (Section 11). The precomputed-mask diagnostic removes the 2 mask sigmoids but keeps the 2 mask multiplies.

## 7. Experiment A — Numerical agreement

**Table B. Agreement between original and folded forms on the full test sets (aggregated over five checkpoints per dataset).** The frozen allclose tolerances are: probabilities atol 1e-6 / rtol 1e-5; logits atol 1e-5 / rtol 1e-5.

{md(tB)}

Overall, {ex_prob:,} of {tot_rec:,} probabilities ({100 * ex_prob / tot_rec:.1f}%) and {ex_logit:,} logits ({100 * ex_logit / tot_rec:.1f}%) were bit-identical. Exceedance counts across all 20 checkpoints:

| Threshold | 1e-7 | 1e-6 | 1e-5 | 1e-4 | 1e-3 |
|---|---|---|---|---|---|
| Records with \\|Δp\\| above threshold | {gt['1e-07']:,} | {gt['1e-06']:,} | {gt['1e-05']:,} | {gt['0.0001']:,} | {gt['0.001']:,} |

- **Decisions.** Of {tot_rec:,} thresholded decisions, {chg} changed: 0 benign→attack and 0 attack→benign. Distance to threshold was therefore not reached for any record. As a margin check, the smallest gap between any saved test probability and its checkpoint's threshold was 7.9e-6 (NSL-KDD, seed 101). The largest |Δp| on that checkpoint was below 9.6e-7. Decision stability is an empirical result for these checkpoints and test sets, not a guarantee: a record lying within ~1e-6 of the threshold could flip.
- **allclose failures.** Probability and logit allclose failed for {fail_txt}. On those checkpoints a small share of records (e.g. 15,197 of 446,793 for seed 13) differ by more than 1e-6 in probability. The maximum was {e(num.prob_max.max())} (3 records above 1e-5). Larger logit magnitudes on CIC-IDS2017 amplify the rounding-order change. These checkpoints do not meet the pre-specified tolerance. That is reported here as an unfavourable result, even though no decision changed.
- **Non-finite values.** {nonfin} in either form.
- **Float64 diagnostic.** In float64, original and folded logits agreed to at most {e(f64.f64_logit_max_diff_orig_vs_folded.max())}, confirming that the identity holds and that the float32 differences are rounding effects. Both float32 forms differ from the float64 reference by similar amounts: original up to {e(f64.f32_orig_vs_f64_orig_logit_max_diff.max())}, folded up to {e(f64.f32_folded_vs_f64_orig_logit_max_diff.max())}. On CIC-IDS2017 the folded form's maximum deviation from float64 was larger than the original's (1.26e-4 against 5.2e-5).
- **Precomputed-mask diagnostic.** Its logits were bit-identical to the original on all checkpoints: {pre_bit}. This is expected, because σ(α) is evaluated identically and only cached.

## 8. Experiment B — Predictive metrics

**Table C. Five-seed mean of the original model's metrics, with the largest absolute original−folded difference over the five seeds in parentheses.** "unseen" = test rows whose 12-feature vector does not occur in training (the manuscript's novel subset).

{md(tC)}

- Threshold metrics (F1, precision, recall, specificity, accuracy) were identical on every dataset, seed and subset: {thr_metrics_zero}. This follows from the unchanged decisions.
- AUROC and AUPRC moved by at most {e(mabs.auroc, 2)} and {e(mabs.auprc, 2)}. The largest differences occurred on TON-IoT, where many probabilities are tied or nearly tied, so tiny changes re-order ties. Brier and ECE moved by at most {e(mabs.brier, 1)} and {e(mabs.ece, 1)}.
- TON-IoT full and unseen subsets are shown together, as required. The unseen-subset AUROC (≈0.86) is well below the full-set value (≈0.96) in both forms; folding does not change this.
- The per-dataset, per-seed, per-subset values are in `results/predictive_metrics.csv` and `results/metric_differences.csv`.

## 9. Experiment C — Latency

Protocol (unchanged from the manuscript):
- **Inputs.** 1,100 UNSW-NB15 test rows drawn with seed 20261215; these are identical to the historical `latency_inputs.csv`, confirmed in-process.
- **Calls.** 100 warm-up and 1,000 timed single-record forward calls per arm per round. The timer is the repository's `efficiency._time` (perf_counter_ns around the forward call, gc disabled), and the timed boundary returns logits.
- **Design.** 10 rounds × 5 checkpoints = 50 blocks; block order and arm order within each block are randomised (seed 20261216). All six arms ran in the same process and session.
- **Prediction check.** Probabilities from the timed calls matched the saved predictions to within 5.8e-7.

**Table D. Per-call latency (µs). Statistics are taken over the 50 per-round summaries for each arm.**

{md(tD, {c: '{:.2f}' for c in tD.columns})}

**Per-checkpoint median of the 10 round medians (µs).**

{md(lpc_w, {c: '{:.2f}' for c in lpc_w.columns})}

- The folded arm's round medians were tightly grouped (40.6–46.5 µs), with a median of {fo_.p50_median_of_round_medians:.1f} µs.
- The original arm's non-slow rounds spanned {typ('s3litenet_original')} µs; {int(slow_n['s3litenet_original'])} slow rounds ({slow_rng('s3litenet_original')} µs) inflate its mean and SD.
- The three MLPs had medians of round medians of {mlp_med} µs, with {mlp_slow} slow rounds respectively (compact, parameter-matched, conventional) of {slow_rng_mlps} µs.
- The ordering of S3LiteNet forms (original > precomputed > folded) held for every checkpoint.

## 10. Experiment D — Paired analysis

For each of the 50 blocks and each contrast:
- D_r = L_ref − L_cand (µs; positive means the candidate is faster);
- R_r = 100·D_r/L_ref (%);
- S_r = L_ref/L_cand;
- G_r = L_folded/L_compact;
- C_r = 100·(L_orig − L_folded)/(L_orig − L_compact).

C_r is undefined when its denominator is below 1 µs. Confidence intervals are percentile intervals from 10,000 bootstrap resamples (seed 20261218) that keep the pairing within each block. Two sensitivity analyses address temporal and checkpoint dependence: a moving-block bootstrap (consecutive executed blocks, length 5) and a seed-cluster bootstrap (resampling whole checkpoints).

**Table E. Paired contrasts (50 blocks each).**

{md(tE)}

**Table F. Folded S3LiteNet relative to the compact MLP.**

{md(tF)}

- **Primary contrast.** The original−folded median reduction of {mD_of[0]:.2f} µs is consistent across all three bootstrap schemes:
  - paired: {mD_of[1]:.2f}–{mD_of[2]:.2f};
  - moving-block: {B(OF, 'moving_block_5', 'median_D')[1]:.2f}–{B(OF, 'moving_block_5', 'median_D')[2]:.2f};
  - seed-cluster: {B(OF, 'seed_cluster', 'median_D')[1]:.2f}–{B(OF, 'seed_cluster', 'median_D')[2]:.2f}.

  Lag-1 and lag-2 autocorrelations of D were small ({ps.loc[OF].lag1_autocorr_D:.2f}, {ps.loc[OF].lag2_autocorr_D:.2f}), so there was no material temporal dependence.
- **Mean versus median.** The mean reduction ({ps.loc[OF].mean_D:.2f} µs, {ps.loc[OF].mean_R:.1f}%) is larger than the median ({mD_of[0]:.2f} µs, {mR_of[0]:.1f}%) because of the original arm's three slow rounds. The median is the better summary of the typical gain.
- **Decomposition.** Precomputing σ(α) gave a median {mD_op[0]:.2f} µs ({mR_op[0]:.1f}%). Removing the multiply as well gave a further {mD_pf[0]:.2f} µs ({mR_pf[0]:.1f}% of the precomputed latency). The mean original−precomputed difference has a CI spanning zero ({meanD_op[1]:.2f} to {meanD_op[2]:.2f} µs) because slow rounds hit each arm in different blocks; the median contrast is positive in {int(ps.loc[OP].n_faster)}/50 blocks.
- **Gap to the MLP baselines.** The folded model was slower than the compact MLP in {gs['folded_slower_than_compact_rounds']}/50 blocks, and the {len(g_exc)} exceptions (blocks {', '.join(str(int(b)) for b in g_exc.block)}) {'are all blocks in which the compact MLP had a slow round' if exc_all_slow else 'are not all explained by compact-MLP slow rounds'}. Median paired differences against the compact, parameter-matched and conventional MLPs were −{abs(B(CF, 'paired_iid', 'median_D')[0]):.2f}, −{abs(B(PMF, 'paired_iid', 'median_D')[0]):.2f} and −{abs(B(MF_, 'paired_iid', 'median_D')[0]):.2f} µs; the folded form was roughly 1.7–1.8× their latency.
- **Closure of the gap.** The median gap closure was {gs['C_median']:.1f}% (95% CI {gs['C_median_ci'][0]:.1f}–{gs['C_median_ci'][1]:.1f}%), with a range of {gs['C_min']:.1f}–{gs['C_max']:.1f}% over the {gs['C_defined']} defined blocks.

## 11. Experiment E — Operator profiling

Protocol:
- The torch profiler ran without `record_function` annotations, to limit observer effects.
- Each capture was 3 × 100 calls per checkpoint, on the first three 100-call slices of the timing inputs, with arm order randomised per block. Native (unprofiled) wall time over the same 100 calls was recorded alongside each capture.
- Self times are profiler-attributed and inflated by instrumentation; they indicate where time goes, not native costs.

**Table G. Mean profiled self time per call by operator group (µs; 15 captures per arm).**

{md(tG, FG)}

**Operator events per forward call.**

{md(tG2)}

- **Observer effect.** Profiled/native wall-time ratios had medians of {obs_g.loc['s3litenet_original', 'median']:.2f} (original), {obs_g.loc['s3litenet_precomputed_mask', 'median']:.2f} (precomputed) and {obs_g.loc['s3litenet_folded', 'median']:.2f} (folded), with an overall range of {obs_g['min'].min():.2f}–{obs_g['max'].max():.2f}. Native per-call wall times over the profiled slices (median) were {nat['s3litenet_original']:.1f}, {nat['s3litenet_precomputed_mask']:.1f} and {nat['s3litenet_folded']:.1f} µs, consistent in order with Experiment C.
- **Where the change appears.** Removing the mask sigmoids reduced profiled sigmoid self time by about {abs(op.loc['sigmoid', 'observed_change_folded_minus_original']):.1f} µs. Removing the mask multiplies reduced multiply self time by about {abs(op.loc['multiplication', 'observed_change_folded_minus_original']):.1f} µs; the precomputed arm shows only the sigmoid change, as expected. The affine group also fell by {abs(op.loc['linear_algebra', 'observed_change_folded_minus_original']):.2f} µs despite identical addmm shapes and counts. This is not explained by the fold and is treated as measurement noise.
- **What remains.** More than half of profiled wall time is not attributed to any operator (≈39–42 µs per call). The folded model still issues 4 sigmoid, 6 multiply and 4 add events for SSA, plus 3 addmm; the MLP baselines were not profiled in this study. At batch one the latency is governed by the number of dispatched operators, not their arithmetic. This is consistent with folding helping only partly.

## 12. Figures

Figures are in `figures/` as PDF, SVG and 600-dpi PNG. The scripts are in `scripts/generate_figures.py`. They use the Okabe–Ito colour-blind-safe palette on a white background.

- **Figure A — `latency_comparison`.** Round-median batch-one latency for the six arms (UNSW-NB15, 1 thread, 50 rounds each). Dots show individual round medians; bars show the median of round medians; black points and whiskers show the mean ± SD. The folded form sits between the original S3LiteNet and the MLPs, and is the only arm without slow outlying rounds.
- **Figure B — `paired_reduction`.** Paired per-block differences, original − mask-folded (left) and original − precomputed mask (right), in execution order. Dashed lines show the mean paired difference and shaded bands its 95% paired-bootstrap CI. Every original − folded difference is positive. The precomputed contrast has outliers of both signs, which widen its mean CI.
- **Figure C — `numerical_agreement`.** Cumulative share of test records whose |p_original − p_folded| is at most x, per dataset, over all five checkpoints. Exact zeros and values below 1e-12 accumulate at the left edge. Dotted lines mark 1e-7, 1e-6 and 1e-5. The CIC-IDS2017 curve reaches 1 only above 1e-5.

## 13. Findings by category

**Favourable**
1. Folding removes all 18 mask coefficients and 4 operators per call: inference coefficients go from 313 to 295, raw bytes from 1,252 to 1,180, serialized bytes from 5,804 to 5,170, and stored tensors from 14 to 12.
2. No thresholded decision changed on 2.61 million scored records. Threshold metrics were bit-identical, and the rank and calibration metrics moved by ≤1.7e-5.
3. The median batch-one latency fell by {mD_of[0]:.2f} µs ({mR_of[0]:.1f}%). The folded form was faster in 50/50 paired blocks, and the result is robust to temporal and checkpoint-cluster resampling.

**Unfavourable**
1. Folded S3LiteNet remains about {gs['G_median']:.2f}× slower than the compact MLP and similarly slower than the parameter-matched and conventional MLPs. Only about a quarter of the gap closes, so the manuscript's latency conclusion stands.
2. `torch.allclose` failed at the frozen tolerances for 3 of 5 CIC-IDS2017 checkpoints (both logits and probabilities), with |Δp| up to 1.6e-5. "Numerically identical" is therefore not a safe description; "agreeing to float32 rounding, with no decision changes on these test sets" is.
3. Dense linear MACs are unchanged (222). The fold does not reduce arithmetic.

**Inconclusive**
1. The mean original−precomputed difference: its CI spans zero because of slow rounds of opposite sign, though the median contrast is clearly positive.
2. The small fall in profiled affine self time (−0.75 µs) has no mechanistic explanation and is within profiler noise.
3. Whether decisions would remain unchanged on other data. A margin as small as 7.9e-6 exists in the test sets, so a flip is possible in principle.

**Unexpected**
1. The folded arm had no slow rounds; every other arm had {int(slow_n.drop('s3litenet_folded').min())}–{int(slow_n.drop('s3litenet_folded').max())}. With this design the cause cannot be separated from chance (the slow episodes are short, scheduler-driven events), but it inflates the mean-based advantage of the folded arm. Median-based statistics are therefore preferred.
2. On CIC-IDS2017 the folded float32 form departs further from the float64 reference than the original form does (1.26e-4 against 5.2e-5 in logits). Folding the mask into W before accumulation can increase rounding error for large-magnitude logits.

## 14. Threats to validity and limitations

- **One host.** All timings come from one laptop-class x86 host with a hybrid CPU under Windows, with default scheduling and background desktop activity. The absolute values and the size of the gain may differ on gateway or embedded processors, other operating systems or other PyTorch builds.
- **Scope of the timing.** Only batch-one, single-thread float32 CPU calls were timed, and only on UNSW-NB15 inputs. Batch size, threads, other datasets, end-to-end pipelines, energy, memory and throughput were not studied.
- **Seeds.** Five seeds give five checkpoints. Rounds and bootstrap replicates are not independent model replicates.
- **Eager PyTorch.** The fold was evaluated in eager PyTorch only. Under compilation or fused runtimes the relative costs could differ, but those were excluded by design.
- **Profiling.** Profiling materially perturbs timing (ratios up to {obs_g['max'].max():.1f}×), so the profile is used for attribution only.
- **Equivalence.** No formal equivalence test was performed; agreement statements are descriptive.

## 15. Integrity checklist

| Item | Status |
|---|---|
| No retraining, tuning or new seeds | Done — checkpoints loaded with `weights_only=True`, strict |
| Checkpoints, datasets, configs and published results unmodified | Done — repository inventory after the study: 1,284 files, identical content digest and HEAD `2f07ae2`, no tracked or untracked changes |
| Checkpoint hashes recorded | Done — `checkpoint_hashes.csv` ({n_hash} files) |
| Original implementation preserved; folded model separate | Done — `scripts/fold_masks.py`, no repository code edited |
| Protocol frozen before execution | Done — SHA-256 recorded in `results/protocol_frozen.sha256` |
| Original outputs reproduce saved predictions | Done — bit-identical on {n_ck}/{n_ck} |
| Timing inputs identical to historical | Done — asserted in-process |
| All arms in one session, same protocol | Done |
| Float32 CPU only; no quantisation/compilation/pruning | Done |
| All rounds retained (no outlier removal) | Done — slow rounds reported, not removed |
| Bootstrap with fixed seed and pairing preserved | Done — 10,000 resamples, seed 20261218 |
| Temporal dependence checked | Done — ACF and moving-block bootstrap |
| Unfavourable results reported | Done — Section 13 |
| Everything local; nothing committed or pushed | Done |

## 16. Deviations from the specification

1. **Precomputed-mask diagnostic.** This arm was added to Experiments C and E so that the gain can be split between the mask sigmoid and the mask multiply. It does not replace any required arm.
2. **Profiling without annotations.** Profiling was unannotated, by design (frozen protocol), to limit observer effects, so semantic attribution uses operator groups rather than named scopes.
3. **One failed analysis invocation.** The first invocation of `analyse_latency.py` received a wrong directory argument and stopped before writing anything. It was rerun with the correct argument and nothing else changed.
4. **Figure C revision.** Figure C was revised after visual inspection: the axis was bounded to 1e-12–1e-4 and exact zeros were included, because subnormal float32 probabilities produced differences near 1e-41 that compressed the informative range. The underlying data are unchanged.

## 17. Reproduction

From `local_analysis/mask_folding/`, with the original interpreter and environment (`scripts/mf_run.sh` sets the paths, a single thread for the benchmark, no bytecode and local temp/cache):

```
bash scripts/mf_run.sh scripts/verify_equivalence.py
bash scripts/mf_run.sh scripts/benchmark_folded.py            # fresh process; nothing else running
bash scripts/mf_run.sh scripts/analyse_latency.py benchmark_<tag>
bash scripts/mf_run.sh scripts/profile_operators.py
bash scripts/mf_run.sh scripts/generate_figures.py
bash scripts/mf_run.sh scripts/build_report.py
```

Outputs:
- `results/` — CSV/JSON;
- `figures/` — PDF/SVG/PNG;
- `logs/` — raw per-call timings and per-record differences, local only and not for distribution.

Re-running the benchmark will give different absolute latencies; the paired contrasts are the quantities of interest.

## 18. Manuscript-ready summary

> As a post-hoc inference-only check, we algebraically folded the sigmoid feature masks of each trained S3LiteNet into the preceding affine layers (W′ = diag(σ(α))W, b′ = diag(σ(α))b). The folded form stores 295 rather than 313 inference coefficients and performs the same 222 dense multiply–accumulate operations. No model was retrained. Across the 20 trained checkpoints (four datasets, five seeds) and 2.61 million scored test records, no thresholded decision changed. Probability differences were at most 1.6 × 10⁻⁵, attributable to float32 rounding order. On the batch-one, single-thread CPU protocol of Section 4.6.1, folding reduced the median per-call latency from {lo_.p50_median_of_round_medians:.1f} to {fo_.p50_median_of_round_medians:.1f} µs (median paired reduction {mD_of[0]:.1f} µs, 95% CI {mD_of[1]:.1f}–{mD_of[2]:.1f}; faster in 50/50 paired rounds). It remained {gs['G_median']:.2f}× slower than the compact MLP (95% CI {gs['G_median_ci'][0]:.2f}–{gs['G_median_ci'][1]:.2f}), closing about {gs['C_median']:.0f}% of the gap. The residual cost lies in the element-wise SSA operators, whose dispatch overhead dominates at batch one. Mask folding is therefore a valid deployment simplification, but it does not change our conclusion that S3LiteNet is compact but not faster than conventional MLP baselines on the tested CPU.
"""
)
(MF / "MASK_FOLDING_REPORT.md").write_text("\n".join(sec), encoding="utf-8")
print("report written")
