"""Stage 8: assemble appendix tables (schema-exact) and the numerical summaries cited in the narrative.

Usage: s8_analysis.py <selection.json>
"""
import csv
import gzip
import io
import json
import math
import sys

import numpy as np
import pandas as pd

from common import (CORE4, DATASETS, METRICS, PRIMARY6, PRIMARY_NEURAL5, REPO, SEEDS, WORK, new_run_id, read_json,
                    script_record, sha256_file, write_json)

SEL = read_json(sys.argv[1])
rid = new_run_id("s8")
OUT = WORK / "report" / rid
OUT.mkdir(parents=True)
T = lambda k: WORK / "tables" / SEL[k]  # noqa: E731
SCHEMA = dict(l.split() for l in (WORK / "kit/schemas.txt").read_text().splitlines())
summary = {}


def fmt(v):
    if v is None:
        return "NA"
    if isinstance(v, (bool, np.bool_)):
        return "1" if v else "0"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        if math.isnan(v):
            return "NA"
        if float(v).is_integer() and abs(v) < 1e15:
            return str(int(v)) if False else format(float(v), ".15g")
        return format(float(v), ".15g")
    s = str(v)
    return "NA" if s in ("", "nan", "None") else s


def table(name, df):
    cols = SCHEMA[name].split(",")
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(cols)
    for r in df[cols].itertuples(index=False):
        w.writerow([fmt(x) for x in r])
    (OUT / f"{name}.csv").write_text(buf.getvalue(), encoding="utf-8")
    return buf.getvalue()


checks = []
for k in ("s1", "s2", "s3"):
    c = pd.read_csv(T(k) / "checks.csv", dtype=str, keep_default_na=False)
    c["check_id"] = k + "." + c["check_id"]
    checks.append(c)


def chk(cid, ok, expected, observed, expl, status=None):
    checks.append(pd.DataFrame([{"check_id": cid, "status": status or ("PASS" if ok else "FLAG"),
                                 "expected": str(expected), "observed": str(observed), "explanation": expl}]))


# ----------------------------------------------------------------------------- runs, paired, ranks
runs = pd.read_csv(T("s1") / "runs.csv")
P = pd.read_csv(T("s1") / "paired_full.csv")
tabs = {"runs": table("runs", runs), "paired": table("paired", P)}
RS = pd.read_csv(T("s1") / "ranks_summary.csv")
summary["ranks"] = RS.to_dict("records")
B = P[P.family == "baseline"]
summary["inv1"] = {
    "n_tests": {f: int((P.family == f).sum()) for f in ("baseline", "ablation", "follow_on")},
    "baseline_ci_excludes_zero": int(((B.ci95_low > 0) | (B.ci95_high < 0)).sum()),
    "baseline_sign_stable": int(B.sign_stable.sum()),
    "min_t_holm": float(P.t_p_holm.min()), "min_w_holm": float(P.wilcoxon_p_holm.min()),
    "min_t_raw": float(P.t_p.min()),
    "count_t_holm_lt05": int((P.t_p_holm < 0.05).sum()), "count_w_holm_lt05": int((P.wilcoxon_p_holm < 0.05).sum()),
    "count_t_raw_lt05": int((P.t_p < 0.05).sum()), "count_w_raw_lt05": int((P.wilcoxon_p < 0.05).sum()),
    "methods": P.method.value_counts().to_dict(), "ties_total": int(P.tied_abs.sum()),
    "zero_diffs": int(P.n_zero.sum()), "dz_undefined": int(P.dz.isna().sum()),
}

# ----------------------------------------------------------------------------- costs and fronts
C = pd.read_csv(T("s2") / "costs.csv")
F = pd.read_csv(T("s2") / "fronts.csv", keep_default_na=False)
tabs["costs"] = table("costs", C)
tabs["fronts"] = table("fronts", F)

# ----------------------------------------------------------------------------- overlap
V = pd.read_csv(T("s3") / "vectors.csv")
O = pd.read_csv(T("s3") / "overlap.csv")
S = pd.read_csv(T("s3") / "subsets_full.csv")
tabs["vectors"] = table("vectors", V)
tabs["overlap"] = table("overlap", O)
tabs["subsets"] = table("subsets", S)
summary["sparse_cells"] = int(S["sparse"].sum())
summary["empty_cells"] = int((S.rows == 0).sum())
summary["single_class_cells"] = int(((S.rows > 0) & S.auroc.isna()).sum())

# ----------------------------------------------------------------------------- timing
hist = pd.read_csv(REPO / "results/efficiency/latency_per_round.csv")
hist = hist[(hist.group == "primary") & hist.model.isin(PRIMARY_NEURAL5)].copy()
raw = pd.read_csv(REPO / "results/efficiency/latency_raw_per_call.csv.gz")
raw = raw[(raw.group == "primary") & raw.model.isin(PRIMARY_NEURAL5)]
tot = raw.groupby(["seed", "round", "model"]).latency_ns.agg(["sum", "size"]).reset_index()
hist = hist.merge(tot, on=["seed", "round", "model"], how="left")
man = read_json(REPO / "results/efficiency/latency_manifest.json")["timed_vs_scored_max_abs_prob_diff"]
# recompute p50 from historical raw calls as a consistency check
p50r = raw.groupby(["seed", "round", "model"]).latency_ns.apply(lambda v: np.percentile(v / 1e3, 50)).rename("p50r")
hist = hist.merge(p50r.reset_index(), on=["seed", "round", "model"])
chk("timing.historical_p50_from_raw", np.allclose(hist.p50_us, hist.p50r, atol=0.051), "|p50 - raw p50| <= 0.05 us",
    f"max {np.abs(hist.p50_us - hist.p50r).max():.4f}", "historical round p50 recomputed from retained per-call file")
chk("timing.historical_calls", bool((hist["size"] == 1000).all()), 1000, int(hist["size"].min()), "timed calls per round")
H = pd.DataFrame({"session": "historical", "batch": 1, "threads": 1, "seed": hist.seed, "round": hist["round"],
                  "model": hist.model, "position": hist.position, "warmups": 100, "timed_calls": 1000,
                  "p50_us": hist.p50_us, "p95_us": hist.p95_us, "total_timed_us": hist["sum"] / 1e3,
                  "amortized_us": hist.p50_us, "records_per_s": 1e6 * 1000 / (hist["sum"] / 1e3),
                  "max_abs_prob_diff": [man[f"primary/{m}/{'soft' if m == 's3litenet' else 'float32'}/seed{s}"]
                                        for m, s in zip(hist.model, hist.seed)]})
A = pd.read_csv(WORK / "timings" / SEL["ablation"] / "rounds_ablation_t1.csv")
SW = pd.concat([pd.read_csv(f) for f in sorted((WORK / "timings" / SEL["sweep"]).glob("rounds_sweep_t*.csv"))])
TIM = pd.concat([H, A, SW], ignore_index=True)
tabs["timing"] = table("timing", TIM)
chk("timing.rows", len(TIM) == 5350, 5350, len(TIM), "250 historical + 300 ablation + 4800 sweep arm-rounds")
mx = float(pd.concat([A, SW]).max_abs_prob_diff.max())
chk("timing.output_identity", mx <= 1e-5, "<= 1e-5", f"{mx:.3e}", "timed outputs vs saved probabilities (new sessions)")

# investigation 4: matched contrasts within the ablation session
abl = A.pivot_table(index=["seed", "round"], columns="model", values="p50_us")
inv4 = {}
for c in ["compact_mlp", "param_matched_mlp", "mlp", "s3litenet_no_ssa", "s3litenet_no_asb"]:
    d = abl["s3litenet"] - abl[c]
    r = abl["s3litenet"] / abl[c]
    inv4[c] = {"n": int(len(d)), "median_diff": float(d.median()), "q1_diff": float(d.quantile(.25)),
               "q3_diff": float(d.quantile(.75)), "median_ratio": float(r.median()), "q1_ratio": float(r.quantile(.25)),
               "q3_ratio": float(r.quantile(.75)), "min_ratio": float(r.min()), "max_ratio": float(r.max()),
               "n_positive": int((d > 0).sum()), "n_ties": int((d == 0).sum()), "n_negative": int((d < 0).sum()),
               "per_seed_median_ratio": {int(s): float(g.median()) for s, g in r.groupby(level=0)},
               "per_seed_median_diff": {int(s): float(g.median()) for s, g in d.groupby(level=0)}}
summary["inv4"] = inv4
ag = A.groupby("model").p50_us
summary["ablation_rounds"] = {m: {"mean": float(ag.mean()[m]), "sd": float(ag.std()[m]), "median": float(ag.median()[m]),
                                  "min": float(ag.min()[m]), "max": float(ag.max()[m]),
                                  "p95_mean": float(A.groupby("model").p95_us.mean()[m]),
                                  "p95_sd": float(A.groupby("model").p95_us.std()[m])} for m in ag.mean().index}
hg = H.groupby("model").p50_us
summary["historical_rounds"] = {m: {"mean": float(hg.mean()[m]), "sd": float(hg.std()[m]), "median": float(hg.median()[m]),
                                    "min": float(hg.min()[m]), "max": float(hg.max()[m]),
                                    "p95_mean": float(H.groupby("model").p95_us.mean()[m])} for m in hg.mean().index}
review = {m: 100 * (summary["ablation_rounds"][m]["mean"] / summary["historical_rounds"][m]["mean"] - 1) for m in CORE4}
summary["context_review_pct"] = review
for m, v in review.items():
    chk(f"timing.context_review_{m}", abs(v) <= 10, "|change| <= 10%", f"{v:+.2f}%",
        "ablation-session mean round median vs historical (core four); >10% triggers context review, not exclusion")
ho = sorted(CORE4, key=lambda m: summary["historical_rounds"][m]["mean"])
no = sorted(CORE4, key=lambda m: summary["ablation_rounds"][m]["mean"])
summary["order_hist"], summary["order_new"] = ho, no
# slow rounds in the ablation session
s3 = A[A.model == "s3litenet"].sort_values("p50_us", ascending=False)
summary["s3_slow_rounds"] = s3.head(6)[["seed", "round", "block", "position", "p50_us", "p95_us", "cpu_migrations",
                                        "distinct_cpus"]].to_dict("records")
# block-level co-movement: were other arms in the same block also slow?
blk = A.pivot_table(index="block", columns="model", values="p50_us")
summary["ablation_block_corr_s3_vs_mlp"] = float(blk["s3litenet"].corr(blk["mlp"]))
summary["ablation_wall"] = read_json(WORK / "timings" / SEL["ablation"] / "session_log.json")["log"]
summary["sweep_log"] = [{k: v for k, v in x.items() if k not in ("stdout_tail", "stderr_tail")}
                        for x in read_json(WORK / "timings" / SEL["sweep"] / "session_log.json")["log"]]

# investigation 6
g = SW.groupby(["threads", "batch", "model"])
sw = g.agg(p50_mean=("p50_us", "mean"), p50_sd=("p50_us", "std"), p95_mean=("p95_us", "mean"), p95_sd=("p95_us", "std"),
           amort_mean=("amortized_us", "mean"), amort_sd=("amortized_us", "std"), rps_mean=("records_per_s", "mean"),
           rps_sd=("records_per_s", "std")).reset_index()
sw.to_csv(OUT / "sweep_condition_summary.csv", index=False)
pv = SW.pivot_table(index=["threads", "batch", "seed", "round"], columns="model", values="p50_us")
ratios = []
for (t, b), gg in pv.groupby(level=[0, 1]):
    for c in ("compact_mlp", "param_matched_mlp", "mlp"):
        r = gg["s3litenet"] / gg[c]
        ratios.append({"threads": t, "batch": b, "comparator": c, "median_ratio": float(r.median()),
                       "q1": float(r.quantile(.25)), "q3": float(r.quantile(.75)), "min": float(r.min()),
                       "max": float(r.max()), "n_s3_slower": int((r > 1).sum()), "n": int(len(r))})
RT = pd.DataFrame(ratios)
RT.to_csv(OUT / "sweep_ratios.csv", index=False)
summary["sweep_reversals"] = RT[RT.median_ratio < 1].to_dict("records")
summary["sweep_any_block_s3_faster"] = int((RT.n - RT.n_s3_slower).sum())
summary["sweep_ratio_range"] = [float(RT.median_ratio.min()), float(RT.median_ratio.max())]
# rank of models by mean p50 per condition
rk = sw.pivot_table(index=["threads", "batch"], columns="model", values="p50_mean")
summary["sweep_s3_rank_counts"] = rk.rank(axis=1)["s3litenet"].value_counts().to_dict()
summary["sweep_mlp_order_by_condition"] = {f"t{t}_b{b}": list(r.sort_values().index) for (t, b), r in rk.iterrows()}

# ----------------------------------------------------------------------------- profiling
PR = pd.read_csv(WORK / "profiles" / SEL["profile"] / "profile.csv")
OB = pd.read_csv(WORK / "profiles" / SEL["profile"] / "observer.csv")
CM = pd.read_csv(WORK / "profiles" / SEL["profile"] / "capture_meta.csv", keep_default_na=False)
IV = pd.read_csv(WORK / "profiles" / SEL["profile"] / "instrumentation_validation.csv")
tabs["profile"] = table("profile", PR)
tabs["observer"] = table("observer", OB)
sums = PR.groupby(["model", "seed", "capture", "view"]).share_pct.sum()
chk("profile.share_totals", bool((sums.sub(100).abs() <= 0.01).all()), "100 +/- 0.01", f"range {sums.min():.6f}-{sums.max():.6f}",
    "category shares per capture and view")
chk("profile.nonnegative_self", bool((PR.self_cpu_us >= 0).all()) and float(CM.min_self_us.min()) >= 0, ">= 0",
    f"min event self {CM.min_self_us.min():.3f} us", "nonnegative self CPU times")
chk("profile.rows", len(PR) == 6 * 5 * 3 * 15, 1350, len(PR), "6 models x 5 seeds x 3 captures x (7 semantic + 8 operator)")
chk("profile.instrumentation_identity", bool(IV.annotated_bitwise_equal.all()), "bitwise equal", int(IV.annotated_bitwise_equal.sum()),
    "annotated copy vs native outputs on 1,100 inputs (30 checkpoints)")
chk("profile.excluded_events", True, "recorded", int(CM.excluded_events_outside_forward.sum()),
    "events outside forward scopes excluded (profiler infrastructure / output handling)", status="INFO")
uncl = sorted({n for s in CM.unclassified_op_names for n in s.split("|") if n})
summary["profile_unclassified"] = uncl
chk("profile.unclassified_names", True, "documented", "|".join(uncl) or "none", "operator names mapped to 'other'",
    status="INFO")
chk("profile.forward_scopes", bool((CM.forward_scopes == 100).all()), 100, f"{CM.forward_scopes.min()}-{CM.forward_scopes.max()}",
    "forward scopes per capture")
ps = PR.groupby(["model", "view", "category"]).agg(
    med_share=("share_pct", "median"), q1=("share_pct", lambda v: v.quantile(.25)), q3=("share_pct", lambda v: v.quantile(.75)),
    med_us=("self_us_per_call", "median"), q1_us=("self_us_per_call", lambda v: v.quantile(.25)),
    q3_us=("self_us_per_call", lambda v: v.quantile(.75))).reset_index()
ps.to_csv(OUT / "profile_summary.csv", index=False)
summary["profile_summary"] = ps.to_dict("records")
tot = PR.groupby(["model", "seed", "capture", "view"]).self_us_per_call.sum().xs("semantic", level="view")
summary["profile_total_self_per_call"] = {m: {"median": float(v.median()), "q1": float(v.quantile(.25)),
                                              "q3": float(v.quantile(.75))} for m, v in tot.groupby(level=0)}
pse = PR[PR.view == "semantic"].groupby(["model", "seed", "category"]).share_pct.median().unstack()
pse.to_csv(OUT / "profile_semantic_per_seed.csv")
OB["annot_ratio"] = OB.annotated_wall_us / OB.native_wall_us
OB["prof_ratio"] = OB.profiled_wall_us / OB.native_wall_us
summary["observer"] = {m: {"annot_med": float(g.annot_ratio.median()), "annot_q1": float(g.annot_ratio.quantile(.25)),
                           "annot_q3": float(g.annot_ratio.quantile(.75)), "prof_med": float(g.prof_ratio.median()),
                           "prof_q1": float(g.prof_ratio.quantile(.25)), "prof_q3": float(g.prof_ratio.quantile(.75)),
                           "native_us_per_call_med": float((g.native_wall_us / g.forward_calls).median())}
                       for m, g in OB.groupby("model")}

# ----------------------------------------------------------------------------- memory
M = pd.read_csv(WORK / "memory" / SEL["memory"] / "memory.csv")
MP = pd.read_csv(WORK / "memory" / SEL["memory"] / "memory_private.csv")
tabs["memory"] = table("memory", M)
chk("memory.rows", len(M) == 75, 75, len(M), "60 model processes + 15 blank controls")
ok = all((M[f"delta_{a}_bytes"] == M[f"{b}_bytes"] - M[f"{c}_bytes"]).all() for a, b, c in
         (("load", "loaded", "baseline"), ("forward", "active_peak", "warm_idle"), ("total", "active_peak", "baseline")))
chk("memory.delta_identities", ok, "exact", ok, "signed deltas reconstruct from phase values")
page = int(M.page_bytes.iloc[0])
mem = {}
for d in ("load", "forward", "total"):
    bl = M[M.model == "blank"]
    for s in SEEDS:
        pass
    ctrl = float(bl[f"delta_{d}_bytes"].abs().max())
    thr = max(page, ctrl)
    for m in [*CORE4, "blank"]:
        v = M[M.model == m][f"delta_{d}_bytes"]
        mem.setdefault(m, {})[d] = {"median": float(v.median()), "q1": float(v.quantile(.25)), "q3": float(v.quantile(.75)),
                                     "min": float(v.min()), "max": float(v.max()), "threshold": thr,
                                     "unresolved": bool(abs(v.median()) <= thr),
                                     "n_unresolved": int((v.abs() <= thr).sum()), "n": int(len(v))}
summary["memory"] = mem
summary["memory_poll"] = {"median_of_median_ms": float(M.median_poll_ms.median()), "max_ms": float(M.max_poll_ms.max()),
                          "samples_active_min": int(M.samples_active.min()), "samples_active_med": float(M.samples_active.median()),
                          "page": page}
summary["memory_abs"] = {m: {k: float(M[M.model == m][k].median()) for k in
                             ("baseline_bytes", "loaded_bytes", "warm_idle_bytes", "active_peak_bytes", "load_peak_bytes",
                              "warmup_peak_bytes")} for m in [*CORE4, "blank"]}
priv = {}
for m in [*CORE4, "blank"]:
    g = MP[MP.model == m]
    priv[m] = {d: float(g[f"delta_{d}_private_bytes"].median()) for d in ("load", "forward", "total")}
summary["memory_private"] = priv
pcols = ["model", "seed", "replicate", "baseline_private_bytes", "loaded_private_bytes", "warm_idle_private_bytes",
         "active_peak_private_bytes", "delta_load_private_bytes", "delta_forward_private_bytes", "delta_total_private_bytes"]
buf = io.StringIO()
MP[pcols].to_csv(buf, index=False, lineterminator="\n")
tabs["memory_private"] = buf.getvalue()

# ----------------------------------------------------------------------------- inventory and closing checks
ib = read_json(WORK / "audit" / f"{SEL['inventory_before']}.json")
ia = read_json(WORK / "audit" / f"{SEL['inventory_after']}.json")
chk("integrity.inventory_digest", ib["sorted_relpath_hash_digest"] == ia["sorted_relpath_hash_digest"],
    ib["sorted_relpath_hash_digest"], ia["sorted_relpath_hash_digest"], "SHA-256 of sorted relative-path/hash list, before vs after")
chk("integrity.inventory_files", ib["files"] == ia["files"], ib["files"], ia["files"], "repository file count before vs after")
chk("integrity.head", ib["head"] == ia["head"], ib["head"], ia["head"], "repository revision unchanged")
chk("integrity.tracked_changes", ia["porcelain_tracked_changes"] == "", "none", ia["porcelain_tracked_changes"] or "none",
    "no tracked-file modifications after execution")
proto = (WORK / "audit/protocol_v1.sha256").read_text().split()[0]
chk("integrity.protocol_hash", sha256_file(WORK / "audit/protocol_v1.json") == proto, proto,
    sha256_file(WORK / "audit/protocol_v1.json"), "frozen protocol file unchanged since freeze")
summary["inventory"] = {"before": {k: ib[k] for k in ("files", "total_bytes", "sorted_relpath_hash_digest", "head")},
                        "after": {k: ia[k] for k in ("files", "total_bytes", "sorted_relpath_hash_digest", "head")}}
CH = pd.concat(checks, ignore_index=True)
tabs["checks"] = table("checks", CH)
summary["checks_status"] = CH.status.value_counts().to_dict()
summary["checks_nonpass"] = CH[CH.status != "PASS"].to_dict("records")

for k, v in tabs.items():
    (OUT / f"block_{k}.csv").write_text(v, encoding="utf-8")
write_json(OUT / "summary.json", summary)
write_json(OUT / "meta.json", {"run_id": rid, "selection": SEL, "scripts": script_record(__file__)})
print(rid)
