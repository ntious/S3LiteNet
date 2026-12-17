"""Stage 3: investigation 3, exact-vector overlap, label ambiguity and population scoring.

Keys are 48-byte contiguous float32 rows (signed zeros preserved); they never leave this process.
Usage: s3_overlap.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from common import (ALL9, DATASETS, METRICS, PRIMARY6, REPO, SEEDS, WORK, new_run_id, read_json, repo_helpers,
                    safe_csv, script_record, write_json)

H = repo_helpers()
rid = new_run_id("s3")
OUT = WORK / "tables" / rid
OUT.mkdir(parents=True)
checks = []


def chk(cid, ok, expected, observed, expl, status=None):
    checks.append({"check_id": cid, "status": status or ("PASS" if ok else "FLAG"), "expected": str(expected),
                   "observed": str(observed), "explanation": expl})


def keys(X):
    X = np.ascontiguousarray(X, dtype=np.float32)
    assert X.shape[1] == 12 and X.dtype.itemsize * 12 == 48
    return X.view(np.dtype((np.void, 48))).ravel()


def split_stats(k, y):
    u, inv, cnt = np.unique(k, return_inverse=True, return_counts=True)
    n1 = np.bincount(inv, weights=y, minlength=len(u)).astype(np.int64)
    n0 = cnt - n1
    amb = (n0 > 0) & (n1 > 0)
    return {"rows": len(k), "positives": int(y.sum()), "unique_keys": len(u), "excess_rows": len(k) - len(u),
            "repeated_rows": int(cnt[cnt >= 2].sum()), "max_frequency": int(cnt.max()),
            "ambiguous_keys": int(amb.sum()), "ambiguous_rows": int(cnt[amb].sum()),
            "minority_rows": int(np.minimum(n0, n1).sum())}


def score(y, p, thr):
    n = len(y)
    pos = int(y.sum()) if n else 0
    out = {"rows": n, "positives": pos, "prevalence": pos / n if n else np.nan}
    if n == 0:
        return {**out, "auroc": np.nan, "auprc": np.nan, "f1": np.nan, "brier": np.nan, "sparse": 1,
                "note": "empty"}
    two = 0 < pos < n
    out["auroc"] = float(roc_auc_score(y, p)) if two else np.nan
    out["auprc"] = float(average_precision_score(y, p)) if two else np.nan
    out["f1"] = float(f1_score(y, (p >= thr).astype(int), zero_division=0))
    out["brier"] = float(np.mean((p - y) ** 2))
    out["sparse"] = int(pos < 20 or (n - pos) < 20)
    out["note"] = "" if two else "single_class"
    return out


vec_rows, ov_rows, sub_rows, aux = [], [], [], []
for d in DATASETS:
    X = {p: H["load_split"](d, p) for p in ("train", "val", "test")}
    K = {p: keys(X[p][0]) for p in X}
    Y = {p: X[p][1].astype(np.int64) for p in X}
    for p in ("train", "val", "test"):
        vec_rows.append({"dataset": d, "split": p, **split_stats(K[p], Y[p])})
        aux.append({"dataset": d, "split": p, "negative_zero_entries": int(np.signbit(X[p][0][X[p][0] == 0]).sum())})
    # training frequency per test row via a joint unique over train + test keys
    joint = np.concatenate([K["train"], K["test"]])
    _, inv = np.unique(joint, return_inverse=True)
    ntr = len(K["train"])
    itr, ite = inv[:ntr], inv[ntr:]
    nk = inv.max() + 1
    n1 = np.bincount(itr, weights=Y["train"], minlength=nk).astype(np.int64)
    n0 = np.bincount(itr, minlength=nk) - n1
    f = (n0 + n1)[ite]
    f0, f1_ = n0[ite], n1[ite]
    ov = f > 0
    # pandas hash cross-check, row by row
    h = lambda A: pd.util.hash_pandas_object(pd.DataFrame(A), index=False).to_numpy()  # noqa: E731
    ov_hash = np.isin(h(X["test"][0]), h(X["train"][0]))
    dis = int((ov_hash != ov).sum())
    repo_mask = H["novel_test_mask"](d)
    dis_repo = int((repo_mask != ~ov).sum())
    yt = Y["test"]
    amb_tr = ov & (f0 > 0) & (f1_ > 0)
    opp = ov & (np.where(yt == 1, f1_, f0) == 0)
    ov_rows.append({"dataset": d, "test_rows": len(yt), "overlap_rows": int(ov.sum()), "unseen_rows": int((~ov).sum()),
                    "overlap_positives": int(yt[ov].sum()), "unseen_positives": int(yt[~ov].sum()),
                    "train_ambiguous_test_rows": int(amb_tr.sum()), "opposite_only_test_rows": int(opp.sum()),
                    "hash_byte_disagreements": dis})
    chk(f"overlap_hash_vs_bytes_{d}", dis == 0, 0, dis, "row-wise membership: 48-byte keys vs hash_pandas_object")
    chk(f"overlap_vs_repo_novel_mask_{d}", dis_repo == 0, 0, dis_repo, "unseen mask vs repository report.novel_test_mask")
    man = read_json(REPO / "data/processed" / d / "manifest.json")["selected_feature_overlap_diagnostic"]
    chk(f"overlap_vs_manifest_{d}", abs(ov.mean() - man["test_rows_with_feature_vector_in_train"]) < 1e-12,
        f"{man['test_rows_with_feature_vector_in_train']:.12f}", f"{ov.mean():.12f}", "overlap share vs manifest")
    # populations
    pops = {"full": np.ones(len(yt), bool), "overlap": ov, "unseen": ~ov, "freq0": f == 0, "freq1": f == 1,
            "freq2_5": (f >= 2) & (f <= 5), "freq6_20": (f >= 6) & (f <= 20), "freq21plus": f >= 21}
    assert sum(pops[k].sum() for k in ("freq0", "freq1", "freq2_5", "freq6_20", "freq21plus")) == len(yt)
    for m in ALL9:
        for s in SEEDS:
            rd = H["run_dir"](d, m, s)
            thr = read_json(rd / "metrics.json")["threshold"]
            with np.load(rd / "predictions.npz", allow_pickle=False) as z:
                pt, ys = z["p_test"], z["y_test"].astype(np.int64)
            assert np.array_equal(ys, yt)
            for pop, mask in pops.items():
                sub_rows.append({"dataset": d, "model": m, "seed": s, "population": pop,
                                 **score(yt[mask], pt[mask], thr)})
    print("overlap done", d, flush=True)

V, O, S = pd.DataFrame(vec_rows), pd.DataFrame(ov_rows), pd.DataFrame(sub_rows)
safe_csv(V, OUT / "vectors.csv")
safe_csv(O, OUT / "overlap.csv")
safe_csv(S, OUT / "subsets_full.csv")
safe_csv(pd.DataFrame(aux), OUT / "signed_zero_counts.csv")

# reconciliation
chk("subsets_rows", len(S) == 1440, 1440, len(S), "180 runs x 8 populations")
cols = ["rows", "positives", "auroc", "auprc", "f1", "brier"]
u = S[S.population == "unseen"].set_index(["dataset", "model", "seed"])[cols]
z = S[S.population == "freq0"].set_index(["dataset", "model", "seed"])[cols]
chk("unseen_equals_freq0", u.fillna(-9).equals(z.fillna(-9)), "identical", "identical" if u.fillna(-9).equals(z.fillna(-9))
    else "DIFFER", "unseen population reconciles with training-frequency bin 0")
nov = pd.read_csv(REPO / "results/tables/novel_test_subset_per_run.csv").set_index(["dataset", "model", "seed"])
j = u.join(nov, rsuffix="_hist", how="inner")
chk("novel_rows_matched", len(j) == len(nov) == 180, 180, f"{len(j)} matched of {len(nov)}", "historical unseen rows matched")
chk("novel_counts", bool((j.rows == j.n_novel).all()), "equal", int((j.rows != j.n_novel).sum()), "unseen row counts vs historical")
for k in METRICS:
    v = float(np.nanmax(np.abs(j[k] - j[k + "_hist"])))
    chk(f"novel_{k}_vs_historical", v <= 1e-8, "<= 1e-8", f"{v:.3e}", f"unseen-subset {k} vs novel_test_subset_per_run.csv")
w = S.pivot_table(index=["dataset", "model", "seed"], columns="population", values=["rows", "brier"])
rec = (w["rows"]["overlap"] * w["brier"]["overlap"].fillna(0) + w["rows"]["unseen"] * w["brier"]["unseen"].fillna(0)) \
    / w["rows"]["full"]
v = float(np.abs(rec - w["brier"]["full"]).max())
chk("brier_row_weighted_reconstruction", v < 1e-12, "< 1e-12", f"{v:.3e}", "full Brier = row-weighted overlap + unseen Brier")
rows_ok = bool(((w["rows"]["overlap"] + w["rows"]["unseen"]) == w["rows"]["full"]).all())
chk("population_partition_rows", rows_ok, "overlap + unseen = full", rows_ok, "partition reconciles for every run")
hist_pct = {"unsw_nb15": 5.08, "nsl_kdd": 24.09, "cic_ids2017": 28.39, "ton_iot": 88.90}
for r in O.itertuples():
    pct = 100 * r.overlap_rows / r.test_rows
    chk(f"historical_overlap_pct_{r.dataset}", round(pct, 2) == hist_pct[r.dataset], hist_pct[r.dataset], f"{pct:.6f}",
        "overlap percentage (2 dp)")
t = O.set_index("dataset").loc["ton_iot"]
chk("historical_ton_unseen", (t.unseen_rows, t.test_rows, t.unseen_positives) == (2081, 18747, 1799),
    "2081/18747, 1799 positives", f"{t.unseen_rows}/{t.test_rows}, {t.unseen_positives} positives", "TON-IoT unseen rows")
tf = S[(S.dataset == "ton_iot") & (S.population == "full") & (S.model == "s3litenet")].positives.iloc[0]
chk("historical_ton_full_positives", tf == 13963, 13963, tf, "TON-IoT full-test positives")
tu = S[(S.dataset == "ton_iot") & (S.population == "unseen") & (S.model == "s3litenet")].auroc.mean()
chk("historical_ton_unseen_auroc", round(tu, 4) == 0.8632, 0.8632, f"{tu:.10f}", "S3LiteNet TON-IoT unseen AUROC (4 dp)")

# descriptive population ranks (six primary models, five-seed means)
pr = []
for d in DATASETS:
    for pop in ("full", "overlap", "unseen"):
        g = S[(S.dataset == d) & (S.population == pop) & S.model.isin(PRIMARY6)].groupby("model")[list(METRICS)].mean()
        for k in METRICS:
            v = g[k] if k == "brier" else -g[k]
            r = v.rank(method="average")
            for m in g.index:
                pr.append({"dataset": d, "population": pop, "metric": k, "model": m, "mean_value": g.loc[m, k],
                           "rank": r[m]})
safe_csv(pd.DataFrame(pr), OUT / "population_ranks.csv")
pd.DataFrame(checks).to_csv(OUT / "checks.csv", index=False)
write_json(OUT / "meta.json", {"run_id": rid, "scripts": script_record(__file__)})
print(rid)
print(pd.DataFrame(checks)[lambda x: x.status != "PASS"].to_string())
