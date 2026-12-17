"""Stage 5: investigation 5, CPU operator profiling with observer-effect controls (one thread, batch one)."""
import os

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.profiler import ProfilerActivity, profile, record_function as rf  # noqa: E402

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

from common import (CORE4, INPUT_SEED, N_TIMED, N_WARMUP, SCHEDULE_SEED, SEEDS, WORK, environment, new_run_id,  # noqa: E402
                    repo_helpers, safe_csv, script_record, write_json)
from s3litenet.models import AdaptiveSparseBlock, SelfShapingActivation  # noqa: E402

H = repo_helpers()
rid = new_run_id("s5")
OUT = WORK / "profiles" / rid
OUT.mkdir(parents=True)
MODELS = [*CORE4, "s3litenet_no_ssa", "s3litenet_no_asb"]
CAPTURES, CALLS = 3, 100

X_te, _, _ = H["load_split"]("unsw_nb15", "test")
rows = np.random.default_rng(INPUT_SEED).choice(len(X_te), N_WARMUP + N_TIMED, replace=False)
xs = [torch.from_numpy(np.ascontiguousarray(X_te[i:i + 1], dtype=np.float32)) for i in rows]
warm, timed = xs[:N_WARMUP], xs[N_WARMUP:]


def annotated(net):
    if hasattr(net, "net"):  # MLP family
        layers = list(net.net)
        last = max(i for i, l in enumerate(layers) if isinstance(l, nn.Linear))
        names = ["sem::output" if i == last else "sem::affine" if isinstance(l, nn.Linear) else "sem::relu"
                 if isinstance(l, nn.ReLU) else "sem::other_dropout" for i, l in enumerate(layers)]

        def f(x):
            with rf("sem::forward"):
                for l, n in zip(layers, names):
                    with rf(n):
                        x = l(x)
                with rf("sem::other_squeeze"):
                    x = x.squeeze(-1)
                return x
        return f

    def g(x):
        with rf("sem::forward"):
            for blk in net.blocks:
                if isinstance(blk, AdaptiveSparseBlock):
                    with rf("sem::mask_form"):
                        m = torch.sigmoid(blk.alpha)
                    with rf("sem::affine"):
                        h = blk.linear(x)
                    with rf("sem::mask_apply"):
                        h = h * m
                    with rf("sem::ssa" if isinstance(blk.activation, SelfShapingActivation) else "sem::relu"):
                        x = blk.activation(h)
                else:  # No-ASB: Sequential(Linear, ReLU)
                    with rf("sem::affine"):
                        x = blk[0](x)
                    with rf("sem::relu"):
                        x = blk[1](x)
                with rf("sem::other_dropout"):
                    x = net.dropout(x)
            with rf("sem::output"):
                x = net.classifier(x)
            with rf("sem::other_squeeze"):
                x = x.squeeze(-1)
            return x
    return g


SEM = {"sem::affine": "affine", "sem::output": "affine", "sem::mask_form": "mask", "sem::mask_apply": "mask",
       "sem::ssa": "SSA", "sem::relu": "ReLU", "sem::other_dropout": "other", "sem::other_squeeze": "other"}
SEM_CATS = ["affine", "mask", "SSA", "ReLU", "other", "ambiguous", "instrumentation"]
OPS = {"linear_algebra": {"aten::linear", "aten::addmm", "aten::mm", "aten::matmul", "aten::bmm", "aten::baddbmm"},
       "sigmoid": {"aten::sigmoid"}, "multiplication": {"aten::mul"}, "addition": {"aten::add"},
       "ReLU": {"aten::relu", "aten::clamp_min"},
       "copy_layout": {"aten::t", "aten::transpose", "aten::as_strided", "aten::expand", "aten::view", "aten::reshape",
                       "aten::_reshape_alias", "aten::squeeze", "aten::unsqueeze", "aten::copy_", "aten::empty",
                       "aten::empty_strided", "aten::resize_", "aten::contiguous", "aten::detach", "aten::select",
                       "aten::slice", "aten::permute", "aten::alias", "aten::_unsafe_view", "aten::clone",
                       "aten::empty_like", "aten::fill_", "aten::zero_", "aten::zeros", "aten::numpy_T",
                       "aten::lift_fresh", "detach"}}
OP_CATS = ["linear_algebra", "sigmoid", "multiplication", "addition", "ReLU", "copy_layout", "other", "instrumentation"]


def op_cat(name):
    if name.startswith("sem::"):
        return "instrumentation"
    for c, s in OPS.items():
        if name in s:
            return c
    return "other"


def attribute(events):
    """Each event's self CPU time counted once: semantic view via nearest enclosing sem:: scope."""
    out, excluded, unclassified = [], 0, {}
    for e in events:
        # find chain of ancestors
        anc, p = [], e.cpu_parent
        while p is not None:
            anc.append(p.name)
            p = p.cpu_parent
        inside = e.name == "sem::forward" or "sem::forward" in anc
        if not inside:
            excluded += 1
            continue
        if e.name.startswith("sem::"):
            sem = "instrumentation"
        else:
            near = next((a for a in anc if a.startswith("sem::")), None)
            sem = SEM.get(near, "ambiguous")
        oc = op_cat(e.name)
        if oc == "other":
            unclassified[e.name] = unclassified.get(e.name, 0) + 1
        out.append((e.name, sem, oc, float(e.self_cpu_time_total)))
    return out, excluded, unclassified


nets, saved, ann = {}, {}, {}
val_rows = []
for m in MODELS:
    for s in SEEDS:
        net = H["load_checkpoint"]("unsw_nb15", m, s)
        nets[(m, s)], ann[(m, s)] = net, annotated(net)
        with np.load(H["run_dir"]("unsw_nb15", m, s) / "predictions.npz", allow_pickle=False) as z:
            p_saved = z["p_test"][rows]
        with torch.inference_mode():
            a = torch.cat([net(x) for x in xs])
            b = torch.cat([ann[(m, s)](x) for x in xs])
        val_rows.append({"model": m, "seed": s, "annotated_bitwise_equal": bool(torch.equal(a, b)),
                         "max_abs_prob_diff_vs_saved": float(np.max(np.abs(torch.sigmoid(a).double().numpy() - p_saved)))})
VAL = pd.DataFrame(val_rows)
safe_csv(VAL, OUT / "instrumentation_validation.csv")
assert VAL.annotated_bitwise_equal.all(), "annotated copy changes outputs"

act = [ProfilerActivity.CPU]
with torch.inference_mode():
    for k in nets:  # warm-ups: native and annotated callables
        for x in warm:
            nets[k](x)
            ann[k](x)
    with profile(activities=act, record_shapes=False, with_stack=False, profile_memory=False):  # profiler warm-up
        for k in list(nets)[:6]:
            for x in warm:
                ann[k](x)

rng = np.random.default_rng(SCHEDULE_SEED)
blocks = [(s, c) for s in SEEDS for c in range(CAPTURES)]
order = rng.permutation(len(blocks))
prof_rows, obs_rows, ev_rows, meta_rows = [], [], [], []
for bi in order:
    s, c = blocks[bi]
    sl = timed[c * CALLS:(c + 1) * CALLS]
    for mi in rng.permutation(len(MODELS)):
        m = MODELS[mi]
        net, f = nets[(m, s)], ann[(m, s)]
        walls = {}
        for cond in [("native", "annotated", "profiled")[i] for i in rng.permutation(3)]:
            outs = []
            with torch.inference_mode():
                if cond == "profiled":
                    with profile(activities=act, record_shapes=False, with_stack=False, profile_memory=False) as prof:
                        t0 = time.perf_counter_ns()
                        for x in sl:
                            outs.append(f(x))
                        t1 = time.perf_counter_ns()
                else:
                    fn = net if cond == "native" else f
                    t0 = time.perf_counter_ns()
                    for x in sl:
                        outs.append(fn(x))
                    t1 = time.perf_counter_ns()
            walls[cond] = (t1 - t0) / 1e3
        obs_rows.append({"model": m, "seed": s, "capture": c + 1, "forward_calls": CALLS,
                         "native_wall_us": walls["native"], "annotated_wall_us": walls["annotated"],
                         "profiled_wall_us": walls["profiled"]})
        ev, excl, uncl = attribute(prof.events())
        n_fwd = sum(1 for e in ev if e[0] == "sem::forward")
        meta_rows.append({"model": m, "seed": s, "capture": c + 1, "events_in_forward": len(ev),
                          "excluded_events_outside_forward": excl, "forward_scopes": n_fwd,
                          "unclassified_op_names": "|".join(sorted(uncl)),
                          "min_self_us": min(e[3] for e in ev)})
        for name, sem, oc, t in ev:
            ev_rows.append({"model": m, "seed": s, "capture": c + 1, "name": name, "semantic": sem, "operator": oc,
                            "self_us": t})
        evdf = pd.DataFrame(ev, columns=["name", "sem", "op", "t"])
        for view, col, cats in (("semantic", "sem", SEM_CATS), ("operator", "op", OP_CATS)):
            tot = evdf.groupby(col).t.sum()
            cnt = evdf.groupby(col).t.size()
            denom = float(tot.sum()) / CALLS
            for cat in cats:
                u = float(tot.get(cat, 0.0)) / CALLS
                prof_rows.append({"model": m, "seed": s, "capture": c + 1, "view": view, "category": cat,
                                  "forward_calls": CALLS, "event_count": int(cnt.get(cat, 0)),
                                  "self_cpu_us": float(tot.get(cat, 0.0)), "self_us_per_call": u,
                                  "share_pct": 100 * u / denom})
    print("profile block", s, c + 1, flush=True)

safe_csv(pd.DataFrame(prof_rows), OUT / "profile.csv")
safe_csv(pd.DataFrame(obs_rows), OUT / "observer.csv")
safe_csv(pd.DataFrame(meta_rows), OUT / "capture_meta.csv")
pd.DataFrame(ev_rows).to_csv(OUT / "events_local_only.csv.gz", index=False, compression="gzip")
write_json(OUT / "meta.json", {"run_id": rid, "scripts": script_record(__file__), "environment": environment(),
                               "torch_threads": torch.get_num_threads(), "interop": torch.get_num_interop_threads(),
                               "block_order": [list(map(int, blocks[i])) for i in order]})
print(rid)
