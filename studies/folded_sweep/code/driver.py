"""Folded-sweep driver: frozen plan, then one fresh worker per thread setting, run serially.

Usage: driver.py            (writes runs/<run_id>/)

Arms: original S3LiteNet, mask-folded S3LiteNet (derived from the same checkpoint) and the compact MLP, on the five
UNSW-NB15 checkpoints. Batch sizes 1, 8, 16, 32, 64, 128; intra-op threads 1, 2, 4, 8; one inter-op thread.
Thread order, batch order within a worker and block order are drawn from the schedule seed; arm order is randomised
within every (seed, round) block. Inputs are the same as the earlier sweep (input seed 20261215).
"""
import ctypes
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parents[1]
CFG = json.loads((WORK / "protocol.json").read_text(encoding="utf-8"))
rid = "folded_sweep_" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
OUT = WORK / "runs" / rid
OUT.mkdir(parents=True)


def blocks_for(rng, models):
    seq = [s for s in CFG["seeds"] for _ in range(CFG["n_rounds"])]
    rng.shuffle(seq)
    nxt, out = {}, []
    for b, s in enumerate(seq):
        r = nxt.get(s, 0)
        nxt[s] = r + 1
        out.append({"block": b, "seed": int(s), "round": r,
                    "order": [{"model": models[i]} for i in rng.permutation(len(models))]})
    return out


rng = np.random.default_rng(CFG["schedule_seed"])
models = list(CFG["arms"])
workers, worker_order, ci = {}, [], 0
for t in [int(t) for t in rng.permutation(CFG["threads"])]:
    conds = []
    for B in rng.permutation(CFG["batch_sizes"]):
        conds.append({"index": ci, "batch": int(B), "blocks": blocks_for(rng, models)})
        ci += 1
    workers[f"t{t}"] = {"threads": t, "conditions": conds}
    worker_order.append(f"t{t}")
plan = {"run_id": rid, **{k: CFG[k] for k in ("schedule_seed", "input_seed", "n_warmup", "n_timed", "tolerances")},
        "worker_order": worker_order, "workers": workers}
(OUT / "plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")


def system_times():
    if os.name != "nt":
        return None
    from ctypes import wintypes

    class FT(ctypes.Structure):
        _fields_ = [("lo", wintypes.DWORD), ("hi", wintypes.DWORD)]
    i, k, u = FT(), FT(), FT()
    ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(i), ctypes.byref(k), ctypes.byref(u))
    return [(x.hi << 32) | x.lo for x in (i, k, u)]


log = []
for order, key in enumerate(worker_order):
    s0, t0 = system_times(), time.time()
    res = subprocess.run([sys.executable, "-B", str(WORK / "code" / "worker.py"), str(OUT / "plan.json"), key, str(OUT)],
                         capture_output=True, text=True)
    s1 = system_times()
    util = None
    if s0 and s1:
        (i0, k0, u0), (i1, k1, u1) = s0, s1
        util = ((k1 - k0) + (u1 - u0) - (i1 - i0)) / max((k1 - k0) + (u1 - u0), 1)
    log.append({"order": order, "worker": key, "returncode": res.returncode, "wall_s": time.time() - t0,
                "system_cpu_utilization": util, "stderr_tail": res.stderr[-2000:]})
    print(key, res.returncode, f"{time.time() - t0:.1f}s", flush=True)
    if res.returncode != 0:
        print(res.stderr[-3000:])
        sys.exit(1)
(OUT / "session_log.json").write_text(json.dumps({"run_id": rid, "log": log}, indent=1), encoding="utf-8")
print(rid)
