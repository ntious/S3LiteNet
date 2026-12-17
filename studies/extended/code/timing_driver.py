"""Timing driver: builds reproducible schedules and runs workers serially (investigations 4 and 6).

Usage: timing_driver.py ablation | sweep
"""
import ctypes
import json
import subprocess
import sys
import time
from ctypes import wintypes

import numpy as np

from common import CORE4, N_ROUNDS, SCHEDULE_SEED, SEEDS, WORK, new_run_id, script_record, write_json

session = sys.argv[1]
rid = new_run_id(f"timing_{session}")
OUT = WORK / "timings" / rid
OUT.mkdir(parents=True)


def blocks_for(rng, models):
    seq = [s for s in SEEDS for _ in range(N_ROUNDS)]
    rng.shuffle(seq)
    nxt, out = {}, []
    for b, s in enumerate(seq):
        r = nxt.get(s, 0)
        nxt[s] = r + 1
        out.append({"block": b, "seed": int(s), "round": r,
                    "order": [{"model": models[i]} for i in rng.permutation(len(models))]})
    return out


rng = np.random.default_rng(SCHEDULE_SEED)
if session == "ablation":
    models = [*CORE4, "s3litenet_no_ssa", "s3litenet_no_asb"]
    workers = {"ablation_t1": {"session": "ablation", "threads": 1,
                               "conditions": [{"index": 0, "batch": 1, "blocks": blocks_for(rng, models)}]}}
    worker_order = ["ablation_t1"]
else:
    models = list(CORE4)
    threads = [int(t) for t in rng.permutation([1, 2, 4, 8])]
    workers, worker_order, ci = {}, [], 0
    for t in threads:
        conds = []
        for B in rng.permutation([1, 8, 16, 32, 64, 128]):
            conds.append({"index": ci, "batch": int(B), "blocks": blocks_for(rng, models)})
            ci += 1
        key = f"sweep_t{t}"
        workers[key] = {"session": "sweep", "threads": t, "conditions": conds}
        worker_order.append(key)
plan = {"run_id": rid, "session": session, "schedule_seed": SCHEDULE_SEED, "worker_order": worker_order,
        "workers": workers}
write_json(OUT / "plan.json", plan)


class FILETIME(ctypes.Structure):
    _fields_ = [("lo", wintypes.DWORD), ("hi", wintypes.DWORD)]


def system_times():
    i, k, u = FILETIME(), FILETIME(), FILETIME()
    ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(i), ctypes.byref(k), ctypes.byref(u))
    f = lambda x: (x.hi << 32) | x.lo  # noqa: E731
    return f(i), f(k), f(u)


def ac_power():
    class SPS(ctypes.Structure):
        _fields_ = [("ACLineStatus", ctypes.c_byte), ("BatteryFlag", ctypes.c_byte), ("BatteryLifePercent", ctypes.c_byte),
                    ("SystemStatusFlag", ctypes.c_byte), ("BatteryLifeTime", wintypes.DWORD),
                    ("BatteryFullLifeTime", wintypes.DWORD)]
    s = SPS()
    ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s))
    return {"ac_line": int(s.ACLineStatus), "battery_pct": int(s.BatteryLifePercent),
            "energy_saver": int(s.SystemStatusFlag)}


log = []
for order, key in enumerate(worker_order):
    i0, k0, u0 = system_times()
    t0 = time.time()
    p0 = ac_power()
    res = subprocess.run([sys.executable, "-B", str(WORK / "code" / "timing_worker.py"), str(OUT / "plan.json"), key,
                          str(OUT)], capture_output=True, text=True)
    i1, k1, u1 = system_times()
    busy = ((k1 - k0) + (u1 - u0) - (i1 - i0)) / max((k1 - k0) + (u1 - u0), 1)
    log.append({"order": order, "worker": key, "returncode": res.returncode, "wall_s": time.time() - t0,
                "system_cpu_utilization": busy, "power_start": p0, "power_end": ac_power(),
                "stdout_tail": res.stdout[-500:], "stderr_tail": res.stderr[-2000:]})
    print(key, res.returncode, f"{time.time() - t0:.1f}s util={busy:.3f}", flush=True)
    if res.returncode != 0:
        print(res.stderr[-3000:])
write_json(OUT / "session_log.json", {"run_id": rid, "log": log,
                                      "scripts": script_record(__file__, WORK / "code/timing_worker.py")})
print(rid)
