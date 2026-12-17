"""Memory driver (investigation 7): 75 fresh worker processes, one at a time, randomized order.

External sampler: this (parent) process polls the worker's PROCESS_MEMORY_COUNTERS_EX through psapi
(WorkingSetSize, PrivateUsage) at a 5 ms target; all phase boundaries are marked with the parent's
time.perf_counter.
"""
import ctypes
import mmap
import subprocess
import sys
import threading
import time
from ctypes import wintypes

import numpy as np
import pandas as pd

from common import CORE4, SCHEDULE_SEED, SEEDS, WORK, new_run_id, safe_csv, script_record, write_json

rid = new_run_id("memory")
OUT = WORK / "memory" / rid
OUT.mkdir(parents=True)
PAGE = mmap.PAGESIZE


class PMCEX(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t), ("PrivateUsage", ctypes.c_size_t)]


k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.OpenProcess.restype = wintypes.HANDLE
k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMCEX), wintypes.DWORD]
k32.CloseHandle.argtypes = [wintypes.HANDLE]
PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_VM_READ = 0x1000, 0x0010


class Sampler(threading.Thread):
    def __init__(self, pid):
        super().__init__(daemon=True)
        self.h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, pid)
        self.t, self.ws, self.pv = [], [], []
        self.stop_flag = False

    def run(self):
        c = PMCEX()
        c.cb = ctypes.sizeof(PMCEX)
        while not self.stop_flag:
            if k32.K32GetProcessMemoryInfo(self.h, ctypes.byref(c), c.cb):
                self.t.append(time.perf_counter())
                self.ws.append(c.WorkingSetSize)
                self.pv.append(c.PrivateUsage)
            time.sleep(0.005)
        k32.CloseHandle(self.h)


procs = [(m, s, r) for m in CORE4 for s in SEEDS for r in range(1, 4)] + \
        [("blank", s, r) for s in SEEDS for r in range(1, 4)]
order = np.random.default_rng(SCHEDULE_SEED).permutation(len(procs))
plan = [{"position": i, "model": procs[j][0], "seed": procs[j][1], "replicate": procs[j][2]} for i, j in enumerate(order)]
write_json(OUT / "plan.json", {"run_id": rid, "page_bytes": PAGE, "order": plan})

rows, priv_rows = [], []
for item in plan:
    m, s, r = item["model"], item["seed"], item["replicate"]
    p = subprocess.Popen([sys.executable, "-B", str(WORK / "code/memory_worker.py"), m, str(s)],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    smp = Sampler(p.pid)
    smp.start()
    marks = {}

    def expect(prefix):
        line = p.stdout.readline().strip()
        if not line.startswith(prefix):
            raise RuntimeError(f"{m}/{s}/{r}: expected {prefix}, got {line!r}; stderr: {p.stderr.read()[-2000:]}")
        return line

    def send(cmd):
        p.stdin.write(cmd + "\n")
        p.stdin.flush()

    expect("READY")
    marks["baseline"] = (time.perf_counter(),)
    time.sleep(2.0)
    marks["baseline"] += (time.perf_counter(),)
    t0 = time.perf_counter(); send("LOAD"); expect("LOADED"); marks["load"] = (t0, time.perf_counter())
    time.sleep(2.0)
    marks["loaded_idle"] = (marks["load"][1], time.perf_counter())
    t0 = time.perf_counter(); send("WARM"); expect("WARMED"); marks["warmup"] = (t0, time.perf_counter())
    time.sleep(2.0)
    marks["warm_idle"] = (marks["warmup"][1], time.perf_counter())
    t0 = time.perf_counter(); send("RUN"); ran = expect("RAN"); marks["active"] = (t0, time.perf_counter())
    send("EXIT"); expect("BYE")
    p.wait(timeout=60)
    smp.stop_flag = True
    smp.join()
    t, ws, pv = map(np.asarray, (smp.t, smp.ws, smp.pv))
    np.savez_compressed(OUT / f"samples_{item['position']:02d}_{m}_{s}_{r}.npz", t=t, ws=ws, pv=pv,
                        marks=np.array([[*v] for v in marks.values()]), mark_names=np.array(list(marks)))

    def sel(ph):
        a, b = marks[ph]
        return (t >= a) & (t <= b)

    def sel_peak(ph):
        # samples inside the phase plus the first sample after it ends (phases can be shorter than one poll)
        a, b = marks[ph]
        m_ = (t >= a) & (t <= b)
        after = np.flatnonzero(t > b)
        if len(after):
            m_[after[0]] = True
        return m_

    dt = np.diff(t) * 1e3
    med = {ph: int(np.median(ws[sel(ph)])) for ph in ("baseline", "loaded_idle", "warm_idle")}
    pk = {ph: int(ws[sel_peak(ph)].max()) for ph in ("load", "warmup", "active")}
    rows.append({"model": m, "seed": s, "replicate": r, "page_bytes": PAGE, "samples_active": int(sel("active").sum()),
                 "median_poll_ms": float(np.median(dt)), "max_poll_ms": float(dt.max()),
                 "baseline_bytes": med["baseline"], "loaded_bytes": med["loaded_idle"],
                 "warm_idle_bytes": med["warm_idle"], "load_peak_bytes": pk["load"], "warmup_peak_bytes": pk["warmup"],
                 "active_peak_bytes": pk["active"], "delta_load_bytes": med["loaded_idle"] - med["baseline"],
                 "delta_forward_bytes": pk["active"] - med["warm_idle"], "delta_total_bytes": pk["active"] - med["baseline"],
                 "position": item["position"], "active_calls": int(ran.split()[1]), "active_s": float(ran.split()[2]),
                 "samples_baseline": int(sel("baseline").sum()), "samples_loaded_idle": int(sel("loaded_idle").sum()),
                 "samples_warm_idle": int(sel("warm_idle").sum()), "samples_load": int(sel("load").sum()),
                 "samples_warmup": int(sel("warmup").sum()), "load_phase_ms": 1e3 * (marks["load"][1] - marks["load"][0]),
                 "warmup_phase_ms": 1e3 * (marks["warmup"][1] - marks["warmup"][0])})
    pm = {ph: int(np.median(pv[sel(ph)])) for ph in ("baseline", "loaded_idle", "warm_idle")}
    pp = int(pv[sel_peak("active")].max())
    priv_rows.append({"model": m, "seed": s, "replicate": r, "baseline_private_bytes": pm["baseline"],
                      "loaded_private_bytes": pm["loaded_idle"], "warm_idle_private_bytes": pm["warm_idle"],
                      "active_peak_private_bytes": pp, "delta_load_private_bytes": pm["loaded_idle"] - pm["baseline"],
                      "delta_forward_private_bytes": pp - pm["warm_idle"], "delta_total_private_bytes": pp - pm["baseline"]})
    print(item["position"], m, s, r, rows[-1]["delta_load_bytes"], rows[-1]["delta_forward_bytes"], flush=True)

safe_csv(pd.DataFrame(rows), OUT / "memory.csv")
safe_csv(pd.DataFrame(priv_rows), OUT / "memory_private.csv")
write_json(OUT / "meta.json", {"run_id": rid, "scripts": script_record(__file__, WORK / "code/memory_worker.py"),
                               "page_bytes": PAGE})
print(rid)
