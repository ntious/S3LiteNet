"""Memory worker (investigation 7): command-driven phases over stdin/stdout. model='blank' loads no network.

Usage: memory_worker.py <model> <seed>
"""
import os
import sys

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
import gc  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
from common import INPUT_SEED, N_TIMED, N_WARMUP, repo_helpers  # noqa: E402

H = repo_helpers()
model, seed = sys.argv[1], int(sys.argv[2])
X_te, _, _ = H["load_split"]("unsw_nb15", "test")
rows = np.random.default_rng(INPUT_SEED).choice(len(X_te), N_WARMUP + N_TIMED, replace=False)
xs = [torch.from_numpy(np.ascontiguousarray(X_te[i:i + 1], dtype=np.float32)) for i in rows]
del X_te
gc.collect()
dummy = torch.zeros(1)
net = None


def step(x):
    return net(x) if net is not None else dummy


def say(msg):
    sys.stdout.write(msg + "\n")
    sys.stdout.flush()


say("READY")
for line in sys.stdin:
    cmd = line.strip()
    if cmd == "LOAD":
        if model != "blank":
            net = H["load_checkpoint"]("unsw_nb15", model, seed)
        gc.collect()
        say("LOADED")
    elif cmd == "WARM":
        with torch.inference_mode():
            for x in xs[:N_WARMUP]:
                last = step(x)
        say("WARMED")
    elif cmd == "RUN":
        n, i = 0, 0
        t0 = time.perf_counter()
        with torch.inference_mode():
            while time.perf_counter() - t0 < 5.0:
                last = step(xs[N_WARMUP + i])
                i = (i + 1) % N_TIMED
                n += 1
        say(f"RAN {n} {time.perf_counter() - t0:.6f}")
    elif cmd == "EXIT":
        say("BYE")
        break
