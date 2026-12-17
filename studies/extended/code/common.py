"""Shared helpers for the S3LiteNet extended evaluation (local workspace only).

Nothing here writes into the repository. Repository helpers are imported read-only.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
REPO = Path(os.environ["S3L_REPO"]).resolve()

DATASETS = ("unsw_nb15", "nsl_kdd", "cic_ids2017", "ton_iot")
SEEDS = (13, 21, 42, 87, 101)
PRIMARY6 = ("s3litenet", "compact_mlp", "param_matched_mlp", "mlp", "tabnet", "lightgbm")
PRIMARY_NEURAL5 = ("s3litenet", "compact_mlp", "param_matched_mlp", "mlp", "tabnet")
CORE4 = ("s3litenet", "compact_mlp", "param_matched_mlp", "mlp")
ABLATIONS = ("s3litenet_no_asb", "s3litenet_no_ssa")
FOLLOW_ON = ("s3litenet_plus",)
ALL9 = PRIMARY6 + ABLATIONS + FOLLOW_ON
FAMILIES = {"baseline": ("compact_mlp", "param_matched_mlp", "mlp", "tabnet", "lightgbm"),
            "ablation": ABLATIONS, "follow_on": FOLLOW_ON}
METRICS = ("auroc", "auprc", "f1", "brier")
INPUT_SEED = 20261215
SCHEDULE_SEED = 20261216
N_WARMUP, N_TIMED, N_ROUNDS = 100, 1000, 10


def new_run_id(stage: str) -> str:
    return f"{stage}_{_dt.datetime.now(_dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"


def sha256_file(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def write_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def safe_csv(df, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    df.to_csv(path, index=False, float_format="%.17g")


def script_record(*files) -> dict:
    """Hashes of this stage's scripts plus common.py, recorded at execution time."""
    fs = [Path(__file__), *map(Path, files)]
    return {f.name: sha256_file(f) for f in fs}


def environment() -> dict:
    import numpy, pandas, scipy, sklearn, torch, lightgbm, pyarrow
    return {"python": sys.version.split()[0], "implementation": platform.python_implementation(),
            "os": f"{platform.system()} {platform.release()} build {platform.version()}",
            "machine": platform.machine(), "cpu_count_logical": os.cpu_count(),
            "torch": torch.__version__, "numpy": numpy.__version__, "pandas": pandas.__version__,
            "scipy": scipy.__version__, "scikit_learn": sklearn.__version__, "lightgbm": lightgbm.__version__,
            "pyarrow": pyarrow.__version__, "torch_parallel_backend": _backend(torch),
            "dont_write_bytecode": bool(sys.dont_write_bytecode),
            "env_threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                         "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}}


def _backend(torch) -> str:
    info = torch.__config__.parallel_info()
    for line in info.splitlines():
        if "parallel backend" in line:
            return line.split(":", 1)[1].strip()
    return "unknown"


def cpu_model() -> str:
    try:
        import winreg
        k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
    except OSError:
        return platform.processor()


def process_affinity_mask() -> int | None:
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.GetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t),
                                           ctypes.POINTER(ctypes.c_size_t)]
    proc, sysmask = ctypes.c_size_t(), ctypes.c_size_t()
    ok = k32.GetProcessAffinityMask(k32.GetCurrentProcess(), ctypes.byref(proc), ctypes.byref(sysmask))
    return int(proc.value) if ok else None


def repo_helpers():
    """Import pure repository helpers (read-only use)."""
    from s3litenet import data, efficiency, evaluation, experiment, report, stats, training  # noqa: F401
    return {"load_split": data.load_split, "run_dir": experiment.run_dir,
            "load_checkpoint": efficiency.load_checkpoint, "_time": efficiency._time,
            "predict_proba": training.predict_proba, "metrics": evaluation.metrics,
            "select_threshold": evaluation.select_threshold, "THRESHOLD_GRID": evaluation.THRESHOLD_GRID,
            "paired": stats.paired, "holm": stats.holm, "novel_test_mask": report.novel_test_mask,
            "dense_linear_macs": efficiency.dense_linear_macs, "state_dict_bytes": efficiency.state_dict_bytes}
