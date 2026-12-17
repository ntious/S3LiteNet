"""Command-line entry point: ``python -m s3litenet <stage>`` (or ``s3litenet <stage>`` once installed).

Stages, in order:
    prepare      download pinned raw data, clean, de-duplicate, split, transform, select 12 features
    tune         Optuna selection on UNSW-NB15 train/validation -> configs/selected/<model>.yaml
    run          train + evaluate + degrade every (dataset, model, seed)
    efficiency   parameters, MACs, state-dict size, INT8 check and batch-one latency (UNSW-NB15)
    report       statistics, tables and figures -> results/tables, results/figures
    all          everything above in order

    supplementary  post-hoc analyses (seed sensitivity, train/test overlap, mask-folding agreement)
                   -> results/supplementary; read-only over everything above and not part of `all`
"""
from __future__ import annotations

import argparse
import itertools
import logging
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from .utils import CONFIGS, DATASETS, RESULTS_DIR, SEEDS, environment, write_json

LOG = logging.getLogger("s3litenet")
TUNED = ("s3litenet", "mlp", "compact_mlp", "param_matched_mlp", "tabnet", "lightgbm", "s3litenet_plus")
RUN_MODELS = ("s3litenet", "s3litenet_no_asb", "s3litenet_no_ssa", "mlp", "compact_mlp", "param_matched_mlp",
              "tabnet", "lightgbm", "s3litenet_plus")


def _single_thread_worker() -> None:
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    import torch

    torch.set_num_threads(1)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(processName)s %(message)s")


def _tune_one(model: str, n_trials: int | None) -> tuple[str, dict, float]:
    import yaml

    from . import tuning

    best, study = tuning.tune(model, n_trials)
    out = RESULTS_DIR / "tuning"
    out.mkdir(parents=True, exist_ok=True)
    study.trials_dataframe().to_csv(out / f"{model}_trials.csv", index=False)
    (CONFIGS / "selected").mkdir(exist_ok=True)
    doc = {"model": model, "selected_on": "unsw_nb15 validation AUROC", "best_validation_auroc":
           float(study.best_value), "best_trial": int(study.best_trial.number), "hyperparameters": best}
    with open(CONFIGS / "selected" / f"{model}.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(doc, f, sort_keys=False)
    return model, best, float(study.best_value)


def _run_one(dataset: str, model: str, seed: int) -> tuple[str, str, int, float]:
    from . import experiment

    t0 = time.perf_counter()
    experiment.run(dataset, model, seed)
    return dataset, model, seed, time.perf_counter() - t0


def _pool(workers: int):
    return ProcessPoolExecutor(max_workers=workers, initializer=_single_thread_worker)


def cmd_prepare(a) -> None:
    from . import data

    for name in a.datasets:
        m = data.prepare(name)
        LOG.info("%s: %s features=%s overlap=%s", name, {k: v["rows"] for k, v in m["files"].items()},
                 m["selected_features"], m["selected_feature_overlap_diagnostic"])


def cmd_tune(a) -> None:
    with _pool(a.workers) as ex:
        for f in as_completed([ex.submit(_tune_one, m, a.trials) for m in a.models]):
            model, best, val = f.result()
            LOG.info("tuned %s: val AUROC %.4f %s", model, val, best)


def cmd_run(a) -> None:
    jobs = list(itertools.product(a.datasets, a.models, a.seeds))
    # Longest jobs first (large datasets, TabNet) so the pool drains evenly.
    jobs.sort(key=lambda j: (j[0] != "cic_ids2017", j[1] != "tabnet"))
    with _pool(a.workers) as ex:
        futures = [ex.submit(_run_one, *j) for j in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            d, m, s, sec = f.result()
            LOG.info("[%d/%d] %s %s seed%d done in %.0fs", i, len(jobs), d, m, s, sec)


def cmd_efficiency(a) -> None:
    from . import efficiency

    efficiency.latency(a.latency_dataset, n_rounds=a.rounds)


def cmd_report(a) -> None:
    from . import report

    report.build()


def cmd_supplementary(a) -> None:
    from . import supplementary

    supplementary.build(tuple(a.only) if a.only else supplementary.PARTS)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="s3litenet", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("stage", choices=("prepare", "tune", "run", "efficiency", "report", "all", "supplementary"))
    p.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    p.add_argument("--models", nargs="+", default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 2) // 2)))
    p.add_argument("--trials", type=int, default=None, help="override n_trials (smoke tests only)")
    p.add_argument("--latency-dataset", default="unsw_nb15")
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--only", nargs="+", default=None, choices=("seed_sensitivity", "overlap", "folding"),
                   help="supplementary stage only: run just these parts")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    if a.stage == "supplementary":  # records its own environment; never rewrites published results
        cmd_supplementary(a)
        return
    write_json(RESULTS_DIR / "environment.json", environment())

    stages = ("prepare", "tune", "run", "efficiency", "report") if a.stage == "all" else (a.stage,)
    for stage in stages:
        a.models = a.models if a.models and a.stage != "all" else (TUNED if stage == "tune" else RUN_MODELS)
        LOG.info("=== %s ===", stage)
        {"prepare": cmd_prepare, "tune": cmd_tune, "run": cmd_run, "efficiency": cmd_efficiency,
         "report": cmd_report}[stage](a)


if __name__ == "__main__":
    main()
