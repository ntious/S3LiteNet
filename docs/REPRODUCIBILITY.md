# Reproducibility

## Environment

- Python 3.12, CPU-only PyTorch. GPU kernels are not used, which keeps training deterministic.
- `requirements-lock.txt` pins the exact versions that produced `results/`. `pyproject.toml` gives the
  compatible ranges.
- `results/environment.json` records the versions used at run time. The latency benchmark additionally
  records the CPU model, OS, thread settings and the executing logical CPU of every timed call.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e . --no-deps
pytest                                                  # unit tests; data tests skip until `prepare`
```

**Pinned versions and known advisories.** The lock file is deliberately frozen at the versions that
produced the published results, and some of those versions (notably `torch==2.6.0`, `pyarrow==19.0.1`
and `pytest==8.3.5`) have since received security advisories. The affected code paths concern
untrusted inputs, such as checkpoint files or Arrow/Parquet files from unknown sources. The pipeline
reads only the repository's own checkpoints (with `torch.load(..., weights_only=True)`) and Parquet
files that it writes itself from the pinned public datasets. Use the lock file to reproduce the
paper, ideally in an isolated environment. For any other use, or when handling files you did not
produce, install current versions within the ranges in `pyproject.toml`
(`pip install -e ".[dev]"`); results should agree closely, but latency in particular is
version-dependent. See `SECURITY.md`.

## Full pipeline

```bash
s3litenet prepare      # download pinned data; clean, de-duplicate, split, transform, SHAP top-12
s3litenet tune         # 40 Optuna trials per family on UNSW-NB15 -> configs/selected/*.yaml
s3litenet run          # (4 datasets x 9 models x 5 seeds) train, threshold, test, degradation
s3litenet efficiency   # parameters, MACs, sizes, INT8, batch-one latency on UNSW-NB15 checkpoints
s3litenet report       # statistics, tables (results/tables), figures (results/figures)
# or: s3litenet all

s3litenet supplementary   # post-hoc analyses -> results/supplementary (not part of `all`; needs the stages above)
```

The post-hoc timing, profiling and memory studies have their own scripts and launchers under `studies/`; see
`studies/README.md`. A new timing session gives new absolute latencies, so compare paired contrasts, not
microseconds.

- **Committed configurations:** `configs/selected/` holds the selected hyperparameters used for the
  reported results. To reproduce the reported numbers without re-tuning, skip `tune`.
- **Parallel runs:** `run` uses `--workers` processes, each with one thread. Results do not depend on the
  number of workers.
- **Subsets:** `--datasets`, `--models` and `--seeds` select a subset. An existing run is skipped unless its
  directory is deleted.

## Determinism

- **Seeds:** every run seeds Python, NumPy and PyTorch, enables
  `torch.use_deterministic_algorithms(True)` and draws its batch order from a seeded generator.
- **LightGBM:** runs with `deterministic=True`, `force_row_wise=True` and `n_jobs=1`. Its seed controls row
  bagging.
- **Processing and degradation:** data processing, feature selection, threshold selection and the
  degradation draws are fully seeded.
- **Precision:** the same software stack reproduces the probabilities bit for bit. A different CPU or BLAS
  build can change floating-point summation order, so results may differ in the last digits.

## Latency

Latency is reported as **batch-one host-CPU forward-call latency**. It depends on the host: the CPU, its
power state, the OS scheduler and the PyTorch build. Only rankings and ratios measured within one session
are comparable. Absolute microseconds are not.

On hybrid CPUs with performance and efficiency cores, a call scheduled on an efficiency core can be several
times slower. The benchmark therefore records the executing logical CPU of every call in
`latency_raw_per_call.csv.gz`. All arms are interleaved in one process, so each arm is exposed to the same
scheduling conditions.

## Runtime (reference host)

| Hardware | Software |
|---|---|
| Intel Core i7-14700HX (28 logical CPUs) | Windows 11, CPU only |

| Stage | Wall-clock time |
|---|---|
| `prepare` | about 20 min, dominated by downloading and parsing CIC-IDS2017 |
| `tune` | about 30 min, families in parallel; TabNet is the slowest |
| `run` | about 45 min with 20 workers; the longest jobs are TabNet and MLPs on CIC-IDS2017 (10–12 min each) |
| `efficiency` | about 5 min; keep the machine otherwise idle |
| `supplementary` | about 2 min |
| `report` | about 35 min, mostly the 2,000-resample bootstrap on CIC-IDS2017 |

## Thread count and float32 rounding

All scoring in `run`, `efficiency` and `supplementary` uses one intra-op thread. With more threads, the BLAS
library can sum the matrix products in a different order. For the trained models this did not change the saved
predictions, but it does change the last bits of the mask-folded S3LiteNet logits, and so the supplementary
exceedance counts. The counts in `results/supplementary` were produced single-threaded.
