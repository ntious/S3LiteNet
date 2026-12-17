# Post-hoc studies

These studies were specified after the primary results were known. They use the committed checkpoints, the
processed data from `s3litenet prepare` and the predictions saved by `s3litenet run`. Nothing was retrained, re-tuned or
re-selected, and nothing under `results/` was modified. They are reported in the article as supplementary analyses.

| Folder | What it contains |
|---|---|
| [`extended/`](extended/) | Rescoring and reconciliation of all 180 fits, seed sensitivity (including leave-one-seed-out), resource-specific Pareto fronts, train/test overlap, operator profiling, the ablation timing session, the batch-size × thread-count sweep and process memory. |
| [`mask_folding/`](mask_folding/) | Mask-folded inference: agreement with the trained model, the batch-one folding timing session, the gap to the MLP baselines and operator profiles. |
| [`folded_sweep/`](folded_sweep/) | Original, folded S3LiteNet and the compact MLP timed together at batch sizes 1–128 and 1, 2, 4 and 8 threads, with original-vs-folded checks at every batch size. |

Each folder holds the scripts exactly as they were run, the aggregate outputs they produced, a full report
(`REPORT.md`) and the figures. The scripts were not edited after the runs. Only the launchers (`extended/code/run.sh`,
`mask_folding/scripts/mf_run.sh`) were rewritten so that they do not depend on one machine's paths. Script hashes
recorded at run time are in each run's `meta.json` or `session_log.json`.

## Timing data

Timings are batch-one (or batch-B) host-CPU forward-call latencies from one reference machine. Processor, operating
system and library versions are recorded in each report and in the worker records. Every timing session interleaves all
of its arms within (seed, round) blocks. Contrasts are therefore paired within a session, and absolute microseconds are
comparable only within one session. Re-running a timing script on another machine, or later on the same machine,
gives different absolute values; the paired contrasts are the quantities of interest.

The per-round files used for every reported timing statistic are committed. Per-call timings, profiler event traces,
memory sample series and per-record probability differences are not committed, because they are large and carry
machine-level detail. The scripts regenerate them.

## Where the article's supplementary numbers come from

| Claim in the article | File |
|---|---|
| Rescoring of all 180 fits matches the saved predictions and metrics | `extended/tables/s1_*/reconciliation_per_run.csv`; `extended/REPORT.md` §2 |
| Seed sensitivity, leave-one-seed-out sign stability (e.g. 62/80 baseline contrasts) | `extended/tables/s1_*/paired_full.csv` (`loo*`, `sign_stable`); §6 |
| Resource-specific Pareto fronts | `extended/tables/s2_*/fronts.csv`, `costs.csv`; §5 |
| Train/test overlap and population metrics | `extended/tables/s3_*/`; §7 (the repository stage `s3litenet supplementary` recomputes the overlap counts) |
| Operator profiling (instrumentation factor, operator shares) | `extended/report/s8_*/profile_summary.csv`, `observer.csv`; §3 |
| Ablation timing session (No-SSA, No-ASB, latency ratios 2.03–2.06) | `extended/timings/timing_ablation_*/rounds_ablation_t1.csv`; `extended/report/s8_*/timing.csv`, `summary.json`; §4 |
| Batch-size × thread-count sweep and Fig. 8 | `extended/timings/timing_sweep_*/rounds_sweep_t*.csv`; `extended/report/s8_*/sweep_ratios.csv`, `sweep_condition_summary.csv`; `extended/figures/` (from `code/plot_sweep.py`); §8 |
| Process memory | `extended/report/s8_*/memory.csv`, `memory_private.csv`; §9 |
| Mask folding: 295 coefficients, prediction agreement, float64 check | `mask_folding/results/architecture_comparison.csv`, `numerical_agreement.csv`, `metric_differences.csv`, `float64_diagnostic.csv` (also reproduced by `s3litenet supplementary --only folding`) |
| Folding latency: 6.65 µs, 13.6%, ratio 1.75 to the compact MLP | `mask_folding/logs/benchmark_*/latency_per_round.csv`; `mask_folding/results/paired_summary.csv`, `bootstrap_results.csv`, `gap_vs_compact.csv` |
| Folded model across batch sizes and thread counts (folded/original and folded/compact MLP ratios, ranking) | `folded_sweep/runs/folded_sweep_20261217T084244Z/analysis/paired_ratios.csv`, `folding_saving.csv`, `latency_summary.csv`, `correctness_summary.csv`, `ranking.csv`; `folded_sweep/REPORT.md` |

## Running

Use the environment in which the repository is installed (see the top-level README). The scripts need the processed
data (`s3litenet prepare`) and the saved predictions (`s3litenet run`). Run order and inputs are given in
`extended/README.md` and `mask_folding/README.md`. The memory sampler uses Windows process counters; everything else
is platform-independent.
