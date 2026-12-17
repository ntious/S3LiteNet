# Folded S3LiteNet across batch sizes and thread counts (post hoc)

This session times original S3LiteNet, its mask-folded rewrite and the compact MLP together at batch sizes 1–128 and
with 1, 2, 4 and 8 intra-op threads, after checking original and folded outputs at every batch size. The results are
in [`REPORT.md`](REPORT.md).

```
protocol.json     frozen settings (arms, grid, seeds, tolerances, bootstrap)
code/driver.py    builds the plan and runs one fresh worker per thread count
code/worker.py    correctness checks, then the timed blocks
code/analyse.py   summaries, paired ratios, bootstrap intervals, ranking, figures
code/run.sh       portable launcher
runs/<run_id>/    plan, per-round results, correctness checks, worker and session records, analysis/
```

From the repository root, after `s3litenet prepare` and `s3litenet run` (or with their outputs present):

```bash
bash studies/folded_sweep/code/run.sh studies/folded_sweep/code/driver.py      # ~10 min; keep the machine idle
bash studies/folded_sweep/code/run.sh studies/folded_sweep/code/analyse.py <run_id>
```

A new session gives new absolute latencies, so compare the paired ratios. Raw per-call timings are written locally and
are not committed.
