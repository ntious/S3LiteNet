# Extended evaluation (post hoc)

The full write-up is [`REPORT.md`](REPORT.md) (Sections 1–12). Its numerical appendices are the CSV files in
`report/s8_20261217T041811779719Z/`. The protocol was frozen before execution: `audit/protocol_v1.json`, with its
SHA-256 in `audit/protocol_v1.sha256`. `audit/inventory_*.json` show that the repository was unchanged before and
after the study.

## Layout

```
code/        scripts as run (see below); run.sh is the portable launcher; plot_sweep.py draws the batch-sweep figure
kit/         schemas.txt: column schema for the appendix tables (used by s8_analysis.py)
selection.json   which run ID of each stage feeds the analysis
tables/      s1 (rescoring, seed sensitivity, ranks), s2 (Pareto), s3 (overlap and populations)
timings/     ablation session and batch/thread sweep: plan, per-round results, worker records, session logs
profiles/    operator profiling summaries (event traces not committed)
memory/      per-process memory results (sample series not committed)
report/      s8 analysis outputs: appendix tables, sweep summaries, profile summaries, checks, summary.json
figures/     sweep_latency_throughput.png (+ .csv of the plotted values)
```

## Run order

From the repository root, after `s3litenet prepare` and `s3litenet run` (or with their outputs present):

```bash
R=studies/extended/code
bash $R/run.sh $R/s0_inventory.py before        # optional: repository inventory
bash $R/run.sh $R/s1_reconcile_stats.py          # rescoring of 180 fits, paired statistics, seed sensitivity
bash $R/run.sh $R/s2_pareto.py <s1 run id>       # Pareto fronts
bash $R/run.sh $R/s3_overlap.py                  # overlap and population metrics
bash $R/run.sh $R/timing_driver.py ablation      # one worker at a time; keep the machine otherwise idle
bash $R/run.sh $R/timing_driver.py sweep
bash $R/run.sh $R/s5_profile.py                  # after all uninstrumented timing
bash $R/run.sh $R/memory_driver.py               # Windows process counters
bash $R/run.sh $R/s0_inventory.py after          # optional
bash $R/run.sh $R/s8_analysis.py <selection.json listing the new run IDs>
bash $R/run.sh $R/plot_sweep.py
```

Every stage writes a new run-ID folder and refuses to overwrite an existing one. Set `PYTHON` to choose the
interpreter. Set `S3L_REPO` if the study folder is not inside the repository.

## Notes

- **Script history.** The scripts are byte-identical to the ones that produced the committed outputs, except the
  launcher. Section 2 of the report lists the deviations recorded during the study. One of them is a correction to
  `common.py` made after stages 1–3 and the ablation session, which is why those runs record an earlier hash for that
  file.
- **The report builder is not included.** It assembled `REPORT.md` from a local template. The report is committed as
  generated, with a provenance note at the top.
- **Removed from the worker records.** Process IDs have been removed from `timings/*/worker_*.json`.
