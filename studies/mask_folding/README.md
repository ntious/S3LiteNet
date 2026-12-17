# Mask-folded inference (post hoc)

Folding the sigmoid feature masks into the preceding affine layers gives W′ = diag(σ(α))W and b′ = diag(σ(α))b. This
reduces the stored inference coefficients from 313 to 295. Nothing is retrained, and the dense linear MACs are
unchanged. This folder checks prediction agreement for all 20 S3LiteNet checkpoints and times the folded form in a
batch-one session on UNSW-NB15.

The full write-up is [`REPORT.md`](REPORT.md) (Sections 1–18, Tables A–G, Figures A–C).

## Layout

```
scripts/      fold_masks.py: folded and precomputed-mask modules, structural checks
              verify_equivalence.py: prediction agreement, float64 check (Experiments A–B)
              benchmark_folded.py: batch-one timing session (Experiment C)
              analyse_latency.py: paired contrasts, bootstrap, gap to the MLPs (Experiment D)
              profile_operators.py: operator profiles (Experiment E)
              generate_figures.py, build_report.py, mf_run.sh (portable launcher)
results/      frozen protocol (protocol_frozen.json + .sha256) and all aggregate CSV/JSON outputs
logs/         benchmark_<tag>/latency_per_round.csv and benchmark_info.json for the reported session
figures/      Figures A–C (PNG)
checkpoint_hashes.csv   SHA-256 of the 20 checkpoints used
environment.txt         software and hardware record
```

## Reproducing

Run from this folder; Section 17 of the report gives the full order:

```bash
bash scripts/mf_run.sh scripts/verify_equivalence.py
bash scripts/mf_run.sh scripts/benchmark_folded.py         # fresh process; nothing else running
bash scripts/mf_run.sh scripts/analyse_latency.py benchmark_<tag>
```

- **Outputs are overwritten in place.** These scripts write into `results/`, so a rerun replaces the committed
  files. Use `git diff` to compare against the reported run.
- **Timing changes on every run.** A new timing session gives different absolute latencies; the paired contrasts are
  the quantities of interest.
- **A single-command check.** The repository stage `s3litenet supplementary --only folding` (`src/s3litenet/models/folding.py`)
  re-checks the folding identity and prediction agreement in one command.
