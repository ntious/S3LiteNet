# Folded S3LiteNet across batch sizes and thread counts (host CPU follow-up)

**Session.** `runs/folded_sweep_20261217T084244Z`, run on 2026-12-17. Protocol: [`protocol.json`](protocol.json).
All numbers below come from `runs/folded_sweep_20261217T084244Z/analysis/`.

## Question

The earlier mask-folding study (`studies/mask_folding/`) timed the folded model at batch size 1 only. The earlier
batch sweep (`studies/extended/`) covered batch sizes 1–128 for the original model and the MLPs, without the folded
model. This session answers two questions on the same host:

- Does folding narrow or close the gap to the compact MLP at larger batch sizes?
- Does the answer change with thread count?

## Design

| Item | Setting |
|---|---|
| Arms | Original S3LiteNet. Mask-folded S3LiteNet, derived once from the same checkpoint by `s3litenet.models.folding.fold`, outside any timed interval; SSA and decision thresholds unchanged. Compact MLP. |
| Checkpoints | The five UNSW-NB15 checkpoints (seeds 13, 21, 42, 87, 101) of each arm; no retraining. |
| Conditions | Batch sizes 1, 8, 16, 32, 64, 128 × intra-op threads 1, 2, 4, 8, with one inter-op thread. One thread is the primary analysis. |
| Workers | One fresh process per thread count. Thread order (4, 2, 1, 8), batch order and block order were drawn from schedule seed 20261219. |
| Blocks | Within each condition there were 50 (seed, round) blocks: 10 rounds × 5 checkpoints. Arm order was randomised within every block. |
| Calls | 100 warm-up and 1,000 timed calls per arm per block. |
| Inputs | Prebuilt contiguous float32 tensors of shape B × 12, identical for all arms. They are the same sequences as the earlier sweep (input seed 20261215). |
| Timed interval | The repository's `efficiency._time`: the forward call through the returned logit. Sigmoid and thresholding are excluded. |
| Host | The same Intel Core i7-14700HX host, Windows 11 and PyTorch 2.6.0+cpu stack as Section 4.6.1. Effective thread settings are recorded in `worker_t*.json`. System CPU utilisation during the four workers was 6.6–11.1%. |

The total was 3,600 arm-rounds; none were excluded. This is a new session, so its absolute microseconds are not
comparable with earlier sessions. Only the within-block contrasts are.

## Correctness before timing

Before timing in every worker, the original and folded models were compared on all 27,857 UNSW-NB15 test records, in
input order and batched at each tested batch size (`correctness_summary.csv`). The tolerances were those of Section
4.11: logits rtol 1e-5 and atol 1e-5; probabilities rtol 1e-5 and atol 1e-6.

| Check | Result (all 24 thread × batch conditions × 5 checkpoints) |
|---|---|
| `allclose` for logits / probabilities | 5/5 checkpoints in every condition |
| Records outside tolerance (logits / probabilities) | 0 / 0 |
| Maximum absolute difference (logit / probability) | 3.05e-5 / 7.15e-7 |
| Records with identical probabilities | at least 51.7% |
| Decision flips at the saved threshold | **0** |
| Original, folded and compact MLP decisions vs the saved predictions | 0 differences for each; maximum probability difference vs saved ≤ 4.8e-7 |

The outputs from the timed calls also matched the saved predictions, with a maximum absolute probability difference
of 6.6e-7.

## Results: one thread (primary)

The table gives the median round-median latency in µs, with the IQR across the 50 rounds in brackets
(`latency_summary.csv`).

| Batch | Original | Folded | Compact MLP | Folded / original | Folded / compact MLP | Original / compact MLP |
|---:|---|---|---|---|---|---|
| 1 | 53.4 (52.0–54.4) | 46.4 (45.5–47.7) | 26.8 (25.7–27.5) | 0.875 [0.859, 0.889] | 1.74 [1.72, 1.77] | 2.00 [1.95, 2.02] |
| 8 | 55.6 (53.7–57.8) | 48.5 (47.3–50.0) | 27.2 (26.3–28.8) | 0.878 [0.856, 0.892] | 1.76 [1.72, 1.83] | 2.04 [2.00, 2.09] |
| 16 | 61.7 (59.5–63.3) | 52.5 (51.0–54.4) | 29.3 (28.9–30.3) | 0.860 [0.841, 0.881] | 1.79 [1.76, 1.82] | 2.08 [2.05, 2.13] |
| 32 | 66.1 (63.7–71.5) | 58.3 (55.6–64.8) | 31.6 (29.6–33.2) | 0.878 [0.862, 0.896] | 1.87 [1.81, 1.94] | 2.13 [2.06, 2.15] |
| 64 | 67.4 (65.9–70.4) | 60.3 (56.7–62.9) | 30.2 (28.9–31.9) | 0.878 [0.863, 0.893] | 1.96 [1.92, 2.03] | 2.28 [2.17, 2.31] |
| 128 | 75.2 (73.2–76.6) | 63.9 (62.7–66.6) | 30.1 (29.4–31.1) | 0.858 [0.841, 0.876] | 2.14 [2.09, 2.19] | 2.48 [2.44, 2.52] |

- **How the ratios are computed.** Each ratio is computed within each (seed, round) block and then summarised by its
  median over 50 blocks; a ratio below 1 favours the numerator. Brackets give 95% bootstrap intervals from resampling
  the 50 blocks (10,000 resamples, seed 20261218). Intervals from resampling checkpoints with their rounds are in
  `paired_ratios.csv`, and they are similar.
- **Folding saving.** At batch size 1, folding saved a median of 6.65 µs per call within blocks (95% intervals:
  5.80–7.65 from resampling blocks, 6.05–7.50 from resampling checkpoints), or 12.5% (11.1–14.1%). The folded model was
  faster in 50 of 50 blocks. At batch size 128 the saving was 10.5 µs, or 14.2% (`folding_saving.csv`).
- **Median p95 latency.** One thread, batch size 1: original 62.5 µs, folded 56.6 µs, compact MLP 30.2 µs.
- **Throughput at batch size 128.** Median records per second: original 1.64 M, folded 1.88 M, compact MLP 3.98 M.

## Results: thread counts 2, 4 and 8

The pattern is the same at every thread count (`paired_ratios.csv`, `figures/paired_ratios_by_threads.png`):

- **Folded / original.** The median ratio was between 0.848 and 0.895 in all 24 conditions, a saving of 10.5–15.2%.
  The folded model was faster in 44–50 of the 50 blocks in every condition.
- **Folded / compact MLP.** The median ratio was 1.73–1.78 at batch size 1 and rose with batch size to 2.03–2.15 at
  batch size 128. The folded model was faster than the compact MLP in at most 6 of 50 blocks in any condition.
- **Ranking.** In all 24 conditions the order by median latency was compact MLP < folded S3LiteNet < original S3LiteNet,
  and the paired ratios agree (`ranking.csv`). No tested batch size or thread count changed the ranking, so there is no
  crossover to report.

## Answer

- **Folding helps, consistently.** It reduced S3LiteNet's forward-call latency by about 12–15% at every tested batch
  size and thread count, and it changed no decisions.
- **Folding does not close the gap to the compact MLP.** It narrows it only by a fixed fraction: the folded model needed
  about 1.74× the compact MLP's latency at batch size 1 with one thread.
- **The gap widens at larger batches.** The ratio rose to about 2.1× at batch size 128, because the compact MLP's
  latency barely grows with batch size while S3LiteNet's does.
- **Thread count does not change this answer.**

## Relation to earlier sessions

The earlier batch-one folding session reported a 13.6% median saving and a 1.75× median ratio to the compact MLP
(`studies/mask_folding/`). Those values come from that separate session. This session reproduces them closely: 12.5%
and 1.74× at one thread and batch size 1. Report each set with its own session.

## Limits

- **One host, one software build.** Model-level timing only, on one host. Gateway latency, energy use and end-to-end
  performance were not measured.
- **What the timed interval excludes.** Packet capture, flow construction, feature extraction, batch assembly and
  decision processing.
- **Repeated measurements.** Rounds are repeated measurements within the five checkpoints, not independent replicates.
- **Committed and local files.** Raw per-call timings (`raw_calls_ns_*.npz`) were kept locally and are not committed.
  The per-round files are committed.
