# S3LiteNet Mask-Folded Inference Benchmarking

> **Provenance.** This report was generated on 2026-12-17, before these files were added to the repository; wording such as "local" and "nothing was committed" describes the study at that time. Raw per-call timings, and per-record probability differences were not added (size and machine detail).

Local supplementary analysis for editorial review. All computation used the existing trained checkpoints (five seeds × four datasets) without retraining, tuning or modification. Nothing was committed or pushed.

## 1. Executive summary

- **Question.** Does folding the sigmoid feature masks of S3LiteNet into the preceding affine layers (W_fold = diag(σ(α))W, b_fold = diag(σ(α))b) reduce batch-one CPU latency while preserving predictions?
- **Accounting.** Folding removes the 18 mask coefficients. Inference coefficients fall from 313 to 295 (5.75%), and raw float32 bytes from 1,252 to 1,180. Serialized state_dict bytes fall from 5,804 to 5,170. Dense linear MACs (222) and the 54 SSA coefficients are unchanged. The folded model is an inference-only re-parameterisation of the trained 313-parameter model; it is not a newly trained model.
- **Numerical agreement.** Across 20 checkpoints and 2,614,875 scored test records, no thresholded decision changed. All threshold metrics (F1, precision, recall, specificity, accuracy) were identical. The largest probability difference was 1.60e-05 and the largest logit difference 1.07e-04. `torch.allclose` with the frozen tolerances passed for 17/20 checkpoints on probabilities and 17/20 on logits; it failed for CIC-IDS2017 seed 13, CIC-IDS2017 seed 42, CIC-IDS2017 seed 101. These failures are float32 rounding effects: in float64 the two forms agree to within 1.94e-13. The rank-based metrics moved by at most 1.7e-05 (AUROC/AUPRC), and Brier/ECE by at most 5.1e-08.
- **Latency (UNSW-NB15, 1 thread, 50 paired rounds).** The median round-median latency fell from 49.6 µs (original) to 42.9 µs (folded). The median paired reduction was 6.65 µs (95% CI 5.88–7.25), or 13.6% (11.8–14.9%). The folded form was faster in 50/50 rounds.
- **The gap to the MLP baselines remains.** The folded model was still slower than all three MLP baselines: median ratio to the compact MLP 1.75 (95% CI 1.73–1.79), slower in 47/50 rounds. Folding closed a median 26% of the original–compact gap. **Mask folding does not change the manuscript's conclusion that S3LiteNet is compact but not faster than the MLP baselines on this host.**
- **Mechanism.** Precomputing σ(α) without folding recovered about 48% of the folded gain (median paired reduction 3.20 µs). The remainder comes from removing the two element-wise multiplications. Under profiling, the folded model executed 2 fewer sigmoid and 2 fewer multiply events per call. The remaining cost is dominated by SSA element-wise operators and per-operator dispatch overhead rather than arithmetic.
- **Unexpected.** The folded arm was the only arm with no scheduler-affected slow rounds (0 against 3–6 for every other arm). This makes its mean and SD look much better than its median gain alone would suggest; inference therefore relies on medians and paired contrasts.

## 2. Research question and hypotheses

**Primary question.** Under the repository's batch-one CPU float32 protocol, does an algebraically mask-folded S3LiteNet run faster than the original implementation while producing the same predictions?

The study was framed with no predetermined performance outcome. Three outcomes were possible a priori: a meaningful speed-up that also closes the gap to the MLPs; a measurable speed-up that leaves the gap open; or no measurable change. The protocol was frozen before execution (`results/protocol_frozen.json`, SHA-256 `46885037cf0b49e0…`).

**Folding identity.** For an ASB with weights W ∈ ℝ^(k×d), bias b and mask m = σ(α) ∈ ℝ^k:
m ⊙ (Wx + b) = (diag(m)W)x + diag(m)b = W_fold x + b_fold.
The identity is exact in real arithmetic. In floating point, it changes the order of rounding: the product m_i·W_ij is rounded once before the dot product, instead of after it. Small differences are therefore expected in float32. Their size and consequences are measured in Experiment A.

## 3. Scope, constraints and what was not done

- No model was retrained. There was no hyperparameter search and no quantisation, compilation, pruning, operator fusion, TorchScript, ONNX or other optimisation. The only change is the algebraic fold.
- The original S3LiteNet implementation and all checkpoints, datasets, configurations and published results were left untouched. A post-study inventory of the repository matched the pre-study inventory byte for byte (Section 15).
- The folded model is a separate inference-only module (`scripts/fold_masks.py`). It has the same module layout as the original (blocks → eval-mode dropout → classifier → squeeze) so that only the mask step differs.
- Seeds: 13, 21, 42, 87, 101. Datasets for agreement and metrics: UNSW-NB15, NSL-KDD, CIC-IDS2017, TON-IoT. Latency and profiling: UNSW-NB15, as in the manuscript's timing protocol.
- Not claimed: dense linear MACs are not reduced; the folded model is not pruned or newly trained; agreement is not statistical equivalence; nothing is said about gateway or embedded hardware, energy, memory footprint or throughput.

## 4. Environment

- CPU: Intel Core i7-14700HX (hybrid performance/efficiency cores, 28 logical processors); Windows 11 (build 10.0.26300); balanced power plan, on mains power. The host is a laptop-class development machine, not a gateway device.
- Python 3.12.13, PyTorch 2.6.0+cpu (CPU build, OpenMP backend, oneMKL 2025.0.1, oneDNN v3.5.3), NumPy 2.2.6, pandas 2.2.3, SciPy 1.15.3, scikit-learn 1.6.1, Matplotlib 3.10.1.
- Benchmark process: intra-op threads 1, inter-op threads 1, OMP/MKL threads 1, all set before importing torch. The benchmark ran in a fresh process with no other experiment running. Default process affinity and OS scheduling were used, as in the original protocol.
- The full environment record is in `environment.txt`, and SHA-256 hashes of all 20 checkpoints are in `checkpoint_hashes.csv`.

## 5. Implementation

- `fold(model)` copies each ASB's weight and bias multiplied row-wise by σ(α) (computed in float32 from the stored α). It deep-copies the SSA modules and the classifier unchanged and returns an eval-mode module with gradients disabled. The original module is never modified.
- `precompute(model)` is a diagnostic arm. It stores σ(α) as a buffer, so the mask sigmoid is removed but the element-wise multiply remains. This separates the cost of computing σ(α) on every call from the cost of the multiply itself.
- Structural verification ran on every checkpoint (20/20 passed all checks: yes):
  - no α/mask tensors remain;
  - folded weights and biases equal diag(σ(α))·W and diag(σ(α))·b exactly;
  - SSA and classifier tensors are bit-identical to the source;
  - the forward pass demonstrably uses the folded tensors (a perturbation test);
  - the folded weights differ from the unmasked weights.
- Scoring used the repository's own helpers for both forms: `training.predict_logits` (batch 16,384, no_grad), float32 sigmoid, then float64. Decisions used the saved validation-selected threshold (positive if p ≥ threshold). Before any comparison, the original model's probabilities were confirmed to match the saved `predictions.npz` bit for bit on all 20 checkpoints.

## 6. Coefficient, storage and operator accounting

**Table A. Inference-representation accounting (identical across all 20 checkpoints).**

| Quantity | Original | Mask-folded | Change |
|---|---|---|---|
| Trained parameters (source checkpoint) | 313 | 313 | unchanged; no retraining |
| Inference coefficients | 313 | 295 | −18 (5.75%) |
|   of which mask coefficients (α) | 18 | 0 | absorbed into W and b |
|   of which SSA coefficients | 54 | 54 | unchanged |
| Dense linear MACs per record | 222 | 222 | unchanged |
| Raw float32 bytes (4 × coefficients) | 1252 | 1180 | −72 |
| Serialized state_dict bytes (torch.save, in memory) | 5804 | 5170 | −634 |
| Stored tensors | 14 | 12 | −2 |
| Mask operators per forward call (sigmoid + multiply) | 2 + 2 | 0 + 0 | removed |
| SSA operators per forward call (sigmoid / multiply / add events) | 4 / 6 / 4 | 4 / 6 / 4 | unchanged |
| Affine operators per forward call (addmm) | 3 | 3 | unchanged |

The reduction is 18 coefficients (the two mask vectors, 12 + 6), as expected: 313 → 295, R_coeff = 5.75%. Serialized size is measured, not computed. It falls by 634 bytes, more than the 72 raw bytes, because each stored tensor carries fixed serialization metadata and two tensors are removed. Operator event counts come from the unannotated profiler (Section 11). The precomputed-mask diagnostic removes the 2 mask sigmoids but keeps the 2 mask multiplies.

## 7. Experiment A — Numerical agreement

**Table B. Agreement between original and folded forms on the full test sets (aggregated over five checkpoints per dataset).** The frozen allclose tolerances are: probabilities atol 1e-6 / rtol 1e-5; logits atol 1e-5 / rtol 1e-5.

| Dataset | Test records (5 ckpts) | Max |Δlogit| | Max per-ckpt RMSD logit | Max |Δp| | Max per-ckpt p99 |Δp| | Identical p (%) | |Δp|>1e-7 | |Δp|>1e-6 | |Δp|>1e-5 | |Δp|>1e-4 | allclose logits (ckpts) | allclose probs (ckpts) | Changed decisions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| UNSW-NB15 | 139285 | 3.05e-05 | 2.26e-06 | 6.56e-07 | 1.79e-07 | 53.0 | 10475 | 0 | 0 | 0 | 5/5 | 5/5 | 0 |
| NSL-KDD | 147890 | 5.72e-06 | 9.76e-07 | 9.54e-07 | 2.38e-07 | 54.3 | 7643 | 0 | 0 | 0 | 5/5 | 5/5 | 0 |
| CIC-IDS2017 | 2233965 | 1.07e-04 | 3.45e-06 | 1.60e-05 | 1.40e-06 | 34.8 | 221189 | 28580 | 3 | 0 | 2/5 | 2/5 | 0 |
| TON-IoT | 93735 | 1.91e-06 | 3.31e-07 | 2.09e-07 | 1.19e-07 | 74.5 | 4527 | 0 | 0 | 0 | 5/5 | 5/5 | 0 |

Overall, 1,002,130 of 2,614,875 probabilities (38.3%) and 604,670 logits (23.1%) were bit-identical. Exceedance counts across all 20 checkpoints:

| Threshold | 1e-7 | 1e-6 | 1e-5 | 1e-4 | 1e-3 |
|---|---|---|---|---|---|
| Records with \|Δp\| above threshold | 243,834 | 28,580 | 3 | 0 | 0 |

- **Decisions.** Of 2,614,875 thresholded decisions, 0 changed: 0 benign→attack and 0 attack→benign. Distance to threshold was therefore not reached for any record. As a margin check, the smallest gap between any saved test probability and its checkpoint's threshold was 7.9e-6 (NSL-KDD, seed 101). The largest |Δp| on that checkpoint was below 9.6e-7. Decision stability is an empirical result for these checkpoints and test sets, not a guarantee: a record lying within ~1e-6 of the threshold could flip.
- **allclose failures.** Probability and logit allclose failed for CIC-IDS2017 seed 13, CIC-IDS2017 seed 42, CIC-IDS2017 seed 101. On those checkpoints a small share of records (e.g. 15,197 of 446,793 for seed 13) differ by more than 1e-6 in probability. The maximum was 1.60e-05 (3 records above 1e-5). Larger logit magnitudes on CIC-IDS2017 amplify the rounding-order change. These checkpoints do not meet the pre-specified tolerance. That is reported here as an unfavourable result, even though no decision changed.
- **Non-finite values.** 0 in either form.
- **Float64 diagnostic.** In float64, original and folded logits agreed to at most 1.94e-13, confirming that the identity holds and that the float32 differences are rounding effects. Both float32 forms differ from the float64 reference by similar amounts: original up to 5.16e-05, folded up to 1.26e-04. On CIC-IDS2017 the folded form's maximum deviation from float64 was larger than the original's (1.26e-4 against 5.2e-5).
- **Precomputed-mask diagnostic.** Its logits were bit-identical to the original on all checkpoints: True. This is expected, because σ(α) is evaluated identically and only cached.

## 8. Experiment B — Predictive metrics

**Table C. Five-seed mean of the original model's metrics, with the largest absolute original−folded difference over the five seeds in parentheses.** "unseen" = test rows whose 12-feature vector does not occur in training (the manuscript's novel subset).

| Dataset | Subset | Rows | AUROC | AUPRC | F1 | PRECISION | RECALL | SPECIFICITY | ACCURACY | Brier | ECE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| UNSW-NB15 | full | 27857 | 0.9211 (1.1e-08) | 0.8829 (3.4e-08) | 0.8278 (0.0e+00) | 0.7193 (0.0e+00) | 0.9749 (0.0e+00) | 0.7178 (0.0e+00) | 0.8273 (0.0e+00) | 0.1104 (1.3e-09) | 0.0311 (8.4e-09) |
| UNSW-NB15 | unseen | 26441 | 0.9227 (1.2e-08) | 0.8831 (3.5e-08) | 0.8253 (0.0e+00) | 0.7163 (0.0e+00) | 0.9735 (0.0e+00) | 0.7232 (0.0e+00) | 0.8278 (0.0e+00) | 0.1093 (1.4e-09) | 0.0301 (8.5e-09) |
| NSL-KDD | full | 29578 | 0.9838 (7.6e-07) | 0.9849 (7.2e-07) | 0.9304 (0.0e+00) | 0.9451 (0.0e+00) | 0.9166 (0.0e+00) | 0.9504 (0.0e+00) | 0.9342 (0.0e+00) | 0.0480 (1.6e-09) | 0.0123 (4.9e-09) |
| NSL-KDD | unseen | 22454 | 0.9794 (4.2e-08) | 0.9724 (6.2e-08) | 0.9021 (0.0e+00) | 0.9207 (0.0e+00) | 0.8851 (0.0e+00) | 0.9538 (0.0e+00) | 0.9281 (0.0e+00) | 0.0519 (2.7e-09) | 0.0183 (7.9e-09) |
| CIC-IDS2017 | full | 446793 | 0.9887 (2.2e-06) | 0.9558 (1.2e-05) | 0.9104 (0.0e+00) | 0.9519 (0.0e+00) | 0.8733 (0.0e+00) | 0.9921 (0.0e+00) | 0.9742 (0.0e+00) | 0.0503 (5.1e-08) | 0.0719 (4.0e-08) |
| CIC-IDS2017 | unseen | 319944 | 0.9960 (7.1e-07) | 0.9859 (2.1e-06) | 0.9550 (0.0e+00) | 0.9683 (0.0e+00) | 0.9423 (0.0e+00) | 0.9938 (0.0e+00) | 0.9853 (0.0e+00) | 0.0290 (1.3e-08) | 0.0446 (7.7e-09) |
| TON-IoT | full | 18747 | 0.9645 (1.1e-05) | 0.9829 (1.7e-05) | 0.9538 (0.0e+00) | 0.9291 (0.0e+00) | 0.9811 (0.0e+00) | 0.7777 (0.0e+00) | 0.9292 (0.0e+00) | 0.0579 (2.8e-09) | 0.0571 (3.3e-09) |
| TON-IoT | unseen | 2081 | 0.8632 (1.7e-05) | 0.9688 (4.2e-06) | 0.9425 (0.0e+00) | 0.8996 (0.0e+00) | 0.9903 (0.0e+00) | 0.2901 (0.0e+00) | 0.8954 (0.0e+00) | 0.0755 (9.2e-10) | 0.0330 (2.6e-09) |

- Threshold metrics (F1, precision, recall, specificity, accuracy) were identical on every dataset, seed and subset: True. This follows from the unchanged decisions.
- AUROC and AUPRC moved by at most 1.68e-05 and 1.68e-05. The largest differences occurred on TON-IoT, where many probabilities are tied or nearly tied, so tiny changes re-order ties. Brier and ECE moved by at most 5.1e-08 and 4.0e-08.
- TON-IoT full and unseen subsets are shown together, as required. The unseen-subset AUROC (≈0.86) is well below the full-set value (≈0.96) in both forms; folding does not change this.
- The per-dataset, per-seed, per-subset values are in `results/predictive_metrics.csv` and `results/metric_differences.csv`.

## 9. Experiment C — Latency

Protocol (unchanged from the manuscript):
- **Inputs.** 1,100 UNSW-NB15 test rows drawn with seed 20261215; these are identical to the historical `latency_inputs.csv`, confirmed in-process.
- **Calls.** 100 warm-up and 1,000 timed single-record forward calls per arm per round. The timer is the repository's `efficiency._time` (perf_counter_ns around the forward call, gc disabled), and the timed boundary returns logits.
- **Design.** 10 rounds × 5 checkpoints = 50 blocks; block order and arm order within each block are randomised (seed 20261216). All six arms ran in the same process and session.
- **Prediction check.** Probabilities from the timed calls matched the saved predictions to within 5.8e-7.

**Table D. Per-call latency (µs). Statistics are taken over the 50 per-round summaries for each arm.**

| Arm | Coeff. | MACs | Median of round medians | Mean | SD | Min round | Max round | Mean p5 | Mean p25 | Mean p75 | Mean p95 | Mean p99 | Slow rounds (>1.4× arm median) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S3LiteNet, original | 313 | 222 | 49.60 | 55.53 | 23.54 | 45.80 | 154.60 | 45.73 | 49.92 | 63.33 | 86.60 | 144.34 | 3 |
| S3LiteNet, precomputed mask (diagnostic) | 313 | 222 | 46.60 | 52.07 | 22.89 | 44.10 | 142.50 | 42.66 | 46.04 | 59.63 | 91.09 | 139.54 | 3 |
| S3LiteNet, mask-folded | 295 | 222 | 42.90 | 43.12 | 1.37 | 40.60 | 46.50 | 39.74 | 41.59 | 45.84 | 70.30 | 112.86 | 0 |
| Compact MLP | 269 | 248 | 24.40 | 28.00 | 12.25 | 22.00 | 74.80 | 22.73 | 24.52 | 31.30 | 44.10 | 68.65 | 5 |
| Parameter-matched MLP | 353 | 328 | 24.25 | 28.81 | 13.84 | 22.90 | 74.30 | 22.53 | 25.81 | 30.71 | 43.23 | 70.46 | 6 |
| Conventional MLP | 1889 | 1808 | 24.90 | 27.15 | 10.58 | 21.90 | 76.90 | 22.92 | 24.03 | 30.01 | 42.80 | 65.60 | 4 |

**Per-checkpoint median of the 10 round medians (µs).**

| Seed | S3LiteNet, original | S3LiteNet, precomputed mask | S3LiteNet, mask-folded | Compact MLP | Parameter-matched MLP | Conventional MLP |
|---|---|---|---|---|---|---|
| 13.00 | 49.80 | 45.25 | 42.05 | 24.35 | 24.35 | 24.65 |
| 21.00 | 49.48 | 47.00 | 43.65 | 24.55 | 24.55 | 24.85 |
| 42.00 | 50.15 | 47.30 | 43.40 | 25.00 | 24.50 | 24.90 |
| 87.00 | 49.65 | 47.05 | 42.55 | 24.27 | 24.10 | 24.90 |
| 101.00 | 49.15 | 46.65 | 43.62 | 24.60 | 24.38 | 24.60 |

- The folded arm's round medians were tightly grouped (40.6–46.5 µs), with a median of 42.9 µs.
- The original arm's non-slow rounds spanned 45.8–59.8 µs; 3 slow rounds (138.7–154.6 µs) inflate its mean and SD.
- The three MLPs had medians of round medians of 24.40, 24.25, 24.90 µs, with 5, 6, 4 slow rounds respectively (compact, parameter-matched, conventional) of 34.9–76.9 µs.
- The ordering of S3LiteNet forms (original > precomputed > folded) held for every checkpoint.

## 10. Experiment D — Paired analysis

For each of the 50 blocks and each contrast:
- D_r = L_ref − L_cand (µs; positive means the candidate is faster);
- R_r = 100·D_r/L_ref (%);
- S_r = L_ref/L_cand;
- G_r = L_folded/L_compact;
- C_r = 100·(L_orig − L_folded)/(L_orig − L_compact).

C_r is undefined when its denominator is below 1 µs. Confidence intervals are percentile intervals from 10,000 bootstrap resamples (seed 20261218) that keep the pairing within each block. Two sensitivity analyses address temporal and checkpoint dependence: a moving-block bootstrap (consecutive executed blocks, length 5) and a seed-cluster bootstrap (resampling whole checkpoints).

**Table E. Paired contrasts (50 blocks each).**

| Contrast (D = reference − candidate) | Median D µs [95% CI] | Mean D µs [95% CI] | Median R % [95% CI] | Median S [95% CI] | Candidate faster | IQR D | Lag-1 / lag-2 ACF | Median D CI, block-5 | Median D CI, seed-cluster |
|---|---|---|---|---|---|---|---|---|---|
| Original − folded | 6.65 [5.88, 7.25] | 12.41 [6.65, 19.74] | 13.6 [11.8, 14.9] | 1.157 [1.134, 1.175] | 50/50 | 2.46 | -0.09 / -0.03 | [5.90, 7.10] | [5.98, 6.80] |
| Original − precomputed | 3.20 [2.65, 3.65] | 3.46 [-5.89, 12.90] | 6.4 [5.4, 7.3] | 1.068 [1.057, 1.079] | 45/50 | 2.81 | -0.18 / 0.01 | [2.90, 3.50] | [2.80, 3.50] |
| Precomputed − folded | 3.30 [2.60, 3.90] | 8.96 [3.35, 16.34] | 7.0 [5.9, 8.4] | 1.075 [1.063, 1.092] | 48/50 | 2.27 | -0.06 / -0.06 | [2.60, 3.85] | [2.95, 3.63] |
| Compact MLP − folded | -18.38 [-19.10, -17.90] | -15.12 [-18.11, -11.38] | -75.5 [-78.7, -73.4] | 0.570 [0.560, 0.577] | 3/50 | 2.15 | -0.10 / -0.10 | [-19.10, -18.00] | [-19.05, -18.10] |
| Param-matched MLP − folded | -18.55 [-18.90, -17.80] | -14.31 [-17.67, -10.06] | -75.9 [-78.0, -73.0] | 0.568 [0.562, 0.578] | 4/50 | 2.24 | -0.02 / -0.13 | [-19.20, -17.80] | [-18.70, -17.70] |
| Conventional MLP − folded | -18.33 [-19.00, -17.35] | -15.97 [-18.39, -12.73] | -73.4 [-77.3, -69.9] | 0.577 [0.564, 0.589] | 2/50 | 2.31 | -0.09 / -0.04 | [-18.80, -17.40] | [-18.70, -17.30] |

**Table F. Folded S3LiteNet relative to the compact MLP.**

| Measure | Median [95% CI] | Mean [95% CI] | Range | Defined rounds | Note |
|---|---|---|---|---|---|
| G = L_folded / L_compact (per round) | 1.755 [1.734, 1.787] | 1.671 [1.576, 1.751] | 0.577–2.077 | 50/50 | 47/50 rounds G > 1 |
| C = (L_orig − L_folded)/(L_orig − L_compact) × 100 | 26.4% [23.1, 28.9] | 31.4% [26.4, 37.3] | 6.4–93.0% | 47/50 | 3 rounds undefined (denominator < 1 µs; compact MLP slower than original) |

- **Primary contrast.** The original−folded median reduction of 6.65 µs is consistent across all three bootstrap schemes:
  - paired: 5.88–7.25;
  - moving-block: 5.90–7.10;
  - seed-cluster: 5.98–6.80.

  Lag-1 and lag-2 autocorrelations of D were small (-0.09, -0.03), so there was no material temporal dependence.
- **Mean versus median.** The mean reduction (12.41 µs, 16.5%) is larger than the median (6.65 µs, 13.6%) because of the original arm's three slow rounds. The median is the better summary of the typical gain.
- **Decomposition.** Precomputing σ(α) gave a median 3.20 µs (6.4%). Removing the multiply as well gave a further 3.30 µs (7.0% of the precomputed latency). The mean original−precomputed difference has a CI spanning zero (-5.89 to 12.90 µs) because slow rounds hit each arm in different blocks; the median contrast is positive in 45/50 blocks.
- **Gap to the MLP baselines.** The folded model was slower than the compact MLP in 47/50 blocks, and the 3 exceptions (blocks 9, 14, 26) are all blocks in which the compact MLP had a slow round. Median paired differences against the compact, parameter-matched and conventional MLPs were −18.38, −18.55 and −18.33 µs; the folded form was roughly 1.7–1.8× their latency.
- **Closure of the gap.** The median gap closure was 26.4% (95% CI 23.1–28.9%), with a range of 6.4–93.0% over the 47 defined blocks.

## 11. Experiment E — Operator profiling

Protocol:
- The torch profiler ran without `record_function` annotations, to limit observer effects.
- Each capture was 3 × 100 calls per checkpoint, on the first three 100-call slices of the timing inputs, with arm order randomised per block. Native (unprofiled) wall time over the same 100 calls was recorded alongside each capture.
- Self times are profiler-attributed and inflated by instrumentation; they indicate where time goes, not native costs.

**Table G. Mean profiled self time per call by operator group (µs; 15 captures per arm).**

| Operator group (µs per call, profiled) | Original | Precomputed mask | Mask-folded | Folded − original |
|---|---|---|---|---|
| Affine (addmm/linear/t/transpose) | 9.69 | 9.54 | 8.94 | -0.75 |
| Multiply (mask + SSA) | 7.23 | 7.31 | 5.46 | -1.78 |
| Sigmoid (mask + SSA) | 4.48 | 2.89 | 2.84 | -1.65 |
| Add (SSA) | 3.40 | 3.35 | 3.42 | 0.02 |
| Copy / layout / view | 9.93 | 9.47 | 9.71 | -0.22 |
| Dropout (eval, no-op) | 0.13 | 0.12 | 0.13 | 0.01 |
| Total attributed self time | 34.76 | 33.70 | 30.95 | -3.82 |
| Profiled wall − attributed self | 40.85 | 38.84 | 41.61 | 0.75 |
| Profiled wall time per call | 75.61 | 71.37 | 73.31 | -2.31 |

**Operator events per forward call.**

| Operator | Original | Precomputed mask | Mask-folded |
|---|---|---|---|
| aten::add | 4 | 4 | 4 |
| aten::addmm | 3 | 3 | 3 |
| aten::as_strided | 7 | 7 | 7 |
| aten::copy_ | 3 | 3 | 3 |
| aten::dropout | 2 | 2 | 2 |
| aten::expand | 3 | 3 | 3 |
| aten::linear | 3 | 3 | 3 |
| aten::mul | 8 | 8 | 6 |
| aten::resolve_conj | 6 | 6 | 6 |
| aten::sigmoid | 6 | 4 | 4 |
| aten::squeeze | 1 | 1 | 1 |
| aten::t | 3 | 3 | 3 |
| aten::transpose | 3 | 3 | 3 |

- **Observer effect.** Profiled/native wall-time ratios had medians of 1.41 (original), 1.44 (precomputed) and 1.54 (folded), with an overall range of 1.02–3.12. Native per-call wall times over the profiled slices (median) were 54.5, 50.6 and 45.4 µs, consistent in order with Experiment C.
- **Where the change appears.** Removing the mask sigmoids reduced profiled sigmoid self time by about 1.6 µs. Removing the mask multiplies reduced multiply self time by about 1.8 µs; the precomputed arm shows only the sigmoid change, as expected. The affine group also fell by 0.75 µs despite identical addmm shapes and counts. This is not explained by the fold and is treated as measurement noise.
- **What remains.** More than half of profiled wall time is not attributed to any operator (≈39–42 µs per call). The folded model still issues 4 sigmoid, 6 multiply and 4 add events for SSA, plus 3 addmm; the MLP baselines were not profiled in this study. At batch one the latency is governed by the number of dispatched operators, not their arithmetic. This is consistent with folding helping only partly.

## 12. Figures

Figures are in `figures/` as PDF, SVG and 600-dpi PNG. The scripts are in `scripts/generate_figures.py`. They use the Okabe–Ito colour-blind-safe palette on a white background.

- **Figure A — `latency_comparison`.** Round-median batch-one latency for the six arms (UNSW-NB15, 1 thread, 50 rounds each). Dots show individual round medians; bars show the median of round medians; black points and whiskers show the mean ± SD. The folded form sits between the original S3LiteNet and the MLPs, and is the only arm without slow outlying rounds.
- **Figure B — `paired_reduction`.** Paired per-block differences, original − mask-folded (left) and original − precomputed mask (right), in execution order. Dashed lines show the mean paired difference and shaded bands its 95% paired-bootstrap CI. Every original − folded difference is positive. The precomputed contrast has outliers of both signs, which widen its mean CI.
- **Figure C — `numerical_agreement`.** Cumulative share of test records whose |p_original − p_folded| is at most x, per dataset, over all five checkpoints. Exact zeros and values below 1e-12 accumulate at the left edge. Dotted lines mark 1e-7, 1e-6 and 1e-5. The CIC-IDS2017 curve reaches 1 only above 1e-5.

## 13. Findings by category

**Favourable**
1. Folding removes all 18 mask coefficients and 4 operators per call: inference coefficients go from 313 to 295, raw bytes from 1,252 to 1,180, serialized bytes from 5,804 to 5,170, and stored tensors from 14 to 12.
2. No thresholded decision changed on 2.61 million scored records. Threshold metrics were bit-identical, and the rank and calibration metrics moved by ≤1.7e-5.
3. The median batch-one latency fell by 6.65 µs (13.6%). The folded form was faster in 50/50 paired blocks, and the result is robust to temporal and checkpoint-cluster resampling.

**Unfavourable**
1. Folded S3LiteNet remains about 1.75× slower than the compact MLP and similarly slower than the parameter-matched and conventional MLPs. Only about a quarter of the gap closes, so the manuscript's latency conclusion stands.
2. `torch.allclose` failed at the frozen tolerances for 3 of 5 CIC-IDS2017 checkpoints (both logits and probabilities), with |Δp| up to 1.6e-5. "Numerically identical" is therefore not a safe description; "agreeing to float32 rounding, with no decision changes on these test sets" is.
3. Dense linear MACs are unchanged (222). The fold does not reduce arithmetic.

**Inconclusive**
1. The mean original−precomputed difference: its CI spans zero because of slow rounds of opposite sign, though the median contrast is clearly positive.
2. The small fall in profiled affine self time (−0.75 µs) has no mechanistic explanation and is within profiler noise.
3. Whether decisions would remain unchanged on other data. A margin as small as 7.9e-6 exists in the test sets, so a flip is possible in principle.

**Unexpected**
1. The folded arm had no slow rounds; every other arm had 3–6. With this design the cause cannot be separated from chance (the slow episodes are short, scheduler-driven events), but it inflates the mean-based advantage of the folded arm. Median-based statistics are therefore preferred.
2. On CIC-IDS2017 the folded float32 form departs further from the float64 reference than the original form does (1.26e-4 against 5.2e-5 in logits). Folding the mask into W before accumulation can increase rounding error for large-magnitude logits.

## 14. Threats to validity and limitations

- **One host.** All timings come from one laptop-class x86 host with a hybrid CPU under Windows, with default scheduling and background desktop activity. The absolute values and the size of the gain may differ on gateway or embedded processors, other operating systems or other PyTorch builds.
- **Scope of the timing.** Only batch-one, single-thread float32 CPU calls were timed, and only on UNSW-NB15 inputs. Batch size, threads, other datasets, end-to-end pipelines, energy, memory and throughput were not studied.
- **Seeds.** Five seeds give five checkpoints. Rounds and bootstrap replicates are not independent model replicates.
- **Eager PyTorch.** The fold was evaluated in eager PyTorch only. Under compilation or fused runtimes the relative costs could differ, but those were excluded by design.
- **Profiling.** Profiling materially perturbs timing (ratios up to 3.1×), so the profile is used for attribution only.
- **Equivalence.** No formal equivalence test was performed; agreement statements are descriptive.

## 15. Integrity checklist

| Item | Status |
|---|---|
| No retraining, tuning or new seeds | Done — checkpoints loaded with `weights_only=True`, strict |
| Checkpoints, datasets, configs and published results unmodified | Done — repository inventory after the study: 1,284 files, identical content digest and HEAD `2f07ae2`, no tracked or untracked changes |
| Checkpoint hashes recorded | Done — `checkpoint_hashes.csv` (20 files) |
| Original implementation preserved; folded model separate | Done — `scripts/fold_masks.py`, no repository code edited |
| Protocol frozen before execution | Done — SHA-256 recorded in `results/protocol_frozen.sha256` |
| Original outputs reproduce saved predictions | Done — bit-identical on 20/20 |
| Timing inputs identical to historical | Done — asserted in-process |
| All arms in one session, same protocol | Done |
| Float32 CPU only; no quantisation/compilation/pruning | Done |
| All rounds retained (no outlier removal) | Done — slow rounds reported, not removed |
| Bootstrap with fixed seed and pairing preserved | Done — 10,000 resamples, seed 20261218 |
| Temporal dependence checked | Done — ACF and moving-block bootstrap |
| Unfavourable results reported | Done — Section 13 |
| Everything local; nothing committed or pushed | Done |

## 16. Deviations from the specification

1. **Precomputed-mask diagnostic.** This arm was added to Experiments C and E so that the gain can be split between the mask sigmoid and the mask multiply. It does not replace any required arm.
2. **Profiling without annotations.** Profiling was unannotated, by design (frozen protocol), to limit observer effects, so semantic attribution uses operator groups rather than named scopes.
3. **One failed analysis invocation.** The first invocation of `analyse_latency.py` received a wrong directory argument and stopped before writing anything. It was rerun with the correct argument and nothing else changed.
4. **Figure C revision.** Figure C was revised after visual inspection: the axis was bounded to 1e-12–1e-4 and exact zeros were included, because subnormal float32 probabilities produced differences near 1e-41 that compressed the informative range. The underlying data are unchanged.

## 17. Reproduction

From `studies/mask_folding/`, in the environment where the repository is installed (`scripts/mf_run.sh` points the scripts at the repository and disables bytecode; the benchmark sets a single thread itself). The checkpoints are committed; `verify_equivalence.py` also needs the processed data from `s3litenet prepare` and the predictions saved by `s3litenet run`:

```
bash scripts/mf_run.sh scripts/verify_equivalence.py
bash scripts/mf_run.sh scripts/benchmark_folded.py            # fresh process; nothing else running
bash scripts/mf_run.sh scripts/analyse_latency.py benchmark_<tag>
bash scripts/mf_run.sh scripts/profile_operators.py
bash scripts/mf_run.sh scripts/generate_figures.py
bash scripts/mf_run.sh scripts/build_report.py
```

Outputs:
- `results/` — CSV/JSON;
- `figures/` — PDF/SVG/PNG (only the PNGs are committed);
- `logs/` — `benchmark_<tag>/latency_per_round.csv` and `benchmark_info.json` are committed; raw per-call timings and per-record differences are not (`generate_figures.py` needs the latter, which `verify_equivalence.py` recreates).

Re-running the benchmark will give different absolute latencies; the paired contrasts are the quantities of interest.

## 18. Manuscript-ready summary

> As a post-hoc inference-only check, we algebraically folded the sigmoid feature masks of each trained S3LiteNet into the preceding affine layers (W′ = diag(σ(α))W, b′ = diag(σ(α))b). The folded form stores 295 rather than 313 inference coefficients and performs the same 222 dense multiply–accumulate operations. No model was retrained. Across the 20 trained checkpoints (four datasets, five seeds) and 2.61 million scored test records, no thresholded decision changed. Probability differences were at most 1.6 × 10⁻⁵, attributable to float32 rounding order. On the batch-one, single-thread CPU protocol of Section 4.6.1, folding reduced the median per-call latency from 49.6 to 42.9 µs (median paired reduction 6.7 µs, 95% CI 5.9–7.2; faster in 50/50 paired rounds). It remained 1.75× slower than the compact MLP (95% CI 1.73–1.79), closing about 26% of the gap. The residual cost lies in the element-wise SSA operators, whose dispatch overhead dominates at batch one. Mask folding is therefore a valid deployment simplification, but it does not change our conclusion that S3LiteNet is compact but not faster than conventional MLP baselines on the tested CPU.
