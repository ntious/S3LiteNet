# Methods → code

Each method described in the paper and where it is implemented. All settings live in `configs/`. No
result in `results/` is entered by hand.

## Model (Section 3)

| Paper | Code |
|---|---|
| Adaptive Sparse Block: linear → global learned mask σ(α) → SSA (Eqs. 6–8) | `models/s3litenet.py::AdaptiveSparseBlock` |
| Thresholded mask m* = 1[σ(α) ≥ τ] (Eq. 9) | `AdaptiveSparseBlock.hard_mask`, `forward(x, hard_masks=True)` |
| Mask regulariser R = Σ m (Eq. 10) | `S3LiteNet.sparsity_loss`, weighted by `reg_scale` in `training.py` |
| Self-Shaping Activation f(z) = σ(wz+b)·z + β·σ(z) (Eqs. 11–12) | `SelfShapingActivation` |
| Canonical 12 → 12 → 6 → 1 network: 313 parameters, 222 dense linear MACs | `S3LiteNet`; checked in `tests/test_model.py` |
| Three forward paths (training / clean evaluation / thresholded) | `S3LiteNet.forward`; every predictive metric uses the clean soft-mask path |
| Ablations: No-ASB (Linear+ReLU), No-SSA (mask kept, ReLU) | `build_torch_model("s3litenet_no_asb" / "s3litenet_no_ssa")` |
| Improved variant S3LiteNet+ (learnable per-feature input companding, 325 parameters), reported separately | `S3LiteNetPlus`, `LearnableCompanding` |

## Data (Section 4.1)

See [DATA.md](DATA.md) and `data.py::prepare`.

## Baselines and hyperparameter selection (Sections 4.2–4.3)

- **Search spaces:** `configs/search_spaces.yaml`. Selected values: `configs/selected/<model>.yaml`.
  Trial histories: `results/tuning/<model>_trials.csv`.
- **Tuning protocol:** Optuna TPE (sampler seed 42) with a median pruner (10 start-up trials), 40 trials per
  family. The objective is validation AUROC on UNSW-NB15. The selected values are then frozen for every
  dataset and seed.
- **Dense baselines:** one ReLU MLP class (`models/baselines.py::MLP`). The three variants differ only in
  their trainable-parameter cap:

  | Baseline | Parameter cap |
  |---|---|
  | MLP | ≤ 5,000 |
  | Compact MLP | ≤ 1,000 |
  | Parameter-matched MLP | ≤ 400 |

  Widths are searched over a grid. Only combinations that satisfy the cap are offered to the sampler
  (`tuning.py::feasible_widths`).
- **S3LiteNet:** the architecture stays at the canonical 12 → 12 → 6. Only the learning rate, weight decay,
  batch size, dropout and `reg_scale` are tuned. The ablations reuse S3LiteNet's values.
- **TabNet:** `pytorch-tabnet`'s network, trained with the same BCE loop, with at most 50,000 parameters.
- **LightGBM:** `subsample_freq=1`, so row subsampling takes effect.

## Training (Sections 3.7, 4.4)

`training.py::train_torch`:

- **Optimiser and loss:** Adam, with BCE-with-logits and positive-class weight w+ = N_benign / N_anomaly
  computed from the training split.
- **Regulariser:** the model's sparsity term is added when present.
- **Stopping:** at most 12 epochs, with early stopping on validation loss (patience 4). The checkpoint with
  the lowest validation loss is restored.
- **Seeding:** Python, NumPy and PyTorch are seeded, deterministic kernels are used, and batch order is
  seeded.
- **LightGBM:** `scale_pos_weight = w+`, so every model uses the same class weighting.

Seeds 13, 21, 42, 87 and 101 are used for every model and dataset.

## Threshold and metrics (Sections 4.5–4.6)

- **Decision threshold:** `evaluation.py::select_threshold` picks the threshold that maximises validation
  F1 over {0.01, …, 0.99}; ties go to the first maximiser. The same rule applies to every model, LightGBM
  included.
- **Test metrics:** `metrics()` computes AUROC, AUPRC (average precision), F1 and Brier score, plus the
  confusion counts.
- **Calibration:** `calibration()` reports ECE and MCE over 15 equal-width bins, and the calibration slope
  and intercept from a logistic regression of y on logit(p). No recalibration is applied.

## Efficiency (Section 4.6.1)

- **Static measures:** `efficiency.py` reports trainable parameters and dense linear MACs per record, the
  latter from forward hooks on `nn.Linear` (biases, activations and masks are excluded). It also reports the
  serialised state-dict size.
- **Batch-one host-CPU forward-call latency:** measured on the five UNSW-NB15 checkpoints of each model.
  - CPU, float32, eval mode and `torch.inference_mode()`, with one intra-op and one inter-op thread.
  - Every model receives the same preloaded sequence of 1 × 12 inputs.
  - 10 rounds per checkpoint. Each round runs `gc.collect()`, 100 warm-up calls and 1,000 individually
    timed calls. Model order is randomised within every (seed, round) block and saved.
  - The timed interval covers the forward call through the returned logit only.
  - S3LiteNet is timed on the soft-mask path that produced its scores. The thresholded-mask path and INT8
    models are separate, labelled arms.
  - LightGBM `predict` is a separate interface group.
  - The timed logits are checked against the scored probabilities (`timed_vs_scored_max_abs_prob_diff`).

## Degradation (Section 4.7)

`degradation.py` applies three perturbations to the scaled test features:

| Perturbation | Severities |
|---|---|
| Missingness (values set to 0) | r ∈ {0, .05, .10, .20, .30} |
| Additive Gaussian noise | σ ∈ {0, .01, .02, .05, .10} |
| Multiplicative jitter | ε ∈ {0, .02, .05, .10} |

- **Scope:** every model, dataset and seed, on the full test split. No clamping is applied, and the clean
  validation-selected threshold is reused at every severity.
- **Shared draws:** the random draws depend only on (dataset, seed, perturbation, severity), so all models
  see the same corrupted inputs.
- **Summaries:** the decrease at maximum severity, the minimum observed value, and the normalised area under
  the performance–severity curve.

## Statistics and ablations (Sections 4.8–4.9)

`stats.py` and `report.py`:

- **Five-seed summaries:** mean, sample SD, t-based 95% CI, median and IQR.
- **Paired tests:** S3LiteNet against each comparator, matched by seed: paired t-test and exact Wilcoxon
  signed-rank test, each Holm-corrected within a dataset across comparators × metrics. With five pairs, the
  smallest attainable two-sided exact Wilcoxon p-value is 0.0625.
- **Bootstrap:** 2,000 class-stratified test resamples per seed, shared across models, with thresholds
  fixed. Percentile intervals are given for each model and for the paired difference.
- **Secondary analyses:**
  - thresholded-mask evaluation, with τ and the decision threshold both chosen on validation data;
  - metrics on test rows whose feature vector does not occur in training;
  - dynamic INT8 quantisation of the linear layers.

## Supplementary analyses (post hoc)

`s3litenet supplementary` (`supplementary.py`, settings frozen in `configs/supplementary.yaml`) runs three analyses
that were specified after the primary results were known. They read the committed checkpoints, saved metrics and
processed data, retrain nothing, and write only to `results/supplementary/`. The published tables are not changed.

- **Seed sensitivity** (`--only seed_sensitivity`):
  - covers every paired contrast in `results/tables` (S3LiteNet − comparator for the baselines, ablations and
    variant), with Holm correction within dataset × family as in the published tables;
  - reports how many of the five seeds favour S3LiteNet and whether the sign is the same in all five;
  - also reports whether the t-based 95% CI excludes zero, and the paired-t and exact Wilcoxon p-values. With five
    seeds the exact Wilcoxon p cannot fall below 0.0625, so no Wilcoxon result can reach 0.05.
- **Train/test feature-vector overlap** (`--only overlap`):
  - exact overlap is found by comparing the raw bytes of each float32 12-feature row, and is checked against
    `report.novel_test_mask`;
  - for overlapping test rows, it counts rows whose vector carries both labels in training, and rows whose
    training occurrences carry only the opposite label;
  - it gives five-seed metrics on full, overlapping and unseen test rows for every model;
  - only aggregate counts are written; no keys or row identifiers.
- **Mask folding** (`--only folding`, `models/folding.py`):
  - `fold()` rewrites each trained S3LiteNet as W′ = diag(σ(α))W, b′ = diag(σ(α))b, with no mask at run time:
    313 → 295 stored coefficients, dense linear MACs unchanged at 222. This is an inference-only algebraic rewrite,
    not a new or pruned model.
  - `precompute()` is a diagnostic that stores σ(α) but still multiplies by it.
  - For every checkpoint, the analysis reports:
    - structural checks;
    - logit and probability differences and exceedance counts;
    - `allclose` at the frozen tolerances;
    - changed decisions at the saved threshold;
    - metric differences on the full and unseen test rows;
    - a float64 check of the identity.
  - Scoring is single-threaded, as in `run`: multi-threaded BLAS changes the float32 rounding of the folded
    logits and hence the exceedance counts.
### Post-hoc timing and resource studies (`studies/`)

The timing, profiling and memory analyses reported as supplementary are kept with their scripts, frozen protocols,
per-round data and reports in `studies/` (see `studies/README.md`):

- `studies/extended/`:
  - rescoring of all 180 fits;
  - leave-one-seed-out sensitivity;
  - Pareto fronts;
  - operator profiling;
  - the ablation timing session;
  - the batch-size × thread-count sweep (Fig. 8);
  - process memory.
- `studies/mask_folding/`:
  - the batch-one folding timing session;
  - the paired savings and the gap to the MLPs.

Each timing session interleaves its arms within (seed, round) blocks and is analysed as paired within-block
contrasts. Absolute microseconds are therefore comparable only within one session.
