# Changelog

## Unreleased

### Fixed

- `pair` no longer claims to bound filter A's miscalibration. An understated
  covariance in B raises the pairwise NEES rather than lowering it, so an
  honest A was reported overconfident against a tight B. The statistic bounds
  the worse of the two filters; the caveat, help, and docs now say so.
- `pair` aligns over the wider of the two declared gauges instead of always
  SE(3). Two honest filters differing by a `sim3` scale read as k = 932.
- CRPS, the energy score, sync risk, and the `--rpe-window` metrics use the
  world-frame position covariance. They compared world-frame errors with the
  raw tangent block, so an honest anisotropic belief scored a windowed ANEES
  of 100 (instead of 3) after a 90 degree turn. `--consume-ref-cov` maps the
  reference covariance onto the left tangent for `left_perturbation` input.
- The four exporters rotate the filters' world-frame position covariance into
  the body frame that `right_perturbation` declares. FAST-LIO2 on
  christ-church-03 moves from k = 441 to 416. **SQUARE files written by the
  earlier converters are mislabelled and must be exported again.**
- Aligning a `left_perturbation` belief over `sim3` scaled its lever-arm term
  as well as its translation block. An honest filter read as ANEES 8.7 at
  scale 0.5 and 1.6 at scale 2, instead of 3.
- NEES, coverage, the log score, and `pair` give a `left_perturbation` belief
  the same score as the same belief written as `right_perturbation`. They used
  the raw left block, which grows with the distance to the world origin: an
  honest filter in map coordinates read as ANEES 40 instead of 3 after
  alignment. Scores of `right_perturbation` files do not change.
- Relative windows (`--rpe-window`) longer than five poses count the overlap
  between windows in `n_eff`. An honest filter was called miscalibrated 12% of
  the time at alpha = 0.05. The ANEES does not change, only its interval and
  verdict.
- Non-finite poses, zero-norm quaternions, and an `ensemble_se3` reference are
  reported as errors, not tracebacks.
- `score` works on `ensemble_se3` files. It raised `AttributeError` on every
  one, because alignment needs a point estimate and particles have none; it is
  now fitted to the weighted mean position.
- Particle weights reach every ensemble score. CRPS, energy, interval, and
  coverage treated all particles as equally likely.
- ANEES intervals and the coverage p-value use the effective sample size
  (n over the autocorrelation time). Honest errors with lag-1 correlation 0.9
  were called miscalibrated 50% of the time at alpha = 0.05.
- `--n_to_align N` scores only the poses after the first N, as documented. It
  still scored the poses it had fitted.
- `--sync=interpolate_ref` drops estimates inside reference gaps longer than
  2.2 kernel length scales. The GP had reverted to its prior there and the
  poses were scored against a fabricated reference, up to metres off.
- The z-score line prints its calibrated values (0.92, 0.39) instead of
  labelling every calibrated filter "(under-confident)".
- `score --json` prints a single JSON document under `--rpe-window`,
  `--calibration`, and `--student-t`; the first and last are now in the report.
- Poses whose covariance is not positive definite are left out of every score
  alike and counted in the output; if none is usable the verb fails. Matrices
  with two negative eigenvalues no longer pass as positive definite.
- Malformed conventions in covariance files, body-frame transforms, and ESS files are
  reported as errors, not tracebacks. `--cov` with an estimate that already
  carries covariances is rejected instead of ignored.
- Scoring now uses the residual in the perturbation convention the header
  declares. Every scoring rule previously assumed `right_perturbation` and
  scored `log(T_est^-1 T_ref)` against a `left_perturbation` covariance, which
  inflates the NEES by the adjoint mismatch: an exactly calibrated
  `left_perturbation` filter reported median NEES 39 against a calibrated 2.37,
  i.e. "17x too tight per axis". Affects `nees`, `pair`, the log score, and the
  calibration split.
- Sync risk is `nan`, not `inf`, where a step has no predictive sigma (a
  deterministic estimate, a degenerate zero covariance). Reporting `inf` made
  `np.quantile` emit a numpy RuntimeWarning, printed `median inf / p95 n/a`,
  and counted every pair as exceeding the threshold — so every deterministic
  trajectory drew a "100.0% of pairs exceed sync risk" warning, diagnosis, and
  recommendation regardless of how well its timestamps matched.
- Ensemble weights in the sync-risk sigma are read using the header's
  `WEIGHT_FORMAT` instead of guessing from the sign of the values. All-positive
  unnormalized log weights were silently misread as linear.
- `--ess-inflate` and `--consume-ref-cov` now reach the `--rpe-window` relative
  CRPS table. It was computed on the unadjusted steps, so a single report could
  show a windowed calibration on inflated Sigma beside a relative CRPS on
  un-inflated Sigma with nothing marking the difference.
- The per-axis scale factor is no longer inverted for an under-confident
  filter. `sqrt(k)` is right only when the covariance is too tight; too loose
  it is `1/sqrt(k)`, so k = 0.25 now reads "~2x too loose per axis" instead of
  "~0.5x".
- The report no longer gives advice that its data do not support. On simulated
  honest filters or known faults:
  - It recommended `--n_to_align` on short runs, where a short prefix made
    honest filters read as over-confident 99-100% of the time. It now estimates
    the alignment error and warns when a prefix is too short.
  - It called a covariance of the wrong size "heavy-tailed errors", from
    `--student-t` and from the ANEES. A scale-free test now separates the two.
  - It called slow drift a systematic bias in up to 63% of short runs. The bias
    must now exceed its sampling noise.
  - It ruled out sync error, blamed the accelerometer, and advised on process
    noise without measuring any of them.

### Removed

- `ensemble_diagnostics()` and `sync_risk()` no longer take the weight format
  and normalization: `EnsembleStep` carries `weight_format` and exposes
  `probabilities` and `n_eff`. `steps.log_normalized_weights` is gone.
- The PIT/KS calibration check. The report's `calibration` section now carries
  `coverage_p` (exact two-sided binomial test of the ellipsoidal hit rate
  against the nominal level) and `n_coverage` in place of `ks_p_translation`;
  `calibrate()` no longer takes `n_samples` or `rng`.
- Relative CRPS: `relative_translation_crps`, and its table under
  `--rpe-window`. A filter states no belief about the motion between two poses,
  and the sum of the marginals used in its place rewarded over-confidence.
  `--rpe-window` now prints the relative position error, for every
  representation, and with `--calibration` still runs the one-sided NEES check.
- The `horizon_accumulation` diagnosis. It fired on every simulated honest
  filter, because the ANEES of summed marginals grows with the window anyway.

### Changed

- The format is SQUARE/0.4 and older files are rejected, which keeps out the
  mislabelled files of the old exporters. The rows are those of 0.3.
  `scripts/convert_square_03.py` detects and corrects those files.
- `TIMESTAMP_UNIT` accepts seconds, milliseconds, microseconds, and nanoseconds.
  The reader converts to seconds.
- Removed the header fields `ROTATION_PARAM` (it had one allowed value),
  `WEIGHTS_NORMALIZED`, `PARTICLE_COUNT_HINT`, and `ALGORITHM_VERSION` (never
  used), and `WEIGHTED` (the number of columns shows it). `WEIGHT_FORMAT` is given only if the
  particles have weights.
- Renamed the values of `REPRESENTATION`: `gaussian_se3` is now `gaussian`,
  `ensemble_se3` is `particles`, and `deterministic` is `poses_only`. The old
  ending suggested a link to the `GAUGE` value `se3`.
- Renamed the header field `GAUGE` to `GAUGE_FREEDOM`, and its values to say what
  the system chose freely: `fixed` is now `none`, `gravity_yaw` is `position_yaw`,
  `se3` is `position_orientation`, and `sim3` is `position_orientation_scale`. The
  option `--gauge` is now `--gauge-freedom`, and `--align` takes the same values. In
  the JSON report, `declared_gauge` is now `gauge_freedom`.
- In the library, `Gauge` is now `GaugeFreedom`, and `fit_alignment` takes one.
  `align_mode_for_gauge` is gone, and `align_mode_for_pair` is
  `wider_gauge_freedom`.
- The exporters write the name of the filter as `ALGORITHM`, without `_belief`.
- `load_cov_sidecar` is now `load_covariance_file`, and `load_tum_with_sidecar`
  is `load_tum_with_covariance_file`.
- Rewrote the format specification, the documentation, and the help text. The
  text report writes out names instead of symbols.
- The report's "Recommendations" and "Diagnoses" are one list, `diagnoses`; the
  JSON key `recommendations` is gone. New modes `alignment_uncertain` and
  `unusable_beliefs`. `smfeval.report.recommendations` is removed.
- `calibration` gains `k`, `tail_ratio`, and `heavy_tailed`; `alignment` gains
  `sigma_m` and `sigma_ratio`; `bias_variance` rows gain `bias_p`; `student_t`
  gains `heavy_tailed`.
- `score --json` includes the scores of every pose under `per_pose`, with the
  timestamp, position error, and NEES.
- The windowed NEES verdict is `optimistic` or `inconclusive`. An honest filter
  reads low there, so `consistent` and `conservative` meant nothing.
- Report schema version 2.0 -> 3.0: `calibration.ks_p_translation` removed,
  `calibration.coverage_p` / `calibration.n_coverage` added, and `sync.risk_n`
  (pairs with a defined sync risk) added. Also new: top-level `poses`,
  `rpe`, and `student_t`, and `n_eff` beside every significance test. Sync-risk excess fractions are now
  reported over `risk_n` rather than `n_matched`.
- The `nees` / `pair` verdict dict gains `scale_direction` ("too tight" /
  "too loose" / "undefined"), derived from k rather than from the ANEES word so
  it can never contradict the factor beside it. `per_axis_factor` is now a
  magnitude >= 1 in both directions.
- Readers reject decreasing timestamps and a `FORMAT` other than the current
  one. `validate --strict` also fails empty
  files, non-unit quaternions, and unusable ensemble rows.
- `uv.lock` is committed and CI installs from it; publishing runs the full test
  workflow first.
- Regression goldens store floats rounded to 12 significant digits, so
  `UPDATE_FIXTURES=1` is a no-op on a machine whose BLAS sums in a different
  order instead of rewriting the last digit or two. The digits dropped were
  never read: the comparison tolerance is 1e-6.

## 0.4.0 - 2026-06-21

Everything needed to score a filter's own belief against reference.
Scoring is on the **translation** marginal; orientation is left to future
work, since a proper score on SO(3) needs a belief density whose normaliser
is intractable for the natural rotation families (the full argument is in a
forthcoming paper).

### New verbs

- `smfeval nees est ref`. Three-line calibration verdict (median NEES
  against the chi-squared median 2.37, the covariance scale gap
  `k = median NEES / 2.37` with sqrt(k) per axis, and a nominal-coverage check).
- `smfeval pair a b`. No-reference calibration. Scores two filters against
  each other (A is aligned to B, and the difference is scored under the summed covariances). An
  elevated pairwise NEES certifies overconfidence with no reference
  consulted, and the statistic lower-bounds the miscalibration (propriety
  caveat printed with every verdict). Verified exact against an independent
  audit implementation.
- `smfeval validate --strict`. Mechanical exporter gate (per-row covariance
  SPD, plausible magnitude, not degenerate-zero, finite poses).

### On-ramps

- TUM files with covariances can be scored. TUM (29 columns, pose
  plus lower-triangle covariance, SQUARE packing) or plain TUM with a
  `--cov` covariance file. Conventions are declared by flags and echoed.
- `exporters/`, the four audited belief exporters (FAST-LIO2, Faster-LIO,
  Point-LIO, I2EKF-LO). Each carries the diff, the pinned upstream commit, a
  bag-to-SQUARE converter, and a validation run. All declare GAUGE se3, so the
  verdict fits a full SE(3) alignment before scoring.
- Colab notebook (`notebooks/figure1_verdict.ipynb`) reproducing the
  headline verdict on an Oxford Spires sequence end to end.

### Scoring

- Short-window relative translation CRPS and windowed NEES calibration
  (`--rpe-window`). Restores sensitivity to local covariance calibration that
  absolute-pose CRPS loses in the overconfident regime.
- Exact translation log-score calibration/sharpness split with a two-sided
  ANEES verdict (`--calibration`).
- Track-frame bias/variance decomposition (along/cross/vertical) and
  structured failure-mode diagnoses with recommended actions.
- Student-t belief-transform intervention (`--student-t`), per-scan ESS
  covariance inflation (`--ess-inflate`), reference-covariance folding
  (`--consume-ref-cov`).
- Fixed catastrophic cancellation in the SE(3) V-jacobian small-angle
  branch (exp/log round-trip error 5e-9 to <5e-15).

### Reports

- `smfeval score --json` prints the structured report to stdout; `--json-out`
  writes it to a file. Both follow `docs/report.schema.json` (schema_version 2.0).
- `docs/metrics.rst` and its sub-pages (proper scores, calibration, alignment,
  diagnostics) explain how to read each metric, equation-first.

### Testing

- Property-based invariant tests (hypothesis) across packing, CRPS,
  NEES frame invariance, pairing, alignment, and summaries.
- Seeded Monte Carlo power tests of the verdict machinery: ANEES
  false-positive rate at nominal alpha, power against covariance
  understatement, pairwise dilution laws, coverage separation.
- Real-data regression fixtures from Oxford Spires christ-church-03
  (CC BY-NC-SA 4.0, attributed), including a no-reference pair scenario.
- CI test, lint, and type-check (pyright) workflow, the latter covering
  the library, tests, and notebooks (previously only tag-publish existed).

### Packaging

- Package renamed `src` to `smfeval` (a PyPI wheel must not install a
  top-level `src`).
- Version 0.4.0 follows 0.3.0 directly; the distributional-reference
  work formerly tagged 0.4 in planning docs is renumbered to 0.5
  (`plans/0.5-distributional-ref.md`).
- Dropped unused dev dependencies (pandas, natsort, colorama, pygments,
  brotli).

## 0.3.0

Closed-form Gaussian CRPS, adaptive SO(3) CRPS with jackknife SE,
tangent-Gaussian validity diagnostic.
