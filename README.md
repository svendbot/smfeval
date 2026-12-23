# smfeval: score the belief, not just the mean

[![PyPI](https://img.shields.io/pypi/v/smfeval)](https://pypi.org/project/smfeval/)
[![Python](https://img.shields.io/pypi/pyversions/smfeval)](https://pypi.org/project/smfeval/)
[![Tests](https://github.com/svendbot/smfeval/actions/workflows/test.yml/badge.svg)](https://github.com/svendbot/smfeval/actions/workflows/test.yml)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

A SLAM filter reports a pose *and* a covariance. APE/RPE check the pose.
smfeval checks whether the covariance is honest.

<p align="center">
  <img src="docs/img/fig_overconfidence.png"
       alt="FAST-LIO2 on Oxford Spires keble-college-02: the estimate tracks the reference track to 6 cm, but the filter's reported 90% region is millimetres wide, so the error is about 39x the reported bound"
       width="460">
</p>

*Illustration, not `smfeval` output. `smfeval` emits the text verdict below;
the figure shows what that verdict means geometrically.
[FAST-LIO2](https://github.com/hku-mars/fast_lio) on [Oxford Spires](https://github.com/ori-drs/oxford_spires_dataset/) `keble-college-02`. The estimate (blue) tracks the black track to **6 cm** APE,
which is an excellent APE, but the filter's reported 90% region is
**millimetres** wide, so the error is about **39x** the reported bound. The
black track the figure labels "ground truth" is the reference track `smfeval`
scores against. The heading rose is context only; the score is over
translation. The belief is wrong where the mean is right, and that per-pose gap
is what `smfeval` scores. (Data: Oxford Spires, CC BY-NC-SA 4.0.)*

## Try it now

`notebooks/figure1_verdict.ipynb` reproduces the headline verdict on one Oxford Spires sequence end
to end (install, fetch data, verdict, NEES-vs-reference plot).

## Install

```sh
pip install smfeval
```

The only dependencies are NumPy and SciPy (Python 3.10+).

## Score a filter

```
$ smfeval nees estimate.SQUARE reference.tum --ref-body-frame lidar
median NEES 985   (calibrated: 2.37)
covariance scale gap k = 416, ~20.4x too tight per axis
90% coverage: 0.000  (calibrated: 0.900)
```

FAST-LIO2 on Oxford Spires `christ-church-03`. See
`exporters/fast_lio2/VALIDATION.md` for the full reproduction. The hero figure
above shows a different Spires scene, `keble-college-02`.

> **No `.SQUARE` file?** smfeval needs a covariance for every pose, not just the
> poses, but it does not need the SQUARE format. If your filter outputs
> covariances, pass a plain TUM file plus a `--cov` sidecar. If it does not,
> [Your filter doesn't write SQUARE yet?](#your-filter-doesnt-write-square-yet)
> shows how to get them.

Under a calibrated belief the per-pose translation NEES has a known reference
median of 2.37 (NEES is the error measured in standard deviations, squared).
The scale gap **k = median NEES / 2.37** is the factor by which the published
covariance is too tight, so each axis is off by about a factor 20.
Here the filter's 90% credible ellipsoid never contains the reference. `smfeval
score` goes further. It says whether the gap is uniform or carried by a few
poses, and emits [structured diagnoses](#the-full-report).

## No reference? Run two filters and score them against each other

```
$ smfeval pair a.SQUARE b.SQUARE
matched 310 pose pairs, scored 310  (join 1.00, median gap 0.0 ms)
propriety caveat: an elevated NEES_pair means at least one of the two
filters is overconfident, not which one. With independent errors k
lower-bounds the scale gap of the worse filter; shared error lowers it.

pairwise median NEES 8.8   (calibrated: 2.37)
pairwise scale gap k >= 3.72, >=1.93x too tight per axis  (lower bound)
verdict: optimistic  (ANEES 10.2 vs chi2 interval [1.98, 4.22])
```

*FAST-LIO2 against Point-LIO, reproduced from
`tests/fixtures/regression/pair_smoke`.*

An elevated pairwise NEES certifies, with no reference consulted, that at least
one of the two filters is overconfident. Filter A is aligned to filter B
directly and the difference is scored under the summed covariances. With
independent errors `k` averages the two filters' own scale gaps, so it is a
lower bound on the *worse* one. It does not say which filter that is: an
overconfident B raises it just as an overconfident A does. Error the two
filters share cancels in the difference and only lowers it.

---

## Your filter doesn't write SQUARE yet?

smfeval needs your filter's per-pose covariance, not just its poses, but you do
not have to adopt the SQUARE format to provide it. Two on-ramps are documented
in `SQUARE_spec.md`.

- **Wide TUM**. Standard TUM pose columns plus the 21 row-major lower-triangle
  entries of the 6x6 tangent covariance (29 columns total).
- **Sidecar file**. Plain TUM poses plus `--cov cov.txt` with
  `timestamp c11 c21 c22 ... c66` rows.

```sh
smfeval nees est.tum ref.tum --cov est.cov --est-body-frame imu --ref-body-frame imu
```

Most filters compute a covariance internally and never publish it. For four
popular LiDAR-inertial filters the export already exists.
[`exporters/`](exporters/) carries the audited few-line diff that makes
**FAST-LIO2, Faster-LIO, Point-LIO, and I2EKF-LO** publish their belief, each
with its pinned upstream commit, a bag-to-SQUARE converter, and a validation run
on a named public sequence. Contributions follow the PR template, with
`smfeval validate --strict` as the mechanical gate.

## The full report

`smfeval score est.SQUARE ref.tum` produces the complete analysis.

```
=== smfeval scoring report ===

Synchronization
  Mode:                   nearest
  Pairs matched:          309 / 310
  Dropped:                1
  Timestamp gap (ms):     median 0.04, p95 7.57, p99 8.55
  Sync risk (v·Δt / σ):   median 0.0099, p95 1.6356, p99 1.7752
                          [warning] 91 pairs (29.4%) exceed risk 0.3

Alignment
  Gauge (declared):       se3
  Mode applied:           se3   (6 DoF)
  Fitted Δxyz:            (-27.8424, 24.9711, 5.6239) m
  Fit residual (m):       median 0.0094, p95 0.0262
                          6 DoF removed over 32 m of trajectory
  Fitted on:              the scored poses, which lowers their error slightly

Scores
  Translation CRPS:           mean 0.004 m   [95% CI 0.003, 0.006]   (n=309)
                              median 0.003, std 0.003, min 0.001, max 0.014
                              block length (Politis–White): 24.5
  Energy score:               mean 0.009 m   [95% CI 0.006, 0.011]   (n=309)
                              median 0.006, std 0.006, min 0.002, max 0.028
                              block length (Politis–White): 24.6
  Log score (translation):    mean -8.136   [95% CI -10.730, -5.252]   (n=309)
                              median -10.978, std 6.843, min -13.696, max 18.353
                              block length (Politis–White): 24.4
  Interval score:             mean 0.057   [95% CI 0.021, 0.096]   (n=309)
                              median 0.011, std 0.093, min 0.008, max 0.397
                              block length (Politis–White): 24.3

Calibration
  90% Mahalanobis coverage:  57.3%     (nominal 90.0%)
  Coverage test (binomial): p = 0.002  (n=309, effective 15)  [warning] possible miscalibration
  Translation z-score:    mean 1.61, std 1.00   (calibrated: 0.92, 0.39)

Diagnoses
  [warning] translation_overconfident
      The error is larger than the stated covariance allows. This does not say why.
      · 90% ellipsoid holds 57.3% of the reference poses (p = 0.0022, 15 effective poses)
      → The excess is uneven: the mean NEES is 1.6x what one scale factor would give. Look at when the NEES is high (per_pose in the JSON report). Scaling every covariance would leave the other poses under-confident.
      → Timestamp gaps may explain part of this: see sync_risk.
      → Add --calibration --rpe-window 0.1 to see whether the excess is already there between neighbouring poses.
  [warning] sync_risk
      Timestamp gaps add position error that the belief does not cover, which looks like over-confidence.
      · 29.4% of pairs moved more than 0.3 stated sigma during their timestamp gap
      → Re-score with --sync=interpolate_ref. It removes the gaps, but not a constant clock offset.
  [info] alignment_uncertain
      The alignment is not well determined compared with the stated covariance, and the scores treat it as exact.
      · alignment error is about 0.62 stated sigma per axis
      → Do not lean on a verdict close to its threshold. A longer run determines the alignment better.
```

*Point-LIO on Oxford Spires `christ-church-03`, reproduced from
`tests/fixtures/regression/real_point_lio`. The report is built from:*

- synchronization and alignment diagnostics;
- translation proper scoring rules (CRPS, energy score, Gaussian log score with
  its exact calibration/sharpness split, interval score), each with a
  stationary-bootstrap confidence interval;
- ellipsoidal coverage with a binomial test on the effective sample size, and relative position error with a one-sided calibration
  check (`--rpe-window`, `--calibration`);
- track-frame bias/variance attribution;
- diagnoses: what was measured, and what is worth checking.

Only translation is scored, not orientation: a proper score on SO(3) needs a
belief density whose normaliser is intractable for the natural rotation
families, so rotation is left to future work (see
[**docs/metrics.rst**](docs/metrics.rst)).

`smfeval score --json` prints the structured report to stdout, and `--json-out`
writes it to a file. Both follow [`docs/report.schema.json`](docs/report.schema.json).
`scores` holds the summary of each score, and `per_pose` the score, NEES, and
position error of every pose: `pandas.DataFrame(report["per_pose"])`.

Why several scores? Each proper rule touches a different part of the predictive
translation distribution (bulk shape, tails, a chosen coverage level), so
no single number suffices. [**docs/metrics.rst**](docs/metrics.rst) explains
every metric and how to read it. `SQUARE_spec.md` documents the format and
conventions.

## Commands

| Verb | What it does |
|---|---|
| `smfeval nees est ref` | three-line calibration verdict (median NEES, scale gap k, coverage) |
| `smfeval pair a b` | no-reference pairwise verdict (lower bound on the worse filter's gap) |
| `smfeval score est ref` | full scoring report (`--json`/`--json-out` for machines) |
| `smfeval validate file` | header/row sanity checks (`--strict` is the exporter gate) |

## Development

```sh
uv sync && uv run pytest
```

Dependency versions are pinned in `uv.lock`, which CI installs with `--locked`.

That is enough to run the tests. The repo also ships a Nix dev shell
(`nix develop`, or `direnv allow` for the `.envrc`) which additionally pins the
`ruff` and `pyright` that CI runs, so lint and typecheck results match locally.

The full gate, as CI runs it — from inside the dev shell, which supplies the
pinned `ruff` and `pyright`:

```sh
uv run pytest                             # 3.10 and 3.12 in CI
uv run pytest -m slow                     # false-alarm simulations, 3.12 in CI
ruff check smfeval tests scripts
ruff format --check smfeval tests scripts
make typecheck                            # pyright
make docs                                 # sphinx, warnings are errors
uv run python scripts/check_exporters.py  # exporters/ layout
```

Without the dev shell, run the lint and typecheck steps at the versions
`.github/workflows/test.yml` pins (`uvx ruff@<RUFF_VERSION>`, `uvx
pyright@<PYRIGHT_VERSION>`) — that file is the only place the versions appear,
and a `pins` CI job asserts they still match what `flake.nix` installs, so a
`nix flake update` that moves either one fails until the pins follow it.

Docs live under [`docs/`](docs/index.rst). The test suite includes
property-based invariants (hypothesis), seeded Monte Carlo power tests of the
verdict machinery itself (`tests/test_power.py`), and golden reports scored
against real Oxford Spires excerpts (`tests/fixtures/regression/`). After an
intentional change to report output, regenerate the goldens with
`UPDATE_FIXTURES=1 uv run pytest tests/test_regression.py` and review the diff.

## Citation

If you use smfeval, please cite the accompanying paper. GitHub's **Cite this
repository** button reads [`CITATION.cff`](CITATION.cff).

> Rønning, O., Saqib, U., and Wąsowski, A. *You Should Be Properly Scoring Your
> Odometry.* arXiv:2609.25900, 2026. https://arxiv.org/abs/2609.25900

```bibtex
@misc{ronning2026properly,
  title         = {You Should Be Properly Scoring Your Odometry},
  author        = {R{\o}nning, Ola and Saqib, Usama and W{\k{a}}sowski, Andrzej},
  year          = {2026},
  eprint        = {2609.25900},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  doi           = {10.48550/arXiv.2609.25900},
  url           = {https://arxiv.org/abs/2609.25900}
}
```

## Provenance

smfeval grew out of a case study of uncertainty calibration in
LiDAR-inertial odometry. The trajectory data used in fixtures and the notebook
derives from the
[Oxford Spires Dataset](https://dynamic.robots.ox.ac.uk/datasets/oxford-spires/)
(CC BY-NC-SA 4.0; see the data license notes in those directories).
