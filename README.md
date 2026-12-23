# smfeval: score the belief, not just the mean

[![PyPI](https://img.shields.io/pypi/v/smfeval)](https://pypi.org/project/smfeval/)
[![Python](https://img.shields.io/pypi/pyversions/smfeval)](https://pypi.org/project/smfeval/)
[![Tests](https://github.com/svendbot/smfeval/actions/workflows/test.yml/badge.svg)](https://github.com/svendbot/smfeval/actions/workflows/test.yml)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

A SLAM filter reports a pose and a covariance. The usual trajectory errors, APE and
RPE, only check the pose. smfeval checks whether the covariance matches the actual
error.

<p align="center">
  <img src="docs/img/fig_overconfidence.png"
       alt="FAST-LIO2 on Oxford Spires keble-college-02: the estimate tracks the reference track to 6 cm, but the filter's reported 90% region is millimetres wide, so the error is about 39x the reported bound"
       width="460">
</p>

The figure shows [FAST-LIO2](https://github.com/hku-mars/fast_lio) on the
`keble-college-02` sequence of
[Oxford Spires](https://github.com/ori-drs/oxford_spires_dataset/). The estimate
(blue) is within 6 cm of the reference (black), which is very accurate. But the
filter states a 90% region that is only millimetres wide, so the error is about 39
times larger than the filter claims. smfeval measures this difference. The figure is
an illustration; smfeval itself prints text. (Data: Oxford Spires, CC BY-NC-SA 4.0.)

## Try it now

`notebooks/figure1_verdict.ipynb` installs smfeval, downloads one Oxford Spires
sequence, and scores FAST-LIO2 on it.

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

This is FAST-LIO2 on the Oxford Spires sequence `christ-church-03`. To reproduce it,
see `exporters/fast_lio2/VALIDATION.md`.

- **NEES** (normalized estimation error squared) is the squared error measured in
  the standard deviations that the filter states. If the covariance is right, the
  median is 2.37.
- **k** is the median NEES divided by 2.37: the factor by which the covariance is
  too small. Here it is 416, so each axis is off by a factor of about 20.
- **Coverage** is how often the reference lies inside the filter's 90% region. It
  should be 90%, and here it is never.

`smfeval score` gives more detail: whether all poses are affected or only some, and
[what is worth checking](#the-full-report).

smfeval needs a covariance for every pose. It reads them from a `.SQUARE` file or
from a TUM file with covariances; see
[Getting covariances out of your filter](#getting-covariances-out-of-your-filter).

## Without a reference: compare two filters

```
$ smfeval pair a.SQUARE b.SQUARE
matched 310 pose pairs, scored 310  (join 1.00, median gap 0.0 ms)
note: a high value means that at least one of the two filters is
overconfident, but not which one. If their errors are independent, the
worse filter is off by at least the factor k. Errors that both filters
make lower the value.

pairwise median NEES 8.8   (calibrated: 2.37)
pairwise scale gap k >= 3.72, >=1.93x too tight per axis  (lower bound)
verdict: optimistic  (ANEES 10.2 vs chi2 interval [1.98, 4.22])
```

This compares FAST-LIO2 with Point-LIO, using the files in
`tests/fixtures/regression/pair_smoke`.

smfeval aligns filter A to filter B and checks whether their difference is larger
than both covariances together allow. If it is, at least one of the two filters is
overconfident, but the result does not say which. Errors that both filters make do
not show up in the difference, so a normal result does not prove that either filter
is calibrated.

## Getting covariances out of your filter

If your filter already writes covariances, you do not have to change its output
format. smfeval reads a TUM file in two forms:

- the 21 covariance entries after the 8 TUM columns of each row, or
- an unchanged TUM file and a separate file with the covariances:

```sh
smfeval nees est.tum ref.tum --cov est.cov --est-body-frame imu --ref-body-frame imu
```

[`docs/input_files.rst`](docs/input_files.rst) explains both forms, and
[`SQUARE_spec.md`](SQUARE_spec.md) specifies the SQUARE format.

Most filters compute a covariance but do not publish it.
[`exporters/`](exporters/) has the changes that make FAST-LIO2, Faster-LIO,
Point-LIO, and I2EKF-LO publish theirs, with a script that converts the recording to
a SQUARE file. To add another filter, see
[`exporters/README.md`](exporters/README.md).

## The full report

`smfeval score est.SQUARE ref.tum` prints every score and check:

```
=== smfeval scoring report ===

Synchronization
  Mode:                   nearest
  Pairs matched:          309 / 310
  Dropped:                1
  Timestamp gap (ms):     median 0.04, p95 7.57, p99 8.55
  Sync risk:              median 0.0099, p95 1.6356, p99 1.7752
                          (distance moved during the gap, in stated sigma)
                          [warning] 91 pairs (29.4%) exceed risk 0.3

Alignment
  Gauge freedom:          position_orientation
  Mode applied:           position_orientation   (6 degrees of freedom)
  Fitted translation:     (-27.8424, 24.9711, 5.6239) m
  Fit residual (m):       median 0.0094, p95 0.0262
                          fitted over 32 m of trajectory
  Fitted on:              the scored poses, which lowers their error slightly

Scores
  Translation CRPS:           mean 0.004 m   [95% CI 0.003, 0.006]   (n=309)
                              median 0.003, std 0.003, min 0.001, max 0.014
                              block length (Politis-White): 24.5
  Energy score:               mean 0.009 m   [95% CI 0.006, 0.011]   (n=309)
                              median 0.006, std 0.006, min 0.002, max 0.028
                              block length (Politis-White): 24.6
  Log score (translation):    mean -8.136   [95% CI -10.730, -5.252]   (n=309)
                              median -10.978, std 6.843, min -13.696, max 18.353
                              block length (Politis-White): 24.4
  Interval score:             mean 0.057   [95% CI 0.021, 0.096]   (n=309)
                              median 0.011, std 0.093, min 0.008, max 0.397
                              block length (Politis-White): 24.3

Calibration
  90% Mahalanobis coverage:  57.3%     (nominal 90.0%)
  Coverage test (binomial): p = 0.002  (n=309, effective 15)  [warning] possible miscalibration
  Translation z-score:    mean 1.61, std 1.00   (calibrated: 0.92, 0.39)

Diagnoses
  [warning] translation_overconfident
      The error is larger than the stated covariance allows. This does not say why.
      Measured: 90% ellipsoid holds 57.3% of the reference poses (p = 0.0022, 15 effective poses).
      Advice: The excess is uneven: the mean NEES is 1.6x what one scale factor would give. Look at when the NEES is high (per_pose in the JSON report). Scaling every covariance would leave the other poses under-confident.
      Advice: Timestamp gaps may explain part of this: see sync_risk.
      Advice: Add --calibration --rpe-window 0.1 to see whether the excess is already there between neighbouring poses.
  [warning] sync_risk
      Timestamp gaps add position error that the belief does not cover, which looks like over-confidence.
      Measured: 29.4% of pairs moved more than 0.3 stated sigma during their timestamp gap.
      Advice: Re-score with --sync=interpolate_ref. It removes the gaps, but not a constant clock offset.
  [info] alignment_uncertain
      The alignment is not well determined compared with the stated covariance, and the scores treat it as exact.
      Measured: alignment error is about 0.62 stated sigma per axis.
      Advice: Do not lean on a verdict close to its threshold. A longer run determines the alignment better.
```

This is Point-LIO on `christ-church-03`, using the files in
`tests/fixtures/regression/real_point_lio`. The report has these parts:

- **Synchronization** and **Alignment**: how poses were matched to the reference, and
  the transform that was fitted before scoring. Both affect every number below them.
- **Scores**: four scores that reward a small error and an honest covariance at the
  same time. Smaller is better. Use them to compare filters.
- **Calibration**: whether the covariance has the right size.
- **Diagnoses**: what was found, and what is worth checking.

[`docs/metrics.rst`](docs/metrics.rst) explains each number and how to read it.
smfeval scores positions only, not orientations; the same page says why.

Two options add more: `--calibration` tests the mean NEES and looks for a constant
offset in the error, and `--rpe-window` reports the error of the motion over time
windows.

`--json` prints the report as JSON, and `--json-out` writes it to a file.
[`docs/report.schema.json`](docs/report.schema.json) describes the fields. The JSON
also has the scores of every pose, which load into a table with
`pandas.DataFrame(report["per_pose"])`.

## Commands

| Command | What it does |
|---|---|
| `smfeval nees est ref` | says in three lines whether the covariance matches the error |
| `smfeval pair a b` | compares two filters without a reference |
| `smfeval score est ref` | prints the full report |
| `smfeval validate file` | checks that a SQUARE file is valid; `--strict` also checks each covariance |

## Development

```sh
uv sync && uv run pytest
```

This installs the versions pinned in `uv.lock` and runs the tests. `nix develop`
also provides the versions of `ruff` and `pyright` that CI uses.

CI runs these checks:

```sh
uv run pytest                             # Python 3.10 and 3.12
uv run pytest -m slow                     # simulations of false alarms, 3.12 only
ruff check smfeval tests scripts
ruff format --check smfeval tests scripts
make typecheck                            # pyright
make docs                                 # warnings are errors
uv run python scripts/check_exporters.py  # files required in exporters/
```

Without Nix, use the versions of `ruff` and `pyright` given in
`.github/workflows/test.yml`. If you update `flake.lock`, CI fails until those
versions match the ones Nix installs.

Some tests compare whole reports with stored ones in `tests/fixtures/regression/`. If
you change the report on purpose, update the stored reports with
`UPDATE_FIXTURES=1 uv run pytest tests/test_regression.py` and check the difference.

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

## Data

The trajectories in the tests and the notebook come from the
[Oxford Spires Dataset](https://dynamic.robots.ox.ac.uk/datasets/oxford-spires/)
(CC BY-NC-SA 4.0; see the data license notes in those directories).
