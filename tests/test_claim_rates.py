"""How often the claims are wrong, over many simulated honest filters.

A 5% test must accuse an honest filter about 5% of the time and a 95% interval
must cover about 95% of the time, also when errors are autocorrelated. The
seeds are fixed, so a failure is a change in behaviour and not bad luck.

The strict xfails are known gaps, each with its measured rate. One that starts
passing fails the suite, so that a fix also removes the marker.
"""

import json

import numpy as np
import pytest
from scipy.signal import lfilter
from scipy.spatial.transform import Rotation
from scipy.stats import chi2

from smfeval.cli.main import main
from smfeval.format import GaugeFreedom, Representation
from smfeval.io import write_header, write_steps
from smfeval.scoring import anees_consistency, relative_calibration
from smfeval.scoring.calibration import _coverage_p
from smfeval.scoring.summary import summarize
from smfeval.steps import DeterministicStep, GaussianStep
from tests._factories import Q_ID, square_header

_Q90 = chi2.ppf(0.9, df=3)


def _errors(rng, n: int, rho: float) -> np.ndarray:
  """(n, 3) whitened errors of an honest filter, AR(1) in time."""
  e = rng.standard_normal((n, 3))
  e[1:] *= np.sqrt(1.0 - rho**2)
  return np.asarray(lfilter([1.0], [1.0, -rho], e, axis=0))


def _honest_nees(seed: int, reps: int, n: int, rho: float):
  rng = np.random.default_rng(seed)
  for _ in range(reps):
    yield (_errors(rng, n, rho) ** 2).sum(axis=1)


def _anees_alarms(series) -> float:
  return float(
    np.mean([anees_consistency(d, 3).verdict != "consistent" for d in series])
  )


# The NEES of these runs is worth 60 or more independent poses.
_enough_data = pytest.mark.parametrize(
  ("n", "rho"), [(100, 0.0), (300, 0.5), (1000, 0.9), (3000, 0.9)]
)


@_enough_data
def test_anees_false_alarm_rate(n, rho):
  # Binomial sd at 1000 runs is 0.7 points.
  assert 0.025 < _anees_alarms(_honest_nees(1, 1000, n, rho)) < 0.08


@_enough_data
def test_coverage_false_alarm_rate(n, rho):
  """An exact binomial test may be conservative, but not liberal."""
  alarms = [
    _coverage_p((d <= _Q90).mean(), anees_consistency(d, 3).n_eff, 0.9) < 0.05
    for d in _honest_nees(2, 1000, n, rho)
  ]
  assert 0.005 < np.mean(alarms) < 0.07


@pytest.mark.parametrize(("n", "rho"), [(300, 0.0), (1000, 0.5), (2000, 0.9)])
def test_mean_interval_covers_the_true_mean(n, rho):
  """Percentile block bootstraps run a few points short of nominal."""
  rng = np.random.default_rng(3)
  hits = []
  for d in _honest_nees(4, 300, n, rho):
    s = summarize(d, n_bootstrap=300, rng=rng)
    hits.append(s.ci_low <= 3.0 <= s.ci_high)
  assert 0.87 < np.mean(hits) < 0.99


def test_autocorrelation_does_not_hide_overconfidence():
  """The correction must not buy its false-alarm rate with blindness."""
  series = _honest_nees(5, 300, 1000, 0.9)
  found = [
    anees_consistency(1.5 * d, 3).verdict == "optimistic" for d in series
  ]
  assert np.mean(found) > 0.9


@pytest.mark.xfail(
  strict=True,
  raises=AssertionError,
  reason="too few independent errors to estimate their correlation: 13%",
)
def test_false_alarm_rate_under_slow_drift():
  # The errors decorrelate over 50 poses, so 1000 are worth about 20.
  assert _anees_alarms(_honest_nees(6, 1000, 1000, 0.98)) < 0.08


@pytest.mark.parametrize("rho", [0.0, 0.5])
@pytest.mark.parametrize("lag", [1, 5, 10, 50])
def test_false_alarm_rate_of_overlapping_windows(lag, rho):
  """Windows ``lag`` poses long share a pose with the ones ``lag`` later."""
  rng = np.random.default_rng(7)
  n = 1000
  # The errors of the two ends are correlated by rho**lag; the published sum
  # of covariances ignores that, so take it out to keep the filter honest.
  cov = np.eye(6) * (1.0 - rho**lag)
  steps = [GaussianStep(0.1 * k, np.zeros(3), Q_ID, cov) for k in range(n)]
  alarms = []
  for _ in range(300):
    (cal,) = relative_calibration(
      steps, _errors(rng, n, rho), windows_s=[0.1 * lag]
    )
    a = cal.anees
    assert (a.verdict == "optimistic") == (a.anees > a.hi)
    alarms.append(not a.lo <= a.anees <= a.hi)
  assert np.mean(alarms) < 0.09


def test_overlap_beyond_the_series_is_ignored():
  d = next(_honest_nees(9, 1, 50, 0.0))
  want = anees_consistency(d, 3)
  assert anees_consistency(d, 3, overlap=500) == want


# whole pipeline ---------------------------------------------------------------

_SIGMA = np.array([0.1, 0.02, 0.05])


def _run_nees(
  tmp_path, capsys, rng, n: int, rho: float, gauge_freedom: GaugeFreedom
) -> dict:
  """The nees verb on a turning run whose errors follow its covariance."""
  k = np.arange(n)
  p = np.column_stack([30 + 0.05 * k, 8 * np.sin(k / 90), 3 * np.cos(k / 70)])
  rot = Rotation.from_rotvec(
    np.column_stack([0.2 * np.sin(k / 50), 0.1 * np.cos(k / 40), k / 200])
  )
  ref = p + rot.apply(_errors(rng, n, rho) * _SIGMA)
  q = rot.as_quat()
  cov = np.diag(np.r_[_SIGMA**2, np.full(3, 1e-8)])
  files = [
    (
      tmp_path / "est.SQUARE",
      square_header(Representation.GAUSSIAN, gauge_freedom=gauge_freedom),
      [GaussianStep(0.1 * i, p[i], q[i], cov) for i in k],
    ),
    (
      tmp_path / "ref.SQUARE",
      square_header(Representation.POSES_ONLY),
      [DeterministicStep(0.1 * i, ref[i], q[i]) for i in k],
    ),
  ]
  for path, header, steps in files:
    with path.open("w") as f:
      write_header(f, header)
      write_steps(f, steps, header)
  assert main(["nees", *(str(path) for path, _, _ in files), "--json"]) == 0
  return json.loads(capsys.readouterr().out)


@pytest.mark.slow
@pytest.mark.parametrize(
  ("gauge_freedom", "rho"),
  [
    (GaugeFreedom.NONE, 0.0),
    (GaugeFreedom.POSITION_ORIENTATION, 0.0),
    (GaugeFreedom.POSITION_ORIENTATION_SCALE, 0.0),
    (GaugeFreedom.NONE, 0.9),
    pytest.param(
      GaugeFreedom.POSITION_ORIENTATION,
      0.9,
      marks=pytest.mark.xfail(
        strict=True,
        raises=AssertionError,
        reason="the fitted alignment is scored as if it were exact: ~20%",
      ),
    ),
  ],
)
def test_nees_verb_false_alarm_rate(tmp_path, capsys, gauge_freedom, rho):
  rng = np.random.default_rng(8)
  runs = [
    _run_nees(tmp_path, capsys, rng, 300, rho, gauge_freedom)
    for _ in range(150)
  ]
  # 5% plus three binomial sds at 150 runs, plus a point for the n_eff estimate
  assert np.mean([v["direction"] != "consistent" for v in runs]) < 0.115
  assert np.mean([v["coverage"] for v in runs]) == pytest.approx(0.9, abs=0.01)
