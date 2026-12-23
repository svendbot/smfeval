"""How often the report's findings are wrong, and whether they find real faults.

Honest filters and known faults go through the same functions as the score
verb. Seeds are fixed, so a failure is a change in behaviour.
"""

from dataclasses import asdict

import numpy as np
import pytest
from scipy.stats import chi2

from smfeval.align import fit_alignment
from smfeval.format import GaugeFreedom
from smfeval.report.builder import Report
from smfeval.report.diagnostics import FailureMode, diagnose
from smfeval.scoring import bias_variance, relative_calibration
from smfeval.scoring.alignment_error import alignment_sigma
from smfeval.scoring.tails import tail_test
from tests._factories import ar1, det_step, gauss_step

_drifts = pytest.mark.parametrize("rho", [0.0, 0.9, 0.98])


def _nees(rng, n: int, rho: float) -> np.ndarray:
  return (ar1(rng, n, rho, (3,)) ** 2).sum(axis=1)


# tails ------------------------------------------------------------------------


@_drifts
def test_a_pure_scale_error_is_not_called_a_tail(rho):
  """Any k: the old rule called every flagged run at k = 1.2 a tail."""
  rng = np.random.default_rng(1)
  runs = [_nees(rng, 1000, rho) for _ in range(300)]
  assert np.mean([tail_test(d).heavy for d in runs]) < 0.04
  for k in (0.25, 1.2, 100.0):
    assert tail_test(k * runs[0]) == pytest.approx(tail_test(runs[0]))


def test_tails_are_found():
  """Student-t errors with 5 degrees of freedom, matched to the covariance."""
  rng = np.random.default_rng(2)
  found = []
  for _ in range(100):
    d = _nees(rng, 1000, 0.0) * 3.0 / rng.chisquare(5, 1000)
    found.append(tail_test(d).heavy)
  assert np.mean(found) > 0.95


def test_one_bad_stretch_counts_as_uneven():
  d = _nees(np.random.default_rng(3), 1000, 0.5)
  d[400:450] *= 100.0
  res = tail_test(d)
  assert res.heavy and res.ratio > 3.0


def test_tail_variance_constant():
  """The variance of log(mean) - log(median) for independent chi2_3 values."""
  d = np.random.default_rng(4).chisquare(3, size=(4000, 500))
  stat = np.log(d.mean(axis=1) / 3.0) - np.log(
    np.median(d, axis=1) / chi2.ppf(0.5, 3)
  )
  assert 500 * stat.var() == pytest.approx(0.597, rel=0.08)


@pytest.mark.parametrize("nees", [[], [0.0, 0.0, 0.0], [np.nan]])
def test_tail_test_without_information(nees):
  assert not tail_test(np.array(nees)).heavy


# bias -------------------------------------------------------------------------


def _bias_found(rng, n: int, rho: float, scale: float) -> bool:
  t = 0.1 * np.arange(n)
  ref = np.column_stack([t, np.zeros(n), np.zeros(n)])
  est = scale * ref + 0.05 * ar1(rng, n, rho, (3,))
  steps = [det_step(a, p) for a, p in zip(t, est, strict=True)]
  rows = bias_variance(steps, ref, windows_s=[0.1, 1.0, 10.0])
  found = diagnose(Report(bias_variance=[r.to_dict() for r in rows]))
  return FailureMode.SYSTEMATIC_BIAS in {d.mode for d in found}


@pytest.mark.parametrize("n", [300, 1000])
@pytest.mark.parametrize("rho", [0.9, 0.99, 0.999])
def test_zero_mean_errors_are_not_called_bias(n, rho):
  """Slow drift on a 30 s run used to be called bias 59% of the time."""
  rng = np.random.default_rng(5)
  assert np.mean([_bias_found(rng, n, rho, 1.0) for _ in range(100)]) < 0.03


def test_a_scale_error_is_called_bias():
  rng = np.random.default_rng(6)
  assert np.mean([_bias_found(rng, 1000, 0.9, 1.03) for _ in range(50)]) > 0.95


# alignment --------------------------------------------------------------------

_K = np.arange(1000)
_PATH = np.column_stack([0.1 * _K, 8 * np.sin(_K / 90), 0.3 * np.cos(_K / 70)])


def _alignment(rng, mode, n_fit: int, rho: float, sigma=0.05):
  """(predicted, actual) alignment error at the scored poses, in sigmas."""
  ref = _PATH + sigma * ar1(rng, len(_PATH), rho, (3,))
  fit = fit_alignment(_PATH[:n_fit], ref[:n_fit], mode)
  T = fit.transform
  est = fit.scale * _PATH @ T[:3, :3].T + T[:3, 3]
  start = n_fit % len(_PATH)  # a fit on every pose holds none out
  predicted = np.median(
    alignment_sigma(fit, est[:n_fit], ref[:n_fit], est[start:])
  )
  err = np.linalg.norm((est - _PATH)[start:], axis=1) / np.sqrt(3.0)
  return predicted / sigma, np.median(err) / sigma


@pytest.mark.parametrize(
  "mode",
  [
    GaugeFreedom.POSITION_ORIENTATION,
    GaugeFreedom.POSITION_YAW,
    GaugeFreedom.POSITION_ORIENTATION_SCALE,
  ],
)
@pytest.mark.parametrize("rho", [0.0, 0.9])
def test_alignment_error_is_predicted(mode, rho):
  rng = np.random.default_rng(7)
  for n_fit in (100, 300, 1000):
    runs = np.array([_alignment(rng, mode, n_fit, rho) for _ in range(60)])
    predicted, actual = np.median(runs, axis=0)
    assert 0.6 < predicted / actual < 1.8


def _warned(ratio: float, held_out: int) -> bool:
  rep = Report(alignment={"sigma_ratio": ratio}, poses={"held_out": held_out})
  return bool(diagnose(rep))


@pytest.mark.parametrize("rho", [0.0, 0.9])
def test_a_short_prefix_is_warned_about_and_a_full_fit_is_not(rho):
  """A 100-pose prefix makes honest filters look wrong 99-100% of the time."""
  rng = np.random.default_rng(8)
  prefix = [
    _alignment(rng, GaugeFreedom.POSITION_ORIENTATION, 100, rho)[0]
    for _ in range(60)
  ]
  full = [
    _alignment(rng, GaugeFreedom.POSITION_ORIENTATION, 1000, rho)[0]
    for _ in range(60)
  ]
  assert all(_warned(r, 100) for r in prefix)
  assert np.mean([_warned(r, 0) for r in full]) < 0.1


def test_alignment_sigma_edge_cases():
  line = np.column_stack([np.arange(20.0), np.zeros(20), np.zeros(20)])
  none = fit_alignment(line, line, GaugeFreedom.NONE)
  assert np.all(alignment_sigma(none, line, line, line) == 0.0)
  # a straight line leaves the roll about it free
  noisy = line + 0.01 * np.random.default_rng(9).normal(size=line.shape)
  fit = fit_alignment(line, noisy, GaugeFreedom.POSITION_ORIENTATION)
  off_axis = line + [0.0, 5.0, 0.0]
  assert np.all(alignment_sigma(fit, line, noisy, off_axis) > 1e3)
  one = fit_alignment(line[:1], line[:1], GaugeFreedom.POSITION_ORIENTATION)
  assert np.isinf(alignment_sigma(one, line[:1], line[:1], line)).all()


# windowed ---------------------------------------------------------------------


def test_an_honest_filter_gets_no_windowed_diagnosis():
  """Its windowed ANEES grows with the window, from 0.3 to about 2.5.

  That growth used to be diagnosed as accumulating error, every time.
  """
  n = 1000
  err = ar1(np.random.default_rng(0), n, 0.9, (3,))
  steps = [gauss_step(0.1 * k, np.zeros(3), 1.0) for k in range(n)]
  res = relative_calibration(steps, err, windows_s=[0.1, 10.0])
  assert res[1].anees.anees > 5 * res[0].anees.anees
  assert {r.anees.verdict for r in res} == {"inconclusive"}
  rows = [{"window_s": r.window_s, **asdict(r.anees)} for r in res]
  assert diagnose(Report(calibration_split={"windowed": rows})) == []
