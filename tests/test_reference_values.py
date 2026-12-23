"""Estimators and formulas against values computed another way.

Brute force, scipy, or a hand calculation: each expected value here comes from
outside smfeval, so a wrong constant cannot hide in both sides.
"""

import numpy as np
import pytest
from scipy.stats import chi2, multivariate_t

from smfeval.format import Representation
from smfeval.scoring import (
  anees_consistency,
  calibrate,
  interval_score,
  relative_calibration,
  translation_magnitude_interval_score,
)
from smfeval.scoring._kernel import crps_estimator, energy_score_estimator
from smfeval.scoring.logscore import student_t_neg_log_density
from smfeval.scoring.pairwise import PairInputError, pair_translation_nees
from smfeval.scoring.summary import (
  _flat_top_window,
  politis_white_block_length,
  summarize,
)
from smfeval.steps import EnsembleStep
from smfeval.sync import interpolate_ref_at, sync_risk
from tests._factories import Q_ID, ar1, gauss_step, square_header


def test_unweighted_estimators_match_the_double_sum():
  rng = np.random.default_rng(0)
  x, y = rng.normal(size=(7, 3)), np.array([0.4, -0.1, 0.9])

  def brute(x, y):
    m = len(x)
    spread = sum(np.linalg.norm(a - b) for a in x for b in x)
    to_y = np.mean([np.linalg.norm(a - y) for a in x])
    return to_y - 0.5 * spread / (m * (m - 1))

  assert energy_score_estimator(x, y) == pytest.approx(brute(x, y))
  assert crps_estimator(x[:, 0], 0.4) == pytest.approx(brute(x[:, :1], y[:1]))


def test_interval_score_charges_two_over_alpha_on_both_sides():
  assert interval_score(1.0, 2.0, 1.5, alpha=0.1) == pytest.approx(1.0)
  assert interval_score(1.0, 2.0, 0.5, alpha=0.1) == pytest.approx(11.0)
  assert interval_score(1.0, 2.0, 2.5, alpha=0.2) == pytest.approx(6.0)


def test_magnitude_interval_score_uses_the_requested_alpha():
  # Four particles at distance 1 from their mean: the interval is [1, 1].
  particles = np.zeros((4, 7))
  particles[:, 0] = [1.0, -1.0, 0.0, 0.0]
  particles[:, 1] = [0.0, 0.0, 1.0, -1.0]
  particles[:, 6] = 1.0
  step = EnsembleStep(0.0, particles, None)
  got = translation_magnitude_interval_score(
    step, np.array([3.0, 0.0, 0.0]), alpha=0.5
  )
  assert got == pytest.approx((2.0 / 0.5) * (3.0 - 1.0))


@pytest.mark.parametrize("nu", [2.5, 4.0, 30.0])
def test_student_t_matches_scipy(nu):
  rng = np.random.default_rng(1)
  a, xi = rng.normal(size=(3, 3)), rng.normal(size=3)
  cov = a @ a.T + np.eye(3)
  want = -multivariate_t(np.zeros(3), cov * (nu - 2) / nu, df=nu).logpdf(xi)
  assert student_t_neg_log_density(xi, cov, nu) == pytest.approx(want)


def test_anees_interval_is_the_two_sided_chi2_interval():
  # Under 8 values there is no autocorrelation estimate, so n_eff = n.
  res = anees_consistency(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), 3, alpha=0.1)
  assert res.n_eff == 5.0
  assert res.lo == pytest.approx(chi2.ppf(0.05, 15) / 5)
  assert res.hi == pytest.approx(chi2.ppf(0.95, 15) / 5)


def test_ensemble_effective_sample_size():
  step = EnsembleStep(0.0, np.zeros((3, 7)), np.array([2.0, 1.0, 1.0]))
  assert step.n_eff == pytest.approx(8.0 / 3.0)


@pytest.mark.parametrize("k", [1.0, 2.0])
def test_coverage_under_a_known_covariance_scale(k):
  """Errors k times the published variance cover P(chi2_3 <= q90 / k)."""
  n = 2000
  err = np.random.default_rng(19).normal(scale=np.sqrt(k), size=(n, 3))
  steps = [gauss_step(0.1 * i, np.zeros(3), 1.0) for i in range(n)]
  res = calibrate(steps, err, np.tile(Q_ID, (n, 1)))
  want = chi2.cdf(chi2.ppf(0.9, df=3) / k, df=3)
  assert res.coverage == pytest.approx(want, abs=0.035)
  assert (res.coverage_p < 1e-6) == (k > 1.0)


def test_relative_covariance_sums_both_ends():
  steps = [gauss_step(0.0, np.zeros(3), 9.0), gauss_step(0.1, np.zeros(3), 1.0)]
  ref = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
  res = relative_calibration(steps, ref, windows_s=[0.1])[0]
  assert res.anees.anees == pytest.approx(4.0 / (9.0 + 1.0))


# summary ----------------------------------------------------------------------


def test_flat_top_window_values():
  z = np.array([0.0, 0.5, -0.75, 1.0, 1.2])
  np.testing.assert_allclose(_flat_top_window(z), [1.0, 1.0, 0.5, 0.0, 0.0])


def test_block_length_matches_the_ar1_optimum():
  """For AR(1) the optimum is (2 rho / (1 - rho^2))^(2/3) n^(1/3)."""
  rho, n = 0.5, 20_000
  want = (2 * rho / (1 - rho**2)) ** (2 / 3) * n ** (1 / 3)
  got = np.median(
    [
      politis_white_block_length(ar1(np.random.default_rng(s), n, rho))
      for s in range(5)
    ]
  )
  assert got == pytest.approx(want, rel=0.25)


@pytest.mark.parametrize(("level", "z"), [(0.5, 0.674), (0.95, 1.960)])
def test_bootstrap_interval_has_the_requested_level(level, z):
  x = np.random.default_rng(3).normal(size=2000)
  s = summarize(x, ci_level=level, block_length=1.0)
  want = 2 * z * x.std() / np.sqrt(x.size)
  assert s.ci_high - s.ci_low == pytest.approx(want, rel=0.1)


# sync -------------------------------------------------------------------------


def test_sync_risk_includes_the_clock_offset():
  ts = np.array([0.0, 1.0, 2.0])
  pos = np.outer(ts, [10.0, 0.0, 0.0])
  steps = [gauss_step(t, p, 1.0) for t, p in zip(ts, pos, strict=True)]
  idx = np.arange(3)
  risk = sync_risk(steps, ts, pos, idx, idx, ts, t_offset=0.02)
  np.testing.assert_allclose(risk, 10.0 * 0.02)


def test_interpolation_variance_is_the_gp_posterior():
  ts = np.arange(20) * 0.1
  _, _, cov, _ = interpolate_ref_at(
    np.array([0.95]), ts, np.zeros((20, 3)), np.tile(Q_ID, (20, 1)), window=20
  )

  def kernel(a, b):
    return np.exp(-0.5 * (np.subtract.outer(a, b) / 0.1) ** 2)

  k = kernel(ts, 0.95)
  want = 1.0 - k @ np.linalg.solve(kernel(ts, ts) + 1e-8 * np.eye(20), k)
  np.testing.assert_allclose(cov[0], want * np.eye(6), rtol=1e-4)


# pair -------------------------------------------------------------------------


def test_pair_rejects_different_pose_frames():
  steps = [gauss_step(0.1 * k, np.full(3, float(k))) for k in range(15)]
  a = square_header(Representation.GAUSSIAN_SE3, pose_frame="odom")
  b = square_header(Representation.GAUSSIAN_SE3, pose_frame="map")
  with pytest.raises(PairInputError, match="pose frames"):
    pair_translation_nees(a, steps, b, steps)
