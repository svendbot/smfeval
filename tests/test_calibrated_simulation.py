"""Honest beliefs must read as honest, whatever the frame, gauge, or drift.

Every case draws the reference *from* the published belief, so the right
answer is known: ANEES 3, k = 1, "consistent". The poses rotate, the
covariances are anisotropic, and the errors are autocorrelated where that
matters -- with identity rotations and iid errors, a frame mix-up or an
independence assumption is invisible.
"""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from smfeval.format import (
  Gauge,
  Representation,
  TangentConvention,
)
from smfeval.scoring import (
  anees_consistency,
  calibrate,
  energy_score,
  relative_calibration,
  relative_translation_crps,
  translation_crps,
)
from smfeval.scoring.pairwise import pair_translation_nees
from smfeval.se3.lie import (
  is_positive_definite,
  position_covariance,
)
from smfeval.steps import GaussianStep
from tests._factories import (
  Q_ID,
  ar1,
  draw_from_belief,
  gauss_step,
  square_header,
)

_COV = np.diag([0.1**2, 0.01**2, 0.01**2, 1e-6, 1e-6, 1e-6])
_CONVENTIONS = [TangentConvention.RIGHT, TangentConvention.LEFT]


def _honest_run(
  convention: TangentConvention, yaw: float, n: int = 3000, speed: float = 0.1
):
  """Straight run at a fixed heading; reference sampled from the belief."""
  rng = np.random.default_rng(3)
  q = Rotation.from_euler("z", yaw).as_quat()
  steps, ref = [], []
  for k in range(n):
    p = np.array([20.0 + 0.1 * speed * k, -5.0, 1.0])
    steps.append(GaussianStep(0.1 * k, p, q, _COV))
    ref.append(draw_from_belief(p, q, _COV, convention, rng)[0])
  return steps, np.array(ref)


@pytest.mark.parametrize("convention", _CONVENTIONS)
def test_position_covariance_matches_sampled_positions(convention):
  steps, ref = _honest_run(convention, yaw=1.0, n=20_000, speed=0.0)
  err = ref - np.array([s.translation for s in steps])
  s = steps[0]
  cov = position_covariance(
    s.translation, s.quat_xyzw, s.covariance, convention=convention
  )
  np.testing.assert_allclose(np.cov(err, rowvar=False), cov, atol=3e-4)


@pytest.mark.parametrize("convention", _CONVENTIONS)
@pytest.mark.parametrize("yaw", [0.0, np.pi / 2])
def test_windowed_calibration_is_heading_invariant(convention, yaw):
  steps, ref = _honest_run(convention, yaw)
  cal = relative_calibration(
    steps, ref, windows_s=[0.1], tangent_convention=convention, alpha=0.01
  )[0]
  assert cal.anees.anees == pytest.approx(3.0, abs=0.25)
  assert cal.anees.verdict == "consistent"
  crps = relative_translation_crps(
    steps, ref, windows_s=[0.1], tangent_convention=convention
  )[0]
  assert crps.mean_z2 == pytest.approx(1.0, abs=0.1)


@pytest.mark.parametrize("score", [translation_crps, energy_score])
def test_absolute_scores_are_heading_invariant(score):
  """Turning the whole experiment must not change how good the belief is."""

  def mean_score(yaw: float) -> float:
    steps, ref = _honest_run(TangentConvention.RIGHT, yaw, n=1500)
    return float(
      np.mean([score(s, r) for s, r in zip(steps, ref, strict=True)])
    )

  assert mean_score(np.pi / 2) == pytest.approx(mean_score(0.0), rel=0.05)


def test_drifting_honest_errors_are_not_called_miscalibrated():
  """At alpha=0.05 and rho=0.9 the iid tests rejected 50% and 36% of the time."""
  rng = np.random.default_rng(1)
  reps, n = 200, 1000
  anees_false = coverage_false = 0
  for r in range(reps):
    x = ar1(rng, n, 0.9, (3,))
    anees_false += (
      anees_consistency((x**2).sum(axis=1), dof=3).verdict != "consistent"
    )
    if r < 30:  # the per-pose path is slow; 30 runs separate 5% from 36%
      steps = [gauss_step(0.1 * k, np.zeros(3), 1.0) for k in range(n)]
      cal = calibrate(steps, x, np.tile(Q_ID, (n, 1)))
      coverage_false += cal.coverage_p < 0.05
  assert anees_false / reps < 0.15
  assert coverage_false / 30 < 0.15


def test_effective_n_still_detects_real_overconfidence():
  x = ar1(np.random.default_rng(2), 1000, 0.9, (3,))
  res = anees_consistency(4.0 * (x**2).sum(axis=1), dof=3)
  assert res.n_eff < 300
  assert res.verdict == "optimistic"


# pair -------------------------------------------------------------------------


def _filter(rng, latent, true_var, published_var, scale=1.0):
  err = rng.normal(scale=np.sqrt(true_var), size=latent.shape)
  cov = scale**2 * published_var
  return [
    gauss_step(0.1 * k, scale * p, cov) for k, p in enumerate(latent + err)
  ]


def _latent(rng, n=800):
  return np.cumsum(rng.normal(scale=0.5, size=(n, 3)), axis=0)


def test_pair_bounds_the_worse_filter_not_filter_a():
  """An overconfident B raises the statistic even though A is honest.

  k_pair stays below the larger of the two gaps, which is the only thing it
  bounds.
  """
  rng = np.random.default_rng(4)
  latent = _latent(rng)
  h = square_header(Representation.GAUSSIAN_SE3)
  honest = _filter(rng, latent, 0.01, 0.01)
  tight = _filter(rng, latent, 0.01, 0.0001)
  res = pair_translation_nees(h, honest, h, tight)
  assert res.anees.verdict == "optimistic"
  assert 1.5 < res.k_pair < 100.0


def test_pair_absorbs_a_declared_scale_gauge():
  rng = np.random.default_rng(5)
  latent = _latent(rng)
  se3 = square_header(Representation.GAUSSIAN_SE3)
  sim3 = square_header(Representation.GAUSSIAN_SE3, gauge=Gauge.SIM3)
  a = _filter(rng, latent, 0.01, 0.01, scale=0.5)
  b = _filter(rng, latent, 0.01, 0.01)
  res = pair_translation_nees(sim3, a, se3, b)
  assert res.align_mode == "sim3"
  assert res.k_pair == pytest.approx(1.0, abs=0.15)


# positive definiteness --------------------------------------------------------


def test_two_negative_eigenvalues_are_not_positive_definite():
  """det > 0 there, which used to let a negative NEES through."""
  mats = np.stack(
    [np.eye(3), np.diag([-1.0, -1.0, 1.0]), np.full((3, 3), np.nan)]
  )
  assert is_positive_definite(mats).tolist() == [True, False, False]
