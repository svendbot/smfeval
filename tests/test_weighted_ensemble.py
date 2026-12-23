"""Particle weights must reach every score, in the declared format."""

import numpy as np
import pytest

from smfeval.format import WeightFormat
from smfeval.scoring import (
  calibrate,
  energy_score,
  translation_crps,
  translation_magnitude_interval_score,
)
from smfeval.scoring._kernel import crps_estimator, energy_score_estimator
from smfeval.scoring.interval import interval_from_samples
from smfeval.steps import EnsembleStep
from tests._factories import Q_ID

_REF = np.zeros(3)
_SCORES = [translation_crps, energy_score, translation_magnitude_interval_score]


def _particles(positions: np.ndarray) -> np.ndarray:
  return np.hstack([positions, np.tile(Q_ID, (len(positions), 1))])


def _two_clusters(rng: np.random.Generator) -> np.ndarray:
  """50 particles at the reference, then 50 at 10 m from it."""
  pos = rng.normal(scale=0.1, size=(100, 3))
  pos[50:, 0] += 10.0
  return _particles(pos)


@pytest.mark.parametrize("score", _SCORES)
def test_weight_on_the_right_cluster_scores_better(score):
  p = _two_clusters(np.random.default_rng(0))
  near = np.r_[np.ones(50), np.zeros(50)]
  good = score(EnsembleStep(0.0, p, near), _REF)
  bad = score(EnsembleStep(0.0, p, near[::-1].copy()), _REF)
  assert good < 1.0
  assert good < 0.2 * bad or bad - good > 5.0


@pytest.mark.parametrize("score", _SCORES)
def test_linear_and_log_weights_agree(score):
  rng = np.random.default_rng(1)
  p = _two_clusters(rng)
  w = rng.random(100)
  linear = EnsembleStep(0.0, p, w)
  # An additive constant is a normalizer the filter did not apply.
  log = EnsembleStep(0.0, p, np.log(w) + 30.0, WeightFormat.LOG)
  assert score(log, _REF) == pytest.approx(score(linear, _REF), rel=1e-9)


def test_weighted_estimators_match_replicated_particles():
  """Integer weights are the same discrete belief as repeating particles."""
  rng = np.random.default_rng(2)
  x = rng.normal(size=(6, 3))
  counts = np.array([1, 4, 2, 1, 3, 1])
  w = counts / counts.sum()
  rep = np.repeat(x, counts, axis=0)
  uniform = np.full(len(rep), 1.0 / len(rep))
  y = np.array([0.3, -0.2, 0.1])
  assert energy_score_estimator(x, y, w) == pytest.approx(
    energy_score_estimator(rep, y, uniform)
  )
  assert crps_estimator(x[:, 0], 0.3, w) == pytest.approx(
    crps_estimator(rep[:, 0], 0.3, uniform)
  )


def test_weighted_crps_matches_the_1d_energy_score():
  rng = np.random.default_rng(3)
  x, w = rng.normal(size=20), rng.dirichlet(np.ones(20))
  assert crps_estimator(x, 0.5, w) == pytest.approx(
    energy_score_estimator(x[:, None], np.array([0.5]), w)
  )


def test_nearly_collapsed_weights_score_like_the_surviving_particle():
  p = _particles(np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]))
  step = EnsembleStep(0.0, p, np.array([1.0 - 1e-9, 1e-9]))
  assert energy_score(step, _REF) == pytest.approx(0.0, abs=1e-6)


def test_weighted_interval_ignores_weightless_tails():
  x = np.array([-100.0, 0.0, 1.0, 2.0, 100.0])
  w = np.array([0.0, 0.3, 0.4, 0.3, 0.0])
  assert interval_from_samples(x, 0.1, w) == (0.0, 2.0)


def test_calibration_uses_the_weighted_mean_and_covariance():
  p = _two_clusters(np.random.default_rng(4))
  n = 20
  near = np.r_[np.ones(50), np.zeros(50)]
  quats = np.tile(Q_ID, (n, 1))
  right = calibrate([EnsembleStep(0.0, p, near)] * n, np.zeros((n, 3)), quats)
  wrong = calibrate(
    [EnsembleStep(0.0, p, near[::-1].copy())] * n, np.zeros((n, 3)), quats
  )
  assert right.coverage == 1.0
  assert wrong.coverage == 0.0


def test_collapsed_ensemble_has_no_covariance_to_calibrate():
  p = _two_clusters(np.random.default_rng(5))
  w = np.zeros(100)
  w[0] = 1.0
  step = EnsembleStep(0.0, p, w)
  assert step.n_eff == pytest.approx(1.0)
  assert calibrate([step], np.zeros((1, 3)), Q_ID[None]).n_coverage == 0
