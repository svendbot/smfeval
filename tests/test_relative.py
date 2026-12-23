"""Unit tests for relative_translation_error (RPE) and its window pairing.

relative_calibration is covered in test_calibration_split.py and
test_claim_rates.py.
"""

import numpy as np

import smfeval.scoring
from smfeval.scoring.relative import relative_translation_error
from smfeval.steps import EnsembleStep
from tests._factories import det_step


def test_two_windows_match_hand_computation():
  steps = [
    det_step(0.1 * k, np.array([x, 0, 0]))
    for k, x in enumerate([0.0, 1.0, 3.0])
  ]
  ref = np.array([[0.0, 0, 0], [1.0, 3, 4], [3.0, 3, 4]])
  short, long = relative_translation_error(steps, ref, windows_s=[0.1, 0.2])
  # errors grow by a 3-4-5 step, then stay
  assert (short.n_pairs, long.n_pairs) == (2, 1)
  assert np.isclose(short.rmse_m, 5 / np.sqrt(2))
  assert np.isclose(short.median_m, 2.5)
  assert np.isclose(long.rmse_m, 5.0)


def test_particles_are_scored_by_their_mean():
  rng = np.random.default_rng(0)
  steps, ref = [], rng.normal(size=(5, 3))
  for k in range(5):
    particles = np.tile([0.0, 0, 0, 0, 0, 0, 1], (4, 1))
    particles[:, :3] = ref[k] + [[1, 0, 0], [-1, 0, 0], [0, 2, 0], [0, -2, 0]]
    steps.append(EnsembleStep(0.1 * k, particles, None))
  (res,) = relative_translation_error(steps, ref, windows_s=[0.1])
  assert res.rmse_m < 1e-12


def test_window_with_no_pairs_is_skipped():
  steps = [det_step(0.0, np.zeros(3)), det_step(0.1, np.ones(3))]
  # 10 s window over a 0.1 s track: no pairs, no result for that window.
  res = relative_translation_error(
    steps, np.zeros((2, 3)), windows_s=[10.0, 0.1]
  )
  assert [r.window_s for r in res] == [0.1]


def test_nonuniform_timestamps_respect_tolerance():
  # Gap between 0.30 and 0.55 means only some 0.1 s pairs exist at the
  # default tolerance (half the median dt = 0.05 s).
  ts = [0.0, 0.1, 0.2, 0.3, 0.55, 0.65]
  steps = [det_step(t, np.zeros(3)) for t in ts]
  (res,) = relative_translation_error(steps, np.zeros((6, 3)), windows_s=[0.1])
  # pairs: (0,1) (1,2) (2,3) and (4,5); 0.3->0.55 misses the window.
  assert res.n_pairs == 4


def test_a_constant_offset_has_no_relative_error():
  pos = np.cumsum(np.random.default_rng(3).normal(size=(20, 3)), axis=0)
  steps = [det_step(0.1 * k, p) for k, p in enumerate(pos)]
  (res,) = relative_translation_error(steps, pos + 5.0, windows_s=[0.1])
  assert res.rmse_m < 1e-12


def test_there_is_no_relative_crps_for_filters():
  """Marginals state no belief about the motion; see plans/0.6-smoothers.md."""
  assert not [
    n for n in smfeval.scoring.__all__ if "relative_t" in n and "crps" in n
  ]
