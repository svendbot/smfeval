import numpy as np

from smfeval.format import TangentOrder
from smfeval.steps import GaussianStep
from smfeval.sync import match_timestamps, sync_risk
from tests._factories import det_step, gauss_step


def test_match_basic():
  est = np.array([0.0, 0.1, 0.2, 0.3])
  ref = np.array([0.0, 0.1, 0.2, 0.3])
  r = match_timestamps(est, ref, t_max_diff=0.001)
  assert r.n_matched == 4
  assert r.n_dropped == 0
  assert list(r.est_indices) == [0, 1, 2, 3]
  assert list(r.ref_indices) == [0, 1, 2, 3]


def test_match_drops_above_tolerance():
  est = np.array([0.0, 1.0, 2.0])
  ref = np.array([0.001, 1.5, 2.001])
  r = match_timestamps(est, ref, t_max_diff=0.01)
  assert r.n_matched == 2
  assert r.n_dropped == 1


def test_match_offset_applied():
  est = np.array([0.0, 1.0])
  ref = np.array([0.5, 1.5])
  r = match_timestamps(est, ref, t_max_diff=0.001, t_offset=0.5)
  assert r.n_matched == 2


def test_match_empty_when_no_overlap():
  est = np.array([0.0, 1.0])
  ref = np.array([10.0, 11.0])
  r = match_timestamps(est, ref, t_max_diff=0.01)
  assert r.n_matched == 0
  assert r.n_dropped == 2


def test_match_iterates_over_shorter():
  """Evo flips so iteration is over the shorter trajectory; check we follow."""
  est = np.array([0.0, 0.05, 0.1, 0.15, 0.2])  # 5 samples
  ref = np.array([0.0, 0.1, 0.2])  # 3 samples — the shorter
  r = match_timestamps(est, ref, t_max_diff=0.01)
  assert r.n_matched == 3
  assert sorted(r.ref_indices.tolist()) == [0, 1, 2]


def test_match_gap_quantiles():
  est = np.array([0.0, 1.0, 2.0])
  ref = np.array([0.001, 1.002, 2.005])
  r = match_timestamps(est, ref, t_max_diff=0.01)
  q = r.gap_quantiles_ms
  assert q["median"] > 0
  assert q["p99"] >= q["median"]


def _gauss_step(ts: float, pos: np.ndarray, cov_diag: float) -> GaussianStep:
  return gauss_step(ts, pos, cov_diag)


def test_sync_risk_zero_when_dt_zero():
  ref_ts = np.array([0.0, 1.0, 2.0])
  ref_pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
  est_ts = ref_ts.copy()
  est_steps = [
    _gauss_step(t, p, 1.0) for t, p in zip(est_ts, ref_pos, strict=False)
  ]
  r = sync_risk(
    est_steps,
    ref_ts,
    ref_pos,
    est_indices=np.array([0, 1, 2]),
    ref_indices=np.array([0, 1, 2]),
    est_ts=est_ts,
    tangent_order=TangentOrder.TRANS_ROT,
  )
  assert np.allclose(r, 0.0)


def test_sync_risk_grows_with_velocity():
  ref_ts = np.array([0.0, 1.0, 2.0])
  ref_pos = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0]])
  est_ts = np.array([0.005, 1.005, 2.005])  # 5ms ahead
  est_steps = [
    _gauss_step(t, p, 1.0) for t, p in zip(est_ts, ref_pos, strict=False)
  ]
  r = sync_risk(
    est_steps,
    ref_ts,
    ref_pos,
    est_indices=np.array([0, 1, 2]),
    ref_indices=np.array([0, 1, 2]),
    est_ts=est_ts,
    tangent_order=TangentOrder.TRANS_ROT,
  )
  # |v|=10 m/s, dt=5e-3, sigma=1 -> r close to 0.05
  assert np.allclose(r[1], 10.0 * 0.005 / 1.0, atol=1e-6)


def test_sync_risk_is_nan_without_a_predictive_sigma():
  """Deterministic steps have no sigma, so v*dt/sigma is undefined, not infinite.

  Reporting inf here poisoned the risk quantiles (inf - inf) and counted every
  pair as exceeding the threshold, raising a sync warning on trajectories
  whose timestamps matched exactly.
  """
  ref_ts = np.array([0.0, 1.0, 2.0])
  ref_pos = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0]])
  est_ts = np.array([0.005, 1.005, 2.005])
  est_steps = [det_step(t, p) for t, p in zip(est_ts, ref_pos, strict=False)]
  r = sync_risk(
    est_steps,
    ref_ts,
    ref_pos,
    est_indices=np.array([0, 1, 2]),
    ref_indices=np.array([0, 1, 2]),
    est_ts=est_ts,
    tangent_order=TangentOrder.TRANS_ROT,
  )
  assert np.isnan(r).all()


def test_sync_risk_is_nan_for_degenerate_zero_covariance():
  ref_ts = np.array([0.0, 1.0])
  ref_pos = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
  est_steps = [
    _gauss_step(0.0, ref_pos[0], 0.0),
    _gauss_step(1.0, ref_pos[1], 1.0),
  ]
  r = sync_risk(
    est_steps,
    ref_ts,
    ref_pos,
    est_indices=np.array([0, 1]),
    ref_indices=np.array([0, 1]),
    est_ts=np.array([0.005, 1.005]),
    tangent_order=TangentOrder.TRANS_ROT,
  )
  assert np.isnan(r[0])
  assert np.isfinite(r[1])
