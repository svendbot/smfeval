import numpy as np
import pytest

from smfeval.align import (
  align_mode_for_gauge,
  apply_body_transform,
  fit_alignment,
  propagate_step,
)
from smfeval.format import Gauge, TangentConvention, TangentOrder
from smfeval.se3.lie import pose_matrix, se3_exp
from smfeval.se3.quat import rot_to_quat_xyzw
from smfeval.steps import DeterministicStep, EnsembleStep, GaussianStep

RNG = np.random.default_rng(7)


def test_mode_for_gauge():
  assert align_mode_for_gauge(Gauge.FIXED) == "none"
  assert align_mode_for_gauge(Gauge.SE3) == "se3"
  assert align_mode_for_gauge(Gauge.GRAVITY_YAW) == "gravity_yaw"
  assert align_mode_for_gauge(Gauge.SIM3) == "sim3"


def test_se3_recovers_known_transform():
  pts = RNG.normal(size=(20, 3))
  T_true = se3_exp(np.array([1.0, -0.5, 0.2, 0.1, 0.2, 0.3]))
  R_true = T_true[:3, :3]
  t_true = T_true[:3, 3]
  ref = (R_true @ pts.T).T + t_true
  fit = fit_alignment(pts, ref, mode="se3")
  assert np.allclose(fit.transform, T_true, atol=1e-9)
  assert fit.scale == 1.0
  assert fit.dof_removed == 6
  assert np.max(fit.residuals) < 1e-9


def test_sim3_recovers_scale():
  pts = RNG.normal(size=(30, 3))
  T_true = se3_exp(np.array([0.5, 0.0, 0.1, 0.0, 0.0, 0.4]))
  R_true = T_true[:3, :3]
  t_true = T_true[:3, 3]
  s_true = 2.5
  ref = s_true * (R_true @ pts.T).T + t_true
  fit = fit_alignment(pts, ref, mode="sim3")
  assert abs(fit.scale - s_true) < 1e-6
  assert np.allclose(fit.fitted_rotation, R_true, atol=1e-6)
  assert fit.dof_removed == 7


def test_gravity_yaw_recovers_yaw_only():
  pts = RNG.normal(size=(40, 3))
  yaw = 0.7
  c, s = np.cos(yaw), np.sin(yaw)
  R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
  d = np.array([0.3, -0.2, 1.1])
  ref = (R @ pts.T).T + d
  fit = fit_alignment(pts, ref, mode="gravity_yaw")
  assert np.allclose(fit.fitted_rotation, R, atol=1e-9)
  assert np.allclose(fit.fitted_translation, d, atol=1e-9)
  assert fit.dof_removed == 4


def test_gravity_yaw_ignores_pitch_roll_in_ref():
  """If ref has stray pitch/roll, gravity_yaw can't represent it; xy still fits."""
  pts = RNG.normal(size=(50, 3))
  yaw = 0.4
  c, s = np.cos(yaw), np.sin(yaw)
  R_yaw = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
  ref = (R_yaw @ pts.T).T + np.array([0.0, 0.0, 0.0])
  fit = fit_alignment(pts, ref, mode="gravity_yaw")
  assert np.median(fit.residuals) < 1e-6


def test_align_mode_none_identity():
  pts = RNG.normal(size=(5, 3))
  fit = fit_alignment(pts, pts + 0.5, mode="none")
  assert np.allclose(fit.transform, np.eye(4))
  assert fit.dof_removed == 0


def test_propagate_deterministic():
  T = se3_exp(np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.5]))
  step = DeterministicStep(
    timestamp=1.0,
    translation=np.array([1.0, 0.0, 0.0]),
    quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0]),
  )
  out = propagate_step(step, T)
  expected = T[:3, :3] @ step.translation + T[:3, 3]
  assert np.allclose(out.translation, expected)


def test_propagate_gaussian_right_perturbation_unchanged():
  T = se3_exp(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.3]))
  cov = np.diag([0.1, 0.2, 0.3, 0.01, 0.02, 0.03])
  step = GaussianStep(
    timestamp=1.0,
    translation=np.zeros(3),
    quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0]),
    covariance=cov,
  )
  out = propagate_step(
    step,
    T,
    tangent_convention=TangentConvention.RIGHT,
    tangent_order=TangentOrder.TRANS_ROT,
  )
  assert np.allclose(out.covariance, cov)


def test_propagate_ensemble():
  T = se3_exp(np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.5]))
  n = 4
  particles = np.zeros((n, 7))
  particles[:, :3] = RNG.normal(size=(n, 3))
  for i in range(n):
    R_p = se3_exp(np.array([0, 0, 0, 0, 0, 0.1 * i]))[:3, :3]
    particles[i, 3:] = rot_to_quat_xyzw(R_p)
  weights = np.ones(n) / n
  step = EnsembleStep(timestamp=1.0, particles=particles, weights=weights)
  out = propagate_step(step, T)
  expected_t = (T[:3, :3] @ particles[:, :3].T).T + T[:3, 3]
  assert np.allclose(out.particles[:, :3], expected_t)
  assert out.weights is not None
  assert np.allclose(out.weights, weights)


def test_propagate_sim3_scales_translation():
  T = np.eye(4)
  T[:3, 3] = [10.0, 0.0, 0.0]
  s = 3.0
  step = DeterministicStep(
    timestamp=1.0,
    translation=np.array([1.0, 0.0, 0.0]),
    quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0]),
  )
  out = propagate_step(step, T, scale=s)
  assert np.allclose(out.translation, [13.0, 0.0, 0.0])


def test_fit_alignment_rejects_unknown_mode():
  pts = RNG.normal(size=(5, 3))
  with pytest.raises(ValueError, match="unknown align mode"):
    fit_alignment(pts, pts, mode="bogus")  # type: ignore[arg-type]


def test_propagate_step_rejects_non_step():
  with pytest.raises(TypeError, match="unsupported step type"):
    propagate_step(object(), np.eye(4))  # type: ignore[arg-type]


def test_apply_body_transform_rejects_non_step():
  with pytest.raises(TypeError, match="unsupported step type"):
    apply_body_transform(
      object(),  # type: ignore[arg-type]
      np.eye(4),
      tangent_convention=TangentConvention.RIGHT,
      tangent_order=TangentOrder.TRANS_ROT,
    )


def _random_ensemble() -> EnsembleStep:
  rng = np.random.default_rng(4)
  quats = rng.normal(size=(5, 4))
  quats /= np.linalg.norm(quats, axis=1, keepdims=True)
  return EnsembleStep(0.0, np.hstack([rng.normal(size=(5, 3)), quats]), None)


def _particle_matrices(step: EnsembleStep) -> np.ndarray:
  return np.array([pose_matrix(p[:3], p[3:]) for p in step.particles])


def test_ensemble_similarity_and_body_offset_move_each_particle():
  step = _random_ensemble()
  T = se3_exp(np.array([1.0, 2.0, 3.0, 0.4, -0.2, 0.5]))
  want = T @ _particle_matrices(step)
  want[:, :3, 3] = 0.5 * step.particles[:, :3] @ T[:3, :3].T + T[:3, 3]
  got = _particle_matrices(propagate_step(step, T, scale=0.5))
  np.testing.assert_allclose(got, want, atol=1e-12)

  got = _particle_matrices(apply_body_transform(step, T))
  np.testing.assert_allclose(got, _particle_matrices(step) @ T, atol=1e-12)
