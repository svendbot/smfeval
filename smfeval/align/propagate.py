"""Propagate a fitted alignment transform to means, covariances, and particles.

How the uncertainty changes when a pose is multiplied by T from the left:

- right-perturbation (pose = mean * Exp(error)): the covariance is unchanged.
- left-perturbation (pose = Exp(error) * mean): the covariance C becomes
  A C A^T, with A the SE(3) adjoint of T.
- ensembles: each particle is multiplied by T, and the weights are unchanged.

For Sim(3), the scale `s` multiplies translations and the translation-to-
translation block of the Adjoint: rho' = s R rho + [t]_x R omega.
"""

from dataclasses import replace
from typing import TypeVar, cast

import numpy as np
from scipy.spatial.transform import Rotation

from smfeval.format import TangentConvention, TangentOrder
from smfeval.se3.lie import adjoint, invert, trans_slice
from smfeval.steps import DeterministicStep, EnsembleStep, GaussianStep, Step

StepT = TypeVar("StepT", bound=Step)


def _scaled_adjoint(
  T: np.ndarray, scale: float, order: TangentOrder
) -> np.ndarray:
  Ad = adjoint(T, order)
  if scale != 1.0:
    # Only the translation block: the [t]_x R lever arm is measured in the
    # target frame, so it is already at the target's scale.
    ti = trans_slice(order)
    Ad[ti, ti] *= scale
  return Ad


def _apply_to_pose(
  T: np.ndarray, scale: float, translation: np.ndarray, quat_xyzw: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
  R = T[:3, :3]
  new_t = scale * (R @ translation) + T[:3, 3]
  new_R = R @ Rotation.from_quat(quat_xyzw).as_matrix()
  return new_t, Rotation.from_matrix(new_R).as_quat()


def propagate_step(
  step: StepT,
  transform: np.ndarray,
  scale: float = 1.0,
  tangent_convention: TangentConvention | None = None,
  tangent_order: TangentOrder | None = None,
) -> StepT:
  """Apply T (and scale, for Sim(3)) to a step, propagating uncertainty."""
  match step:
    case DeterministicStep():
      new_t, new_q = _apply_to_pose(
        transform, scale, step.translation, step.quat_xyzw
      )
      return cast(
        StepT,
        DeterministicStep(
          timestamp=step.timestamp, translation=new_t, quat_xyzw=new_q
        ),
      )

    case GaussianStep():
      if tangent_convention is None or tangent_order is None:
        raise ValueError(
          "gaussian propagation needs tangent convention and order"
        )
      new_t, new_q = _apply_to_pose(
        transform, scale, step.translation, step.quat_xyzw
      )
      if tangent_convention is TangentConvention.RIGHT:
        new_cov = step.covariance.copy()
        if scale != 1.0:
          ti = trans_slice(tangent_order)
          new_cov[ti, :] *= scale
          new_cov[:, ti] *= scale
      else:
        Ad = _scaled_adjoint(transform, scale, tangent_order)
        new_cov = Ad @ step.covariance @ Ad.T
      return cast(
        StepT,
        GaussianStep(
          timestamp=step.timestamp,
          translation=new_t,
          quat_xyzw=new_q,
          covariance=new_cov,
        ),
      )

    case EnsembleStep():
      R = transform[:3, :3]
      d = transform[:3, 3]
      new = step.particles.copy()
      new[:, :3] = scale * (step.particles[:, :3] @ R.T) + d
      rots = Rotation.from_quat(step.particles[:, 3:]).as_matrix()
      new_rots = R @ rots  # broadcast (3,3) x (n,3,3) -> (n,3,3)
      new[:, 3:] = Rotation.from_matrix(new_rots).as_quat()
      return cast(StepT, replace(step, particles=new))
    case _:
      raise TypeError(f"unsupported step type {type(step).__name__}")


def apply_body_transform(
  step: StepT,
  T_off: np.ndarray,
  tangent_convention: TangentConvention | None = None,
  tangent_order: TangentOrder | None = None,
) -> StepT:
  """Right-multiply each pose by ``T_off`` to re-express it in a new body frame.

  Given ``T_world_body_old`` and ``T_off = T_body_old__body_new`` (the pose of
  the new body frame as seen from the old), the corrected pose is
  ``T_world_body_new = T_world_body_old * T_off``. This is the dual of
  alignment, which left-multiplies; the tangent transforms differently:

  - right-perturbation: the covariance C becomes ``A C A^T``, with A the SE(3)
    adjoint of the inverse of ``T_off``.
  - left-perturbation: the covariance is unchanged.

  Under right-perturbation the error moves past ``T_off``:
  ``mean * Exp(error) * T_off = mean * T_off * Exp(A error)``. Under
  left-perturbation it is on the other side, so only the mean changes.
  """
  R_off = T_off[:3, :3]
  t_off = T_off[:3, 3]

  def _new_mean(
    t: np.ndarray, q_xyzw: np.ndarray
  ) -> tuple[np.ndarray, np.ndarray]:
    R_mean = Rotation.from_quat(q_xyzw).as_matrix()
    new_t = R_mean @ t_off + t
    new_R = R_mean @ R_off
    return new_t, Rotation.from_matrix(new_R).as_quat()

  match step:
    case DeterministicStep():
      new_t, new_q = _new_mean(step.translation, step.quat_xyzw)
      return cast(
        StepT,
        DeterministicStep(
          timestamp=step.timestamp, translation=new_t, quat_xyzw=new_q
        ),
      )

    case GaussianStep():
      if tangent_convention is None or tangent_order is None:
        raise ValueError(
          "gaussian body-frame transform needs tangent convention and order"
        )
      new_t, new_q = _new_mean(step.translation, step.quat_xyzw)
      if tangent_convention is TangentConvention.RIGHT:
        Ad_inv = adjoint(invert(T_off), tangent_order)
        new_cov = Ad_inv @ step.covariance @ Ad_inv.T
      else:
        new_cov = step.covariance.copy()
      return cast(
        StepT,
        GaussianStep(
          timestamp=step.timestamp,
          translation=new_t,
          quat_xyzw=new_q,
          covariance=new_cov,
        ),
      )

    case EnsembleStep():
      new = step.particles.copy()
      rots = Rotation.from_quat(step.particles[:, 3:]).as_matrix()
      new[:, :3] = step.particles[:, :3] + np.einsum("nij,j->ni", rots, t_off)
      new_rots = np.einsum("nij,jk->nik", rots, R_off)
      new[:, 3:] = Rotation.from_matrix(new_rots).as_quat()
      return cast(StepT, replace(step, particles=new))
    case _:
      raise TypeError(f"unsupported step type {type(step).__name__}")
