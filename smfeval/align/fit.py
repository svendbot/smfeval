r"""Alignment transform fitting on matched mean trajectories.

The gauge freedom of the estimate is fitted. Each case has a closed-form solution:

- ``none``: nothing.
- ``position_yaw``: the yaw from the horizontal positions, then the translation.
- ``position_orientation``: Kabsch (1976).
- ``position_orientation_scale``: Umeyama (1991).

References:
-----------
Kabsch, W. (1976). *A solution for the best rotation to relate two sets
of vectors*. Acta Crystallographica A 32(5), 922-923.

Umeyama, S. (1991). *Least-squares estimation of transformation
parameters between two point patterns*. IEEE TPAMI 13(4), 376-380.
"""

from dataclasses import dataclass

import numpy as np

from smfeval.format import GaugeFreedom
from smfeval.se3.lie import homogeneous


@dataclass
class AlignmentFit:
  mode: GaugeFreedom
  transform: np.ndarray  # 4x4
  scale: float  # 1.0 unless the scale is fitted
  dof_removed: int
  residuals: np.ndarray  # per-pair Euclidean residual after alignment

  @property
  def fitted_translation(self) -> np.ndarray:
    return self.transform[:3, 3]

  @property
  def fitted_rotation(self) -> np.ndarray:
    return self.transform[:3, :3]


_DOF: dict[GaugeFreedom, int] = {
  GaugeFreedom.NONE: 0,
  GaugeFreedom.POSITION_YAW: 4,
  GaugeFreedom.POSITION_ORIENTATION: 6,
  GaugeFreedom.POSITION_ORIENTATION_SCALE: 7,
}


def wider_gauge_freedom(a: GaugeFreedom, b: GaugeFreedom) -> GaugeFreedom:
  """What to fit between two filters: the larger of their gauge freedoms."""
  return max(a, b, key=_DOF.__getitem__)


def fit_alignment(
  est_positions: np.ndarray, ref_positions: np.ndarray, mode: GaugeFreedom
) -> AlignmentFit:
  """Fit T (and scale) so that ``scale * R @ est + t`` is closest to ref."""
  if est_positions.shape != ref_positions.shape:
    raise ValueError("position arrays must have identical shape")
  if est_positions.ndim != 2 or est_positions.shape[1] != 3:
    raise ValueError("expected (N, 3) position arrays")

  if mode is GaugeFreedom.NONE:
    residuals = np.linalg.norm(est_positions - ref_positions, axis=1)
    return AlignmentFit(mode, np.eye(4), 1.0, 0, residuals)

  if mode is GaugeFreedom.POSITION_ORIENTATION:
    R, t, s = _kabsch_umeyama(est_positions, ref_positions, with_scale=False)
  elif mode is GaugeFreedom.POSITION_ORIENTATION_SCALE:
    R, t, s = _kabsch_umeyama(est_positions, ref_positions, with_scale=True)
  else:
    R, t, s = _position_yaw_fit(est_positions, ref_positions)

  T = homogeneous(R, t)
  aligned = (s * (R @ est_positions.T)).T + t
  residuals = np.linalg.norm(aligned - ref_positions, axis=1)
  return AlignmentFit(mode, T, float(s), _DOF[mode], residuals)


def _kabsch_umeyama(
  src: np.ndarray, dst: np.ndarray, with_scale: bool
) -> tuple[np.ndarray, np.ndarray, float]:
  """Kabsch-Umeyama. Returns R, t, s such that s * R @ src + t is closest to dst.

  Kabsch (1976) gives the optimal rotation; Umeyama (1991) extends it with
  a closed-form scale. With `with_scale=False` this is the rigid Kabsch
  algorithm; with `with_scale=True` it is the full Sim(3) Umeyama fit.
  """
  n = src.shape[0]
  mu_src = src.mean(axis=0)
  mu_dst = dst.mean(axis=0)
  src_c = src - mu_src
  dst_c = dst - mu_dst
  cov = (dst_c.T @ src_c) / n
  U, D, Vt = np.linalg.svd(cov)
  S = np.eye(3)
  if np.linalg.det(U) * np.linalg.det(Vt) < 0:
    S[2, 2] = -1.0
  R = U @ S @ Vt
  if with_scale:
    var_src = (src_c**2).sum() / n
    s = float((D * np.diag(S)).sum() / var_src) if var_src > 0 else 1.0
  else:
    s = 1.0
  t = mu_dst - s * R @ mu_src
  return R, t, s


def _position_yaw_fit(
  src: np.ndarray, dst: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
  """Closed-form: solve yaw via 2D Procrustes on (x,y), then translation in 3D."""
  src_xy = src[:, :2]
  dst_xy = dst[:, :2]
  mu_src = src_xy.mean(axis=0)
  mu_dst = dst_xy.mean(axis=0)
  src_c = src_xy - mu_src
  dst_c = dst_xy - mu_dst
  cov = dst_c.T @ src_c  # 2x2
  U, _, Vt = np.linalg.svd(cov)
  S = np.eye(2)
  if np.linalg.det(U) * np.linalg.det(Vt) < 0:
    S[1, 1] = -1.0
  R2 = U @ S @ Vt
  yaw = float(np.arctan2(R2[1, 0], R2[0, 0]))
  c, s = np.cos(yaw), np.sin(yaw)
  R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
  src_mean = src.mean(axis=0)
  dst_mean = dst.mean(axis=0)
  t = dst_mean - R @ src_mean
  return R, t, 1.0
