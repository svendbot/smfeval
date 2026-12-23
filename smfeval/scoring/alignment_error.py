"""How well the fitted alignment is known at the scored poses.

The scores treat the alignment as exact. It is an estimate, and its error grows
with the distance from the poses it was fitted on, so a fit on a short prefix
can make an honest filter look badly over-confident further along.
"""

import numpy as np

from smfeval.align.fit import AlignmentFit
from smfeval.format import GaugeFreedom
from smfeval.scoring.summary import autocorrelation_time
from smfeval.se3.lie import hat_so3


def _jacobian(points: np.ndarray, mode: GaugeFreedom) -> np.ndarray:
  """d(position)/d(alignment) at centred points, (n, 3, dof)."""
  rot = -np.array([hat_so3(p) for p in points])
  columns = {
    GaugeFreedom.POSITION_ORIENTATION: [rot],
    GaugeFreedom.POSITION_YAW: [rot[:, :, 2:]],
    GaugeFreedom.POSITION_ORIENTATION_SCALE: [rot, points[:, :, None]],
  }[mode]
  eye = np.broadcast_to(np.eye(3), (len(points), 3, 3))
  return np.concatenate([eye, *columns], axis=2)


def alignment_sigma(
  fit: AlignmentFit,
  fit_est: np.ndarray,
  fit_ref: np.ndarray,
  scored_est: np.ndarray,
) -> np.ndarray:
  """Per-axis sigma of the alignment error at each scored pose, in metres.

  Linearized least squares: the residuals of the fit give the noise, and their
  autocorrelation the effective number of poses. Positions are the aligned
  estimate's. Infinite where the fit poses leave a degree of freedom open.
  """
  if fit.dof_removed == 0:
    return np.zeros(len(scored_est))
  spare = fit_est.size - fit.dof_removed
  if spare <= 0:
    return np.full(len(scored_est), np.inf)
  residual = fit_ref - fit_est
  tau = np.mean([autocorrelation_time(r) for r in residual.T])
  noise = float((residual**2).sum()) / spare * tau

  centre = fit_est.mean(axis=0)
  J = _jacobian(fit_est - centre, fit.mode)
  try:
    cov = np.linalg.inv(np.einsum("nij,nik->jk", J, J)) * noise
  except np.linalg.LinAlgError:
    return np.full(len(scored_est), np.inf)
  J = _jacobian(scored_est - centre, fit.mode)
  var = np.einsum("nij,jk,nik->n", J, cov, J) / 3.0
  return np.sqrt(np.maximum(var, 0.0))
