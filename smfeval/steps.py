from dataclasses import dataclass

import numpy as np

from smfeval.format import TangentConvention, TangentOrder, WeightFormat
from smfeval.se3.lie import body_position_covariance, position_covariance


@dataclass
class GaussianStep:
  timestamp: float
  translation: np.ndarray
  quat_xyzw: np.ndarray
  covariance: np.ndarray

  def position_covariance(
    self, order: TangentOrder, convention: TangentConvention
  ) -> np.ndarray:
    """World-frame (3, 3) position covariance."""
    return position_covariance(
      self.translation, self.quat_xyzw, self.covariance, order, convention
    )

  def body_position_covariance(
    self, order: TangentOrder, convention: TangentConvention
  ) -> np.ndarray:
    """Body-frame (3, 3) position covariance."""
    return body_position_covariance(
      self.translation, self.quat_xyzw, self.covariance, order, convention
    )


@dataclass
class EnsembleStep:
  """Particles at one timestep, with weights in the filter's native form.

  ``weight_format`` decides how the weights are read; the sign of the values
  does not. Unnormalized log weights are routinely all-positive, so guessing
  from the sign silently misreads them as linear.
  """

  timestamp: float
  particles: np.ndarray
  weights: np.ndarray | None
  weight_format: WeightFormat = WeightFormat.LINEAR

  @property
  def probabilities(self) -> np.ndarray | None:
    """Weights as linear probabilities summing to 1; None when unweighted."""
    if self.weights is None:
      return None
    w = self.weights
    with np.errstate(invalid="ignore"):
      if self.weight_format is WeightFormat.LOG:
        w = np.exp(w - w.max())
      total = w.sum()
    return w / total if total > 0 else np.full(w.shape, np.nan)

  @property
  def translation(self) -> np.ndarray:
    """Weighted mean position: the point estimate alignment is fitted to."""
    return np.average(self.particles[:, :3], axis=0, weights=self.probabilities)

  @property
  def n_eff(self) -> float:
    r"""Effective sample size :math:`1/\sum_i w_i^2` (Kong, Liu & Wong, 1994)."""
    p = self.probabilities
    return float(len(self.particles)) if p is None else float(1.0 / (p @ p))


@dataclass
class DeterministicStep:
  timestamp: float
  translation: np.ndarray
  quat_xyzw: np.ndarray


Step = GaussianStep | EnsembleStep | DeterministicStep
