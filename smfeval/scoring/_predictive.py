"""Predictive translation cloud shared by the sampled scores.

Single source of truth for turning a belief into world-frame positions; the
downstream rules pick which scalar to compute.
"""

import numpy as np

from smfeval.format import TangentConvention, TangentOrder
from smfeval.scoring._kernel import sample_gaussian_tangent
from smfeval.steps import DeterministicStep, EnsembleStep, GaussianStep, Step


def translation_samples(
  step: Step,
  n: int,
  rng: np.random.Generator,
  order: TangentOrder,
  convention: TangentConvention = TangentConvention.RIGHT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
  """Returns (positions, mean, weights); weights is None when equal."""
  match step:
    case GaussianStep():
      cov_p = step.position_covariance(order, convention)
      s = sample_gaussian_tangent(step.translation, cov_p, n, rng)
      return s, step.translation, None
    case EnsembleStep():
      s = step.particles[:, :3]
      return s, step.translation, step.probabilities
    case DeterministicStep():
      return step.translation[None, :], step.translation, None
