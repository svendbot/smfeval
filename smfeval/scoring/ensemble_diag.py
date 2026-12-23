r"""Ensemble degeneracy diagnostics.

Effective sample size :math:`N_\mathrm{eff}` and unique-particle counts.

The effective sample size for self-normalised importance / particle
weights was introduced by Kong, Liu & Wong (1994) and popularised in
sequential Monte Carlo by Liu & Chen (1995):

.. math::

   N_\mathrm{eff} = \frac{1}{\sum_{i=1}^{N} w_i^2},
   \qquad \sum_i w_i = 1.

References:
-----------
Kong, A., Liu, J. S. & Wong, W. H. (1994). *Sequential imputations and
Bayesian missing data problems*. JASA 89(425), 278–288.

Liu, J. S. & Chen, R. (1995). *Blind deconvolution via sequential
imputations*. JASA 90(430), 567–576.
"""

from dataclasses import dataclass

import numpy as np

from smfeval.steps import EnsembleStep


@dataclass
class EnsembleDiagnostic:
  n_nominal: int  # max ensemble size across timesteps
  n_eff: np.ndarray  # per-timestep effective sample size
  n_unique: np.ndarray  # per-timestep unique-particle count
  degeneracy_fraction: float  # fraction of timesteps with N_eff < N/10


def _unique_count(particles: np.ndarray, tol: float) -> int:
  """Count distinct rows under tolerance-quantized hashing."""
  if particles.size == 0:
    return 0
  quantized = np.round(particles / tol).astype(np.int64)
  return len({tuple(row) for row in quantized})


def ensemble_diagnostics(
  steps: list[EnsembleStep], tol: float = 1e-6
) -> EnsembleDiagnostic:
  n_eff = np.zeros(len(steps))
  n_unique = np.zeros(len(steps), dtype=int)
  n_max = 0
  for k, step in enumerate(steps):
    n_max = max(n_max, step.particles.shape[0])
    n_eff[k] = step.n_eff
    n_unique[k] = _unique_count(step.particles, tol)
  if n_max == 0:
    deg = 0.0
  else:
    threshold = n_max / 10.0
    deg = float((n_eff < threshold).mean()) if n_eff.size else 0.0
  return EnsembleDiagnostic(
    n_nominal=n_max,
    n_eff=n_eff,
    n_unique=n_unique,
    degeneracy_fraction=deg,
  )
