r"""Sample-based unbiased estimators for kernel scores (Gneiting & Raftery, 2007, section 5).

Uniform code path for ensembles (native) and Gaussians (sampled): both
end up as point clouds, then the same estimator runs.

References:
-----------
Gneiting, T. & Raftery, A. E. (2007). *Strictly proper scoring rules,
prediction, and estimation*. JASA 102(477), 359-378.
"""

import numpy as np
from scipy.spatial.distance import pdist, squareform


def sample_gaussian_tangent(
  mean: np.ndarray, cov: np.ndarray, n: int, rng: np.random.Generator
) -> np.ndarray:
  """Return n samples from N(mean, cov) (no manifold-Exp; caller decides)."""
  L = np.linalg.cholesky(cov + 1e-12 * np.eye(cov.shape[0]))
  z = rng.standard_normal(size=(n, cov.shape[0]))
  return mean + z @ L.T


def energy_score_estimator(
  samples: np.ndarray,
  observation: np.ndarray,
  weights: np.ndarray | None = None,
) -> float:
  r"""Energy score of a point cloud, optionally weighted.

  :math:`\mathrm{ES}(F, y) = \mathbb{E}\lVert X-y\rVert - \tfrac12\mathbb{E}\lVert X-X'\rVert`.

  For samples :math:`x_1, \ldots, x_m \stackrel{iid}{\sim} F`,

  .. math::

     \widehat{\mathrm{ES}}
     = \frac{1}{m}\sum_{i=1}^{m} \lVert x_i - y\rVert
       - \frac{1}{m(m-1)}\sum_{i \neq j} \lVert x_i - x_j\rVert.

  The :math:`\tfrac{1}{m(m-1)}` weighting (rather than :math:`1/m^2`)
  yields the unbiased U-statistic estimator.

  With ``weights`` (probabilities summing to 1) the cloud is not a sample
  from the belief, it *is* the belief, so the score is the exact one for that
  discrete distribution:
  :math:`\sum_i w_i\lVert x_i-y\rVert - \tfrac12\sum_{i,j} w_i w_j\lVert x_i-x_j\rVert`.
  The U-statistic correction would be wrong here: it is discontinuous as the
  weight collapses onto one particle.

  References:
  -----------
  Gneiting & Raftery (2007), eqs. (21)-(22).
  """
  m = samples.shape[0]
  if m == 0:
    return float("nan")
  diffs = samples - observation
  dists = np.linalg.norm(diffs, axis=1)
  if weights is not None:
    spread = weights @ squareform(pdist(samples), checks=False) @ weights
    return float(weights @ dists - 0.5 * spread)
  term1 = float(dists.mean())
  if m == 1:
    return term1
  # pdist gives the strict upper triangle: no diagonal, half the work of
  # the full m x m matrix; both triangles sum to twice it.
  term2 = float(2.0 * pdist(samples).sum() / (m * (m - 1)))
  return term1 - 0.5 * term2


def crps_estimator(
  samples: np.ndarray,
  observation: float,
  weights: np.ndarray | None = None,
) -> float:
  r"""Univariate CRPS of a point cloud, optionally weighted.

  :math:`\mathrm{CRPS}(F, y) = \mathbb{E}|X-y| - \tfrac12\mathbb{E}|X-X'|`
  (the 1-D specialisation of the energy score, with the same treatment of
  ``weights`` as :func:`energy_score_estimator`).

  References:
  -----------
  Gneiting & Raftery (2007), eq. (20).
  """
  m = samples.size
  if m == 0:
    return float("nan")
  dists = np.abs(samples - observation)
  if weights is not None:
    # sum_{i<j} w_i w_j (x_(j) - x_(i)) = sum_i w_i x_(i) (W_below - W_above)
    rank = np.argsort(samples)
    xs, w = samples[rank], weights[rank]
    cum = np.cumsum(w)
    half_spread = (w * xs) @ ((cum - w) - (cum[-1] - cum))
    return float(weights @ dists - half_spread)
  term1 = float(dists.mean())
  if m == 1:
    return term1
  # In 1-D the pairwise sum has an O(m log m) closed form on the order
  # statistics: sum_{i<j}(x_(j) - x_(i)) = sum_i (2i - m + 1) x_(i).
  xs = np.sort(samples.ravel())
  coef = 2.0 * np.arange(m) - (m - 1)
  term2 = float(2.0 * (coef * xs).sum() / (m * (m - 1)))
  return term1 - 0.5 * term2
