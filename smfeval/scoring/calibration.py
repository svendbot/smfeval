r"""Calibration diagnostics.

- Mahalanobis coverage of the translation residual under the predictive
  :math:`\Sigma_t` (proper ellipsoidal credible region, :math:`\chi^2_3`
  threshold), with an exact binomial test of the realised hit rate against
  the nominal level
- standardized residuals (Mahalanobis form)

Orthogonal to scoring rules: scoring rules (e.g. CRPS, log score) reward
sharpness conditional on the reference landing in support, while calibration
tests whether the stated uncertainty is the right *size* independent of
sharpness. A sharp but overconfident predictor scores well on CRPS yet fails
calibration; a wide but well-shaped one is the reverse.

Coverage is the fraction of poses whose reference lands inside the nominal
:math:`1-\alpha` credible ellipsoid. For independent poses under a calibrated
belief the hit count is Binomial(:math:`n, 1-\alpha`), and ``coverage_p`` is the
two-sided exact binomial p-value against that null (Clopper & Pearson, 1934).
Consecutive poses are not independent, so the test runs on the effective
sample size :math:`n/\tau`, with :math:`\tau` the autocorrelation time of the
squared Mahalanobis distances. Orientation is not scored (proper scores on SO(3) carry
intractable normalisers; the full argument is in a forthcoming paper).

References:
-----------
Clopper, C. J. & Pearson, E. S. (1934). *The use of confidence or fiducial
limits illustrated in the case of the binomial*. Biometrika 26(4), 404-413.

Mahalanobis, P. C. (1936). *On the generalised distance in statistics*.
Proc. National Institute of Sciences of India 2(1), 49-55.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import binomtest, chi2

from smfeval.format import TangentConvention, TangentOrder
from smfeval.scoring.summary import autocorrelation_time
from smfeval.scoring.tails import tail_test
from smfeval.se3.lie import is_positive_definite, pose_residual, trans_slice
from smfeval.steps import EnsembleStep, GaussianStep, Step


@dataclass
class CalibrationResult:
  coverage: float
  nominal_coverage: float
  n_coverage: int  # poses with a usable Sigma_t
  n_eff: float  # n_coverage over the autocorrelation time (the binomial n)
  coverage_p: float  # two-sided exact binomial p vs the nominal level
  z_translation_mean: float
  z_translation_std: float
  k: float  # covariance scale gap: median NEES over its chi2_3 value
  tail_ratio: float  # 1 when one scale factor explains the NEES
  heavy_tailed: bool  # tail_ratio above 1 beyond its sampling noise


def _whitened_translation_residual(
  step: Step,
  ref_t: np.ndarray,
  ref_q: np.ndarray,
  order: TangentOrder,
  convention: TangentConvention = TangentConvention.RIGHT,
) -> np.ndarray | None:
  r"""Cholesky-whitened translation residual.

  Returns :math:`z = L^{-1}\rho` where :math:`\Sigma_t = L L^\top` is the
  predictive translation covariance.

  Under Gaussian predictives :math:`\Sigma_t` is read from the step; for
  ensembles the weighted sample covariance plays its role (the Gaussian fit
  to the support — exact under Gaussian ensembles, defensible otherwise).
  From the same ``z`` callers derive both the squared Mahalanobis distance
  :math:`z^\top z \sim \chi^2_3` (used for the ellipsoidal coverage check) and
  the dim-normalised z-score :math:`\lVert z\rVert / \sqrt{d}` (a scaled
  :math:`\chi_3`: mean 0.92, std 0.39 under H0).

  Returns ``None`` for deterministic predictives, ensembles with an effective
  size below 4, or a :math:`\Sigma_t` that is not positive definite.
  """
  match step:
    case GaussianStep():
      xi = pose_residual(step.translation, step.quat_xyzw, ref_t, ref_q, order)
      rho = xi[trans_slice(order)]
      cov_t = step.body_position_covariance(order, convention)
    case EnsembleStep() if step.n_eff >= 4:
      positions = step.particles[:, :3]
      rho = ref_t - step.translation
      cov_t = np.cov(positions, rowvar=False, aweights=step.probabilities)
    case _:
      return None
  cov_t = (cov_t + cov_t.T) / 2
  if not is_positive_definite(cov_t):
    return None
  return np.linalg.solve(np.linalg.cholesky(cov_t), rho)


def translation_nees(
  step: Step,
  ref_t: np.ndarray,
  ref_q: np.ndarray,
  order: TangentOrder,
  convention: TangentConvention = TangentConvention.RIGHT,
) -> float | None:
  """Dof-3 NEES of one pose; ``None`` where it has no usable covariance."""
  z = _whitened_translation_residual(step, ref_t, ref_q, order, convention)
  return None if z is None else float(z @ z)


def _coverage_p(coverage: float, n_eff: float, nominal: float) -> float:
  """Two-sided exact binomial p for ``coverage`` over ``n_eff`` trials."""
  if n_eff == 0:
    return float("nan")
  n = max(1, round(n_eff))
  return float(binomtest(round(coverage * n), n, nominal).pvalue)


def calibrate(
  pred_steps: Sequence[Step],
  ref_translations: np.ndarray,
  ref_quats: np.ndarray,
  tangent_order: TangentOrder = TangentOrder.TRANS_ROT,
  tangent_convention: TangentConvention = TangentConvention.RIGHT,
  alpha: float = 0.1,
) -> CalibrationResult:
  r"""Ellipsoidal coverage and standardized residuals over matched poses.

  Poses whose predictive :math:`\Sigma_t` is unusable (deterministic steps,
  undersized ensembles, singular covariance) contribute to neither the
  coverage nor the z-score.
  """
  z_t: list[float] = []
  d2: list[float] = []
  chi2_threshold = float(chi2.ppf(1.0 - alpha, df=3))
  for step, ref_t, ref_q in zip(
    pred_steps, ref_translations, ref_quats, strict=True
  ):
    z = _whitened_translation_residual(
      step, ref_t, ref_q, tangent_order, tangent_convention
    )
    if z is None:
      continue
    d2.append(float(z @ z))
    # z-score reported for Gaussian only (chi-distribution interpretation).
    if isinstance(step, GaussianStep):
      z_t.append(float(np.linalg.norm(z) / np.sqrt(z.size)))

  z_t_arr = np.array(z_t)
  n_cov = len(d2)
  n_eff = n_cov / autocorrelation_time(d2)
  nominal = 1.0 - alpha
  cov = float(np.mean(np.array(d2) <= chi2_threshold)) if d2 else float("nan")
  z_mean = float(z_t_arr.mean()) if z_t_arr.size else float("nan")
  z_std = float(z_t_arr.std(ddof=1)) if z_t_arr.size > 1 else float("nan")

  tail = tail_test(np.array(d2))

  return CalibrationResult(
    coverage=cov,
    nominal_coverage=nominal,
    n_coverage=n_cov,
    n_eff=n_eff,
    coverage_p=_coverage_p(cov, n_eff, nominal),
    z_translation_mean=z_mean,
    z_translation_std=z_std,
    k=float(np.median(d2) / chi2.ppf(0.5, df=3)) if d2 else float("nan"),
    tail_ratio=tail.ratio,
    heavy_tailed=tail.heavy,
  )
