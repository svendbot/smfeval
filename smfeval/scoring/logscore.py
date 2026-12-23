r"""Closed-form Gaussian log score on the translation marginal.

The logarithmic (or *ignorance*) score :math:`-\log f(y)` was introduced
by Good (1952) and is strictly proper (Gneiting & Raftery, 2007).

We score the 3-D translation block of the SE(3) belief. Orientation is
not scored: a proper score on SO(3) needs a belief density whose
normaliser is intractable for the natural rotation families (the full
argument is in a forthcoming paper). The translation marginal of the
pose Gaussian is the
Gaussian on the translation sub-vector with the matching sub-covariance,
obtained by indexing the residual and covariance with
:func:`smfeval.se3.lie.trans_slice`.

References:
-----------
Good, I. J. (1952). *Rational decisions*. JRSS B 14(1), 107–114.

Gneiting, T. & Raftery, A. E. (2007). *Strictly proper scoring rules,
prediction, and estimation*. JASA 102(477), 359–378.
"""

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
from scipy.special import gammaln
from scipy.stats import chi2

from smfeval.format import TangentConvention, TangentOrder
from smfeval.scoring.summary import autocorrelation_time
from smfeval.se3.lie import (
  is_positive_definite,
  pose_residual,
  trans_slice,
)
from smfeval.steps import GaussianStep, Step


@dataclass
class GaussianLogScore:
  r"""Translation-marginal negative log density (smaller is better)."""

  translation: float

  def to_dict(self) -> dict[str, float]:
    return asdict(self)


def gaussian_log_score(
  step: GaussianStep,
  ref_translation: np.ndarray,
  ref_quat_xyzw: np.ndarray,
  tangent_order: TangentOrder = TangentOrder.TRANS_ROT,
  tangent_convention: TangentConvention = TangentConvention.RIGHT,
) -> GaussianLogScore:
  r"""Translation-marginal negative log density of the reference under the belief.

  With residual :math:`\xi = \log_{T_\mathrm{mean}}(T_\mathrm{obs})
  \in \mathbb{R}^6`, covariance :math:`\Sigma \in \mathbb{R}^{6\times 6}`,
  and translation selector :math:`I_t` (as configured by ``tangent_order``),

  .. math::

     -\log p(\xi_{I_t}) = \tfrac12\bigl(\xi_{I_t}^\top \Sigma_{I_t I_t}^{-1}
       \xi_{I_t} + \log\det\Sigma_{I_t I_t} + 3\log 2\pi\bigr).

  The marginal density is the joint with the rotation block integrated
  out, which for a Gaussian is the translation sub-vector under the
  matching sub-covariance. A ``left_perturbation`` covariance is first
  mapped to the right tangent, so both conventions give the same score.
  """
  dec = gaussian_log_score_components(
    step, ref_translation, ref_quat_xyzw, tangent_order, tangent_convention
  )
  return GaussianLogScore(translation=dec.translation.log_score)


@dataclass
class ScoreComponents:
  r"""Log-score and its additive calibration/sharpness split for one slice.

  The Gaussian log score decomposes exactly:

  .. math::
     -\log p = \underbrace{\tfrac12\,\xi^\top\Sigma^{-1}\xi}_{\text{calibration}}
       + \underbrace{\tfrac12\bigl(\log\det\Sigma + d\log 2\pi\bigr)}_{\text{sharpness}}.

  ``calibration`` is :math:`\tfrac12` the NEES (``nees`` exposed raw, since
  :math:`\mathbb{E}[\text{NEES}]=d` under a calibrated belief gives it a
  Σ-independent reference the raw score lacks); ``sharpness`` is the
  log-volume penalty. ``log_score == calibration + sharpness``. All three are
  ``inf`` when :math:`\Sigma` is not positive definite.
  """

  log_score: float
  calibration: float
  sharpness: float
  nees: float
  dof: int

  def to_dict(self) -> dict[str, float]:
    return asdict(self)


@dataclass
class DecomposedLogScore:
  r"""Translation log score with its calibration/sharpness split."""

  translation: ScoreComponents

  def to_dict(self) -> dict[str, dict[str, float]]:
    return asdict(self)


def _score_components(xi: np.ndarray, cov: np.ndarray) -> ScoreComponents:
  r"""Split :math:`-\log\mathcal N(\xi;0,\Sigma)` into calibration + sharpness."""
  d = cov.shape[0]
  if not is_positive_definite(cov):
    return ScoreComponents(
      log_score=float("inf"),
      calibration=float("inf"),
      sharpness=float("inf"),
      nees=float("inf"),
      dof=d,
    )
  logdet = float(np.linalg.slogdet(cov)[1])
  nees = float(xi @ np.linalg.solve(cov, xi))
  calibration = 0.5 * nees
  sharpness = 0.5 * (logdet + d * np.log(2.0 * np.pi))
  return ScoreComponents(
    log_score=calibration + sharpness,
    calibration=calibration,
    sharpness=sharpness,
    nees=nees,
    dof=d,
  )


def gaussian_log_score_components(
  step: GaussianStep,
  ref_translation: np.ndarray,
  ref_quat_xyzw: np.ndarray,
  tangent_order: TangentOrder = TangentOrder.TRANS_ROT,
  tangent_convention: TangentConvention = TangentConvention.RIGHT,
) -> DecomposedLogScore:
  r"""Translation log score split into calibration/sharpness.

  Same residual/covariance as :func:`gaussian_log_score`; this variant exposes
  the two additive components so attribution can read the calibration term
  (graded, χ²-referenced) while the raw score remains the proper headline.
  """
  xi = pose_residual(
    step.translation,
    step.quat_xyzw,
    ref_translation,
    ref_quat_xyzw,
    tangent_order,
  )
  return DecomposedLogScore(
    translation=_score_components(
      xi[trans_slice(tangent_order)],
      step.body_position_covariance(tangent_order, tangent_convention),
    ),
  )


def translation_components(
  steps: Sequence[Step],
  ref_translations: np.ndarray,
  ref_quats: np.ndarray,
  tangent_order: TangentOrder = TangentOrder.TRANS_ROT,
  tangent_convention: TangentConvention = TangentConvention.RIGHT,
) -> list[ScoreComponents]:
  """Per-step translation :class:`ScoreComponents` over the Gaussian entries.

  Non-Gaussian steps are skipped, mirroring the CLI's scoring policy.
  """
  return [
    gaussian_log_score_components(
      s, ref_t, ref_q, tangent_order, tangent_convention
    ).translation
    for s, ref_t, ref_q in zip(steps, ref_translations, ref_quats, strict=True)
    if isinstance(s, GaussianStep)
  ]


def batched_score_components(
  residuals: np.ndarray, covs: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  r"""Batched :func:`_score_components` over stacked residuals/covariances.

  Returns ``(nees, calibration, sharpness)`` arrays of shape ``(n,)`` for
  ``residuals`` of shape ``(n, d)`` and ``covs`` of shape ``(n, d, d)``.
  Entries are ``nan`` where the residual or covariance is non-finite or
  :math:`\Sigma` is not positive definite, so the calibration/sharpness
  split and the non-PD handling live here for every batched consumer.
  """
  n, d = residuals.shape
  nees = np.full(n, np.nan)
  sharpness = np.full(n, np.nan)
  ok = np.isfinite(residuals).all(axis=1) & is_positive_definite(covs)
  if ok.any():
    logdet = np.linalg.slogdet(covs[ok])[1]
    sol = np.linalg.solve(covs[ok], residuals[ok, :, None])[:, :, 0]
    nees[ok] = np.einsum("ij,ij->i", residuals[ok], sol)
    sharpness[ok] = 0.5 * (logdet + d * np.log(2.0 * np.pi))
  return nees, 0.5 * nees, sharpness


def student_t_neg_log_density(
  xi: np.ndarray, cov: np.ndarray, nu: float
) -> float:
  r"""Negative log density under a covariance-matched multivariate Student-t.

  Scores :math:`\xi` under a Student-t whose *covariance equals* ``cov``
  (a covariance-matched heavy-tailed belief).

  The t scale matrix is :math:`S=\Sigma\,(\nu-2)/\nu` (needs :math:`\nu>2`), so
  the belief keeps the published second moment but has heavier tails; the
  Gaussian is the :math:`\nu\to\infty` limit. The Mahalanobis term enters as
  :math:`\tfrac{\nu+d}{2}\log(1+m/\nu)` — logarithmic in :math:`m`, so a tail
  outlier contributes :math:`\sim\log m` instead of :math:`m` (bounded
  influence). This is the score-side analogue of a robust (Student-t) likelihood
  — `do(robust likelihood)` evaluated on the published belief, no filter re-run.
  Returns ``inf`` for non-PD ``cov``.
  """
  nees, _, sharpness = batched_score_components(xi[None], cov[None])
  if not np.isfinite(nees[0]):
    return float("inf")
  return float(_student_t_nll(nees, sharpness, cov.shape[0], nu)[0])


def _student_t_nll(
  nees: np.ndarray, sharpness: np.ndarray, d: int, nu: float
) -> np.ndarray:
  """The closed form above, from the Gaussian split of the same residuals."""
  shrink = (nu - 2.0) / nu  # scale matrix S = shrink * cov
  half_logdet = sharpness - 0.5 * d * np.log(2.0 * np.pi / shrink)
  return (
    gammaln(nu / 2.0)
    - gammaln((nu + d) / 2.0)
    + 0.5 * d * np.log(nu * np.pi)
    + half_logdet
    + 0.5 * (nu + d) * np.log1p(nees / (shrink * nu))
  )


def student_t_logscore_sweep(
  steps: list,
  ref_translations: np.ndarray,
  ref_quats: np.ndarray,
  nus: list[float],
  tangent_order: TangentOrder = TangentOrder.TRANS_ROT,
  tangent_convention: TangentConvention = TangentConvention.RIGHT,
) -> tuple[np.ndarray, dict[float, np.ndarray]]:
  """Per-step Gaussian and covariance-matched Student-t negative log densities.

  Returns ``(gaussian_nll, {nu: student_t_nll})`` over the GaussianStep entries,
  skipping non-Gaussian steps; nan where the covariance is not positive
  definite. The Gaussian column is the nu->inf limit.
  """
  ti = trans_slice(tangent_order)
  pairs = [
    (
      pose_residual(
        s.translation,
        s.quat_xyzw,
        ref_t,
        ref_q,
        tangent_order,
      )[ti],
      s.body_position_covariance(tangent_order, tangent_convention),
    )
    for s, ref_t, ref_q in zip(steps, ref_translations, ref_quats, strict=True)
    if isinstance(s, GaussianStep)
  ]
  xi = np.array([p[0] for p in pairs]).reshape(-1, 3)
  cov = np.array([p[1] for p in pairs]).reshape(-1, 3, 3)
  nees, calibration, sharpness = batched_score_components(xi, cov)
  return calibration + sharpness, {
    nu: _student_t_nll(nees, sharpness, 3, nu) for nu in nus
  }


@dataclass
class AneesResult:
  r"""Average-NEES consistency test against the two-sided χ² interval.

  For ``n`` independent NEES values each :math:`\sim\chi^2_d` under a calibrated
  belief, :math:`n\cdot\text{ANEES}\sim\chi^2_{nd}`, giving the acceptance
  interval :math:`[\chi^2_{nd,\alpha/2}/n,\ \chi^2_{nd,1-\alpha/2}/n]` for ANEES.
  Trajectory errors drift, so consecutive poses are not independent and that
  interval is far too narrow. The interval therefore uses
  :math:`n_\mathrm{eff} = n/\tau` in place of ``n``, with :math:`\tau` the
  autocorrelation time of the NEES series (which must be in time order).
  ``anees > hi`` ⇒ ``optimistic`` (over-confident: error exceeds Σ);
  ``anees < lo`` ⇒ ``conservative`` (under-confident: Σ too large);
  otherwise ``consistent``. Non-finite NEES values (non-PD Σ) are dropped.
  """

  anees: float
  dof: int
  n: int
  lo: float
  hi: float
  verdict: str
  # Robust companion to the mean ANEES (outlier-dominated): it sits at the
  # chi2 median (2.37 for dof 3) when the bulk is calibrated, so
  # median << anees flags tail over-confidence.
  median: float = float("nan")
  n_eff: float = float("nan")  # n over the autocorrelation time

  def to_dict(self) -> dict[str, float | int | str]:
    return asdict(self)


def anees_consistency(
  nees_values: np.ndarray, dof: int, alpha: float = 0.05, overlap: int = 0
) -> AneesResult:
  r"""Two-sided χ² consistency verdict for a sequence of per-step NEES values.

  ``overlap`` is the lag at which values share a pose, for overlapping windows
  (see :func:`smfeval.scoring.summary.autocorrelation_time`).
  """
  vals = np.asarray(nees_values, dtype=float)
  vals = vals[np.isfinite(vals)]
  n = int(vals.size)
  if n == 0:
    nan = float("nan")
    return AneesResult(nan, dof, 0, nan, nan, "undefined", nan)
  anees = float(vals.mean())
  median = float(np.median(vals))
  n_eff = n / autocorrelation_time(vals, overlap)
  lo = float(chi2.ppf(alpha / 2.0, df=n_eff * dof) / n_eff)
  hi = float(chi2.ppf(1.0 - alpha / 2.0, df=n_eff * dof) / n_eff)
  verdict = (
    "optimistic"
    if anees > hi
    else "conservative"
    if anees < lo
    else "consistent"
  )
  return AneesResult(
    anees=anees,
    dof=dof,
    n=n,
    lo=lo,
    hi=hi,
    verdict=verdict,
    median=median,
    n_eff=n_eff,
  )
