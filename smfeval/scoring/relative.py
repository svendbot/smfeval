r"""Short-window relative errors: RPE, and a one-sided calibration check.

The relative position error (RPE) over a window :math:`\Delta t` compares
world-frame position increments of the aligned estimate and the reference:

.. math::

   r = \bigl(p_\mathrm{ref}(t+\Delta t) - p_\mathrm{ref}(t)\bigr)
     - \bigl(p_\mathrm{est}(t+\Delta t) - p_\mathrm{est}(t)\bigr)

It needs no covariance. There is deliberately no relative CRPS here. A filter
publishes one marginal per pose, each conditioned on different data, so it
states no belief about the motion between two poses. Summing the marginals
instead makes the best score go to an over-confident filter: with a pose-to-pose
error correlation of 0.99, one that states a tenth of its true sigma. See
``plans/0.6-smoothers.md`` for beliefs that can be scored this way.

What the sum :math:`\Sigma_i + \Sigma_j` does support is a one-sided check, see
:class:`RelativeCalibrationResult`.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import cast

import numpy as np

from smfeval.format import TangentConvention, TangentOrder
from smfeval.scoring.logscore import (
  AneesResult,
  anees_consistency,
  batched_score_components,
)
from smfeval.se3.lie import position_covariance
from smfeval.steps import GaussianStep, Step
from smfeval.sync.match import nearest_indices


@dataclass
class RelativeErrorResult:
  r"""Relative position error at one window :math:`\Delta t`."""

  window_s: float
  n_pairs: int
  rmse_m: float
  median_m: float


def _default_tolerance(ts: np.ndarray, tolerance_s: float | None) -> float:
  """Window-pair tolerance: caller's value, else half the median period."""
  if tolerance_s is not None:
    return tolerance_s
  dt_med = float(np.median(np.diff(np.sort(ts)))) if ts.size > 1 else 0.0
  return 0.5 * dt_med


def _gaussian_series(
  steps: Sequence[Step],
  ref_translations: np.ndarray,
  tangent_order: TangentOrder,
  tangent_convention: TangentConvention,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Stage the (ts, mu, world-frame cov, ref) arrays the windowed check uses."""
  if not all(isinstance(s, GaussianStep) for s in steps):
    raise TypeError(
      "relative_calibration requires GaussianStep inputs "
      "(a published position covariance); got a non-Gaussian step"
    )
  steps = cast("Sequence[GaussianStep]", steps)
  ts = np.array([s.timestamp for s in steps], dtype=float)
  mu = np.array([s.translation for s in steps], dtype=float)
  cov_p = position_covariance(
    mu,
    np.array([s.quat_xyzw for s in steps], dtype=float),
    np.array([s.covariance for s in steps], dtype=float),
    tangent_order,
    tangent_convention,
  )
  ref = np.asarray(ref_translations, dtype=float)
  return ts, mu, cov_p, ref


def _window_pairs(
  timestamps: np.ndarray, window_s: float, tol_s: float
) -> tuple[np.ndarray, np.ndarray]:
  r"""Index pairs ``(i, j)`` with ``t_j - t_i`` closest to ``window_s``.

  For each ``i`` the nearest later timestamp to ``t_i + window_s`` is
  taken, accepted only when ``j > i`` and the residual is within
  ``tol_s``. Timestamp-based (not fixed-stride) so it is robust to
  non-uniform sampling and dropped scans.
  """
  ts = np.asarray(timestamps, dtype=float)
  target = ts + window_s
  j = nearest_indices(ts, target)
  i = np.arange(ts.size)
  valid = (j > i) & (np.abs(ts[j] - target) <= tol_s)
  return i[valid], j[valid]


def _overlap(i: np.ndarray, j: np.ndarray) -> int:
  """Lag at which window pairs share a pose: one ends where the other starts."""
  return round(float(np.median(j - i)))


@dataclass
class RelativeCalibrationResult:
  r"""Windowed translation calibration term (NEES, dof 3) at one :math:`\Delta t`.

  The horizon slice of the log-score calibration term. For each window-pair the
  relative-translation residual :math:`r = \Delta p_\mathrm{ref} -
  \Delta p_\mathrm{est}` is scored under :math:`\Sigma_\mathrm{rel} =
  \Sigma_{tt}(i) + \Sigma_{tt}(j)`, giving a 3-dof NEES whose ANEES is tested
  against the two-sided χ² interval.

  **One-sided by construction.** :math:`\Sigma_\mathrm{rel}` is the *iid upper
  bound* — consecutive posteriors are positively correlated through the shared
  map/IMU prior, but FAST-LIO-class filters do not publish :math:`\Sigma_{ij}`.
  Ignoring that (positive) cross-covariance inflates :math:`\Sigma_\mathrm{rel}`,
  which *deflates* the NEES. So an ``optimistic`` verdict here is a genuine
  lower bound on over-confidence (the true NEES is larger). Anything else is
  ``inconclusive``: an honest filter reads low here too.
  """

  window_s: float
  anees: AneesResult
  calibration_median: float
  sharpness_median: float
  sigma_rel_median_m: float


def relative_calibration(
  steps: Sequence[Step],
  ref_translations: np.ndarray,
  *,
  windows_s: list[float],
  tangent_order: TangentOrder = TangentOrder.TRANS_ROT,
  tolerance_s: float | None = None,
  tangent_convention: TangentConvention = TangentConvention.RIGHT,
  alpha: float = 0.05,
) -> list[RelativeCalibrationResult]:
  r"""Windowed translation calibration term (dof-3 NEES + ANEES χ² verdict).

  One result per window (skipping windows with no valid pairs). See :class:`RelativeCalibrationResult` for the one-sided
  caveat from the iid :math:`\Sigma_\mathrm{rel}` bound.
  """
  ts, mu, cov_p, ref = _gaussian_series(
    steps,
    ref_translations,
    tangent_order,
    tangent_convention,
  )
  tol = _default_tolerance(ts, tolerance_s)

  results: list[RelativeCalibrationResult] = []
  for w in windows_s:
    i, j = _window_pairs(ts, w, tol)
    if i.size == 0:
      continue
    r = (ref[j] - ref[i]) - (mu[j] - mu[i])  # relative residual (M, 3)
    cov_rel = cov_p[i] + cov_p[j]  # iid upper bound, (M, 3, 3)
    nees, calib, sharp = batched_score_components(r, cov_rel)
    sig = np.sqrt(cov_rel[:, [0, 1, 2], [0, 1, 2]].sum(axis=1))
    finite = np.isfinite(calib)
    anees = anees_consistency(nees, dof=3, alpha=alpha, overlap=_overlap(i, j))
    if anees.verdict != "optimistic":
      anees = replace(anees, verdict="inconclusive")
    results.append(
      RelativeCalibrationResult(
        window_s=float(w),
        anees=anees,
        calibration_median=(
          float(np.median(calib[finite])) if finite.any() else float("nan")
        ),
        sharpness_median=(
          float(np.median(sharp[finite])) if finite.any() else float("nan")
        ),
        sigma_rel_median_m=float(np.median(sig)),
      )
    )
  return results


def relative_translation_error(
  steps: Sequence[Step],
  ref_translations: np.ndarray,
  *,
  windows_s: list[float],
  tolerance_s: float | None = None,
) -> list[RelativeErrorResult]:
  """Relative position error per window, skipping windows with no pairs.

  ``steps`` are the aligned estimate, of any representation. ``tolerance_s``
  bounds how far a realised gap may be from the window; it defaults to half the
  median sampling period.
  """
  ts = np.array([s.timestamp for s in steps], dtype=float)
  err = np.asarray(ref_translations, dtype=float) - np.array(
    [s.translation for s in steps], dtype=float
  )
  tol = _default_tolerance(ts, tolerance_s)

  results: list[RelativeErrorResult] = []
  for w in windows_s:
    i, j = _window_pairs(ts, w, tol)
    if i.size == 0:
      continue
    rpe = np.linalg.norm(err[j] - err[i], axis=1)
    results.append(
      RelativeErrorResult(
        window_s=float(w),
        n_pairs=int(i.size),
        rmse_m=float(np.sqrt((rpe**2).mean())),
        median_m=float(np.median(rpe)),
      )
    )
  return results
