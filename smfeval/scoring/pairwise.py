r"""No-reference pairwise calibration: score two filters against each other.

Align A to B directly (Umeyama on matched translations — reference is
never consulted), form the per-pose tangent difference :math:`d_t`, and
score it under :math:`N(0, \Sigma_A + \Sigma_B)`:

.. math::

   \mathrm{NEES}_\mathrm{pair}
     = d^\top (\Sigma_A + \Sigma_B)^{-1} d
     \sim \chi^2_3 \quad \text{(translation slice, median 2.366)}.

With no reference consulted, an elevated pairwise NEES certifies that *at
least one* of the two filters is overconfident. It does not say which.

What the number bounds (applies to everything this module emits): with
independent errors the expected NEES scale is an average of the two filters'
own scale gaps, weighted by their published covariances, so it cannot exceed
the larger one. :math:`k_\mathrm{pair}` is therefore a LOWER BOUND on the
scale gap of the *worse* filter, not of A. In particular an overconfident B
raises the statistic (an understated :math:`\Sigma_B` shrinks
:math:`\Sigma_\mathrm{eff}`) even when A is perfectly calibrated.
Positively correlated (common-mode) error cancels in :math:`d` and only
lowers it further. Negatively correlated error would break the bound.

Reading the score as a proper score *of A* additionally requires B's stated
:math:`\Sigma` to be its true error covariance. Quantitatively, if A
understates its covariance by a factor :math:`k` against an otherwise
calibrated B with equal *true* error covariance, the pairwise NEES
concentrates on :math:`(2k/(k+1))\,\chi^2_3`; with equal *published*
covariances the scale is :math:`(k+1)/2`. Diluted either way, but still
detected with high power at a few hundred poses (see
``tests/test_power.py`` and ``tests/test_pairwise.py``).

The translation slice is the default and the headline: the Umeyama fit
uses translations only, so the rotation slice absorbs no gauge
correction and its pairwise NEES conflates calibration with the
unaligned heading difference.

Verified exact against an independent audit implementation.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import chi2

from smfeval.align import align_mode_for_pair, fit_alignment, propagate_step
from smfeval.align.fit import AlignMode
from smfeval.format import (
  InputError,
  Representation,
  SquareHeader,
)
from smfeval.scoring.logscore import (
  AneesResult,
  anees_consistency,
  batched_score_components,
)
from smfeval.se3.lie import is_positive_definite, pose_residual, trans_slice
from smfeval.steps import GaussianStep, Step
from smfeval.sync import match_timestamps

PROPRIETY_CAVEAT = (
  "propriety caveat: an elevated NEES_pair means at least one of the two\n"
  "filters is overconfident, not which one. With independent errors k\n"
  "lower-bounds the scale gap of the worse filter; shared error lowers it."
)

_CHI2_MED_3 = float(chi2.ppf(0.5, df=3))
_CHI2_MED_1 = float(chi2.ppf(0.5, df=1))


class PairInputError(InputError):
  """The two trajectories cannot be scored against each other as-is."""


@dataclass
class PairResult:
  n_matched: int
  join_frac: float
  gap_median_ms: float
  n_scored: int
  med_d_norm: float
  nees: np.ndarray  # (n,) translation NEES_pair (nan where unscorable)
  nees_axis: np.ndarray  # (n, 3) per-axis NEES from diagonal variances
  log_score_mean: float  # mean pairwise Gaussian -log p (translation)
  align_mode: AlignMode  # the wider of the two declared gauge freedoms
  anees: AneesResult = field(repr=False)

  @property
  def k_pair(self) -> float:
    """median(nees) / chi2_med(3); lower bound on the worse filter's gap."""
    return self.anees.median / _CHI2_MED_3

  @property
  def k_axis(self) -> tuple[float, ...]:
    return tuple(_med(self.nees_axis[:, i]) / _CHI2_MED_1 for i in range(3))


def _require(cond: bool, msg: str) -> None:
  if not cond:
    raise PairInputError(msg)


def _med(a: np.ndarray) -> float:
  a = a[np.isfinite(a)]
  return float(np.median(a)) if a.size else float("nan")


def pair_translation_nees(
  header_a: SquareHeader,
  steps_a: Sequence[Step],
  header_b: SquareHeader,
  steps_b: Sequence[Step],
  *,
  t_max_diff: float = 0.01,
  min_matched: int = 10,
  alpha: float = 0.05,
) -> PairResult:
  """Score filter A against filter B with no reference.

  A is aligned to B on matched translations, over the wider of the two
  declared gauge freedoms, then each matched pose pair contributes a translation NEES under the summed
  covariance. Raises :class:`PairInputError` when the inputs are not
  two gaussian_se3 trajectories in the same frames/convention with at
  least ``min_matched`` timestamp matches.
  """
  for name, h in (("A", header_a), ("B", header_b)):
    _require(
      h.representation is Representation.GAUSSIAN_SE3,
      f"pair needs gaussian_se3 inputs; {name} is {h.representation.value}",
    )
  _require(
    header_a.tangent_convention == header_b.tangent_convention,
    f"tangent convention mismatch: {header_a.tangent_convention} vs "
    f"{header_b.tangent_convention}; covariances cannot be summed",
  )
  _require(
    header_a.pose_frame == header_b.pose_frame,
    f"pose frames differ: {header_a.pose_frame!r} vs "
    f"{header_b.pose_frame!r}; pre-align into a common pose frame",
  )
  _require(
    header_a.body_frame == header_b.body_frame,
    f"body frames differ: {header_a.body_frame!r} vs "
    f"{header_b.body_frame!r}; pass --body-frame-transform to re-express "
    "A in B's body frame",
  )

  order_a = header_a.order
  order_b = header_b.order
  # Both headers declare the same convention (checked above); the residual
  # must be the perturbation those covariances are the covariance of.
  convention = header_a.convention

  ts_a = np.array([s.timestamp for s in steps_a])
  ts_b = np.array([s.timestamp for s in steps_b])
  m = match_timestamps(ts_a, ts_b, t_max_diff=t_max_diff)
  _require(
    m.n_matched >= min_matched,
    f"only {m.n_matched} matched poses (need >= {min_matched}); "
    "check timestamps or loosen --t_max_diff",
  )
  a = [steps_a[i] for i in m.est_indices]
  b = [steps_b[j] for j in m.ref_indices]

  fit = fit_alignment(
    np.array([s.translation for s in a]),
    np.array([s.translation for s in b]),
    mode=align_mode_for_pair(header_a.gauge, header_b.gauge),
  )
  a = [
    propagate_step(
      s,
      fit.transform,
      scale=fit.scale,
      tangent_convention=header_a.tangent_convention,
      tangent_order=order_a,
    )
    for s in a
  ]

  ti_a, ti_b = trans_slice(order_a), trans_slice(order_b)
  n = len(a)
  d = np.full((n, 3), np.nan)
  cov = np.full((n, 3, 3), np.nan)
  for k, (sa, sb) in enumerate(zip(a, b, strict=True)):
    if not (isinstance(sa, GaussianStep) and isinstance(sb, GaussianStep)):
      continue
    xi = pose_residual(
      sa.translation,
      sa.quat_xyzw,
      sb.translation,
      sb.quat_xyzw,
      order_a,
      convention,
    )
    d[k] = xi[ti_a]
    blocks = np.stack([sa.covariance[ti_a, ti_a], sb.covariance[ti_b, ti_b]])
    # Checked per filter: an indefinite block can hide in a valid sum.
    if is_positive_definite(blocks).all():
      cov[k] = blocks.sum(axis=0)

  # batched scoring over the staged (n,3) / (n,3,3) arrays
  nees, calib, sharp = batched_score_components(d, cov)
  logs = calib + sharp
  nees_ax = d**2 / np.diagonal(cov, axis1=1, axis2=2)

  fin = np.isfinite(nees)
  _require(
    bool(fin.any()),
    "no matched pose has a positive-definite covariance in both files",
  )
  anees = anees_consistency(nees, dof=3, alpha=alpha)
  return PairResult(
    n_matched=m.n_matched,
    join_frac=m.n_matched / min(len(ts_a), len(ts_b)),
    gap_median_ms=m.gap_quantiles_ms["median"],
    n_scored=int(fin.sum()),
    med_d_norm=_med(np.linalg.norm(d, axis=1)),
    nees=nees,
    nees_axis=nees_ax,
    log_score_mean=float(np.mean(logs[fin])),
    align_mode=fit.mode,
    anees=anees,
  )
