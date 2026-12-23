r"""Split the error over a time window into a constant offset and random spread.

NEES says whether a filter is overconfident. This says what kind of error it
makes: an offset that is the same in every window (the bias), or a spread that
averages out (the variance). An offset points at something that can be corrected,
such as scale, a time offset, or an extrinsic.

For each pair of poses one window apart, the error is the change in the estimated
position minus the change in the reference position. The alignment does not remove
an offset in this error, as it does for the position itself. The error is
expressed in the direction of travel:

- along: the horizontal direction in which the reference moves,
- vertical: the world up direction,
- cross: horizontal, and perpendicular to along.

With ``bias`` the mean error vector over all pairs, the mean squared error is the
squared length of ``bias`` plus the variance. ``bias_fraction`` is the first part
divided by the total: 1 means the error is the same in every window, 0 means it
averages out. A few windows of slowly drifting errors also lean one way, so
``bias_p`` tests the offset against its sampling noise.
"""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import t as student_t

from smfeval.scoring.relative import _default_tolerance, _overlap, _window_pairs
from smfeval.scoring.summary import autocorrelation_time

_AXES = ("along", "cross", "vertical")


@dataclass
class BiasVarianceResult:
  window_s: float
  n_pairs: int
  mse: float
  bias_fraction: float
  bias: list[float]  # [along, cross, vertical] (m)
  std: list[float]  # [along, cross, vertical] (m)
  dominant_axis: str
  bias_p: float  # chance of an offset this large from zero-mean errors

  def to_dict(self) -> dict:
    return asdict(self)


def _track_frame_errors(
  est_inc: np.ndarray, ref_inc: np.ndarray, min_horiz_m: float
) -> np.ndarray:
  """Project world-frame increment errors into the per-pair track frame."""
  e = est_inc - ref_inc
  up = np.array([0.0, 0.0, 1.0])
  horiz = ref_inc.copy()
  horiz[:, 2] = 0.0
  hmag = np.linalg.norm(horiz, axis=1)
  keep = hmag > min_horiz_m
  if not keep.any():
    return np.empty((0, 3))
  a = horiz[keep] / hmag[keep, None]
  c = np.cross(np.broadcast_to(up, a.shape), a)
  ek = e[keep]
  return np.column_stack(
    [
      np.einsum("ij,ij->i", ek, a),
      np.einsum("ij,ij->i", ek, c),
      ek[:, 2],
    ]
  )


def _bias_p(errors: np.ndarray, overlap: int) -> float:
  """Smallest t-test p over the axes, Bonferroni-corrected.

  The effective sample size is at most the number of windows that fit end to
  end. Slowly drifting errors lean one way within a few windows, so fewer than
  three say nothing and give 1.
  """
  n = len(errors)
  p = 1.0
  for e in errors.T:
    n_eff = min(n / autocorrelation_time(e, overlap), n / overlap)
    if n_eff < 3.0 or not e.any():
      continue
    se = float(e.std()) / np.sqrt(n_eff)
    z = abs(float(e.mean())) / se if se > 0 else np.inf
    p = min(p, 2.0 * float(student_t.sf(z, df=n_eff - 1.0)))
  return min(1.0, p * errors.shape[1])


def bias_variance(
  steps: list,
  ref_translations: np.ndarray,
  *,
  windows_s: list[float],
  tolerance_s: float | None = None,
  min_horiz_m: float = 0.01,
) -> list[BiasVarianceResult]:
  """Bias and variance for each window; windows without pairs are skipped."""
  ts = np.array([s.timestamp for s in steps], dtype=float)
  mu = np.array([s.translation for s in steps], dtype=float)
  ref = np.asarray(ref_translations, dtype=float)
  tol = _default_tolerance(ts, tolerance_s)

  out: list[BiasVarianceResult] = []
  for w in windows_s:
    i, j = _window_pairs(ts, w, tol)
    if i.size == 0:
      continue
    ef = _track_frame_errors(mu[j] - mu[i], ref[j] - ref[i], min_horiz_m)
    if ef.shape[0] == 0:
      continue
    bias = ef.mean(axis=0)
    var = ef.var(axis=0)
    mse = float((ef**2).sum(axis=1).mean())
    bias_sq = float((bias**2).sum())
    out.append(
      BiasVarianceResult(
        window_s=float(w),
        n_pairs=int(ef.shape[0]),
        mse=mse,
        bias_fraction=bias_sq / mse if mse > 0 else float("nan"),
        bias=bias.tolist(),
        std=np.sqrt(var).tolist(),
        dominant_axis=_AXES[int(np.argmax(np.abs(bias)))],
        bias_p=_bias_p(ef, _overlap(i, j)),
      )
    )
  return out
