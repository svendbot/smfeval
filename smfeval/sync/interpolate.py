"""Continuous-time reference interpolation via piecewise Gaussian Process on SE(3).

Implements the construction of Zhang & Scaramuzza (2019), section IV.B
(arXiv:1906.03996): for each query timestamp, take a local window of reference
samples bracketing the query, choose the middle sample as ``T_ref``, express
the surrounding poses as ``xi_i = log(inverse(T_ref) * T_i)``, and fit
independent squared-exponential GPs on each of the six components of ``xi``
as a function of time. The predicted mean ``m`` at the query time is mapped
back to ``T = T_ref * Exp(m)``. The predicted variance ``v`` is shared
across all six components (the kernel does not depend on the data), giving
a right-perturbation covariance of ``v`` times the identity at ``T``.

The piecewise / windowed scheme follows the paper's practical choice
(section IV.B): "we select the segments so that the adjacent segments overlap and
use the same hyperparameters for all segments". Defaults pick a window of
10 reference samples around each query and use a squared-exponential kernel with
length scale 0.1 s and unit signal variance: small enough to track local
curvature, large enough to smooth reference noise.

Query times outside the reference range, or inside a gap between consecutive
reference samples longer than ``max_gap_s``, are flagged in the returned
``keep`` mask rather than scored: a few length scales away from the data the
GP has reverted to its prior, and its "interpolated" pose is just the window's
anchor pose.
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.transform import Rotation

from smfeval.format import TangentOrder
from smfeval.se3.lie import invert, se3_exp, se3_log

# Longest bracketing gap interpolated, in kernel length scales: two, plus 10%
# for timestamp jitter. On constant-velocity motion the worst error is ~3% of
# the distance covered in such a gap, but 8% at 2.5 and 36% at 4.
MAX_GAP_LENGTH_SCALES = 2.2

_IDENTITY_QUAT_XYZW = np.array([0.0, 0.0, 0.0, 1.0])


def interpolate_ref_at(
  query_times: np.ndarray,
  ref_times: np.ndarray,
  ref_translations: np.ndarray,
  ref_quats: np.ndarray,
  window: int = 10,
  length_scale_s: float = 0.1,
  signal_variance: float = 1.0,
  noise_variance: float = 1e-8,
  max_gap_s: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Piecewise-GP interpolation of an SE(3) trajectory at query times.

  Parameters
  ----------
  query_times : (Q,) array of timestamps at which to interpolate.
  ref_times : (N,) reference sample times, must be sorted.
  ref_translations : (N, 3) reference translations.
  ref_quats : (N, 4) reference quaternions in xyzw.
  window : number of nearest reference samples to use per query (paper recommends
      ~50% overlap between segments, equivalent to a symmetric local window).
  length_scale_s : SE-kernel length scale in seconds.
  signal_variance : SE-kernel signal variance.
  noise_variance : observation noise on the reference samples; small but non-zero
      for numerical stability of K_zz inversion.
  max_gap_s : longest gap between the two reference samples bracketing a query
      that is still interpolated. Defaults to ``MAX_GAP_LENGTH_SCALES`` length
      scales.

  Returns:
  --------
  translations : (Q, 3) interpolated translations (zeros where ``keep`` is False).
  quats : (Q, 4) interpolated quaternions xyzw.
  covariances : (Q, 6, 6) tangent-space predictive covariance in
      ``translation_rotation`` order. Same scalar variance on all six diagonal
      entries (kernel is shared across components, per the paper).
  keep : (Q,) bool, False where the query fell outside the reference time span
      ``[ref_times[0], ref_times[-1]]`` or inside a gap longer than ``max_gap_s``.
  """
  query_times = np.asarray(query_times, dtype=float)
  ref_times = np.asarray(ref_times, dtype=float)
  ref_translations = np.asarray(ref_translations, dtype=float)
  ref_quats = np.asarray(ref_quats, dtype=float)
  n_q = len(query_times)
  n_ref = len(ref_times)

  if n_ref < 2:
    raise ValueError("need at least 2 reference samples to interpolate")
  window = min(window, n_ref)

  out_t = np.zeros((n_q, 3))
  out_q = np.tile(_IDENTITY_QUAT_XYZW, (n_q, 1))
  out_cov = np.zeros((n_q, 6, 6))
  if max_gap_s is None:
    max_gap_s = MAX_GAP_LENGTH_SCALES * length_scale_s
  right = np.clip(np.searchsorted(ref_times, query_times), 1, n_ref - 1)
  gap = ref_times[right] - ref_times[right - 1]
  on_sample = np.isin(query_times, ref_times)
  keep = (
    (query_times >= ref_times[0])
    & (query_times <= ref_times[-1])
    & (on_sample | (gap <= max_gap_s))
  )

  T_all = np.zeros((n_ref, 4, 4))
  T_all[:, :3, :3] = Rotation.from_quat(ref_quats).as_matrix()
  T_all[:, :3, 3] = ref_translations
  T_all[:, 3, 3] = 1.0

  # The tangent data, kernel matrix, and its Cholesky factor depend only on
  # the window, and consecutive (sorted) queries usually share one, so cache
  # the last window's factorization: (lo, hi), T_ref, cho_factor, alpha.
  cache = None

  for i in np.flatnonzero(keep):
    qt = query_times[i]

    center = int(np.searchsorted(ref_times, qt))
    lo = max(0, center - window // 2)
    hi = min(n_ref, lo + window)
    lo = max(0, hi - window)
    t_win = ref_times[lo:hi]

    if cache is None or cache[0] != (lo, hi):
      ref_local = (hi - lo) // 2
      T_ref = T_all[lo + ref_local]
      T_ref_inv = invert(T_ref)
      xis = np.array(
        [
          se3_log(T_ref_inv @ T_all[lo + j], TangentOrder.TRANS_ROT)
          for j in range(hi - lo)
        ]
      )
      dt_pair = t_win[:, None] - t_win[None, :]
      K_zz = signal_variance * np.exp(-0.5 * (dt_pair / length_scale_s) ** 2)
      K_zz += noise_variance * np.eye(hi - lo)
      # SE kernel + positive noise_variance jitter is mathematically SPD;
      # cho_factor is the cheap path and we trust it to succeed.
      c_and_lower = cho_factor(K_zz)
      cache = ((lo, hi), T_ref, c_and_lower, cho_solve(c_and_lower, xis))
    _, T_ref, c_and_lower, alpha = cache

    dt = t_win - qt
    K_qz = signal_variance * np.exp(-0.5 * (dt / length_scale_s) ** 2)
    v_kk = cho_solve(c_and_lower, K_qz)
    mu_xi = K_qz @ alpha
    var_xi = max(float(signal_variance - K_qz @ v_kk), 0.0)

    T_interp = T_ref @ se3_exp(mu_xi, TangentOrder.TRANS_ROT)
    out_t[i] = T_interp[:3, 3]
    out_q[i] = Rotation.from_matrix(T_interp[:3, :3]).as_quat()
    out_cov[i] = var_xi * np.eye(6)

  return out_t, out_q, out_cov, keep
