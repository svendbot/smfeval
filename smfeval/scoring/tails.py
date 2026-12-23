r"""Is the scale gap uniform, or carried by a few poses?

Under a Gaussian belief that is wrong by one factor :math:`k`, both the mean and
the median NEES scale with :math:`k`. Their ratio, over its :math:`\chi^2_3`
value, is therefore 1 whatever :math:`k` is. It exceeds 1 when some poses are
much worse than the rest: heavy-tailed errors, or a stretch where the filter
breaks down.
"""

from typing import NamedTuple

import numpy as np
from scipy.stats import chi2

from smfeval.scoring.summary import autocorrelation_time

_DOF = 3
_MEDIAN = float(chi2.ppf(0.5, _DOF))
_DENSITY = float(chi2.pdf(_MEDIAN, _DOF)) * _MEDIAN
# Variance of log(mean) - log(median) per independent chi2_3 value: the second
# moment of (x - 3)/3 - (1[x > median] - 1/2) / (median * density).
_LOG_RATIO_VAR = 0.597
_Z = 2.326  # one-sided 1%


class TailTest(NamedTuple):
  ratio: float  # 1 when a single scale factor explains the NEES
  heavy: bool  # ratio above 1 beyond its sampling noise


def tail_test(nees: np.ndarray) -> TailTest:
  """Test dof-3 NEES values, in time order, for more than a scale error."""
  d = np.asarray(nees, dtype=float)
  d = d[np.isfinite(d)]
  if d.size == 0 or not np.median(d) > 0:
    return TailTest(float("nan"), False)
  mean, median = float(d.mean()), float(np.median(d))
  ratio = (mean / _DOF) / (median / _MEDIAN)
  # What each pose adds to the log ratio, whose autocorrelation sets n_eff.
  influence = d / mean - ((d > median) - 0.5) / _DENSITY
  n_eff = d.size / autocorrelation_time(influence)
  return TailTest(
    ratio, bool(np.log(ratio) > _Z * np.sqrt(_LOG_RATIO_VAR / n_eff))
  )
