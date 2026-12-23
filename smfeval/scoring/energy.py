r"""Energy score on the translation marginal (:math:`\mathbb{R}^3`).

The energy score generalises CRPS to multivariate forecasts. It was
introduced by Székely (2003) and characterised as a strictly proper
multivariate kernel score by Gneiting & Raftery (2007).

We score the translation marginal only. Orientation needs a proper score
on SO(3), whose natural belief families carry intractable normalisers, so
it is out of scope; the full argument is in a forthcoming paper. At the
reported covariance the translation energy score reduces to the per-pose
error norm that APE aggregates.

References:
-----------
Székely, G. J. (2003). *E-statistics: The energy of statistical
samples*. Bowling Green State University, Tech. Rep. 03-05.

Gneiting, T. & Raftery, A. E. (2007). *Strictly proper scoring rules,
prediction, and estimation*. JASA 102(477), 359–378.
"""

import numpy as np

from smfeval.format import TangentConvention, TangentOrder
from smfeval.scoring._kernel import energy_score_estimator
from smfeval.scoring._predictive import translation_samples
from smfeval.steps import Step


def energy_score(
  pred_step: Step,
  ref_translation: np.ndarray,
  tangent_order: TangentOrder = TangentOrder.TRANS_ROT,
  n_samples: int = 128,
  rng: np.random.Generator | None = None,
  tangent_convention: TangentConvention = TangentConvention.RIGHT,
) -> float:
  r"""Translation energy score at the predictive position.

  For samples :math:`X, X' \stackrel{iid}{\sim} F` and observation
  :math:`y \in \mathbb{R}^3`,

  .. math::

     \mathrm{ES}(F, y) = \mathbb{E}\,\lVert X - y\rVert
         - \tfrac12\,\mathbb{E}\,\lVert X - X'\rVert.

  Strictly proper for the Euclidean norm (Gneiting & Raftery, 2007, §4.2).
  """
  rng = rng if rng is not None else np.random.default_rng(0)

  samples, _, weights = translation_samples(
    pred_step, n_samples, rng, tangent_order, tangent_convention
  )
  return energy_score_estimator(samples, ref_translation, weights)
