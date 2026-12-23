Proper scores
=============

A score gives the belief a penalty once the reference position is known. A score is
*proper* if a filter gets the best expected score by stating its true uncertainty.
It then gains nothing by stating a smaller or larger one. All scores on this page
are proper, and smaller is better.

No single score shows everything, so the report gives four. The energy score and the
log score use the whole position distribution. CRPS looks at one axis at a time, so
it does not see whether the stated correlation between the axes is right. The
interval score only looks at the two ends of one interval.

CRPS
----

The continuous ranked probability score is computed for each axis and averaged over
the three axes. For a Gaussian belief with mean :math:`\mu` and standard deviation
:math:`\sigma`, and a reference value :math:`y`, it is

.. math::

   \mathrm{CRPS} = \sigma\Bigl[\omega\bigl(2\Phi(\omega) - 1\bigr)
       + 2\varphi(\omega) - \tfrac{1}{\sqrt{\pi}}\Bigr],
   \qquad \omega = \frac{y - \mu}{\sigma},

where :math:`\Phi` and :math:`\varphi` are the distribution function and the density
of the standard normal distribution (Gneiting & Raftery, 2007). For particles it is
computed from the particles and their weights.

The axes are those of the world frame, so the stated covariance is first rotated
into it. The energy score uses the same covariance.

- **Unit:** metres.
- **How to read it:** if the filter is badly overconfident, CRPS is close to the
  absolute error and hardly depends on the covariance any more. Two filters with the
  same error then get almost the same CRPS, even if one is far more overconfident.
  Read it together with NEES; see :doc:`calibration`.

There is no CRPS for the relative motion between two poses. A filter states an
uncertainty for each pose, but not how the errors of two poses are correlated, so it
does not state an uncertainty for the motion between them. Adding the two covariances
instead would give the best score to an overconfident filter. ``--rpe-window``
reports the error of the relative motion itself.

Energy score
------------

The energy score extends CRPS to all three axes at once (Gneiting & Raftery, 2007):

.. math::

   \mathrm{ES} = \mathbb{E}\,\lVert X - y\rVert
       - \tfrac12\,\mathbb{E}\,\lVert X - X'\rVert,

where :math:`X` and :math:`X'` are two independent positions drawn from the belief,
:math:`y` is the reference position, and :math:`\mathbb{E}` is the mean over the
draws.

- **Unit:** metres.
- **How to read it:** the first term is the expected distance to the reference. The
  second subtracts the spread that the filter itself stated. If the stated covariance
  is very small, the score is close to the position error, as in absolute pose error
  (APE).

Log score
---------

The log score is the negative logarithm of the probability density that the belief
gives to the reference position. It is reported for Gaussian beliefs only:

.. math::

   \underbrace{\tfrac12\, e^\top \Sigma^{-1} e}_{\text{calibration}}
   + \underbrace{\tfrac12\bigl(\log\det\Sigma + 3\log 2\pi\bigr)}_{\text{sharpness}},

where :math:`e` is the position error and :math:`\Sigma` is the stated position
covariance. ``--calibration`` reports the two terms separately.

- **Unit:** nats, with positions in metres. The value depends on the unit of length,
  so only compare scores computed in the same unit.
- **How to read it:** the calibration term is half the NEES. It grows without limit as
  a filter becomes more overconfident, where CRPS levels off. The sharpness term
  rewards a small covariance. An overconfident filter has a low sharpness term and a
  high calibration term.

Interval score
--------------

The interval score looks at the distance of the position from the estimated mean. It
takes the interval :math:`[l, u]` that should hold this distance with probability
:math:`1-\alpha`, 90% unless ``--alpha`` says otherwise. With :math:`y` the distance
to the reference, the score is the width of the interval plus a penalty if :math:`y`
is outside:

.. math::

   \mathrm{IS} = (u - l)
     + \tfrac{2}{\alpha}\max(l - y,\, 0)
     + \tfrac{2}{\alpha}\max(y - u,\, 0).

- **Unit:** metres.
- **How to read it:** a wide interval always costs its width. A narrow one costs
  little, unless it misses the reference.
