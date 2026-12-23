Calibration
===========

A filter is calibrated if its errors are as large as its covariance says. A filter
whose errors are larger is overconfident; one whose errors are smaller is
underconfident. A filter can have small errors and still be overconfident, so
calibration has to be checked separately from accuracy.

NEES
----

The normalized estimation error squared (NEES) of a pose is

.. math::

   \mathrm{NEES} = e^\top \Sigma^{-1} e,

where :math:`e` is the position error and :math:`\Sigma` is the :math:`3 \times 3`
position covariance that the filter states. It is the squared error measured in
stated standard deviations. If the covariance is right, NEES follows a chi-squared
distribution with 3 degrees of freedom, which has mean 3 and median 2.37.

``smfeval nees`` prints three lines:

- **Median NEES.** Far above 2.37, the filter is overconfident. Far below, it is
  underconfident.
- **Covariance scale gap** :math:`k`, the median NEES divided by 2.37. Multiplying
  the covariance by :math:`k` would give the median its right value. The standard
  deviation on each axis is off by :math:`\sqrt{k}`.
- **Coverage**: how often the reference lies inside the 90% region that the filter
  states. It should be 90%.

The verdict
-----------

The verdict comes from the mean NEES, called ANEES. It is ``optimistic`` if the
mean is above the range that a calibrated filter would give, ``conservative`` if
it is below, and ``consistent`` otherwise.

The range depends on how many independent poses there are. Consecutive poses have
similar errors, so there are far fewer independent poses than poses. ``smfeval``
estimates that number from how fast the NEES changes over time. If it treated all
poses as independent, it would reject an honest filter whose errors drift about
half the time.

A few very large errors can dominate the mean, but not the median. Comparing the
two shows whether all poses are affected or only some; see ``tail_ratio`` in
:doc:`diagnostics`.

Comparing two filters without a reference
-----------------------------------------

``smfeval pair`` scores two filters against each other. It aligns filter A to
filter B and computes

.. math::

   \mathrm{NEES}_\mathrm{pair} = d^\top (\Sigma_A + \Sigma_B)^{-1} d,

where :math:`d` is the difference between the two positions, and :math:`\Sigma_A`
and :math:`\Sigma_B` are the covariances the filters state. If both covariances are
right and the errors are independent, this has the same distribution as the NEES
above.

A value that is too high means that **at least one** of the filters is
overconfident. It does not say which. The scale gap :math:`k` of the pair is then a
weighted average of the two filters' own gaps, so the worse filter is off by at
least that much.

Errors that both filters make cancel in the difference, which lowers the value. A
normal value therefore does not show that both are calibrated. If the errors tend
to have opposite signs, the value can be too high for calibrated filters.

Coverage
--------

Coverage is the fraction of poses for which the reference lies inside the region
that should hold it with a given probability, 90% by default (``smfeval
score --alpha`` changes it). The report tests the difference from that probability with a binomial
test, using the number of independent poses (``n_eff``). A small p-value
(``coverage_p``) means the difference is unlikely to be chance. On a short
trajectory, even a large difference may not be significant.

Z-score
-------

The z-score of a pose is :math:`\sqrt{\mathrm{NEES} / 3}`, the error in stated
standard deviations per axis. A calibrated filter has mean 0.92 and standard
deviation 0.39. Larger values mean the filter is overconfident.

Poses that cannot be scored
---------------------------

If a covariance is not positive definite, it does not describe an uncertainty, and
the pose has no NEES. Such poses are left out of every score, and the report says
how many there are.

Particle filters
----------------

For particles, the report also gives the effective number of particles,
:math:`1 / \sum_i w_i^2`, where :math:`w_i` are the weights scaled to sum to 1. It
is the number of equally weighted particles that would carry the same information.
If it is below a tenth of the number of particles, a few particles stand for the
whole uncertainty, and the scores at that time are unreliable.
