Diagnoses
=========

The report ends with a list of diagnoses. Each one gives the numbers that triggered
it and what is worth checking. A diagnosis names a cause only if a measurement
rules out the other explanations. An overconfident filter, for example, is reported
as overconfident, without a guess at which noise parameter is wrong.

This page explains the measurements behind the diagnoses.

Constant offset or random spread
--------------------------------

With ``--calibration``, the change in position over a time window is compared with
the same change in the reference. The mean of that error over all windows is a
constant offset, called the bias. The rest averages out. The report gives

.. math::

   \text{bias\_fraction} = \frac{\lVert b \rVert^2}{\mathrm{MSE}},

where :math:`b` is the mean error vector and :math:`\mathrm{MSE}` is the mean
squared error. Near 1, almost all of the error is a constant offset, which can often
be corrected. Near 0, there is almost no offset.

The direction of the offset suggests what to check:

- **vertical**: gravity alignment and initial attitude;
- **along** the direction of travel: scale and time offset;
- **across** it: heading and lateral extrinsics.

Slowly drifting errors also lean one way if there are only a few windows. An offset
is therefore reported only if it is unlikely to be chance (``bias_p`` below 0.01).
On a trajectory shorter than three windows, no offset is reported.

All poses or only some
----------------------

If the covariance is wrong by one factor, the mean and the median NEES grow by the
same factor. ``tail_ratio`` is the mean divided by the median, scaled so that it is
1 in this case. It is larger if some poses are much worse than the rest.
``heavy_tailed`` is true if it is above 1 by more than chance explains.

The two cases need different corrections. One factor can be corrected by
multiplying every covariance by it. If only some poses are bad, that would make the
filter underconfident on all the others. Look instead at when the NEES is high; the
JSON report lists it for every pose under ``per_pose``.

``--student-t`` replaces the Gaussian with a Student-t distribution, which allows
for more large errors. It gives a better log score in both cases, so a better score
does not by itself show that only some poses are bad.

Alignment error
---------------

``sigma_ratio`` is the estimated error of the alignment at the scored poses, divided
by the standard deviation the filter states. The scores treat the alignment as
exact, so a large ratio makes an honest filter look overconfident. This happens most
often when the alignment is fitted on a short start of the trajectory; see
:doc:`alignment`.

Timestamp gaps
--------------

By default, each estimated pose is compared with the reference pose nearest in time.
The robot moves during the time between the two, and that distance is counted as
error. The report compares it with the stated uncertainty:

.. math::

   r = \frac{v \, \Delta t}{\sigma},

where :math:`v` is the speed of the reference, :math:`\Delta t` is the time between
the two poses, and :math:`\sigma` is the standard deviation of the position that the
filter states. If more than 1% of the poses have :math:`r` above 0.3, the report
lists ``sync_risk``.

``--sync=interpolate_ref`` avoids the gaps by interpolating the reference at the
time of each estimate. Estimates that fall in a long gap in the reference are left
out, because there is nothing to interpolate from. If the reference is slower than
about 5 Hz, raise ``--sync_length_scale``, or too many poses are left out.

Confidence intervals
--------------------

Each mean score has a 95% confidence interval. Consecutive scores are similar, so
an interval that treated them as independent would be too narrow. ``smfeval`` uses
the stationary bootstrap (Politis & Romano, 1994), which resamples blocks of
consecutive poses instead of single poses.

The report prints the mean block length next to each interval. A long block means
the scores change slowly, so there are few independent values, and the interval is
wide. If two filters have overlapping intervals, the difference between their means
may be chance.
