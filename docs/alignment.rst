Alignment
=========

An estimate and a reference are usually expressed in frames with different
origins, so ``smfeval`` moves the estimate onto the reference before scoring. How
it does this affects every score, so the report shows the transform it used.

Gauge freedom
-------------

A SLAM system measures how the robot moves, but usually not where it started. It has
to choose a starting pose, and most systems choose zero. With another choice the
whole trajectory would be moved and rotated, and would fit the measurements equally
well. What the system can choose in this way is called its gauge freedom. The
``GAUGE_FREEDOM`` field of the estimate states it:

- ``none``: nothing. The system uses GPS or a prior map in the reference frame.
- ``position_yaw``: the start position and heading. The world frame is levelled with
  gravity.
- ``position_orientation``: the start position and full orientation, as in LiDAR
  odometry.
- ``position_orientation_scale``: also the scale of the trajectory, as with a single
  camera.

A system with an IMU can still have the gauge freedom ``position_orientation``. It
measures the direction of gravity, but if it does not level its world frame, the tilt
of that frame is as arbitrary as its heading. FAST-LIO2 is an example. On
``christ-church-03`` its median position error is 0.03 m, but 3.3 m if only position
and yaw are fitted.

What is fitted
--------------

A different choice of starting pose is not an error, so ``smfeval`` fits the gauge
freedom to the reference before scoring. ``--align`` fits something else instead, and
takes the same values.

If the file claims too little freedom, the arbitrary choice is counted as error. If
it claims too much, the fit hides real error. Drift is not part of the gauge freedom,
because it changes along the trajectory, and it always counts as error.

The fit minimizes the squared distance between matched positions. The report shows
the fitted transform and the distances that remain.

What the fit does to the scores
-------------------------------

The transform is fitted to the same poses that are then scored, so it removes a
small part of the real error, and the scores look slightly better than they
should. The effect is largest for short trajectories.

The scores also treat the fitted transform as exact, although it has an error of
its own. The report estimates that error and compares it with the covariance the
filter states. If it is large in comparison, the report lists
``alignment_uncertain``.

Fitting on the first poses only
-------------------------------

``--n_to_align N`` fits the transform on the first :math:`N` poses and scores the
rest, so no scored pose is used in the fit. Use it only if the first :math:`N`
poses cover a long path with turns. After a short or straight start, the
orientation is poorly known, and the error grows with the distance travelled. An
honest filter then looks overconfident. :math:`N` must be at least 3 and must leave
poses to score.
