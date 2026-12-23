Input files
===========

An estimate is a SQUARE file or a TUM file. ``SQUARE_spec.md`` lists the fields and
columns of a SQUARE file. This page explains the choices that affect the scores.

Covariance convention
---------------------

``TANGENT_CONVENTION`` says on which side of the mean pose the error acts. With
``right_perturbation`` the error is expressed in the body frame. With
``left_perturbation`` it is expressed in the world frame, and rotates the pose about
the world origin.

Many filters use neither. Those built on IKFoM, for example, keep the position error
in world axes and the rotation error in body axes. To write ``right_perturbation``,
multiply the position error by the transpose of the rotation matrix first. If this
step is missed, the file looks valid but its scores are wrong.

Body frame
----------

``BODY_FRAME`` depends on the system that wrote the file, not on the dataset.
FAST-LIO2 reports the pose of the IMU, so its files say ``imu``. The Oxford Spires
reference is the pose of the LiDAR, so it is scored with ``--ref-body-frame lidar``.
Two frames count as the same only if their names match exactly.

If the frames differ, pass ``--body-frame-transform`` with a JSON file::

  {"R": [9 numbers, row by row], "t": [3 numbers]}

This is the pose of the reference body frame, expressed in the estimate body frame.
``R`` turns a vector in the reference body frame into one in the estimate body
frame, and ``t`` is the origin of the reference body frame in the estimate body
frame. In ROS notation this is ``target_T_source``, with the estimate body frame as
the target.

TUM files with covariances
--------------------------

The covariances of a TUM file can be given in two ways. Both use the 21 entries of a
``gaussian`` SQUARE row, in the same order, and timestamps in seconds.

In the same file, after the 8 TUM columns::

  timestamp tx ty tz qx qy qz qw c11 c21 c22 c31 ... c66

In a separate file, passed with ``--cov``::

  timestamp c11 c21 c22 c31 ... c66

The separate file needs one row for each pose, in the same order. The two timestamps
of a row may differ by at most one microsecond, so that a covariance is not scored
against the wrong pose.

A TUM file has no header, so options supply what it would have said:

=========================  ========================
Option                     Default
=========================  ========================
``--est-body-frame``       none; required
``--est-pose-frame``       ``world``
``--gauge-freedom``        ``position_orientation``
``--tangent-convention``   ``right_perturbation``
``--tangent-order``        ``translation_rotation``
=========================  ========================

``smfeval`` prints the values it used, so that a wrong default can be noticed. A
separate covariance file may state its own convention with ``#%TANGENT_CONVENTION``
and ``#%TANGENT_ORDER`` lines, which take precedence over the options.

A TUM file without covariances is scored as ``poses_only``. ``smfeval pair`` does not
accept TUM files, because it has no options to state the conventions of two files
separately.

Files in version 0.3
--------------------

Export the file again, or run ``scripts/convert_square_03.py``. Changing the version
number by hand is not enough: the smfeval exporters of that version wrote the
position covariance in the world frame, although the header says body frame. The
script checks for this and corrects it.
