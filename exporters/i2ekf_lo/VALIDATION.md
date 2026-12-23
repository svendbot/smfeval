# Validation: I2EKF-LO belief exporter

- **Sequence:** Oxford Spires `2024-03-18-christ-church-03` (public)
- **Run:** `i2ekf_lo_belief_spires_2024-03-18-christ-church-03_1710755015_2024-03-18-09-43-36_0_20260608_163912` (slam_benchmark)
- **Status:** verified (checked against the source code and the actual errors)

Command (I2EKF-LO already estimates in the LiDAR body frame, so no
body-frame transform is needed against the Spires reference):

```
smfeval nees traj.SQUARE ref-tum.txt --ref-body-frame lidar
```

> **Needs a rerun.** This output was made before the converter rotated the
> position covariance into the body frame (`native_to_right_perturbation`). On the
> part of this run that the tests use, the fix changes k by -21% (5.86e9 to 4.65e9).

Output:

```
median NEES 4.18e10   (calibrated: 2.37)
covariance scale gap k = 1.77e10, ~1.33e5x too tight per axis
90% coverage: 0.000  (calibrated: 0.900)
```

The result describes the covariance the filter computes for each scan, without
corrections.
