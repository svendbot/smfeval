# Validation: Point-LIO belief exporter

- **Sequence:** Oxford Spires `2024-03-18-christ-church-03` (public)
- **Run:** `point_lio_belief_spires_2024-03-18-christ-church-03_1710755015_2024-03-18-09-43-36_0_20260608_175111` (slam_benchmark)
- **Status:** verified (checked against the source code and the actual errors)

Command:

```
smfeval nees traj.SQUARE ref-tum.txt \
  --ref-body-frame lidar \
  --body-frame-transform spires_imu_to_lidar.json
```

> **Needs a rerun.** This output was made before the converter rotated the
> position covariance into the body frame (`native_to_right_perturbation`). On the
> part of this run that the tests use, the fix changes k by -3% (2.27 to 2.21).

Output:

```
median NEES 39.7   (calibrated: 2.37)
covariance scale gap k = 16.8, ~4.09x too tight per axis
90% coverage: 0.016  (calibrated: 0.900)
```

The result describes the covariance the filter computes for each scan, without
corrections.
