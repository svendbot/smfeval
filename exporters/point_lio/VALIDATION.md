# Validation: Point-LIO belief exporter

- **Sequence:** Oxford Spires `2024-03-18-christ-church-03` (public)
- **Run:** `point_lio_belief_spires_2024-03-18-christ-church-03_1710755015_2024-03-18-09-43-36_0_20260608_175111` (slam_benchmark)
- **Status:** verified (audited against source and empirical error scatter)

Command:

```
smfeval nees traj.SQUARE ref-tum.txt \
  --ref-body-frame lidar \
  --body-frame-transform spires_imu_to_lidar.json
```

> **Needs a rerun.** This output predates the fix that rotates the position
> covariance into the body frame (`native_to_right_perturbation`). On the
> regression excerpt of this run the fix moves k by -3% (2.27 to 2.21).

Output (verbatim):

```
median NEES 39.7   (calibrated: 2.37)
covariance scale gap k = 16.8, ~4.09x too tight per axis
90% coverage: 0.016  (calibrated: 0.900)
```

The verdict reflects the filter's raw per-scan covariance.
