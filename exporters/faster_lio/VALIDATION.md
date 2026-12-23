# Validation: Faster-LIO belief exporter

- **Sequence:** Oxford Spires `2024-03-18-christ-church-03` (public)
- **Run:** `faster_lio_belief_spires_2024-03-18-christ-church-03_1710755015_2024-03-18-09-43-36_0_20260608_164534` (slam_benchmark)
- **Status:** verified (audited against source and empirical error scatter)

Command:

```
smfeval nees traj.SQUARE ref-tum.txt \
  --ref-body-frame lidar \
  --body-frame-transform spires_imu_to_lidar.json
```

> **Needs a rerun.** This output predates the fix that rotates the position
> covariance into the body frame (`native_to_right_perturbation`). On the
> regression excerpt of this run the fix moves k by -15% (6.54e5 to 5.54e5).

Output (verbatim):

```
median NEES 4.4e7   (calibrated: 2.37)
covariance scale gap k = 1.86e7, ~4.31e3x too tight per axis
90% coverage: 0.000  (calibrated: 0.900)
```

Note: upstream Faster-LIO contained a rot/pos block swap and a dead write in
its odometry-covariance publication; `belief-publisher.patch` fixes both (see
the patch header). The verdict reflects the filter's raw per-scan covariance.
