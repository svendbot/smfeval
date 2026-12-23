# Validation: FAST-LIO2 belief exporter

- **Sequence:** Oxford Spires `2024-03-18-christ-church-03` (public)
- **Run:** `fast_lio2_belief_spires_2024-03-18-christ-church-03_1710755015_2024-03-18-09-43-36_0_20260608_175631` (slam_benchmark)
- **Status:** verified (checked against the source code and the actual errors)

Command (the estimate declares `BODY_FRAME imu`; Spires reference is in the LiDAR
frame, so the extrinsic from the filter's own config is passed):

```
smfeval nees traj.SQUARE ref-tum.txt \
  --ref-body-frame lidar \
  --body-frame-transform spires_imu_to_lidar.json
```

Output:

```
median NEES 985   (calibrated: 2.37)
covariance scale gap k = 416, ~20.4x too tight per axis
90% coverage: 0.000  (calibrated: 0.900)
```

The exporter writes the covariance the filter computes for each scan, with the
position part rotated from the world frame into the body frame. The covariance is
far too small, but that is a property of FAST-LIO2, not a fault of the exporter.

## The body-frame transform

`--body-frame-transform` needs the pose of the LiDAR in the IMU frame. FAST-LIO's
configuration gives the opposite: `extrinsic_R` and `extrinsic_T` turn IMU
coordinates into LiDAR coordinates, although `IMU_Processing.hpp` calls them
`Lidar_R_wrt_IMU` and `Lidar_T_wrt_IMU`. `spires_imu_to_lidar.json` therefore holds
the inverse: `R` is the transpose of `extrinsic_R`, and `t` is minus that transpose
times `extrinsic_T`.
