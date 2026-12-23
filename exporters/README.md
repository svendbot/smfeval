# Exporters

Most SLAM filters compute a covariance but do not publish it. Each directory here
has what is needed to make one filter publish its covariance and to convert the
recording to a SQUARE file:

- `belief-publisher.patch`: the change to the filter.
- `UPSTREAM`: the repository and commit the patch applies to, as `URL @ sha`.
- `bag_to_square.py`: converts the recorded topic to a SQUARE file. It needs
  `rosbag` and is not part of the smfeval package.
- `VALIDATION.md`: the `smfeval nees` command and its output on a public sequence.
- `spires_imu_to_lidar.json`, for filters that report the pose of the IMU: the pose
  of the LiDAR in the IMU frame, which the validation command needs because the
  reference is the pose of the LiDAR.

## Status

| Filter     | Upstream                         | Commit         | Status   | Sequence                | k                       |
|------------|----------------------------------|----------------|----------|-------------------------|-------------------------|
| FAST-LIO2  | github.com/hku-mars/FAST_LIO     | `7cc4175de6f8` | verified | Spires christ-church-03 | 416                     |
| Faster-LIO | github.com/gaoxiang12/faster-lio | `ea0e0910a4cf` | verified | Spires christ-church-03 | 1.86e7 (to be repeated) |
| Point-LIO  | github.com/hku-mars/Point-LIO    | `97b0042e397e` | verified | Spires christ-church-03 | 16.8 (to be repeated)   |
| I2EKF-LO   | github.com/YWL0720/I2EKF-LO      | `8d2158cda30e` | verified | Spires christ-church-03 | 1.77e10 (to be repeated)|

`k` is the factor by which the filter's covariance is too small. It describes the
filter, not the exporter: an exporter is correct if it writes the covariance the
filter has, even if that covariance is wrong.

The values marked "to be repeated" were measured before a bug in the converters was
fixed: they wrote the position covariance in the world frame instead of the body
frame. Each `VALIDATION.md` says how much this changes the result on a short part of
the sequence.

- **verified**: we checked in the source code of the filter that the exported
  covariance is the one the filter uses, and compared it with the actual errors.
- **contributed**: all files are there, but we have not checked the source code.

The check matters because a wrong export looks like an overconfident filter.

## Adding an exporter

Open a pull request with a directory that has the files above, and include:

1. the output of `smfeval validate --strict your.SQUARE`, which checks that every
   covariance is positive definite and of a plausible size;
2. the `smfeval nees` command and its complete output on a public sequence.

Check which frame the position error is in. Many filters, including those built on
IKFoM, keep it in the world frame, but `right_perturbation` needs it in the body
frame. `native_to_right_perturbation` in any `bag_to_square.py` shows the conversion.

New exporters start as `contributed`. CI runs `scripts/check_exporters.py`, which
checks that the required files are there.
