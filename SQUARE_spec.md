# SQUARE-Format Specification

**Version:** SQUARE/0.4

A SQUARE file is a text file with the trajectory a SLAM system estimated and the
uncertainty it stated for each pose. It has a header, which describes the file,
followed by the rows. smfeval reads the current version only.

## Header

Each header line is `#%`, a field name, and a value.

| Field | Value |
|---|---|
| `FORMAT` | `SQUARE/0.4` |
| `REPRESENTATION` | `gaussian`, `particles`, or `poses_only` |
| `POSE_FRAME` | name of the frame the poses are expressed in, for example `world` |
| `BODY_FRAME` | name of the part of the robot whose pose is given, for example `imu` or `lidar` |
| `GAUGE_FREEDOM` | what the system chose freely at the start: `none`, `position_yaw`, `position_orientation`, or `position_orientation_scale` |
| `TIMESTAMP_UNIT` | `seconds`, `milliseconds`, `microseconds`, or `nanoseconds` |
| `ALGORITHM` | name of the system, with its version or commit if known, for example `fast_lio2 7cc4175` |

All of these are required. Some files need more:

| Field | Value | Required for |
|---|---|---|
| `TANGENT_CONVENTION` | `right_perturbation` or `left_perturbation` | `gaussian` |
| `TANGENT_ORDER` | `translation_rotation` or `rotation_translation` | `gaussian` |
| `WEIGHT_FORMAT` | `linear`, or `log` for the natural logarithms of the weights | `particles` with weights; not allowed without |

## Rows

Columns are separated by spaces. Positions are in metres and orientations are unit
quaternions. Timestamps must not decrease and must resolve at least one microsecond.
If the last row has too few columns, it is ignored, because the program may have
stopped while writing it.

### `gaussian`

One row for each pose, with 29 columns:

```
timestamp tx ty tz qx qy qz qw c11 c21 c22 c31 c32 c33 c41 ... c66
```

`c11` to `c66` are the entries on and below the diagonal of the 6x6 covariance, row
by row. It is the covariance of a small error with three translation entries, in
metres, and three rotation entries, as an axis-angle vector in radians.
`TANGENT_ORDER` says which three come first. `TANGENT_CONVENTION` says how the error
acts on the mean pose, where `Exp` turns the error into a pose:

- `right_perturbation`: pose = mean * Exp(error)
- `left_perturbation`: pose = Exp(error) * mean

### `particles`

One row for each particle, with 10 columns, or 9 without weights:

```
timestamp particle_id [weight] tx ty tz qx qy qz qw
```

The particles of one timestamp are on consecutive rows, with the timestamp written
the same way in each. `particle_id` counts from 0 within each timestamp. The number
of particles may change, and the weights do not have to sum to 1.

### `poses_only`

One row for each pose, with 8 columns, as in a TUM file:

```
timestamp tx ty tz qx qy qz qw
```
