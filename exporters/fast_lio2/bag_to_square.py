#!/usr/bin/env python3
"""Convert /Belief (fast_lio/Belief) messages in a rosbag to SQUARE gaussian.

Conventions are pinned by msg/Belief.msg:
  TANGENT_CONVENTION right_perturbation
  TANGENT_ORDER      translation_rotation   (pos at [0..2], rot at [3..5])
The 6x6 covariance is stored row-major in msg.covariance; SQUARE wants the
21 lower-triangular entries in row-major order.

BODY_FRAME defaults to ``imu`` for FAST-LIO2: the state pose is published in
the IMU frame (see use-ikfom.hpp). Scoring against a reference in a different body
frame (e.g. Spires reference is in the LiDAR frame) requires smfeval's
--body-frame-transform extrinsic.

The filter's position error is additive in the world frame, so the covariance
is rotated into the body frame here to make it a right_perturbation one (see
native_to_right_perturbation).

Usage: bag_to_square.py <bag> <out.SQUARE> [topic=/Belief]
"""

import sys

import numpy as np
import rosbag

_TS = "{:.9f}"
_V = "{:.17g}"

ALGORITHM = "fast_lio2"
BODY_FRAME = "imu"
# Bags recorded with an earlier version of the patch have a field "gauge" with
# these names in place of the field "gauge_freedom".
OLD_GAUGE_NAMES = {
  "fixed": "none",
  "gravity_yaw": "position_yaw",
  "se3": "position_orientation",
  "sim3": "position_orientation_scale",
}


def native_to_right_perturbation(quat_xyzw, cov):
  """Map a (world position, right rotation) error covariance to SE(3).

  The filter's state is R^3 x SO(3): its position error is additive in the
  world frame, ``p = p_mean + dp``. SQUARE's right_perturbation means
  ``T = T_mean * Exp(xi)``, whose translation part lives in the body frame:
  ``rho = R^T dp`` to first order. The rotation error is the same in both.
  """
  x, y, z, w = np.asarray(quat_xyzw, dtype=float) / np.linalg.norm(quat_xyzw)
  R = np.array(
    [
      [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
  )
  J = np.eye(6)
  J[:3, :3] = R.T
  return J @ np.asarray(cov, dtype=float).reshape(6, 6) @ J.T


def main():
  bag_path, out_path, *rest = sys.argv[1:]
  topic = rest[0] if rest else "/Belief"

  with rosbag.Bag(bag_path, "r") as bag, open(out_path, "w") as f:
    wrote_header = False
    for _, msg, _ in bag.read_messages(topics=[topic]):
      if not wrote_header:
        if hasattr(msg, "gauge_freedom"):
          gauge_freedom = msg.gauge_freedom
        else:
          gauge_freedom = OLD_GAUGE_NAMES[msg.gauge.strip() or "se3"]
        f.write("#%FORMAT SQUARE/0.4\n")
        f.write("#%REPRESENTATION gaussian\n")
        f.write("#%POSE_FRAME world\n")
        f.write(f"#%BODY_FRAME {BODY_FRAME}\n")
        f.write(f"#%GAUGE_FREEDOM {gauge_freedom}\n")
        f.write("#%TIMESTAMP_UNIT seconds\n")
        f.write(f"#%ALGORITHM {ALGORITHM}\n")
        f.write("#%TANGENT_CONVENTION right_perturbation\n")
        f.write("#%TANGENT_ORDER translation_rotation\n")
        wrote_header = True

      ts = msg.header.stamp.to_sec()
      p = msg.pose.position
      q = msg.pose.orientation
      cov = msg.covariance  # 36 floats, row-major 6x6
      cov = native_to_right_perturbation((q.x, q.y, q.z, q.w), cov)
      tri = [cov[i, j] for i in range(6) for j in range(i + 1)]
      cols = [
        _TS.format(ts),
        _V.format(p.x),
        _V.format(p.y),
        _V.format(p.z),
        _V.format(q.x),
        _V.format(q.y),
        _V.format(q.z),
        _V.format(q.w),
        *(_V.format(v) for v in tri),
      ]
      f.write(" ".join(cols) + "\n")


if __name__ == "__main__":
  main()
