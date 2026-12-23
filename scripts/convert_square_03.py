#!/usr/bin/env python3
"""Convert SQUARE/0.3 files from the smfeval exporters to the current format.

Exporters before 2026-12-23 wrote the position covariance in the world frame
under a header that says body frame. The header does not tell old files from
fixed ones, so this script looks at the covariances.

Each filter's position uncertainty is steady in one frame: the world for the
LiDAR-inertial filters, the body for I2EKF-LO. While the robot turns, the
reading of the file that puts the covariance in the right frame changes less
than the other. The two are compared over pairs of poses with a turn between
them:

- mislabelled: the covariance is rotated into the body frame.
- correct: the covariance is kept.
- undecided: too little turning, or no clear difference. Nothing is written;
  export the file from the bag again.

Exporting again is always the safer choice when the bag exists.

  uv run python scripts/convert_square_03.py old.SQUARE new.SQUARE
"""

import argparse
import io
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from smfeval.format import FORMAT_VERSION, TangentConvention, TangentOrder
from smfeval.io import iter_steps, parse_header, write_header, write_steps
from smfeval.steps import GaussianStep

OLD_VERSION = "SQUARE/0.3"
# Frame in which each filter's position uncertainty is steady, measured on
# Oxford Spires christ-church-03. Only these exporters had the bug.
STEADY_FRAME = {
  "fast_lio2_belief": "world",
  "faster_lio_belief": "world",
  "point_lio_belief": "world",
  "i2ekf_lo_belief": "body",
}
# Names that changed. The exporters only wrote gaussian_se3 files.
NEW_NAMES = {
  f"#%FORMAT {OLD_VERSION}\n": f"#%FORMAT {FORMAT_VERSION}\n",
  "#%REPRESENTATION gaussian_se3\n": "#%REPRESENTATION gaussian\n",
  "#%GAUGE fixed\n": "#%GAUGE_FREEDOM none\n",
  "#%GAUGE gravity_yaw\n": "#%GAUGE_FREEDOM position_yaw\n",
  "#%GAUGE se3\n": "#%GAUGE_FREEDOM position_orientation\n",
  "#%GAUGE sim3\n": "#%GAUGE_FREEDOM position_orientation_scale\n",
}
LAGS = (3, 5, 10, 20)  # poses
MIN_TURN_DEG = 5.0
MIN_POSES = 200
MIN_PAIRS = 100
MIN_CHANGE = 1e-6  # per pair, of a covariance scaled to trace 1
# Change if mislabelled, over change if correct. Measured on whole files: 0.48
# to 0.67 for mislabelled ones and 1.15 to 2.1 for correct ones.
MISLABELLED_BELOW = 0.8
CORRECT_ABOVE = 1.1


def _change(cov: np.ndarray, R: np.ndarray) -> tuple[float, int]:
  """Summed change of a covariance series between poses with a turn between."""
  total, pairs = 0.0, 0
  for lag in LAGS:
    turn = Rotation.from_matrix(
      R[:-lag].transpose(0, 2, 1) @ R[lag:]
    ).magnitude()
    turned = np.degrees(turn) > MIN_TURN_DEG
    step = np.linalg.norm(cov[lag:] - cov[:-lag], axis=(1, 2))
    total += float(step[turned].sum())
    pairs += int(turned.sum())
  return total, pairs


def classify(steps: list[GaussianStep], steady: str) -> tuple[str, float]:
  """('mislabelled' | 'correct' | 'undecided', change ratio)."""
  if len(steps) < MIN_POSES:
    return "undecided", float("nan")
  R = Rotation.from_quat([s.quat_xyzw for s in steps]).as_matrix()
  R_inv = R.transpose(0, 2, 1)
  cov = np.array([s.covariance[:3, :3] for s in steps])
  # the shape and direction matter here, not the size
  cov = cov / np.trace(cov, axis1=1, axis2=2)[:, None, None]
  if steady == "world":
    if_mislabelled, if_correct = cov, R @ cov @ R_inv
  else:
    if_mislabelled, if_correct = R_inv @ cov @ R, cov
  a, pairs = _change(if_mislabelled, R)
  b, _ = _change(if_correct, R)
  # A covariance equal in all directions looks the same in both frames, and
  # only rounding would tell them apart.
  if pairs < MIN_PAIRS or not min(a, b) > MIN_CHANGE * pairs:
    return "undecided", float("nan")
  ratio = a / b
  if ratio < MISLABELLED_BELOW:
    return "mislabelled", ratio
  return ("correct" if ratio > CORRECT_ABOVE else "undecided"), ratio


def rotate_to_body(step: GaussianStep) -> None:
  J = np.eye(6)
  J[:3, :3] = Rotation.from_quat(step.quat_xyzw).as_matrix().T
  step.covariance = J @ step.covariance @ J.T


def main(argv: list[str] | None = None) -> int:
  p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
  p.add_argument("old", type=Path)
  p.add_argument("new", type=Path)
  args = p.parse_args(argv)
  if args.new.exists():
    print(f"error: {args.new} exists", file=sys.stderr)
    return 2

  text = args.old.read_text(encoding="utf-8-sig")
  if f"#%FORMAT {OLD_VERSION}\n" not in text:
    print(f"error: {args.old} is not {OLD_VERSION}", file=sys.stderr)
    return 2
  for old, new in NEW_NAMES.items():
    text = text.replace(old, new, 1)
  f = io.StringIO(text)
  header = parse_header(f)
  steps = [s for s in iter_steps(f, header) if isinstance(s, GaussianStep)]
  steady = STEADY_FRAME.get(header.algorithm)
  if (
    steady is None
    or header.tangent_convention is not TangentConvention.RIGHT
    or header.tangent_order is not TangentOrder.TRANS_ROT
  ):
    print(
      f"error: not from an smfeval exporter (algorithm {header.algorithm!r})",
      file=sys.stderr,
    )
    return 2

  verdict, ratio = classify(steps, steady)
  print(f"{args.old.name}: {verdict} (change ratio {ratio:.2f})")
  if verdict == "undecided":
    print(
      "nothing written; export the file from the bag again", file=sys.stderr
    )
    return 1
  if verdict == "mislabelled":
    for s in steps:
      rotate_to_body(s)
  header.algorithm = header.algorithm.removesuffix("_belief")
  with args.new.open("w") as out:
    write_header(out, header)
    write_steps(out, steps, header)
  return 0


if __name__ == "__main__":
  sys.exit(main())
