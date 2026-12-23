from pathlib import Path
from typing import cast

import numpy as np

from smfeval.format import (
  FORMAT_VERSION,
  FormatError,
  GaugeFreedom,
  Representation,
  SquareHeader,
  TangentConvention,
  TangentOrder,
  TimestampUnit,
  TumHeader,
)
from smfeval.io.header import parse_enum, parse_header
from smfeval.io.reader import iter_steps
from smfeval.io.triangular import unpack_lower_triangular
from smfeval.steps import DeterministicStep, GaussianStep, Step

# a covariance file row is a timestamp and 21 covariance entries
_COV_FILE_FIELDS = 22
_COV_FILE_ATOL_S = 1e-6


def _scan_head(path: Path) -> tuple[bool, list[str]]:
  """Scan past blank/comment lines: (saw ``#%FORMAT`` marker, first data fields)."""
  with path.open(encoding="utf-8-sig") as f:
    for line in f:
      s = line.strip()
      if not s:
        continue
      if s.startswith("#%FORMAT"):
        return True, []
      if s.startswith("#"):
        continue
      return False, s.split()
  return False, []


def looks_like_tum(path: Path) -> bool:
  """True if the file has no ``#%FORMAT`` header, as TUM files do not."""
  return not _scan_head(path)[0]


def sniff_tum_columns(path: Path) -> int:
  """Field count of the first data row of a trajectory file without a header."""
  return len(_scan_head(path)[1])


def load_tum(
  path: Path, pose_frame: str, body_frame: str
) -> tuple[TumHeader, list[DeterministicStep]]:
  header = TumHeader(pose_frame=pose_frame, body_frame=body_frame)
  with path.open(encoding="utf-8-sig") as f:
    steps = cast(
      "list[DeterministicStep]", list(iter_steps(f, header.to_square()))
    )
  return header, steps


def _gaussian_header(
  pose_frame: str,
  body_frame: str,
  tangent_convention: TangentConvention,
  tangent_order: TangentOrder,
  gauge_freedom: GaugeFreedom,
  algorithm: str,
) -> SquareHeader:
  return SquareHeader(
    format_version=FORMAT_VERSION,
    representation=Representation.GAUSSIAN,
    pose_frame=pose_frame,
    body_frame=body_frame,
    gauge_freedom=gauge_freedom,
    timestamp_unit=TimestampUnit.SECONDS,
    algorithm=algorithm,
    tangent_convention=tangent_convention,
    tangent_order=tangent_order,
  )


def load_tum_gaussian(
  path: Path,
  *,
  pose_frame: str,
  body_frame: str,
  tangent_convention: TangentConvention = TangentConvention.RIGHT,
  tangent_order: TangentOrder = TangentOrder.TRANS_ROT,
  gauge_freedom: GaugeFreedom = GaugeFreedom.POSITION_ORIENTATION,
) -> tuple[SquareHeader, list[GaussianStep]]:
  """Load a TUM file with the covariance in the same rows.

  Each row holds the 8 TUM columns, then the 21 covariance entries in the
  order of :mod:`smfeval.io.triangular`. The file has no header, so the
  arguments supply the frames and the covariance convention.
  """
  header = _gaussian_header(
    pose_frame,
    body_frame,
    tangent_convention,
    tangent_order,
    gauge_freedom,
    "tum+cov",
  )
  with path.open(encoding="utf-8-sig") as f:
    steps = cast("list[GaussianStep]", list(iter_steps(f, header)))
  return header, steps


def _cov_file_enum(cls, line: str):
  """Parse a ``#%KEY value`` line of a covariance file into an enum member."""
  key, _, value = line[2:].partition(" ")
  return parse_enum(cls, key, value.strip())


def load_covariance_file(
  path: Path,
) -> tuple[
  np.ndarray, np.ndarray, TangentConvention | None, TangentOrder | None
]:
  """Read the covariances that belong to a TUM file.

  Rows are ``timestamp c11 c21 c22 c31 ... c66`` (22 fields), with the
  covariance entries in the order of :mod:`smfeval.io.triangular`. Lines that
  start with ``#`` are comments, except ``#%TANGENT_CONVENTION <value>`` and
  ``#%TANGENT_ORDER <value>``, which state the convention of the file. Returns
  timestamps (n,), covariances (n, 6, 6), and the stated convention and order,
  each None if the file does not state it.
  """
  ts: list[float] = []
  covs: list[np.ndarray] = []
  convention: TangentConvention | None = None
  order: TangentOrder | None = None
  for raw in path.read_text(encoding="utf-8-sig").splitlines():
    s = raw.strip()
    if not s:
      continue
    if s.startswith("#%TANGENT_CONVENTION"):
      convention = _cov_file_enum(TangentConvention, s)
      continue
    if s.startswith("#%TANGENT_ORDER"):
      order = _cov_file_enum(TangentOrder, s)
      continue
    if s.startswith("#"):
      continue
    parts = s.split()
    if len(parts) != _COV_FILE_FIELDS:
      raise FormatError(
        f"covariance file row has {len(parts)} fields, expected "
        f"{_COV_FILE_FIELDS} (a timestamp and 21 covariance entries)"
      )
    try:
      vals = [float(p) for p in parts]
    except ValueError as e:
      raise FormatError(
        f"non-numeric value in covariance file row: {s!r}"
      ) from e
    ts.append(vals[0])
    covs.append(unpack_lower_triangular(vals[1:]))
  if not ts:
    raise FormatError(f"covariance file {path} has no data rows")
  return np.asarray(ts), np.stack(covs), convention, order


def attach_covariances(
  steps: list[DeterministicStep],
  ts: np.ndarray,
  covs: np.ndarray,
  *,
  atol: float = _COV_FILE_ATOL_S,
) -> list[GaussianStep]:
  """Pair each TUM pose with the covariance in the same position.

  The timestamps of a pair may differ by at most ``atol`` seconds. A larger
  difference is an error, because the pose would be scored against the
  covariance of another pose.
  """
  if len(steps) != ts.size:
    raise FormatError(
      f"covariance file has {ts.size} rows for {len(steps)} poses; "
      "it needs one row per pose"
    )
  out: list[GaussianStep] = []
  for s, t, cov in zip(steps, ts, covs, strict=True):
    if abs(s.timestamp - t) > atol:
      raise FormatError(
        f"covariance file timestamp {t!r} does not match pose timestamp "
        f"{s.timestamp!r} (tolerance {atol} s); the rows must be in the same order"
      )
    out.append(
      GaussianStep(
        timestamp=s.timestamp,
        translation=s.translation,
        quat_xyzw=s.quat_xyzw,
        covariance=cov,
      )
    )
  return out


def load_tum_with_covariance_file(
  path: Path,
  cov_path: Path,
  *,
  pose_frame: str,
  body_frame: str,
  tangent_convention: TangentConvention = TangentConvention.RIGHT,
  tangent_order: TangentOrder = TangentOrder.TRANS_ROT,
  gauge_freedom: GaugeFreedom = GaugeFreedom.POSITION_ORIENTATION,
) -> tuple[SquareHeader, list[GaussianStep]]:
  """Load TUM poses and their covariances from two files.

  A convention stated in the covariance file takes precedence over the
  arguments.
  """
  _, det_steps = load_tum(path, pose_frame=pose_frame, body_frame=body_frame)
  ts, covs, conv_override, order_override = load_covariance_file(cov_path)
  header = _gaussian_header(
    pose_frame,
    body_frame,
    conv_override or tangent_convention,
    order_override or tangent_order,
    gauge_freedom,
    "tum+cov",
  )
  return header, attach_covariances(det_steps, ts, covs)


def load_square(path: Path) -> tuple[SquareHeader, list[Step]]:
  with path.open(encoding="utf-8-sig") as f:
    header = parse_header(f)
    steps = list(iter_steps(f, header))
  return header, steps


def load_reference(
  path: Path, *, pose_frame: str, body_frame: str | None
) -> tuple[SquareHeader, list[Step]]:
  """Load a reference trajectory from a SQUARE file or a TUM file.

  A TUM file does not state its body frame, so ``body_frame`` is required
  for one; raises :class:`FormatError` when it is missing.
  """
  if not looks_like_tum(path):
    header, steps = load_square(path)
    if header.representation is Representation.PARTICLES:
      raise FormatError(
        "the reference must have one pose per timestamp; "
        f"{path.name} is particles"
      )
    return header, steps
  if body_frame is None:
    raise FormatError(
      "the reference is a TUM file, which does not state its body frame; "
      "pass --ref-body-frame <name>"
    )
  tum, dsteps = load_tum(path, pose_frame=pose_frame, body_frame=body_frame)
  return tum.to_square(), list(dsteps)


def load_estimate(
  path: Path,
  *,
  cov: Path | None = None,
  pose_frame: str = "world",
  body_frame: str | None = None,
  tangent_convention: TangentConvention = TangentConvention.RIGHT,
  tangent_order: TangentOrder = TangentOrder.TRANS_ROT,
  gauge_freedom: GaugeFreedom = GaugeFreedom.POSITION_ORIENTATION,
) -> tuple[SquareHeader, list[Step]]:
  """Load an estimate from a SQUARE file or a TUM file.

  A TUM file may have the covariance in the same rows (29 columns), in a
  separate file ``cov``, or not at all; without one, the steps are
  deterministic. A TUM file has no header, so ``body_frame`` is required. Raises
  FormatError if it is missing or the columns are not recognized.
  """
  bare = looks_like_tum(path)
  ncols = sniff_tum_columns(path) if bare else 0
  if cov is not None and ncols != 8:
    raise FormatError(
      "--cov only applies to a TUM estimate with 8 columns; "
      f"{path.name} " + (f"has {ncols} columns" if bare else "is a SQUARE file")
    )
  if not bare:
    return load_square(path)

  if body_frame is None:
    raise FormatError(
      "the estimate is a TUM file, which does not state its body frame; "
      "pass --est-body-frame <name>"
    )
  if ncols == 29:
    hdr, gsteps = load_tum_gaussian(
      path,
      pose_frame=pose_frame,
      body_frame=body_frame,
      tangent_convention=tangent_convention,
      tangent_order=tangent_order,
      gauge_freedom=gauge_freedom,
    )
    steps: list[Step] = list(gsteps)
    return hdr, steps
  if cov is not None:  # ncols == 8, checked above
    hdr, gsteps = load_tum_with_covariance_file(
      path,
      cov,
      pose_frame=pose_frame,
      body_frame=body_frame,
      tangent_convention=tangent_convention,
      tangent_order=tangent_order,
      gauge_freedom=gauge_freedom,
    )
    steps = list(gsteps)
    return hdr, steps
  if ncols == 8:
    tum, dsteps = load_tum(path, pose_frame=pose_frame, body_frame=body_frame)
    header = tum.to_square()
    header.gauge_freedom = gauge_freedom
    steps = list(dsteps)
    return header, steps
  raise FormatError(
    f"the estimate has no SQUARE header and {ncols} columns; expected a TUM "
    "file with 8 columns, or 29 with the covariance entries"
  )
