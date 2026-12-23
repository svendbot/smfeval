"""smfeval CLI: validate and score commands."""

import argparse
import json
import sys
from dataclasses import asdict, dataclass, replace
from enum import Enum
from pathlib import Path

import numpy as np

from smfeval.align import (
  apply_body_transform,
  fit_alignment,
  propagate_step,
)
from smfeval.align.fit import AlignmentFit
from smfeval.format import (
  FormatError,
  GaugeFreedom,
  InputError,
  Representation,
  SquareHeader,
  TangentConvention,
  TangentOrder,
  WeightFormat,
)
from smfeval.io import (
  load_estimate,
  load_reference,
  load_square,
  looks_like_tum,
)
from smfeval.report import (
  Report,
  build_report,
  diagnose,
  render_report,
)
from smfeval.report.verdict import (
  nees_verdict,
  pair_verdict_dict,
  render_nees_verdict,
  render_pair_verdict,
)
from smfeval.scoring import (
  AneesResult,
  anees_consistency,
  bias_variance,
  calibrate,
  energy_score,
  ensemble_diagnostics,
  gaussian_log_score,
  relative_calibration,
  relative_translation_error,
  student_t_logscore_sweep,
  summarize,
  translation_components,
  translation_crps,
  translation_magnitude_interval_score,
)
from smfeval.scoring.alignment_error import alignment_sigma
from smfeval.scoring.calibration import translation_nees
from smfeval.scoring.pairwise import (
  PAIR_NOTE,
  pair_translation_nees,
)
from smfeval.se3.lie import (
  adjoint,
  body_position_covariance,
  homogeneous,
  is_positive_definite,
  pose_matrix,
  position_covariance,
)
from smfeval.steps import DeterministicStep, EnsembleStep, GaussianStep, Step
from smfeval.sync import (
  MAX_GAP_LENGTH_SCALES,
  MatchResult,
  SyncMode,
  interpolate_ref_at,
  match_timestamps,
  nearest_indices,
  sync_risk,
  trans_sigma,
)


def _float_list(text: str) -> list[float]:
  """Argparse type for comma-separated numbers."""
  return [float(x) for x in text.split(",") if x.strip()]


def _choices(enum: type[Enum]) -> str:
  """The accepted values; argparse would list the Python member names."""
  return "{" + ",".join(e.value for e in enum) + "}"


def _add_common_args(p: argparse.ArgumentParser) -> None:
  """Flags shared by the verbs that pair an estimate with a reference."""
  p.add_argument(
    "--t_max_diff",
    type=float,
    default=0.01,
    help="largest time in seconds between an estimated pose and its reference "
    "pose; poses without one that close are not scored (default 0.01)",
  )
  p.add_argument(
    "--t_offset",
    type=float,
    default=0.0,
    help="seconds to add to the timestamps of the estimate, to correct a known "
    "clock offset (default 0)",
  )
  p.add_argument(
    "--align",
    type=GaugeFreedom,
    default=None,
    choices=list(GaugeFreedom),
    metavar=_choices(GaugeFreedom),
    help="what to fit to the reference before scoring; by default the "
    "GAUGE_FREEDOM of the estimate",
  )
  p.add_argument(
    "--n_to_align",
    type=int,
    default=None,
    help="fit the alignment on the first N matched poses and score only the "
    "remainder, so no scored pose enters the fit",
  )
  p.add_argument(
    "--ref-body-frame",
    default=None,
    help="body frame of the reference (required when it is a TUM file)",
  )
  p.add_argument(
    "--ref-pose-frame",
    default="world",
    help="frame the poses of the reference are in, when it is a TUM "
    'file. Default "world". '
    "Must equal the estimate's POSE_FRAME; smfeval does not convert between "
    "pose frames.",
  )
  p.add_argument(
    "--body-frame-transform",
    type=Path,
    default=None,
    help='JSON file {"R": [9 floats row-major], "t": [3 floats]} with '
    "the pose of the reference body frame in the estimate body frame. "
    "Required when the two files declare different body frames.",
  )
  p.add_argument(
    "--sync",
    type=SyncMode,
    choices=list(SyncMode),
    metavar=_choices(SyncMode),
    default=SyncMode.NEAREST,
    help="how each estimated pose gets its reference pose. 'nearest' (default) "
    "takes the reference pose with the nearest timestamp; 'interpolate_ref' "
    "interpolates the reference at the timestamp of the estimate, with a "
    "Gaussian process (Zhang & Scaramuzza 2019, section IV.B).",
  )
  p.add_argument(
    "--sync_window",
    type=int,
    default=10,
    help="number of reference poses used for each interpolation when "
    "--sync=interpolate_ref",
  )
  p.add_argument(
    "--sync_length_scale",
    type=float,
    default=0.1,
    help="length scale in seconds of the Gaussian process when "
    "--sync=interpolate_ref. "
    "Estimates inside a reference gap longer than "
    f"{MAX_GAP_LENGTH_SCALES:g} length scales are dropped, so raise this for "
    "a slow reference.",
  )
  # options for a TUM estimate, which has no header --------------------------
  p.add_argument(
    "--cov",
    type=Path,
    default=None,
    help="file with the covariances of a TUM estimate. Each row is "
    "'timestamp c11 c21 c22 c31 ... c66': the 21 entries on and below the "
    "diagonal of the 6x6 covariance, row by row. It needs one row for each "
    "pose, in the same order",
  )
  p.add_argument(
    "--est-body-frame",
    default=None,
    help="body frame of the estimate, when it is a TUM file (required then; a "
    "SQUARE file states it in the header)",
  )
  p.add_argument(
    "--est-pose-frame",
    default="world",
    help='frame the poses of a TUM estimate are in (default "world")',
  )
  p.add_argument(
    "--tangent-convention",
    type=TangentConvention,
    choices=list(TangentConvention),
    metavar=_choices(TangentConvention),
    default=TangentConvention.RIGHT,
    help="convention of the covariances of a TUM estimate (default "
    "right_perturbation: the error is in the body frame)",
  )
  p.add_argument(
    "--tangent-order",
    type=TangentOrder,
    choices=list(TangentOrder),
    metavar=_choices(TangentOrder),
    default=TangentOrder.TRANS_ROT,
    help="order of the covariance entries of a TUM estimate (default "
    "translation_rotation)",
  )
  p.add_argument(
    "--gauge-freedom",
    type=GaugeFreedom,
    choices=list(GaugeFreedom),
    metavar=_choices(GaugeFreedom),
    default=GaugeFreedom.POSITION_ORIENTATION,
    help="what the system behind a TUM estimate chose freely when it started. "
    "It is fitted to the reference before scoring (default "
    "position_orientation)",
  )


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(prog="smfeval")
  sub = parser.add_subparsers(dest="cmd", required=True)

  pv = sub.add_parser("validate", help="check that a SQUARE file is valid")
  pv.add_argument("file", type=Path)
  pv.add_argument(
    "--strict",
    action="store_true",
    help="also check each covariance: positive definite, not zero, and of a "
    "plausible size. Contributed exporters must pass this",
  )

  pn = sub.add_parser(
    "nees",
    help="say whether the stated covariance matches the error, in three lines",
  )
  pn.add_argument("est", type=Path, help="SQUARE-format estimate file")
  pn.add_argument("ref", type=Path, help="reference file (SQUARE or TUM)")
  _add_common_args(pn)
  pn.add_argument(
    "--alpha",
    type=float,
    default=0.05,
    help="significance level of the verdict",
  )
  pn.add_argument(
    "--json", action="store_true", help="print the verdict as JSON"
  )

  pp = sub.add_parser(
    "pair",
    help="score two filters against each other, without a reference. If their "
    "difference is larger than both covariances allow, at least one of them "
    "is overconfident",
  )
  pp.add_argument(
    "a", type=Path, help="SQUARE-format trajectory A (aligned to B)"
  )
  pp.add_argument("b", type=Path, help="SQUARE-format trajectory B")
  pp.add_argument(
    "--t_max_diff",
    type=float,
    default=0.01,
    help="largest time in seconds between two poses that are compared "
    "(default 0.01)",
  )
  pp.add_argument(
    "--alpha",
    type=float,
    default=0.05,
    help="significance level of the verdict (default 0.05)",
  )
  pp.add_argument(
    "--min-matched",
    type=int,
    default=10,
    help="minimum timestamp matches required to score the pair",
  )
  pp.add_argument(
    "--body-frame-transform",
    type=Path,
    default=None,
    help='JSON file {"R": [9 floats row-major], "t": [3 floats]} with the '
    "pose of B's body frame in A's body frame. Required when the two files "
    "declare different body frames.",
  )
  pp.add_argument(
    "--json", action="store_true", help="print the verdict as JSON"
  )

  ps = sub.add_parser("score", help="produce a full scoring report")
  ps.add_argument("est", type=Path, help="SQUARE-format estimate file")
  ps.add_argument("ref", type=Path, help="reference file (SQUARE or TUM)")
  _add_common_args(ps)
  ps.add_argument(
    "--alpha",
    type=float,
    default=0.1,
    help="coverage and the interval score use the region that should hold the "
    "reference with probability 1 - alpha; also the significance level of the "
    "--calibration verdict (default 0.1)",
  )
  ps.add_argument(
    "--n_samples",
    type=int,
    default=128,
    help="number of positions drawn from each Gaussian belief for the energy "
    "score and the interval score (default 128)",
  )
  ps.add_argument(
    "--seed",
    type=int,
    default=0,
    help="seed for those draws and for the confidence intervals (default 0)",
  )
  ps.add_argument(
    "--rpe-window",
    type=_float_list,
    default=None,
    help="comma-separated time windows in seconds, for example 0.1,1,10. Reports "
    "the error of the change in position over each window (RPE). With "
    "--calibration, also checks whether that error is larger than the stated "
    "covariances allow.",
  )
  ps.add_argument(
    "--student-t",
    type=_float_list,
    default=None,
    help="comma-separated degrees of freedom, for example 3,5,10,30. Scores the reference under a Student-t belief with the "
    "stated mean and covariance, once per value, and compares the log scores "
    "with the Gaussian one. Says whether the errors are heavy-tailed or the "
    "covariance is just the wrong size. "
    "Requires gaussian input.",
  )
  ps.add_argument(
    "--ess-inflate",
    type=Path,
    default=None,
    help="text file with rows 'timestamp c'. Each covariance is multiplied by "
    "its factor c before scoring. Use it to test whether a correction for "
    "correlated measurements would fix the overconfidence. With "
    "--consume-ref-cov, the reference covariance is added after scaling.",
  )
  ps.add_argument(
    "--consume-ref-cov",
    action="store_true",
    help="add the uncertainty of the interpolated reference to the covariance of "
    "the estimate before scoring, so that interpolation error does not count "
    "against the filter. Requires --sync=interpolate_ref.",
  )
  ps.add_argument(
    "--calibration",
    action="store_true",
    help="test whether the mean NEES (the squared error in stated standard "
    "deviations) is what an honest covariance gives, and report the verdict "
    "optimistic, consistent, or conservative. Also reports the part of the log "
    "score that comes from the error and the part that comes from the size of "
    "the covariance. Requires gaussian input.",
  )
  ps.add_argument(
    "--json-out",
    type=Path,
    default=None,
    help="also write the report as JSON to this file",
  )
  ps.add_argument(
    "--json",
    action="store_true",
    help="print the report as JSON instead of text; docs/report.schema.json "
    "describes the fields",
  )

  args = parser.parse_args(argv)

  try:
    if args.cmd == "validate":
      return _validate(args.file, strict=args.strict)
    if args.cmd == "nees":
      return _nees(args)
    if args.cmd == "pair":
      return _pair(args)
    return _score(args)
  except (FormatError, InputError, OSError) as e:
    print(f"error: {e}", file=sys.stderr)
    return 2


# --strict per-row covariance magnitude plausibility bounds (m^2 / rad^2):
# below the floor the covariance is numerically degenerate-zero; above the
# ceiling it is physically implausible for a pose belief.
_STRICT_DIAG_FLOOR = 1e-12
_STRICT_DIAG_CEIL = 1e4
_STRICT_MAX_REPORTED = 5
_STRICT_QUAT_NORM_TOL = 1e-3


def _strict_row_problems(k: int, s: Step) -> list[str]:
  """Mechanical exporter checks for one step (the contributor-facing gate)."""
  problems: list[str] = []
  if isinstance(s, GaussianStep):
    cov = s.covariance
    if not np.all(np.isfinite(cov)):
      return [f"row {k}: non-finite covariance entries"]
    diag = np.diag(cov)
    if np.all(diag == 0.0):
      problems.append(f"row {k}: covariance is all-zero (degenerate)")
    else:
      if not is_positive_definite(cov):
        problems.append(f"row {k}: covariance is not positive definite")
      if np.any(diag < _STRICT_DIAG_FLOOR) or np.any(diag > _STRICT_DIAG_CEIL):
        problems.append(
          f"row {k}: covariance diagonal outside plausible range "
          f"[{_STRICT_DIAG_FLOOR:g}, {_STRICT_DIAG_CEIL:g}]: "
          f"min {diag.min():.3g}, max {diag.max():.3g}"
        )
  if isinstance(s, EnsembleStep):
    poses = s.particles
    if s.weights is not None:
      p = s.probabilities
      negative = s.weight_format is WeightFormat.LINEAR and np.any(
        s.weights < 0
      )
      if negative or p is None or not np.all(np.isfinite(p)):
        problems.append(f"row {k}: weights do not normalize to probabilities")
  else:
    poses = np.concatenate([s.translation, s.quat_xyzw])[None, :]
  if np.any(
    np.abs(np.linalg.norm(poses[:, 3:], axis=1) - 1.0) > _STRICT_QUAT_NORM_TOL
  ):
    problems.append(f"row {k}: quaternion is not unit norm")
  return problems


def _validate(path: Path, strict: bool = False) -> int:
  header, steps = load_square(path)
  n = len(steps)
  if strict:
    if not steps:
      raise FormatError(f"{path.name} has no data rows")
    by_row = [_strict_row_problems(k, s) for k, s in enumerate(steps)]
    problems = [p for row in by_row for p in row]
    if problems:
      for p in problems[:_STRICT_MAX_REPORTED]:
        print(f"strict: {p}", file=sys.stderr)
      raise FormatError(
        f"{path.name} failed strict validation "
        f"({sum(map(bool, by_row))}/{n} rows with problems)"
      )
  suffix = ", strict checks passed" if strict else ""
  print(
    f"ok: {path.name} ({header.representation.value}, {n} timesteps{suffix})"
  )
  return 0


def _json_default(obj):
  if isinstance(obj, Enum):
    return obj.value
  if isinstance(obj, np.ndarray):
    return obj.tolist()
  if isinstance(obj, np.generic):
    return obj.item()
  raise TypeError(f"not JSON serializable: {type(obj).__name__}")


def _report_json(rep: Report) -> str:
  return json.dumps(asdict(rep), indent=2, default=_json_default)


def _load_ess_cfile(path: Path) -> tuple[np.ndarray, np.ndarray]:
  """Read a per-scan ESS inflation file: ``timestamp c`` rows (# comments)."""
  ts: list[float] = []
  c: list[float] = []
  for raw in path.read_text().splitlines():
    if raw.startswith("#") or not raw.strip():
      continue
    try:
      t, factor = (float(tok) for tok in raw.split())
    except ValueError as e:
      raise FormatError(f"{path}: expected 'timestamp c', got {raw!r}") from e
    if not (np.isfinite(factor) and factor > 0):
      raise FormatError(f"{path}: inflation factor must be > 0, got {factor}")
    ts.append(t)
    c.append(factor)
  if not ts:
    raise FormatError(f"{path} has no data rows")
  return np.asarray(ts), np.asarray(c)


def _load_body_frame_transform(path: Path) -> np.ndarray:
  """Read an SE(3) ``T_est_body__ref_body`` from a JSON file with ``R``, ``t``.

  Matches the Spires ``cam-lidar-imu.yaml`` convention: ``R`` is the 3x3
  rotation row-major, ``t`` is the 3-vector. The semantics are that of a ROS
  transform ``target_T_source`` where ``target`` is the estimate's body frame
  and ``source`` is the reference's body frame.
  """
  try:
    data = json.loads(path.read_text())
    R = np.array(data["R"], dtype=float).reshape(3, 3)
    t = np.array(data["t"], dtype=float).reshape(3)
  except (KeyError, TypeError, ValueError) as e:
    raise FormatError(
      f'{path}: expected JSON {{"R": [9 floats], "t": [3 floats]}} ({e!r})'
    ) from e
  return homogeneous(R, t)


def _resolve_sync(
  args: argparse.Namespace,
  est_steps: list,
  ref_steps: list,
  est_header: SquareHeader,
) -> tuple[
  MatchResult, list, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None
]:
  """Pair estimate and reference poses by --sync mode.

  Sixth element is the matched reference covariance (Q, 6, 6) under interpolate_ref
  (the covariance of the interpolated reference), else None. Raises InputError when nothing matches.
  """
  est_ts = np.array([s.timestamp for s in est_steps])
  ref_ts = np.array([s.timestamp for s in ref_steps])
  ref_positions = np.array([s.translation for s in ref_steps])
  ref_quats = np.array([s.quat_xyzw for s in ref_steps])

  if args.sync is SyncMode.INTERPOLATE_REF:
    query_t = est_ts + args.t_offset
    max_gap_s = MAX_GAP_LENGTH_SCALES * args.sync_length_scale
    interp_t, interp_q, interp_cov, keep = interpolate_ref_at(
      query_t,
      ref_ts,
      ref_positions,
      ref_quats,
      window=args.sync_window,
      length_scale_s=args.sync_length_scale,
      max_gap_s=max_gap_s,
    )
    if not keep.any():
      raise InputError(
        "no estimate timestamp falls between reference samples at most "
        f"{max_gap_s:g} s apart; raise --sync_length_scale if the reference "
        "is slower than that"
      )
    if not keep.all():
      print(
        f"note: dropped {np.count_nonzero(~keep)} of {keep.size} poses "
        "outside the reference span or inside a reference gap longer than "
        f"{max_gap_s:g} s",
        file=sys.stderr,
      )
    est_idx = np.where(keep)[0]
    # ref_indices = -1: the interpolated reference is not a row in ref_steps.
    match_res = MatchResult(
      est_indices=est_idx,
      ref_indices=np.full(est_idx.size, -1, dtype=int),
      n_total=len(est_ts),
      n_matched=int(est_idx.size),
      n_dropped=int(len(est_ts) - est_idx.size),
      gap_seconds=np.zeros(est_idx.size),
    )
    matched_est = [est_steps[i] for i in est_idx]
    matched_ref_t = interp_t[est_idx]
    matched_ref_q = interp_q[est_idx]
    # Risk surrogate: GP predictive sigma - interpolation hits the query exactly,
    # but the predictive variance bounds how trustworthy that hit is.
    risks = np.sqrt(np.maximum(interp_cov[est_idx, 0, 0], 0.0))
    return (
      match_res,
      matched_est,
      matched_ref_t,
      matched_ref_q,
      risks,
      interp_cov[est_idx],
    )

  match_res = match_timestamps(est_ts, ref_ts, args.t_max_diff, args.t_offset)
  if match_res.n_matched == 0:
    raise InputError("no matched pairs")
  matched_est = [est_steps[i] for i in match_res.est_indices]
  matched_ref_t = ref_positions[match_res.ref_indices]
  matched_ref_q = ref_quats[match_res.ref_indices]
  risks = sync_risk(
    est_steps,
    ref_ts,
    ref_positions,
    match_res.est_indices,
    match_res.ref_indices,
    est_ts=est_ts,
    t_offset=args.t_offset,
    tangent_order=est_header.order,
    tangent_convention=est_header.convention,
  )
  return match_res, matched_est, matched_ref_t, matched_ref_q, risks, None


def _pose_scores(
  pr: "PreparedRun", n_samples: int, alpha: float, seed: int
) -> dict[str, list[float]]:
  """Every score of every scored pose, keyed as in the report's ``scores``."""
  order, convention = pr.est_header.order, pr.est_header.convention
  rng = np.random.default_rng(seed)
  crps_t: list[float] = []
  es: list[float] = []
  is_t: list[float] = []
  log_trans: list[float] = []
  for s, ref_t, ref_q in zip(
    pr.aligned_est, pr.matched_ref_t, pr.matched_ref_q, strict=True
  ):
    crps_t.append(translation_crps(s, ref_t, order, convention))
    es.append(energy_score(s, ref_t, order, n_samples, rng, convention))

    if isinstance(s, GaussianStep):
      ls = gaussian_log_score(s, ref_t, ref_q, order, convention)
      log_trans.append(ls.translation)
    if not isinstance(s, DeterministicStep):
      is_t.append(
        translation_magnitude_interval_score(
          s, ref_t, alpha, n_samples, rng, order, convention
        )
      )
  scores = {
    "translation_crps": crps_t,
    "energy_score": es,
    "log_score_translation": log_trans,
    "interval_score": is_t,
  }
  return {name: values for name, values in scores.items() if values}


def _per_pose(pr: "PreparedRun", scores: dict[str, list[float]]) -> dict:
  """Columns of equal length, one entry per scored pose, in time order."""
  header = pr.est_header
  error = [
    float(np.linalg.norm(s.translation - ref_t))
    for s, ref_t in zip(pr.aligned_est, pr.matched_ref_t, strict=True)
  ]
  columns: dict = {
    "timestamp": [float(s.timestamp) for s in pr.aligned_est],
    "position_error_m": error,
  }
  if header.representation is not Representation.POSES_ONLY:
    # None where an ensemble has too few effective particles for a covariance
    columns["nees"] = [
      translation_nees(s, ref_t, ref_q, header.order, header.convention)
      for s, ref_t, ref_q in zip(
        pr.aligned_est, pr.matched_ref_t, pr.matched_ref_q, strict=True
      )
    ]
  return columns | scores


@dataclass
class PreparedRun:
  """Estimate/reference pair after loading, frame checks, sync, and alignment.

  The per-pose fields cover the *scored* poses only: matched, carrying a usable
  belief, and not held out for the alignment fit.
  """

  est_header: SquareHeader
  aligned_est: list[Step]
  matched_ref_t: np.ndarray
  matched_ref_q: np.ndarray
  match: MatchResult
  fit: AlignmentFit
  risks: np.ndarray
  ref_cov: np.ndarray | None  # GP predictive covariance under interpolate_ref
  fit_length_m: float  # reference path length the alignment was fitted over
  n_held_out: int  # poses spent on the fit under --n_to_align
  n_unusable: int  # poses dropped for having no usable belief
  align_sigma_m: float  # median alignment error at the scored poses
  align_sigma_ratio: float | None  # the same in stated sigmas, if any


def _usable_beliefs(steps: list[Step], header: SquareHeader) -> np.ndarray:
  """Mask of the steps every score is defined for.

  A Gaussian needs a positive-definite position covariance in both the body
  and the world frame, since scores use either and rounding can separate the
  two; an ensemble needs weights that normalize.
  """
  gauss = [s for s in steps if isinstance(s, GaussianStep)]
  if gauss:
    beliefs = (
      np.array([s.translation for s in gauss]),
      np.array([s.quat_xyzw for s in gauss]),
      np.array([s.covariance for s in gauss]),
      header.order,
      header.convention,
    )
    return is_positive_definite(
      body_position_covariance(*beliefs)
    ) & is_positive_definite(position_covariance(*beliefs))
  return np.array([bool(np.isfinite(s.translation).all()) for s in steps])


def _load_estimate(args: argparse.Namespace) -> tuple[SquareHeader, list[Step]]:
  """Load the estimate; for a TUM file, print the assumed header values."""
  was_tum = looks_like_tum(args.est)
  header, steps = load_estimate(
    args.est,
    cov=args.cov,
    pose_frame=args.est_pose_frame,
    body_frame=args.est_body_frame,
    tangent_convention=args.tangent_convention,
    tangent_order=args.tangent_order,
    gauge_freedom=args.gauge_freedom,
  )
  if was_tum:
    suffix = ""
    if header.representation is Representation.GAUSSIAN:
      suffix = f", {header.convention.value}, {header.order.value}"
    print(
      f"note: TUM estimate read as {header.representation.value} "
      f"(body_frame={header.body_frame!r}, pose_frame={header.pose_frame!r}, "
      f"gauge_freedom={header.gauge_freedom.value}{suffix})",
      file=sys.stderr,
    )
  return header, steps


def _rebody(
  header: SquareHeader,
  steps: list[Step],
  target_body_frame: str,
  transform_path: Path,
) -> tuple[SquareHeader, list[Step]]:
  """Re-express a trajectory in another body frame and relabel its header."""
  T_off = _load_body_frame_transform(transform_path)
  steps = [
    apply_body_transform(
      s,
      T_off,
      tangent_convention=header.tangent_convention,
      tangent_order=header.tangent_order,
    )
    for s in steps
  ]
  return replace(header, body_frame=target_body_frame), steps


def _prepare(args: argparse.Namespace) -> PreparedRun:
  """Load est+ref, check frames, sync, and align (shared by score/nees)."""
  est_header, est_steps = _load_estimate(args)
  ref_header, ref_steps = load_reference(
    args.ref,
    pose_frame=args.ref_pose_frame,
    body_frame=args.ref_body_frame,
  )

  if est_header.pose_frame != ref_header.pose_frame:
    raise InputError(
      f"pose frames differ: the estimate is {est_header.pose_frame!r}, "
      f"reference is {ref_header.pose_frame!r}. The scoring tool does "
      "not transform between outer reference frames; pre-align both "
      "trajectories into a common pose frame, or pass --ref-pose-frame "
      "if the reference file is plain TUM and the default 'world' is wrong."
    )

  if est_header.body_frame != ref_header.body_frame:
    if args.body_frame_transform is None:
      raise InputError(
        f"body frames differ: the estimate is {est_header.body_frame!r}, "
        f"reference is {ref_header.body_frame!r}. Provide "
        "--body-frame-transform PATH with the SE(3) "
        "T_est_body__ref_body, or rewrite both trajectories in a common "
        "frame."
      )
    est_header, est_steps = _rebody(
      est_header, est_steps, ref_header.body_frame, args.body_frame_transform
    )

  match, matched_est, ref_t, ref_q, risks, ref_cov = _resolve_sync(
    args, est_steps, ref_steps, est_header
  )

  # Before the fit: an ensemble whose weights do not normalize has no position.
  usable = _usable_beliefs(matched_est, est_header)
  if not usable.any():
    raise InputError(
      f"none of the {usable.size} matched poses has a usable belief "
      "(positive-definite covariance, or weights that normalize)"
    )
  matched_est = [matched_est[i] for i in np.flatnonzero(usable)]
  ref_t, ref_q, risks = ref_t[usable], ref_q[usable], risks[usable]
  if ref_cov is not None:
    ref_cov = ref_cov[usable]

  n_held_out = args.n_to_align or 0
  if args.n_to_align is not None and not 3 <= n_held_out < len(matched_est):
    raise InputError(
      f"--n_to_align must be at least 3 and below the {len(matched_est)} "
      f"usable poses (got {args.n_to_align}); the remainder is what is scored"
    )
  n_fit = n_held_out or len(matched_est)
  fit_ref_t = ref_t[:n_fit]
  fit = fit_alignment(
    np.array([s.translation for s in matched_est[:n_fit]]),
    fit_ref_t,
    mode=args.align or est_header.gauge_freedom,
  )
  aligned = [
    propagate_step(
      s,
      fit.transform,
      scale=fit.scale,
      tangent_convention=est_header.tangent_convention,
      tangent_order=est_header.tangent_order,
    )
    for s in matched_est
  ]
  positions = np.array([s.translation for s in aligned])
  aligned_est = aligned[n_held_out:]
  align_sigma = alignment_sigma(
    fit, positions[:n_fit], fit_ref_t, positions[n_held_out:]
  )
  stated = np.array(
    [
      trans_sigma(s, est_header.order, est_header.convention)
      for s in aligned_est
    ]
  )
  has_sigma = stated > 0

  return PreparedRun(
    est_header=est_header,
    aligned_est=aligned_est,
    matched_ref_t=ref_t[n_held_out:],
    matched_ref_q=ref_q[n_held_out:],
    match=match,
    fit=fit,
    risks=risks[n_held_out:],
    ref_cov=None if ref_cov is None else ref_cov[n_held_out:],
    fit_length_m=float(
      np.linalg.norm(np.diff(fit_ref_t, axis=0), axis=1).sum()
    ),
    n_held_out=n_held_out,
    n_unusable=int(np.count_nonzero(~usable)),
    align_sigma_m=float(np.median(align_sigma)),
    align_sigma_ratio=(
      float(np.median(align_sigma[has_sigma] / stated[has_sigma]))
      if has_sigma.any()
      else None
    ),
  )


def _nees(args: argparse.Namespace) -> int:
  """Three-line calibration verdict on one estimate vs a reference."""
  pr = _prepare(args)
  if pr.est_header.representation is not Representation.GAUSSIAN:
    raise InputError(
      "nees needs gaussian (a published covariance); got "
      f"{pr.est_header.representation.value}. Use 'score' for "
      "a file with particles or without uncertainty."
    )

  comps = translation_components(
    pr.aligned_est,
    pr.matched_ref_t,
    pr.matched_ref_q,
    pr.est_header.order,
    pr.est_header.convention,
  )
  v = nees_verdict(
    np.asarray([c.nees for c in comps]),
    dof=3,
    alpha=args.alpha,
    n_unusable=pr.n_unusable,
  )
  if args.json:
    print(json.dumps(v.to_dict(), indent=2, default=_json_default))
  else:
    print(render_nees_verdict(v))
  return 0


def _pair(args: argparse.Namespace) -> int:
  """No-reference pairwise verdict: filter A scored against filter B."""
  header_a, steps_a = load_square(args.a)
  header_b, steps_b = load_square(args.b)

  if (
    header_a.body_frame != header_b.body_frame
    and args.body_frame_transform is not None
  ):
    header_a, steps_a = _rebody(
      header_a, steps_a, header_b.body_frame, args.body_frame_transform
    )

  res = pair_translation_nees(
    header_a,
    steps_a,
    header_b,
    steps_b,
    t_max_diff=args.t_max_diff,
    min_matched=args.min_matched,
    alpha=args.alpha,
  )
  v = nees_verdict(res.nees, dof=3, alpha=args.alpha, anees=res.anees)
  if args.json:
    out = pair_verdict_dict(res, v, PAIR_NOTE)
    print(json.dumps(out, indent=2, default=_json_default))
  else:
    print(render_pair_verdict(res, v, caveat=PAIR_NOTE))
  return 0


def _adjust_covariance(
  args: argparse.Namespace, pr: PreparedRun
) -> PreparedRun:
  """Apply ESS inflation and reference-covariance folding to the predictive steps.

  ref_cov is the GP predictive covariance on the right tangent of the reference
  pose. It is isotropic, so tangent order and the small est/ref rotation do not
  matter, but a left_perturbation belief lives on the other tangent and needs
  it mapped across by the adjoint.
  """
  aligned_est = pr.aligned_est
  ref_cov = pr.ref_cov if args.consume_ref_cov else None
  ess_c = None
  if args.ess_inflate is not None:
    c_ts, c_val = _load_ess_cfile(args.ess_inflate)
    step_ts = np.array([s.timestamp for s in aligned_est])
    # nearest c per step; the c-file may be sparse (piecewise-constant over a
    # range), so this is a nearest lookup, not a 1:1 match
    ess_c = c_val[nearest_indices(c_ts, step_ts)]
    n_extrap = int(
      np.count_nonzero((step_ts < c_ts.min()) | (step_ts > c_ts.max()))
    )
    if n_extrap:
      print(
        f"note: {n_extrap} step(s) fall outside the ESS c-file range "
        f"[{c_ts.min():.3f}, {c_ts.max():.3f}]; using the nearest edge factor",
        file=sys.stderr,
      )

  if args.consume_ref_cov and ref_cov is None:
    raise InputError(
      "--consume-ref-cov requires --sync=interpolate_ref which "
      "estimates the uncertainty of the reference"
    )

  if ess_c is None and ref_cov is None:
    return pr

  scored_est: list = []
  for k, s in enumerate(aligned_est):
    if not isinstance(s, GaussianStep):
      scored_est.append(s)
      continue
    cov = s.covariance
    if ess_c is not None:  # cov *= ess_c  (ESS inflation)
      cov = ess_c[k] * cov
    if ref_cov is not None:  # cov += ref_cov  (observer uncertainty)
      cov_ref = ref_cov[k]
      if pr.est_header.convention is TangentConvention.LEFT:
        Ad = adjoint(
          pose_matrix(pr.matched_ref_t[k], pr.matched_ref_q[k]),
          pr.est_header.order,
        )
        cov_ref = Ad @ cov_ref @ Ad.T
      cov = cov + cov_ref
    scored_est.append(replace(s, covariance=cov))
  return replace(pr, aligned_est=scored_est)


def _skip_unless_gaussian(header: SquareHeader, what: str) -> bool:
  """Gate a gaussian-only side report; print the skip note when it fails."""
  if header.representation is Representation.GAUSSIAN:
    return True
  print(
    f"\n{what}: skipped, because it needs a gaussian estimate; "
    f"got {header.representation.value}",
    file=sys.stderr,
  )
  return False


def _score(args: argparse.Namespace) -> int:
  # Rebinding pr means the --ess-inflate / --consume-ref-cov adjustments reach
  # every score in the run.
  pr = _adjust_covariance(args, _prepare(args))
  est_header = pr.est_header
  order, convention = est_header.order, est_header.convention

  ensemble_diag = None
  if est_header.representation is Representation.PARTICLES:
    ensemble_diag = ensemble_diagnostics(
      [s for s in pr.aligned_est if isinstance(s, EnsembleStep)]
    )

  cal = None
  if est_header.representation is not Representation.POSES_ONLY:
    cal = calibrate(
      pr.aligned_est,
      pr.matched_ref_t,
      pr.matched_ref_q,
      tangent_order=order,
      tangent_convention=convention,
      alpha=args.alpha,
    )

  scores = _pose_scores(
    pr, n_samples=args.n_samples, alpha=args.alpha, seed=args.seed
  )
  boot_rng = np.random.default_rng(args.seed + 2)
  rep = build_report(
    pr.match,
    pr.fit,
    est_header.gauge_freedom,
    sync_risks=pr.risks,
    ensemble=ensemble_diag,
    scores={k: summarize(v, rng=boot_rng) for k, v in scores.items()},
    calibration=cal,
    trajectory_length_m=pr.fit_length_m,
    sync_mode=args.sync,
    n_held_out=pr.n_held_out,
    n_unusable=pr.n_unusable,
    alignment_sigma_m=pr.align_sigma_m,
    alignment_sigma_ratio=pr.align_sigma_ratio,
  )
  if args.calibration and _skip_unless_gaussian(
    est_header, "calibration split"
  ):
    rep.calibration_split = _calibration_split_dict(
      pr, args.alpha, args.rpe_window
    )
  if args.calibration and len(pr.aligned_est) > 2:
    bv_windows = args.rpe_window or [0.1, 1.0, 10.0]
    rep.bias_variance = [
      r.to_dict()
      for r in bias_variance(
        pr.aligned_est, pr.matched_ref_t, windows_s=bv_windows
      )
    ]
  if args.rpe_window:
    rep.rpe = [
      asdict(r)
      for r in relative_translation_error(
        pr.aligned_est, pr.matched_ref_t, windows_s=args.rpe_window
      )
    ]
  if args.student_t and _skip_unless_gaussian(est_header, "student-t"):
    rep.student_t = _student_t_dict(
      pr, args.student_t, heavy_tailed=cal is not None and cal.heavy_tailed
    )
  rep.per_pose = _per_pose(pr, scores)
  rep.diagnoses = diagnose(rep)

  if args.json_out is not None:
    args.json_out.write_text(_report_json(rep) + "\n")
  print(_report_json(rep) if args.json else render_report(rep))
  return 0


def _anees_fields(res: AneesResult) -> dict:
  d = res.to_dict()
  d["nees_median"] = d.pop("median")
  return d


def _calibration_split_dict(
  pr: PreparedRun, alpha: float, windows: list[float] | None
) -> dict:
  r"""Build the calibration/sharpness split dict consumed by the report + diagnose.

  ``-log p`` is the sum of ``calibration``, half the NEES, and ``sharpness``,
  which depends only on the size of the covariance. The verdict comes from the
  mean NEES (ANEES). Returns
  ``{"absolute": {...}, "windowed": [...]}``; ``windowed`` is present only when
  ``--rpe-window`` is set.
  """
  order, convention = pr.est_header.order, pr.est_header.convention
  comps = translation_components(
    pr.aligned_est, pr.matched_ref_t, pr.matched_ref_q, order, convention
  )
  res = anees_consistency(np.array([c.nees for c in comps]), dof=3, alpha=alpha)
  split: dict = {
    "absolute": {
      "translation": {
        **_anees_fields(res),
        "calibration_median": float(np.median([c.calibration for c in comps])),
        "sharpness_median": float(np.median([c.sharpness for c in comps])),
      }
    }
  }
  if windows:
    split["windowed"] = [
      {
        "window_s": r.window_s,
        **_anees_fields(r.anees),
        "calibration_median": r.calibration_median,
        "sharpness_median": r.sharpness_median,
        "sigma_rel_m": r.sigma_rel_median_m,
      }
      for r in relative_calibration(
        pr.aligned_est,
        pr.matched_ref_t,
        windows_s=windows,
        tangent_order=order,
        tangent_convention=convention,
        alpha=alpha,
      )
    ]
  return split


def _student_t_dict(
  pr: PreparedRun, nus: list[float], *, heavy_tailed: bool
) -> dict:
  r"""Student-t belief-transform intervention: mean log score for each degrees of freedom.

  Re-scores the reference under a covariance-matched Student-t belief (heavier
  tails, same mean and covariance) and reports the mean negative log density
  for each value of nu, next to the Gaussian. A nu with a lower mean does not show that the
  errors are heavy-tailed: a covariance of the wrong size has the same effect.
  ``heavy_tailed`` is the scale-free test of :mod:`smfeval.scoring.tails`.
  """
  gauss, tcols = student_t_logscore_sweep(
    pr.aligned_est,
    pr.matched_ref_t,
    pr.matched_ref_q,
    nus,
    tangent_order=pr.est_header.order,
    tangent_convention=pr.est_header.convention,
  )
  g = float(np.mean(gauss))
  sweep = [{"nu": nu, "mean_neglogp": float(np.mean(tcols[nu]))} for nu in nus]
  best = min(sweep, key=lambda r: r["mean_neglogp"], default=None)
  return {
    "gaussian_mean_neglogp": g,
    "heavy_tailed": heavy_tailed,
    "sweep": sweep,
    "best_nu": best["nu"] if best and best["mean_neglogp"] < g else None,
  }


if __name__ == "__main__":
  sys.exit(main())
