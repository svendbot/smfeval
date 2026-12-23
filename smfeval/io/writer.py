from collections.abc import Iterable
from decimal import Decimal
from typing import TextIO

from smfeval.format import Representation, SquareHeader
from smfeval.io.triangular import pack_lower_triangular
from smfeval.steps import DeterministicStep, EnsembleStep, GaussianStep, Step

_VAL_FMT = "{:.17g}"


def _timestamp(seconds: float, header: SquareHeader) -> str:
  """In the header's unit, to the nanosecond."""
  digits = header.timestamp_unit.digits
  return f"{Decimal(f'{seconds:.9f}').scaleb(digits):.{9 - digits}f}"


def write_step(f: TextIO, step: Step, header: SquareHeader) -> None:
  if isinstance(step, GaussianStep):
    if header.representation is not Representation.GAUSSIAN:
      raise ValueError("GaussianStep requires gaussian header")
    _write_gaussian(f, step, header)
  elif isinstance(step, EnsembleStep):
    if header.representation is not Representation.PARTICLES:
      raise ValueError("EnsembleStep requires particles header")
    _write_ensemble(f, step, header)
  elif isinstance(step, DeterministicStep):
    if header.representation is not Representation.POSES_ONLY:
      raise ValueError("DeterministicStep requires poses_only header")
    _write_deterministic(f, step, header)
  else:
    raise ValueError(f"unknown step type: {type(step).__name__}")


def write_steps(f: TextIO, steps: Iterable[Step], header: SquareHeader) -> None:
  for step in steps:
    write_step(f, step, header)


def _write_gaussian(
  f: TextIO, step: GaussianStep, header: SquareHeader
) -> None:
  parts = [_timestamp(step.timestamp, header)]
  parts += [_VAL_FMT.format(x) for x in step.translation]
  parts += [_VAL_FMT.format(x) for x in step.quat_xyzw]
  parts += [_VAL_FMT.format(x) for x in pack_lower_triangular(step.covariance)]
  f.write(" ".join(parts) + "\n")


def _write_ensemble(
  f: TextIO, step: EnsembleStep, header: SquareHeader
) -> None:
  weighted = header.weight_format is not None
  if weighted and step.weights is None:
    raise ValueError(
      "the header has a weight_format but the step has no weights"
    )
  if not weighted and step.weights is not None:
    raise ValueError("the step has weights but the header has no weight_format")
  n = step.particles.shape[0]
  if weighted and step.weights is not None and step.weights.shape[0] != n:
    raise ValueError("weights length mismatch with particles")
  ts = _timestamp(step.timestamp, header)
  for pid in range(n):
    parts = [ts, str(pid)]
    if weighted:
      if step.weights is None:
        raise ValueError("weighted ensemble step has no weights")
      parts.append(_VAL_FMT.format(step.weights[pid]))
    parts += [_VAL_FMT.format(x) for x in step.particles[pid]]
    f.write(" ".join(parts) + "\n")


def _write_deterministic(
  f: TextIO, step: DeterministicStep, header: SquareHeader
) -> None:
  parts = [_timestamp(step.timestamp, header)]
  parts += [_VAL_FMT.format(x) for x in step.translation]
  parts += [_VAL_FMT.format(x) for x in step.quat_xyzw]
  f.write(" ".join(parts) + "\n")
