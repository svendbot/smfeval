from typing import TextIO

from smfeval.format import (
  FORMAT_VERSION,
  FormatError,
  Gauge,
  Representation,
  SquareHeader,
  TangentConvention,
  TangentOrder,
  TimestampUnit,
  WeightFormat,
)

_COMMON_REQUIRED = (
  "FORMAT",
  "REPRESENTATION",
  "POSE_FRAME",
  "BODY_FRAME",
  "GAUGE",
  "TIMESTAMP_UNIT",
  "ALGORITHM",
  "ALGORITHM_VERSION",
)
_GAUSSIAN_REQUIRED = ("TANGENT_CONVENTION", "TANGENT_ORDER")
_ENSEMBLE_REQUIRED = ("WEIGHTED", "WEIGHT_FORMAT")


def parse_header(f: TextIO) -> SquareHeader:
  raw: dict[str, str] = {}
  while True:
    pos = f.tell()
    line = f.readline()
    if not line:
      break
    s = line.strip()
    if not s:
      continue
    if s.startswith("#%"):
      key, _, val = s[2:].strip().partition(" ")
      if not key:
        raise FormatError(f"empty key in header line: {line!r}")
      up = key.upper()
      if up in raw:
        raise FormatError(f"duplicate header field: {up}")
      raw[up] = val.strip()
      continue
    if s.startswith("#"):
      continue
    f.seek(pos)
    break
  return _build(raw)


def write_header(f: TextIO, h: SquareHeader) -> None:
  def emit(key: str, val: str) -> None:
    f.write(f"#%{key} {val}\n")

  emit("FORMAT", h.format_version)
  emit("REPRESENTATION", h.representation.value)
  emit("POSE_FRAME", h.pose_frame)
  emit("BODY_FRAME", h.body_frame)
  emit("GAUGE", h.gauge.value)
  emit("TIMESTAMP_UNIT", h.timestamp_unit.value)
  emit("ALGORITHM", h.algorithm)
  emit("ALGORITHM_VERSION", h.algorithm_version)
  if h.representation is Representation.GAUSSIAN_SE3:
    if not (h.tangent_convention and h.tangent_order):
      raise ValueError(
        "gaussian_se3 header requires tangent_convention and tangent_order"
      )
    emit("TANGENT_CONVENTION", h.tangent_convention.value)
    emit("TANGENT_ORDER", h.tangent_order.value)
  elif h.representation is Representation.ENSEMBLE_SE3:
    if h.weighted is None or not h.weight_format:
      raise ValueError(
        "ensemble_se3 header requires weighted and weight_format"
      )
    emit("WEIGHTED", "true" if h.weighted else "false")
    emit("WEIGHT_FORMAT", h.weight_format.value)


def _build(raw: dict[str, str]) -> SquareHeader:
  for k in _COMMON_REQUIRED:
    if k not in raw:
      raise FormatError(f"missing required header field: {k}")
  fmt = raw["FORMAT"]
  if fmt != FORMAT_VERSION:
    raise FormatError(
      f"unsupported FORMAT: {fmt!r} (this version reads {FORMAT_VERSION}); "
      "export the file again"
    )

  rep = parse_enum(Representation, "REPRESENTATION", raw["REPRESENTATION"])
  gauge = parse_enum(Gauge, "GAUGE", raw["GAUGE"])

  h = SquareHeader(
    format_version=fmt,
    representation=rep,
    pose_frame=raw["POSE_FRAME"],
    body_frame=raw["BODY_FRAME"],
    gauge=gauge,
    timestamp_unit=parse_enum(
      TimestampUnit, "TIMESTAMP_UNIT", raw["TIMESTAMP_UNIT"]
    ),
    algorithm=raw["ALGORITHM"],
    algorithm_version=raw["ALGORITHM_VERSION"],
  )

  if rep is Representation.GAUSSIAN_SE3:
    for k in _GAUSSIAN_REQUIRED:
      if k not in raw:
        raise FormatError(f"missing field for gaussian_se3: {k}")
    h.tangent_convention = parse_enum(
      TangentConvention, "TANGENT_CONVENTION", raw["TANGENT_CONVENTION"]
    )
    h.tangent_order = parse_enum(
      TangentOrder, "TANGENT_ORDER", raw["TANGENT_ORDER"]
    )
  elif rep is Representation.ENSEMBLE_SE3:
    for k in _ENSEMBLE_REQUIRED:
      if k not in raw:
        raise FormatError(f"missing field for ensemble_se3: {k}")
    h.weighted = _bool("WEIGHTED", raw["WEIGHTED"])
    h.weight_format = parse_enum(
      WeightFormat, "WEIGHT_FORMAT", raw["WEIGHT_FORMAT"]
    )

  return h


def parse_enum(cls, key: str, value: str):
  try:
    return cls(value)
  except ValueError as e:
    allowed = ", ".join(m.value for m in cls)
    raise FormatError(f"invalid {key}: {value!r} (allowed: {allowed})") from e


def _bool(key: str, value: str) -> bool:
  if value == "true":
    return True
  if value == "false":
    return False
  raise FormatError(f"{key} must be 'true' or 'false', got {value!r}")
