from typing import TextIO

from smfeval.format import (
  FORMAT_VERSION,
  FormatError,
  GaugeFreedom,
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
  "GAUGE_FREEDOM",
  "TIMESTAMP_UNIT",
  "ALGORITHM",
)
_GAUSSIAN_REQUIRED = ("TANGENT_CONVENTION", "TANGENT_ORDER")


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
  emit("GAUGE_FREEDOM", h.gauge_freedom.value)
  emit("TIMESTAMP_UNIT", h.timestamp_unit.value)
  emit("ALGORITHM", h.algorithm)
  if h.representation is Representation.GAUSSIAN:
    if not (h.tangent_convention and h.tangent_order):
      raise ValueError(
        "gaussian header requires tangent_convention and tangent_order"
      )
    emit("TANGENT_CONVENTION", h.tangent_convention.value)
    emit("TANGENT_ORDER", h.tangent_order.value)
  elif h.weight_format is not None:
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
  gauge_freedom = parse_enum(
    GaugeFreedom, "GAUGE_FREEDOM", raw["GAUGE_FREEDOM"]
  )

  h = SquareHeader(
    format_version=fmt,
    representation=rep,
    pose_frame=raw["POSE_FRAME"],
    body_frame=raw["BODY_FRAME"],
    gauge_freedom=gauge_freedom,
    timestamp_unit=parse_enum(
      TimestampUnit, "TIMESTAMP_UNIT", raw["TIMESTAMP_UNIT"]
    ),
    algorithm=raw["ALGORITHM"],
  )

  if rep is Representation.GAUSSIAN:
    for k in _GAUSSIAN_REQUIRED:
      if k not in raw:
        raise FormatError(f"missing field for gaussian: {k}")
    h.tangent_convention = parse_enum(
      TangentConvention, "TANGENT_CONVENTION", raw["TANGENT_CONVENTION"]
    )
    h.tangent_order = parse_enum(
      TangentOrder, "TANGENT_ORDER", raw["TANGENT_ORDER"]
    )
  elif rep is Representation.PARTICLES and "WEIGHT_FORMAT" in raw:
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
