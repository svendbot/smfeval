import io

import pytest

from smfeval import (
  FORMAT_VERSION,
  FormatError,
  GaugeFreedom,
  Representation,
  SquareHeader,
  TangentConvention,
  TangentOrder,
  WeightFormat,
)
from smfeval.io import parse_header, write_header

COMMON = f"""\
#%FORMAT {FORMAT_VERSION}
#%REPRESENTATION {{rep}}
#%POSE_FRAME world
#%BODY_FRAME imu
#%GAUGE_FREEDOM {{gauge_freedom}}
#%TIMESTAMP_UNIT seconds
#%ALGORITHM testbot
"""

GAUSSIAN_TAIL = """\
#%TANGENT_CONVENTION right_perturbation
#%TANGENT_ORDER translation_rotation
"""

ENSEMBLE_TAIL = """\
#%WEIGHT_FORMAT log
"""


def _parse(text: str) -> SquareHeader:
  return parse_header(io.StringIO(text))


def test_parse_gaussian():
  h = _parse(
    COMMON.format(rep="gaussian", gauge_freedom="position_yaw") + GAUSSIAN_TAIL
  )
  assert h.format_version == FORMAT_VERSION
  assert h.body_frame == "imu"
  assert h.representation is Representation.GAUSSIAN
  assert h.gauge_freedom is GaugeFreedom.POSITION_YAW
  assert h.tangent_convention is TangentConvention.RIGHT
  assert h.tangent_order is TangentOrder.TRANS_ROT


def test_parse_ensemble():
  h = _parse(
    COMMON.format(rep="particles", gauge_freedom="position_orientation_scale")
    + ENSEMBLE_TAIL
  )
  assert h.representation is Representation.PARTICLES
  assert h.weight_format is WeightFormat.LOG


def test_parse_deterministic_minimal():
  h = _parse(COMMON.format(rep="poses_only", gauge_freedom="none"))
  assert h.representation is Representation.POSES_ONLY
  assert h.gauge_freedom is GaugeFreedom.NONE


def test_invalid_gauge_freedom_rejected():
  with pytest.raises(FormatError, match="invalid GAUGE_FREEDOM"):
    _parse(COMMON.format(rep="poses_only", gauge_freedom="bogus"))


@pytest.mark.parametrize(
  ("old", "new", "match"),
  [
    (FORMAT_VERSION, "SQUARE/99", "unsupported FORMAT"),
    ("UNIT seconds", "UNIT minutes", "invalid TIMESTAMP_UNIT"),
  ],
)
def test_unreadable_version_or_unit_rejected(old, new, match):
  text = COMMON.format(rep="poses_only", gauge_freedom="none")
  with pytest.raises(FormatError, match=match):
    _parse(text.replace(old, new))


def test_missing_common_field():
  text = COMMON.format(rep="poses_only", gauge_freedom="none")
  text = text.replace("#%GAUGE_FREEDOM none\n", "")
  with pytest.raises(
    FormatError, match="missing required header field: GAUGE_FREEDOM"
  ):
    _parse(text)


def test_missing_gaussian_field():
  text = (
    COMMON.format(rep="gaussian", gauge_freedom="position_orientation")
    + GAUSSIAN_TAIL
  )
  text = text.replace("#%TANGENT_ORDER translation_rotation\n", "")
  with pytest.raises(
    FormatError, match="missing field for gaussian: TANGENT_ORDER"
  ):
    _parse(text)


def test_duplicate_field_rejected():
  text = (
    COMMON.format(rep="poses_only", gauge_freedom="none")
    + "#%GAUGE_FREEDOM position_orientation\n"
  )
  with pytest.raises(FormatError, match="duplicate header field"):
    _parse(text)


def test_stops_at_first_data_line():
  text = (
    COMMON.format(rep="poses_only", gauge_freedom="none")
    + "1.234567 0 0 0 0 0 0 1\n"
  )
  f = io.StringIO(text)
  parse_header(f)
  assert f.readline().startswith("1.234567")


def test_blank_and_plain_comment_lines_skipped():
  text = (
    "# regular comment\n"
    "\n"
    + COMMON.format(rep="poses_only", gauge_freedom="none")
    + "\n"
    + "1.0 0 0 0 0 0 0 1\n"
  )
  f = io.StringIO(text)
  h = parse_header(f)
  assert h.representation is Representation.POSES_ONLY
  assert f.readline().startswith("1.0")


@pytest.mark.parametrize(
  "rep,tail,gauge_freedom",
  [
    (Representation.GAUSSIAN, GAUSSIAN_TAIL, "position_yaw"),
    (Representation.PARTICLES, ENSEMBLE_TAIL, "position_orientation_scale"),
    (Representation.POSES_ONLY, "", "none"),
  ],
)
def test_round_trip(rep, tail, gauge_freedom):
  src = COMMON.format(rep=rep.value, gauge_freedom=gauge_freedom) + tail
  h = _parse(src)
  out = io.StringIO()
  write_header(out, h)
  h2 = _parse(out.getvalue())
  assert h == h2
