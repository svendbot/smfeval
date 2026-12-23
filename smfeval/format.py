from dataclasses import dataclass
from enum import Enum

FORMAT_VERSION = "SQUARE/0.4"


class FormatError(ValueError):
  pass


class InputError(ValueError):
  """The inputs parsed, but cannot be scored as asked."""


class Representation(str, Enum):
  GAUSSIAN_SE3 = "gaussian_se3"
  ENSEMBLE_SE3 = "ensemble_se3"
  DETERMINISTIC = "deterministic"


class Gauge(str, Enum):
  FIXED = "fixed"
  SE3 = "se3"
  GRAVITY_YAW = "gravity_yaw"
  SIM3 = "sim3"


class TangentConvention(str, Enum):
  RIGHT = "right_perturbation"
  LEFT = "left_perturbation"


class TangentOrder(str, Enum):
  TRANS_ROT = "translation_rotation"
  ROT_TRANS = "rotation_translation"


class WeightFormat(str, Enum):
  LINEAR = "linear"
  LOG = "log"


class TimestampUnit(str, Enum):
  """Unit of the timestamps in a file. Loaded steps are always in seconds."""

  SECONDS = "seconds"
  MILLISECONDS = "milliseconds"
  MICROSECONDS = "microseconds"
  NANOSECONDS = "nanoseconds"

  @property
  def digits(self) -> int:
    """Decimal digits between this unit and seconds."""
    return 3 * list(TimestampUnit).index(self)


@dataclass
class SquareHeader:
  format_version: str
  representation: Representation
  pose_frame: str
  body_frame: str
  gauge: Gauge
  timestamp_unit: TimestampUnit
  algorithm: str
  algorithm_version: str

  tangent_convention: TangentConvention | None = None
  tangent_order: TangentOrder | None = None

  weighted: bool | None = None
  weight_format: WeightFormat | None = None

  @property
  def order(self) -> TangentOrder:
    """Declared tangent order, or the default where none applies."""
    return self.tangent_order or TangentOrder.TRANS_ROT

  @property
  def convention(self) -> TangentConvention:
    """Declared perturbation convention, or the default where none applies."""
    return self.tangent_convention or TangentConvention.RIGHT


@dataclass
class TumHeader:
  pose_frame: str
  body_frame: str

  def to_square(self) -> SquareHeader:
    return SquareHeader(
      format_version=FORMAT_VERSION,
      representation=Representation.DETERMINISTIC,
      pose_frame=self.pose_frame,
      body_frame=self.body_frame,
      gauge=Gauge.FIXED,
      timestamp_unit=TimestampUnit.SECONDS,
      algorithm="tum",
      algorithm_version="0",
    )
