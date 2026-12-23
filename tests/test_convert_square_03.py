"""The 0.3 converter tells mislabelled exporter files from correct ones."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from smfeval.format import FORMAT_VERSION, SquareHeader
from smfeval.io import load_square, write_header, write_steps
from smfeval.steps import GaussianStep

REPO = Path(__file__).resolve().parent.parent
REGRESSION = REPO / "tests" / "fixtures" / "regression"
FILTERS = ["fast_lio2", "faster_lio", "point_lio", "i2ekf_lo"]

_spec = importlib.util.spec_from_file_location(
  "convert_square_03", REPO / "scripts" / "convert_square_03.py"
)
assert _spec is not None and _spec.loader is not None
convert = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(convert)


def _load(name: str) -> tuple[SquareHeader, list[GaussianStep]]:
  header, steps = load_square(REGRESSION / f"real_{name}" / "est.smfeval")
  return header, [s for s in steps if isinstance(s, GaussianStep)]


def _to_world(steps: list[GaussianStep]) -> None:
  """Undo the rotation: what the exporters wrote before the fix."""
  for s in steps:
    J = np.eye(6)
    J[:3, :3] = Rotation.from_quat(s.quat_xyzw).as_matrix()
    s.covariance = J @ s.covariance @ J.T


def _write_03(path: Path, header: SquareHeader, steps: list) -> Path:
  with path.open("w") as f:
    write_header(f, header)
    write_steps(f, steps, header)
  text = path.read_text().replace(FORMAT_VERSION, "SQUARE/0.3")
  text = text.replace(
    "REPRESENTATION gaussian\n", "REPRESENTATION gaussian_se3\n"
  )
  text = text.replace("GAUGE_FREEDOM position_orientation\n", "GAUGE se3\n")
  name = f"#%ALGORITHM {header.algorithm}"
  text = text.replace(name, f"{name}_belief\n#%ALGORITHM_VERSION 0")
  order = "#%TANGENT_ORDER translation_rotation\n"
  path.write_text(text.replace(order, order + "#%ROTATION_PARAM axis_angle\n"))
  return path


@pytest.mark.parametrize("mislabelled", [True, False])
@pytest.mark.parametrize("name", FILTERS)
def test_real_files_come_out_correct(tmp_path, capsys, name, mislabelled):
  header, steps = _load(name)
  expected = np.array([s.covariance for s in steps])
  if mislabelled:
    _to_world(steps)
  old = _write_03(tmp_path / "old.SQUARE", header, steps)
  new = tmp_path / "new.SQUARE"
  assert convert.main([str(old), str(new)]) == 0
  assert ("mislabelled" in capsys.readouterr().out) == mislabelled
  new_header, new_steps = load_square(new)
  assert new_header == header
  actual = np.array([s.covariance for s in new_steps])  # type: ignore[union-attr]
  np.testing.assert_allclose(actual, expected, atol=1e-9 * expected.max())


def _still(steps: list[GaussianStep]) -> None:
  for s in steps:
    s.quat_xyzw = np.array([0.0, 0.0, 0.0, 1.0])


def _round(steps: list[GaussianStep]) -> None:
  for s in steps:
    s.covariance = np.eye(6)


@pytest.mark.parametrize(
  "change", [_still, _round, lambda steps: steps.__delitem__(slice(100, None))]
)
def test_undecided_files_are_not_written(tmp_path, change):
  """No turning, the same uncertainty in every direction, or too few poses."""
  header, steps = _load("fast_lio2")
  change(steps)
  old = _write_03(tmp_path / "old.SQUARE", header, steps)
  new = tmp_path / "new.SQUARE"
  assert convert.main([str(old), str(new)]) == 1
  assert not new.exists()


def test_other_files_are_refused(tmp_path, capsys):
  header, steps = _load("fast_lio2")
  new = tmp_path / "new.SQUARE"
  current = REGRESSION / "real_fast_lio2" / "est.smfeval"
  assert convert.main([str(current), str(new)]) == 2
  assert "is not SQUARE/0.3" in capsys.readouterr().err
  header.algorithm = "someone_elses_filter"
  old = _write_03(tmp_path / "old.SQUARE", header, steps)
  assert convert.main([str(old), str(new)]) == 2
  assert "not from an smfeval exporter" in capsys.readouterr().err
  assert not new.exists()
  new.write_text("keep me")
  assert convert.main([str(old), str(new)]) == 2
  assert new.read_text() == "keep me"
