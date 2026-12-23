"""The exporters must publish the convention their headers declare.

All four filters keep position error additive in the world frame, while
right_perturbation puts it in the body frame.
"""

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from smfeval.format import FORMAT_VERSION
from smfeval.se3.lie import position_covariance

EXPORTERS = Path(__file__).resolve().parent.parent / "exporters"


@pytest.mark.parametrize(
  "path",
  sorted(EXPORTERS.glob("*/bag_to_square.py")),
  ids=lambda p: p.parent.name,
)
def test_native_covariance_round_trips_to_world_frame(path, monkeypatch):
  monkeypatch.setitem(sys.modules, "rosbag", types.ModuleType("rosbag"))
  spec = importlib.util.spec_from_file_location("exporter", path)
  assert spec is not None and spec.loader is not None
  exporter = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(exporter)

  rng = np.random.default_rng(0)
  a = rng.normal(size=(6, 6))
  native = a @ a.T
  q = rng.normal(size=4)
  q /= np.linalg.norm(q)
  square = exporter.native_to_right_perturbation(q, native.ravel())

  np.testing.assert_allclose(
    position_covariance(np.zeros(3), q, square), native[:3, :3]
  )
  np.testing.assert_allclose(square[3:, 3:], native[3:, 3:])


def test_exporters_write_the_version_the_reader_accepts():
  paths = sorted(EXPORTERS.glob("*/bag_to_square.py"))
  assert paths
  for path in paths:
    assert f"#%FORMAT {FORMAT_VERSION}\\n" in path.read_text(), path.parent.name
