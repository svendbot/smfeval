"""Damaged files must end in an error message, never a traceback."""

import contextlib
import io
from pathlib import Path

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from smfeval.cli.main import main
from smfeval.format import Representation, WeightFormat
from smfeval.io import write_header, write_steps
from smfeval.steps import EnsembleStep
from tests._factories import Q_ID, det_step, gauss_step, square_header

_TOKENS = [
  "",
  "nan",
  "inf",
  "-1",
  "0",
  "1e400",
  "x",
  "#%",
  "\x00",
  "é",
  "9" * 30,
]


def _text(representation: Representation, make) -> str:
  overrides: dict = {}
  if representation is Representation.ENSEMBLE_SE3:
    overrides = {
      "weighted": True,
      "weight_format": WeightFormat.LINEAR,
      "weights_normalized": False,
    }
  header = square_header(representation, **overrides)
  buf = io.StringIO()
  write_header(buf, header)
  write_steps(buf, [make(k) for k in range(12)], header)
  return buf.getvalue()


def _position(k: int) -> np.ndarray:
  return np.array([float(k), np.sin(k), 0.1 * k])


def _ensemble(k: int) -> EnsembleStep:
  offsets = np.random.default_rng(k).normal(scale=0.1, size=(5, 3))
  particles = np.hstack([_position(k) + offsets, np.tile(Q_ID, (5, 1))])
  return EnsembleStep(float(k), particles, np.ones(5))


_VALID = [
  _text(
    Representation.GAUSSIAN_SE3, lambda k: gauss_step(float(k), _position(k))
  ),
  _text(
    Representation.DETERMINISTIC, lambda k: det_step(float(k), _position(k))
  ),
  _text(Representation.ENSEMBLE_SE3, _ensemble),
]


@st.composite
def _damaged(draw) -> str:
  """A valid file with a few lines cut, duplicated, or with a token replaced."""
  lines = draw(st.sampled_from(_VALID)).splitlines()
  for _ in range(draw(st.integers(1, 4))):
    if not lines:
      break
    i = draw(st.integers(0, len(lines) - 1))
    match draw(st.sampled_from(["cut", "dup", "token", "token"])):
      case "cut":
        del lines[i]
      case "dup":
        lines.insert(i, lines[i])
      case _:
        toks = lines[i].split(" ")
        toks[draw(st.integers(0, len(toks) - 1))] = draw(
          st.sampled_from(_TOKENS)
        )
        lines[i] = " ".join(toks)
  return "\n".join(lines) + "\n"


@given(text=st.one_of(_damaged(), st.text(max_size=200)))
def test_damaged_input_never_raises(tmp_path_factory, text):
  d: Path = tmp_path_factory.mktemp("fuzz")
  bad, good = d / "bad.SQUARE", d / "good.SQUARE"
  bad.write_text(text, encoding="utf-8")
  good.write_text(_VALID[0], encoding="utf-8")
  for argv in (
    ["validate", bad, "--strict"],
    ["nees", bad, good],
    ["score", bad, good, "--calibration", "--n_samples", "4"],
    ["score", good, bad, "--sync", "interpolate_ref", "--n_samples", "4"],
    ["pair", bad, good],
  ):
    err = io.StringIO()
    with contextlib.redirect_stdout(io.StringIO()):
      with contextlib.redirect_stderr(err):
        rc = main([str(a) for a in argv])
    assert rc in (0, 1, 2)
    if rc == 2:
      assert err.getvalue().strip()
