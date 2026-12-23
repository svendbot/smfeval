"""Extreme but legitimate inputs must not cost accuracy.

Map coordinates in the millions of metres, epoch timestamps, other length
units, half-turn rotations, and nearly singular covariances leave the exact
answer unchanged, so any difference here is rounding.
"""

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from smfeval.cli.main import main
from smfeval.format import Representation, TangentConvention
from smfeval.io import write_header, write_steps
from smfeval.scoring.summary import autocorrelation_time, summarize
from smfeval.se3 import adjoint, pose_matrix, se3_exp
from smfeval.se3.lie import se3_log
from smfeval.steps import DeterministicStep, GaussianStep
from smfeval.sync.interpolate import interpolate_ref_at
from tests._factories import ar1, square_header

LEFT, RIGHT = TangentConvention.LEFT, TangentConvention.RIGHT
_conventions = pytest.mark.parametrize("convention", [RIGHT, LEFT])

_N = 300
_COV = np.diag([0.1**2, 0.02**2, 0.05**2, 1e-8, 1e-8, 1e-8])
# UTM-like: easting and northing in the millions of metres
_FAR = np.array([5e6, -4e6, 5e3])


def _run(
  tmp_path,
  capsys,
  verb: str,
  *flags: str,
  convention=RIGHT,
  cov=_COV,
  shift: float | np.ndarray = 0.0,
  t0=0.0,
  unit=1.0,
) -> dict:
  """Score one honest run, moved by ``shift``/``t0`` and stated in ``unit``."""
  rng = np.random.default_rng(1)
  L = np.linalg.cholesky(cov)
  to_unit = np.diag([unit] * 3 + [1.0] * 3)
  est, ref = [], []
  for k in range(_N):
    p = np.array([30 + 0.05 * k, 8 * np.sin(k / 90), 3 * np.cos(k / 70)])
    # turns through several half revolutions
    q = Rotation.from_rotvec([0.2 * np.sin(k / 50), 0.1, k / 20]).as_quat()
    T_ref = pose_matrix(p, q) @ se3_exp(L @ rng.standard_normal(6))
    q_ref = Rotation.from_matrix(T_ref[:3, :3]).as_quat()
    p, p_ref = unit * p + shift, unit * T_ref[:3, 3] + shift
    c = to_unit @ cov @ to_unit
    if convention is LEFT:
      Ad = adjoint(pose_matrix(p, q))
      c = Ad @ c @ Ad.T
    est.append(GaussianStep(t0 + 0.1 * k, p, q, c))
    ref.append(DeterministicStep(t0 + 0.1 * k, p_ref, q_ref))
  files = [
    (
      tmp_path / "est.SQUARE",
      square_header(Representation.GAUSSIAN_SE3, tangent_convention=convention),
      est,
    ),
    (
      tmp_path / "ref.SQUARE",
      square_header(Representation.DETERMINISTIC),
      ref,
    ),
  ]
  for path, header, steps in files:
    with path.open("w") as f:
      write_header(f, header)
      write_steps(f, steps, header)
  argv = [verb, *(str(path) for path, _, _ in files), "--json", *flags]
  assert main(argv) == 0
  return json.loads(capsys.readouterr().out)


def _scores(*args, **kwargs) -> list[float]:
  rep = _run(*args, "score", "--rpe-window", "1", **kwargs)
  names = ("translation_crps", "energy_score", "interval_score")
  return [
    *(rep["scores"][n]["mean"] for n in names),
    rep["relative_crps"][0]["crps"]["mean"],
  ]


@_conventions
@pytest.mark.parametrize(
  "moved", [{"shift": _FAR}, {"t0": 1.7e9}], ids=["utm", "epoch"]
)
def test_scores_do_not_depend_on_the_origin(
  tmp_path, capsys, convention, moved
):
  want = _scores(tmp_path, capsys, convention=convention)
  got = _scores(tmp_path, capsys, convention=convention, **moved)
  assert got == pytest.approx(want, rel=1e-6)


@_conventions
@pytest.mark.parametrize("unit", [1e-3, 1e3])
def test_scores_scale_with_the_length_unit(tmp_path, capsys, convention, unit):
  want = _scores(tmp_path, capsys, convention=convention)
  got = _scores(tmp_path, capsys, convention=convention, unit=unit)
  # the interval score is a Monte Carlo estimate with quantized endpoints
  assert np.array(got) / unit == pytest.approx(want, rel=1e-4)


@pytest.mark.parametrize(
  "moved",
  [{"shift": _FAR}, {"t0": 1.7e9}, {"unit": 1e-3}, {"unit": 1e3}],
  ids=["utm", "epoch", "mm", "km"],
)
def test_nees_does_not_depend_on_origin_or_unit(tmp_path, capsys, moved):
  want = _run(tmp_path, capsys, "nees")["anees"]["anees"]
  got = _run(tmp_path, capsys, "nees", **moved)["anees"]["anees"]
  assert got == pytest.approx(want, rel=1e-6)


@pytest.mark.parametrize(
  "align",
  [
    "none",
    pytest.param(
      "se3",
      marks=pytest.mark.xfail(
        strict=True,
        raises=AssertionError,
        reason="alignment rotation error times the distance to the origin: "
        "an honest filter reads as ANEES ~40",
      ),
    ),
  ],
)
def test_left_nees_stays_honest_far_from_the_origin(tmp_path, capsys, align):
  v = _run(
    tmp_path, capsys, "nees", "--align", align, convention=LEFT, shift=_FAR
  )
  assert v["anees"]["anees"] == pytest.approx(3.0, abs=0.5)


@pytest.mark.parametrize("shift", [0.0, _FAR], ids=["near", "utm"])
@pytest.mark.parametrize("ratio", [1e-4, 1e-8, 1e-12])
def test_nees_of_a_nearly_singular_covariance(tmp_path, capsys, ratio, shift):
  """``ratio`` is the smallest over the largest translation eigenvalue."""
  Q = Rotation.from_rotvec([0.3, 0.5, 0.7]).as_matrix()
  cov = 1e-20 * np.eye(6)
  cov[:3, :3] = Q @ np.diag([0.01, 0.01 * ratio, 0.01 * ratio]) @ Q.T
  v = _run(tmp_path, capsys, "nees", "--align", "none", cov=cov, shift=shift)
  assert v["n_unusable"] == 0
  assert v["anees"]["anees"] == pytest.approx(3.0, abs=0.45)


@pytest.mark.parametrize(
  "angle",
  # both sides of the small-angle switch at 1e-2, and up to a half turn
  [0.0, 1e-12, 1e-8, 9.999e-3, 1.0001e-2, 1.0, np.pi - 1e-6, np.pi - 1e-9],
)
def test_log_inverts_exp_at_every_angle(angle):
  rng = np.random.default_rng(2)
  for _ in range(20):
    axis = rng.standard_normal(3)
    xi = np.r_[rng.standard_normal(3), angle * axis / np.linalg.norm(axis)]
    np.testing.assert_allclose(se3_log(se3_exp(xi)), xi, atol=1e-13)


def test_half_turn_log_is_one_of_the_two_answers():
  """At exactly pi the axis sign is free, but exp must give the pose back."""
  for axis in np.eye(3):
    T = se3_exp(np.r_[1.0, 2.0, 3.0, np.pi * axis])
    np.testing.assert_allclose(se3_exp(se3_log(T)), T, atol=1e-13)


@pytest.mark.parametrize(("offset", "scale"), [(1e6, 1.0), (0.0, 1e-6)])
def test_series_statistics_ignore_offset_and_scale(offset, scale):
  x = ar1(np.random.default_rng(3), 500, 0.8)
  y = offset + scale * x
  assert autocorrelation_time(y) == pytest.approx(
    autocorrelation_time(x), rel=1e-6
  )
  a, b = summarize(x), summarize(y)
  want = offset + scale * np.array([a.mean, a.ci_low, a.ci_high])
  got = np.array([b.mean, b.ci_low, b.ci_high])
  np.testing.assert_allclose(
    got - offset, want - offset, atol=1e-8 * scale + 1e-15 * offset
  )


def test_interpolation_error_shrinks_with_the_sample_spacing():
  def worst(dt: float) -> float:
    t = np.arange(0.0, 4.0, dt)
    q = np.linspace(1.0, 3.0, 57)

    def path(s):
      return np.column_stack([2 * s, np.sin(2 * s), np.cos(s)])

    def quat(s):
      return Rotation.from_rotvec(np.outer(s, [0, 0, 1])).as_quat()

    got, *_, keep = interpolate_ref_at(q, t, path(t), quat(t))
    assert keep.all()
    return float(np.linalg.norm(got - path(q), axis=1).max())

  coarse, medium, fine = worst(0.1), worst(0.05), worst(0.025)
  assert medium < coarse / 5
  assert fine < medium / 5
  assert fine < 1e-5
