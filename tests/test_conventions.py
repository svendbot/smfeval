"""One belief, written four ways, must give one answer.

A belief can be stated on either tangent and in either block order, and the
alignment may rescale it. The library checks compare each covariance map with
the numerical Jacobian of the map it linearizes. The CLI checks rewrite one
trajectory in every form and require the same scores.
"""

import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy.spatial.transform import Rotation

from smfeval.align import apply_body_transform, propagate_step
from smfeval.cli.main import main
from smfeval.format import (
  GaugeFreedom,
  Representation,
  TangentConvention,
  TangentOrder,
)
from smfeval.io import write_header, write_steps
from smfeval.scoring import gaussian_log_score_components
from smfeval.scoring.pairwise import pair_translation_nees
from smfeval.se3 import adjoint, pose_matrix, se3_exp
from smfeval.se3.lie import invert, se3_log
from smfeval.steps import DeterministicStep, GaussianStep
from tests._factories import draw_from_belief, square_header
from tests._strategies import pose, spd6

LEFT, RIGHT = TangentConvention.LEFT, TangentConvention.RIGHT
TRANS_ROT, ROT_TRANS = TangentOrder.TRANS_ROT, TangentOrder.ROT_TRANS
FORMS = list(product([RIGHT, LEFT], [TRANS_ROT, ROT_TRANS]))
_forms = pytest.mark.parametrize(("convention", "order"), FORMS)


def _perturb(T, xi, convention, order):
  E = se3_exp(xi, order)
  return E @ T if convention is LEFT else T @ E


def _local(T_mean, T, convention, order):
  """The perturbation taking T_mean to T."""
  if convention is LEFT:
    return se3_log(T @ invert(T_mean), order)
  return se3_log(invert(T_mean) @ T, order)


def _belief(p, cov) -> GaussianStep:
  translation, quat = p
  return GaussianStep(0.0, translation, quat, cov)


def _pushforward(f, cov, h=1e-5):
  """J cov J^T with J the central-difference Jacobian of f at zero."""
  J = np.column_stack([(f(h * e) - f(-h * e)) / (2 * h) for e in np.eye(6)])
  return J @ cov @ J.T


def _close(got, want):
  np.testing.assert_allclose(got, want, atol=1e-6 * np.abs(want).max())


@_forms
@given(p=pose(), cov=spd6())
def test_position_covariance_is_the_pushforward(convention, order, p, cov):
  T = pose_matrix(*p)
  got = _belief(p, cov).position_covariance(order, convention)
  _close(
    got, _pushforward(lambda x: _perturb(T, x, convention, order)[:3, 3], cov)
  )


@_forms
@given(p=pose(), cov=spd6(), align=pose(), scale=st.sampled_from([0.5, 1, 2.0]))
def test_aligned_covariance_is_the_pushforward(
  convention, order, p, cov, align, scale
):
  T, A = pose_matrix(*p), pose_matrix(*align)

  def apply(X):
    out = A @ X
    out[:3, 3] = scale * A[:3, :3] @ X[:3, 3] + A[:3, 3]
    return out

  out = propagate_step(_belief(p, cov), A, scale, convention, order)
  mean = apply(T)
  np.testing.assert_allclose(out.translation, mean[:3, 3], atol=1e-9)

  def f(x):
    return _local(
      mean, apply(_perturb(T, x, convention, order)), convention, order
    )

  _close(out.covariance, _pushforward(f, cov))


@_forms
@given(p=pose(), cov=spd6(), offset=pose())
def test_body_transformed_covariance_is_the_pushforward(
  convention, order, p, cov, offset
):
  T, B = pose_matrix(*p), pose_matrix(*offset)
  out = apply_body_transform(_belief(p, cov), B, convention, order)
  np.testing.assert_allclose(out.translation, (T @ B)[:3, 3], atol=1e-9)

  def f(x):
    moved = _perturb(T, x, convention, order) @ B
    return _local(T @ B, moved, convention, order)

  _close(out.covariance, _pushforward(f, cov))


def _reorder(cov):
  p = np.r_[3:6, 0:3]
  return cov[np.ix_(p, p)]


@pytest.mark.parametrize("convention", [RIGHT, LEFT])
@given(p=pose(), ref=pose(), cov=spd6())
def test_nees_does_not_depend_on_block_order(convention, p, ref, cov):
  ref_t, ref_q = ref
  a = gaussian_log_score_components(
    _belief(p, cov), ref_t, ref_q, TRANS_ROT, convention
  )
  b = gaussian_log_score_components(
    _belief(p, _reorder(cov)), ref_t, ref_q, ROT_TRANS, convention
  )
  assert a.translation.nees == pytest.approx(b.translation.nees, rel=1e-9)


# end to end -------------------------------------------------------------------

_COV = np.diag([0.1**2, 0.02**2, 0.05**2, 1e-5, 4e-5, 2e-5])
# Heading noise acts through the lever arm to the origin on the left tangent.
# Keep it below the position noise, or the alignment fit is what gets tested.
_COV_HONEST = np.diag([0.1**2, 0.02**2, 0.05**2, 1e-8, 4e-8, 2e-8])
# The reference lives in its own frame, so the fitted alignment is never trivial.
_REF_FRAME = se3_exp(np.array([10.0, -5.0, 2.0, 0.1, 0.2, 0.7]))
_N = 1200


def _track() -> list[tuple[np.ndarray, np.ndarray]]:
  """A turning, tilting run tens of metres from the origin."""
  k = np.arange(_N)
  p = np.column_stack([30 + 0.05 * k, 8 * np.sin(k / 90), 3 * np.cos(k / 70)])
  rot = np.column_stack([0.2 * np.sin(k / 50), 0.1 * np.cos(k / 40), k / 200])
  return list(zip(p, Rotation.from_rotvec(rot).as_quat(), strict=True))


def _write(path: Path, header, steps) -> str:
  with path.open("w") as f:
    write_header(f, header)
    write_steps(f, steps, header)
  return str(path)


def _case(
  tmp_path: Path,
  convention,
  order,
  *,
  gauge_freedom=GaugeFreedom.POSITION_ORIENTATION,
  scale=1.0,
  honest_in=None,
  unusable=slice(0, 0),
  n=_N,
) -> list[str]:
  """Belief on the right tangent rewritten in the given form.

  With ``honest_in`` the covariance is instead stated on that tangent, and the
  reference is drawn from it. The reference lives in a frame ``scale`` times
  as large as the estimate's.
  """
  rng = np.random.default_rng(8)
  est, ref = [], []
  for k, (p, q) in enumerate(_track()[:n]):
    cov = _COV if honest_in is None else _COV_HONEST
    ref_t, ref_q = draw_from_belief(p, q, cov, honest_in or RIGHT, rng)
    if honest_in is None and convention is LEFT:
      Ad = adjoint(pose_matrix(p, q))
      cov = Ad @ cov @ Ad.T
    if order is ROT_TRANS:
      cov = _reorder(cov)
    est.append(GaussianStep(0.1 * k, p, q, cov))
    drawn = DeterministicStep(0.1 * k, ref_t, ref_q)
    ref.append(propagate_step(drawn, _REF_FRAME, scale))
  for s in est[unusable]:
    s.covariance = np.zeros((6, 6))
  header = square_header(
    Representation.GAUSSIAN,
    tangent_convention=convention,
    tangent_order=order,
    gauge_freedom=gauge_freedom,
  )
  return [
    _write(tmp_path / "est.SQUARE", header, est),
    _write(
      tmp_path / "ref.SQUARE", square_header(Representation.POSES_ONLY), ref
    ),
  ]


def _json(capsys, *argv) -> dict:
  assert main([*argv, "--json"]) == 0
  return json.loads(capsys.readouterr().out)


@_forms
@pytest.mark.parametrize(
  ("gauge_freedom", "scale"),
  [
    (GaugeFreedom.POSITION_ORIENTATION, 1.0),
    (GaugeFreedom.POSITION_ORIENTATION_SCALE, 0.5),
    (GaugeFreedom.POSITION_ORIENTATION_SCALE, 2.0),
  ],
)
def test_nees_calls_an_honest_filter_honest(
  tmp_path, capsys, convention, order, gauge_freedom, scale
):
  files = _case(
    tmp_path,
    convention,
    order,
    gauge_freedom=gauge_freedom,
    scale=scale,
    honest_in=convention,
  )
  v = _json(capsys, "nees", *files)
  # sd of the ANEES at n=1200 is 0.07
  assert v["anees"]["anees"] == pytest.approx(3.0, abs=0.3)


@pytest.mark.parametrize(
  ("flags", "unusable"),
  [(["--n_to_align", "300"], slice(0, 0)), ([], slice(100, 400))],
  ids=["held_out", "unusable"],
)
def test_scored_poses_keep_their_own_reference(
  tmp_path, capsys, flags, unusable
):
  """Left residuals involve the reference rotation, so a shifted pairing shows."""
  files = _case(tmp_path, LEFT, TRANS_ROT, honest_in=LEFT, unusable=unusable)
  v = _json(capsys, "nees", *files, *flags)
  assert v["n"] == _N - 300
  assert v["anees"]["anees"] == pytest.approx(3.0, abs=0.4)


@pytest.mark.parametrize(
  "flags",
  [
    [],
    ["--sync", "interpolate_ref", "--t_offset", "0.05", "--consume-ref-cov"],
  ],
  ids=["nearest", "consume_ref_cov"],
)
def test_score_does_not_depend_on_how_the_belief_is_written(
  tmp_path, capsys, flags
):
  def scores(form) -> list[float]:
    files = _case(
      tmp_path,
      *form,
      gauge_freedom=GaugeFreedom.POSITION_ORIENTATION_SCALE,
      scale=0.5,
      n=300,
    )
    rep = _json(
      capsys, "score", *files, "--calibration", "--rpe-window", "1", *flags
    )
    names = (
      "translation_crps",
      "energy_score",
      "interval_score",
      "log_score_translation",
    )
    return [
      *(rep["scores"][n]["mean"] for n in names),
      rep["calibration_split"]["windowed"][0]["anees"],
      rep["rpe"][0]["rmse_m"],
      rep["calibration"]["coverage"],
    ]

  want = scores(FORMS[0])
  for form in FORMS[1:]:
    # The reference covariance is mapped at the reference pose, the belief at
    # the estimate, so with --consume-ref-cov they agree to first order only.
    assert scores(form) == pytest.approx(want, rel=5e-3 if flags else 1e-6)


def test_pair_reads_each_files_own_block_order():
  rng = np.random.default_rng(9)

  def run(reorder: bool):
    out = []
    for k, (p, q) in enumerate(_track()[:200]):
      t, r = draw_from_belief(p, q, _COV, RIGHT, rng)
      out.append(
        GaussianStep(0.1 * k, t, r, _reorder(_COV) if reorder else _COV)
      )
    return out

  h = square_header(Representation.GAUSSIAN)
  h_rt = square_header(Representation.GAUSSIAN, tangent_order=ROT_TRANS)
  res = pair_translation_nees(h, run(False), h_rt, run(True))
  assert res.anees.anees == pytest.approx(3.0, abs=0.6)
  assert res.k_axis == pytest.approx((1.0, 1.0, 1.0), abs=0.5)


def test_pair_does_not_depend_on_the_convention():
  """Two runs far from the origin, each stated on the left and on the right."""
  rng = np.random.default_rng(10)
  runs = {RIGHT: ([], []), LEFT: ([], [])}
  for k, (p, q) in enumerate(_track()[:200]):
    for side in range(2):
      t, r = draw_from_belief(p + 1e5, q, _COV, RIGHT, rng)
      Ad = adjoint(pose_matrix(t, r))
      runs[RIGHT][side].append(GaussianStep(0.1 * k, t, r, _COV))
      runs[LEFT][side].append(GaussianStep(0.1 * k, t, r, Ad @ _COV @ Ad.T))

  def score(convention):
    h = square_header(Representation.GAUSSIAN, tangent_convention=convention)
    a, b = runs[convention]
    return pair_translation_nees(h, a, h, b)

  right, left = score(RIGHT), score(LEFT)
  assert left.nees == pytest.approx(right.nees, rel=1e-4)
  assert left.k_axis == pytest.approx(right.k_axis, rel=1e-4)
