import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from smfeval.cli.main import main
from smfeval.format import (
  GaugeFreedom,
  Representation,
  SquareHeader,
  WeightFormat,
)
from smfeval.io import load_square, write_header, write_steps
from smfeval.se3 import pose_matrix, rot_to_quat_xyzw, se3_exp
from smfeval.steps import DeterministicStep, EnsembleStep, GaussianStep
from tests._factories import det_step as _det_step
from tests._factories import gauss_step, square_header


def _gauss_header(
  gauge_freedom: GaugeFreedom = GaugeFreedom.POSITION_ORIENTATION,
  body_frame: str = "imu",
) -> SquareHeader:
  return square_header(
    Representation.GAUSSIAN, gauge_freedom=gauge_freedom, body_frame=body_frame
  )


def _det_header(body_frame: str = "imu") -> SquareHeader:
  return square_header(
    Representation.POSES_ONLY,
    body_frame=body_frame,
    gauge_freedom=GaugeFreedom.NONE,
    algorithm="ref",
  )


def _write(path: Path, header: SquareHeader, steps: list) -> None:
  with path.open("w") as f:
    write_header(f, header)
    write_steps(f, steps, header)


def _gauss_step(t: float, pos: np.ndarray) -> GaussianStep:
  return gauss_step(t, pos, np.array([0.01, 0.01, 0.01, 0.001, 0.001, 0.001]))


def test_validate_ok(tmp_path: Path, capsys: pytest.CaptureFixture):
  p = tmp_path / "f.SQUARE"
  _write(
    p, _det_header(), [_det_step(0.0, np.zeros(3)), _det_step(1.0, np.ones(3))]
  )
  rc = main(["validate", str(p)])
  out = capsys.readouterr().out
  assert rc == 0
  assert "poses_only" in out
  assert "2 timesteps" in out


def test_validate_bad_file(tmp_path: Path):
  p = tmp_path / "broken.SQUARE"
  p.write_text("#%FORMAT SQUARE/0.4\n")  # missing required fields
  rc = main(["validate", str(p)])
  assert rc == 2


def test_score_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture):
  rng = np.random.default_rng(0)
  n = 30
  ts = np.linspace(0.0, 3.0, n)
  ref_pos = np.column_stack([ts * 0.5, np.zeros(n), np.zeros(n)])
  est_pos = ref_pos + rng.normal(scale=0.02, size=ref_pos.shape)

  est_path = tmp_path / "est.SQUARE"
  ref_path = tmp_path / "ref.SQUARE"
  _write(
    est_path,
    _gauss_header(),
    [_gauss_step(t, p) for t, p in zip(ts, est_pos, strict=False)],
  )
  _write(
    ref_path,
    _det_header(),
    [_det_step(t, p) for t, p in zip(ts, ref_pos, strict=False)],
  )

  rc = main(["score", str(est_path), str(ref_path), "--n_samples", "32"])
  out = capsys.readouterr().out
  assert rc == 0
  assert "smfeval scoring report" in out
  assert "Synchronization" in out
  assert "Alignment" in out
  assert "Scores" in out
  assert "Translation CRPS" in out
  assert "Calibration" in out


def _write_calibration_case(tmp_path: Path, scale: float) -> tuple[Path, Path]:
  """Gaussian est (covariance from _gauss_step) with truth offset by `scale`*sigma."""
  rng = np.random.default_rng(1)
  n = 200
  ts = np.linspace(0.0, 20.0, n)
  ref_pos = np.column_stack([ts * 0.5, np.zeros(n), np.zeros(n)])
  # sigma_t = 0.1 m (cov diag 0.01); inject N(0, (scale*sigma)^2) translation error.
  est_pos = ref_pos + rng.normal(scale=scale * 0.1, size=ref_pos.shape)
  est_path = tmp_path / "est.SQUARE"
  ref_path = tmp_path / "ref.SQUARE"
  _write(
    est_path,
    _gauss_header(),
    [_gauss_step(t, p) for t, p in zip(ts, est_pos, strict=False)],
  )
  _write(
    ref_path,
    _det_header(),
    [_det_step(t, p) for t, p in zip(ts, ref_pos, strict=False)],
  )
  return est_path, ref_path


def test_calibration_flag_consistent(
  tmp_path: Path, capsys: pytest.CaptureFixture
):
  # error matched to covariance (scale 1) -> ANEES close to dof. Use a 99% interval
  # (--alpha 0.01): for calibrated data E[ANEES]=dof sits at the interval
  # centre, so a tight (90%) interval rejects ~10% of draws by construction.
  est_path, ref_path = _write_calibration_case(tmp_path, scale=1.0)
  rc = main(
    [
      "score",
      str(est_path),
      str(ref_path),
      "--align",
      "none",
      "--alpha",
      "0.01",
      "--calibration",
    ]
  )
  out = capsys.readouterr().out
  assert rc == 0
  assert "Mean NEES (ANEES)" in out
  assert "CALIBRATION_SPLIT slice=translation" in out
  # find the machine-readable translation line and check the verdict.
  line = next(
    ln for ln in out.splitlines() if "CALIBRATION_SPLIT slice=translation" in ln
  )
  assert "verdict=consistent" in line


def test_calibration_flag_optimistic_when_overconfident(
  tmp_path: Path, capsys: pytest.CaptureFixture
):
  # error 3x what covariance claims -> over-confident -> optimistic verdict.
  est_path, ref_path = _write_calibration_case(tmp_path, scale=3.0)
  rc = main(
    ["score", str(est_path), str(ref_path), "--align", "none", "--calibration"]
  )
  out = capsys.readouterr().out
  assert rc == 0
  line = next(
    ln for ln in out.splitlines() if "CALIBRATION_SPLIT slice=translation" in ln
  )
  assert "verdict=optimistic" in line


def test_calibration_flag_skipped_for_deterministic(
  tmp_path: Path, capsys: pytest.CaptureFixture
):
  est_path = tmp_path / "est.SQUARE"
  ref_path = tmp_path / "ref.SQUARE"
  _write(
    est_path,
    _det_header(),
    [_det_step(t, np.array([t, 0, 0])) for t in range(5)],
  )
  _write(
    ref_path,
    _det_header(),
    [_det_step(t, np.array([t, 0, 0])) for t in range(5)],
  )
  rc = main(["score", str(est_path), str(ref_path), "--calibration"])
  err = capsys.readouterr().err
  assert rc == 0
  assert "calibration split: skipped" in err


def _translation_anees(out: str) -> float:
  line = next(
    ln for ln in out.splitlines() if "CALIBRATION_SPLIT slice=translation" in ln
  )
  return float(
    next(tok.split("=")[1] for tok in line.split() if tok.startswith("anees="))
  )


def test_consume_ref_cov_requires_interpolate(
  tmp_path: Path, capsys: pytest.CaptureFixture
):
  est_path, ref_path = _write_calibration_case(tmp_path, scale=3.0)
  rc = main(["score", str(est_path), str(ref_path), "--consume-ref-cov"])
  assert rc == 2
  assert "requires --sync=interpolate_ref" in capsys.readouterr().err


def test_consume_ref_cov_reduces_calibration_term(
  tmp_path: Path, capsys: pytest.CaptureFixture
):
  # Dense reference at 10 Hz; est offset half a period so the GP predictive cov_ref > 0.
  rng = np.random.default_rng(2)
  n = 240
  ref_t = np.linspace(0.0, 24.0, n)
  est_t = ref_t + 0.05
  ref_pos = np.column_stack([ref_t * 0.5, np.zeros(n), np.zeros(n)])
  est_pos = np.column_stack([est_t * 0.5, np.zeros(n), np.zeros(n)])
  est_pos += rng.normal(
    scale=0.3, size=est_pos.shape
  )  # over-confident (covariance tight)
  est_path = tmp_path / "est.SQUARE"
  ref_path = tmp_path / "ref.SQUARE"
  _write(
    est_path,
    _gauss_header(),
    [_gauss_step(t, p) for t, p in zip(est_t, est_pos, strict=False)],
  )
  _write(
    ref_path,
    _det_header(),
    [_det_step(t, p) for t, p in zip(ref_t, ref_pos, strict=False)],
  )

  common = [
    "score",
    str(est_path),
    str(ref_path),
    "--align",
    "none",
    "--sync",
    "interpolate_ref",
    "--calibration",
  ]
  rc = main(common)
  base = _translation_anees(capsys.readouterr().out)
  assert rc == 0
  rc = main(common + ["--consume-ref-cov"])
  consumed = _translation_anees(capsys.readouterr().out)
  assert rc == 0
  # Folding a PSD cov_ref into the predictive can only inflate cov_eff -> NEES drops.
  assert consumed < base


def test_ess_inflate_scales_anees(
  tmp_path: Path, capsys: pytest.CaptureFixture
):
  # covariance -> c*covariance with constant c=4 -> NEES -> NEES/4 -> ANEES drops ~4x.
  est_path, ref_path = _write_calibration_case(tmp_path, scale=3.0)
  cfile = tmp_path / "cfile.txt"
  cfile.write_text("# t c\n0 4.0\n30 4.0\n")  # constant c=4 over the range
  base = [
    "score",
    str(est_path),
    str(ref_path),
    "--align",
    "none",
    "--calibration",
  ]
  rc = main(base)
  a_base = _translation_anees(capsys.readouterr().out)
  assert rc == 0
  rc = main(base + ["--ess-inflate", str(cfile)])
  a_ess = _translation_anees(capsys.readouterr().out)
  assert rc == 0
  assert np.isclose(a_ess, a_base / 4.0, rtol=0.02)


def test_ess_inflate_reaches_the_windowed_check(
  tmp_path: Path, capsys: pytest.CaptureFixture
):
  """The covariance interventions must reach every score in the run.

  Sigma -> c*Sigma divides the windowed ANEES by exactly c.
  """
  est_path, ref_path = _write_calibration_case(tmp_path, scale=3.0)
  cfile = tmp_path / "cfile.txt"
  cfile.write_text("# t c\n0 4.0\n30 4.0\n")  # constant c=4 over the range
  argv = ["score", str(est_path), str(ref_path), "--align", "none", "--json"]
  argv += ["--calibration", "--rpe-window", "1.0"]

  def windowed_anees(*flags: str) -> float:
    assert main([*argv, *flags]) == 0
    rep = json.loads(capsys.readouterr().out)
    return rep["calibration_split"]["windowed"][0]["anees"]

  base = windowed_anees()
  got = windowed_anees("--ess-inflate", str(cfile))
  assert np.isclose(got, base / 4.0, rtol=1e-6)


def test_rpe_needs_no_covariance(tmp_path, capsys):
  est, ref = _write_calibration_case(tmp_path, scale=1.0)
  poses = [ln.split()[:8] for ln in est.read_text().splitlines()]
  bare = tmp_path / "bare.tum"
  bare.write_text(
    "\n".join(" ".join(p) for p in poses if not p[0].startswith("#")) + "\n"
  )
  argv = ["score", str(bare), str(ref), "--est-body-frame", "imu"]
  assert main([*argv, "--rpe-window", "0.1"]) == 0
  out = capsys.readouterr().out
  assert "RPE_TRANS window=0.1" in out
  assert "CRPS_TRANS" not in out


def test_score_no_matches(tmp_path: Path, capsys: pytest.CaptureFixture):
  est_path = tmp_path / "est.SQUARE"
  ref_path = tmp_path / "ref.SQUARE"
  _write(est_path, _gauss_header(), [_gauss_step(0.0, np.zeros(3))])
  _write(ref_path, _det_header(), [_det_step(100.0, np.zeros(3))])
  rc = main(["score", str(est_path), str(ref_path)])
  err = capsys.readouterr().err
  assert rc == 2
  assert "no matched pairs" in err


def test_help_smoke():
  with pytest.raises(SystemExit):
    main(["--help"])


def test_score_body_frame_mismatch_rejected(
  tmp_path: Path, capsys: pytest.CaptureFixture
):
  n = 10
  ts = np.linspace(0.0, 1.0, n)
  pos = np.column_stack([ts, np.zeros(n), np.zeros(n)])
  est_path = tmp_path / "est.SQUARE"
  ref_path = tmp_path / "ref.SQUARE"
  _write(
    est_path,
    _gauss_header(body_frame="imu"),
    [_gauss_step(t, p) for t, p in zip(ts, pos, strict=False)],
  )
  _write(
    ref_path,
    _det_header(body_frame="lidar"),
    [_det_step(t, p) for t, p in zip(ts, pos, strict=False)],
  )
  rc = main(["score", str(est_path), str(ref_path), "--n_samples", "16"])
  err = capsys.readouterr().err
  assert rc == 2
  assert "body frames differ" in err
  assert "'imu'" in err and "'lidar'" in err


def test_score_body_frame_transform_applied(tmp_path, capsys):
  """The offset must cancel the lever arm on a turning body exactly."""
  T_off = se3_exp(np.array([0.5, -0.2, 0.3, 0.1, 0.4, -0.8]))
  est, ref = [], []
  for k in range(40):
    p = np.array([0.5 * k, np.sin(0.2 * k), 0.0])
    q = Rotation.from_euler("z", 0.1 * k).as_quat()
    est.append(DeterministicStep(0.1 * k, p, q))
    T = pose_matrix(p, q) @ T_off
    ref.append(
      DeterministicStep(0.1 * k, T[:3, 3], rot_to_quat_xyzw(T[:3, :3]))
    )
  _write(tmp_path / "est.SQUARE", _det_header("imu"), est)
  _write(tmp_path / "ref.SQUARE", _det_header("lidar"), ref)
  extr = tmp_path / "extrinsic.json"
  extr.write_text(
    json.dumps({"R": T_off[:3, :3].tolist(), "t": T_off[:3, 3].tolist()})
  )
  argv = ["score", str(tmp_path / "est.SQUARE"), str(tmp_path / "ref.SQUARE")]
  argv += ["--body-frame-transform", str(extr), "--json"]
  assert main(argv) == 0
  rep = json.loads(capsys.readouterr().out)
  assert rep["scores"]["translation_crps"]["max"] < 1e-9


# --- nees verb ----------------------------------------------------------------


def test_nees_consistent_three_line_verdict(
  tmp_path: Path, capsys: pytest.CaptureFixture
):
  est, ref = _write_calibration_case(tmp_path, scale=1.0)
  # --align none: the SE(3) Umeyama fit would absorb part of the injected
  # error and read exactly-calibrated data as slightly conservative.
  rc = main(["nees", str(est), str(ref), "--align", "none"])
  out = capsys.readouterr().out
  assert rc == 0
  assert "median NEES" in out
  assert "(calibrated: 2.37)" in out
  assert "consistent" in out
  assert "90% coverage" in out


def test_nees_overconfident_reports_scale_gap(
  tmp_path: Path, capsys: pytest.CaptureFixture
):
  est, ref = _write_calibration_case(tmp_path, scale=10.0)
  rc = main(["nees", str(est), str(ref)])
  out = capsys.readouterr().out
  assert rc == 0
  assert "covariance scale gap k" in out
  assert "too tight per axis" in out
  # coverage collapses when sigma is 10x understated
  assert "coverage: 0.0" in out


def test_nees_json(tmp_path: Path, capsys: pytest.CaptureFixture):
  est, ref = _write_calibration_case(tmp_path, scale=3.0)
  rc = main(["nees", str(est), str(ref), "--json"])
  out = capsys.readouterr().out
  assert rc == 0
  v = json.loads(out)
  assert v["dof"] == 3
  assert v["n"] == 200
  assert v["k"] == pytest.approx(v["median_nees"] / 2.3659738, rel=1e-6)
  assert 0.0 <= v["coverage"] <= 1.0
  assert v["anees"]["verdict"] == "optimistic"


def test_nees_rejects_deterministic(
  tmp_path: Path, capsys: pytest.CaptureFixture
):
  p = tmp_path / "det.SQUARE"
  g = tmp_path / "ref.SQUARE"
  steps = [_det_step(0.1 * i, np.array([i * 0.1, 0.0, 0.0])) for i in range(20)]
  _write(p, _det_header(), steps)
  _write(g, _det_header(), steps)
  rc = main(["nees", str(p), str(g)])
  err = capsys.readouterr().err
  assert rc == 2
  assert "gaussian" in err


# --- pair verb ----------------------------------------------------------------


def _write_pair_case(
  tmp_path: Path, scale_a: float, n: int = 200
) -> tuple[Path, Path]:
  """Two gaussian filters on one latent track; A's true error is scale_a^2x."""
  rng = np.random.default_rng(5)
  ts = np.linspace(0.0, 20.0, n)
  latent = np.column_stack([ts * 0.5, np.sin(ts), np.zeros(n)])
  # _gauss_step publishes sigma_t = 0.1 m per axis
  a_pos = latent + rng.normal(scale=scale_a * 0.1, size=latent.shape)
  b_pos = latent + rng.normal(scale=0.1, size=latent.shape)
  a_path = tmp_path / "a.SQUARE"
  b_path = tmp_path / "b.SQUARE"
  _write(
    a_path,
    _gauss_header(),
    [_gauss_step(t, p) for t, p in zip(ts, a_pos, strict=False)],
  )
  _write(
    b_path,
    _gauss_header(),
    [_gauss_step(t, p) for t, p in zip(ts, b_pos, strict=False)],
  )
  return a_path, b_path


def test_pair_end_to_end_consistent(
  tmp_path: Path, capsys: pytest.CaptureFixture
):
  a, b = _write_pair_case(tmp_path, scale_a=1.0)
  rc = main(["pair", str(a), str(b)])
  out = capsys.readouterr().out
  assert rc == 0
  assert "but not which one" in out
  assert "pairwise median NEES" in out
  assert "lower bound" in out
  assert "verdict: consistent" in out
  assert "matched 200 pose pairs" in out


def test_pair_detects_overconfidence_without_reference(
  tmp_path: Path, capsys: pytest.CaptureFixture
):
  # A's true error is 5x its published sigma; B is calibrated. No ground
  # truth is consulted, yet the verdict certifies overconfidence.
  a, b = _write_pair_case(tmp_path, scale_a=5.0)
  rc = main(["pair", str(a), str(b)])
  out = capsys.readouterr().out
  assert rc == 0
  assert "verdict: optimistic" in out
  assert "pairwise scale gap k >=" in out


def test_pair_json(tmp_path: Path, capsys: pytest.CaptureFixture):
  a, b = _write_pair_case(tmp_path, scale_a=5.0)
  rc = main(["pair", str(a), str(b), "--json"])
  out = capsys.readouterr().out
  assert rc == 0
  v = json.loads(out)
  assert v["n_matched"] == 200
  assert v["verdict"]["anees"]["verdict"] == "optimistic"
  assert v["k_pair_lower_bound"] > 1.0
  assert "caveat" in v


def test_pair_rejects_deterministic(
  tmp_path: Path, capsys: pytest.CaptureFixture
):
  a = tmp_path / "a.SQUARE"
  b = tmp_path / "b.SQUARE"
  steps = [_det_step(0.1 * i, np.array([i * 0.1, 0.0, 0.0])) for i in range(20)]
  _write(a, _det_header(), steps)
  _write(b, _det_header(), steps)
  rc = main(["pair", str(a), str(b)])
  err = capsys.readouterr().err
  assert rc == 2
  assert "gaussian" in err


def test_pair_body_frame_mismatch_needs_transform(
  tmp_path: Path, capsys: pytest.CaptureFixture
):
  rng = np.random.default_rng(5)
  ts = np.linspace(0.0, 5.0, 50)
  pos = np.column_stack([ts, np.zeros(50), np.zeros(50)])
  a = tmp_path / "a.SQUARE"
  b = tmp_path / "b.SQUARE"
  _write(
    a,
    _gauss_header(body_frame="imu"),
    [_gauss_step(t, p) for t, p in zip(ts, pos, strict=False)],
  )
  _write(
    b,
    _gauss_header(body_frame="lidar"),
    [_gauss_step(t, p) for t, p in zip(ts, pos, strict=False)],
  )
  rc = main(["pair", str(a), str(b)])
  err = capsys.readouterr().err
  assert rc == 2
  assert "body frames differ" in err
  del rng


# --- validate --strict ----------------------------------------------------------


def test_validate_strict_passes_on_real_fixture(capsys: pytest.CaptureFixture):
  fixture = (
    Path(__file__).parent / "fixtures/regression/real_point_lio/est.smfeval"
  )
  rc = main(["validate", "--strict", str(fixture)])
  out = capsys.readouterr().out
  assert rc == 0
  assert "strict checks passed" in out


def _zero_cov(cov: np.ndarray) -> None:
  cov[:] = 0.0


def _negate_first(cov: np.ndarray) -> None:
  cov[0, 0] = -1.0


def _inflate(cov: np.ndarray) -> None:
  cov[:] = np.eye(6) * 1e6


@pytest.mark.parametrize(
  ("mutate", "expected"),
  [
    (_zero_cov, "all-zero"),
    (_negate_first, "not positive definite"),
    (_inflate, "plausible range"),
  ],
  ids=["zero", "non-pd", "implausible"],
)
def test_validate_strict_rejects_bad_covariance(
  tmp_path: Path, capsys: pytest.CaptureFixture, mutate, expected
):
  p = tmp_path / "bad.SQUARE"
  step = _gauss_step(0.0, np.zeros(3))
  mutate(step.covariance)
  _write(p, _gauss_header(), [step])
  rc = main(["validate", "--strict", str(p)])
  err = capsys.readouterr().err
  assert rc == 2
  assert expected in err


def test_validate_without_strict_accepts_zero_covariance(tmp_path: Path):
  p = tmp_path / "zero.SQUARE"
  step = _gauss_step(0.0, np.zeros(3))
  step.covariance[:] = 0.0
  _write(p, _gauss_header(), [step])
  assert main(["validate", str(p)]) == 0


def _ensemble(weights: np.ndarray) -> tuple[SquareHeader, EnsembleStep]:
  header = square_header(
    Representation.PARTICLES,
    weight_format=WeightFormat.LINEAR,
  )
  particles = np.zeros((weights.size, 7))
  particles[:, 6] = 1.0
  return header, EnsembleStep(0.0, particles, weights)


def _strict_error(path: Path, capsys: pytest.CaptureFixture) -> str:
  assert main(["validate", "--strict", str(path)]) == 2
  return capsys.readouterr().err


def test_validate_strict_rejects_a_file_without_rows(tmp_path, capsys):
  p = tmp_path / "empty.SQUARE"
  _write(p, _gauss_header(), [])
  assert "no data rows" in _strict_error(p, capsys)


def test_validate_rejects_decreasing_timestamps(tmp_path, capsys):
  p = tmp_path / "rev.SQUARE"
  _write(p, _gauss_header(), [_gauss_step(t, np.zeros(3)) for t in (1.0, 0.0)])
  assert main(["validate", str(p)]) == 2
  assert "non-decreasing" in capsys.readouterr().err


def test_validate_strict_rejects_non_unit_quaternion(tmp_path, capsys):
  p = tmp_path / "quat.SQUARE"
  step = replace(
    _gauss_step(0.0, np.zeros(3)), quat_xyzw=np.array([0.0, 0.0, 0.0, 2.0])
  )
  _write(p, _gauss_header(), [step])
  assert "not unit norm" in _strict_error(p, capsys)


@pytest.mark.parametrize("bad", [np.nan, -1.0])
def test_validate_strict_checks_ensemble_weights(tmp_path, capsys, bad):
  p = tmp_path / "ens.SQUARE"
  header, step = _ensemble(np.array([1.0, 2.0, bad]))
  _write(p, header, [step])
  assert "weights do not normalize" in _strict_error(p, capsys)
  header, step = _ensemble(np.array([1.0, 2.0, 0.0]))
  _write(p, header, [step])
  assert main(["validate", "--strict", str(p)]) == 0


# --- scored poses ---------------------------------------------------------------


def test_n_to_align_scores_only_the_remainder(tmp_path, capsys):
  est, ref = _write_calibration_case(tmp_path, scale=1.0)
  argv = ["score", str(est), str(ref), "--json", "--n_to_align"]
  assert main([*argv, "50"]) == 0
  rep = json.loads(capsys.readouterr().out)
  assert rep["poses"] == {
    "matched": 200,
    "held_out": 50,
    "unusable": 0,
    "scored": 150,
  }
  assert {s["n"] for s in rep["scores"].values()} == {150}
  assert rep["calibration"]["n_coverage"] == 150


def test_json_has_the_scores_of_every_pose(tmp_path, capsys):
  est, ref = _write_calibration_case(tmp_path, scale=2.0)
  argv = ["score", str(est), str(ref), "--json", "--calibration"]
  assert main([*argv, "--n_to_align", "50"]) == 0
  rep = json.loads(capsys.readouterr().out)
  cols = rep["per_pose"]
  assert set(cols) == {"timestamp", "position_error_m", "nees", *rep["scores"]}
  assert {len(c) for c in cols.values()} == {150}
  _, steps = load_square(est)
  assert cols["timestamp"] == [s.timestamp for s in steps[50:]]
  for name, summary in rep["scores"].items():
    assert np.mean(cols[name]) == pytest.approx(summary["mean"])
  anees = rep["calibration_split"]["absolute"]["translation"]["anees"]
  assert np.mean(cols["nees"]) == pytest.approx(anees)


def test_per_pose_nees_is_null_for_a_collapsed_ensemble(tmp_path, capsys):
  header, step = _ensemble(np.ones(8))
  step.particles[:, :3] = np.random.default_rng(0).normal(size=(8, 3))
  collapsed = replace(step, weights=np.array([1.0] + [0.0] * 7))
  steps = [
    replace(collapsed if k == 2 else step, timestamp=0.1 * k) for k in range(6)
  ]
  est, ref = tmp_path / "est.SQUARE", tmp_path / "ref.tum"
  _write(est, header, steps)
  ref.write_text("".join(f"{0.1 * k} 0 0 0 0 0 0 1\n" for k in range(6)))
  argv = ["score", str(est), str(ref), "--align", "none", "--json"]
  assert main([*argv, "--ref-body-frame", header.body_frame]) == 0
  nees = json.loads(capsys.readouterr().out)["per_pose"]["nees"]
  assert [v is None for v in nees] == [k == 2 for k in range(6)]


def test_fitting_on_a_short_prefix_is_warned_about(tmp_path, capsys):
  est, ref = _write_calibration_case(tmp_path, scale=1.0)

  def findings(*flags: str) -> dict:
    assert main(["score", str(est), str(ref), "--json", *flags]) == 0
    rep = json.loads(capsys.readouterr().out)
    return {d["mode"]: d for d in rep["diagnoses"]}

  assert "alignment_uncertain" not in findings("--align", "none")
  found = findings("--n_to_align", "10")
  assert found["alignment_uncertain"]["severity"] == "warning"
  main(["score", str(est), str(ref), "--n_to_align", "10"])
  assert "the first 10 poses, which are not scored" in capsys.readouterr().out


@pytest.mark.parametrize("scale", [1.0, 3.0])
def test_student_t_does_not_call_a_wrong_scale_heavy_tailed(
  tmp_path, capsys, scale
):
  est, ref = _write_calibration_case(tmp_path, scale=scale)
  argv = ["score", str(est), str(ref), "--align", "none", "--student-t", "3,10"]
  assert main(argv) == 0
  out = capsys.readouterr().out
  assert "heavier-tailed" not in out
  assert ("the wrong size, not the wrong shape" in out) == (scale > 1.0)


@pytest.mark.parametrize("n", ["0", "2", "200"])
def test_n_to_align_must_leave_something_on_both_sides(tmp_path, capsys, n):
  est, ref = _write_calibration_case(tmp_path, scale=1.0)
  assert main(["nees", str(est), str(ref), "--n_to_align", n]) == 2
  assert "--n_to_align must be" in capsys.readouterr().err


def _zero_covariances(path: Path, keep: int) -> None:
  header, steps = load_square(path)
  for s in steps[keep:]:
    assert isinstance(s, GaussianStep)
    s.covariance[:] = 0.0
  _write(path, header, steps)


def test_unusable_covariances_are_reported_not_hidden(tmp_path, capsys):
  est, ref = _write_calibration_case(tmp_path, scale=1.0)
  _zero_covariances(est, keep=20)
  assert main(["nees", str(est), str(ref), "--align", "none"]) == 0
  assert "scored 20 of 200 poses" in capsys.readouterr().out

  assert main(["score", str(est), str(ref), "--align", "none", "--json"]) == 0
  rep = json.loads(capsys.readouterr().out)
  assert rep["poses"]["unusable"] == 180
  assert {s["n"] for s in rep["scores"].values()} == {20}
  (finding,) = [d for d in rep["diagnoses"] if d["mode"] == "unusable_beliefs"]
  assert "180 of 200" in finding["signals_triggered"][0]


def test_all_covariances_unusable_is_an_error(tmp_path, capsys):
  est, ref = _write_calibration_case(tmp_path, scale=1.0)
  _zero_covariances(est, keep=0)
  assert main(["nees", str(est), str(ref)]) == 2
  assert "usable belief" in capsys.readouterr().err


# --- report output --------------------------------------------------------------


def test_json_stdout_is_one_document_with_every_optional_section(
  tmp_path, capsys
):
  est, ref = _write_calibration_case(tmp_path, scale=3.0)
  flags = ["--calibration", "--rpe-window", "0.1,1", "--student-t", "3,30"]
  assert main(["score", str(est), str(ref), "--json", *flags]) == 0
  rep = json.loads(capsys.readouterr().out)
  assert [r["window_s"] for r in rep["rpe"]] == [0.1, 1.0]
  assert [r["nu"] for r in rep["student_t"]["sweep"]] == [3.0, 30.0]


def test_calibrated_filter_is_not_labelled_under_confident(tmp_path, capsys):
  est, ref = _write_calibration_case(tmp_path, scale=1.0)
  assert main(["score", str(est), str(ref), "--align", "none"]) == 0
  out = capsys.readouterr().out
  assert "(calibrated: 0.92, 0.39)" in out
  assert "under-confident" not in out


# --- input errors ---------------------------------------------------------------


@pytest.mark.parametrize(
  "content", [None, "not json", '{"R": [1, 2], "t": [0, 0, 0]}', '{"t": []}']
)
def test_bad_body_frame_transform_is_an_error_not_a_traceback(
  tmp_path, capsys, content
):
  a, b = _write_pair_case(tmp_path, scale_a=1.0, n=20)
  header, steps = load_square(b)
  _write(b, replace(header, body_frame="lidar"), steps)
  tf = tmp_path / "tf.json"
  if content is not None:
    tf.write_text(content)
  assert main(["pair", str(a), str(b), "--body-frame-transform", str(tf)]) == 2
  assert "error:" in capsys.readouterr().err


def test_covariance_file_with_a_square_estimate_is_rejected(tmp_path, capsys):
  est, ref = _write_calibration_case(tmp_path, scale=1.0)
  assert main(["nees", str(est), str(ref), "--cov", str(tmp_path / "x")]) == 2
  assert "--cov only applies" in capsys.readouterr().err


def test_bad_covariance_file_convention_is_an_error_not_a_traceback(
  tmp_path, capsys
):
  est, cov = tmp_path / "e.tum", tmp_path / "e.cov"
  est.write_text("0.0 0 0 0 0 0 0 1\n")
  cov.write_text("#%TANGENT_CONVENTION right\n")
  argv = ["nees", str(est), str(est), "--cov", str(cov)]
  assert main([*argv, "--est-body-frame", "x", "--ref-body-frame", "x"]) == 2
  assert "invalid TANGENT_CONVENTION" in capsys.readouterr().err


@pytest.mark.parametrize("content", ["0.0\n", "0.0 -1.0\n", "# empty\n"])
def test_bad_ess_file_is_an_error_not_a_traceback(tmp_path, capsys, content):
  est, ref = _write_calibration_case(tmp_path, scale=1.0)
  c = tmp_path / "c.txt"
  c.write_text(content)
  assert main(["score", str(est), str(ref), "--ess-inflate", str(c)]) == 2
  assert "error:" in capsys.readouterr().err


# --- ensembles ------------------------------------------------------------------


def _write_ensemble_case(tmp_path: Path, weight_on_truth: bool) -> list[str]:
  """Half of each cloud sits on the track, half 5 m above it."""
  rng = np.random.default_rng(6)
  header, _ = _ensemble(np.ones(1))
  steps, ref = [], []
  for k in range(40):
    p = np.array([0.5 * k, np.sin(0.3 * k), 0.0])
    particles = np.zeros((60, 7))
    particles[:, :3] = p + rng.normal(scale=0.1, size=(60, 3))
    particles[30:, 2] += 5.0
    particles[:, 6] = 1.0
    on_truth = np.arange(60) < 30
    weights = np.where(on_truth == weight_on_truth, 2.0, 0.0)
    steps.append(EnsembleStep(0.1 * k, particles, weights))
    ref.append(_det_step(0.1 * k, p + rng.normal(scale=0.1, size=3)))
  steps[7].weights[:] = 0.0  # no belief at all: must not poison the fit
  _write(tmp_path / "ens.SQUARE", header, steps)
  _write(tmp_path / "ref.SQUARE", _det_header(), ref)
  return ["score", str(tmp_path / "ens.SQUARE"), str(tmp_path / "ref.SQUARE")]


def test_score_uses_particle_weights_end_to_end(tmp_path, capsys):
  def report(weight_on_truth: bool) -> dict:
    argv = _write_ensemble_case(tmp_path, weight_on_truth)
    assert main([*argv, "--align", "none", "--calibration", "--json"]) == 0
    return json.loads(capsys.readouterr().out)

  good, bad = report(True), report(False)
  assert good["poses"]["unusable"] == 1
  assert good["scores"]["energy_score"]["mean"] < 0.3
  assert bad["scores"]["energy_score"]["mean"] > 4.0
  assert good["calibration"]["coverage"] > 0.7
  assert bad["calibration"]["coverage"] == 0.0


def test_ensemble_alignment_fits_the_weighted_mean(tmp_path, capsys):
  argv = _write_ensemble_case(tmp_path, weight_on_truth=True)
  assert main([*argv, "--json"]) == 0
  rep = json.loads(capsys.readouterr().out)
  assert rep["alignment"]["mode"] == "position_orientation"
  assert abs(rep["alignment"]["translation"][2]) < 0.3


def test_malformed_window_list_is_a_usage_error(tmp_path, capsys):
  est, ref = _write_calibration_case(tmp_path, scale=1.0)
  with pytest.raises(SystemExit):
    main(["score", str(est), str(ref), "--rpe-window", "0.1,x"])
  assert "--rpe-window" in capsys.readouterr().err


# --- options reach the computation ----------------------------------------------


def test_alpha_reaches_the_coverage_and_the_verdict(tmp_path, capsys):
  est, ref = _write_calibration_case(tmp_path, scale=1.0)
  assert main(["score", str(est), str(ref), "--alpha", "0.5", "--json"]) == 0
  cal = json.loads(capsys.readouterr().out)["calibration"]
  assert cal["nominal_coverage"] == 0.5
  assert cal["coverage"] == pytest.approx(0.5, abs=0.12)

  def width(alpha: str) -> float:
    assert main(["nees", str(est), str(ref), "--alpha", alpha, "--json"]) == 0
    anees = json.loads(capsys.readouterr().out)["anees"]
    return anees["hi"] - anees["lo"]

  # normal quantiles: 0.674 / 2.576
  assert width("0.5") / width("0.01") == pytest.approx(0.26, abs=0.02)


@pytest.mark.parametrize("sync", ["nearest", "interpolate_ref"])
def test_t_offset_corrects_a_shifted_clock(tmp_path, capsys, sync):
  ts = np.arange(100) * 0.1
  pos = np.column_stack([3 * ts, np.sin(ts), np.zeros(100)])
  est = [_det_step(t + 0.3, p) for t, p in zip(ts, pos, strict=True)]
  ref = [_det_step(t, p) for t, p in zip(ts, pos, strict=True)]
  _write(tmp_path / "est.SQUARE", _det_header(), est)
  _write(tmp_path / "ref.SQUARE", _det_header(), ref)
  argv = ["score", str(tmp_path / "est.SQUARE"), str(tmp_path / "ref.SQUARE")]
  argv += ["--align", "none", "--sync", sync, "--t_offset", "-0.3", "--json"]
  assert main(argv) == 0
  rep = json.loads(capsys.readouterr().out)
  assert rep["scores"]["translation_crps"]["mean"] < 1e-3


@pytest.mark.parametrize(
  ("row", "message"),
  [
    ("1.5 nan 0 0 0 0 0 1", "non-finite"),
    ("inf 0 0 0 0 0 0 1", "non-finite"),
    ("1.5 0 0 0 0 0 0 0", "zero norm"),
  ],
)
def test_a_row_that_is_not_a_pose_is_an_error(tmp_path, capsys, row, message):
  """One such row used to end in an SVD or scipy traceback."""
  bad, ok = tmp_path / "bad.SQUARE", tmp_path / "ok.SQUARE"
  steps = [_det_step(0.1 * k, np.full(3, 0.1 * k)) for k in range(15)]
  _write(ok, _det_header(), steps)
  bad.write_text(ok.read_text() + row + "\n")
  for argv in (["score", str(bad), str(ok)], ["score", str(ok), str(bad)]):
    assert main(argv) == 2
    assert message in capsys.readouterr().err


def test_ensemble_reference_is_rejected(tmp_path, capsys):
  header, step = _ensemble(np.ones(4))
  _write(tmp_path / "ens.SQUARE", header, [step])
  _write(tmp_path / "det.SQUARE", _det_header(), [_det_step(0.0, np.zeros(3))])
  argv = ["score", str(tmp_path / "det.SQUARE"), str(tmp_path / "ens.SQUARE")]
  assert main(argv) == 2
  assert "one pose per timestamp" in capsys.readouterr().err


def test_help_lists_the_values_the_options_accept(capsys):
  """argparse prints enum choices by member name, which it then rejects."""
  for command in ("score", "nees"):
    with pytest.raises(SystemExit):
      main([command, "--help"])
    out = capsys.readouterr().out
    assert (
      "{none,position_yaw,position_orientation,position_orientation_scale}"
      in out
    )
    assert "right_perturbation" in out
    assert "GaugeFreedom." not in out and "TangentOrder." not in out
