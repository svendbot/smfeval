"""Each finding fires on a crafted Report, says what it measured, and no more.

How often they fire on honest filters is measured in test_diagnosis_rates.py.
"""

import pytest

from smfeval.report.builder import Report
from smfeval.report.diagnostics import FailureMode, Severity, diagnose


def _cal(**overrides) -> dict:
  return {
    "coverage": 0.9,
    "nominal_coverage": 0.9,
    "coverage_p": 0.8,
    "n_eff": 100.0,
    "k": 1.0,
    "tail_ratio": 1.0,
    "heavy_tailed": False,
  } | overrides


_LOW = {"coverage": 0.5, "coverage_p": 1e-6, "k": 4.0}


def _slice(verdict: str, anees: float = 12.0, **extra) -> dict:
  return {
    "anees": anees,
    "dof": 3,
    "lo": 2.7,
    "hi": 3.3,
    "verdict": verdict,
  } | extra


def _split(verdict: str, windowed=()) -> dict:
  return {
    "absolute": {"translation": _slice(verdict)},
    "windowed": list(windowed),
  }


def _sync(excess: int, **overrides) -> dict:
  return {
    "n_matched": 1000,
    "risk_n": 1000,
    "risk_excess_count": excess,
    "risk_threshold": 0.3,
    "mode": "nearest",
  } | overrides


def _modes(rep: Report) -> list[str]:
  return [d.mode.value for d in diagnose(rep)]


def _one(rep: Report, mode: FailureMode):
  (d,) = [d for d in diagnose(rep) if d.mode is mode]
  return d


def _actions(rep: Report) -> str:
  mode = FailureMode.TRANSLATION_OVERCONFIDENT
  return " ".join(_one(rep, mode).recommended_actions)


@pytest.mark.parametrize(
  "rep",
  [
    Report(),
    Report(calibration=_cal(), calibration_split=_split("consistent")),
  ],
  ids=["empty", "calibrated"],
)
def test_nothing_to_report(rep):
  assert diagnose(rep) == []


def test_coverage_alone_finds_overconfidence():
  """Without --calibration there is no ANEES, and coverage has to do."""
  rep = Report(calibration=_cal(**_LOW))
  assert _modes(rep) == ["translation_overconfident"]
  assert (
    "50.0%"
    in _one(rep, FailureMode.TRANSLATION_OVERCONFIDENT).signals_triggered[0]
  )
  assert "by about 4 would match" in _actions(rep)


def test_a_significant_but_tiny_coverage_gap_is_not_reported():
  assert (
    diagnose(Report(calibration=_cal(coverage=0.88, coverage_p=1e-4))) == []
  )


def test_the_anees_decides_the_direction():
  """A few huge errors: coverage is high while the mean NEES is far too large."""
  cal = _cal(coverage=0.99, coverage_p=1e-4)
  rep = Report(calibration=cal, calibration_split=_split("optimistic"))
  assert _modes(rep) == ["translation_overconfident"]


def test_underconfidence_is_information():
  rep = Report(calibration=_cal(coverage=1.0, coverage_p=1e-6, k=0.25))
  (d,) = diagnose(rep)
  assert (d.mode, d.severity) == (FailureMode.UNDERCONFIDENT, Severity.INFO)
  assert "by about 0.25 would match" in d.recommended_actions[0]


def test_severity_follows_the_scale_gap():
  mode = FailureMode.TRANSLATION_OVERCONFIDENT
  mild = Report(calibration=_cal(**_LOW))
  gross = Report(calibration=_cal(**(_LOW | {"k": 100.0})))
  assert _one(mild, mode).severity == Severity.WARNING
  assert _one(gross, mode).severity == Severity.CRITICAL


def test_an_uneven_excess_is_not_answered_with_one_factor():
  rep = Report(calibration=_cal(**_LOW, heavy_tailed=True, tail_ratio=2.0))
  assert "uneven" in _actions(rep)
  assert "Multiplying" not in _actions(rep)


def test_overconfidence_points_at_what_may_explain_it():
  cal = _cal(**_LOW)
  assert "sync_risk" not in _actions(Report(calibration=cal))
  rep = Report(
    calibration=cal,
    sync=_sync(300),
    alignment={"sigma_ratio": 2.0},
    poses={"held_out": 50},
  )
  assert "sync_risk" in _actions(rep) and "alignment_uncertain" in _actions(rep)


def test_no_cause_is_named_without_a_measurement():
  """The report used to blame the accelerometer and rule out sync, unmeasured."""
  rep = Report(
    calibration=_cal(**_LOW),
    calibration_split=_split(
      "optimistic", [_slice("optimistic", window_s=0.1)]
    ),
    sync=_sync(300),
  )
  text = " ".join(
    " ".join([d.explanation, *d.recommended_actions]) for d in diagnose(rep)
  ).lower()
  for claim in (
    "accelerometer",
    "process noise",
    "unlikely",
    "recommendations",
  ):
    assert claim not in text


def test_local_overconfidence_reads_the_shortest_window():
  def rep(short: str, long: str) -> Report:
    rows = [_slice(long, window_s=10.0), _slice(short, window_s=0.1)]
    return Report(calibration_split=_split("consistent", rows))

  assert _modes(rep("optimistic", "inconclusive")) == ["local_overconfidence"]
  assert _modes(rep("inconclusive", "optimistic")) == []


def test_sync_risk_fires_only_for_nearest():
  assert _modes(Report(sync=_sync(500))) == ["sync_risk"]
  assert _modes(Report(sync=_sync(500, mode="interpolate_ref"))) == []


def test_sync_risk_denominator_is_pairs_with_a_defined_risk():
  """risk_n, not n_matched: pairs with no sigma have no risk to exceed."""
  assert _modes(Report(sync=_sync(0, risk_n=0))) == []
  # 5 of the 100 pairs that have a risk exceed it: still a real 5% excess.
  d = _one(Report(sync=_sync(5, risk_n=100)), FailureMode.SYNC_RISK)
  assert "5.0%" in d.signals_triggered[0]


@pytest.mark.parametrize(
  ("held_out", "severity"), [(50, Severity.WARNING), (0, Severity.INFO)]
)
def test_uncertain_alignment(held_out, severity):
  rep = Report(alignment={"sigma_ratio": 2.0}, poses={"held_out": held_out})
  d = _one(rep, FailureMode.ALIGNMENT_UNCERTAIN)
  assert d.severity == severity
  assert ("adds about 12 to the ANEES" in d.signals_triggered[0]) == bool(
    held_out
  )


@pytest.mark.parametrize("ratio", [None, 0.0, 0.2])
def test_a_well_known_alignment_is_not_reported(ratio):
  assert diagnose(Report(alignment={"sigma_ratio": ratio})) == []


def _bv(fraction: float, p: float, axis: str = "vertical") -> dict:
  return {
    "window_s": 0.1,
    "bias_fraction": fraction,
    "bias_p": p,
    "dominant_axis": axis,
  }


@pytest.mark.parametrize(
  ("axis", "check"),
  [("vertical", "gravity"), ("along", "scale"), ("cross", "heading")],
)
def test_systematic_bias_says_where_to_look(axis, check):
  d = _one(
    Report(bias_variance=[_bv(0.75, 1e-5, axis)]), FailureMode.SYSTEMATIC_BIAS
  )
  assert check in d.recommended_actions[0]
  assert d.severity == Severity.CRITICAL


@pytest.mark.parametrize(("fraction", "p"), [(0.02, 1e-9), (0.9, 0.2)])
def test_bias_must_be_both_large_and_significant(fraction, p):
  assert diagnose(Report(bias_variance=[_bv(fraction, p)])) == []


def test_ensemble_degeneracy():
  rep = Report(ensemble={"degeneracy_fraction": 0.2})
  assert _modes(rep) == ["ensemble_degeneracy"]


def test_unusable_beliefs():
  rep = Report(poses={"matched": 200, "unusable": 20})
  d = _one(rep, FailureMode.UNUSABLE_BELIEFS)
  assert "20 of 200" in d.signals_triggered[0]
