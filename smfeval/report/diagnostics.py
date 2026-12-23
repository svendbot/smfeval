"""Turn the report's numbers into findings: what was measured, what to check.

A finding states what the data show. It names a cause only where a measurement
separates it from the alternatives; otherwise it lists what is worth checking.
Each trigger has a false-alarm rate measured on simulated honest filters, in
``tests/test_diagnosis_rates.py``.

``diagnose(rep)`` reads only what is present on the :class:`Report`, so more
flags (``--calibration``, ``--rpe-window``) can give more findings.
"""

from dataclasses import asdict, dataclass, field
from enum import Enum

from smfeval.report.builder import Report
from smfeval.sync.risk import DEFAULT_SYNC_RISK_THRESHOLD


class FailureMode(str, Enum):
  TRANSLATION_OVERCONFIDENT = "translation_overconfident"
  UNDERCONFIDENT = "underconfident"
  LOCAL_OVERCONFIDENCE = "local_overconfidence"
  SYSTEMATIC_BIAS = "systematic_bias"
  SYNC_RISK = "sync_risk"
  ALIGNMENT_UNCERTAIN = "alignment_uncertain"
  UNUSABLE_BELIEFS = "unusable_beliefs"
  ENSEMBLE_DEGENERACY = "ensemble_degeneracy"


class Severity(str, Enum):
  INFO = "info"
  WARNING = "warning"
  CRITICAL = "critical"


@dataclass
class Diagnosis:
  mode: FailureMode
  severity: Severity
  signals_triggered: list[str]
  explanation: str
  recommended_actions: list[str] = field(default_factory=list)

  def to_dict(self) -> dict:
    return asdict(self)


_SYNC_RISK_EXCESS_FRAC = 0.01
_ENSEMBLE_DEGENERACY_FRAC = 0.01
# Coverage must miss nominal by this much as well as significantly, so that a
# long run does not flag a gap too small to matter.
_COVERAGE_MARGIN = 0.05
_COVERAGE_P = 0.05
# Covariance scale gap past which over-confidence is critical.
_CRITICAL_K = 10.0
# Alignment sigma over stated sigma. An error of this size adds 6% to the NEES.
_ALIGNMENT_RATIO = 0.25
_BIAS_FRACTION = 0.3
_BIAS_P = 0.01
_CRITICAL_BIAS_FRACTION = 0.6
_AXIS_CHECKS = {
  "vertical": "gravity alignment and initial attitude",
  "along": "scale and time offset",
  "cross": "heading and lateral extrinsics",
}


def sync_risk_excess_fraction(sync: dict) -> float:
  """Fraction of pairs *with a defined risk* that exceed the threshold.

  The denominator is ``risk_n``, not ``n_matched``: a pair whose step has no
  predictive sigma (a deterministic estimate, a degenerate zero covariance)
  has no sync risk to exceed anything, and counting it would report a
  fabricated excess. Returns 0.0 when nothing has a defined risk.
  """
  risk_n = sync.get("risk_n")
  if risk_n is None:
    risk_n = sync.get("n_matched", 0)
  risk_excess = sync.get("risk_excess_count", 0) or 0
  return risk_excess / risk_n if risk_n else 0.0


def _diagnose_sync(rep: Report) -> list[Diagnosis]:
  frac = sync_risk_excess_fraction(rep.sync)
  mode = rep.sync.get("mode")
  if (
    frac <= _SYNC_RISK_EXCESS_FRAC or getattr(mode, "value", mode) != "nearest"
  ):
    return []
  threshold = rep.sync.get("risk_threshold", DEFAULT_SYNC_RISK_THRESHOLD)
  return [
    Diagnosis(
      mode=FailureMode.SYNC_RISK,
      severity=Severity.WARNING,
      signals_triggered=[
        f"{100.0 * frac:.1f}% of pairs moved more than {threshold:.1f} stated "
        "sigma during their timestamp gap"
      ],
      explanation=(
        "Timestamp gaps add position error that the belief does not cover, "
        "which looks like over-confidence."
      ),
      recommended_actions=[
        "Re-score with --sync=interpolate_ref. It removes the gaps, but not a "
        "constant clock offset."
      ],
    )
  ]


def _diagnose_alignment(rep: Report) -> list[Diagnosis]:
  ratio = rep.alignment.get("sigma_ratio")
  if ratio is None or not ratio > _ALIGNMENT_RATIO:
    return []
  held_out = rep.poses.get("held_out", 0)
  signal = f"alignment error is about {ratio:.2g} stated sigma per axis"
  if held_out:
    return [
      Diagnosis(
        mode=FailureMode.ALIGNMENT_UNCERTAIN,
        severity=Severity.WARNING,
        signals_triggered=[
          f"{signal}, which alone adds about {3.0 * ratio**2:.2g} to the ANEES"
        ],
        explanation=(
          f"The first {held_out} poses do not fix the alignment well enough "
          "for the scored ones. The scores treat it as exact, so its error "
          "counts against the filter."
        ),
        recommended_actions=[
          "Fit on a longer stretch with more turns, or on all poses by "
          "dropping --n_to_align."
        ],
      )
    ]
  return [
    Diagnosis(
      mode=FailureMode.ALIGNMENT_UNCERTAIN,
      severity=Severity.INFO,
      signals_triggered=[signal],
      explanation=(
        "The alignment is not well determined compared with the stated "
        "covariance, and the scores treat it as exact."
      ),
      recommended_actions=[
        "Do not lean on a verdict close to its threshold. A longer run "
        "determines the alignment better."
      ],
    )
  ]


def _calibration_direction(cal: dict, absolute: dict) -> str | None:
  """'optimistic', 'conservative', or None; the ANEES decides when present."""
  verdict = absolute.get("verdict")
  if verdict in ("optimistic", "conservative"):
    return verdict
  if cal.get("coverage_p", 1.0) < _COVERAGE_P:
    gap = cal["coverage"] - cal["nominal_coverage"]
    if abs(gap) > _COVERAGE_MARGIN:
      return "optimistic" if gap < 0 else "conservative"
  return None


def _anees_signal(name: str, s: dict) -> str:
  return (
    f"{name} ANEES {s['anees']:.3g} (honest: {s['dof']}), accepted range "
    f"[{s['lo']:.3g}, {s['hi']:.3g}]"
  )


def _diagnose_calibration(rep: Report, context: set) -> list[Diagnosis]:
  cal = rep.calibration
  split = rep.calibration_split or {}
  absolute = (split.get("absolute") or {}).get("translation") or {}
  direction = _calibration_direction(cal, absolute)
  if direction is None:
    return []

  signals = []
  if absolute:
    signals.append(_anees_signal("translation", absolute))
  if cal:
    signals.append(
      f"{100.0 * cal['nominal_coverage']:.0f}% ellipsoid holds "
      f"{100.0 * cal['coverage']:.1f}% of the reference poses "
      f"(p = {cal['coverage_p']:.2g}, {cal['n_eff']:.0f} effective poses)"
    )
  k = cal.get("k", float("nan"))
  rescale = f"Multiplying the covariance by about {k:.3g} would match this run."

  if direction == "conservative":
    return [
      Diagnosis(
        mode=FailureMode.UNDERCONFIDENT,
        severity=Severity.INFO,
        signals_triggered=signals,
        explanation="The stated covariance is larger than the error needs.",
        recommended_actions=[rescale] if cal else [],
      )
    ]

  actions = []
  if cal.get("heavy_tailed"):
    actions.append(
      "The excess is uneven: the mean NEES is "
      f"{cal['tail_ratio']:.2g}x what one scale factor would give. Look at "
      "when the NEES is high (per_pose in the JSON report). Scaling every covariance would leave the other "
      "poses under-confident."
    )
  elif cal:
    actions.append(
      f"No clear sign that only a few poses are to blame. {rescale}"
    )
  if FailureMode.SYNC_RISK in context:
    actions.append("Timestamp gaps may explain part of this: see sync_risk.")
  if FailureMode.ALIGNMENT_UNCERTAIN in context and rep.poses.get("held_out"):
    actions.append(
      "Alignment error explains part of this: see alignment_uncertain."
    )
  if not split.get("windowed") and "log_score_translation" in rep.scores:
    actions.append(
      "Add --calibration --rpe-window 0.1 to see whether the excess is "
      "already there between neighbouring poses."
    )
  return [
    Diagnosis(
      mode=FailureMode.TRANSLATION_OVERCONFIDENT,
      severity=Severity.CRITICAL if k > _CRITICAL_K else Severity.WARNING,
      signals_triggered=signals,
      explanation=(
        "The error is larger than the stated covariance allows. This does "
        "not say why."
      ),
      recommended_actions=actions,
    )
  ]


def _diagnose_windowed(rep: Report, context: set) -> list[Diagnosis]:
  """Local over-confidence from the shortest window.

  Growth of the ANEES with the window is no evidence of drift: an honest filter
  shows it too, because the missing cross-covariance matters less as the window
  grows.
  """
  rows = (rep.calibration_split or {}).get("windowed")
  if not rows:
    return []
  shortest = min(rows, key=lambda w: w["window_s"])
  if shortest["verdict"] != "optimistic":
    return []
  actions = [
    "Worth checking: the measurement covariance, and whether correlated "
    "measurements are treated as independent."
  ]
  if FailureMode.SYNC_RISK in context:
    actions.append("Timestamp gaps have the same effect: see sync_risk.")
  return [
    Diagnosis(
      mode=FailureMode.LOCAL_OVERCONFIDENCE,
      severity=Severity.WARNING,
      signals_triggered=[
        _anees_signal(f"{shortest['window_s']:g} s window", shortest)
      ],
      explanation=(
        "The excess is already there over the shortest window, so slow drift "
        "alone does not explain it. The true excess is larger if errors are "
        "positively correlated."
      ),
      recommended_actions=actions,
    )
  ]


def _diagnose_bias(rep: Report) -> list[Diagnosis]:
  """An offset that is both large and beyond its own sampling noise."""
  rows = [
    w
    for w in rep.bias_variance or []
    if w["bias_fraction"] >= _BIAS_FRACTION and w["bias_p"] < _BIAS_P
  ]
  if not rows:
    return []
  worst = max(rows, key=lambda w: w["bias_fraction"])
  frac, axis = worst["bias_fraction"], worst["dominant_axis"]
  return [
    Diagnosis(
      mode=FailureMode.SYSTEMATIC_BIAS,
      severity=(
        Severity.CRITICAL
        if frac > _CRITICAL_BIAS_FRACTION
        else Severity.WARNING
      ),
      signals_triggered=[
        f"{100.0 * frac:.0f}% of the squared error over {worst['window_s']:g} s "
        f"is a constant offset, largest {axis} (p = {worst['bias_p']:.1g})"
      ],
      explanation=(
        "The error leans one way instead of averaging out. A larger "
        "covariance would hide this, not fix it."
      ),
      recommended_actions=[f"Worth checking: {_AXIS_CHECKS[axis]}."],
    )
  ]


def _diagnose_unusable(rep: Report) -> list[Diagnosis]:
  unusable = rep.poses.get("unusable", 0)
  if not unusable:
    return []
  return [
    Diagnosis(
      mode=FailureMode.UNUSABLE_BELIEFS,
      severity=Severity.WARNING,
      signals_triggered=[
        f"{unusable} of {rep.poses['matched']} matched poses were not scored"
      ],
      explanation=(
        "Their covariance is not positive definite, or their weights do not "
        "normalize. The scores describe the rest."
      ),
      recommended_actions=["Run smfeval validate --strict to list them."],
    )
  ]


def _diagnose_ensemble(rep: Report) -> list[Diagnosis]:
  frac = (rep.ensemble or {}).get("degeneracy_fraction", 0.0)
  if not frac > _ENSEMBLE_DEGENERACY_FRAC:
    return []
  return [
    Diagnosis(
      mode=FailureMode.ENSEMBLE_DEGENERACY,
      severity=Severity.WARNING,
      signals_triggered=[f"{100.0 * frac:.1f}% of timesteps have N_eff < N/10"],
      explanation=(
        "A few particles carry most of the weight there, so the spread of the "
        "ensemble is a noisy estimate of the belief."
      ),
      recommended_actions=[
        "Worth checking: how often the filter resamples, and its proposal."
      ],
    )
  ]


def diagnose(rep: Report) -> list[Diagnosis]:
  """Findings, with the ones that can explain others away listed after them."""
  confounders = _diagnose_sync(rep) + _diagnose_alignment(rep)
  context = {d.mode for d in confounders}
  return [
    *_diagnose_calibration(rep, context),
    *_diagnose_windowed(rep, context),
    *_diagnose_bias(rep),
    *confounders,
    *_diagnose_unusable(rep),
    *_diagnose_ensemble(rep),
  ]
