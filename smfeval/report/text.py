"""Render the structured report into the plain-text layout from the spec."""

import math

from smfeval.report.builder import Report
from smfeval.report.diagnostics import sync_risk_excess_fraction
from smfeval.scoring import SCORE_LABELS
from smfeval.sync.mode import SyncMode
from smfeval.sync.risk import DEFAULT_SYNC_RISK_THRESHOLD

# The z-score is ||z|| / sqrt(3) with z ~ N(0, I_3) when calibrated: a scaled
# chi_3, so its std is 0.39 and not 1.
_Z_MEAN = math.sqrt(8.0 / (3.0 * math.pi))
_Z_STD = math.sqrt(1.0 - _Z_MEAN**2)


def _fmt_int(n: int | None) -> str:
  return f"{n:,}" if n is not None else "n/a"


def _fmt_pct(x: float) -> str:
  return f"{100.0 * x:.1f}%" if not math.isnan(x) else "n/a"


def _fmt_float(x: float, prec: int = 4) -> str:
  return f"{x:.{prec}f}" if not math.isnan(x) else "n/a"


def render_report(rep: Report) -> str:
  out: list[str] = []
  out.append("=== smfeval scoring report ===")
  out.append("")
  out.append(_render_sync(rep))
  out.append(_render_alignment(rep))
  if rep.ensemble is not None:
    out.append(_render_ensemble(rep))
  out.append(_render_scores(rep))
  out.append(_render_calibration(rep))
  if rep.calibration_split:
    out.append(_render_calibration_split(rep))
  out.append(_render_diagnoses(rep))
  # Tables with key=value lines for downstream parsers go after the prose.
  if rep.rpe is not None:
    out.append(_render_rpe(rep.rpe))
  if rep.calibration_split:
    out.append(_calibration_machine_lines(rep.calibration_split))
  if rep.student_t is not None:
    out.append(_render_student_t(rep.student_t))
  return "\n".join(out)


def _render_sync(rep: Report) -> str:
  s = rep.sync
  gaps = s.get("gap_quantiles_ms", {})
  risk_q = s.get("risk_quantiles")
  mode: SyncMode = s.get("mode", SyncMode.NEAREST)
  lines = [
    "Synchronization",
    f"  Mode:                   {mode.value}",
    f"  Pairs matched:          {_fmt_int(s.get('n_matched'))} / {_fmt_int(s.get('n_total'))}",
    f"  Dropped:                {_fmt_int(s.get('n_dropped'))}",
  ]
  match mode:
    case SyncMode.NEAREST:
      lines.append(
        f"  Timestamp gap (ms):     median {_fmt_float(gaps.get('median', float('nan')), 2)},"
        f" p95 {_fmt_float(gaps.get('p95', float('nan')), 2)},"
        f" p99 {_fmt_float(gaps.get('p99', float('nan')), 2)}"
      )
      if risk_q is not None:
        lines.append(
          f"  Sync risk:              median {_fmt_float(risk_q['median'], 4)},"
          f" p95 {_fmt_float(risk_q['p95'], 4)},"
          f" p99 {_fmt_float(risk_q['p99'], 4)}"
        )
        lines.append(
          "                          (distance moved during the gap, in stated"
          " sigma)"
        )
        excess = s.get("risk_excess_count", 0)
        if excess:
          frac = 100.0 * sync_risk_excess_fraction(s)
          threshold = s.get("risk_threshold", DEFAULT_SYNC_RISK_THRESHOLD)
          lines.append(
            f"                          [warning] {excess} pairs ({frac:.1f}%) "
            f"exceed risk {threshold:.1f}"
          )
    case SyncMode.INTERPOLATE_REF:
      if risk_q is not None:
        lines.append(
          f"  Interpolation sigma (m): median {_fmt_float(risk_q['median'], 4)},"
          f" p95 {_fmt_float(risk_q['p95'], 4)},"
          f" p99 {_fmt_float(risk_q['p99'], 4)}"
        )
  lines.append("")
  return "\n".join(lines)


def _render_alignment(rep: Report) -> str:
  a = rep.alignment
  t = a.get("translation", [0.0, 0.0, 0.0])
  res = a.get("residual_quantiles", {})
  traj_len = a.get("trajectory_length_m")
  lines = [
    "Alignment",
    f"  Gauge freedom:          {a.get('gauge_freedom')}",
    f"  Mode applied:           {a.get('mode')}   ({a.get('dof_removed')} degrees of freedom)",
    f"  Fitted translation:     ({t[0]:.4f}, {t[1]:.4f}, {t[2]:.4f}) m",
  ]
  if a.get("scale", 1.0) != 1.0:
    lines.append(f"  Fitted scale:           {a['scale']:.6f}")
  lines.append(
    f"  Fit residual (m):       median {_fmt_float(res.get('p50', float('nan')))},"
    f" p95 {_fmt_float(res.get('p95', float('nan')))}"
  )
  if traj_len is not None:
    lines.append(
      f"                          fitted over {traj_len:.0f} m of trajectory"
    )
  if a.get("dof_removed"):
    held_out = rep.poses.get("held_out", 0)
    lines.append(
      "  Fitted on:              "
      + (
        f"the first {held_out} poses, which are not scored"
        if held_out
        else "the scored poses, which lowers their error slightly"
      )
    )
  lines.append("")
  return "\n".join(lines)


def _render_ensemble(rep: Report) -> str:
  e = rep.ensemble or {}
  n_eff = e.get("n_eff_quantiles", {})
  n_uniq = e.get("n_unique_quantiles", {})
  lines = [
    "Ensemble diagnostics",
    f"  Nominal N:              {e.get('n_nominal')}",
    f"  N_eff from weights:     median {_fmt_float(n_eff.get('p50', float('nan')), 0)},"
    f" p05 {_fmt_float(n_eff.get('p05', float('nan')), 0)}"
    f" p01 {_fmt_float(n_eff.get('p01', float('nan')), 0)}",
    f"  Unique particles:       median {_fmt_float(n_uniq.get('p50', float('nan')), 0)},"
    f" p05 {_fmt_float(n_uniq.get('p05', float('nan')), 0)}"
    f" p01 {_fmt_float(n_uniq.get('p01', float('nan')), 0)}",
  ]
  deg = e.get("degeneracy_fraction", 0.0)
  if deg > 0.0:
    lines.append(
      f"                          [warning] {_fmt_pct(deg)} of timesteps show "
      "degeneracy (N_eff < N/10)"
    )
  lines.append("")
  return "\n".join(lines)


_SCORE_PRECISION = 3


def _fmt_summary_line(label: str, s: dict, unit: str) -> list[str]:
  """Three-line TUM-style summary block for a single prequential score.

  The bottom line reports the Politis-White mean block length used by the
  stationary bootstrap; values much greater than 1 indicate strong
  temporal dependence in the score series.
  """
  p = _SCORE_PRECISION
  n = int(s.get("n", 0))
  ci_lvl = float(s.get("ci_level", 0.95))
  pct = int(round(ci_lvl * 100))
  unit_str = f" {unit}" if unit else ""
  head = (
    f"  {label + ':':<26}  mean {_fmt_float(s.get('mean', float('nan')), p)}{unit_str}"
    f"   [{pct}% CI {_fmt_float(s.get('ci_low', float('nan')), p)},"
    f" {_fmt_float(s.get('ci_high', float('nan')), p)}]   (n={n})"
  )
  body = (
    f"                              median {_fmt_float(s.get('median', float('nan')), p)},"
    f" std {_fmt_float(s.get('std', float('nan')), p)},"
    f" min {_fmt_float(s.get('min', float('nan')), p)},"
    f" max {_fmt_float(s.get('max', float('nan')), p)}"
  )
  ell = s.get("block_length", float("nan"))
  diag = (
    f"                              block length (Politis-White):"
    f" {_fmt_float(ell, 1)}"
  )
  return [head, body, diag]


def _render_scores(rep: Report) -> str:
  lines = ["Scores"]
  poses = rep.poses
  if poses.get("held_out") or poses.get("unusable"):
    lines.append(
      f"  Poses scored:           {poses['scored']:,} / {poses['matched']:,}"
      f"   ({poses['held_out']:,} held out for alignment,"
      f" {poses['unusable']:,} without a usable belief)"
    )
  for key, s in rep.scores.items():
    label, unit = SCORE_LABELS.get(key, (key, ""))
    lines.extend(_fmt_summary_line(label, s, unit))
  lines.append("")
  return "\n".join(lines)


def _render_calibration(rep: Report) -> str:
  c = rep.calibration
  if not c:
    return "Calibration\n  (skipped)\n"
  lines = ["Calibration"]
  p_cov = c.get("coverage_p", float("nan"))
  suffix = (
    "  [warning] possible miscalibration"
    if not math.isnan(p_cov) and p_cov < 0.05
    else ""
  )
  lines.append(
    f"  {int(c.get('nominal_coverage', 0.9) * 100)}% Mahalanobis coverage:"
    f"  {_fmt_pct(c.get('coverage', float('nan')))}     "
    f"(nominal {_fmt_pct(c.get('nominal_coverage', float('nan')))})"
  )
  lines.append(
    f"  Coverage test (binomial): p = {_fmt_float(p_cov, 3)}"
    f"  (n={_fmt_int(c.get('n_coverage'))},"
    f" effective {_fmt_float(c.get('n_eff', float('nan')), 0)}){suffix}"
  )
  z_mean = c.get("z_translation_mean", float("nan"))
  z_std = c.get("z_translation_std", float("nan"))
  if not math.isnan(z_mean):
    lines.append(
      f"  Translation z-score:    mean {_fmt_float(z_mean, 2)},"
      f" std {_fmt_float(z_std, 2)}   (calibrated: {_Z_MEAN:.2f}, {_Z_STD:.2f})"
    )
  lines.append("")
  return "\n".join(lines)


def _render_calibration_split(rep: Report) -> str:
  split = rep.calibration_split or {}
  lines = ["Mean NEES (ANEES), which is 3 for an honest covariance"]
  s = (split.get("absolute") or {}).get("translation")
  if s:
    lines.append(
      f"  absolute position:  ANEES {_fmt_float(s['anees'], 3)}"
      f" (median {_fmt_float(s.get('nees_median', float('nan')), 3)})"
      f"  accepted range [{_fmt_float(s['lo'], 2)}, {_fmt_float(s['hi'], 2)}]"
      f"  verdict: {s['verdict']}"
    )
  windowed = split.get("windowed") or []
  if windowed:
    lines.append(
      "  change in position over a time window (can only show overconfidence):"
    )
    for w in windowed:
      lines.append(
        f"    {w['window_s']:>6g} s  ANEES {_fmt_float(w['anees'], 3)}"
        f"  verdict: {w['verdict']}"
      )
  lines.append("")
  return "\n".join(lines)


def _render_rpe(rows: list[dict]) -> str:
  """Relative position error table, plus key=value lines."""
  out = ["\nRelative position error (RPE):"]
  hdr = f"  {'window_s':>9} {'n_pairs':>8} {'rmse_m':>11} {'median_m':>11}"
  out.append(hdr)
  out.append("  " + "-" * (len(hdr) - 2))
  for r in rows:
    out.append(
      f"  {r['window_s']:>9.3g} {r['n_pairs']:>8d} {r['rmse_m']:>11.6f} "
      f"{r['median_m']:>11.6f}"
    )
    # machine-readable line (stable key=value form for downstream parsers)
    out.append(
      f"  RPE_TRANS window={r['window_s']:g} n={r['n_pairs']} "
      f"rmse={r['rmse_m']:.8f} median={r['median_m']:.8f}"
    )
  if not rows:
    out.append("  (no valid relative-pose pairs at the requested windows)")
  return "\n".join(out)


def _calibration_machine_lines(split: dict) -> str:
  """Stable key=value lines for downstream parsers (printed after the report)."""
  out: list[str] = []
  for name, s in (split.get("absolute") or {}).items():
    out.append(
      f"CALIBRATION_SPLIT slice={name} dof={s['dof']} n={s['n']} "
      f"anees={s['anees']:.6f} nees_median={s['nees_median']:.6f} "
      f"chi2_lo={s['lo']:.6f} chi2_hi={s['hi']:.6f} "
      f"verdict={s['verdict']} calib_median={s['calibration_median']:.6f} "
      f"sharp_median={s['sharpness_median']:.6f}"
    )
  for w in split.get("windowed") or []:
    out.append(
      f"WINDOWED_CALIBRATION window={w['window_s']:g} n={w['n']} "
      f"anees={w['anees']:.6f} chi2_lo={w['lo']:.6f} chi2_hi={w['hi']:.6f} "
      f"verdict={w['verdict']} calib_median={w['calibration_median']:.6f} "
      f"sigma_rel_m={w['sigma_rel_m']:.6f}"
    )
  return "\n".join(out)


def _render_student_t(st: dict) -> str:
  """Student-t sweep table, plus key=value lines for downstream parsers."""
  out: list[str] = []
  g = st["gaussian_mean_neglogp"]
  out.append("\nLog score under a Student-t belief (mean, lower is better):")
  out.append(f"  {'nu':>10} {'mean -log p':>14} {'delta vs Gauss':>16}")
  out.append(f"  {'inf(Gauss)':>10} {g:>14.3f} {0.0:>16.3f}")
  for r in st["sweep"]:
    nu, t = r["nu"], r["mean_neglogp"]
    out.append(f"  {nu:>10.1f} {t:>14.3f} {t - g:>16.3f}")
    out.append(
      f"  STUDENT_T nu={nu:g} mean_neglogp={t:.6f} delta_vs_gauss={t - g:.6f}"
    )
  if st["heavy_tailed"]:
    out.append(
      "  Result: the errors are heavier-tailed than one Gaussian scale explains."
    )
  elif st["best_nu"] is not None:
    out.append(
      f"  Result: nu = {st['best_nu']:g} scores better, but one Gaussian scale "
      "explains the errors: the covariance has the wrong size, not the wrong "
      "shape."
    )
  else:
    out.append("  Result: no Student-t belief scores better than the Gaussian.")
  return "\n".join(out)


def _render_diagnoses(rep: Report) -> str:
  if not rep.diagnoses:
    return "Diagnoses\n  (none)\n"
  lines = ["Diagnoses"]
  for d in rep.diagnoses:
    mode = getattr(d.mode, "value", d.mode)
    sev = getattr(d.severity, "value", d.severity)
    lines.append(f"  [{sev}] {mode}")
    lines.append(f"      {d.explanation}")
    for sig in d.signals_triggered:
      lines.append(f"      Measured: {sig}.")
    for act in d.recommended_actions:
      lines.append(f"      Advice: {act}")
  lines.append("")
  return "\n".join(lines)
