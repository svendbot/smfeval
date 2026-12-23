"""Plain-language recommendations cross-referencing report sections."""

import math

from smfeval.report.builder import Report
from smfeval.report.diagnostics import (
  ensemble_degeneracy_flagged,
  sync_risk_excess_fraction,
  sync_risk_flagged,
)


def recommendations(rep: Report) -> list[str]:
  out: list[str] = []
  sync = rep.sync
  alignment = rep.alignment
  ensemble = rep.ensemble
  cal = rep.calibration

  unusable = rep.poses.get("unusable", 0)
  if unusable:
    out.append(
      f"{unusable} of {rep.poses['matched']} matched poses have no usable "
      "belief (covariance not positive definite, or weights that do not "
      "normalize) and were not scored; the numbers describe the rest."
    )

  if sync_risk_flagged(sync):
    frac = 100.0 * sync_risk_excess_fraction(sync)
    out.append(
      f"{frac:.1f}% of pairs have sync risk > {sync['risk_threshold']:.1f}; "
      "consider cross-checking with --sync=interpolate_ref to confirm "
      "calibration findings."
    )

  traj_len = alignment.get("trajectory_length_m")
  dof = alignment.get("dof_removed", 0)
  in_sample = not rep.poses.get("held_out")
  if in_sample and traj_len and dof and traj_len < 50.0 * dof:
    out.append(
      f"{dof} DoF removed over {traj_len:.0f} m of trajectory; "
      "post-alignment residuals are biased low. Consider --n_to_align "
      "to fit on a prefix and score on the remainder."
    )

  if ensemble and ensemble_degeneracy_flagged(ensemble):
    frac = 100.0 * ensemble["degeneracy_fraction"]
    out.append(
      f"Ensemble degeneracy: {frac:.1f}% of timesteps have N_eff < N/10. "
      "Filter is approaching collapse — investigate resampling cadence."
    )

  if cal:
    p_cov = cal.get("coverage_p", float("nan"))
    cov = cal.get("coverage", float("nan"))
    nominal = cal.get("nominal_coverage", float("nan"))
    if not (math.isnan(p_cov) or math.isnan(cov) or math.isnan(nominal)):
      if p_cov < 0.05 and cov < nominal - 0.05:
        out.append(
          "Coverage significantly below nominal (binomial p < 0.05) — the "
          "filter is over-confident (claimed Σ too tight, reference "
          "falls outside the predicted intervals); widen process "
          "noise. Miscalibration is unlikely to be explained by "
          "sync error alone."
        )
      elif p_cov < 0.05 and cov > nominal + 0.05:
        out.append(
          "Coverage significantly above nominal (binomial p < 0.05) — the "
          "filter is under-confident (claimed Σ too loose); tighten "
          "process noise."
        )

  return out
