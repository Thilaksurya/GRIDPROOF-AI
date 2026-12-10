"""Verification agent module for GRIDPROOF AI.

Compares estimated baseline against SIMULATED actual load per building and for
the portfolio, judges delivery against config tolerances and the baseline
uncertainty band, and reports net savings after rebound.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


def verify_simulation_outcome(
    event_sim_df: pd.DataFrame,
    rebound_df: pd.DataFrame,
    requested_kwh: float,
    pass_tolerance: float = config.PASS_DELIVERY_TOLERANCE,
    partial_tolerance: float = config.PARTIAL_DELIVERY_TOLERANCE,
) -> dict:
    """Verify baseline vs SIMULATED actual consumption for buildings & portfolio.

    Parameters
    ----------
    event_sim_df:
        DataFrame with columns ['building_id', 'baseline_kwh', 'simulated_actual_kwh',
        'uncertainty_kwh'] (and optional 'planned_reduction_kwh', 'historical_kwh').
    rebound_df:
        DataFrame for post-event hours with 'building_id' and either
        'simulated_rebound_kwh' or ('simulated_actual_kwh', 'baseline_kwh').
    requested_kwh:
        Original portfolio reduction request in kWh.
    """
    ev = event_sim_df.copy()
    ev["verified_delivered_kwh"] = (
        ev["baseline_kwh"].astype("float64") - ev["simulated_actual_kwh"].astype("float64")
    )

    has_rebound = rebound_df is not None and not rebound_df.empty
    if has_rebound:
        rb = rebound_df.copy()
        if "simulated_rebound_kwh" not in rb.columns:
            rb["simulated_rebound_kwh"] = (
                rb["simulated_actual_kwh"].astype("float64")
                - rb["baseline_kwh"].astype("float64")
            )
        rebound_by_b = rb.groupby("building_id")["simulated_rebound_kwh"].sum().to_dict()
    else:
        rebound_by_b = {}

    building_rows: list[dict] = []
    for b_id, grp in ev.groupby("building_id", sort=False):
        b_baseline = float(grp["baseline_kwh"].sum())
        b_sim_actual = float(grp["simulated_actual_kwh"].sum())
        b_delivered = float(grp["verified_delivered_kwh"].sum())
        b_planned = (
            float(grp["planned_reduction_kwh"].sum())
            if "planned_reduction_kwh" in grp.columns
            else b_delivered
        )
        b_phys_delivered = (
            float((grp["historical_kwh"] - grp["simulated_actual_kwh"]).sum())
            if "historical_kwh" in grp.columns
            else b_delivered
        )
        b_unc = float(grp["uncertainty_kwh"].sum()) if "uncertainty_kwh" in grp.columns else 0.0
        b_rebound = float(rebound_by_b.get(b_id, 0.0))
        b_net = b_delivered - b_rebound
        b_shortfall = max(0.0, b_planned - b_delivered)
        b_rate = (b_delivered / b_planned) if b_planned > 0 else 1.0
        building_rows.append(
            {
                "building_id": str(b_id),
                "baseline_kwh": round(b_baseline, 4),
                "simulated_actual_kwh": round(b_sim_actual, 4),
                "planned_kwh": round(b_planned, 4),
                "delivered_kwh": round(b_delivered, 4),
                "simulated_physical_delivered_kwh": round(b_phys_delivered, 4),
                "shortfall_kwh": round(b_shortfall, 4),
                "delivery_rate": round(b_rate, 4),
                "rebound_energy_kwh": round(b_rebound, 4),
                "net_saving_kwh": round(b_net, 4),
                "baseline_error_band_kwh": round(b_unc, 4),
            }
        )

    per_building_df = pd.DataFrame(building_rows)

    port_baseline = float(ev["baseline_kwh"].sum())
    port_sim_actual = float(ev["simulated_actual_kwh"].sum())
    port_delivered = float(ev["verified_delivered_kwh"].sum())
    port_phys_delivered = (
        float((ev["historical_kwh"] - ev["simulated_actual_kwh"]).sum())
        if "historical_kwh" in ev.columns
        else port_delivered
    )
    port_planned = (
        float(ev["planned_reduction_kwh"].sum())
        if "planned_reduction_kwh" in ev.columns
        else float(requested_kwh)
    )
    port_rebound = float(sum(rebound_by_b.values()))
    port_net_saving = port_delivered - port_rebound
    port_shortfall = max(0.0, float(requested_kwh) - port_delivered)
    port_delivery_rate = (port_delivered / float(requested_kwh)) if requested_kwh > 0 else 1.0
    port_uncertainty = float(ev["uncertainty_kwh"].sum()) if "uncertainty_kwh" in ev.columns else 0.0

    within_baseline_error = port_shortfall <= port_uncertainty

    if port_delivery_rate >= pass_tolerance:
        status = "PASS"
    elif port_delivery_rate >= partial_tolerance:
        status = "PARTIAL"
    else:
        status = "FAIL"

    confidence_label = (
        "HIGH"
        if (port_delivered - port_uncertainty) >= float(requested_kwh)
        else "LOW"
    )
    status_with_confidence = f"{status} ({confidence_label} confidence)"

    if confidence_label == "HIGH":
        confidence_statement = (
            "The measured delivery meets the target and remains above the requested amount "
            "even after subtracting baseline uncertainty."
        )
    elif status == "PASS":
        confidence_statement = (
            "The measured delivery meets the target, but the baseline uncertainty is too large to confirm it."
        )
    elif status == "PARTIAL":
        confidence_statement = (
            "The measured delivery only partially meets the target, and the baseline uncertainty "
            "is too large to confirm the exact reduction."
        )
    else:
        confidence_statement = (
            "The measured delivery falls short of the target, and the baseline uncertainty "
            "is too large to confirm the exact reduction."
        )

    if port_shortfall <= 0.0:
        uncertainty_assessment = (
            f"Verified delivery ({port_delivered:.2f} kWh) met or exceeded the requested "
            f"{requested_kwh:.2f} kWh target (baseline error band: ±{port_uncertainty:.2f} kWh). "
            f"{confidence_statement}"
        )
    elif within_baseline_error:
        uncertainty_assessment = (
            f"Shortfall of {port_shortfall:.2f} kWh is WITHIN the baseline error band "
            f"(±{port_uncertainty:.2f} kWh), meaning the shortfall is indistinguishable from "
            f"normal baseline variation. {confidence_statement}"
        )
    else:
        uncertainty_assessment = (
            f"Shortfall of {port_shortfall:.2f} kWh EXCEEDS the baseline error band "
            f"(±{port_uncertainty:.2f} kWh), indicating a measurable delivery deficit beyond "
            f"baseline estimation noise. {confidence_statement}"
        )

    return {
        "status": status,
        "confidence_label": confidence_label,
        "status_with_confidence": status_with_confidence,
        "confidence_statement": confidence_statement,
        "requested_kwh": round(float(requested_kwh), 4),
        "planned_kwh": round(port_planned, 4),
        "delivered_kwh": round(port_delivered, 4),
        "simulated_physical_delivered_kwh": round(port_phys_delivered, 4),
        "shortfall_kwh": round(port_shortfall, 4),
        "delivery_rate": round(port_delivery_rate, 4),
        "rebound_energy_kwh": round(port_rebound, 4),
        "net_saving_kwh": round(port_net_saving, 4),
        "portfolio_baseline_kwh": round(port_baseline, 4),
        "portfolio_simulated_actual_kwh": round(port_sim_actual, 4),
        "baseline_error_band_kwh": round(port_uncertainty, 4),
        "within_baseline_error": bool(within_baseline_error),
        "uncertainty_assessment": uncertainty_assessment,
        "pass_tolerance": pass_tolerance,
        "partial_tolerance": partial_tolerance,
        "per_building": per_building_df,
    }
