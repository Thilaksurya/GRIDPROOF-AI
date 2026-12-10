"""Optimization engine for GRIDPROOF AI.

Evaluates and selects feasible simulated load-reduction allocations per hour
using scipy.optimize.linprog while respecting:
- equal hourly target shares (requested_kwh / n_hours),
- per-building-type MAX_CURTAIL_FRACTION limits,
- MAX_SHARE_PER_BUILDING cap when other buildings have headroom, and
- comfort/cost penalty minimization.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config

# Penalty surcharge applied only to overflow above MAX_SHARE_PER_BUILDING so
# linprog keeps every building within MAX_SHARE_PER_BUILDING whenever other
# buildings still have available flexibility headroom.
_SHARE_OVERFLOW_PENALTY = 1000.0


def get_building_type(building_id: str) -> str:
    """Return canonical commercial building type for flexibility/cost lookup."""
    if building_id in config.BUILDING_TYPE_MAP:
        return config.BUILDING_TYPE_MAP[building_id]
    lowered = building_id.lower()
    if "office" in lowered:
        return "Office"
    if "retail" in lowered:
        return "Retail"
    if "food" in lowered or "restaurant" in lowered:
        return "Restaurant"
    raise KeyError(f"Unknown building type for building_id={building_id!r}")


def optimize_reduction_plan(
    baseline_df: pd.DataFrame,
    requested_kwh: float,
    max_curtail_fraction: dict[str, float] | None = None,
    comfort_cost_penalty: dict[str, float] | None = None,
    building_cap_overrides: dict[str, float] | None = None,
    max_share_per_building: float | None = None,
) -> dict:
    """Allocate requested_kwh equally across event hours and across buildings via LP.

    Each event hour targets hour_target = requested_kwh / n_hours. Within each hour,
    no building exceeds MAX_SHARE_PER_BUILDING of hour_target unless all other
    buildings have exhausted their MAX_CURTAIL_FRACTION headroom.
    """
    if requested_kwh < 0:
        raise ValueError("requested_kwh must be non-negative.")

    frac_map = max_curtail_fraction or config.MAX_CURTAIL_FRACTION
    penalty_map = comfort_cost_penalty or config.COMFORT_COST_PENALTY
    overrides = building_cap_overrides or {}
    share_cap_frac = (
        float(config.MAX_SHARE_PER_BUILDING)
        if max_share_per_building is None
        else float(max_share_per_building)
    )

    work = baseline_df.copy().reset_index(drop=True)
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    work["building_type"] = work["building_id"].map(get_building_type)

    max_fracs = work.apply(
        lambda r: float(overrides[r["building_id"]])
        if r["building_id"] in overrides
        else float(frac_map[r["building_type"]]),
        axis=1,
    )
    work["max_curtail_fraction"] = max_fracs
    work["max_flex_kwh"] = np.floor(
        np.maximum(0.0, work["baseline_kwh"].astype("float64") * max_fracs) * 10000.0 + 1e-9
    ) / 10000.0
    work["comfort_penalty"] = work["building_type"].map(penalty_map).astype("float64")
    work["planned_reduction_kwh"] = 0.0
    work["share_overflow_kwh"] = 0.0
    work["hour_target_kwh"] = 0.0

    total_max_flex = float(work["max_flex_kwh"].sum())
    if len(work) == 0:
        return {
            "plan_df": work,
            "requested_kwh": float(requested_kwh),
            "planned_total_kwh": 0.0,
            "total_max_flex_kwh": 0.0,
            "feasible": requested_kwh == 0.0,
            "status_message": "No hours or buildings provided to optimizer.",
            "total_comfort_cost": 0.0,
            "infeasible_hours": [],
        }

    unique_ts = sorted(work["timestamp"].unique())
    n_hours = len(unique_ts)
    hour_target = float(requested_kwh) / n_hours
    infeasible_hours: list[str] = []

    for ts_h in unique_ts:
        mask = work["timestamp"] == ts_h
        idx = work.index[mask]
        work.loc[idx, "hour_target_kwh"] = round(hour_target, 4)

        max_flex_vec = work.loc[idx, "max_flex_kwh"].to_numpy(dtype="float64")
        penalties = work.loc[idx, "comfort_penalty"].to_numpy(dtype="float64")
        n_b = len(idx)
        hour_max_flex = float(max_flex_vec.sum())

        if hour_target <= 1e-9:
            work.loc[idx, "planned_reduction_kwh"] = 0.0
            work.loc[idx, "share_overflow_kwh"] = 0.0
            continue

        if hour_target > hour_max_flex + 1e-6:
            infeasible_hours.append(str(pd.Timestamp(ts_h)))
            share_limit = share_cap_frac * hour_max_flex
            work.loc[idx, "planned_reduction_kwh"] = np.round(max_flex_vec, 4)
            work.loc[idx, "share_overflow_kwh"] = np.round(
                np.maximum(0.0, max_flex_vec - share_limit), 4
            )
            continue

        share_limit = share_cap_frac * hour_target
        x_ubs = np.minimum(max_flex_vec, share_limit)
        s_ubs = np.maximum(0.0, max_flex_vec - x_ubs)

        c_vec = np.concatenate([penalties, penalties + _SHARE_OVERFLOW_PENALTY])
        bounds = [(0.0, float(u)) for u in x_ubs] + [(0.0, float(u)) for u in s_ubs]
        A_eq = np.ones((1, 2 * n_b), dtype="float64")
        b_eq = np.array([min(hour_target, hour_max_flex)], dtype="float64")

        res = linprog(c=c_vec, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if not res.success:
            infeasible_hours.append(str(pd.Timestamp(ts_h)))
            work.loc[idx, "planned_reduction_kwh"] = np.round(max_flex_vec, 4)
            work.loc[idx, "share_overflow_kwh"] = np.round(
                np.maximum(0.0, max_flex_vec - share_limit), 4
            )
            continue

        x_vals = np.clip(res.x[:n_b], 0.0, x_ubs)
        s_vals = np.clip(res.x[n_b:], 0.0, s_ubs)
        planned = np.minimum(np.round(np.clip(x_vals + s_vals, 0.0, max_flex_vec), 4), max_flex_vec)

        work.loc[idx, "planned_reduction_kwh"] = planned
        work.loc[idx, "share_overflow_kwh"] = np.round(s_vals, 4)

    planned_total = float(work["planned_reduction_kwh"].sum())
    total_cost = float((work["planned_reduction_kwh"] * work["comfort_penalty"]).sum())
    feasible = len(infeasible_hours) == 0

    if requested_kwh == 0.0:
        status_message = "Zero reduction requested; no curtailment needed."
    elif feasible:
        overflow_total = float(work["share_overflow_kwh"].sum())
        if overflow_total > 1e-4:
            status_message = (
                f"Feasible plan found: allocated {planned_total:.2f} kWh equally across "
                f"{n_hours} hour(s) ({hour_target:.2f} kWh/h). Share cap "
                f"({share_cap_frac:.0%}) was relaxed by {overflow_total:.2f} kWh total "
                f"where other buildings reached 100% of their flexibility limits."
            )
        else:
            status_message = (
                f"Feasible plan found: allocated {planned_total:.2f} kWh equally across "
                f"{n_hours} hour(s) ({hour_target:.2f} kWh/h) with all buildings within "
                f"the {share_cap_frac:.0%} per-building share cap."
            )
    else:
        shortfall = max(0.0, float(requested_kwh) - planned_total)
        status_message = (
            f"INFEASIBLE REQUEST: Hourly target {hour_target:.2f} kWh/h "
            f"({requested_kwh:.2f} kWh total) exceeds available flexibility in "
            f"{len(infeasible_hours)} hour(s) ({', '.join(infeasible_hours)}). "
            f"Returning best feasible bounded plan ({planned_total:.2f} kWh total, "
            f"shortfall {shortfall:.2f} kWh)."
        )

    return {
        "plan_df": work,
        "requested_kwh": round(float(requested_kwh), 4),
        "planned_total_kwh": round(planned_total, 4),
        "total_max_flex_kwh": round(total_max_flex, 4),
        "feasible": feasible,
        "status_message": status_message,
        "total_comfort_cost": round(total_cost, 4),
        "infeasible_hours": infeasible_hours,
    }
