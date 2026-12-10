"""Planning agent module for GRIDPROOF AI.

Invokes the LP optimizer and generates deterministic, template-based
plain-language reasoning strictly from observed numerical results.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from engine.optimizer import optimize_reduction_plan


def summarize_hourly_plan_reasons(
    plan_df: pd.DataFrame,
    max_share_per_building: float = config.MAX_SHARE_PER_BUILDING,
) -> list[dict]:
    """Generate short plain-language reasons per hour using only real plan numbers."""
    work = plan_df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"])

    reasons: list[dict] = []
    for ts_h, h_df in work.groupby("timestamp", sort=True):
        h_sorted = h_df.sort_values("planned_reduction_kwh", ascending=False)
        hour_planned = float(h_sorted["planned_reduction_kwh"].sum())
        hour_flex = float(h_sorted["max_flex_kwh"].sum())

        parts: list[str] = []
        saturated_others: list[str] = []
        for _, r in h_sorted.iterrows():
            b_id = str(r["building_id"])
            b_type = str(r["building_type"])
            planned = float(r["planned_reduction_kwh"])
            flex = float(r["max_flex_kwh"])
            penalty = float(r["comfort_penalty"])
            share_pct = (planned / hour_planned * 100.0) if hour_planned > 0 else 0.0

            if flex <= 0.0:
                parts.append(f"{b_id} ({b_type}): 0.00 kWh (excluded after failing to respond)")
            elif planned <= 0.0:
                parts.append(
                    f"{b_id} ({b_type}): 0.00 kWh of {flex:.2f} kWh flex "
                    f"(held in reserve, higher penalty {penalty:.1f})"
                )
            elif abs(planned - flex) <= 1e-2:
                parts.append(
                    f"{b_id} ({b_type}): {planned:.2f} kWh ({share_pct:.1f}% of hour, "
                    f"100% of {flex:.2f} kWh flex limit, penalty {penalty:.1f})"
                )
                saturated_others.append(b_type)
            else:
                parts.append(
                    f"{b_id} ({b_type}): {planned:.2f} kWh ({share_pct:.1f}% of hour, "
                    f"out of {flex:.2f} kWh flex, penalty {penalty:.1f})"
                )

        max_share_obs = (
            float(h_sorted["planned_reduction_kwh"].max()) / hour_planned
            if hour_planned > 0
            else 0.0
        )
        if hour_planned <= 0.0:
            cap_note = "no curtailment needed in this hour"
        elif max_share_obs <= max_share_per_building + 1e-4:
            cap_note = (
                f"kept every building within the {max_share_per_building:.0%} share cap "
                f"while prioritizing lowest comfort penalty"
            )
        else:
            cap_note = (
                f"exceeded the {max_share_per_building:.0%} share cap because remaining "
                f"buildings hit their flexibility limits ({', '.join(saturated_others) or 'none available'})"
            )

        reason = (
            f"Hour {pd.Timestamp(ts_h).strftime('%H:%M')} — Planned {hour_planned:.2f} kWh "
            f"(of {hour_flex:.2f} kWh available flex); {cap_note}. "
            + "; ".join(parts)
            + "."
        )
        reasons.append(
            {
                "timestamp": str(pd.Timestamp(ts_h)),
                "hour_label": pd.Timestamp(ts_h).strftime("%H:%M"),
                "hour_planned_kwh": round(hour_planned, 2),
                "hour_max_flex_kwh": round(hour_flex, 2),
                "reason": reason,
            }
        )
    return reasons


def create_reduction_plan(
    baseline_df: pd.DataFrame,
    requested_kwh: float,
    building_cap_overrides: dict[str, float] | None = None,
    plan_label: str = "Initial Plan",
    max_share_per_building: float | None = None,
) -> dict:
    """Optimize load reduction across buildings and produce template reasoning."""
    opt_result = optimize_reduction_plan(
        baseline_df=baseline_df,
        requested_kwh=requested_kwh,
        building_cap_overrides=building_cap_overrides,
        max_share_per_building=max_share_per_building,
    )
    plan_df = opt_result["plan_df"]

    per_building = (
        plan_df.groupby(["building_id", "building_type"], as_index=False)[
            ["baseline_kwh", "max_flex_kwh", "planned_reduction_kwh"]
        ]
        .sum()
        .sort_values("planned_reduction_kwh", ascending=False)
    )

    contrib_parts = []
    for _, row in per_building.iterrows():
        planned = float(row["planned_reduction_kwh"])
        flex = float(row["max_flex_kwh"])
        pct_of_flex = (planned / flex * 100.0) if flex > 0 else 0.0
        contrib_parts.append(
            f"{row['building_id']} ({row['building_type']}): "
            f"{planned:.2f} kWh of {flex:.2f} kWh max flex ({pct_of_flex:.1f}%)"
        )

    reasoning = (
        f"[{plan_label}] Requested {opt_result['requested_kwh']:.2f} kWh against "
        f"{opt_result['total_max_flex_kwh']:.2f} kWh available flexibility. "
        f"Planned total: {opt_result['planned_total_kwh']:.2f} kWh "
        f"(simulated comfort penalty score: {opt_result['total_comfort_cost']:.2f}). "
        f"{opt_result['status_message']} Allocation by building: "
        + "; ".join(contrib_parts)
        + "."
    )

    hourly_reasons = summarize_hourly_plan_reasons(
        plan_df=plan_df,
        max_share_per_building=(
            config.MAX_SHARE_PER_BUILDING
            if max_share_per_building is None
            else float(max_share_per_building)
        ),
    )

    return {
        **opt_result,
        "per_building_summary": per_building,
        "hourly_reasons": hourly_reasons,
        "reasoning": reasoning,
    }
