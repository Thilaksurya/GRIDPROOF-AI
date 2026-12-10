"""Closed-loop orchestrator agent for GRIDPROOF AI.

Coordinates the full Understand -> Plan -> Execute (SIMULATED) -> Verify -> Recover
loop hour by hour, logging every step for UI inspection and evidence reporting.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from agents.building_analyst import analyze_buildings
from agents.planning_agent import create_reduction_plan, summarize_hourly_plan_reasons
from agents.request_agent import GridRequest, validate_grid_request
from agents.verification_agent import verify_simulation_outcome
from engine.simulator import (
    generate_delivery_efficiencies,
    simulate_hour_execution,
    simulate_rebound_window,
)


def run_closed_loop(
    df: pd.DataFrame,
    event_date: str,
    start_hour: int,
    duration_hours: int,
    requested_kwh: float,
    scenario: str = "Normal",
    seed: int = config.RANDOM_SEED,
    failed_building: str | None = None,
    enable_recovery: bool = True,
) -> dict:
    """Run the closed-loop GRIDPROOF agent across the event window hour by hour.

    Returns structured artifacts including validated request, building analysis,
    initial plan, final executed plan, simulated hourly & rebound timeseries,
    verification summary, and chronological agent_log.
    """
    agent_log: list[dict] = []

    # 1. UNDERSTAND: Validate request
    request: GridRequest = validate_grid_request(
        event_date=event_date,
        start_hour=start_hour,
        duration_hours=duration_hours,
        requested_kwh=requested_kwh,
        scenario=scenario,
        available_df=df,
    )
    agent_log.append(
        {
            "timestamp": str(request.event_start),
            "agent": "RequestAgent",
            "action": "Understand",
            "message": (
                f"Validated SIMULATED grid request for {request.event_date} "
                f"{request.start_hour:02d}:00 ({request.duration_hours}h, "
                f"{request.timezone}), target={request.requested_kwh:.2f} kWh, "
                f"scenario='{request.scenario}'."
            ),
            "numbers": {
                "requested_kwh": request.requested_kwh,
                "duration_hours": request.duration_hours,
                "start_hour": request.start_hour,
            },
        }
    )

    # 2. UNDERSTAND: Analyze buildings (strictly < event_start)
    analysis = analyze_buildings(
        df=df,
        event_start=request.event_start,
        duration_hours=request.duration_hours,
    )
    baseline_df = analysis["baseline_df"]
    agent_log.append(
        {
            "timestamp": str(request.event_start),
            "agent": "BuildingAnalyst",
            "action": "Understand",
            "message": (
                f"Estimated pre-event baselines across {len(analysis['building_summaries'])} "
                f"buildings: portfolio baseline={analysis['portfolio_baseline_kwh']:.2f} kWh "
                f"(±{analysis['portfolio_uncertainty_kwh']:.2f} kWh), "
                f"max feasible flexibility={analysis['portfolio_flex_kwh']:.2f} kWh."
            ),
            "numbers": {
                "portfolio_baseline_kwh": analysis["portfolio_baseline_kwh"],
                "portfolio_flex_kwh": analysis["portfolio_flex_kwh"],
                "portfolio_uncertainty_kwh": analysis["portfolio_uncertainty_kwh"],
            },
        }
    )

    # 3. PLAN: Initial LP optimization
    initial_plan = create_reduction_plan(
        baseline_df=baseline_df,
        requested_kwh=request.requested_kwh,
        plan_label="Initial Plan",
    )
    current_plan_df = initial_plan["plan_df"].copy()
    agent_log.append(
        {
            "timestamp": str(request.event_start),
            "agent": "PlanningAgent",
            "action": "Plan",
            "message": initial_plan["reasoning"],
            "numbers": {
                "requested_kwh": initial_plan["requested_kwh"],
                "planned_total_kwh": initial_plan["planned_total_kwh"],
                "total_max_flex_kwh": initial_plan["total_max_flex_kwh"],
                "feasible": initial_plan["feasible"],
            },
        }
    )

    # Generate seeded simulated delivery efficiencies upfront for reproducibility
    efficiencies, chosen_failed = generate_delivery_efficiencies(
        plan_df=current_plan_df,
        scenario=request.scenario,
        seed=seed,
        failed_building=failed_building,
    )

    # 4. EXECUTE -> VERIFY -> RECOVER (hour by hour)
    event_timestamps = sorted(pd.to_datetime(current_plan_df["timestamp"]).unique())
    executed_frames: list[pd.DataFrame] = []
    building_cap_overrides: dict[str, float] = {}
    cum_phys_delivered = 0.0
    cum_verified_delivered = 0.0
    cum_planned = 0.0

    for h_idx, ts_h in enumerate(event_timestamps):
        hour_plan = current_plan_df[current_plan_df["timestamp"] == ts_h].copy()
        hour_sim = simulate_hour_execution(
            hour_plan_df=hour_plan,
            historical_df=df,
            efficiencies=efficiencies,
        )
        executed_frames.append(hour_sim)

        h_planned = float(hour_sim["planned_reduction_kwh"].sum())
        h_phys_del = float(hour_sim["simulated_delivered_kwh"].sum())
        h_ver_del = float((hour_sim["baseline_kwh"] - hour_sim["simulated_actual_kwh"]).sum())
        h_hist = float(hour_sim["historical_kwh"].sum())
        h_sim_act = float(hour_sim["simulated_actual_kwh"].sum())

        cum_planned += h_planned
        cum_phys_delivered += h_phys_del
        cum_verified_delivered += h_ver_del

        agent_log.append(
            {
                "timestamp": str(ts_h),
                "agent": "Simulator",
                "action": "Execute",
                "message": (
                    f"[SIMULATED] Hour {h_idx + 1}/{len(event_timestamps)}: "
                    f"planned={h_planned:.2f} kWh, simulated delivered={h_phys_del:.2f} kWh "
                    f"(historical={h_hist:.2f} kWh -> simulated actual={h_sim_act:.2f} kWh)."
                ),
                "numbers": {
                    "hour_index": h_idx + 1,
                    "planned_kwh": round(h_planned, 2),
                    "simulated_delivered_kwh": round(h_phys_del, 2),
                    "historical_kwh": round(h_hist, 2),
                    "simulated_actual_kwh": round(h_sim_act, 2),
                },
            }
        )

        # Hourly Verification check
        h_shortfall_vs_plan = max(0.0, h_planned - h_phys_del)
        cum_shortfall_vs_req = max(0.0, request.requested_kwh - cum_phys_delivered)

        newly_failed = []
        for _, r in hour_sim.iterrows():
            if float(r["planned_reduction_kwh"]) > 0.0 and float(r["simulated_efficiency"]) == 0.0:
                b_id = str(r["building_id"])
                if b_id not in building_cap_overrides:
                    building_cap_overrides[b_id] = 0.0
                    newly_failed.append(b_id)

        fail_note = (
            f" Detected non-responding building(s): {newly_failed} (0% delivery)."
            if newly_failed
            else ""
        )
        agent_log.append(
            {
                "timestamp": str(ts_h),
                "agent": "VerificationAgent",
                "action": "Verify",
                "message": (
                    f"Hour {h_idx + 1} check: hourly shortfall vs plan={h_shortfall_vs_plan:.2f} kWh; "
                    f"cumulative simulated delivery={cum_phys_delivered:.2f}/{request.requested_kwh:.2f} kWh "
                    f"(baseline-measured={cum_verified_delivered:.2f} kWh).{fail_note}"
                ),
                "numbers": {
                    "hour_shortfall_kwh": round(h_shortfall_vs_plan, 2),
                    "cumulative_simulated_delivered_kwh": round(cum_phys_delivered, 2),
                    "cumulative_baseline_verified_kwh": round(cum_verified_delivered, 2),
                    "remaining_target_kwh": round(cum_shortfall_vs_req, 2),
                },
            }
        )

        # Recover step: re-plan remaining hours if more hours remain
        remaining_ts = event_timestamps[h_idx + 1 :]
        if enable_recovery and remaining_ts:
            remaining_base = baseline_df[baseline_df["timestamp"].isin(remaining_ts)].copy()
            replan = create_reduction_plan(
                baseline_df=remaining_base,
                requested_kwh=cum_shortfall_vs_req,
                building_cap_overrides=building_cap_overrides or None,
                plan_label=f"Recovery Re-Plan after Hour {h_idx + 1}",
            )
            replanned_df = replan["plan_df"]
            # Update current_plan_df for remaining timestamps
            keep_executed = current_plan_df[~current_plan_df["timestamp"].isin(remaining_ts)]
            current_plan_df = (
                pd.concat([keep_executed, replanned_df], ignore_index=True)
                .sort_values(["timestamp", "building_id"])
                .reset_index(drop=True)
            )
            agent_log.append(
                {
                    "timestamp": str(ts_h),
                    "agent": "PlanningAgent",
                    "action": "Recover",
                    "message": replan["reasoning"],
                    "numbers": {
                        "remaining_target_kwh": round(cum_shortfall_vs_req, 2),
                        "replanned_kwh": replan["planned_total_kwh"],
                        "remaining_max_flex_kwh": replan["total_max_flex_kwh"],
                        "excluded_buildings": list(building_cap_overrides.keys()),
                    },
                }
            )

    event_sim_df = pd.concat(executed_frames, ignore_index=True)
    rebound_df = simulate_rebound_window(
        event_sim_df=event_sim_df,
        historical_df=df,
        event_end=request.event_end,
        scenario=request.scenario,
    )

    verification = verify_simulation_outcome(
        event_sim_df=event_sim_df,
        rebound_df=rebound_df,
        requested_kwh=request.requested_kwh,
    )

    agent_log.append(
        {
            "timestamp": str(request.event_end),
            "agent": "VerificationAgent",
            "action": "Verify",
            "message": (
                f"Final Verification [{verification['status_with_confidence']}]: "
                f"verified delivery={verification['delivered_kwh']:.2f} kWh "
                f"({verification['delivery_rate'] * 100:.1f}% of {verification['requested_kwh']:.2f} kWh), "
                f"shortfall={verification['shortfall_kwh']:.2f} kWh, "
                f"rebound={verification['rebound_energy_kwh']:.2f} kWh, "
                f"net saving={verification['net_saving_kwh']:.2f} kWh. "
                f"{verification['uncertainty_assessment']}"
            ),
            "numbers": {
                "status": verification["status"],
                "delivered_kwh": verification["delivered_kwh"],
                "shortfall_kwh": verification["shortfall_kwh"],
                "delivery_rate": verification["delivery_rate"],
                "rebound_energy_kwh": verification["rebound_energy_kwh"],
                "net_saving_kwh": verification["net_saving_kwh"],
                "baseline_error_band_kwh": verification["baseline_error_band_kwh"],
            },
        }
    )

    return {
        "request": request,
        "analysis": analysis,
        "initial_plan": initial_plan,
        "final_plan_df": current_plan_df,
        "hourly_reasons": summarize_hourly_plan_reasons(current_plan_df),
        "event_sim_df": event_sim_df,
        "rebound_df": rebound_df,
        "verification": verification,
        "failed_building": chosen_failed,
        "seed": seed,
        "agent_log": agent_log,
    }
