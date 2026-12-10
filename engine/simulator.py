"""Simulation engine for GRIDPROOF AI.

Runs safe, offline simulations of building electricity responses using
historical data only (no connection to real electrical equipment).
Everything computed here is explicitly SIMULATED based on ASSUMPTIONS in config.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from engine.optimizer import get_building_type


def generate_delivery_efficiencies(
    plan_df: pd.DataFrame,
    scenario: str = "Normal",
    seed: int = config.RANDOM_SEED,
    failed_building: str | None = None,
) -> tuple[dict[tuple[pd.Timestamp, str], float], str | None]:
    """Generate deterministic seeded delivery efficiencies per (timestamp, building_id).

    In the 'One building fails to respond' scenario, one building (defaults to
    the building with the largest total planned reduction) delivers 0.0 (0%)
    for the entire event.
    """
    if scenario not in config.SCENARIO_OPTIONS:
        raise ValueError(
            f"Unsupported scenario {scenario!r}. Expected one of {config.SCENARIO_OPTIONS}."
        )

    rng = np.random.default_rng(seed)
    work = plan_df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"])

    chosen_failed: str | None = None
    if scenario == "One building fails to respond":
        if failed_building is not None:
            chosen_failed = failed_building
        else:
            totals = work.groupby("building_id")["planned_reduction_kwh"].sum()
            chosen_failed = str(totals.idxmax()) if not totals.empty else None

    efficiencies: dict[tuple[pd.Timestamp, str], float] = {}
    for _, row in work.sort_values(["timestamp", "building_id"]).iterrows():
        ts = pd.Timestamp(row["timestamp"])
        b_id = str(row["building_id"])
        b_type = get_building_type(b_id)
        low, high = config.DELIVERY_EFFICIENCY_RANGE[b_type]
        drawn = float(rng.uniform(low, high))
        if chosen_failed is not None and b_id == chosen_failed:
            efficiencies[(ts, b_id)] = 0.0
        else:
            efficiencies[(ts, b_id)] = round(drawn, 4)

    return efficiencies, chosen_failed


def simulate_hour_execution(
    hour_plan_df: pd.DataFrame,
    historical_df: pd.DataFrame,
    efficiencies: dict[tuple[pd.Timestamp, str], float],
) -> pd.DataFrame:
    """SIMULATE one or more event hours against real historical readings."""
    plan = hour_plan_df.copy()
    plan["timestamp"] = pd.to_datetime(plan["timestamp"])

    hist = historical_df.copy()
    hist["timestamp"] = pd.to_datetime(hist["timestamp"])

    merged = plan.merge(
        hist[["timestamp", "building_id", "clean_kwh", "original_kwh", "is_valid_for_dr"]],
        on=["timestamp", "building_id"],
        how="left",
    ).rename(columns={"clean_kwh": "historical_kwh"})

    merged["simulated_efficiency"] = [
        float(efficiencies[(pd.Timestamp(r["timestamp"]), str(r["building_id"]))])
        for _, r in merged.iterrows()
    ]
    merged["simulated_delivered_kwh"] = (
        merged["planned_reduction_kwh"].astype("float64") * merged["simulated_efficiency"]
    ).round(4)
    merged["simulated_rebound_kwh"] = 0.0
    merged["simulated_actual_kwh"] = np.maximum(
        0.0,
        merged["historical_kwh"].astype("float64") - merged["simulated_delivered_kwh"],
    ).round(4)
    merged["period_type"] = "EVENT_SIMULATED"
    merged["is_simulated"] = True
    return merged


def simulate_rebound_window(
    event_sim_df: pd.DataFrame,
    historical_df: pd.DataFrame,
    event_end: pd.Timestamp | str,
    scenario: str = "Normal",
    rebound_hours: int = config.SIMULATED_REBOUND_HOURS,
    rebound_weights: tuple[float, ...] = config.SIMULATED_REBOUND_WEIGHTS,
) -> pd.DataFrame:
    """SIMULATE post-event rebound energy returning over the next N hours."""
    if scenario not in config.SCENARIO_OPTIONS:
        raise ValueError(f"Unsupported scenario {scenario!r}.")

    event_end_ts = pd.Timestamp(event_end)
    rebound_frac = float(config.SIMULATED_REBOUND_FRACTION[scenario])

    weights = np.array(rebound_weights[:rebound_hours], dtype="float64")
    if len(weights) < rebound_hours:
        weights = np.ones(rebound_hours, dtype="float64")
    weights = weights / weights.sum()

    delivered_by_b = (
        event_sim_df.groupby("building_id")["simulated_delivered_kwh"].sum().to_dict()
    )

    hist = historical_df.copy()
    hist["timestamp"] = pd.to_datetime(hist["timestamp"])

    rebound_timestamps = [
        event_end_ts + pd.Timedelta(hours=offset) for offset in range(rebound_hours)
    ]

    rows: list[dict] = []
    for b_id, total_del in delivered_by_b.items():
        total_rebound = float(total_del) * rebound_frac
        for idx, ts in enumerate(rebound_timestamps):
            hist_row = hist[(hist["building_id"] == b_id) & (hist["timestamp"] == ts)]
            if hist_row.empty:
                continue
            h_kwh = float(hist_row.iloc[0]["clean_kwh"])
            r_kwh = round(total_rebound * float(weights[idx]), 4)
            rows.append(
                {
                    "timestamp": ts,
                    "building_id": b_id,
                    "historical_kwh": round(h_kwh, 4),
                    "baseline_kwh": round(h_kwh, 4),
                    "planned_reduction_kwh": 0.0,
                    "simulated_efficiency": np.nan,
                    "simulated_delivered_kwh": 0.0,
                    "simulated_rebound_kwh": r_kwh,
                    "simulated_actual_kwh": round(h_kwh + r_kwh, 4),
                    "period_type": "REBOUND_SIMULATED",
                    "is_simulated": True,
                }
            )

    return pd.DataFrame(rows)


def simulate_event_and_rebound(
    plan_df: pd.DataFrame,
    historical_df: pd.DataFrame,
    event_end: pd.Timestamp | str,
    scenario: str = "Normal",
    seed: int = config.RANDOM_SEED,
    failed_building: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, str | None]:
    """Run full SIMULATED execution for the event window plus post-event rebound."""
    efficiencies, chosen_failed = generate_delivery_efficiencies(
        plan_df=plan_df,
        scenario=scenario,
        seed=seed,
        failed_building=failed_building,
    )
    event_sim_df = simulate_hour_execution(plan_df, historical_df, efficiencies)
    rebound_df = simulate_rebound_window(
        event_sim_df=event_sim_df,
        historical_df=historical_df,
        event_end=event_end,
        scenario=scenario,
    )
    return event_sim_df, rebound_df, chosen_failed
