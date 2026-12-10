"""Building analyst agent module for GRIDPROOF AI.

Produces per-building baselines (strictly from data before event_start),
flexibility limits (from config.py assumptions), and historical data-quality
notes for the lookback period.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from engine.baseline import estimate_building_baseline
from engine.optimizer import get_building_type


def analyze_buildings(
    df: pd.DataFrame,
    event_start: pd.Timestamp | str,
    duration_hours: int,
    buildings: Iterable[str] = config.SELECTED_BUILDINGS,
) -> dict:
    """Analyze each building before event_start and return baselines, flex, and notes."""
    event_start_ts = pd.Timestamp(event_start)
    # Strict no-future-leakage slice
    prior_df = df[df["timestamp"] < event_start_ts]
    lookback_start = event_start_ts - pd.Timedelta(weeks=config.BASELINE_LOOKBACK_WEEKS)

    baseline_frames: list[pd.DataFrame] = []
    summaries: dict[str, dict] = {}

    for b_id in buildings:
        b_type = get_building_type(b_id)
        max_frac = float(config.MAX_CURTAIL_FRACTION[b_type])
        penalty = float(config.COMFORT_COST_PENALTY[b_type])

        b_base = estimate_building_baseline(
            df=prior_df,
            building_id=b_id,
            event_start=event_start_ts,
            duration_hours=duration_hours,
        )
        b_base["building_type"] = b_type
        b_base["max_curtail_fraction"] = max_frac
        b_base["max_flex_kwh"] = (b_base["baseline_kwh"] * max_frac).round(4)
        baseline_frames.append(b_base)

        lookback_hist = prior_df[
            (prior_df["building_id"] == b_id)
            & (prior_df["timestamp"] >= lookback_start)
        ]
        imputed_in_lookback = int(lookback_hist["is_imputed"].astype(bool).sum())
        invalid_in_lookback = int((~lookback_hist["is_valid_for_dr"].astype(bool)).sum())
        fallback_hours = int(b_base["fallback_used"].astype(bool).sum())
        min_weeks = int(b_base["comparable_weeks_count"].min())

        notes: list[str] = []
        if fallback_hours == 0:
            notes.append(
                f"All {duration_hours} event hours matched {min_weeks}+ valid prior "
                f"comparable-week observations."
            )
        else:
            notes.append(
                f"Used weekday/weekend fallback for {fallback_hours} of {duration_hours} "
                f"event hours due to missing/flagged prior-week slots."
            )
        if imputed_in_lookback > 0:
            notes.append(
                f"4-week lookback includes {imputed_in_lookback} short-gap (<=3h) "
                f"linearly imputed hour(s)."
            )
        if invalid_in_lookback > 0:
            notes.append(
                f"Excluded {invalid_in_lookback} flagged hour(s) (is_valid_for_dr=False) "
                f"from the 4-week lookback."
            )
        if imputed_in_lookback == 0 and invalid_in_lookback == 0:
            notes.append("4-week lookback window is 100% clean measured data.")

        total_baseline = float(b_base["baseline_kwh"].sum())
        total_flex = float(b_base["max_flex_kwh"].sum())
        total_unc = float(b_base["uncertainty_kwh"].sum())

        summaries[b_id] = {
            "building_id": b_id,
            "building_type": b_type,
            "event_baseline_kwh": round(total_baseline, 2),
            "baseline_uncertainty_kwh": round(total_unc, 2),
            "max_curtail_fraction": max_frac,
            "max_flex_kwh": round(total_flex, 2),
            "comfort_cost_penalty": penalty,
            "data_quality_notes": " ".join(notes),
        }

    baseline_df = pd.concat(baseline_frames, ignore_index=True)
    portfolio_baseline_kwh = round(float(baseline_df["baseline_kwh"].sum()), 2)
    portfolio_flex_kwh = round(float(baseline_df["max_flex_kwh"].sum()), 2)
    portfolio_uncertainty_kwh = round(float(baseline_df["uncertainty_kwh"].sum()), 2)

    return {
        "baseline_df": baseline_df,
        "building_summaries": summaries,
        "portfolio_baseline_kwh": portfolio_baseline_kwh,
        "portfolio_flex_kwh": portfolio_flex_kwh,
        "portfolio_uncertainty_kwh": portfolio_uncertainty_kwh,
    }
