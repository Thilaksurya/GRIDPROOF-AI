"""Baseline calculation engine for GRIDPROOF AI.

Estimates expected historical electricity usage baselines for commercial
buildings prior to applying any simulated reduction strategy. Strictly uses
observations before event_start (no future leakage).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


def load_processed_hourly(
    path: Path = config.PROCESSED_HOURLY_PATH,
) -> pd.DataFrame:
    """Load the processed hourly dataset with parsed local timestamps."""
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.sort_values(["building_id", "timestamp"]).reset_index(drop=True)


def estimate_building_baseline(
    df: pd.DataFrame,
    building_id: str,
    event_start: pd.Timestamp | str,
    duration_hours: int,
    lookback_weeks: int = config.BASELINE_LOOKBACK_WEEKS,
) -> pd.DataFrame:
    """Estimate hourly baseline kWh and uncertainty spread using only prior data.

    For each hour in [event_start, event_start + duration_hours), selects the
    same hour-of-week from the previous `lookback_weeks` weeks (weekday/weekend
    aware by exact 7-day offsets), excludes rows with is_valid_for_dr == False,
    and takes the median. Strictly excludes any row at or after event_start.
    """
    event_start_ts = pd.Timestamp(event_start)
    history = df[
        (df["building_id"] == building_id)
        & (df["timestamp"] < event_start_ts)
        & (df["is_valid_for_dr"].astype(bool))
    ].copy()

    if history.empty:
        raise ValueError(
            f"No valid historical data strictly before {event_start_ts} for {building_id}."
        )

    history_indexed = history.set_index("timestamp")
    rows: list[dict] = []

    for h in range(duration_hours):
        target_ts = event_start_ts + pd.Timedelta(hours=h)
        candidate_timestamps = [
            target_ts - pd.Timedelta(weeks=w)
            for w in range(1, lookback_weeks + 1)
        ]
        matched = history_indexed.loc[
            history_indexed.index.isin(candidate_timestamps), "clean_kwh"
        ].dropna()

        fallback_used = False
        if matched.empty:
            # Fallback within prior history: same hour-of-day & weekday/weekend flag
            is_wknd = target_ts.dayofweek >= 5
            prior_window_start = event_start_ts - pd.Timedelta(weeks=lookback_weeks)
            fallback = history[
                (history["timestamp"] >= prior_window_start)
                & (history["timestamp"].dt.hour == target_ts.hour)
                & ((history["timestamp"].dt.dayofweek >= 5) == is_wknd)
            ]["clean_kwh"].dropna()
            if fallback.empty:
                fallback = history[
                    (history["timestamp"].dt.hour == target_ts.hour)
                    & ((history["timestamp"].dt.dayofweek >= 5) == is_wknd)
                ]["clean_kwh"].dropna().tail(lookback_weeks)
            matched = fallback
            fallback_used = True

        if matched.empty:
            raise ValueError(
                f"Insufficient historical readings before {event_start_ts} "
                f"to estimate hour {target_ts} for {building_id}."
            )

        vals = matched.to_numpy(dtype="float64")
        median_kwh = float(np.median(vals))
        low_kwh = float(np.min(vals))
        high_kwh = float(np.max(vals))
        spread_half = float(0.5 * (high_kwh - low_kwh))

        rows.append(
            {
                "timestamp": target_ts,
                "building_id": building_id,
                "baseline_kwh": round(median_kwh, 4),
                "baseline_low_kwh": round(low_kwh, 4),
                "baseline_high_kwh": round(high_kwh, 4),
                "uncertainty_kwh": round(spread_half, 4),
                "comparable_weeks_count": int(len(vals)),
                "fallback_used": fallback_used,
            }
        )

    return pd.DataFrame(rows)


def estimate_portfolio_baseline(
    df: pd.DataFrame,
    buildings: Iterable[str] = config.SELECTED_BUILDINGS,
    event_start: pd.Timestamp | str = "2017-07-12 14:00:00",
    duration_hours: int = 3,
    lookback_weeks: int = config.BASELINE_LOOKBACK_WEEKS,
) -> pd.DataFrame:
    """Estimate baselines for all selected buildings across the event window."""
    event_start_ts = pd.Timestamp(event_start)
    # Enforce no future leakage at the portfolio boundary before any per-building call
    prior_df = df[df["timestamp"] < event_start_ts]
    frames = [
        estimate_building_baseline(
            df=prior_df,
            building_id=b,
            event_start=event_start_ts,
            duration_hours=duration_hours,
            lookback_weeks=lookback_weeks,
        )
        for b in buildings
    ]
    return pd.concat(frames, ignore_index=True)


def backtest_baseline(
    df: pd.DataFrame,
    buildings: Iterable[str] = config.SELECTED_BUILDINGS,
    duration_hours: int = 3,
    start_hour: int = 14,
    step_days: int = 7,
    lookback_weeks: int = config.BASELINE_LOOKBACK_WEEKS,
) -> dict:
    """Measure baseline prediction error (MAE, MAPE) on past valid event windows.

    Evaluates windows starting at `start_hour` spaced by `step_days` starting
    after `lookback_weeks` weeks of history, strictly using data prior to each
    window start.
    """
    selected = list(buildings)
    min_ts = df["timestamp"].min() + pd.Timedelta(weeks=lookback_weeks)
    max_ts = df["timestamp"].max() - pd.Timedelta(hours=duration_hours)

    start_date = min_ts.normalize() + pd.Timedelta(hours=start_hour)
    if start_date < min_ts:
        start_date += pd.Timedelta(days=1)

    candidate_starts = pd.date_range(
        start=start_date,
        end=max_ts,
        freq=f"{step_days}D",
    )

    building_errors: dict[str, list[tuple[float, float]]] = {b: [] for b in selected}
    portfolio_errors: list[tuple[float, float]] = []
    windows_evaluated = 0

    for window_start in candidate_starts:
        window_end = window_start + pd.Timedelta(hours=duration_hours)
        actual_slice = df[
            (df["building_id"].isin(selected))
            & (df["timestamp"] >= window_start)
            & (df["timestamp"] < window_end)
        ]
        if len(actual_slice) != len(selected) * duration_hours:
            continue
        if not actual_slice["is_valid_for_dr"].astype(bool).all():
            continue

        pred_df = estimate_portfolio_baseline(
            df=df,
            buildings=selected,
            event_start=window_start,
            duration_hours=duration_hours,
            lookback_weeks=lookback_weeks,
        )
        merged = pred_df.merge(
            actual_slice[["timestamp", "building_id", "clean_kwh"]],
            on=["timestamp", "building_id"],
            how="inner",
        )
        if len(merged) != len(selected) * duration_hours:
            continue

        windows_evaluated += 1
        for b in selected:
            sub = merged[merged["building_id"] == b]
            for _, row in sub.iterrows():
                building_errors[b].append((float(row["clean_kwh"]), float(row["baseline_kwh"])))

        port_hourly = merged.groupby("timestamp", as_index=False)[
            ["clean_kwh", "baseline_kwh"]
        ].sum()
        for _, row in port_hourly.iterrows():
            portfolio_errors.append((float(row["clean_kwh"]), float(row["baseline_kwh"])))

    def _metrics(pairs: list[tuple[float, float]]) -> dict:
        if not pairs:
            return {"mae_kwh": None, "mape_pct": None, "hours_evaluated": 0}
        actuals = np.array([p[0] for p in pairs], dtype="float64")
        preds = np.array([p[1] for p in pairs], dtype="float64")
        abs_err = np.abs(actuals - preds)
        mae = float(np.mean(abs_err))
        nonzero = actuals > 1.0
        mape = float(np.mean(abs_err[nonzero] / actuals[nonzero]) * 100.0) if nonzero.any() else None
        return {
            "mae_kwh": round(mae, 2),
            "mape_pct": round(mape, 2) if mape is not None else None,
            "hours_evaluated": int(len(pairs)),
        }

    return {
        "windows_evaluated": windows_evaluated,
        "duration_hours": duration_hours,
        "start_hour": start_hour,
        "step_days": step_days,
        "lookback_weeks": lookback_weeks,
        "portfolio": _metrics(portfolio_errors),
        "buildings": {b: _metrics(building_errors[b]) for b in selected},
    }
