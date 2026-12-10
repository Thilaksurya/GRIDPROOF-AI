"""Request agent module for GRIDPROOF AI.

Interprets, validates, and structures incoming grid energy-reduction requests
(date, start hour, duration hours, requested kWh, and simulation scenario).
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


@dataclass(frozen=True)
class GridRequest:
    """Validated and structured grid demand-response request (SIMULATED)."""

    event_date: str
    start_hour: int
    duration_hours: int
    requested_kwh: float
    scenario: str
    event_start: pd.Timestamp
    event_end: pd.Timestamp
    timezone: str = config.SELECTED_TIMEZONE


def validate_grid_request(
    event_date: str,
    start_hour: int,
    duration_hours: int,
    requested_kwh: float,
    scenario: str = "Normal",
    available_df: pd.DataFrame | None = None,
) -> GridRequest:
    """Validate and structure a grid reduction request.

    Rejects impossible or out-of-bounds parameters with explicit ValueError messages.
    """
    if not isinstance(start_hour, int) or isinstance(start_hour, bool):
        raise ValueError(f"start_hour must be an integer in 0..23; got {start_hour!r}.")
    if start_hour < 0 or start_hour > 23:
        raise ValueError(f"start_hour must be between 0 and 23; got {start_hour}.")

    if not isinstance(duration_hours, int) or isinstance(duration_hours, bool):
        raise ValueError(f"duration_hours must be an integer; got {duration_hours!r}.")
    if (
        duration_hours < config.MIN_EVENT_DURATION_HOURS
        or duration_hours > config.MAX_EVENT_DURATION_HOURS
    ):
        raise ValueError(
            f"duration_hours must be between {config.MIN_EVENT_DURATION_HOURS} and "
            f"{config.MAX_EVENT_DURATION_HOURS} hours; got {duration_hours}."
        )

    try:
        req_kwh = float(requested_kwh)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"requested_kwh must be numeric; got {requested_kwh!r}.") from exc

    if not math.isfinite(req_kwh) or req_kwh <= 0.0:
        raise ValueError(
            f"requested_kwh must be a finite positive number (> 0); got {requested_kwh!r}."
        )

    if scenario not in config.SCENARIO_OPTIONS:
        raise ValueError(
            f"Invalid scenario {scenario!r}. Choose one of: {config.SCENARIO_OPTIONS}."
        )

    try:
        parsed_date = pd.Timestamp(event_date).normalize()
    except Exception as exc:
        raise ValueError(f"Invalid event_date {event_date!r}: {exc}") from exc

    if pd.isna(parsed_date):
        raise ValueError(f"Invalid event_date {event_date!r}.")

    event_start = parsed_date + pd.Timedelta(hours=start_hour)
    event_end = event_start + pd.Timedelta(hours=duration_hours)

    if available_df is not None and not available_df.empty:
        ts_series = pd.to_datetime(available_df["timestamp"])
        min_ts = ts_series.min()
        max_ts = ts_series.max()
        earliest_allowed = min_ts + pd.Timedelta(days=config.MIN_HISTORY_DAYS_FOR_BASELINE)
        latest_end_allowed = max_ts - pd.Timedelta(hours=config.SIMULATED_REBOUND_HOURS) + pd.Timedelta(hours=1)

        if event_start < earliest_allowed:
            raise ValueError(
                f"Event start {event_start} is too early: at least "
                f"{config.MIN_HISTORY_DAYS_FOR_BASELINE} days of prior history "
                f"(from {min_ts}) are needed for baseline estimation."
            )
        if event_end > latest_end_allowed:
            raise ValueError(
                f"Event window {event_start}..{event_end} (plus {config.SIMULATED_REBOUND_HOURS}h "
                f"simulated rebound) exceeds available dataset end ({max_ts})."
            )

        # Ensure all event + rebound hours have valid historical rows
        rebound_end = event_end + pd.Timedelta(hours=config.SIMULATED_REBOUND_HOURS)
        window_rows = available_df[
            (ts_series >= event_start) & (ts_series < rebound_end)
        ]
        if window_rows.empty:
            raise ValueError(
                f"No dataset records found for event window {event_start}..{event_end}."
            )
        if not window_rows["is_valid_for_dr"].astype(bool).all():
            bad = window_rows.loc[~window_rows["is_valid_for_dr"].astype(bool), "building_id"].unique().tolist()
            raise ValueError(
                f"Event/rebound window contains data flagged is_valid_for_dr=False for {bad}. "
                "Choose a different date or window."
            )

    return GridRequest(
        event_date=parsed_date.strftime("%Y-%m-%d"),
        start_hour=start_hour,
        duration_hours=duration_hours,
        requested_kwh=round(req_kwh, 4),
        scenario=scenario,
        event_start=event_start,
        event_end=event_end,
        timezone=config.SELECTED_TIMEZONE,
    )
