"""Reproducible preprocessing pipeline for GRIDPROOF AI.

Reads only the timestamp and approved building columns from data/raw/,
applies conservative audit-flagged cleaning (linear interpolation only for
interior NaN gaps <= 3 hours; zero readings preserved untouched), and writes
processed outputs to data/processed/ without modifying data/raw/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


def compute_run_lengths(mask: pd.Series) -> pd.Series:
    """Return contiguous run length in hours for each True element, 0 for False."""
    if not mask.any():
        return pd.Series(0, index=mask.index, dtype="int64")
    groups = (mask != mask.shift(fill_value=False)).cumsum()
    lengths = mask.groupby(groups).transform("sum")
    return lengths.where(mask, 0).astype("int64")


def clean_building_series(
    timestamps: pd.Series,
    raw_series: pd.Series,
    building_id: str,
    max_impute_gap_hours: int = config.MAX_IMPUTE_GAP_HOURS,
    suspicious_zero_min_run_hours: int = config.SUSPICIOUS_ZERO_MIN_RUN_HOURS,
) -> tuple[pd.DataFrame, dict]:
    """Clean one building's hourly series and return tidy rows plus summary metrics."""
    original_kwh = raw_series.astype("float64")
    is_nan = original_kwh.isna()
    nan_run_hours = compute_run_lengths(is_nan)

    is_zero = original_kwh == 0.0
    zero_run_hours = compute_run_lengths(is_zero)

    # Only interpolate interior gaps of length <= max_impute_gap_hours.
    interpolated = original_kwh.interpolate(method="linear", limit_area="inside")
    can_impute = is_nan & (nan_run_hours <= max_impute_gap_hours) & interpolated.notna()
    clean_kwh = original_kwh.where(~can_impute, interpolated)

    is_imputed = is_nan & clean_kwh.notna()
    imputation_method = np.where(
        is_imputed, f"linear_<={max_impute_gap_hours}h", "none"
    )
    gap_length_hours = nan_run_hours
    is_unfilled_long_gap = clean_kwh.isna()
    is_suspicious_zero_run = zero_run_hours > suspicious_zero_min_run_hours
    is_valid_for_dr = clean_kwh.notna() & (~is_suspicious_zero_run)

    building_df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "building_id": building_id,
            "original_kwh": original_kwh,
            "clean_kwh": clean_kwh,
            "is_nan": is_nan,
            "nan_run_hours": nan_run_hours,
            "is_zero": is_zero,
            "zero_run_hours": zero_run_hours,
            "is_imputed": is_imputed,
            "imputation_method": imputation_method,
            "gap_length_hours": gap_length_hours,
            "is_unfilled_long_gap": is_unfilled_long_gap,
            "is_suspicious_zero_run": is_suspicious_zero_run,
            "is_valid_for_dr": is_valid_for_dr,
        }
    )

    unfilled_nan_runs = compute_run_lengths(clean_kwh.isna())
    summary = {
        "total_hours": int(len(building_df)),
        "nan_hours_before": int(is_nan.sum()),
        "nan_hours_after": int(clean_kwh.isna().sum()),
        "imputed_values_count": int(is_imputed.sum()),
        "longest_unfilled_gap_hours": int(unfilled_nan_runs.max()),
        "zero_hours_count": int(is_zero.sum()),
        "suspicious_zero_run_hours": int(is_suspicious_zero_run.sum()),
        "valid_for_dr_hours": int(is_valid_for_dr.sum()),
        "first_timestamp": str(timestamps.iloc[0]),
        "last_timestamp": str(timestamps.iloc[-1]),
        "clean_mean_kwh": round(float(clean_kwh.mean()), 4),
        "clean_min_kwh": round(float(clean_kwh.min()), 4),
        "clean_max_kwh": round(float(clean_kwh.max()), 4),
    }
    return building_df, summary


def run_preprocessing(
    raw_electricity_path: Path = config.RAW_ELECTRICITY_PATH,
    raw_metadata_path: Path = config.RAW_METADATA_PATH,
    processed_hourly_path: Path = config.PROCESSED_HOURLY_PATH,
    processed_metadata_path: Path = config.PROCESSED_METADATA_PATH,
    cleaning_report_path: Path = config.CLEANING_REPORT_PATH,
    buildings: Iterable[str] = config.SELECTED_BUILDINGS,
    max_impute_gap_hours: int = config.MAX_IMPUTE_GAP_HOURS,
    suspicious_zero_min_run_hours: int = config.SUSPICIOUS_ZERO_MIN_RUN_HOURS,
) -> dict:
    """Read selected raw columns, clean each building series, and save processed outputs."""
    selected = list(buildings)
    usecols = ["timestamp", *selected]

    raw_df = pd.read_csv(raw_electricity_path, usecols=usecols)
    timestamps = pd.to_datetime(raw_df["timestamp"])
    if not timestamps.is_monotonic_increasing:
        order = np.argsort(timestamps.to_numpy())
        raw_df = raw_df.iloc[order].reset_index(drop=True)
        timestamps = timestamps.iloc[order].reset_index(drop=True)
    timestamp_strs = timestamps.dt.strftime("%Y-%m-%d %H:%M:%S")

    meta_df = pd.read_csv(raw_metadata_path)
    selected_meta = meta_df[meta_df["building_id"].isin(selected)].copy()
    order_map = {b: idx for idx, b in enumerate(selected)}
    selected_meta["_order"] = selected_meta["building_id"].map(order_map)
    selected_meta = selected_meta.sort_values("_order").drop(columns=["_order"]).reset_index(drop=True)

    if len(selected_meta) != len(selected):
        found = set(selected_meta["building_id"])
        missing = [b for b in selected if b not in found]
        raise ValueError(f"Missing buildings in metadata: {missing}")

    frames: list[pd.DataFrame] = []
    building_reports: dict[str, dict] = {}
    for building_id in selected:
        bdf, summary = clean_building_series(
            timestamps=timestamp_strs,
            raw_series=raw_df[building_id],
            building_id=building_id,
            max_impute_gap_hours=max_impute_gap_hours,
            suspicious_zero_min_run_hours=suspicious_zero_min_run_hours,
        )
        meta_row = selected_meta[selected_meta["building_id"] == building_id].iloc[0]
        summary_with_meta = {
            "site_id": str(meta_row["site_id"]),
            "primaryspaceusage": str(meta_row["primaryspaceusage"]),
            "sub_primaryspaceusage": str(meta_row["sub_primaryspaceusage"]),
            "sqm": float(meta_row["sqm"]),
            "timezone": str(meta_row["timezone"]),
            **summary,
        }
        frames.append(bdf)
        building_reports[building_id] = summary_with_meta

    combined_df = pd.concat(frames, ignore_index=True)

    processed_hourly_path.parent.mkdir(parents=True, exist_ok=True)
    combined_df.to_csv(processed_hourly_path, index=False)
    selected_meta.to_csv(processed_metadata_path, index=False)

    report = {
        "dataset": "Building Data Genome Project 2 (BDG2)",
        "site_id": config.SELECTED_SITE_ID,
        "timezone": config.SELECTED_TIMEZONE,
        "timestamp_note": (
            "All timestamps are preserved in local building site time "
            f"({config.SELECTED_TIMEZONE}) as naive hourly timestamps."
        ),
        "raw_sources": {
            "electricity_csv": str(raw_electricity_path),
            "metadata_csv": str(raw_metadata_path),
        },
        "outputs": {
            "selected_buildings_hourly_csv": str(processed_hourly_path),
            "selected_buildings_metadata_csv": str(processed_metadata_path),
        },
        "cleaning_policy": {
            "max_impute_gap_hours": max_impute_gap_hours,
            "imputation_method": "linear_inside_only",
            "long_gap_policy": "never_fill_leave_nan",
            "zero_reading_policy": "preserve_zeros_never_modify",
            "suspicious_zero_run_threshold_hours": suspicious_zero_min_run_hours,
        },
        "total_raw_rows": int(len(raw_df)),
        "total_processed_rows": int(len(combined_df)),
        "buildings": building_reports,
    }
    cleaning_report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    result = run_preprocessing()
    print(json.dumps(result, indent=2))
