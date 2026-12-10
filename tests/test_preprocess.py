"""Unit tests verifying processed outputs and cleaning invariants."""

from __future__ import annotations

import gc
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from engine.preprocess import clean_building_series, compute_run_lengths


class TestPreprocessOutputs(unittest.TestCase):
    """Verify data/processed/ matches raw inputs and conservative cleaning rules."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_df = pd.read_csv(
            config.RAW_ELECTRICITY_PATH,
            usecols=["timestamp", *config.SELECTED_BUILDINGS],
        )
        cls.processed_df = pd.read_csv(config.PROCESSED_HOURLY_PATH)
        cls.report = json.loads(
            config.CLEANING_REPORT_PATH.read_text(encoding="utf-8")
        )

    @classmethod
    def tearDownClass(cls) -> None:
        del cls.raw_df, cls.processed_df, cls.report
        gc.collect()

    def test_no_row_count_change(self) -> None:
        expected_per_building = len(self.raw_df)
        self.assertEqual(expected_per_building, 17544)
        self.assertEqual(
            len(self.processed_df),
            expected_per_building * len(config.SELECTED_BUILDINGS),
        )
        for building_id in config.SELECTED_BUILDINGS:
            bdf = self.processed_df[self.processed_df["building_id"] == building_id]
            self.assertEqual(len(bdf), expected_per_building)
            self.assertEqual(
                self.report["buildings"][building_id]["total_hours"],
                expected_per_building,
            )

    def test_original_kwh_equals_raw_data(self) -> None:
        for building_id in config.SELECTED_BUILDINGS:
            raw_vals = self.raw_df[building_id].to_numpy(dtype="float64")
            bdf = self.processed_df[self.processed_df["building_id"] == building_id]
            proc_orig = bdf["original_kwh"].to_numpy(dtype="float64")
            np.testing.assert_allclose(proc_orig, raw_vals, rtol=0.0, atol=0.0, equal_nan=True)

    def test_no_imputed_gap_longer_than_three_hours(self) -> None:
        imputed_rows = self.processed_df[self.processed_df["is_imputed"]]
        if not imputed_rows.empty:
            self.assertLessEqual(
                int(imputed_rows["gap_length_hours"].max()),
                config.MAX_IMPUTE_GAP_HOURS,
            )
        for building_id in config.SELECTED_BUILDINGS:
            bdf = self.processed_df[self.processed_df["building_id"] == building_id]
            imputed_runs = compute_run_lengths(bdf["is_imputed"].astype(bool))
            self.assertLessEqual(int(imputed_runs.max()), config.MAX_IMPUTE_GAP_HOURS)

    def test_is_imputed_true_only_where_imputation_happened(self) -> None:
        orig_nan = self.processed_df["original_kwh"].isna()
        clean_valid = self.processed_df["clean_kwh"].notna()
        expected_imputed = orig_nan & clean_valid
        pd.testing.assert_series_equal(
            self.processed_df["is_imputed"].astype(bool),
            expected_imputed,
            check_names=False,
        )
        # Non-imputed valid values must equal original_kwh exactly, including zeros.
        not_imputed_valid = (~self.processed_df["is_imputed"]) & clean_valid
        np.testing.assert_allclose(
            self.processed_df.loc[not_imputed_valid, "clean_kwh"].to_numpy(),
            self.processed_df.loc[not_imputed_valid, "original_kwh"].to_numpy(),
            rtol=0.0,
            atol=0.0,
        )

    def test_synthetic_long_gap_is_never_imputed(self) -> None:
        ts = pd.Series([f"2016-01-01 {h:02d}:00:00" for h in range(10)])
        # One 2h gap (indices 1..2) and one 4h gap (indices 5..8)
        raw = pd.Series([10.0, np.nan, np.nan, 16.0, 20.0, np.nan, np.nan, np.nan, np.nan, 30.0])
        bdf, summary = clean_building_series(ts, raw, "Synthetic_building")
        self.assertEqual(summary["imputed_values_count"], 2)
        self.assertEqual(summary["nan_hours_after"], 4)
        self.assertEqual(summary["longest_unfilled_gap_hours"], 4)
        self.assertTrue(bdf.loc[1:2, "is_imputed"].all())
        self.assertFalse(bdf.loc[5:8, "is_imputed"].any())
        self.assertTrue(bdf.loc[5:8, "clean_kwh"].isna().all())


if __name__ == "__main__":
    unittest.main()
