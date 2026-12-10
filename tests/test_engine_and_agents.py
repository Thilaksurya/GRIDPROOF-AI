"""Unit tests for Milestone 1: engine/ and agents/."""

from __future__ import annotations

import gc
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from agents.orchestrator import run_closed_loop
from agents.planning_agent import create_reduction_plan
from agents.request_agent import validate_grid_request
from agents.verification_agent import verify_simulation_outcome
from engine.baseline import estimate_portfolio_baseline, load_processed_hourly


class TestEngineAndAgents(unittest.TestCase):
    """Verify baseline leakage guard, LP bounds, verifier math, seeding, and recovery."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.df = load_processed_hourly()

    @classmethod
    def tearDownClass(cls) -> None:
        del cls.df
        gc.collect()

    def test_baseline_never_uses_future_data(self) -> None:
        event_start = pd.Timestamp("2017-07-12 14:00:00")
        duration = 3

        clean_base = estimate_portfolio_baseline(
            df=self.df,
            buildings=config.SELECTED_BUILDINGS,
            event_start=event_start,
            duration_hours=duration,
        )

        # Corrupt all data at or after event_start with extreme values
        poisoned = self.df.copy()
        mask_future = poisoned["timestamp"] >= event_start
        poisoned.loc[mask_future, "clean_kwh"] = 999999.0

        poisoned_base = estimate_portfolio_baseline(
            df=poisoned,
            buildings=config.SELECTED_BUILDINGS,
            event_start=event_start,
            duration_hours=duration,
        )

        pd.testing.assert_frame_equal(clean_base, poisoned_base)

    def test_planner_respects_limits_and_matches_feasible_request(self) -> None:
        event_start = pd.Timestamp("2017-07-12 14:00:00")
        base_df = estimate_portfolio_baseline(
            df=self.df,
            buildings=config.SELECTED_BUILDINGS,
            event_start=event_start,
            duration_hours=3,
        )

        # Feasible target: 50% of total portfolio flexibility
        # Compute theoretical max flex manually from config
        max_flex_sum = 0.0
        for b_id, grp in base_df.groupby("building_id"):
            b_type = config.BUILDING_TYPE_MAP[str(b_id)]
            max_flex_sum += float(grp["baseline_kwh"].sum()) * config.MAX_CURTAIL_FRACTION[b_type]

        target = round(max_flex_sum * 0.5, 2)
        plan = create_reduction_plan(base_df, requested_kwh=target)
        plan_df = plan["plan_df"]

        self.assertTrue(plan["feasible"])
        self.assertAlmostEqual(plan["planned_total_kwh"], target, places=2)
        self.assertTrue(
            (plan_df["planned_reduction_kwh"] <= plan_df["max_flex_kwh"] + 1e-6).all()
        )
        self.assertTrue((plan_df["planned_reduction_kwh"] >= -1e-9).all())

        # Infeasible target: exceeds total portfolio flexibility
        over_target = round(max_flex_sum + 500.0, 2)
        infeasible_plan = create_reduction_plan(base_df, requested_kwh=over_target)
        self.assertFalse(infeasible_plan["feasible"])
        self.assertIn("INFEASIBLE", infeasible_plan["status_message"].upper())
        self.assertLessEqual(
            infeasible_plan["planned_total_kwh"],
            infeasible_plan["total_max_flex_kwh"] + 1e-3,
        )

    def test_verifier_math_on_handmade_example(self) -> None:
        # Hand-made 2-building, 1-hour event + 1-hour rebound
        event_sim = pd.DataFrame(
            [
                {
                    "building_id": "Fox_office_Alice",
                    "baseline_kwh": 100.0,
                    "historical_kwh": 100.0,
                    "planned_reduction_kwh": 20.0,
                    "simulated_actual_kwh": 82.0,  # 18 kWh delivered
                    "uncertainty_kwh": 10.0,
                },
                {
                    "building_id": "Fox_retail_Manie",
                    "baseline_kwh": 50.0,
                    "historical_kwh": 50.0,
                    "planned_reduction_kwh": 10.0,
                    "simulated_actual_kwh": 41.0,  # 9 kWh delivered
                    "uncertainty_kwh": 5.0,
                },
            ]
        )
        rebound = pd.DataFrame(
            [
                {"building_id": "Fox_office_Alice", "simulated_rebound_kwh": 6.0},
                {"building_id": "Fox_retail_Manie", "simulated_rebound_kwh": 3.0},
            ]
        )

        # Total requested = 30.0, delivered = 27.0, shortfall = 3.0, rate = 0.90 (PASS)
        # Rebound = 9.0, net_saving = 27.0 - 9.0 = 18.0, uncertainty_band = 15.0 (within!)
        res = verify_simulation_outcome(
            event_sim_df=event_sim,
            rebound_df=rebound,
            requested_kwh=30.0,
        )
        self.assertAlmostEqual(res["delivered_kwh"], 27.0, places=4)
        self.assertAlmostEqual(res["shortfall_kwh"], 3.0, places=4)
        self.assertAlmostEqual(res["delivery_rate"], 0.90, places=4)
        self.assertAlmostEqual(res["rebound_energy_kwh"], 9.0, places=4)
        self.assertAlmostEqual(res["net_saving_kwh"], 18.0, places=4)
        self.assertAlmostEqual(res["baseline_error_band_kwh"], 15.0, places=4)
        self.assertTrue(res["within_baseline_error"])
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["confidence_label"], "LOW")
        self.assertEqual(res["status_with_confidence"], "PASS (LOW confidence)")

    def test_confidence_label_and_uncertainty_statements(self) -> None:
        def _run_case(delivered: float, err_band: float, requested: float) -> dict:
            ev = pd.DataFrame(
                [
                    {
                        "building_id": "Fox_office_Alice",
                        "baseline_kwh": 200.0,
                        "historical_kwh": 200.0,
                        "planned_reduction_kwh": requested,
                        "simulated_actual_kwh": 200.0 - delivered,
                        "uncertainty_kwh": err_band,
                    }
                ]
            )
            return verify_simulation_outcome(ev, pd.DataFrame(), requested_kwh=requested)

        # HIGH confidence: (120 - 15) >= 100
        high_res = _run_case(delivered=120.0, err_band=15.0, requested=100.0)
        self.assertEqual(high_res["status"], "PASS")
        self.assertEqual(high_res["confidence_label"], "HIGH")
        self.assertEqual(high_res["status_with_confidence"], "PASS (HIGH confidence)")
        self.assertIn("remains above the requested amount", high_res["confidence_statement"])

        # PASS (LOW confidence): (105 - 20) < 100 -> exact required sentence
        low_pass = _run_case(delivered=105.0, err_band=20.0, requested=100.0)
        self.assertEqual(low_pass["status"], "PASS")
        self.assertEqual(low_pass["confidence_label"], "LOW")
        self.assertEqual(low_pass["status_with_confidence"], "PASS (LOW confidence)")
        self.assertEqual(
            low_pass["confidence_statement"],
            "The measured delivery meets the target, but the baseline uncertainty is too large to confirm it.",
        )

        # PARTIAL (LOW confidence): wording stays accurate (does not claim target met)
        low_partial = _run_case(delivered=75.0, err_band=10.0, requested=100.0)
        self.assertEqual(low_partial["status"], "PARTIAL")
        self.assertEqual(low_partial["confidence_label"], "LOW")
        self.assertEqual(low_partial["status_with_confidence"], "PARTIAL (LOW confidence)")
        self.assertIn("partially meets", low_partial["confidence_statement"])

        # FAIL (LOW confidence): wording stays accurate (does not claim target met)
        low_fail = _run_case(delivered=40.0, err_band=10.0, requested=100.0)
        self.assertEqual(low_fail["status"], "FAIL")
        self.assertEqual(low_fail["confidence_label"], "LOW")
        self.assertEqual(low_fail["status_with_confidence"], "FAIL (LOW confidence)")
        self.assertIn("falls short", low_fail["confidence_statement"])

    def test_reproducible_with_same_seed(self) -> None:
        run1 = run_closed_loop(
            df=self.df,
            event_date="2017-07-12",
            start_hour=14,
            duration_hours=3,
            requested_kwh=120.0,
            scenario="Normal",
            seed=config.RANDOM_SEED,
        )
        run2 = run_closed_loop(
            df=self.df,
            event_date="2017-07-12",
            start_hour=14,
            duration_hours=3,
            requested_kwh=120.0,
            scenario="Normal",
            seed=config.RANDOM_SEED,
        )
        self.assertEqual(run1["verification"]["delivered_kwh"], run2["verification"]["delivered_kwh"])
        self.assertEqual(
            run1["verification"]["rebound_energy_kwh"],
            run2["verification"]["rebound_energy_kwh"],
        )
        pd.testing.assert_frame_equal(run1["final_plan_df"], run2["final_plan_df"])
        self.assertEqual(run1["agent_log"], run2["agent_log"])

    def test_recovery_improves_or_keeps_delivery_in_one_building_fails(self) -> None:
        # Target that leaves headroom on non-failing buildings (Retail + Restaurant)
        # so recovery can shift curtailed load after Office fails in Hour 1.
        no_recovery = run_closed_loop(
            df=self.df,
            event_date="2017-07-12",
            start_hour=14,
            duration_hours=3,
            requested_kwh=80.0,
            scenario="One building fails to respond",
            seed=config.RANDOM_SEED,
            enable_recovery=False,
        )
        with_recovery = run_closed_loop(
            df=self.df,
            event_date="2017-07-12",
            start_hour=14,
            duration_hours=3,
            requested_kwh=80.0,
            scenario="One building fails to respond",
            seed=config.RANDOM_SEED,
            enable_recovery=True,
        )
        self.assertGreaterEqual(
            with_recovery["verification"]["delivery_rate"],
            no_recovery["verification"]["delivery_rate"],
        )
        self.assertGreater(
            with_recovery["verification"]["simulated_physical_delivered_kwh"],
            no_recovery["verification"]["simulated_physical_delivered_kwh"],
        )

    def test_equal_hourly_target_and_share_cap_when_headroom_exists(self) -> None:
        event_start = pd.Timestamp("2017-07-12 14:00:00")
        duration = 3
        requested = 90.0  # 30.0 kWh/h: 60% cap = 18.0 kWh, others have >12 kWh headroom
        base_df = estimate_portfolio_baseline(
            df=self.df,
            buildings=config.SELECTED_BUILDINGS,
            event_start=event_start,
            duration_hours=duration,
        )
        plan = create_reduction_plan(base_df, requested_kwh=requested)
        plan_df = plan["plan_df"]

        self.assertTrue(plan["feasible"])
        hourly_totals = plan_df.groupby("timestamp")["planned_reduction_kwh"].sum()
        self.assertEqual(len(hourly_totals), duration)
        for hr_total in hourly_totals:
            self.assertAlmostEqual(float(hr_total), requested / duration, places=2)

        for _, grp in plan_df.groupby("timestamp"):
            hr_sum = float(grp["planned_reduction_kwh"].sum())
            max_allowed = config.MAX_SHARE_PER_BUILDING * hr_sum + 1e-3
            self.assertTrue((grp["planned_reduction_kwh"] <= max_allowed).all())
        self.assertAlmostEqual(float(plan_df["share_overflow_kwh"].sum()), 0.0, places=4)

    def test_recovery_respects_curtail_fraction_and_share_limits(self) -> None:
        res_normal = run_closed_loop(
            df=self.df,
            event_date="2017-07-12",
            start_hour=14,
            duration_hours=3,
            requested_kwh=90.0,
            scenario="Normal",
            seed=config.RANDOM_SEED,
        )
        fp = res_normal["final_plan_df"]
        self.assertTrue((fp["planned_reduction_kwh"] <= fp["max_flex_kwh"] + 1e-6).all())
        for _, grp in fp.groupby("timestamp"):
            hr_sum = float(grp["planned_reduction_kwh"].sum())
            if hr_sum > 0:
                self.assertTrue(
                    (grp["planned_reduction_kwh"] <= config.MAX_SHARE_PER_BUILDING * hr_sum + 1e-3).all()
                )

    def test_request_validation_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            validate_grid_request("2016-01-05", 14, 3, 100.0, "Normal", self.df)
        with self.assertRaises(ValueError):
            validate_grid_request("2017-07-12", 14, 6, 100.0, "Normal", self.df)
        with self.assertRaises(ValueError):
            validate_grid_request("2017-07-12", 14, 3, -10.0, "Normal", self.df)


if __name__ == "__main__":
    unittest.main()
