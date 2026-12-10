"""Unit tests for the optional Google Gemini LLM wrapper (mocked & no-key)."""

from __future__ import annotations

import gc
import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from agents.llm_client import (
    build_explanation_payload,
    explain_results_with_ai,
    parse_natural_language_request,
    verify_numbers_in_text,
)
from agents.orchestrator import run_closed_loop
from engine.baseline import load_processed_hourly


class _MockModels:
    def __init__(self, text_response: str) -> None:
        self._text = text_response
        self.last_contents = ""

    def generate_content(self, **kwargs):
        self.last_contents = str(kwargs.get("contents", ""))
        return SimpleNamespace(text=self._text)


class _MockClient:
    def __init__(self, text_response: str) -> None:
        self.models = _MockModels(text_response)


class TestLLMClient(unittest.TestCase):
    """Test mocked LLM parsing, strict number verification, and no-key fallback."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.df = load_processed_hourly()
        cls.sample_run = run_closed_loop(
            df=cls.df,
            event_date="2017-07-12",
            start_hour=14,
            duration_hours=3,
            requested_kwh=180.0,
            scenario="Normal",
            seed=config.RANDOM_SEED,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        del cls.df, cls.sample_run
        gc.collect()

    def test_structured_request_parsing_with_mocked_llm(self) -> None:
        mock_json = json.dumps(
            {
                "event_date": "2017-07-12",
                "start_hour": 14,
                "duration_hours": 3,
                "requested_kwh": 150.0,
                "scenario": "One building fails to respond",
            }
        )
        res = parse_natural_language_request(
            prompt_text="Grid needs 150 kWh less on 12 July 2017 from 2 pm for 3 hours, one building may fail",
            available_df=self.df,
            client=_MockClient(mock_json),
        )
        self.assertTrue(res["ok"], msg=res.get("error"))
        self.assertEqual(res["parsed"]["event_date"], "2017-07-12")
        self.assertEqual(res["parsed"]["start_hour"], 14)
        self.assertEqual(res["parsed"]["duration_hours"], 3)
        self.assertEqual(res["parsed"]["requested_kwh"], 150.0)
        self.assertEqual(res["parsed"]["scenario"], "One building fails to respond")
        self.assertIsNotNone(res["grid_request"])

        # Out-of-range date returned by LLM must be rejected by request_agent
        bad_date_json = json.dumps(
            {
                "event_date": "2025-05-01",
                "start_hour": 14,
                "duration_hours": 3,
                "requested_kwh": 150.0,
                "scenario": "Normal",
            }
        )
        bad_res = parse_natural_language_request(
            prompt_text="Reduce 150 kWh on 2025-05-01 at 2pm for 3h",
            available_df=self.df,
            client=_MockClient(bad_date_json),
        )
        self.assertFalse(bad_res["ok"])
        self.assertIsNone(bad_res["grid_request"])
        self.assertIn("exceeds available dataset", bad_res["error"])

    def test_number_check_rejects_invented_number_and_falls_back(self) -> None:
        payload = build_explanation_payload(self.sample_run)
        bad_ai_text = (
            "In this SIMULATED event, 180.00 kWh was requested and 213.24 kWh was delivered, "
            "saving $999.99 and cutting 45.7% peak demand."
        )
        ok, unexpected = verify_numbers_in_text(bad_ai_text, payload)
        self.assertFalse(ok)
        self.assertIn("999.99", unexpected)
        self.assertIn("45.7", unexpected)

        # Full explain_results_with_ai must fall back to template when AI invents a number
        exp_res = explain_results_with_ai(
            self.sample_run,
            client=_MockClient(bad_ai_text),
        )
        self.assertFalse(exp_res["ok"])
        self.assertFalse(exp_res["used_ai"])
        self.assertIn("999.99", exp_res["notice"])
        self.assertEqual(exp_res["explanation"], exp_res["template_explanation"])

        # Valid AI text using only provided numbers must be accepted
        ver = self.sample_run["verification"]
        good_ai_text = (
            f"This SIMULATED test requested {ver['requested_kwh']:.2f} kWh over 3 hours "
            f"and verified {ver['delivered_kwh']:.2f} kWh delivered against the "
            f"{ver['portfolio_baseline_kwh']:.2f} kWh baseline, with {ver['rebound_energy_kwh']:.2f} kWh "
            f"rebound, {ver['net_saving_kwh']:.2f} kWh net saving, and {ver['shortfall_kwh']:.2f} kWh "
            f"shortfall within the {ver['baseline_error_band_kwh']:.2f} kWh baseline uncertainty band."
        )
        good_client = _MockClient(good_ai_text)
        good_res = explain_results_with_ai(
            self.sample_run,
            client=good_client,
        )
        self.assertTrue(good_res["ok"], msg=good_res.get("notice"))
        self.assertTrue(good_res["used_ai"])
        self.assertEqual(
            good_res["explanation"],
            f"{good_ai_text} {ver['confidence_statement']}",
        )
        self.assertIn(ver["confidence_statement"], good_res["template_explanation"])
        self.assertIn(
            "Do NOT draw your own conclusion about whether baseline uncertainty confirms",
            good_client.models.last_contents,
        )

    def test_works_gracefully_with_no_api_key(self) -> None:
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False), patch(
            "agents.llm_client.get_gemini_api_key", return_value=None
        ):
            parse_res = parse_natural_language_request(
                "Reduce 150 kWh on 2017-07-12 at 14:00 for 3 hours",
                available_df=self.df,
            )
            self.assertFalse(parse_res["ok"])
            self.assertTrue(parse_res["no_key"])

            exp_res = explain_results_with_ai(self.sample_run)
            self.assertFalse(exp_res["ok"])
            self.assertTrue(exp_res["no_key"])
            self.assertFalse(exp_res["used_ai"])
            self.assertIn("Requested (SIMULATED)", exp_res["explanation"])


if __name__ == "__main__":
    unittest.main()
