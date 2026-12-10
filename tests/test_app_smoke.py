"""Headless Streamlit AppTest smoke test for GRIDPROOF AI."""

from __future__ import annotations

import gc
import sys
import unittest
from pathlib import Path

import streamlit as st
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class TestAppSmoke(unittest.TestCase):
    """Verify app.py renders and executes a simulated run without exceptions."""

    def test_app_loads_and_runs_agent_without_exception(self) -> None:
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60)
        at.run()
        self.assertEqual(len(at.exception), 0, msg=f"Initial load exceptions: {at.exception}")
        self.assertTrue(len(at.tabs) == 6)

        # Trigger the 'Run GRIDPROOF agent' button
        run_buttons = [b for b in at.button if b.label == "Run GRIDPROOF agent"]
        self.assertEqual(len(run_buttons), 1)
        run_buttons[0].click().run()
        self.assertEqual(len(at.exception), 0, msg=f"Button click exceptions: {at.exception}")
        self.assertTrue(any("SIMULATED run completed" in s.value for s in at.success))
        self.assertTrue(any("confidence)" in m.value for m in at.metric))

        # Trigger 'Explain with AI' with no API key (verifies graceful fallback in UI)
        ai_buttons = [b for b in at.button if b.label == "Explain with AI"]
        self.assertEqual(len(ai_buttons), 1)
        ai_buttons[0].click().run()
        self.assertEqual(len(at.exception), 0, msg=f"Explain with AI exceptions: {at.exception}")

    def tearDown(self) -> None:
        st.cache_data.clear()
        gc.collect()


if __name__ == "__main__":
    unittest.main()
