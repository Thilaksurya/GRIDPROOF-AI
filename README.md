# GRIDPROOF AI

GRIDPROOF AI is an AI-powered energy intelligence prototype for commercial buildings that plans, simulates, verifies, and reports grid demand-response events using historical meter data.

## What It Does
- Analyzes historical commercial electricity consumption for three same-site buildings from the Building Data Genome Project 2 (BDG2) dataset (`Fox_office_Alice`, `Fox_retail_Manie`, `Fox_food_Francesco`, all at site `Fox`, local timezone `US/Mountain`).
- Estimates strictly pre-event baselines (4-week comparable hour-of-week median + empirical spread, with zero future leakage).
- Allocates requested load reductions across buildings and hours using linear programming (`scipy.optimize.linprog`) subject to assumed per-building-type curtailment caps and comfort penalties.
- Simulates execution and post-event rebound hour by hour inside a closed-loop **Understand → Plan → Execute (SIMULATED) → Verify → Recover** orchestrator, and generates downloadable Markdown/HTML verification evidence reports.

## How to Run
Activate or invoke the project virtual environment in `D:\GRIDPROOF-AI`:

```powershell
& "D:\GRIDPROOF-AI\.venv\Scripts\streamlit.exe" run "D:\GRIDPROOF-AI\app.py"
```

To re-run preprocessing or the test suite:

```powershell
& "D:\GRIDPROOF-AI\.venv\Scripts\python.exe" "D:\GRIDPROOF-AI\engine\preprocess.py"
& "D:\GRIDPROOF-AI\.venv\Scripts\python.exe" -m unittest discover -s "D:\GRIDPROOF-AI\tests" -v
```

## Architecture
- `config.py` — Paths, selected buildings, timezone (`US/Mountain`), fixed random seed (`42`), and all simulation/flexibility assumptions.
- `engine/preprocess.py` — Reproducible pipeline reading only `timestamp` and the 3 approved columns from `data/raw/`, filling only interior `NaN` gaps `<= 3` hours, preserving zeros, and writing `data/processed/` + `cleaning_report.json`.
- `engine/baseline.py` — Strictly pre-event (`timestamp < event_start`) 4-week median baseline estimator, uncertainty spread, and historical `backtest_baseline()`.
- `engine/optimizer.py` — `scipy.optimize.linprog` curtailment allocator with per-type flexibility limits and infeasibility reporting.
- `engine/simulator.py` — Seeded **SIMULATED** hourly delivery efficiency and post-event rebound generator (`Normal`, `One building fails to respond`, `High rebound`).
- `agents/request_agent.py` — Input validation and `GridRequest` structuring.
- `agents/building_analyst.py` — Per-building baseline, flexibility, and lookback data-quality notes.
- `agents/planning_agent.py` — LP optimizer wrapper and deterministic template-based reasoning.
- `agents/verification_agent.py` — Baseline vs simulated actual M&V metrics (`delivered_kwh`, `shortfall_kwh`, `delivery_rate`, `rebound_energy_kwh`, `net_saving_kwh`, `baseline_error_band_kwh`, `PASS`/`PARTIAL`/`FAIL`).
- `agents/orchestrator.py` — Closed-loop hour-by-hour orchestrator with automatic shortfall recovery and step logging (`agent_log`).
- `agents/llm_client.py` — Optional Google Gemini API (`google-genai`) wrapper for natural-language request parsing (validated by `request_agent.py`) and result explanation (checked so every number exists in engine outputs). Falls back to deterministic template text if `GEMINI_API_KEY` is unset or an unverified number appears.
- `app.py` — 6-tab dark-themed Streamlit dashboard (`Overview`, `Grid Request`, `Agent Run`, `Verification`, `Evidence Report`, `Assumptions & Data`).
- `tests/` — Unit tests for preprocessing, engine/agent invariants, and headless `AppTest` smoke test.

## Assumptions (Not Measured Dataset Findings)
All operational flexibility, cost, delivery, rebound, and verification thresholds in `config.py` are **ASSUMPTIONS** for safe simulation:
- `MAX_CURTAIL_FRACTION`: `Office: 22%`, `Retail: 15%`, `Restaurant: 10%` of hourly baseline.
- `COMFORT_COST_PENALTY`: `Office: 1.0`, `Retail: 1.8`, `Restaurant: 3.0` per kWh curtailed.
- `DELIVERY_EFFICIENCY_RANGE`: `Office: (0.88, 1.02)`, `Retail: (0.85, 1.00)`, `Restaurant: (0.82, 0.98)` (seeded with `RANDOM_SEED = 42`).
- `SIMULATED_REBOUND_HOURS = 2`, `SIMULATED_REBOUND_WEIGHTS = (0.65, 0.35)`, `SIMULATED_REBOUND_FRACTION`: `0.35` (`Normal` / `One building fails to respond`), `0.75` (`High rebound`).
- `PASS_DELIVERY_TOLERANCE = 0.90`, `PARTIAL_DELIVERY_TOLERANCE = 0.60`.

## Scope, Limitations & Safety Notice
- **Non-residential campus-based commercial subset:** Uses three same-site buildings (`Fox_office_Alice`, `Fox_retail_Manie`, `Fox_food_Francesco` — office, retail, and restaurant types) from a campus-based open dataset.
- **Simulated events only:** All grid demand-response events, curtailments, efficiencies, and rebounds are **SIMULATED** on historical data. No real electrical equipment is connected or controlled.
- **Timestamps:** All timestamps are preserved in local building site time (`US/Mountain`) without timezone conversion.
- **Baseline limitations:** A 4-week comparable-hour median baseline captures weekly schedules but does not model weather/temperature spikes, leading to inherent baseline uncertainty (`±error band`) especially on higher-variance restaurant loads.

## Data Source and License
- **Source repository:** [buds-lab/building-data-genome-project-2](https://github.com/buds-lab/building-data-genome-project-2) (Building Data Genome Project 2 / BDG2).
- **License (from official repository `LICENSE` file):**
  > "Attribution-ShareAlike 4.0 Unported" — Creative Commons Public License (`License Elements: Attribution, ShareAlike`, i.e., CC BY-SA 4.0).
- **Required Attribution / Citation (from official repository `README.md`):**
  > Miller, C., Kathirgamanathan, A., Picchetti, B. et al. *The Building Data Genome Project 2, energy meter data from the ASHRAE Great Energy Predictor III competition.* Sci Data 7, 368 (2020). https://doi.org/10.1038/s41597-020-00712-x
