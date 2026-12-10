"""Central configuration settings and directory paths for GRIDPROOF AI.

Defines shared constants such as data paths, report paths, and safe
simulation defaults across the application.
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
REPORTS_DIR = BASE_DIR / "reports"

RAW_ELECTRICITY_PATH = RAW_DATA_DIR / "electricity.csv"
RAW_METADATA_PATH = RAW_DATA_DIR / "metadata.csv"

PROCESSED_HOURLY_PATH = PROCESSED_DATA_DIR / "selected_buildings_hourly.csv"
PROCESSED_METADATA_PATH = PROCESSED_DATA_DIR / "selected_buildings_metadata.csv"
CLEANING_REPORT_PATH = PROCESSED_DATA_DIR / "cleaning_report.json"

SELECTED_SITE_ID = "Fox"
SELECTED_TIMEZONE = "US/Mountain"
SELECTED_BUILDINGS = [
    "Fox_office_Alice",
    "Fox_retail_Manie",
    "Fox_food_Francesco",
]

MAX_IMPUTE_GAP_HOURS = 3
SUSPICIOUS_ZERO_MIN_RUN_HOURS = 3

# ---------------------------------------------------------------------------
# Reproducibility & Baseline Estimation Settings
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
BASELINE_LOOKBACK_WEEKS = 4
MIN_HISTORY_DAYS_FOR_BASELINE = 28  # 4 prior comparable weeks needed without future leakage

# ---------------------------------------------------------------------------
# Building Type Mapping & Flexibility / Cost Assumptions (ASSUMPTION - NOT MEASURED)
# ---------------------------------------------------------------------------
BUILDING_TYPE_MAP = {
    "Fox_office_Alice": "Office",
    "Fox_retail_Manie": "Retail",
    "Fox_food_Francesco": "Restaurant",
}

# ASSUMPTION: Maximum fraction of hourly baseline kWh that can be safely curtailed.
MAX_CURTAIL_FRACTION = {
    "Office": 0.22,
    "Retail": 0.15,
    "Restaurant": 0.10,
}

# ASSUMPTION: Maximum share of any single hour's planned reduction carried by one
# building when other buildings still have available flexibility headroom.
MAX_SHARE_PER_BUILDING = 0.60

# ASSUMPTION: Relative comfort/operational disruption cost per curtailed kWh.
COMFORT_COST_PENALTY = {
    "Office": 1.0,
    "Retail": 1.8,
    "Restaurant": 3.0,
}

# ---------------------------------------------------------------------------
# Simulation Assumptions (SIMULATED - NOT REAL EQUIPMENT CONTROL)
# ---------------------------------------------------------------------------
# ASSUMPTION: Simulated hourly delivery efficiency multiplier bounds per building type.
DELIVERY_EFFICIENCY_RANGE = {
    "Office": (0.88, 1.02),
    "Retail": (0.85, 1.00),
    "Restaurant": (0.82, 0.98),
}

# ASSUMPTION: Simulated post-event rebound parameters (fraction of curtailed energy
# returning over the next SIMULATED_REBOUND_HOURS hours).
SIMULATED_REBOUND_HOURS = 2
SIMULATED_REBOUND_WEIGHTS = (0.65, 0.35)
SIMULATED_REBOUND_FRACTION = {
    "Normal": 0.35,
    "One building fails to respond": 0.35,
    "High rebound": 0.75,
}

SCENARIO_OPTIONS = [
    "Normal",
    "One building fails to respond",
    "High rebound",
]

# ---------------------------------------------------------------------------
# Request & Verification Tolerances (ASSUMPTION)
# ---------------------------------------------------------------------------
MIN_EVENT_DURATION_HOURS = 1
MAX_EVENT_DURATION_HOURS = 4

# ASSUMPTION: Portfolio delivery-rate thresholds for PASS / PARTIAL / FAIL status.
PASS_DELIVERY_TOLERANCE = 0.90
PARTIAL_DELIVERY_TOLERANCE = 0.60

# ---------------------------------------------------------------------------
# Optional LLM Settings (Google Gemini API via google-genai)
# ---------------------------------------------------------------------------
GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_TIMEOUT_SECONDS = 20
