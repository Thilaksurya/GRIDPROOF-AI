"""Optional Google Gemini LLM client wrapper for GRIDPROOF AI.

Provides ONLY two strictly bounded capabilities:
1. Turning a plain-language grid request into structured JSON validated by
   agents.request_agent.validate_grid_request.
2. Explaining already-computed results and assumptions in plain language,
   verified so every number in the AI response exists in the provided data.

The LLM never calculates or invents energy numbers. If no API key is set,
the API fails/times out, or the AI invents a number, GRIDPROOF AI falls back
gracefully to deterministic template-based text.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from agents.request_agent import validate_grid_request

_NUMBER_RE = re.compile(r"(?<![A-Za-z_])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![A-Za-z_])")


def get_gemini_api_key() -> str | None:
    """Read GEMINI_API_KEY from env or Streamlit secrets without logging it."""
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key

    try:
        import streamlit as st

        secret_val = st.secrets.get("GEMINI_API_KEY", "")
        if isinstance(secret_val, str) and secret_val.strip():
            return secret_val.strip()
    except Exception:
        return None
    return None


def _create_client(api_key: str, timeout_seconds: int = config.GEMINI_TIMEOUT_SECONDS) -> Any:
    """Create a google-genai Client with configured HTTP timeout."""
    from google import genai
    from google.genai import types

    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=int(timeout_seconds * 1000)),
    )


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _collect_allowed_numbers(obj: Any, bucket: set[float]) -> None:
    """Recursively collect numeric values (and numbers inside date/time strings)."""
    if obj is None or isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        val = float(obj)
        bucket.add(val)
        return
    if isinstance(obj, str):
        for match in _NUMBER_RE.findall(obj):
            try:
                bucket.add(float(match.replace(",", "")))
            except ValueError:
                pass
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _collect_allowed_numbers(k, bucket)
            _collect_allowed_numbers(v, bucket)
        return
    if isinstance(obj, (list, tuple, set)):
        for item in obj:
            _collect_allowed_numbers(item, bucket)


def _is_number_allowed(num: float, allowed_floats: set[float]) -> bool:
    """Check whether `num` matches an allowed number (exact or rounded display)."""
    abs_num = abs(num)
    for base in allowed_floats:
        # Handle unsigned magnitudes too (e.g., ±108.98 shown as 108.98)
        for candidate in (base, abs(base)):
            if abs(num - candidate) <= 1e-6:
                return True
            for decimals in (4, 2, 1):
                if abs(num - round(candidate, decimals)) <= 1e-6:
                    return True
            if abs(candidate) >= 1.0 and abs(num - round(candidate, 0)) <= 1e-6:
                return True
            # Also handle negative/positive percentage or sign match when candidate != 0
            if abs_num > 0 and abs(abs_num - round(abs(candidate), 2)) <= 1e-6:
                return True
    return False


def verify_numbers_in_text(ai_text: str, allowed_data: Any) -> tuple[bool, list[str]]:
    """Verify every number appearing in ai_text exists in allowed_data."""
    allowed_floats: set[float] = set()
    _collect_allowed_numbers(allowed_data, allowed_floats)

    unexpected: list[str] = []
    for token in _NUMBER_RE.findall(ai_text or ""):
        cleaned = token.replace(",", "")
        try:
            num = float(cleaned)
        except ValueError:
            continue
        if not _is_number_allowed(num, allowed_floats):
            unexpected.append(token)
    return len(unexpected) == 0, unexpected


def parse_natural_language_request(
    prompt_text: str,
    available_df: pd.DataFrame | None = None,
    client: Any | None = None,
    timeout_seconds: int = config.GEMINI_TIMEOUT_SECONDS,
) -> dict:
    """Parse a plain-language grid request via Gemini JSON and validate via request_agent."""
    if not prompt_text or not prompt_text.strip():
        return {
            "ok": False,
            "no_key": False,
            "error": "Please enter a plain-language grid request.",
            "parsed": None,
            "grid_request": None,
        }

    if client is None:
        api_key = get_gemini_api_key()
        if not api_key:
            return {
                "ok": False,
                "no_key": True,
                "error": (
                    "No GEMINI_API_KEY found in environment or .streamlit/secrets.toml. "
                    "Use the manual controls below."
                ),
                "parsed": None,
                "grid_request": None,
            }
        try:
            client = _create_client(api_key=api_key, timeout_seconds=timeout_seconds)
        except Exception as exc:
            return {
                "ok": False,
                "no_key": False,
                "error": f"Could not initialize Gemini client: {type(exc).__name__}",
                "parsed": None,
                "grid_request": None,
            }

    date_bounds_note = ""
    if available_df is not None and not available_df.empty:
        ts = pd.to_datetime(available_df["timestamp"])
        min_d = (ts.min() + pd.Timedelta(days=config.MIN_HISTORY_DAYS_FOR_BASELINE)).strftime("%Y-%m-%d")
        max_d = (ts.max() - pd.Timedelta(hours=config.MAX_EVENT_DURATION_HOURS + config.SIMULATED_REBOUND_HOURS)).strftime("%Y-%m-%d")
        date_bounds_note = f"Valid dataset event dates range from {min_d} to {max_d}. "

    sys_prompt = (
        "Extract a structured simulated grid demand-response request from the user's text. "
        f"{date_bounds_note}"
        "Return ONLY valid JSON with these exact keys:\n"
        '  "event_date": string in "YYYY-MM-DD" format,\n'
        '  "start_hour": integer 0..23 (local 24-hour clock, e.g. 2 pm -> 14),\n'
        f'  "duration_hours": integer {config.MIN_EVENT_DURATION_HOURS}..{config.MAX_EVENT_DURATION_HOURS},\n'
        '  "requested_kwh": positive number (float),\n'
        f'  "scenario": exact string from {config.SCENARIO_OPTIONS} (default "Normal" if unspecified).\n'
        "Do not invent extra fields or explanatory prose."
    )

    try:
        from google.genai import types

        gen_config = types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.0,
        )
        response = client.models.generate_content(
            model=config.GEMINI_MODEL,
            contents=f"{sys_prompt}\n\nUser request: {prompt_text.strip()}",
            config=gen_config,
        )
        raw_text = getattr(response, "text", "") or ""
        parsed = json.loads(_strip_json_fences(raw_text))
    except Exception as exc:
        return {
            "ok": False,
            "no_key": False,
            "error": f"AI parsing failed ({type(exc).__name__}: {exc}). Use the manual controls below.",
            "parsed": None,
            "grid_request": None,
        }

    required_keys = {"event_date", "start_hour", "duration_hours", "requested_kwh", "scenario"}
    if not isinstance(parsed, dict) or not required_keys.issubset(parsed.keys()):
        return {
            "ok": False,
            "no_key": False,
            "error": f"AI output missed required fields {sorted(required_keys)}.",
            "parsed": parsed if isinstance(parsed, dict) else None,
            "grid_request": None,
        }

    try:
        start_hr = int(parsed["start_hour"])
        dur_hrs = int(parsed["duration_hours"])
        req_kwh = float(parsed["requested_kwh"])
        grid_req = validate_grid_request(
            event_date=str(parsed["event_date"]),
            start_hour=start_hr,
            duration_hours=dur_hrs,
            requested_kwh=req_kwh,
            scenario=str(parsed.get("scenario", "Normal")),
            available_df=available_df,
        )
    except Exception as exc:
        return {
            "ok": False,
            "no_key": False,
            "error": f"Parsed request rejected by validation: {exc}",
            "parsed": parsed,
            "grid_request": None,
        }

    return {
        "ok": True,
        "no_key": False,
        "error": None,
        "parsed": {
            "event_date": grid_req.event_date,
            "start_hour": grid_req.start_hour,
            "duration_hours": grid_req.duration_hours,
            "requested_kwh": grid_req.requested_kwh,
            "scenario": grid_req.scenario,
        },
        "grid_request": grid_req,
    }


def build_explanation_payload(run_result: dict) -> dict:
    """Build a strict numeric + assumption payload for AI explanation."""
    req = run_result["request"]
    ver = run_result["verification"]
    init_plan = run_result["initial_plan"]
    per_b = ver["per_building"]

    buildings_payload = []
    for _, r in per_b.iterrows():
        buildings_payload.append(
            {
                "building_id": str(r["building_id"]),
                "baseline_kwh": round(float(r["baseline_kwh"]), 2),
                "simulated_actual_kwh": round(float(r["simulated_actual_kwh"]), 2),
                "planned_kwh": round(float(r["planned_kwh"]), 2),
                "delivered_kwh": round(float(r["delivered_kwh"]), 2),
                "simulated_physical_delivered_kwh": round(float(r["simulated_physical_delivered_kwh"]), 2),
                "shortfall_kwh": round(float(r["shortfall_kwh"]), 2),
                "delivery_rate_pct": round(float(r["delivery_rate"]) * 100.0, 1),
                "rebound_energy_kwh": round(float(r["rebound_energy_kwh"]), 2),
                "net_saving_kwh": round(float(r["net_saving_kwh"]), 2),
            }
        )

    return {
        "event": {
            "date": req.event_date,
            "start_time_local": req.event_start.strftime("%H:%M"),
            "end_time_local": req.event_end.strftime("%H:%M"),
            "duration_hours": int(req.duration_hours),
            "timezone": req.timezone,
            "scenario_simulated": req.scenario,
            "failed_building": run_result.get("failed_building"),
        },
        "portfolio_results_simulated": {
            "status": ver["status"],
            "confidence_label": ver["confidence_label"],
            "status_with_confidence": ver["status_with_confidence"],
            "requested_kwh": round(float(ver["requested_kwh"]), 2),
            "planned_kwh": round(float(ver["planned_kwh"]), 2),
            "max_feasible_flex_kwh": round(float(init_plan["total_max_flex_kwh"]), 2),
            "portfolio_baseline_kwh": round(float(ver["portfolio_baseline_kwh"]), 2),
            "portfolio_simulated_actual_kwh": round(float(ver["portfolio_simulated_actual_kwh"]), 2),
            "delivered_vs_baseline_kwh": round(float(ver["delivered_kwh"]), 2),
            "simulated_physical_delivered_kwh": round(float(ver["simulated_physical_delivered_kwh"]), 2),
            "shortfall_kwh": round(float(ver["shortfall_kwh"]), 2),
            "delivery_rate_pct": round(float(ver["delivery_rate"]) * 100.0, 1),
            "rebound_energy_kwh": round(float(ver["rebound_energy_kwh"]), 2),
            "net_saving_kwh": round(float(ver["net_saving_kwh"]), 2),
            "baseline_error_band_kwh": round(float(ver["baseline_error_band_kwh"]), 2),
            "within_baseline_error": bool(ver["within_baseline_error"]),
        },
        "per_building_simulated": buildings_payload,
        "assumptions": {
            "max_curtail_fraction_pct": {
                k: round(v * 100.0, 1) for k, v in config.MAX_CURTAIL_FRACTION.items()
            },
            "max_share_per_building_pct": round(config.MAX_SHARE_PER_BUILDING * 100.0, 1),
            "simulated_rebound_hours": int(config.SIMULATED_REBOUND_HOURS),
            "simulated_rebound_fraction_pct": round(
                float(config.SIMULATED_REBOUND_FRACTION[req.scenario]) * 100.0, 1
            ),
            "pass_tolerance_pct": round(config.PASS_DELIVERY_TOLERANCE * 100.0, 1),
            "partial_tolerance_pct": round(config.PARTIAL_DELIVERY_TOLERANCE * 100.0, 1),
        },
    }


def generate_template_explanation(run_result: dict) -> str:
    """Produce a deterministic plain-language explanation from verified numbers."""
    req = run_result["request"]
    ver = run_result["verification"]
    failed_b = run_result.get("failed_building")

    if ver["shortfall_kwh"] <= 0.0:
        shortfall_line = (
            f"There was no shortfall (0.00 kWh) against the {ver['requested_kwh']:.2f} kWh request."
        )
    elif failed_b:
        shortfall_line = (
            f"A shortfall of {ver['shortfall_kwh']:.2f} kWh occurred because {failed_b} "
            f"simulated a 0% response under '{req.scenario}', exceeding remaining buildings' "
            f"curtailment headroom even after closed-loop recovery."
        )
    else:
        shortfall_line = (
            f"A shortfall of {ver['shortfall_kwh']:.2f} kWh occurred under '{req.scenario}' "
            f"due to simulated delivery efficiency and/or flexibility limits."
        )

    return (
        f"Requested (SIMULATED): {ver['requested_kwh']:.2f} kWh across {req.duration_hours} hours "
        f"({req.event_date} {req.event_start.strftime('%H:%M')}–{req.event_end.strftime('%H:%M')} "
        f"{req.timezone}) under '{req.scenario}'. "
        f"Delivered (SIMULATED): {ver['delivered_kwh']:.2f} kWh verified against the "
        f"{ver['portfolio_baseline_kwh']:.2f} kWh baseline ({ver['delivery_rate'] * 100:.1f}% delivery rate, "
        f"status {ver['status_with_confidence']}; {ver['simulated_physical_delivered_kwh']:.2f} kWh "
        f"simulated physical curtailment), with {ver['rebound_energy_kwh']:.2f} kWh rebound over "
        f"{config.SIMULATED_REBOUND_HOURS} hours for {ver['net_saving_kwh']:.2f} kWh net saving. "
        f"Shortfall & Cause: {shortfall_line} "
        f"Baseline Uncertainty (±{ver['baseline_error_band_kwh']:.2f} kWh): {ver['confidence_statement']}"
    )


def explain_results_with_ai(
    run_result: dict,
    client: Any | None = None,
    timeout_seconds: int = config.GEMINI_TIMEOUT_SECONDS,
) -> dict:
    """Generate a plain-language AI explanation and verify every number in it."""
    payload = build_explanation_payload(run_result)
    template_text = generate_template_explanation(run_result)

    if client is None:
        api_key = get_gemini_api_key()
        if not api_key:
            return {
                "ok": False,
                "used_ai": False,
                "no_key": True,
                "notice": (
                    "No GEMINI_API_KEY configured in environment or .streamlit/secrets.toml. "
                    "Showing deterministic template explanation."
                ),
                "explanation": template_text,
                "template_explanation": template_text,
                "unexpected_numbers": [],
                "payload": payload,
            }
        try:
            client = _create_client(api_key=api_key, timeout_seconds=timeout_seconds)
        except Exception as exc:
            return {
                "ok": False,
                "used_ai": False,
                "no_key": False,
                "notice": f"Gemini client unavailable ({type(exc).__name__}); using template explanation.",
                "explanation": template_text,
                "template_explanation": template_text,
                "unexpected_numbers": [],
                "payload": payload,
            }

    prompt = (
        "You are summarizing a SIMULATED commercial building demand-response test.\n"
        "STRICT RULES:\n"
        "- Use ONLY the numbers provided in the JSON data below. Do NOT add, calculate, estimate, or invent any other number.\n"
        "- State clearly that the event and results are SIMULATED.\n"
        "- Do NOT draw your own conclusion about whether baseline uncertainty confirms or invalidates delivery; "
        "a Python-computed uncertainty conclusion will be appended automatically after your summary.\n"
        "- Write a short, plain-language summary (3-5 sentences) covering:\n"
        "  1) What was requested,\n"
        "  2) What was delivered (including rebound and net saving),\n"
        "  3) Why any shortfall happened (or confirm zero shortfall),\n"
        "  4) The baseline error band magnitude (+/- kWh) without drawing a confirmation conclusion.\n\n"
        f"DATA JSON:\n{json.dumps(payload, indent=2)}"
    )

    try:
        from google.genai import types

        response = client.models.generate_content(
            model=config.GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.1),
        )
        ai_text = (getattr(response, "text", "") or "").strip()
        if not ai_text:
            raise ValueError("Empty response from Gemini API.")
    except Exception as exc:
        return {
            "ok": False,
            "used_ai": False,
            "no_key": False,
            "notice": f"Gemini API call failed ({type(exc).__name__}: {exc}); fell back to template explanation.",
            "explanation": template_text,
            "template_explanation": template_text,
            "unexpected_numbers": [],
            "payload": payload,
        }

    is_valid, unexpected = verify_numbers_in_text(ai_text, payload)
    if not is_valid:
        return {
            "ok": False,
            "used_ai": False,
            "no_key": False,
            "notice": (
                f"AI explanation rejected because it included number(s) not present in the "
                f"computed data ({', '.join(unexpected)}). Showing verified template explanation instead."
            ),
            "explanation": template_text,
            "template_explanation": template_text,
            "unexpected_numbers": unexpected,
            "payload": payload,
        }

    confidence_statement = run_result["verification"]["confidence_statement"]
    final_ai_text = f"{ai_text.rstrip()} {confidence_statement}"

    return {
        "ok": True,
        "used_ai": True,
        "no_key": False,
        "notice": None,
        "explanation": final_ai_text,
        "template_explanation": template_text,
        "confidence_statement": confidence_statement,
        "unexpected_numbers": [],
        "payload": payload,
    }
