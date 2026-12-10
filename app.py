"""Main Streamlit dashboard entry point for GRIDPROOF AI.

Provides an interactive dark-themed interface to inspect historical commercial
building electricity consumption (BDG2 Fox subset, US/Mountain local time) and
run safe, SIMULATED demand-response events with closed-loop verification.
"""

from __future__ import annotations

import datetime as dt
import html
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from agents.building_analyst import analyze_buildings
from agents.llm_client import (
    explain_results_with_ai,
    generate_template_explanation,
    get_gemini_api_key,
    parse_natural_language_request,
)
from agents.orchestrator import run_closed_loop
from engine.baseline import backtest_baseline, load_processed_hourly

st.set_page_config(
    page_title="GRIDPROOF AI — Simulated Commercial DR",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Custom Dark Theme Styling
# ---------------------------------------------------------------------------
DARK_CSS = """
<style>
.stApp {
    background: linear-gradient(180deg, #070B14 0%, #0B1120 100%);
    color: #E2E8F0;
}
.gp-hero {
    background: linear-gradient(135deg, #0F172A 0%, #16223B 100%);
    border: 1px solid #1E293B;
    border-left: 4px solid #38BDF8;
    border-radius: 12px;
    padding: 1.15rem 1.4rem;
    margin-bottom: 1rem;
}
.gp-hero h1 {
    margin: 0 0 0.35rem 0;
    font-size: 1.75rem;
    color: #F8FAFC;
}
.gp-card {
    background: #111827;
    border: 1px solid #1F2937;
    border-radius: 10px;
    padding: 1rem 1.1rem;
    margin-bottom: 0.75rem;
}
.gp-card-title {
    font-size: 0.82rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #94A3B8;
    margin-bottom: 0.3rem;
}
.gp-card-value {
    font-size: 1.45rem;
    font-weight: 700;
    color: #F8FAFC;
}
.gp-card-sub {
    font-size: 0.82rem;
    color: #94A3B8;
    margin-top: 0.2rem;
}
.gp-badge-sim {
    display: inline-block;
    background: rgba(56, 189, 248, 0.16);
    color: #38BDF8;
    border: 1px solid rgba(56, 189, 248, 0.45);
    border-radius: 999px;
    padding: 0.12rem 0.55rem;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    vertical-align: middle;
}
.gp-badge-pass {
    background: rgba(16, 185, 129, 0.18);
    color: #34D399;
    border: 1px solid rgba(16, 185, 129, 0.5);
    border-radius: 999px;
    padding: 0.18rem 0.65rem;
    font-weight: 700;
    font-size: 0.82rem;
}
.gp-badge-partial {
    background: rgba(245, 158, 11, 0.18);
    color: #FBBF24;
    border: 1px solid rgba(245, 158, 11, 0.5);
    border-radius: 999px;
    padding: 0.18rem 0.65rem;
    font-weight: 700;
    font-size: 0.82rem;
}
.gp-badge-fail {
    background: rgba(239, 68, 68, 0.18);
    color: #F87171;
    border: 1px solid rgba(239, 68, 68, 0.5);
    border-radius: 999px;
    padding: 0.18rem 0.65rem;
    font-weight: 700;
    font-size: 0.82rem;
}
.gp-log-row {
    background: #0F172A;
    border: 1px solid #1E293B;
    border-radius: 8px;
    padding: 0.75rem 1rem;
    margin-bottom: 0.55rem;
}
.gp-notice {
    background: rgba(245, 158, 11, 0.10);
    border: 1px solid rgba(245, 158, 11, 0.35);
    border-radius: 8px;
    padding: 0.75rem 1rem;
    color: #FDE68A;
    font-size: 0.9rem;
}
</style>
"""
st.markdown(DARK_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached Data Loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading processed BDG2 building data...")
def get_hourly_data() -> pd.DataFrame:
    return load_processed_hourly(config.PROCESSED_HOURLY_PATH)


@st.cache_data
def get_metadata() -> pd.DataFrame:
    return pd.read_csv(config.PROCESSED_METADATA_PATH)


@st.cache_data
def get_cleaning_report() -> dict:
    return json.loads(config.CLEANING_REPORT_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner="Running baseline backtest...")
def get_backtest_metrics(_df: pd.DataFrame) -> dict:
    return backtest_baseline(_df)


# ---------------------------------------------------------------------------
# Evidence Report Builders (Markdown & HTML)
# ---------------------------------------------------------------------------
def build_evidence_markdown(run_result: dict, backtest: dict) -> str:
    req = run_result["request"]
    ver = run_result["verification"]
    init_plan = run_result["initial_plan"]
    per_b = ver["per_building"]

    lines = [
        "# GRIDPROOF AI — Simulated Demand-Response Evidence Report",
        "",
        "> **SIMULATED OUTPUT NOTICE:** All demand-response events, curtailments, "
        "delivery efficiencies, and rebound profiles in this report are **SIMULATED** "
        "on historical BDG2 meter data. No physical electrical equipment was controlled.",
        "",
        "## 1. Event Request Summary",
        f"- **Site & Timezone:** `{config.SELECTED_SITE_ID}` (`{req.timezone}`, local time)",
        f"- **Event Window:** `{req.event_start}` to `{req.event_end}` (`{req.duration_hours}` hours)",
        f"- **Scenario (SIMULATED):** `{req.scenario}`",
        f"- **Requested Reduction:** `{ver['requested_kwh']:.2f} kWh`",
        f"- **Random Seed:** `{run_result['seed']}`",
        "",
        "## 2. What Was Promised (Optimization Plan)",
        f"- **Initial Feasibility:** `{init_plan['feasible']}` — {init_plan['status_message']}",
        f"- **Initial Promised Reduction:** `{init_plan['planned_total_kwh']:.2f} kWh` "
        f"(out of `{init_plan['total_max_flex_kwh']:.2f} kWh` portfolio max flexibility)",
        f"- **Initial Reasoning:** {init_plan['reasoning']}",
        "",
        "## 3. What Was Delivered (SIMULATED Verification vs Baseline)",
        f"- **Verification Status:** **{ver['status_with_confidence']}**",
        f"- **Portfolio Baseline (4-week prior median):** `{ver['portfolio_baseline_kwh']:.2f} kWh` "
        f"(±`{ver['baseline_error_band_kwh']:.2f} kWh` uncertainty band)",
        f"- **Portfolio Simulated Actual Load:** `{ver['portfolio_simulated_actual_kwh']:.2f} kWh`",
        f"- **Verified Delivered Reduction (Baseline - Simulated Actual):** `{ver['delivered_kwh']:.2f} kWh` "
        f"(`{ver['delivery_rate'] * 100:.1f}%` of requested)",
        f"- **Simulated Physical Curtailment (Historical - Simulated Actual):** `{ver['simulated_physical_delivered_kwh']:.2f} kWh`",
        f"- **Shortfall vs Requested:** `{ver['shortfall_kwh']:.2f} kWh`",
        f"- **Post-Event Simulated Rebound ({config.SIMULATED_REBOUND_HOURS}h):** `{ver['rebound_energy_kwh']:.2f} kWh`",
        f"- **Net Saving (Delivered - Rebound):** `{ver['net_saving_kwh']:.2f} kWh`",
        f"- **Baseline Uncertainty Assessment:** {ver['uncertainty_assessment']}",
        "",
        "### Per-Building Verification Breakdown (SIMULATED)",
        "| Building | Baseline (kWh) | Sim Actual (kWh) | Planned (kWh) | Delivered vs Base (kWh) | Shortfall (kWh) | Rebound (kWh) | Net Saving (kWh) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in per_b.iterrows():
        lines.append(
            f"| {r['building_id']} | {r['baseline_kwh']:.2f} | {r['simulated_actual_kwh']:.2f} | "
            f"{r['planned_kwh']:.2f} | {r['delivered_kwh']:.2f} | {r['shortfall_kwh']:.2f} | "
            f"{r['rebound_energy_kwh']:.2f} | {r['net_saving_kwh']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 4. What Failed / Limiting Factors & Recovery",
            f"- **Failed Building (SIMULATED Scenario):** `{run_result['failed_building'] or 'None'}`",
            f"- **Recovery Behavior:** Closed-loop controller checked hourly delivery and re-allocated "
            f"unmet target across remaining hours using buildings with remaining headroom.",
            f"- **Historical Baseline Backtest Reference ({backtest['windows_evaluated']} windows):** "
            f"Portfolio MAE = `{backtest['portfolio']['mae_kwh']} kWh`, "
            f"MAPE = `{backtest['portfolio']['mape_pct']}%`.",
            "",
            "## 5. Assumptions Used (ASSUMPTION — Not Measured Data)",
            f"- **MAX_CURTAIL_FRACTION:** `{config.MAX_CURTAIL_FRACTION}`",
            f"- **MAX_SHARE_PER_BUILDING:** `{config.MAX_SHARE_PER_BUILDING:.0%}` (when others have headroom)",
            f"- **COMFORT_COST_PENALTY:** `{config.COMFORT_COST_PENALTY}`",
            f"- **DELIVERY_EFFICIENCY_RANGE:** `{config.DELIVERY_EFFICIENCY_RANGE}`",
            f"- **SIMULATED_REBOUND_HOURS:** `{config.SIMULATED_REBOUND_HOURS}` "
            f"(weights `{config.SIMULATED_REBOUND_WEIGHTS}`)",
            f"- **SIMULATED_REBOUND_FRACTION:** `{config.SIMULATED_REBOUND_FRACTION}`",
            f"- **Verification Tolerances:** PASS >= `{config.PASS_DELIVERY_TOLERANCE * 100:.0f}%`, "
            f"PARTIAL >= `{config.PARTIAL_DELIVERY_TOLERANCE * 100:.0f}%`",
        ]
    )
    return "\n".join(lines)


def build_evidence_html(md_text: str, status: str) -> str:
    escaped = html.escape(md_text)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>GRIDPROOF AI Evidence Report ({html.escape(status)})</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
         background: #0B1120; color: #E2E8F0; max-width: 920px; margin: 2rem auto; padding: 1.5rem; }}
  .banner {{ background: #16223B; border-left: 4px solid #38BDF8; padding: 1rem; border-radius: 8px; margin-bottom: 1.2rem; }}
  pre {{ white-space: pre-wrap; background: #111827; border: 1px solid #1F2937; padding: 1.25rem; border-radius: 10px; line-height: 1.5; }}
</style>
</head>
<body>
  <div class="banner">
    <strong>GRIDPROOF AI — SIMULATED Evidence Report</strong> | Status: <strong>{html.escape(status)}</strong>
  </div>
  <pre>{escaped}</pre>
</body>
</html>"""


# ---------------------------------------------------------------------------
# Plotly Chart Helper (Dark Theme + Visible SIMULATED Tag)
# ---------------------------------------------------------------------------
def build_timeseries_chart(
    combined_ts: pd.DataFrame,
    title: str,
    event_start: pd.Timestamp,
    event_end: pd.Timestamp,
) -> go.Figure:
    fig = go.Figure()

    # Uncertainty band (baseline_low to baseline_high where available)
    if {"baseline_low_kwh", "baseline_high_kwh"}.issubset(combined_ts.columns):
        fig.add_trace(
            go.Scatter(
                x=combined_ts["timestamp"],
                y=combined_ts["baseline_high_kwh"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=combined_ts["timestamp"],
                y=combined_ts["baseline_low_kwh"],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(56, 189, 248, 0.14)",
                name="Baseline Spread (4-wk min-max)",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=combined_ts["timestamp"],
            y=combined_ts["baseline_kwh"],
            mode="lines+markers",
            name="Baseline (4-wk Median)",
            line=dict(color="#38BDF8", width=2.5, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=combined_ts["timestamp"],
            y=combined_ts["simulated_actual_kwh"],
            mode="lines+markers",
            name="Simulated Actual (SIMULATED)",
            line=dict(color="#34D399", width=3),
            marker=dict(size=6),
        )
    )
    # Drawn AFTER Simulated Actual so the dotted line stays visible on overlap
    fig.add_trace(
        go.Scatter(
            x=combined_ts["timestamp"],
            y=combined_ts["historical_kwh"],
            mode="lines+markers",
            name="Real Historical (BDG2)",
            line=dict(color="#E2E8F0", width=2.5, dash="dot"),
            marker=dict(size=7, symbol="circle-open"),
        )
    )

    # Shaded event and rebound regions
    duration_h = max(1, int(round((event_end - event_start).total_seconds() / 3600)))
    rebound_end = event_end + pd.Timedelta(hours=config.SIMULATED_REBOUND_HOURS - 1)
    event_last_hr = event_end - pd.Timedelta(hours=1)
    fig.add_vrect(
        x0=event_start - pd.Timedelta(minutes=20),
        x1=event_last_hr + pd.Timedelta(minutes=20),
        fillcolor="rgba(56, 189, 248, 0.08)",
        line_width=0,
        annotation_text="SIMULATED Event",
        annotation_position="top left",
        annotation_font=dict(size=10, color="#7DD3FC"),
    )
    fig.add_vrect(
        x0=event_end - pd.Timedelta(minutes=20),
        x1=rebound_end + pd.Timedelta(minutes=20),
        fillcolor="rgba(245, 158, 11, 0.08)",
        line_width=0,
        annotation_text="SIMULATED Rebound",
        annotation_position="top right",
        annotation_font=dict(size=10, color="#FCD34D"),
    )

    subtitle_text = (
        f"Event {event_start.strftime('%H:%M')} to {event_end.strftime('%H:%M')} "
        f"({duration_h} h) | {event_start.strftime('%Y-%m-%d')} {config.SELECTED_TIMEZONE}"
    )
    fig.update_layout(
        title=dict(
            text=(
                f"{title} [SIMULATED]<br>"
                f"<span style='font-size:12px;color:#94A3B8;'>{subtitle_text}</span>"
            ),
            x=0.0,
            xanchor="left",
            y=0.97,
            yanchor="top",
            font=dict(size=15),
        ),
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#0F172A",
        xaxis=dict(
            title=dict(text=f"Local Time ({config.SELECTED_TIMEZONE})", standoff=10),
        ),
        yaxis=dict(title="Hourly Load (kWh)"),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.28,
            xanchor="left",
            x=0.0,
            font=dict(size=11),
        ),
        margin=dict(l=50, r=20, t=70, b=130),
        height=450,
    )
    return fig


def combine_event_and_rebound_for_plot(run_result: dict) -> pd.DataFrame:
    ev = run_result["event_sim_df"][
        [
            "timestamp",
            "building_id",
            "baseline_kwh",
            "baseline_low_kwh",
            "baseline_high_kwh",
            "historical_kwh",
            "simulated_actual_kwh",
            "period_type",
        ]
    ].copy()
    rb = run_result["rebound_df"][
        [
            "timestamp",
            "building_id",
            "baseline_kwh",
            "historical_kwh",
            "simulated_actual_kwh",
            "period_type",
        ]
    ].copy()
    rb["baseline_low_kwh"] = rb["baseline_kwh"]
    rb["baseline_high_kwh"] = rb["baseline_kwh"]
    return (
        pd.concat([ev, rb], ignore_index=True)
        .sort_values(["building_id", "timestamp"])
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Load Data & Initialize Session State
# ---------------------------------------------------------------------------
hourly_df = get_hourly_data()
meta_df = get_metadata()
cleaning_report = get_cleaning_report()
backtest_metrics = get_backtest_metrics(hourly_df)

if "last_run" not in st.session_state:
    st.session_state["last_run"] = run_closed_loop(
        df=hourly_df,
        event_date="2017-07-12",
        start_hour=14,
        duration_hours=3,
        requested_kwh=180.0,
        scenario="Normal",
        seed=config.RANDOM_SEED,
    )
    st.session_state["last_error"] = None
    st.session_state["nl_parse_result"] = None
    st.session_state["ai_explanation"] = None

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="gp-hero">
      <h1>⚡ GRIDPROOF AI <span class="gp-badge-sim">SIMULATED PROTOTYPE</span></h1>
      <p style="margin:0; color:#CBD5E1;">
        AI-powered commercial building demand-response planning &amp; verification using historical BDG2 meter data
        (<strong>Fox</strong> site, <code>US/Mountain</code> local time). No physical equipment control.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

tabs = st.tabs(
    [
        "1. Overview",
        "2. Grid Request",
        "3. Agent Run",
        "4. Verification",
        "5. Evidence Report",
        "6. Assumptions & Data",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1: OVERVIEW
# ---------------------------------------------------------------------------
with tabs[0]:
    st.markdown(
        """
        <div class="gp-notice">
          <strong>Simulation &amp; Scope Notice:</strong> All grid energy-reduction events, curtailment plans,
          delivery efficiencies, and post-event rebounds shown in GRIDPROOF AI are <strong>SIMULATED</strong>
          against historical open-dataset meter readings (campus-based non-residential Office, Retail, and Restaurant
          buildings). There is no connection to real electrical equipment.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.subheader("Selected Commercial Building Portfolio (Fox Site — US/Mountain)")

    cols = st.columns(3)
    b_reports = cleaning_report["buildings"]
    for idx, b_id in enumerate(config.SELECTED_BUILDINGS):
        m_row = meta_df[meta_df["building_id"] == b_id].iloc[0]
        r_info = b_reports[b_id]
        b_type = config.BUILDING_TYPE_MAP[b_id]
        with cols[idx]:
            st.markdown(
                f"""
                <div class="gp-card">
                  <div class="gp-card-title">{html.escape(b_type)} ({html.escape(str(m_row['sub_primaryspaceusage']))})</div>
                  <div class="gp-card-value" style="font-size:1.15rem;">{html.escape(b_id)}</div>
                  <div class="gp-card-sub">
                    <strong>Area:</strong> {float(m_row['sqm']):,.1f} m²<br/>
                    <strong>Mean Load:</strong> {r_info['clean_mean_kwh']:.1f} kWh/h<br/>
                    <strong>Total Hours:</strong> {r_info['total_hours']:,} h<br/>
                    <strong>NaN Before → After:</strong> {r_info['nan_hours_before']} → {r_info['nan_hours_after']}
                    (imputed: {r_info['imputed_values_count']})<br/>
                    <strong>Zero Hours / Flagged Runs:</strong> {r_info['zero_hours_count']} / {r_info['suspicious_zero_run_hours']}<br/>
                    <strong>Valid DR Hours:</strong> {r_info['valid_for_dr_hours']:,}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### How the Closed-Loop Simulation Works")
    st.write(
        "1. **Understand** — `RequestAgent` validates the event window and `BuildingAnalyst` computes a 4-week "
        "comparable-hour median baseline (strictly before `event_start`, no future leakage).\n"
        "2. **Plan** — `PlanningAgent` calls `scipy.optimize.linprog` to allocate the reduction target at minimum "
        "assumed comfort cost within per-building-type curtailment caps.\n"
        "3. **Execute (SIMULATED)** — `Simulator` applies seeded delivery efficiency and post-event rebound on historical readings.\n"
        "4. **Verify & Recover** — After each simulated hour, `VerificationAgent` measures delivery shortfall and "
        "`PlanningAgent` re-optimizes remaining hours using buildings with remaining headroom."
    )

# ---------------------------------------------------------------------------
# TAB 2: GRID REQUEST
# ---------------------------------------------------------------------------
with tabs[1]:
    st.subheader("Optional Natural-Language Grid Request (AI Parser)")
    has_api_key = bool(get_gemini_api_key())
    if not has_api_key:
        st.info(
            "No GEMINI_API_KEY configured in environment or .streamlit/secrets.toml. "
            "AI parsing is unavailable, and all manual controls and template explanations work fully."
        )

    nl_prompt = st.text_input(
        "Describe a grid event in plain English",
        value="",
        placeholder="Grid needs 150 kWh less on 12 July 2017 from 2 pm for 3 hours, one building may fail",
    )
    if st.button("Parse request with AI"):
        st.session_state["nl_parse_result"] = parse_natural_language_request(
            prompt_text=nl_prompt,
            available_df=hourly_df,
        )

    nl_res = st.session_state.get("nl_parse_result")
    if nl_res is not None:
        if nl_res["ok"]:
            st.success("Parsed and validated request. Confirm values below before running:")
            st.json(nl_res["parsed"])
            if st.button("Confirm & Run Parsed Request", type="primary"):
                p = nl_res["parsed"]
                new_run = run_closed_loop(
                    df=hourly_df,
                    event_date=p["event_date"],
                    start_hour=int(p["start_hour"]),
                    duration_hours=int(p["duration_hours"]),
                    requested_kwh=float(p["requested_kwh"]),
                    scenario=p["scenario"],
                    seed=config.RANDOM_SEED,
                )
                st.session_state["last_run"] = new_run
                st.session_state["last_error"] = None
                st.session_state["ai_explanation"] = None
                v = new_run["verification"]
                st.success(
                    f"SIMULATED run completed [{v['status_with_confidence']}]: Delivered {v['delivered_kwh']:.2f} kWh "
                    f"of {v['requested_kwh']:.2f} kWh requested ({v['delivery_rate']*100:.1f}%). "
                    "View results in Tabs 3, 4, and 5."
                )
        else:
            st.warning(nl_res["error"])

    st.divider()
    st.subheader("Configure Simulated Grid Event (Manual Controls)")
    st.caption("All timestamps are local US/Mountain time. Default values target a peak summer afternoon.")

    min_valid_date = (
        hourly_df["timestamp"].min() + pd.Timedelta(days=config.MIN_HISTORY_DAYS_FOR_BASELINE)
    ).date()
    max_valid_date = (
        hourly_df["timestamp"].max() - pd.Timedelta(hours=config.MAX_EVENT_DURATION_HOURS + config.SIMULATED_REBOUND_HOURS)
    ).date()

    c1, c2, c3 = st.columns(3)
    with c1:
        selected_date = st.date_input(
            "Event Date (US/Mountain)",
            value=dt.date(2017, 7, 12),
            min_value=min_valid_date,
            max_value=max_valid_date,
        )
    with c2:
        selected_hour = st.slider("Start Hour (0–23 local time)", min_value=0, max_value=23, value=14)
    with c3:
        selected_duration = st.slider(
            "Duration (hours)",
            min_value=config.MIN_EVENT_DURATION_HOURS,
            max_value=config.MAX_EVENT_DURATION_HOURS,
            value=3,
        )

    # Preview baseline & flexibility for chosen window (strictly pre-event)
    preview_start = pd.Timestamp(selected_date) + pd.Timedelta(hours=selected_hour)
    try:
        preview_analysis = analyze_buildings(
            df=hourly_df,
            event_start=preview_start,
            duration_hours=selected_duration,
        )
        est_base = preview_analysis["portfolio_baseline_kwh"]
        est_flex = preview_analysis["portfolio_flex_kwh"]
    except Exception:
        est_base = 1500.0
        est_flex = 300.0

    default_req = round(min(max(20.0, est_flex * 0.55), est_flex * 0.95), 0)
    slider_max = max(100.0, round(est_flex * 1.4, 0))

    c4, c5 = st.columns(2)
    with c4:
        requested_kwh = st.slider(
            "Requested Reduction (kWh) [SIMULATED TARGET]",
            min_value=10.0,
            max_value=float(slider_max),
            value=float(min(default_req, slider_max)),
            step=5.0,
        )
        st.caption(
            f"Pre-event estimated portfolio baseline: **{est_base:.1f} kWh** | "
            f"Estimated max feasible flexibility (ASSUMPTION): **{est_flex:.1f} kWh**"
        )
    with c5:
        selected_scenario = st.selectbox(
            "Simulation Scenario (SIMULATED)",
            options=config.SCENARIO_OPTIONS,
            index=0,
        )
        st.caption(f"Fixed reproducibility seed: `{config.RANDOM_SEED}`")

    if st.button("Run GRIDPROOF agent", type="primary"):
        try:
            new_run = run_closed_loop(
                df=hourly_df,
                event_date=selected_date.strftime("%Y-%m-%d"),
                start_hour=int(selected_hour),
                duration_hours=int(selected_duration),
                requested_kwh=float(requested_kwh),
                scenario=selected_scenario,
                seed=config.RANDOM_SEED,
            )
            st.session_state["last_run"] = new_run
            st.session_state["last_error"] = None
            st.session_state["ai_explanation"] = None
            v = new_run["verification"]
            st.success(
                f"SIMULATED run completed [{v['status_with_confidence']}]: Delivered {v['delivered_kwh']:.2f} kWh "
                f"of {v['requested_kwh']:.2f} kWh requested ({v['delivery_rate']*100:.1f}%). "
                "View results in Tabs 3, 4, and 5."
            )
        except ValueError as err:
            st.session_state["last_error"] = str(err)
            st.error(f"Invalid request: {err}")

    if st.session_state.get("last_error"):
        st.warning(f"Last request note: {st.session_state['last_error']}")

# ---------------------------------------------------------------------------
# TAB 3: AGENT RUN
# ---------------------------------------------------------------------------
run_res = st.session_state["last_run"]

with tabs[2]:
    req_obj = run_res["request"]
    st.markdown(
        f"### Closed-Loop Agent Execution <span class='gp-badge-sim'>SIMULATED</span>",
        unsafe_allow_html=True,
    )
    st.caption(
        f"Event: {req_obj.event_date} {req_obj.start_hour:02d}:00 ({req_obj.duration_hours}h, "
        f"{req_obj.timezone}) | Scenario: {req_obj.scenario} | Target: {req_obj.requested_kwh:.2f} kWh"
    )

    st.markdown("#### Per-Hour Plan Explanations (Final Executed Plan)")
    for hr_item in run_res.get("hourly_reasons", []):
        st.markdown(
            f"""
            <div class="gp-log-row">
              <strong>{html.escape(hr_item['hour_label'])}</strong>
              <span style="color:#E2E8F0;">{html.escape(hr_item['reason'])}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Step-by-Step Agent Log")
    for entry in run_res["agent_log"]:
        st.markdown(
            f"""
            <div class="gp-log-row">
              <strong>[{html.escape(entry['action'])}]</strong>
              <code>{html.escape(entry['agent'])}</code>
              <span style="color:#94A3B8; font-size:0.85rem;">@ {html.escape(entry['timestamp'])}</span><br/>
              <span style="color:#E2E8F0;">{html.escape(entry['message'])}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Final Executed Reduction Plan per Building per Hour (SIMULATED)")
    plan_display = run_res["event_sim_df"][
        [
            "timestamp",
            "building_id",
            "building_type",
            "baseline_kwh",
            "max_flex_kwh",
            "planned_reduction_kwh",
            "simulated_efficiency",
            "simulated_delivered_kwh",
        ]
    ].copy()
    plan_display["timestamp"] = plan_display["timestamp"].astype(str)
    st.dataframe(plan_display, width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# TAB 4: VERIFICATION
# ---------------------------------------------------------------------------
with tabs[3]:
    ver = run_res["verification"]
    req_obj = run_res["request"]
    badge_cls = (
        "gp-badge-pass"
        if ver["status"] == "PASS"
        else ("gp-badge-partial" if ver["status"] == "PARTIAL" else "gp-badge-fail")
    )

    st.markdown(
        f"### Verification & Measurement Results <span class='gp-badge-sim'>SIMULATED</span> "
        f"<span class='{badge_cls}'>{html.escape(ver['status_with_confidence'])}</span>",
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Requested (SIMULATED Target)", f"{ver['requested_kwh']:.2f} kWh")
    k2.metric("Delivered vs Baseline (SIMULATED)", f"{ver['delivered_kwh']:.2f} kWh")
    k3.metric("Shortfall (SIMULATED)", f"{ver['shortfall_kwh']:.2f} kWh")
    k4.metric("Delivery Rate (SIMULATED)", f"{ver['delivery_rate']*100:.1f}%")

    k5, k6, k7, k8, k9 = st.columns(5)
    k5.metric("Rebound Energy (SIMULATED)", f"{ver['rebound_energy_kwh']:.2f} kWh")
    k6.metric("Net Saving (SIMULATED)", f"{ver['net_saving_kwh']:.2f} kWh")
    k7.metric("Baseline Error Band", f"±{ver['baseline_error_band_kwh']:.2f} kWh")
    k8.metric("Physical Curtailment (SIMULATED)", f"{ver['simulated_physical_delivered_kwh']:.2f} kWh")
    k9.metric("Status (SIMULATED)", ver["status_with_confidence"])

    st.info(ver["uncertainty_assessment"])

    plot_df = combine_event_and_rebound_for_plot(run_res)
    port_plot_df = (
        plot_df.groupby("timestamp", as_index=False)[
            [
                "baseline_kwh",
                "baseline_low_kwh",
                "baseline_high_kwh",
                "historical_kwh",
                "simulated_actual_kwh",
            ]
        ]
        .sum()
        .sort_values("timestamp")
    )

    st.plotly_chart(
        build_timeseries_chart(
            port_plot_df,
            title="Portfolio: Baseline vs Historical vs Simulated Actual",
            event_start=req_obj.event_start,
            event_end=req_obj.event_end,
        ),
        width="stretch",
    )

    st.markdown("#### Per-Building Profiles (Event + Rebound) — SIMULATED")
    b_cols = st.columns(len(config.SELECTED_BUILDINGS))
    for idx, b_id in enumerate(config.SELECTED_BUILDINGS):
        sub_plot = plot_df[plot_df["building_id"] == b_id].sort_values("timestamp")
        with b_cols[idx]:
            st.plotly_chart(
                build_timeseries_chart(
                    sub_plot,
                    title=b_id,
                    event_start=req_obj.event_start,
                    event_end=req_obj.event_end,
                ),
                width="stretch",
            )

    st.markdown("#### Per-Building Verification Summary (SIMULATED)")
    st.dataframe(ver["per_building"], width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# TAB 5: EVIDENCE REPORT
# ---------------------------------------------------------------------------
with tabs[4]:
    st.markdown(
        "### Verification Evidence Report <span class='gp-badge-sim'>SIMULATED</span>",
        unsafe_allow_html=True,
    )
    st.markdown("#### Plain-Language Summary")
    template_summary = generate_template_explanation(run_res)
    if st.button("Explain with AI"):
        st.session_state["ai_explanation"] = explain_results_with_ai(run_res)

    ai_res = st.session_state.get("ai_explanation")
    if ai_res is not None:
        if ai_res.get("notice"):
            st.info(ai_res["notice"])
        if ai_res.get("used_ai"):
            st.markdown(
                "<span class='gp-badge-sim'>AI-generated explanation</span> "
                "<span style='color:#94A3B8; font-size:0.85rem;'>"
                "(All numbers verified against Python engine output)</span>",
                unsafe_allow_html=True,
            )
            st.info(ai_res["explanation"])

    with st.expander("Verified Template Explanation (Deterministic)", expanded=True):
        st.write(template_summary)

    md_report = build_evidence_markdown(run_res, backtest_metrics)
    html_report = build_evidence_html(md_report, run_res["verification"]["status_with_confidence"])

    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "Download Evidence Report (.md)",
            data=md_report,
            file_name=f"gridproof_evidence_{run_res['request'].event_date}.md",
            mime="text/markdown",
        )
    with d2:
        st.download_button(
            "Download Evidence Report (.html)",
            data=html_report,
            file_name=f"gridproof_evidence_{run_res['request'].event_date}.html",
            mime="text/html",
        )

    st.markdown(md_report)

# ---------------------------------------------------------------------------
# TAB 6: ASSUMPTIONS & DATA
# ---------------------------------------------------------------------------
with tabs[5]:
    st.subheader("System Assumptions (ASSUMPTION — Not Dataset Findings)")
    assumptions_rows = [
        {
            "Parameter": "MAX_CURTAIL_FRACTION",
            "Value": str(config.MAX_CURTAIL_FRACTION),
            "Classification": "ASSUMPTION",
            "Notes": "Maximum fraction of hourly baseline kWh curtail-able per building type.",
        },
        {
            "Parameter": "MAX_SHARE_PER_BUILDING",
            "Value": f"{config.MAX_SHARE_PER_BUILDING:.0%}",
            "Classification": "ASSUMPTION",
            "Notes": "Max share of any hour's reduction carried by one building when others have headroom.",
        },
        {
            "Parameter": "COMFORT_COST_PENALTY",
            "Value": str(config.COMFORT_COST_PENALTY),
            "Classification": "ASSUMPTION",
            "Notes": "Relative disruption penalty per curtailed kWh minimized by LP optimizer.",
        },
        {
            "Parameter": "DELIVERY_EFFICIENCY_RANGE",
            "Value": str(config.DELIVERY_EFFICIENCY_RANGE),
            "Classification": "SIMULATED / ASSUMPTION",
            "Notes": "Seeded random multiplier applied to planned curtailment.",
        },
        {
            "Parameter": "SIMULATED_REBOUND_HOURS / WEIGHTS",
            "Value": f"{config.SIMULATED_REBOUND_HOURS}h / {config.SIMULATED_REBOUND_WEIGHTS}",
            "Classification": "SIMULATED / ASSUMPTION",
            "Notes": "Hours after event over which rebound energy returns.",
        },
        {
            "Parameter": "SIMULATED_REBOUND_FRACTION",
            "Value": str(config.SIMULATED_REBOUND_FRACTION),
            "Classification": "SIMULATED / ASSUMPTION",
            "Notes": "Fraction of curtailed energy returning during rebound window.",
        },
        {
            "Parameter": "PASS / PARTIAL TOLERANCE",
            "Value": f"PASS >= {config.PASS_DELIVERY_TOLERANCE:.0%}, PARTIAL >= {config.PARTIAL_DELIVERY_TOLERANCE:.0%}",
            "Classification": "ASSUMPTION",
            "Notes": "Portfolio delivery rate thresholds.",
        },
        {
            "Parameter": "RANDOM_SEED / LOOKBACK",
            "Value": f"seed={config.RANDOM_SEED}, lookback={config.BASELINE_LOOKBACK_WEEKS} weeks",
            "Classification": "CONFIG",
            "Notes": "Deterministic seed and pre-event baseline lookback window.",
        },
    ]
    st.dataframe(pd.DataFrame(assumptions_rows), width="stretch", hide_index=True)

    st.subheader("Baseline Historical Backtest Error")
    st.write(
        f"Evaluated across **{backtest_metrics['windows_evaluated']}** valid historical "
        f"{backtest_metrics['duration_hours']}h windows starting at {backtest_metrics['start_hour']:02d}:00 "
        f"(strictly pre-event data only):"
    )
    bt_rows = [
        {"Scope": "Portfolio Total", **backtest_metrics["portfolio"]},
        *[
            {"Scope": b_id, **b_stats}
            for b_id, b_stats in backtest_metrics["buildings"].items()
        ],
    ]
    st.dataframe(pd.DataFrame(bt_rows), width="stretch", hide_index=True)

    st.subheader("Data Cleaning Summary (data/processed/cleaning_report.json)")
    st.caption(cleaning_report["timestamp_note"])
    clean_rows = [
        {"building_id": b_id, **stats}
        for b_id, stats in cleaning_report["buildings"].items()
    ]
    st.dataframe(pd.DataFrame(clean_rows), width="stretch", hide_index=True)

    st.subheader("Data Source & Attribution")
    st.markdown(
        "- **Dataset:** Building Data Genome Project 2 (BDG2) — non-residential campus-based open dataset.\n"
        "- **License:** Creative Commons Attribution-ShareAlike 4.0 Unported (CC BY-SA 4.0).\n"
        "- **Citation:** Miller, C., Kathirgamanathan, A., Picchetti, B. et al. "
        "*The Building Data Genome Project 2, energy meter data from the ASHRAE Great Energy Predictor III competition.* "
        "Sci Data **7**, 368 (2020). https://doi.org/10.1038/s41597-020-00712-x"
    )
