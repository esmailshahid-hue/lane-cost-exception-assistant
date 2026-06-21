"""Streamlit UI for the Lane Cost & Exception Intelligence Assistant."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analytics import analyze_shipments, validate_schema
from config import (
    COST_MULT_ELEVATED,
    COST_MULT_SEVERE,
    LATE_RATE_THRESHOLD,
    MIN_GROUP_VOLUME,
    MIN_LANE_SAMPLES,
    TOP_N_CONCENTRATION,
    AnalysisConfig,
)
from llm_brief import generate_brief


SAMPLE_DATA_PATH = Path("sample_data/shipments_sample.csv")


st.set_page_config(
    page_title="Lane Cost & Exception Intelligence Assistant",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_csv(source: Any) -> pd.DataFrame:
    return pd.read_csv(source)


def dollars(value: float) -> str:
    return f"${value:,.0f}"


def dataframe_records(df: pd.DataFrame, columns: list[str], limit: int = 12) -> list[dict[str, Any]]:
    if df.empty:
        return []
    return df.loc[:, columns].head(limit).to_dict(orient="records")


def build_llm_context(results: dict[str, Any]) -> dict[str, Any]:
    shipments = results["shipments"]
    flagged = results["flagged_shipments"]
    cost_exceptions = flagged[flagged["cost_anomaly_tier"].isin(["elevated", "severe"])]
    missed_expensive = results["missed_and_expensive"]
    delivery = results["delivery"]

    notes_sample = (
        shipments.loc[shipments["facility_notes"].fillna("").str.len() > 0, "facility_notes"]
        .drop_duplicates()
        .head(12)
        .tolist()
    )

    return {
        "kpis": results["kpis"],
        "top_cost_exceptions": dataframe_records(
            cost_exceptions,
            [
                "shipment_id",
                "lane",
                "carrier",
                "cost_per_mile",
                "multiple_of_lane_median",
                "excess_cost",
                "pricing_rule",
                "facility_notes",
            ],
        ),
        "concentration_by_carrier": dataframe_records(
            results["concentration"]["carrier"],
            ["carrier", "exceptions", "exception_rate_pct", "excess_cost", "late_missed"],
        ),
        "concentration_by_lane": dataframe_records(
            results["concentration"]["lane"],
            ["lane", "exceptions", "exception_rate_pct", "excess_cost", "late_missed"],
        ),
        "concentration_by_pricing_rule": dataframe_records(
            results["concentration"]["pricing_rule"],
            ["pricing_rule", "exceptions", "exception_rate_pct", "excess_cost", "late_missed"],
        ),
        "delivery": {
            "late_count": delivery["late_count"],
            "missed_count": delivery["missed_count"],
            "flagged_carriers": delivery["flagged_carriers"]["carrier"].head(12).tolist(),
            "flagged_lanes": delivery["flagged_lanes"]["lane"].head(12).tolist(),
        },
        "missed_and_expensive": dataframe_records(
            missed_expensive,
            [
                "shipment_id",
                "lane",
                "carrier",
                "cost_per_mile",
                "excess_cost",
                "delivery_status",
                "facility_notes",
            ],
        ),
        "notes_sample": notes_sample,
    }


def format_table(df: pd.DataFrame) -> pd.io.formats.style.Styler:
    return df.style.format(
        {
            "cost": "${:,.0f}",
            "cost_per_mile": "${:,.2f}",
            "lane_median_cpm": "${:,.2f}",
            "multiple_of_lane_median": "{:,.2f}x",
            "excess_cost": "${:,.0f}",
            "exception_rate_pct": "{:,.1f}%",
        },
        na_rep="-",
    )


with st.sidebar:
    st.header("Data")
    use_sample = st.toggle("Use sample data", value=True)
    uploaded_file = st.file_uploader("Upload shipment CSV", type=["csv"])

    st.header("Thresholds")
    config = AnalysisConfig(
        cost_mult_elevated=st.number_input(
            "Elevated multiplier",
            min_value=1.0,
            max_value=5.0,
            value=float(COST_MULT_ELEVATED),
            step=0.1,
        ),
        cost_mult_severe=st.number_input(
            "Severe multiplier",
            min_value=1.0,
            max_value=8.0,
            value=float(COST_MULT_SEVERE),
            step=0.1,
        ),
        min_lane_samples=st.number_input(
            "Minimum lane samples",
            min_value=1,
            max_value=100,
            value=int(MIN_LANE_SAMPLES),
            step=1,
        ),
        late_rate_threshold=st.slider(
            "Late-rate threshold",
            min_value=0.0,
            max_value=1.0,
            value=float(LATE_RATE_THRESHOLD),
            step=0.01,
            format="%.2f",
        ),
        min_group_volume=st.number_input(
            "Minimum group volume",
            min_value=1,
            max_value=100,
            value=int(MIN_GROUP_VOLUME),
            step=1,
        ),
        top_n_concentration=st.number_input(
            "Top concentration rows",
            min_value=3,
            max_value=50,
            value=int(TOP_N_CONCENTRATION),
            step=1,
        ),
    )

st.title("Lane Cost & Exception Intelligence Assistant")
st.caption(
    "Identifies freight cost anomalies, lane-level performance issues, and recurring operational exceptions from shipment data."
)

if use_sample:
    if not SAMPLE_DATA_PATH.exists():
        st.error("Sample data is missing. Run `python data_generator.py` to create it.")
        st.stop()
    raw_df = load_csv(SAMPLE_DATA_PATH)
    st.sidebar.success(f"Loaded sample data: {SAMPLE_DATA_PATH}")
else:
    if uploaded_file is None:
        st.info("Upload a CSV or turn on sample data to run the analysis.")
        st.stop()
    raw_df = load_csv(uploaded_file)
    st.sidebar.success("Loaded uploaded CSV")

missing_columns = validate_schema(raw_df)
if missing_columns:
    st.error("The CSV is missing required column(s): " + ", ".join(missing_columns))
    st.stop()

results = analyze_shipments(raw_df, config)
kpis = results["kpis"]
shipments = results["shipments"]
flagged = results["flagged_shipments"]

if results["hygiene"]["status_date_mismatches"]:
    st.warning(
        f"Status/date cross-check corrected {results['hygiene']['status_date_mismatches']} shipment status value(s)."
    )

st.subheader("1. KPI summary")
metric_cols = st.columns(6)
metric_cols[0].metric("Total shipments", f"{kpis['total_shipments']:,}")
metric_cols[1].metric("OTD %", f"{kpis['otd_pct']:.1f}%")
metric_cols[2].metric("Weighted avg cost/mile", f"${kpis['avg_cost_per_mile_weighted']:,.2f}")
metric_cols[3].metric("Total cost", dollars(kpis["total_cost"]))
metric_cols[4].metric("Exceptions", f"{kpis['num_exceptions']:,}")
metric_cols[5].metric("Estimated leakage", dollars(kpis["estimated_leakage_usd"]))
st.caption(f"Simple mean cost/mile: ${kpis['avg_cost_per_mile_simple']:,.2f}")

st.subheader("2. Cost anomaly overview")
scatter_df = shipments.copy()
scatter_df["tier_display"] = scatter_df["cost_anomaly_tier"].replace({"none": "normal"})
fig = px.scatter(
    scatter_df,
    x="lane",
    y="cost_per_mile",
    color="tier_display",
    color_discrete_map={"normal": "#9ca3af", "elevated": "#f59e0b", "severe": "#dc2626"},
    hover_data=["shipment_id", "carrier", "pricing_rule", "multiple_of_lane_median", "facility_notes"],
    labels={"cost_per_mile": "Cost per mile", "lane": "Lane", "tier_display": "Flag"},
)
median_df = scatter_df.drop_duplicates("lane").sort_values("lane")
fig.add_trace(
    go.Scatter(
        x=median_df["lane"],
        y=median_df["lane_median_cpm"],
        mode="markers",
        marker={"color": "black", "symbol": "line-ew", "size": 12},
        name="Lane median",
    )
)
fig.update_layout(height=480, xaxis_tickangle=-45)
st.plotly_chart(fig, width="stretch")

chart_cols = st.columns(2)
with chart_cols[0]:
    exception_counts = results["exception_type_counts"]
    fig_counts = px.bar(
        exception_counts,
        x="exception_type",
        y="count",
        color="exception_type",
        labels={"exception_type": "Exception type", "count": "Shipments"},
    )
    fig_counts.update_layout(showlegend=False, height=340)
    st.plotly_chart(fig_counts, width="stretch")
with chart_cols[1]:
    repeated = results["delivery"]["flagged_carriers"]
    st.markdown("**Repeated-late carriers**")
    st.dataframe(format_table(repeated), width="stretch", hide_index=True)

st.subheader("3. Root-cause / concentration")
carrier_conc = results["concentration_by_excess"]["carrier"]
pricing_conc = results["concentration"]["pricing_rule"]
lane_conc = results["concentration"]["lane"]

bar_cols = st.columns(3)
with bar_cols[0]:
    fig_carrier = px.bar(
        carrier_conc.sort_values("excess_cost"),
        x="excess_cost",
        y="carrier",
        orientation="h",
        labels={"excess_cost": "Excess cost", "carrier": "Carrier"},
    )
    fig_carrier.update_layout(height=340)
    st.plotly_chart(fig_carrier, width="stretch")
with bar_cols[1]:
    fig_pricing = px.bar(
        pricing_conc.sort_values("exceptions"),
        x="exceptions",
        y="pricing_rule",
        orientation="h",
        labels={"exceptions": "Exceptions", "pricing_rule": "Pricing rule"},
    )
    fig_pricing.update_layout(height=340)
    st.plotly_chart(fig_pricing, width="stretch")
with bar_cols[2]:
    fig_lane = px.bar(
        lane_conc.sort_values("exceptions"),
        x="exceptions",
        y="lane",
        orientation="h",
        labels={"exceptions": "Exceptions", "lane": "Lane"},
    )
    fig_lane.update_layout(height=340)
    st.plotly_chart(fig_lane, width="stretch")

tabs = st.tabs(["Carrier", "Lane", "Pricing rule", "Origin", "Destination", "Top excess"])
for tab, key in zip(tabs[:5], ["carrier", "lane", "pricing_rule", "origin", "destination"]):
    with tab:
        st.dataframe(format_table(results["concentration"][key]), width="stretch", hide_index=True)
with tabs[5]:
    excess_tabs = st.tabs(["Carrier", "Lane", "Pricing rule", "Origin", "Destination"])
    for excess_tab, key in zip(excess_tabs, ["carrier", "lane", "pricing_rule", "origin", "destination"]):
        with excess_tab:
            st.dataframe(format_table(results["concentration_by_excess"][key]), width="stretch", hide_index=True)

st.subheader("4. Missed & expensive")
missed_expensive = results["missed_and_expensive"]
if missed_expensive.empty:
    st.info("No shipments were both late/missed and cost-flagged under the current thresholds.")
else:
    columns = [
        "shipment_id",
        "date",
        "lane",
        "carrier",
        "cost_per_mile",
        "multiple_of_lane_median",
        "excess_cost",
        "delivery_status",
        "pricing_rule",
        "facility_notes",
    ]
    st.dataframe(format_table(missed_expensive[columns]), width="stretch", hide_index=True)

st.subheader("5. AI operations brief")
if st.button("Generate operations brief", type="primary"):
    with st.spinner("Generating operations brief..."):
        try:
            brief = generate_brief(build_llm_context(results))
            st.markdown(brief)
        except Exception as exc:
            st.warning(
                "I couldn't generate the AI brief. The deterministic analysis above is still available. "
                f"LLM error: {exc}"
            )

st.subheader("6. Exception detail & export")
filter_cols = st.columns(3)
carrier_filter = filter_cols[0].multiselect("Carrier", sorted(flagged["carrier"].dropna().unique()))
lane_filter = filter_cols[1].multiselect("Lane", sorted(flagged["lane"].dropna().unique()))
tier_filter = filter_cols[2].multiselect(
    "Cost flag",
    ["elevated", "severe", "none"],
    default=["elevated", "severe", "none"],
)

detail = flagged.copy()
if carrier_filter:
    detail = detail[detail["carrier"].isin(carrier_filter)]
if lane_filter:
    detail = detail[detail["lane"].isin(lane_filter)]
if tier_filter:
    detail = detail[detail["cost_anomaly_tier"].isin(tier_filter)]

st.dataframe(format_table(detail), width="stretch", hide_index=True)
st.download_button(
    "Download exceptions (CSV)",
    data=detail.to_csv(index=False).encode("utf-8"),
    file_name="lane_cost_exceptions.csv",
    mime="text/csv",
)
