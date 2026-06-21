"""Deterministic freight analytics engine.

This module intentionally contains no LLM calls and no I/O side effects.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np
import pandas as pd

from config import AnalysisConfig


REQUIRED_COLUMNS = [
    "shipment_id",
    "date",
    "region",
    "origin",
    "destination",
    "lane",
    "carrier",
    "miles",
    "cost",
    "cost_per_mile",
    "promised_date",
    "delivered_date",
    "delivery_status",
    "pricing_rule",
    "facility_notes",
]


def validate_schema(df: pd.DataFrame) -> list[str]:
    """Return required columns that are absent from the input data."""
    return [column for column in REQUIRED_COLUMNS if column not in df.columns]


def prepare_shipments(df: pd.DataFrame, config: AnalysisConfig) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean input data, build lane baselines, and flag shipment-level exceptions."""
    clean = df.copy()

    for column in ("date", "promised_date", "delivered_date"):
        clean[column] = pd.to_datetime(clean[column], errors="coerce")

    for column in ("miles", "cost", "cost_per_mile"):
        clean[column] = pd.to_numeric(clean[column], errors="coerce")

    needs_cpm = clean["cost_per_mile"].isna() | (clean["cost_per_mile"] == 0)
    valid_miles = clean["miles"].notna() & (clean["miles"] > 0)
    clean.loc[needs_cpm & valid_miles, "cost_per_mile"] = (
        clean.loc[needs_cpm & valid_miles, "cost"] / clean.loc[needs_cpm & valid_miles, "miles"]
    )

    original_status = clean["delivery_status"].astype("string").fillna("").str.strip()
    normalized_status = original_status.copy()
    normalized_status = normalized_status.mask(clean["delivered_date"].isna(), "Missed")
    normalized_status = normalized_status.mask(
        clean["delivered_date"].notna()
        & clean["promised_date"].notna()
        & (clean["delivered_date"] > clean["promised_date"]),
        "Late",
    )
    normalized_status = normalized_status.where(normalized_status.isin(["On Time", "Late", "Missed"]), "Missed")
    status_mismatches = int((original_status != normalized_status).sum())
    clean["delivery_status"] = normalized_status.astype(str)

    lane_baselines = (
        clean.groupby("lane", dropna=False)["cost_per_mile"]
        .agg(lane_sample_count="count", lane_median_cpm="median")
        .reset_index()
    )
    clean = clean.merge(lane_baselines, on="lane", how="left")
    clean["has_lane_baseline"] = clean["lane_sample_count"] >= config.min_lane_samples
    clean.loc[~clean["has_lane_baseline"], "lane_median_cpm"] = np.nan
    clean["lane_history_status"] = np.where(
        clean["has_lane_baseline"], "valid lane baseline", "insufficient lane history"
    )

    clean["multiple_of_lane_median"] = np.where(
        clean["has_lane_baseline"] & (clean["lane_median_cpm"] > 0),
        clean["cost_per_mile"] / clean["lane_median_cpm"],
        np.nan,
    )
    clean["cost_anomaly_tier"] = "none"
    elevated = (
        clean["has_lane_baseline"]
        & (clean["cost_per_mile"] > clean["lane_median_cpm"] * config.cost_mult_elevated)
    )
    severe = (
        clean["has_lane_baseline"]
        & (clean["cost_per_mile"] > clean["lane_median_cpm"] * config.cost_mult_severe)
    )
    clean.loc[elevated, "cost_anomaly_tier"] = "elevated"
    clean.loc[severe, "cost_anomaly_tier"] = "severe"
    clean["is_cost_flagged"] = clean["cost_anomaly_tier"].isin(["elevated", "severe"])
    clean["multiple_label"] = np.where(
        clean["is_cost_flagged"],
        clean["multiple_of_lane_median"].round(1).astype(str) + "x lane median",
        "",
    )

    clean["excess_cost"] = 0.0
    clean.loc[clean["is_cost_flagged"], "excess_cost"] = (
        clean.loc[clean["is_cost_flagged"], "cost"]
        - clean.loc[clean["is_cost_flagged"], "lane_median_cpm"] * clean.loc[clean["is_cost_flagged"], "miles"]
    ).clip(lower=0)

    clean["is_late"] = clean["delivery_status"].eq("Late")
    clean["is_missed"] = clean["delivery_status"].eq("Missed")
    clean["is_delivery_exception"] = clean["is_late"] | clean["is_missed"]
    clean["is_exception"] = clean["is_cost_flagged"] | clean["is_delivery_exception"]
    clean["is_missed_and_expensive"] = clean["is_delivery_exception"] & clean["is_cost_flagged"]

    return clean, {"status_date_mismatches": status_mismatches}


def compute_kpis(shipments: pd.DataFrame) -> dict[str, float | int]:
    promised_count = int(shipments["promised_date"].notna().sum())
    on_time_count = int(shipments.loc[shipments["promised_date"].notna(), "delivery_status"].eq("On Time").sum())
    otd_pct = round((on_time_count / promised_count) * 100, 1) if promised_count else 0.0
    total_miles = shipments["miles"].sum()
    total_cost = shipments["cost"].sum()

    return {
        "total_shipments": int(len(shipments)),
        "otd_pct": otd_pct,
        "avg_cost_per_mile_weighted": round(float(total_cost / total_miles), 2) if total_miles else 0.0,
        "avg_cost_per_mile_simple": round(float(shipments["cost_per_mile"].mean()), 2),
        "total_cost": round(float(total_cost), 2),
        "num_exceptions": int(shipments.loc[shipments["is_exception"], "shipment_id"].nunique()),
        "estimated_leakage_usd": round(float(shipments.loc[shipments["is_cost_flagged"], "excess_cost"].sum()), 2),
    }


def repeated_late_groups(shipments: pd.DataFrame, group_col: str, config: AnalysisConfig) -> pd.DataFrame:
    grouped = (
        shipments.groupby(group_col, dropna=False)
        .agg(
            volume=("shipment_id", "count"),
            late_missed=("is_delivery_exception", "sum"),
        )
        .reset_index()
    )
    grouped["late_rate"] = grouped["late_missed"] / grouped["volume"]
    return grouped[
        (grouped["volume"] >= config.min_group_volume)
        & (grouped["late_rate"] > config.late_rate_threshold)
    ].sort_values(["late_rate", "volume"], ascending=[False, False])


def concentration(shipments: pd.DataFrame, group_col: str, top_n: int, sort_by: str = "exceptions") -> pd.DataFrame:
    grouped = (
        shipments.groupby(group_col, dropna=False)
        .agg(
            volume=("shipment_id", "count"),
            exceptions=("is_exception", "sum"),
            excess_cost=("excess_cost", "sum"),
            late_missed=("is_delivery_exception", "sum"),
        )
        .reset_index()
    )
    grouped["exception_rate"] = np.where(grouped["volume"] > 0, grouped["exceptions"] / grouped["volume"], 0)
    grouped["exception_rate_pct"] = (grouped["exception_rate"] * 100).round(1)
    grouped["excess_cost"] = grouped["excess_cost"].round(2)
    sort_columns = ["excess_cost", "exceptions"] if sort_by == "excess_cost" else ["exceptions", "excess_cost"]
    grouped = grouped.sort_values(sort_columns, ascending=[False, False])
    return grouped.head(top_n)


def exception_type_counts(shipments: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"exception_type": "cost-elevated", "count": int(shipments["cost_anomaly_tier"].eq("elevated").sum())},
            {"exception_type": "cost-severe", "count": int(shipments["cost_anomaly_tier"].eq("severe").sum())},
            {"exception_type": "late", "count": int(shipments["is_late"].sum())},
            {"exception_type": "missed", "count": int(shipments["is_missed"].sum())},
        ]
    )


def flagged_shipments(shipments: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "shipment_id",
        "date",
        "region",
        "lane",
        "carrier",
        "miles",
        "cost",
        "cost_per_mile",
        "lane_median_cpm",
        "multiple_of_lane_median",
        "cost_anomaly_tier",
        "excess_cost",
        "delivery_status",
        "pricing_rule",
        "facility_notes",
    ]
    return shipments.loc[shipments["is_exception"], columns].sort_values(
        ["excess_cost", "multiple_of_lane_median"], ascending=[False, False]
    )


def missed_and_expensive(shipments: pd.DataFrame) -> pd.DataFrame:
    return shipments.loc[shipments["is_missed_and_expensive"]].sort_values("excess_cost", ascending=False)


def analyze_shipments(df: pd.DataFrame, config: AnalysisConfig) -> dict[str, Any]:
    shipments, hygiene = prepare_shipments(df, config)
    top_n = config.top_n_concentration
    flagged_carriers = repeated_late_groups(shipments, "carrier", config)
    flagged_lanes = repeated_late_groups(shipments, "lane", config)

    return {
        "config": asdict(config),
        "shipments": shipments,
        "hygiene": hygiene,
        "kpis": compute_kpis(shipments),
        "exception_type_counts": exception_type_counts(shipments),
        "flagged_shipments": flagged_shipments(shipments),
        "missed_and_expensive": missed_and_expensive(shipments),
        "concentration": {
            "lane": concentration(shipments, "lane", top_n),
            "carrier": concentration(shipments, "carrier", top_n),
            "origin": concentration(shipments, "origin", top_n),
            "destination": concentration(shipments, "destination", top_n),
            "pricing_rule": concentration(shipments, "pricing_rule", top_n),
        },
        "concentration_by_excess": {
            "lane": concentration(shipments, "lane", top_n, sort_by="excess_cost"),
            "carrier": concentration(shipments, "carrier", top_n, sort_by="excess_cost"),
            "origin": concentration(shipments, "origin", top_n, sort_by="excess_cost"),
            "destination": concentration(shipments, "destination", top_n, sort_by="excess_cost"),
            "pricing_rule": concentration(shipments, "pricing_rule", top_n, sort_by="excess_cost"),
        },
        "delivery": {
            "late_count": int(shipments["is_late"].sum()),
            "missed_count": int(shipments["is_missed"].sum()),
            "flagged_carriers": flagged_carriers,
            "flagged_lanes": flagged_lanes,
        },
    }
