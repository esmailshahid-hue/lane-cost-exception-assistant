"""Generate a deterministic synthetic freight shipment dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


OUTPUT_PATH = Path("sample_data/shipments_sample.csv")
RANDOM_SEED = 42


LANES = [
    ("Northeast", "Newark", "Boston", 225, 2.95),
    ("Northeast", "Philadelphia", "Pittsburgh", 305, 2.55),
    ("Northeast", "Albany", "Baltimore", 365, 2.35),
    ("Northeast", "Boston", "Buffalo", 455, 2.20),
    ("Midwest", "Chicago", "Dallas", 925, 2.05),
    ("Midwest", "Detroit", "Minneapolis", 690, 2.10),
    ("Midwest", "Columbus", "St. Louis", 420, 2.40),
    ("Midwest", "Milwaukee", "Kansas City", 585, 2.25),
    ("West", "Seattle", "Denver", 1_315, 2.15),
    ("West", "Los Angeles", "Phoenix", 370, 2.70),
    ("West", "Portland", "Sacramento", 580, 2.45),
    ("West", "Salt Lake City", "Las Vegas", 420, 2.55),
    ("South", "Atlanta", "Miami", 660, 2.25),
    ("South", "Houston", "New Orleans", 350, 2.60),
    ("South", "Charlotte", "Nashville", 410, 2.35),
    ("South", "Memphis", "Orlando", 745, 2.15),
]

CARRIERS = ["NorthStar Logistics", "Apex Freight", "BlueLine Carrier", "Summit Transport", "RiverRoad Express", "MetroHaul"]
PRICING_RULES = ["Contract-A", "Contract-B", "Contract-C", "Spot", "Fuel-Surcharge-Tier2"]
ANOMALY_LANES = {"Chicago->Dallas", "Atlanta->Miami", "Seattle->Denver"}


def _delivery_dates(ship_date: pd.Timestamp, miles: float, status: str, rng: np.random.Generator) -> tuple[pd.Timestamp, pd.Timestamp | None]:
    transit_days = max(1, int(np.ceil(miles / 475)))
    promised_date = ship_date + pd.Timedelta(days=transit_days)
    if status == "Missed":
        return promised_date, None
    if status == "Late":
        return promised_date, promised_date + pd.Timedelta(days=int(rng.integers(1, 4)))
    return promised_date, promised_date - pd.Timedelta(days=int(rng.integers(0, 2)))


def generate_shipments(num_shipments: int = 1_250) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)
    end_date = pd.Timestamp.today().normalize()
    start_date = end_date - pd.Timedelta(days=89)
    rows = []

    lane_weights = np.array([1.0, 0.85, 0.7, 0.65, 1.25, 0.8, 0.75, 0.7, 1.15, 0.85, 0.75, 0.7, 1.2, 0.75, 0.7, 0.7])
    lane_weights = lane_weights / lane_weights.sum()

    for idx in range(num_shipments):
        region, origin, destination, base_miles, base_cpm = LANES[rng.choice(len(LANES), p=lane_weights)]
        lane = f"{origin}->{destination}"
        ship_date = start_date + pd.Timedelta(days=int(rng.integers(0, 90)))
        is_recent = ship_date >= end_date - pd.Timedelta(days=25)

        carrier = str(rng.choice(CARRIERS, p=[0.18, 0.17, 0.18, 0.17, 0.15, 0.15]))
        pricing_rule = str(rng.choice(PRICING_RULES, p=[0.34, 0.25, 0.20, 0.13, 0.08]))
        notes = ""
        miles = max(25, float(rng.normal(base_miles, base_miles * 0.025)))
        cpm = float(base_cpm * rng.normal(1.0, 0.075))

        # Planted anomaly 1: one carrier on specific lanes prices 2-3x lane median.
        if lane in ANOMALY_LANES and carrier == "Apex Freight" and rng.random() < 0.62:
            cpm = float(base_cpm * rng.uniform(2.25, 2.95))
            pricing_rule = str(rng.choice(["Spot", "Fuel-Surcharge-Tier2"], p=[0.55, 0.45]))
            notes = str(rng.choice(["carrier substitution - premium rate", "expedited reroute"]))

        # Planted anomaly 4: one pricing rule correlates with elevated cost.
        if pricing_rule == "Fuel-Surcharge-Tier2" and rng.random() < 0.46:
            cpm *= float(rng.uniform(1.55, 2.15))
            notes = notes or "surcharge tier applied"

        late_probability = 0.055
        missed_probability = 0.018
        # Planted anomaly 2: West has elevated late rate in the recent window.
        if region == "West" and is_recent:
            late_probability = 0.34
            missed_probability = 0.035
            notes = notes or str(rng.choice(["weather delay", "facility congestion", "dock appointment backlog"]))

        roll = rng.random()
        if roll < missed_probability:
            status = "Missed"
            notes = notes or "missed pickup"
        elif roll < missed_probability + late_probability:
            status = "Late"
        else:
            status = "On Time"

        promised_date, delivered_date = _delivery_dates(ship_date, miles, status, rng)
        cost = cpm * miles

        rows.append(
            {
                "shipment_id": f"SHP-{idx + 1:05d}",
                "date": ship_date.date().isoformat(),
                "region": region,
                "origin": origin,
                "destination": destination,
                "lane": lane,
                "carrier": carrier,
                "miles": round(miles, 1),
                "cost": round(cost, 2),
                "cost_per_mile": round(cost / miles, 2),
                "promised_date": promised_date.date().isoformat(),
                "delivered_date": "" if delivered_date is None else delivered_date.date().isoformat(),
                "delivery_status": status,
                "pricing_rule": pricing_rule,
                "facility_notes": notes,
            }
        )

    df = pd.DataFrame(rows)

    # Make one carrier visibly breach the repeated-late threshold.
    carrier_late_pool = df[
        (df["carrier"] == "MetroHaul")
        & (df["delivery_status"] == "On Time")
    ].head(26)
    for row_idx in carrier_late_pool.index:
        promised_date = pd.to_datetime(df.loc[row_idx, "promised_date"])
        delivered_date = promised_date + pd.Timedelta(days=int(rng.integers(1, 4)))
        df.loc[row_idx, "delivery_status"] = "Late"
        df.loc[row_idx, "delivered_date"] = delivered_date.date().isoformat()
        df.loc[row_idx, "facility_notes"] = "facility congestion"

    # Planted anomaly 3: guaranteed missed/late and expensive shipments.
    target_lanes = ["Chicago->Dallas", "Atlanta->Miami", "Seattle->Denver", "Los Angeles->Phoenix", "Houston->New Orleans"]
    for n, lane in enumerate(target_lanes, start=1):
        lane_info = next(item for item in LANES if f"{item[1]}->{item[2]}" == lane)
        region, origin, destination, base_miles, base_cpm = lane_info
        ship_date = end_date - pd.Timedelta(days=int(3 + n * 2))
        miles = float(base_miles)
        cpm = float(base_cpm * rng.uniform(2.35, 2.95))
        status = "Missed" if n % 2 else "Late"
        promised_date, delivered_date = _delivery_dates(ship_date, miles, status, rng)
        df.loc[len(df)] = {
            "shipment_id": f"SHP-ME-{n:02d}",
            "date": ship_date.date().isoformat(),
            "region": region,
            "origin": origin,
            "destination": destination,
            "lane": lane,
            "carrier": "Apex Freight" if lane in ANOMALY_LANES else "BlueLine Carrier",
            "miles": round(miles, 1),
            "cost": round(cpm * miles, 2),
            "cost_per_mile": round(cpm, 2),
            "promised_date": promised_date.date().isoformat(),
            "delivered_date": "" if delivered_date is None else delivered_date.date().isoformat(),
            "delivery_status": status,
            "pricing_rule": "Fuel-Surcharge-Tier2",
            "facility_notes": "reroute after missed pickup",
        }

    return df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    generate_shipments().to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
