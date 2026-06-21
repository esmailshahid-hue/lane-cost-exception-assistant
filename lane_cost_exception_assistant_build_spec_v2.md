# AI Lane Cost & Exception Intelligence Assistant — v1 Build Specification

## 0. Mission & how to use this document

You are building a single, self-contained Streamlit application called the **Lane Cost & Exception Intelligence Assistant**. It analyzes shipment-level freight data, computes logistics KPIs, detects lane-level cost anomalies and delivery exceptions, groups those exceptions by root-cause dimensions, and generates a plain-English operations brief using an LLM.

This is a **portfolio MVP**, not a production platform. Build exactly what is scoped here — no more. The goal is a working, demo-ready tool with clean, defensible logic. Implement every section below. Do not skip the synthetic data generator (the app must run and demo without the user supplying their own file), and do not skip the separation-of-concerns rule between the analytics engine and the LLM layer.

When the spec gives an exact formula, threshold, file name, or prompt text, reproduce it as written.

---

## 1. Tech stack & hard constraints

**Stack:**
- Python 3.10+
- Streamlit (UI)
- pandas + numpy (analytics)
- Plotly (charts)
- An LLM API accessed through a single swappable function (default: an OpenAI-compatible or Anthropic client read from an environment variable)
- python-dotenv (load API key)

**Hard constraints — do NOT add any of these in v1:**
- No PDF / invoice / OCR parsing
- No real carrier APIs or live rate-card lookups
- No TMS / ERP integration
- No user authentication or accounts
- No database (work entirely in-memory from the uploaded CSV)
- No machine-learning models (anomaly detection is statistical/threshold-based, defined below)
- No multi-agent or agentic orchestration — one app, one LLM call for the brief
- Do not invest in visual polish before the analytics are correct

The LLM is used for **one purpose only**: writing the narrative operations brief from numbers the Python code has already computed. It must never compute or estimate a figure itself.

---

## 2. Architecture & file structure

Enforce a strict separation: deterministic math lives in `analytics.py` and contains **zero** LLM calls; the LLM layer lives in `llm_brief.py` and contains **zero** pandas/statistical computation. The LLM receives already-computed results and only narrates them. This separation is intentional and must be preserved — it is the core design principle of the tool.

```
lane-cost-exception-assistant/
├── app.py                  # Streamlit UI and orchestration only
├── analytics.py            # Deterministic engine — pure functions, no LLM, no I/O side effects
├── llm_brief.py            # LLM layer — takes a computed summary dict, returns a markdown brief
├── data_generator.py       # Generates the synthetic sample dataset
├── config.py               # All thresholds and defaults in one place
├── sample_data/
│   └── shipments_sample.csv
├── screenshots/            # (empty; user adds demo screenshots)
├── requirements.txt
├── .env.example            # ANALYSIS_LLM_API_KEY=...
└── README.md
```

`analytics.py` should expose pure functions that take a DataFrame (plus config) and return DataFrames / dicts of results. `app.py` calls analytics, renders results, and — only when the user clicks a button — passes the computed summary to `llm_brief.py`.

---

## 3. Data contract (input CSV schema)

The app accepts a CSV with exactly these columns. Validate on upload; if a column is missing, show a clear error listing the missing column(s) and halt analysis.

| Column | Type | Description |
|---|---|---|
| `shipment_id` | string | Unique shipment identifier |
| `date` | date (YYYY-MM-DD) | Ship date |
| `region` | string | Operating region (e.g., Northeast, Midwest, West, South) |
| `origin` | string | Origin city/facility |
| `destination` | string | Destination city/facility |
| `lane` | string | Origin→Destination lane key (e.g., "Chicago→Dallas") |
| `carrier` | string | Carrier name |
| `miles` | float | Lane distance in miles (> 0) |
| `cost` | float | Total freight cost for the shipment, USD |
| `cost_per_mile` | float | `cost / miles`; if blank, compute it |
| `promised_date` | date | Promised delivery date |
| `delivered_date` | date or null | Actual delivery date; null if not delivered |
| `delivery_status` | string | One of: `On Time`, `Late`, `Missed` |
| `pricing_rule` | string | Pricing rule/tariff applied (e.g., "Contract-A", "Spot", "Fuel-Surcharge-Tier2") |
| `facility_notes` | string (free text) | Optional operator notes (e.g., "carrier substitution", "detention charge") |

**Data hygiene on load:**
- Parse `date`, `promised_date`, `delivered_date` as datetimes.
- If `cost_per_mile` is missing/zero, recompute as `cost / miles`.
- Treat `delivery_status` as the source of truth, but cross-check against dates: if `delivered_date > promised_date`, the shipment is late regardless of the status string; if `delivered_date` is null, treat as `Missed`. Log a count of any status/date mismatches but do not crash.

---

## 4. Synthetic sample data generator (`data_generator.py`)

The app must be demo-ready with no user file. Generate a realistic dataset that **contains planted, discoverable anomalies** so the tool visibly works.

**Volume & structure:**
- ~1,000–1,500 shipments
- 12–20 lanes across 4 regions
- 5–6 carriers
- 4–5 pricing rules
- ~90-day date span

**Baseline (normal) behavior:**
- Each lane has its own realistic base cost-per-mile (e.g., $1.80–$3.20/mi), with miles consistent with the lane.
- Most shipments cluster near their lane's base CPM with small Gaussian noise (±10%).
- ~92% of shipments delivered `On Time`.

**Planted anomalies (these make the demo work — include all of them):**
1. **One carrier on 2–3 specific lanes priced consistently 2–3× the lane median** (a clear cost-leakage cluster). Give some of these shipments `facility_notes` like "carrier substitution — premium rate" or "expedited reroute".
2. **One region with an elevated late rate** (~30–40% Late) over a recent window, some with notes like "weather delay" or "facility congestion".
3. **A handful of "missed & expensive" shipments** — `Missed` or `Late` AND cost 2×+ the lane median, with notes like "reroute after missed pickup".
4. **One pricing_rule that correlates with elevated cost** (e.g., a spot/surcharge tier over-applied), so the pricing-rule grouping surfaces it.
5. Leave the majority of lanes/carriers clean so the anomalies stand out by contrast.

Write the generated dataset to `sample_data/shipments_sample.csv` and load it by default in the app.

---

## 5. Deterministic analytics engine (`analytics.py`)

Implement each of the following with the exact definitions given. All thresholds come from `config.py` (Section 6).

### 5.1 KPI summary
- **Total shipments** = row count.
- **OTD %** = `count(delivery_status == "On Time") / count(shipments with a non-null promised_date) × 100`. Late and Missed both count as failures. Round to 1 decimal.
- **Average cost per mile (weighted)** = `sum(cost) / sum(miles)`. This weighted figure is the headline. You may also display the simple mean of `cost_per_mile` as a secondary stat.
- **Total cost** = `sum(cost)`.
- **Number of exceptions** = count of distinct shipments flagged by ≥1 rule in 5.3 or 5.5 (deduplicated).

### 5.2 Lane baselines (lane-relative — do not use a global threshold)
For each `lane`:
- Compute `lane_median_cpm` = median of `cost_per_mile` within that lane.
- **Minimum-sample guard:** only compute a baseline for lanes with at least `MIN_LANE_SAMPLES` shipments (default 5). For thinner lanes, set baseline = null and mark those shipments "insufficient lane history" — they are **not** eligible for cost-anomaly flagging. This prevents false positives on low-volume lanes.

A global cost-per-mile threshold is explicitly wrong here: a short metro lane and a long-haul lane have completely different CPM profiles. Every cost comparison must be against the shipment's own lane median.

### 5.3 Cost anomaly flags
For each shipment on a lane with a valid baseline:
- **Elevated** if `cost_per_mile > lane_median_cpm × COST_MULT_ELEVATED` (default 1.5).
- **Severe** if `cost_per_mile > lane_median_cpm × COST_MULT_SEVERE` (default 2.5).
- Tag each flagged shipment with its tier (`elevated` / `severe`) and the multiple-of-median value (e.g., "2.3× lane median").

### 5.4 Excess cost / leakage estimate
For each cost-flagged shipment:
- `excess_cost = max(0, cost − (lane_median_cpm × miles))`.
- **Total estimated leakage** = sum of `excess_cost` across all flagged shipments. Present this as a conservative estimate of recoverable freight spend (it only counts shipments above the flag threshold, benchmarked to the lane median).

This dollar figure is a primary output — surface it prominently and reuse it in the README.

### 5.5 Delivery exceptions
- **Late** = `delivery_status == "Late"` (or `delivered_date > promised_date`).
- **Missed** = `delivery_status == "Missed"` (or null `delivered_date`).
- **Repeated-late carriers/lanes:** group by carrier and by lane; flag any group whose late rate (`(Late + Missed) / group volume`) exceeds `LATE_RATE_THRESHOLD` (default 0.20) **and** has volume ≥ `MIN_GROUP_VOLUME` (default 5).

### 5.6 Combined "missed & expensive" signal
Flag shipments that are **(Late or Missed) AND cost-flagged (elevated or severe)**. This is the worst-quadrant exception — a premium was paid and service still failed. Surface these as their own table; this is the tool's signature insight.

### 5.7 Root-cause groupings & concentration
Group exceptions by each of: `lane`, `carrier`, `origin`, `destination`, `pricing_rule`. For each group return:
- exception count
- exception rate (exceptions / group volume)
- total `excess_cost` attributable to the group
- count of late/missed in the group

Produce "top N concentration" views: top groups by exception count and top groups by excess cost. This answers "where is the problem concentrated."

---

## 6. Configurable thresholds (`config.py`)

All defaults in one module, also surfaced as Streamlit sidebar controls so the user can tune them live:

```python
COST_MULT_ELEVATED = 1.5     # flag if CPM > lane_median × this
COST_MULT_SEVERE   = 2.5     # severe tier
MIN_LANE_SAMPLES   = 5       # min shipments for a lane baseline
LATE_RATE_THRESHOLD = 0.20   # carrier/lane late-rate flag
MIN_GROUP_VOLUME    = 5       # min volume for group-level flags
TOP_N_CONCENTRATION = 10     # rows in concentration tables
```

---

## 7. LLM operations-brief layer (`llm_brief.py`)

### 7.1 Separation rule (non-negotiable)
The LLM receives a **pre-computed summary** and only writes prose. It must not perform arithmetic, invent figures, or recompute anything. Every number in the brief must come from the provided context. If a number is not in the context, the brief must not state it.

### 7.2 Context payload schema
`app.py` assembles this dict from the analytics outputs and passes it to `llm_brief.generate_brief(context)`:

```json
{
  "kpis": {
    "total_shipments": 1240,
    "otd_pct": 88.4,
    "avg_cost_per_mile_weighted": 2.41,
    "total_cost": 1830500.0,
    "num_exceptions": 96,
    "estimated_leakage_usd": 71200.0
  },
  "top_cost_exceptions": [
    {"shipment_id": "...", "lane": "Chicago→Dallas", "carrier": "...",
     "cost_per_mile": 5.9, "multiple_of_lane_median": 2.4,
     "excess_cost": 1850.0, "pricing_rule": "Spot", "facility_notes": "carrier substitution"}
  ],
  "concentration_by_carrier": [{"carrier": "...", "exceptions": 22, "excess_cost": 31000.0, "late_missed": 14}],
  "concentration_by_lane": [...],
  "concentration_by_pricing_rule": [...],
  "delivery": {"late_count": 70, "missed_count": 12,
               "flagged_carriers": ["..."], "flagged_lanes": ["..."]},
  "missed_and_expensive": [{"shipment_id": "...", "lane": "...", "carrier": "...",
                            "cost_per_mile": 6.1, "excess_cost": 2100.0,
                            "delivery_status": "Late", "facility_notes": "reroute after missed pickup"}],
  "notes_sample": ["carrier substitution — premium rate", "weather delay", "detention charge"]
}
```

Truncate lists to the top ~10–15 items so the payload stays compact.

### 7.3 System prompt (use verbatim)

```
You are a freight operations analyst assistant. You write concise operational
briefs for a logistics operations manager, based ONLY on the structured analysis
results provided to you in the user message.

Strict rules:
- Use only numbers that appear in the provided data. Never compute, estimate,
  or infer a figure that is not given. If a figure is not present, do not state it.
- Do not describe trends over time or say what "changed" — you are given a single
  dataset benchmarked against its own per-lane baselines, not two time periods.
  Describe what STANDS OUT relative to those baselines.
- Write for an operations manager, not a data scientist. Be direct and specific.
  Avoid hedging and filler.
- Reference concrete lanes, carriers, and pricing rules by name when the data
  identifies them as concentration points.
- Use the free-text facility notes as qualitative context to suggest likely
  root causes, but label them as possibilities, not confirmed causes.
- Keep the entire brief under 350 words.

Produce the brief in exactly these four sections (use these headers):

1. What stands out — the most material anomalies vs lane baselines, with the
   headline leakage figure and OTD.
2. Where it's concentrated — which lanes, carriers, and pricing rules account
   for most of the exceptions and excess cost.
3. What to investigate — specific, prioritized investigation points, informed by
   the facility notes where relevant.
4. Recommended next actions — concrete operational steps (e.g., carrier review,
   rate re-negotiation on a named lane, pricing-rule audit).
```

### 7.4 Output
Return the brief as a markdown string. `app.py` renders it with `st.markdown`.

### 7.5 Guardrails
- Wrap the LLM call in try/except; on failure show a friendly message and let the rest of the app keep working.
- Set a low temperature (≈0.2) for consistency.
- Do not stream raw JSON to the user; render only the final brief.

### 7.6 Provider-agnostic integration
Put the actual API call behind a single function `call_llm(system_prompt, user_payload) -> str`, reading the key from `ANALYSIS_LLM_API_KEY`. Document in the README how to swap the provider/model in that one function so the user can point it at whichever model they use. Provide a working default implementation for one provider and a commented alternative.

---

## 8. Streamlit UI (`app.py`)

Single-page, top-to-bottom layout. Render results in this order:

**Header**
- Title: "Lane Cost & Exception Intelligence Assistant"
- Subtitle: "Identifies freight cost anomalies, lane-level performance issues, and recurring operational exceptions from shipment data."

**Sidebar**
- File uploader (CSV). A toggle "Use sample data" (default ON) loads `shipments_sample.csv`.
- Threshold controls bound to `config.py`: elevated multiplier, severe multiplier, min lane samples, late-rate threshold. Re-run analysis on change.

**Section 1 — KPI cards** (`st.metric` in a row)
Total shipments · OTD % · Weighted avg cost/mile · Total cost · Exceptions · **Estimated leakage ($)**.

**Section 2 — Cost anomaly overview**
- Plotly scatter or box: cost-per-mile distribution by lane, with each lane's median marked and flagged points highlighted (color by tier: elevated/severe).
- A bar chart of exception counts by type (cost-elevated, cost-severe, late, missed).

**Section 3 — Root-cause / concentration**
- Plotly bar charts: excess cost by carrier, exceptions by pricing_rule, exceptions by lane (top N).
- Accompanying tables for each grouping (count, rate, excess cost, late/missed).

**Section 4 — Missed & expensive**
- A highlighted table of the worst-quadrant shipments (late/missed AND cost-flagged), sorted by excess cost.

**Section 5 — AI operations brief**
- A button: "Generate operations brief". On click, assemble the context payload, call `llm_brief.generate_brief`, render the markdown. Show a spinner while running.

**Section 6 — Exception detail & export**
- A filterable table of all flagged shipments.
- A "Download exceptions (CSV)" button.

Keep styling clean and default; do not over-design.

---

## 9. README requirements (`README.md`)

Structure the README for a hiring manager skimming a GitHub repo:
- **Title & one-line subtitle** (as above).
- **Business problem** — 2–3 sentences framing freight cost leakage and service exceptions as a real operational problem (inspired by middle-mile carrier cost analysis).
- **What it does** — the four capabilities (KPIs, lane-relative anomaly detection, root-cause grouping, AI brief).
- **How the AI works** — explicitly state the separation: deterministic analytics compute every number; the LLM only narrates the computed results. Call this out as a deliberate design choice.
- **Key design decisions** — lane-relative thresholds (not global), minimum-sample guard, conservative leakage estimate, baseline-relative (not time-series) framing.
- **Screenshots** — placeholders referencing `screenshots/`.
- **Setup** — `pip install -r requirements.txt`, copy `.env.example` to `.env`, add key, `streamlit run app.py`.
- **Sample output** — note the estimated-leakage headline from the sample dataset.
- **Roadmap** — the v2 items from Section 12, clearly marked as not-yet-built.

---

## 10. Out of scope for v1 (do not build)

PDF/invoice extraction · OCR · real carrier APIs · live TMS/ERP integration · authentication · databases · ML models · multi-agent architecture · heavy UI theming. A working simple tool beats a half-built complex one.

---

## 11. Acceptance criteria (v1 is done when all are true)

1. App launches with `streamlit run app.py` and loads the sample dataset with no user file.
2. Uploading a valid CSV (matching the schema) replaces the sample data and re-runs cleanly.
3. Invalid/missing columns produce a clear, non-crashing error.
4. All six KPIs render, including the estimated-leakage dollar figure.
5. Cost anomalies are flagged **lane-relative**, with the minimum-sample guard active (no flags on thin lanes).
6. Late/missed exceptions and repeated-late carrier/lane flags are produced.
7. The "missed & expensive" table is populated from the sample data's planted anomalies.
8. Concentration tables/charts identify the planted carrier, lane, and pricing-rule clusters.
9. The "Generate operations brief" button returns a four-section brief that references real, computed figures and named concentration points — and states no number absent from the context.
10. `analytics.py` contains no LLM calls; `llm_brief.py` contains no pandas math.
11. Exceptions export to CSV.
12. README and `.env.example` are present and accurate.

---

## 12. Iteration roadmap (v2+ — do NOT build now)

- **Natural-language rate query layer** — let the user ask "which lanes rose most vs their baseline?" in plain English (this is the Carrier Rate Intelligence capability; it is intentionally deferred from v1).
- Period-over-period comparison (true "what changed" once two time windows exist).
- PDF/invoice ingestion and rate-card reconciliation.
- Real carrier-API rate benchmarking.
- Persistence and saved analyses.

Build v1 exactly as specified above first. Each roadmap item is a separate, later increment.
