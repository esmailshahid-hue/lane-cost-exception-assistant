# Lane Cost & Exception Intelligence Assistant

Identifies freight cost anomalies, lane-level performance issues, and recurring operational exceptions from shipment data.

## Business Problem

Freight teams can lose margin when premium rates, substitutions, surcharge tiers, and missed pickups hide inside shipment-level data. The operational question is not just "what cost more?" but "where did we pay above the lane norm and still get poor service?"

This portfolio MVP turns a shipment CSV into lane-relative cost leakage, delivery exception concentration, and a concise operations brief.

## What It Does

- Computes headline KPIs: shipment count, OTD, weighted cost per mile, total cost, exception count, and estimated leakage.
- Detects cost anomalies against each lane's own median cost per mile rather than a global threshold.
- Groups exceptions by lane, carrier, origin, destination, and pricing rule to show where the problem is concentrated.
- Generates an AI operations brief from computed results after the user clicks the brief button.

## How The AI Works

The app deliberately separates deterministic analytics from narration. `analytics.py` computes every KPI, anomaly flag, excess-cost estimate, concentration table, and delivery exception using pandas and threshold logic. `llm_brief.py` receives a compact summary dict and only writes the markdown brief.

The LLM must not calculate, estimate, or invent figures. Every number in the brief comes from the Python analytics context.

## Key Design Decisions

- Lane-relative thresholds: cost per mile is compared to the shipment's own lane median, not a global benchmark.
- Minimum-sample guard: lanes with fewer than five shipments are marked as insufficient history and are not eligible for cost-anomaly flags.
- Conservative leakage estimate: excess cost is counted only for flagged shipments and benchmarked to lane median cost per mile.
- Baseline-relative framing: v1 analyzes a single dataset against per-lane baselines, so it avoids time-series "what changed" claims.

## Screenshots

Add demo screenshots to `screenshots/`:

- `screenshots/kpi-summary.png`
- `screenshots/cost-anomaly-overview.png`
- `screenshots/operations-brief.png`

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# Add ANALYSIS_LLM_API_KEY to .env if you want to generate the AI brief.
streamlit run app.py
```

The app loads `sample_data/shipments_sample.csv` by default. To regenerate the sample data:

```bash
python data_generator.py
```

## LLM Provider Configuration

The default implementation in `llm_brief.py` uses the OpenAI Python SDK with:

- `ANALYSIS_LLM_API_KEY`
- `ANALYSIS_LLM_MODEL`, defaulting to `gpt-4o-mini`
- Optional `ANALYSIS_LLM_BASE_URL` for OpenAI-compatible providers

To swap providers or models, edit only `call_llm(system_prompt, user_payload)` in `llm_brief.py`. A commented Anthropic-style alternative is included there as a starting point.

## Sample Output

The included sample dataset is generated with planted anomalies: premium Apex Freight moves on selected lanes, a recent West-region late-rate pocket, missed-and-expensive shipments, and elevated costs tied to `Fuel-Surcharge-Tier2`.

With the default thresholds, the current sample analysis surfaces estimated leakage of `$203,682.98` and populates the "Missed & expensive" table.

## Roadmap

These items are intentionally not built in v1:

- Natural-language rate query layer for questions such as "which lanes rose most vs their baseline?"
- Period-over-period comparison once two time windows exist.
- PDF/invoice ingestion and rate-card reconciliation.
- Real carrier-API rate benchmarking.
- Persistence and saved analyses.

## Out Of Scope For V1

PDF/invoice extraction, OCR, real carrier APIs, live TMS/ERP integration, authentication, databases, machine-learning models, multi-agent architecture, and heavy UI theming.
