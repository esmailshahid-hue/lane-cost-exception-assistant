"""LLM narrative layer for the operations brief.

This module intentionally contains no pandas/statistical computation.
"""

from __future__ import annotations

import json
import os
from typing import Any

from dotenv import load_dotenv


SYSTEM_PROMPT = """You are a freight operations analyst assistant. You write concise operational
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
"""


def call_llm(system_prompt: str, user_payload: dict[str, Any]) -> str:
    """Call the configured LLM provider and return a markdown brief."""
    load_dotenv()
    api_key = os.getenv("ANALYSIS_LLM_API_KEY")
    if not api_key:
        raise RuntimeError("ANALYSIS_LLM_API_KEY is not set.")

    model = os.getenv("ANALYSIS_LLM_MODEL", "gpt-4o-mini")
    base_url = os.getenv("ANALYSIS_LLM_BASE_URL")

    from openai import OpenAI

    client_kwargs = {"api_key": api_key}
    if base_url:
        client_kwargs["base_url"] = base_url
    client = OpenAI(**client_kwargs)

    response = client.chat.completions.create(
        model=model,
        temperature=0.2,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": json.dumps(user_payload, default=str, indent=2),
            },
        ],
    )
    return response.choices[0].message.content or ""

    # Anthropic alternative:
    # from anthropic import Anthropic
    # client = Anthropic(api_key=api_key)
    # message = client.messages.create(
    #     model=os.getenv("ANALYSIS_LLM_MODEL", "claude-3-5-sonnet-latest"),
    #     temperature=0.2,
    #     max_tokens=900,
    #     system=system_prompt,
    #     messages=[{"role": "user", "content": json.dumps(user_payload, default=str, indent=2)}],
    # )
    # return message.content[0].text


def generate_brief(context: dict[str, Any]) -> str:
    """Generate the four-section markdown operations brief."""
    return call_llm(SYSTEM_PROMPT, context)
