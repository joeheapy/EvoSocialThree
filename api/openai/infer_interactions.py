"""
infer_interactions.py
Estimate the most important interactions between actors' strategies, so the
simulation can capture complementarity, crowding out and joint effects.

Two kinds:
  * payoff: if the source actor fully adopted the source strategy, the target
    actor's pay-off from the target strategy would change by `value` £m.
  * effect: if both strategies were fully adopted together, the outcome metric
    would change by an extra `value` (metric units) on top of their separate effects.

Public function:
    infer_interactions(problem_description, actors, objective, value_per_unit) -> list[dict]
"""

from __future__ import annotations

import json
import os
from typing import List, Literal, Optional

from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

MAX_INTERACTIONS = 12


class Interaction(BaseModel):
    source: str = Field(description="Strategy id of the strategy that causes the interaction, e.g. 'LA-1'")
    target: str = Field(description="Strategy id of a strategy belonging to a DIFFERENT actor, e.g. 'CH-1'")
    kind: Literal["payoff", "effect"] = Field(description="'payoff' or 'effect'")
    value: float = Field(description="Central estimate: £ millions for 'payoff', metric units for 'effect'")
    low: Optional[float] = Field(default=None, description="Lower end of the plausible range")
    high: Optional[float] = Field(default=None, description="Upper end of the plausible range")
    rationale: str = Field(description="One sentence explaining the interaction")


class InteractionsResponse(BaseModel):
    interactions: List[Interaction] = Field(description="The most important interactions; may be empty")


_PROMPT = """
You are a UK social-policy analyst building a quantitative evolutionary game theory model.
So far the model treats every actor as independent. Identify where that is clearly wrong:
where one actor's choice changes another actor's incentives or the joint effect on the outcome.

**Problem**
{problem_description}

**Outcome metric**: {metric_name} ({unit}); baseline {baseline}, target {target}, over {timeframe_years} years.
Social value of one {unit} of improvement: £{value_per_unit}m.

**Actors and strategies** (delta in {unit}; costs and pay-offs in £m over the timeframe)
{actors_block}

**Task**
List up to {max_interactions} of the MOST important interactions between strategies of DIFFERENT actors.
Only include interactions that are substantive and well-grounded in how the UK system works; an empty list is fine.

Two kinds:
1. **payoff**: if the source actor fully adopted the source strategy, the TARGET actor's pay-off from the
   target strategy would change by `value` £ millions over the timeframe. Positive = it becomes more
   attractive (shared infrastructure, referrals, political cover, co-funding). Negative = less attractive
   (competition for the same budget or staff, crowding out, blame-shifting). Size it against the target
   strategy's own cost and pay-off shown above.
2. **effect**: if BOTH strategies were fully adopted together, the metric would change by an extra `value`
   {unit} on top of their separate deltas (sign it as a change in the metric, like delta). Use this for
   genuine joint effects, e.g. one service only works when another provides capacity.

For each interaction give value, low and high (a plausible range) and a one-sentence rationale.
Use strategy ids exactly as given.

{format_instructions}
"""


def _format_actors(actors) -> str:
    lines = []
    for a in actors:
        lines.append(f"{a.sector} ({a.actor_id}), weight {a.weight:.2f}")
        for s in a.strategies:
            lines.append(f"  - {s.id} [{s.commitment_level}] delta {s.delta:+,.4g}, cost £{s.private_cost:,.4g}m, "
                         f"pay-off £{(s.payoff_epoch_0 or 0):,.4g}m: {s.description}")
    return "\n".join(lines)


def infer_interactions(problem_description: str, actors, objective: dict, value_per_unit: float) -> List[dict]:
    """Return validated interaction records (dicts); empty list on failure."""
    parser = PydanticOutputParser(pydantic_object=InteractionsResponse)
    prompt = ChatPromptTemplate.from_template(
        _PROMPT, partial_variables={"format_instructions": parser.get_format_instructions()})
    llm = ChatOpenAI(model_name="gpt-4o", temperature=0.1, openai_api_key=os.getenv("OPENAI_API_KEY"))
    try:
        result = (prompt | llm | parser).invoke({
            "problem_description": problem_description,
            "metric_name": objective.get("metric_name", "the outcome metric"),
            "unit": objective.get("unit") or "units",
            "baseline": f"{objective['baseline']:g}",
            "target": f"{objective['target']:g}",
            "timeframe_years": objective.get("timeframe_years", 5),
            "value_per_unit": f"{value_per_unit:g}",
            "actors_block": _format_actors(actors),
            "max_interactions": MAX_INTERACTIONS,
        })
    except Exception as e:
        print(f"Error in interactions chain: {e}")
        return []
    return validate_interactions([i.model_dump() for i in result.interactions], actors)


def validate_interactions(items: List[dict], actors) -> List[dict]:
    """Keep interactions between known strategies of different actors; order ranges; drop duplicates."""
    owner = {s.id: a.actor_id for a in actors for s in a.strategies}
    kept, seen = [], set()
    for it in items:
        src, tgt, kind = it.get("source"), it.get("target"), it.get("kind")
        if src not in owner or tgt not in owner or owner[src] == owner[tgt] or kind not in ("payoff", "effect"):
            continue
        key = (kind, src, tgt) if kind == "payoff" else (kind,) + tuple(sorted([src, tgt]))
        if key in seen:
            continue
        seen.add(key)
        v = float(it.get("value") or 0.0)
        lo = v if it.get("low") is None else float(it["low"])
        hi = v if it.get("high") is None else float(it["high"])
        kept.append({**it, "value": v, "low": min(lo, hi, v), "high": max(lo, hi, v)})
        if len(kept) >= MAX_INTERACTIONS:
            break
    return kept
