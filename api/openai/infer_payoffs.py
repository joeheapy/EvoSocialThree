"""
infer_payoffs.py
Estimate real-unit Δ-effects, private costs (£m) and actor weights for every
(actor, strategy) produced by the actor-identification step, plus the social
value of one unit of improvement, then calculate pay-offs in £ millions.

Public function:
    infer_payoffs(problem_description, actors_json, objective) -> PayoffsResponse | None
"""

from __future__ import annotations

import os
from typing import List, Optional

from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

# Data models
#
# All quantities are in real units so that pay-offs and incentives can be read
# as money:
#   * delta (and its range) is in the units of the selected outcome metric
#     (e.g. "prisoners", "% of children"), signed as a change in the metric.
#   * private_cost (and its range) is in £ millions over the target timeframe.
#   * value_per_unit_gbp_m (problem level) converts one unit of improvement in
#     the metric into £ millions of social value.
#   * payoff_epoch_0 = weight × value_per_unit × improvement − private_cost (£m)
class Strategy(BaseModel):
    id: str = Field(description="Strategy ID in the format '[actorID-index]' (e.g., 'CG-1')")
    description: str = Field(description="Brief description of the strategy")
    commitment_level: str = Field(description="Level of commitment: 'High', 'Medium', or 'Low'")
    delta: float = Field(
        description="Central estimate of the change in the outcome metric, in the metric's own units, "
                    "if this actor put all of its effort into this strategy for the whole timeframe. "
                    "Signed as a change in the metric (negative lowers the metric, positive raises it)."
    )
    delta_low: Optional[float] = Field(default=None, description="Lower end of the plausible range for delta")
    delta_high: Optional[float] = Field(default=None, description="Upper end of the plausible range for delta")
    private_cost: float = Field(
        description="Central estimate of the cost to the actor in £ millions over the timeframe, "
                    "including monetised political/reputational cost. Never negative."
    )
    cost_low: Optional[float] = Field(default=None, description="Low plausible cost, £ millions")
    cost_high: Optional[float] = Field(default=None, description="High plausible cost, £ millions")
    # Calculated in maths/calculate_payoffs.py (not by the LLM)
    payoff_epoch_0: Optional[float] = Field(
        default=None,
        description="Calculated: weight × value_per_unit × improvement − private_cost, in £ millions"
    )
    # Set by the behaviour shares step
    behavior_share_epoch_0: Optional[float] = Field(
        default=None,
        description="Proportion of actor's behaviour allocated to this strategy at epoch 0"
    )


class ActorEntry(BaseModel):
    sector: str
    role_in_alleviating_child_poverty: str
    actor_index: str
    actor_id: str
    weight: float = Field(
        description="How strongly the actor values improvement in the outcome target. "
                    "Value between 0 and 1, where 1 means they value it at its full social value "
                    "and 0 means they are indifferent to it."
    )
    strategies: List[Strategy]


class PayoffsResponse(BaseModel):
    value_per_unit_gbp_m: float = Field(
        description="Social value, in £ millions, of improving the outcome metric by one unit "
                    "(e.g. the public cost avoided per prisoner fewer). Always positive."
    )
    value_per_unit_low: Optional[float] = Field(default=None, description="Lower end of the plausible range for value_per_unit_gbp_m")
    value_per_unit_high: Optional[float] = Field(default=None, description="Upper end of the plausible range for value_per_unit_gbp_m")
    value_rationale: str = Field(description="One or two sentences explaining the value_per_unit_gbp_m estimate")
    actors: List[ActorEntry] = Field(description="List of actors with payoff data")


# Prompt template
_PAYOFF_PROMPT = """
You are a UK social-policy analyst building a quantitative evolutionary game theory model.
Your estimates feed a model that searches for the cheapest incentives that get the system to its target,
so they must be in REAL UNITS and realistically calibrated. It is fine (and useful) if, without incentives,
the actors' cheapest options do not reach the target.

**Problem**
{problem_description}

**Outcome metric**
- Metric: {metric_name}
- Unit: {unit}
- Current value (baseline): {baseline}
- Target value: {target} (the target is to make the metric go {direction_word})
- Gap to close: {gap} {unit}
- Timeframe: {timeframe_years} years

**Task 1: value of one unit of improvement (one number for the whole problem)**
- **value_per_unit_gbp_m**: the social value, in £ millions, of improving the metric by ONE {unit}
  (for example public costs avoided plus wellbeing gains). Use UK evidence (e.g. HM Treasury Green Book,
  NAO, Home Office/MoJ unit cost estimates) where you can. Must be positive.
- **value_per_unit_low** and **value_per_unit_high**: the lower and upper ends of a plausible range for it.
- **value_rationale**: one or two sentences explaining it.

**Task 2: for every strategy, add these numbers**
1. **delta**: the change in the metric, in {unit}, if this actor put ALL of its relevant effort into this
   strategy for the whole timeframe, compared with doing nothing. Sign it as a change in the metric:
   negative lowers the metric, positive raises it. Effects of different actors add up.
   - Calibrate against the gap of {gap} {unit}. A single actor's most ambitious strategy might plausibly close
     somewhere from a few per cent to a large share of the gap, depending on how much leverage it really has.
     Low-commitment strategies usually have small effects and can even move the metric the wrong way.
   - Do NOT inflate effects to make the target reachable; be realistic.
2. **delta_low** and **delta_high**: the lower and upper ends of a plausible range around delta.
3. **private_cost**: the cost to THIS actor in £ millions over the timeframe. Include direct spending,
   opportunity cost and a monetised estimate of political or reputational cost. Never negative.
   Higher commitment normally costs more. Use realistic magnitudes for the actor (a charity's budget is not
   a government department's).
4. **cost_low** and **cost_high**: a plausible range around private_cost.

**Task 3: one weight per actor**
- **weight** (0.0 to 1.0): the share of the social value of improvement that this actor actually counts
  in its own decisions. Base it on its UK track record (budgets, sustained actions), not rhetoric.
  0.8-1.0 strong genuine commitment; 0.5-0.7 moderate; 0.2-0.4 limited; 0.0-0.1 indifferent.

**Input actors and strategies**
{actors_block}

**Output requirements**
- Return a JSON object with value_per_unit_gbp_m, value_per_unit_low, value_per_unit_high,
  value_rationale and an "actors" array.
- Keep every existing field (sector, role..., actor_index, actor_id, strategy id, description,
  commitment_level) exactly as given; add weight at actor level and the numeric fields to each strategy.
- Do not add payoff_epoch_0 or behavior_share_epoch_0; they are calculated later.

{format_instructions}
"""

# LangChain helpers
def _get_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model_name="gpt-4o",
        temperature=0.1,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
    )

def _get_parser() -> PydanticOutputParser:
    return PydanticOutputParser(pydantic_object=PayoffsResponse)

def _get_payoff_chain():
    """Return an LLM chain that maps actors → payoffs."""
    llm = _get_llm()
    parser = _get_parser()
    prompt = ChatPromptTemplate.from_template(
        _PAYOFF_PROMPT,
        partial_variables={"format_instructions": parser.get_format_instructions()}
    )
    return prompt | llm | parser

# Public API
def infer_payoffs(problem_description: str, actors_json: str, objective: dict) -> Optional[PayoffsResponse]:
    """
    Estimate real-unit deltas, costs and weights for every (actor, strategy),
    then calculate pay-offs in £ millions.

    Parameters
    ----------
    problem_description : str
        The free-text problem fed into the earlier steps.
    actors_json : str
        JSON list of ActorEntry objects from the actor-identification step.
    objective : dict
        The selected outcome target with keys metric_name, unit, baseline,
        target and timeframe_years.

    Returns
    -------
    PayoffsResponse with payoff_epoch_0 filled in, or None on failure.
    """
    from maths.calculate_payoffs import compute_payoffs, improvement_direction

    baseline = float(objective["baseline"])
    target = float(objective["target"])
    direction = improvement_direction(baseline, target)
    chain = _get_payoff_chain()

    try:
        result = chain.invoke({
            "problem_description": problem_description,
            "metric_name": objective.get("metric_name", "the outcome metric"),
            "unit": objective.get("unit") or "units",
            "baseline": f"{baseline:g}",
            "target": f"{target:g}",
            "direction_word": "down" if direction < 0 else "up",
            "gap": f"{abs(target - baseline):g}",
            "timeframe_years": objective.get("timeframe_years", 5),
            "actors_block": actors_json,
        })
    except Exception as e:
        print(f"Error in payoffs chain: {e}")
        import traceback
        traceback.print_exc()
        return None

    if not result or not result.actors:
        return None

    result.actors = compute_payoffs(result.actors, result.value_per_unit_gbp_m, direction)
    # Tidy the value range: positive, ordered, and containing the central value
    v = abs(result.value_per_unit_gbp_m)
    lo = abs(result.value_per_unit_low) if result.value_per_unit_low is not None else v
    hi = abs(result.value_per_unit_high) if result.value_per_unit_high is not None else v
    result.value_per_unit_gbp_m = v
    result.value_per_unit_low, result.value_per_unit_high = min(lo, hi, v), max(lo, hi, v)
    return result


# Example CLI usage
if __name__ == "__main__":
    import json, sys
    _problem = sys.argv[1]
    _objective = json.loads(sys.argv[2])
    _actors = json.loads(sys.stdin.read())
    enriched = infer_payoffs(_problem, json.dumps(_actors, indent=2), _objective)
    print(enriched.model_dump_json(indent=2) if enriched else "null")
