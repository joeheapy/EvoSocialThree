"""
calculate_payoffs.py
Turn the LLM's real-unit estimates into pay-offs in £ millions.

For actor g and strategy k:

    improvement[g,k] = direction × delta[g,k]           (metric units, + is good)
    payoff[g,k]      = weight[g] × value_per_unit × improvement[g,k] − cost[g,k]

`direction` is −1 when the target is below the baseline (we want the metric to
fall) and +1 when it is above. There is no floor: a negative pay-off means the
strategy loses the actor money once its own valuation of the outcome is counted.
"""

from typing import List

from api.openai.infer_payoffs import ActorEntry


def improvement_direction(baseline: float, target: float) -> int:
    """−1 if improvement means lowering the metric, +1 if it means raising it."""
    return -1 if target < baseline else 1


def _ordered_range(low, central, high):
    """Return (low, high) around central, tolerating missing or swapped values."""
    lo = central if low is None else low
    hi = central if high is None else high
    return min(lo, hi, central), max(lo, hi, central)


def compute_payoffs(actors: List[ActorEntry], value_per_unit_gbp_m: float, direction: int) -> List[ActorEntry]:
    """Return copies of the actors with tidy ranges and payoff_epoch_0 set (£m)."""
    value = abs(float(value_per_unit_gbp_m))
    updated = []
    for actor in actors:
        weight = min(max(float(actor.weight), 0.0), 1.0)
        strategies = []
        for s in actor.strategies:
            cost = max(float(s.private_cost), 0.0)
            cost_low, cost_high = _ordered_range(s.cost_low, cost, s.cost_high)
            d_low, d_high = _ordered_range(s.delta_low, s.delta, s.delta_high)
            payoff = weight * value * direction * float(s.delta) - cost
            strategies.append(s.model_copy(update={
                "private_cost": cost,
                "cost_low": max(cost_low, 0.0),
                "cost_high": max(cost_high, 0.0),
                "delta_low": d_low,
                "delta_high": d_high,
                "payoff_epoch_0": payoff,
            }))
        updated.append(actor.model_copy(update={"weight": weight, "strategies": strategies}))
    return updated
