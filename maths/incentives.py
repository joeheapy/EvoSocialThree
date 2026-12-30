"""
incentives.py
Find the cheapest set of incentives that moves the system to its target.

The model
---------
Each actor g chooses among its strategies k. With fixed pay-offs, replicator
dynamics drives every actor towards its highest-pay-off strategy, so the
system's resting point is "each actor on its best strategy". Each actor's
pay-off depends only on its own choice, which makes the incentive problem
exact and cheap to solve:

* To make strategy k the winner for actor g, top up its pay-off until it beats
  the actor's best alternative by a small margin:
      incentive[g,k] = max(0, max_{j≠k} payoff[g,j] − payoff[g,k] + margin[g])
  This is zero only if k already leads by at least the margin: a strategy
  that is best by a hair still gets topped up, or the actor would take too
  long to settle on it. It can be paid as a subsidy for k, or applied as an
  equivalent penalty on the alternatives.

* Choosing one strategy per actor moves the metric by
      gain[g,k] = direction × (delta[g,k] − Σ_j delta[g,j] × share0[g,j])
  i.e. relative to what the actor does today.

* We want a choice per actor whose total gain closes the gap at the lowest
  total incentive: a multiple-choice knapsack. We solve it exactly with a
  Pareto-front dynamic programme (cheapest way to reach each level of gain),
  and, when the problem is small enough, also list the next-cheapest packages.
"""

from dataclasses import dataclass, field
from itertools import product
from typing import List, Optional

import numpy as np

MARGIN_FRACTION = 0.10      # winning strategy must lead by 10% of the actor's pay-off spread
ENUMERATION_LIMIT = 200_000  # list alternatives by brute force up to this many packages


@dataclass
class Package:
    choice: List[int]            # chosen strategy index per actor
    incentives: List[float]      # £m incentive per actor (0 if not needed)
    total_cost: float            # £m
    gain: float                  # metric units towards the target
    equilibrium_value: float     # metric value once actors settle


@dataclass
class IncentiveResult:
    feasible: bool               # can any package reach the target?
    best: Package                # cheapest package that reaches the target (or max progress if infeasible)
    no_incentive: Package        # where the system settles with no intervention
    alternatives: List[Package] = field(default_factory=list)
    frontier: List[Package] = field(default_factory=list)  # cheapest package for each level of progress
    margins: List[float] = field(default_factory=list)
    incentive_matrix: Optional[np.ndarray] = None  # G×K incentive needed to make k win


def actor_margins(payoff: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Margin by which a promoted strategy must beat the alternatives, per actor."""
    hi = np.where(valid, payoff, -np.inf).max(axis=1)
    lo = np.where(valid, payoff, np.inf).min(axis=1)
    spread = hi - lo
    scale = np.maximum(np.where(valid, np.abs(payoff), 0).max(axis=1), 1e-9)
    return np.maximum(MARGIN_FRACTION * spread, 0.01 * scale)


def incentive_matrix(payoff: np.ndarray, margins: np.ndarray) -> np.ndarray:
    """
    incentive[g,k]: £m needed for strategy k to beat actor g's other strategies
    by margins[g]. Also applies to the actor's current best strategy: if it
    leads by less than the margin (a near-tie), it is topped up too, because
    the dynamics settle slowly, or not within the simulated rounds, when two
    strategies pay almost the same.
    """
    G, K = payoff.shape
    out = np.zeros((G, K))
    for g in range(G):
        for k in range(K):
            others = np.delete(payoff[g], k)
            out[g, k] = max(0.0, others.max() - payoff[g, k] + margins[g])
    return out


def _package(choice, inc, gain, baseline, direction) -> Package:
    G = len(choice)
    incentives = [float(inc[g, choice[g]]) for g in range(G)]
    total_gain = float(sum(gain[g, choice[g]] for g in range(G)))
    return Package(
        choice=list(map(int, choice)),
        incentives=incentives,
        total_cost=float(sum(incentives)),
        gain=total_gain,
        equilibrium_value=float(baseline + direction * total_gain),
    )


def pareto_frontier(cost: np.ndarray, gain: np.ndarray):
    """
    Exact multiple-choice knapsack frontier.
    Returns a list of (total_cost, total_gain, choice) sorted by cost, where
    each entry achieves strictly more gain than every cheaper entry.
    """
    states = [(0.0, 0.0, ())]
    for g in range(cost.shape[0]):
        expanded = [
            (c + cost[g, k], v + gain[g, k], ch + (k,))
            for c, v, ch in states
            for k in range(cost.shape[1])
            if np.isfinite(cost[g, k])
        ]
        expanded.sort(key=lambda s: (s[0], -s[1]))
        states, best_gain = [], -np.inf
        for s in expanded:
            if s[1] > best_gain + 1e-12:
                states.append(s)
                best_gain = s[1]
    return states


def find_incentives(payoff: np.ndarray, delta: np.ndarray, share0: np.ndarray,
                    baseline: float, target: float, n_alternatives: int = 4,
                    valid: Optional[np.ndarray] = None) -> IncentiveResult:
    """`valid` (G×K bool) masks out padding strategies for actors with fewer options."""
    G, K = payoff.shape
    if valid is None:
        valid = np.ones((G, K), dtype=bool)
    payoff = np.where(valid, payoff, -np.inf)
    direction = -1 if target < baseline else 1
    gap = abs(target - baseline)

    current_effect = (delta * share0).sum(axis=1, keepdims=True)
    gain = direction * (delta - current_effect)

    margins = actor_margins(payoff, valid)
    inc = incentive_matrix(payoff, margins)
    inc[~valid] = np.inf

    no_incentive = _package(np.argmax(payoff, axis=1), np.zeros((G, K)), gain, baseline, direction)

    frontier_raw = pareto_frontier(inc, gain)
    frontier = [_package(ch, inc, gain, baseline, direction) for _, _, ch in frontier_raw]

    reaching = [p for p in frontier if p.gain >= gap - 1e-9]
    feasible = bool(reaching)
    best = reaching[0] if feasible else frontier[-1]

    alternatives = []
    if n_alternatives > 0 and feasible and K ** G <= ENUMERATION_LIMIT:
        choices = np.array(list(product(range(K), repeat=G)))
        idx = np.arange(G)
        total_cost = inc[idx, choices].sum(axis=1)
        total_gain = gain[idx, choices].sum(axis=1)
        ok = np.where((total_gain >= gap - 1e-9) & np.isfinite(total_cost))[0]
        for i in ok[np.argsort(total_cost[ok], kind="stable")]:
            if list(choices[i]) == best.choice:
                continue
            alternatives.append(_package(choices[i], inc, gain, baseline, direction))
            if len(alternatives) >= n_alternatives:
                break

    return IncentiveResult(
        feasible=feasible,
        best=best,
        no_incentive=no_incentive,
        alternatives=alternatives,
        frontier=frontier,
        margins=margins.tolist(),
        incentive_matrix=inc,
    )
