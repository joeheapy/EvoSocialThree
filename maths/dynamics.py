"""
dynamics.py
Replicator dynamics with interactions between actors, written once with
autograd.numpy so the same code runs the simulation and gives exact gradients
for the incentive optimiser (maths/dynamic_optimiser.py).

Shapes: G actors × K strategies, with optional leading batch dimensions
(e.g. N uncertainty draws). Shares sum to 1 over K for each actor.

Pay-off (£m) of actor g playing k, given everyone's current shares s:
    payoff[g,k] = base[g,k] + incentive[g,k] + Σ_{h,j} A[g,k,h,j] × s[h,j]
    A[g,k,h,j] is the change in g's pay-off from k when actor h fully adopts j
    (positive: complementary, e.g. shared infrastructure; negative: crowding out).

Metric:
    P = baseline + Σ delta[g,k] (s[g,k] − s0[g,k])
                 + Σ E[g,k,h,j] (s[g,k] s[h,j] − s0[g,k] s0[h,j])
    E[g,k,h,j] is the extra change in the metric when g plays k and h plays j
    together, on top of their separate effects (each pair stored once).

Update (per actor, exponential replicator):
    s[g,k] ← s[g,k] × exp(η (payoff[g,k] − avg_g) / spread[g]), then renormalise.
"""

from dataclasses import dataclass
from typing import Optional

import autograd.numpy as anp
import numpy as np

LEARNING_RATE = 2.0
MIN_SHARE = 1e-6


@dataclass
class Interactions:
    A: Optional[np.ndarray] = None   # G×K×G×K pay-off interactions (£m)
    E: Optional[np.ndarray] = None   # G×K×G×K effect synergies (metric units)

    @property
    def empty(self) -> bool:
        return (self.A is None or not np.any(self.A)) and (self.E is None or not np.any(self.E))


def payoffs(base, incentive, A, share):
    p = base + incentive
    if A is not None:
        p = p + anp.einsum('...gkhj,...hj->...gk', A, share)
    return p


def metric(baseline, delta, E, share, share0):
    P = baseline + anp.sum(delta * (share - share0), axis=(-2, -1))
    if E is not None:
        P = P + anp.einsum('...gkhj,...gk,...hj->...', E, share, share) \
              - anp.einsum('...gkhj,...gk,...hj->...', E, share0, share0)
    return P


def payoff_spread(base, valid):
    """Per-actor spread of base pay-offs (…×G×1), used to make speed unit-free."""
    hi = np.where(valid, base, -np.inf).max(axis=-1, keepdims=True)
    lo = np.where(valid, base, np.inf).min(axis=-1, keepdims=True)
    spread = hi - lo
    return np.where(spread > 1e-12, spread, 1.0)


def step(share, payoff, spread, valid):
    avg = anp.sum(share * payoff, axis=-1, keepdims=True)
    share = share * anp.exp(anp.clip(LEARNING_RATE * (payoff - avg) / spread, -50, 50))
    share = anp.maximum(share, MIN_SHARE) * valid
    return share / anp.sum(share, axis=-1, keepdims=True)


def simulate(base, delta, share0, valid, baseline, incentive=0.0, A=None, E=None,
             epochs=300, spread=None, record=False, tol=1e-7):
    """
    Run the dynamics. Differentiable in `incentive` when record is False and
    tol is None (fixed number of epochs). Returns (final share, final metric),
    plus (metric series, share history) when record is True.
    """
    if spread is None:
        spread = payoff_spread(base, valid)
    share = share0 * 1.0
    series, history = [], []
    for _ in range(epochs):
        if record:
            series.append(metric(baseline, delta, E, share, share0))
            history.append(share)
        new = step(share, payoffs(base, incentive, A, share), spread, valid)
        if tol is not None and np.max(np.abs(np.asarray(new) - np.asarray(share))) < tol:
            share = new
            break
        share = new
    final_P = metric(baseline, delta, E, share, share0)
    if record:
        series.append(final_P)
        history.append(share)
        return share, final_P, series, history
    return share, final_P
