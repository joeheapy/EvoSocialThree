"""
dynamics.py
How take-up changes over time, written once with autograd.numpy so the same
code runs the simulation and gives exact gradients for the incentive
optimiser (maths/optimiser.py).

Shapes: G actors × K strategies, with optional leading batch dimensions
(e.g. N uncertainty draws). Take-up sums to 1 over K for each actor.

Each round, a fixed fraction (ADJUSTMENT_RATE) of every sector reconsiders
and chooses afresh by the logit rule in maths/choice.py, given the pay-offs,
incentives and what the other sectors are doing now:

    take_up ← (1 − rate) × take_up + rate × logit(payoff + const + incentive + A·take_up)

Without interactions the system moves steadily to one resting point. With
interactions (A) the resting point can depend on where it starts, so
`end_states` checks from several starting points.

Metric:
    P = baseline + Σ delta[g,k] (s[g,k] − s0[g,k])
                 + Σ E[g,k,h,j] (s[g,k] s[h,j] − s0[g,k] s0[h,j])
    E[g,k,h,j] is the extra change in the metric when g plays k and h plays j
    together, on top of their separate effects (each pair stored once).
"""

import autograd.numpy as anp
import numpy as np
from autograd.extend import defvjp, primitive

from maths.choice import Calibration, take_up

ADJUSTMENT_RATE = 0.25     # share of each sector that reconsiders each round
SETTLE_ROUNDS = 80         # rounds after which the system has settled (0.75^80 ≈ 1e-10)


def metric(baseline, delta, E, share, share0):
    P = baseline + anp.sum(delta * (share - share0), axis=(-2, -1))
    if E is not None:
        P = P + anp.einsum('...gkhj,...gk,...hj->...', E, share, share) \
              - anp.einsum('...gkhj,...gk,...hj->...', E, share0, share0)
    return P


def chosen(base, cal: Calibration, incentive, A, share, valid):
    """Take-up among those reconsidering now."""
    u = base + cal.const + incentive
    if A is not None:
        u = u + anp.einsum('...gkhj,...hj->...gk', A, share)
    return take_up(u, cal.tau, valid)


def settled_without_interactions(base, cal: Calibration, incentive, valid):
    """Where the system rests when no actor's pay-offs depend on the others."""
    return take_up(base + cal.const + incentive, cal.tau, valid)


def simulate(base, delta, share0, valid, baseline, cal: Calibration, incentive=0.0, A=None, E=None,
             rounds=SETTLE_ROUNDS, record=False, tol=1e-9, start=None):
    """
    Run the dynamics from `start` (default: today's take-up). Differentiable in
    `incentive` when record is False and tol is None. Returns (final take-up,
    final metric), plus (metric series, take-up history) when record is True.
    """
    share = share0 * 1.0 if start is None else start
    series, history = [], []
    for _ in range(rounds):
        if record:
            series.append(metric(baseline, delta, E, share, share0))
            history.append(share)
        new = (1 - ADJUSTMENT_RATE) * share + ADJUSTMENT_RATE * chosen(base, cal, incentive, A, share, valid)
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


def settle(base, delta, share0, valid, baseline, cal: Calibration, incentive=0.0, A=None, E=None,
           rounds=SETTLE_ROUNDS):
    """Settled take-up and metric; exact (no simulation) when there are no pay-off interactions."""
    if A is None:
        share = settled_without_interactions(base, cal, incentive, valid)
        return share, metric(baseline, delta, E, share, share0)
    if np.ndim(base) == 2 and not np.isscalar(incentive):
        # Single model: differentiable at the resting point (see resting_point)
        share = resting_point(incentive, base, share0, valid, cal, A)
        return share, metric(baseline, delta, E, share, share0)
    return simulate(base, delta, share0, valid, baseline, cal, incentive, A, E, rounds=rounds, tol=None)


@primitive
def resting_point(incentive, base, share0, valid, cal: Calibration, A, tol=1e-12, max_rounds=5000):
    """
    Where the dynamics settle from today's take-up (G×K), for one model with
    interactions. Gradients with respect to `incentive` come from the implicit
    function theorem at the resting point s = F(s, incentive), F being the
    logit choice, rather than from differentiating every simulated round.
    """
    key = b''.join(np.ascontiguousarray(x, dtype=float).tobytes()
                   for x in (incentive, base, share0, valid, cal.tau, cal.const, A))
    if key in _RESTING_CACHE:
        return _RESTING_CACHE[key]
    share = np.asarray(share0, dtype=float)
    for _ in range(max_rounds):
        new = (1 - ADJUSTMENT_RATE) * share + ADJUSTMENT_RATE * np.asarray(
            chosen(base, cal, incentive, A, share, valid))
        if np.max(np.abs(new - share)) < tol:
            break
        share = new
    if len(_RESTING_CACHE) > 16:
        _RESTING_CACHE.clear()
    _RESTING_CACHE[key] = new
    return new


# The optimiser asks for the same point several times (spend, target and their
# gradients), so the last few resting points are kept.
_RESTING_CACHE = {}


def _resting_point_vjp(share, incentive, base, share0, valid, cal, A, tol=1e-12, max_rounds=5000):
    G, K = share.shape
    # Logit Jacobian per actor: dF[g,k]/du[g,l] = F[g,k] (1[k=l] − F[g,l]) / tau[g]
    D = (share[:, :, None] * (np.eye(K)[None] - share[:, None, :])) / cal.tau[:, None, None]
    D = D * valid[:, :, None] * valid[:, None, :]
    J_pi = np.zeros((G * K, G * K))                  # dF/dincentive (block diagonal)
    for g in range(G):
        J_pi[g * K:(g + 1) * K, g * K:(g + 1) * K] = D[g]
    J_s = J_pi @ A.reshape(G * K, G * K)              # dF/ds, through u = … + A·s
    M = np.eye(G * K) - J_s

    def vjp(v):
        w = np.linalg.solve(M.T, np.ravel(v))
        return (J_pi.T @ w).reshape(G, K)
    return vjp


defvjp(resting_point, _resting_point_vjp)


def end_states(base, delta, share0, valid, baseline, cal: Calibration, incentive=0.0, A=None, E=None,
               rounds=4 * SETTLE_ROUNDS):
    """
    Settled metric values from several starting points: today's take-up, an
    even split, and every sector mostly on strategy k (for each k). Different
    values mean the system has more than one resting point, so where it ends
    up depends on its history. Only possible when actors interact.
    """
    if A is None:
        return [float(settle(base, delta, share0, valid, baseline, cal, incentive, A, E)[1])]
    K = share0.shape[-1]
    even = valid / valid.sum(axis=-1, keepdims=True)
    starts = [share0, even]
    for k in range(K):
        s = np.where(valid, 0.1 / np.maximum(valid.sum(axis=-1, keepdims=True) - 1, 1), 0.0)
        s[..., k] = np.where(valid[..., k], 0.9, 0.0)
        starts.append(s / s.sum(axis=-1, keepdims=True))
    return [float(simulate(base, delta, share0, valid, baseline, cal, incentive, A, E,
                           rounds=rounds, start=st)[1]) for st in starts]
