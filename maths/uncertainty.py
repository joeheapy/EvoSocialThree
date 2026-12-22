"""
uncertainty.py
Monte Carlo check of how robust the incentive recommendations are to the
LLM's estimates.

Each draw samples a plausible version of the model:
  * delta and private cost from a triangular distribution over the LLM's
    low / central / high estimates,
  * the social value per unit from its low / central / high range (or ±25% if
    the LLM gave none),
  * each actor's weight with ±10% noise (no range is estimated for weights).

Because each actor's pay-off depends only on its own choice, where the system
settles in a draw is exact: every actor ends on its highest pay-off strategy
(including any incentive). So each draw is evaluated directly, without running
the step-by-step dynamics.

Outputs:
  * how often the system reaches the target with no incentives, and with the
    recommended (central-estimate) package,
  * how often each actor still switches to the encouraged strategy,
  * the spread of the cheapest package's cost if we knew the true numbers,
  * a "robust" package: the cheapest one found that reaches the target in at
    least CONFIDENCE of draws. Candidate strategy mixes come from re-optimising
    individual draws; each actor's incentive is set at a quantile of what the
    draws need, then lowered actor by actor while success holds. Incentives are
    fitted on one set of draws and the success rate is measured on a separate
    set, so it is not flattered by overfitting. It is a good package, not a
    proven optimum.
"""

from collections import Counter
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from maths.incentives import find_incentives

N_DRAWS = 2000            # draws used to fit and evaluate packages (half each)
N_REOPTIMISE = 200        # draws in which the cheapest package is re-optimised
CONFIDENCE = 0.90         # robust package must succeed in this share of draws
WEIGHT_NOISE = 0.10       # ± relative noise on actor weights
VALUE_FALLBACK = 0.25     # ± relative range on value per unit if none estimated
MAX_CANDIDATES = 20
QUANTILES = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99, 1.0]
SEED = 12345              # fixed so repeated runs give the same answer


@dataclass
class UncertainInputs:
    delta: np.ndarray        # G×K central
    delta_lo: np.ndarray
    delta_hi: np.ndarray
    cost: np.ndarray
    cost_lo: np.ndarray
    cost_hi: np.ndarray
    weight: np.ndarray       # G
    value: float
    value_lo: Optional[float]
    value_hi: Optional[float]
    share0: np.ndarray
    valid: np.ndarray
    baseline: float
    target: float


def _triangular(rng, lo, mode, hi, size):
    """Vectorised triangular sampling that tolerates lo == hi."""
    lo, mode, hi = np.broadcast_arrays(lo, mode, hi)
    width = hi - lo
    u = rng.random(size)
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(width > 0, (mode - lo) / width, 0.5)
        left = lo + np.sqrt(u * width * (mode - lo))
        right = hi - np.sqrt((1 - u) * width * (hi - mode))
    return np.where(width > 0, np.where(u < f, left, right), lo)


def sample(inp: UncertainInputs, n: int, rng):
    """Return drawn (delta, payoff) arrays of shape n×G×K."""
    G, K = inp.delta.shape
    direction = -1 if inp.target < inp.baseline else 1
    delta = _triangular(rng, inp.delta_lo, inp.delta, inp.delta_hi, (n, G, K))
    cost = np.maximum(_triangular(rng, inp.cost_lo, inp.cost, inp.cost_hi, (n, G, K)), 0.0)
    v_lo = inp.value_lo if inp.value_lo is not None else inp.value * (1 - VALUE_FALLBACK)
    v_hi = inp.value_hi if inp.value_hi is not None else inp.value * (1 + VALUE_FALLBACK)
    value = _triangular(rng, min(v_lo, inp.value), inp.value, max(v_hi, inp.value), (n, 1, 1))
    weight = inp.weight[None, :, None] * rng.uniform(1 - WEIGHT_NOISE, 1 + WEIGHT_NOISE, (n, G, 1))
    weight = np.clip(weight, 0.0, 1.0)
    payoff = weight * np.abs(value) * direction * delta - cost
    payoff = np.where(inp.valid[None], payoff, -np.inf)
    return delta, payoff


def settle(inp: UncertainInputs, delta, payoff, incentives: np.ndarray):
    """Where the system settles in each draw. Returns (metric values, choices n×G)."""
    choice = np.argmax(payoff + incentives[None], axis=2)
    chosen = np.take_along_axis(delta, choice[:, :, None], axis=2)[:, :, 0]
    current = (delta * inp.share0[None]).sum(axis=2)
    values = inp.baseline + (chosen - current).sum(axis=1)
    return values, choice


def _reached(inp, values):
    direction = -1 if inp.target < inp.baseline else 1
    return direction * (values - inp.target) >= -1e-9


def _spread(values):
    p10, p50, p90 = np.percentile(values, [10, 50, 90])
    return {"p10": float(p10), "p50": float(p50), "p90": float(p90)}


def _required_incentive(payoff, choice, margins):
    """£m each draw needs, per actor, to make the chosen strategy win (n×G)."""
    n, G, K = payoff.shape
    idx = np.arange(G)
    own = payoff[:, idx, choice]
    others = payoff.copy()
    others[:, idx, choice] = -np.inf
    need = others.max(axis=2) - own + margins[None]
    already_best = own >= others.max(axis=2)
    return np.where(already_best, 0.0, np.maximum(need, 0.0))


def _incentive_matrix(choice, amounts, shape):
    pi = np.zeros(shape)
    pi[np.arange(len(choice)), choice] = amounts
    return pi


def _success(inp, delta, payoff, choice, amounts):
    G, K = inp.delta.shape
    values, _ = settle(inp, delta, payoff, _incentive_matrix(choice, amounts, (G, K)))
    return float(_reached(inp, values).mean())


def _refine(inp, delta, payoff, choice, need, amounts, buffer=0.0):
    """
    Lower actors' incentives one at a time, largest saving first, while the
    fitting draws still succeed at CONFIDENCE plus a small buffer.
    """
    amounts = amounts.copy()
    improved = True
    while improved:
        improved = False
        options = []
        for g in range(len(amounts)):
            for q in QUANTILES:
                lower = float(np.quantile(need[:, g], q))
                if lower < amounts[g] - 1e-9:
                    options.append((amounts[g] - lower, g, lower))
                    break
        for saving, g, lower in sorted(options, reverse=True):
            trial = amounts.copy()
            trial[g] = lower
            if _success(inp, delta, payoff, choice, trial) >= CONFIDENCE + buffer:
                amounts = trial
                improved = True
                break
    return amounts


def check_uncertainty(inp: UncertainInputs, central_choice: List[int], central_incentives: List[float],
                      margins: List[float]) -> dict:
    rng = np.random.default_rng(SEED)
    G, K = inp.delta.shape
    margins = np.asarray(margins)

    delta, payoff = sample(inp, N_DRAWS, rng)
    fit, test = slice(0, N_DRAWS // 2), slice(N_DRAWS // 2, N_DRAWS)

    # No incentives, and the central recommendation, across all draws
    free_values, _ = settle(inp, delta, payoff, np.zeros((G, K)))
    central_pi = _incentive_matrix(central_choice, central_incentives, (G, K))
    central_values, central_choices = settle(inp, delta, payoff, central_pi)
    switch_rate = (central_choices == np.asarray(central_choice)[None]).mean(axis=0)

    # Re-optimise in a subset of draws: what would the cheapest package cost if we knew the numbers?
    costs, candidates = [], Counter()
    for i in range(min(N_REOPTIMISE, N_DRAWS)):
        res = find_incentives(np.where(inp.valid, payoff[i], 0.0), delta[i], inp.share0,
                              inp.baseline, inp.target, n_alternatives=0, valid=inp.valid)
        if res.feasible:
            costs.append(res.best.total_cost)
            candidates[tuple(res.best.choice)] += 1
    feasible_rate = len(costs) / min(N_REOPTIMISE, N_DRAWS)

    # Robust package: for candidate strategy mixes, set each actor's incentive at a quantile of
    # what the fitting draws need, then measure success on the separate test draws.
    # Candidates: the central choice, the most common per-draw optima, and every central
    # package that overshoots the target (more progress buys a safety margin).
    direction = -1 if inp.target < inp.baseline else 1
    central_payoff = (inp.weight[:, None] * abs(inp.value) * direction * inp.delta - inp.cost)
    central = find_incentives(central_payoff, inp.delta, inp.share0, inp.baseline, inp.target,
                              n_alternatives=0, valid=inp.valid)
    gap = abs(inp.target - inp.baseline)
    overshoot = [tuple(p.choice) for p in central.frontier if p.gain >= gap - 1e-9]
    candidate_choices = ([tuple(central_choice)]
                         + [c for c, _ in candidates.most_common(MAX_CANDIDATES)]
                         + overshoot)
    best_robust = None
    for ch in dict.fromkeys(candidate_choices):
        ch = np.asarray(ch)
        need = _required_incentive(payoff[fit], ch, margins)
        for q in QUANTILES:
            amounts = np.quantile(need, q, axis=0)
            if _success(inp, delta[fit], payoff[fit], ch, amounts) < CONFIDENCE:
                continue
            amounts = _refine(inp, delta[fit], payoff[fit], ch, need, amounts)
            rate = _success(inp, delta[test], payoff[test], ch, amounts)
            if rate < CONFIDENCE:  # refinement too tight on unseen draws: use the plain quantile
                amounts = np.quantile(need, q, axis=0)
                rate = _success(inp, delta[test], payoff[test], ch, amounts)
            if rate >= CONFIDENCE:
                total = float(amounts.sum())
                if best_robust is None or total < best_robust["total_cost"]:
                    values, _ = settle(inp, delta[test], payoff[test], _incentive_matrix(ch, amounts, (G, K)))
                    best_robust = {"choice": ch.tolist(), "incentives": amounts.tolist(),
                                   "total_cost": total, "success_rate": rate, "values": values}
            break  # higher quantiles only cost more for this mix

    robust_values = best_robust.pop("values") if best_robust else None
    return {
        "n_draws": N_DRAWS,
        "confidence": CONFIDENCE,
        "no_incentive": {"success_rate": float(_reached(inp, free_values).mean()), **_spread(free_values)},
        "recommended": {"success_rate": float(_reached(inp, central_values).mean()),
                        **_spread(central_values), "switch_rate": switch_rate.tolist()},
        "cheapest_cost": ({"feasible_rate": feasible_rate, **_spread(np.asarray(costs))}
                          if costs else {"feasible_rate": 0.0}),
        "cheapest_costs": costs,
        "robust": best_robust,
        "robust_values": robust_values,
        "free_values": free_values,
        "central_values": central_values,
    }


# ---------------------------------------------------------------------------
# With interactions between actors
# ---------------------------------------------------------------------------
# An actor's best strategy then depends on the others, so each draw is settled
# by running the dynamics (batched over draws) rather than by taking each
# actor's best option, and the robust package comes from the gradient optimiser
# run over a batch of draws. Re-optimising every draw would take too long, so
# the "cheapest package if the true numbers were known" spread is not reported.

N_DRAWS_DYNAMIC = 400
N_FIT_DYNAMIC = 150
FIT_BUFFER = 0.03          # fit to 93% so the package clears 90% on unseen draws


def _sample_interactions(rng, central, lo, hi, n):
    if central is None:
        return None
    return _triangular(rng, lo, central, hi, (n,) + central.shape)


def check_uncertainty_dynamic(inp: UncertainInputs, A, A_lo, A_hi, E, E_lo, E_hi,
                              central_pi: np.ndarray, central_choice: List[int],
                              extra_warm_starts: Optional[List[np.ndarray]] = None) -> dict:
    """`extra_warm_starts`: e.g. the robust package from the no-interaction check."""
    from maths.dynamics import simulate
    from maths.dynamic_optimiser import optimise, VERIFY_EPOCHS

    rng = np.random.default_rng(SEED)
    n = N_DRAWS_DYNAMIC
    delta, payoff = sample(inp, n, rng)
    base = np.where(inp.valid[None], payoff, 0.0)
    A_d = _sample_interactions(rng, A, A_lo, A_hi, n)
    E_d = _sample_interactions(rng, E, E_lo, E_hi, n)

    def run(pi, idx=slice(None)):
        share, P = simulate(base[idx], delta[idx], inp.share0, inp.valid, inp.baseline, pi,
                            None if A_d is None else A_d[idx], None if E_d is None else E_d[idx],
                            epochs=VERIFY_EPOCHS)
        return np.asarray(share), np.asarray(P)

    G, K = inp.delta.shape
    _, free_values = run(np.zeros((G, K)))
    central_share, central_values = run(central_pi)
    switch_rate = (central_share.argmax(axis=2) == np.asarray(central_choice)[None]).mean(axis=0)

    fit, test = slice(0, N_FIT_DYNAMIC), slice(N_FIT_DYNAMIC, n)
    robust, robust_values = None, None
    warm = list(extra_warm_starts or []) + [central_pi * 2.0]
    # Fit on the fitting draws, check on the unseen ones; if it falls short there,
    # re-fit to a stricter level (at most twice).
    for extra in (0.0, 0.03, 0.06):
        required = min(CONFIDENCE + FIT_BUFFER + extra, 1.0)
        pkg = optimise(base[fit], delta[fit], inp.share0, inp.valid, inp.baseline, inp.target,
                       None if A_d is None else A_d[fit], None if E_d is None else E_d[fit],
                       warm_starts=warm, required=required)
        if not pkg.found:
            break
        share, values = run(pkg.incentive, test)
        rate = float(_reached(inp, values).mean())
        if rate >= CONFIDENCE:
            spend = float(np.mean(np.sum(pkg.incentive * share, axis=(1, 2))))
            robust = {"incentive": pkg.incentive, "total_cost": spend, "success_rate": rate,
                      "choice": [int(np.bincount(share.argmax(axis=2)[:, g], minlength=K).argmax())
                                 for g in range(G)]}
            robust_values = values
            break
        warm = [pkg.incentive, pkg.incentive * 1.2]

    return {
        "n_draws": n,
        "confidence": CONFIDENCE,
        "no_incentive": {"success_rate": float(_reached(inp, free_values).mean()), **_spread(free_values)},
        "recommended": {"success_rate": float(_reached(inp, central_values).mean()),
                        **_spread(central_values), "switch_rate": switch_rate.tolist()},
        "cheapest_cost": None,
        "cheapest_costs": [],
        "robust": robust,
        "robust_values": robust_values,
        "free_values": free_values,
        "central_values": central_values,
    }
