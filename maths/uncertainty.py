"""
uncertainty.py
How robust the recommended package is to the estimates behind it.

Each draw samples a plausible version of the model:
  * delta and private cost from a triangular distribution over the LLM's
    low / central / high estimates,
  * the social value per unit from its low / central / high range (or ±25% if
    the LLM gave none),
  * each actor's weight with ±10% noise (no range is estimated for weights),
  * how strongly each actor responds to money (tau), scaled by a factor
    between 1/TAU_NOISE and TAU_NOISE: today's take-up says little about it,
    so it is one of the least certain inputs,
  * interaction strengths across their ranges, when actors interact.
Every draw is calibrated to today's take-up in the same way as the central
model, so with no incentives no draw drifts.

Outputs:
  * how often the target is reached with no incentives, and with the
    recommended (central-estimate) package, and where the metric settles,
  * each actor's take-up of the strategy it is paid most to adopt,
  * a "robust" package: the cheapest one found that reaches the target in at
    least CONFIDENCE of draws. Candidates are the recommended package scaled
    up, and packages optimised for a stretched target and then scaled. Each is
    fitted on one set of draws and its success rate is measured on a separate
    set, so it is not flattered by overfitting. It is a good package, not a
    proven optimum.
"""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from maths.choice import calibrate
from maths.dynamics import settle
from maths.optimiser import optimise

N_DRAWS = 1000            # draws (half to fit robust packages, half to test them)
N_DRAWS_INTERACTING = 400  # fewer when every draw has to be simulated
CONFIDENCE = 0.90         # robust package must succeed in this share of draws
FIT_BUFFER = 0.02         # fit to 92% so the package clears 90% on unseen draws
WEIGHT_NOISE = 0.10       # ± relative noise on actor weights
VALUE_FALLBACK = 0.25     # ± relative range on value per unit if none estimated
TAU_NOISE = 2.0           # tau is scaled by a factor between 1/2 and 2
STRETCH = (0.1, 0.25, 0.5)  # stretched targets tried for the robust package (share of the gap)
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
    A: Optional[np.ndarray] = None
    A_lo: Optional[np.ndarray] = None
    A_hi: Optional[np.ndarray] = None
    E: Optional[np.ndarray] = None
    E_lo: Optional[np.ndarray] = None
    E_hi: Optional[np.ndarray] = None


@dataclass
class Draws:
    delta: np.ndarray        # n×G×K
    payoff: np.ndarray       # n×G×K (0 for padding)
    cal: object              # Calibration with n×G / n×G×K arrays
    A: Optional[np.ndarray]  # n×G×K×G×K
    E: Optional[np.ndarray]

    def subset(self, idx):
        from maths.choice import Calibration
        c = self.cal
        return Draws(self.delta[idx], self.payoff[idx],
                     Calibration(c.tau[idx], c.const[idx], c.fit[idx], c.fallback[idx]),
                     None if self.A is None else self.A[idx], None if self.E is None else self.E[idx])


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


def _interaction_draws(rng, central, lo, hi, n):
    if central is None:
        return None
    return _triangular(rng, lo, central, hi, (n,) + central.shape)


def sample(inp: UncertainInputs, n: int, rng) -> Draws:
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
    payoff = np.where(inp.valid[None], payoff, 0.0)
    tau_scale = np.exp(rng.uniform(-np.log(TAU_NOISE), np.log(TAU_NOISE), (n, G)))
    A = _interaction_draws(rng, inp.A, inp.A_lo, inp.A_hi, n)
    E = _interaction_draws(rng, inp.E, inp.E_lo, inp.E_hi, n)
    cal = calibrate(payoff, inp.share0, inp.valid, A, tau_scale=tau_scale)
    return Draws(delta, payoff, cal, A, E)


def outcome(inp: UncertainInputs, d: Draws, pi):
    """Settled take-up (n×G×K) and metric (n) in each draw."""
    share, P = settle(d.payoff, d.delta, inp.share0, inp.valid, inp.baseline, d.cal, pi, d.A, d.E)
    return np.asarray(share), np.asarray(P)


def reached(inp: UncertainInputs, values):
    direction = -1 if inp.target < inp.baseline else 1
    gap = abs(inp.target - inp.baseline)
    return direction * (values - inp.target) >= -1e-6 * gap


def _spread(values):
    p10, p50, p90 = np.percentile(values, [10, 50, 90])
    return {"p10": float(p10), "p50": float(p50), "p90": float(p90)}


def _evaluate(inp, d: Draws, pi):
    share, P = outcome(inp, d, pi)
    spend = float(np.mean(np.sum(pi * share, axis=(1, 2))))
    return float(reached(inp, P).mean()), spend, P


def _smallest_scale(inp, d: Draws, pi, required, hi=20.0, steps=12):
    """Smallest multiple of `pi` that succeeds in `required` of the draws (None if even `hi` fails)."""
    if _evaluate(inp, d, pi * hi)[0] < required:
        return None
    lo = 0.0
    for _ in range(steps):
        mid = (lo + hi) / 2
        if _evaluate(inp, d, pi * mid)[0] >= required:
            hi = mid
        else:
            lo = mid
    return hi


def check_uncertainty(inp: UncertainInputs, central_pi: np.ndarray, central_cal,
                      central_payoff: np.ndarray) -> dict:
    """
    `central_pi`: the recommended package (G×K, £m); `central_cal` and
    `central_payoff`: the central model, used to optimise stretched targets.
    """
    rng = np.random.default_rng(SEED)
    G, K = inp.delta.shape
    interacting = inp.A is not None or inp.E is not None
    n = N_DRAWS_INTERACTING if interacting else N_DRAWS
    draws = sample(inp, n, rng)
    fit, test = draws.subset(slice(0, n // 2)), draws.subset(slice(n // 2, n))

    _, free_values = outcome(inp, draws, np.zeros((G, K)))
    central_share, central_values = outcome(inp, draws, central_pi)
    encouraged = central_pi.argmax(axis=1)
    paid = central_pi.max(axis=1) > 0
    take_up = central_share[:, np.arange(G), encouraged]          # n×G

    # Robust package candidates: the recommended package, and packages for stretched targets,
    # each scaled to the smallest multiple that succeeds on the fitting draws.
    candidates = [central_pi]
    if central_pi.any():
        for stretch in STRETCH:
            pkg = optimise(central_payoff, inp.delta, inp.share0, inp.valid, inp.baseline, inp.target,
                           central_cal, inp.A, inp.E, warm_starts=[central_pi], goal=1 + stretch,
                           cold_starts=False)
            if pkg.found:
                candidates.append(pkg.incentive)
    robust = None
    for pi in candidates:
        m = _smallest_scale(inp, fit, pi, CONFIDENCE + FIT_BUFFER)
        if m is None:
            continue
        rate, spend, values = _evaluate(inp, test, pi * m)
        if rate >= CONFIDENCE and (robust is None or spend < robust["total_cost"]):
            robust = {"incentive": pi * m, "total_cost": spend, "success_rate": rate, "values": values}

    robust_values = robust.pop("values") if robust else None
    return {
        "n_draws": n,
        "confidence": CONFIDENCE,
        "tau_noise": TAU_NOISE,
        "no_incentive": {"success_rate": float(reached(inp, free_values).mean()), **_spread(free_values)},
        "recommended": {"success_rate": float(reached(inp, central_values).mean()),
                        "expected_cost": float(np.mean(np.sum(central_pi * central_share, axis=(1, 2)))),
                        **_spread(central_values)},
        "take_up": [{"strategy": int(encouraged[g]), "paid": bool(paid[g]), **_spread(take_up[:, g])}
                    for g in range(G)],
        "robust": robust,
        "robust_values": robust_values,
        "free_values": free_values,
        "central_values": central_values,
    }
