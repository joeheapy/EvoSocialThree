"""
dynamic_optimiser.py
Find incentives by gradient descent through the simulated dynamics. Used when
actors interact, so the exact search in maths/incentives.py no longer applies
(an actor's best strategy then depends on what the others do).

Incentives π[g,k] ≥ 0 (£m) are parameters. Each iteration simulates the system
for a fixed number of rounds and scores the settled state:

    loss = expected spend / scale                     (π paid to adopters: Σ π × share)
         + λ × mean(shortfall²)                        (how far each draw is from the target)
         + small L1 term on π / scale                  (drops offers that do nothing)

autograd differentiates the whole simulation, and Adam updates π. λ rises in
stages until a stage's package meets the requirement (every draw for the
central case, or at least `required` of draws for a robust package). That
package is trimmed (scaled down while it still works) and verified with a
full-length simulation, and the cheapest across starting points is kept.
λ starts high enough that a feasible starting point stays feasible: if λ is
too low, incentives collapse and the strategies they supported fall to
near-zero share, where gradients can no longer revive them.

This finds a good local optimum, not a guaranteed global one, so it starts from
several points (including the no-interaction exact answer) and keeps the
cheapest package that verifies.
"""

from dataclasses import dataclass
from typing import List, Optional

import autograd.numpy as anp
import numpy as np
from autograd import grad

from maths.dynamics import simulate, payoff_spread

OPT_EPOCHS = 100          # rounds simulated inside the optimiser
VERIFY_EPOCHS = 300       # rounds for the final check
LAMBDAS = [30.0, 100.0, 300.0, 1000.0]
STEPS_PER_STAGE = 100
ADAM_LR = 0.08
TARGET_BUFFER = 0.01      # aim 1% past the target so the settled state clears it
L1_WEIGHT = 0.01


@dataclass
class DynamicPackage:
    incentive: np.ndarray        # G×K, £m
    success_rate: float          # share of draws reaching the target (1 draw for central)
    spend: float                 # expected £m paid at the settled state
    found: bool                  # met the success requirement


def _softplus(x):
    return anp.logaddexp(0.0, x)


def _inv_softplus(y):
    y = np.maximum(y, 1e-6)
    return np.where(y > 20, y, np.log(np.expm1(y)))


class _Problem:
    def __init__(self, base, delta, share0, valid, baseline, target, A=None, E=None):
        # Batched over a leading draw dimension N (N = 1 for the central model)
        self.base = base if base.ndim == 3 else base[None]
        self.delta = delta if delta.ndim == 3 else delta[None]
        self.A = None if A is None else (A if A.ndim == 5 else A[None])
        self.E = None if E is None else (E if E.ndim == 5 else E[None])
        self.share0, self.valid = share0, valid
        self.baseline, self.target = baseline, target
        self.direction = -1 if target < baseline else 1
        self.gap = abs(target - baseline)
        self.spread = payoff_spread(self.base, valid)
        self.scale = payoff_spread(self.base.mean(axis=0), valid)[:, 0]          # G, £m
        self.cost_scale = max(float(self.scale.sum()), 1e-9)

    def settle(self, incentive, epochs):
        return simulate(self.base, self.delta, self.share0, self.valid, self.baseline,
                        incentive, self.A, self.E, epochs=epochs, spread=self.spread, tol=None)

    def evaluate(self, incentive, epochs=VERIFY_EPOCHS):
        """
        Success means the target is reached within OPT_EPOCHS rounds and still
        holds once the system has settled (up to `epochs` rounds). Requiring it
        within OPT_EPOCHS rules out knife-edge packages that only just tip an
        actor and take hundreds of rounds to work.
        """
        share, P, series, _ = simulate(self.base, self.delta, self.share0, self.valid, self.baseline,
                                       incentive, self.A, self.E, epochs=epochs, spread=self.spread,
                                       record=True)
        early = np.asarray(series[min(OPT_EPOCHS, len(series) - 1)])
        reached = ((self.direction * (early - self.target) >= -1e-9)
                   & (self.direction * (np.asarray(P) - self.target) >= -1e-9))
        spend = float(np.mean(np.sum(incentive * np.asarray(share), axis=(-2, -1))))
        return float(reached.mean()), spend, np.asarray(share), np.asarray(P)

    def incentive(self, theta):
        return _softplus(theta) * self.scale[:, None] * self.valid

    def loss(self, theta, lam):
        pi = self.incentive(theta)
        share, P = self.settle(pi, OPT_EPOCHS)
        spend = anp.mean(anp.sum(pi * share, axis=(-2, -1)))
        progress = self.direction * (P - self.baseline)
        shortfall = anp.maximum(self.gap * (1 + TARGET_BUFFER) - progress, 0.0) / self.gap
        return (spend / self.cost_scale + lam * anp.mean(shortfall ** 2)
                + L1_WEIGHT * anp.sum(pi) / self.cost_scale)


def _adam(f, f_grad, theta, lam, steps, patience=15, rel_tol=1e-3):
    """Adam, stopping early once the loss stops improving."""
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    best, since = np.inf, 0
    for t in range(1, steps + 1):
        g = f_grad(theta, lam)
        if not np.all(np.isfinite(g)):
            break
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        theta = theta - ADAM_LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        if t % 5 == 0:
            loss = float(f(theta, lam))
            if loss < best * (1 - rel_tol):
                best, since = loss, 0
            else:
                since += 5
                if since >= patience:
                    break
    return theta


def _trim(prob, pi, required):
    """Drop offers that are not needed, then scale the package down (bisection) while it still works."""
    total = pi.sum()
    if total > 0:
        pruned = np.where(pi >= 0.01 * total, pi, 0.0)
        if prob.evaluate(pruned)[0] >= required:
            pi = pruned
    # Offers that are never taken up cost nothing, so the gradient barely
    # removes them; try dropping each offer, smallest first, and keep the
    # removal if the package still works.
    for idx in sorted(zip(*np.nonzero(pi)), key=lambda i: pi[i]):
        trial = pi.copy()
        trial[idx] = 0.0
        if prob.evaluate(trial)[0] >= required:
            pi = trial
    lo, hi = 0.0, 1.0
    for _ in range(8):
        mid = (lo + hi) / 2
        if prob.evaluate(pi * mid)[0] >= required:
            hi = mid
        else:
            lo = mid
    return pi * hi


def _top_up(prob, pi, required, rounds=30):
    """If the full-length check falls just short, raise the package 5% at a time."""
    for _ in range(rounds):
        rate = prob.evaluate(pi)[0]
        if rate >= required:
            return pi, True
        pi = pi * 1.05
    return pi, prob.evaluate(pi)[0] >= required


def optimise(base, delta, share0, valid, baseline, target, A=None, E=None,
             warm_starts: Optional[List[np.ndarray]] = None, required: float = 1.0) -> DynamicPackage:
    """
    Cheapest incentives (G×K, £m) found that reach the target in at least
    `required` of the draws. `base`/`delta`/`A`/`E` may carry a leading draw axis.
    """
    prob = _Problem(base, delta, share0, valid, baseline, target, A, E)
    f_grad = grad(prob.loss)
    G, K = share0.shape
    # Starting points: a cold start rarely recovers strategies whose share has
    # collapsed, so callers pass warm starts (e.g. the exact no-interaction answer).
    starts = [np.maximum(w, 0.0) / prob.scale[:, None] for w in (warm_starts or [])]
    if not starts:
        starts = [np.full((G, K), 0.05)]

    best: Optional[DynamicPackage] = None
    fallback: Optional[DynamicPackage] = None
    for start in starts:
        theta = _inv_softplus(start + 0.05)
        for lam in LAMBDAS:
            theta = _adam(prob.loss, f_grad, theta, lam, STEPS_PER_STAGE)
            pi = np.asarray(prob.incentive(theta))
            pi, ok = _top_up(prob, pi, required, rounds=10)
            if ok:
                pi = _trim(prob, pi, required)
            rate, spend, _, _ = prob.evaluate(pi)
            pkg = DynamicPackage(incentive=pi, success_rate=rate, spend=spend, found=rate >= required)
            if pkg.found and (best is None or pkg.spend < best.spend):
                best = pkg
            if fallback is None or pkg.success_rate > fallback.success_rate:
                fallback = pkg
            if pkg.found:
                break  # higher λ only tightens the constraint, so costs more
    return best or fallback
