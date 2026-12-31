"""
optimiser.py
The cheapest incentive package that moves the settled system to the target,
under the calibrated take-up model (maths/choice.py, maths/dynamics.py).

An incentive pi[g,k] (£m) is paid for adopting strategy k, in proportion to
take-up: if 40% of a sector adopts k, it receives 40% of pi[g,k]. So the
package costs

    spend = Σ pi[g,k] × take_up[g,k]     (at the settled state)

and the problem is

    minimise spend   subject to   the settled metric reaches the target,   pi ≥ 0.

Take-up responds smoothly to incentives, so this is solved with SLSQP
(scipy), using exact gradients from autograd. Without interactions the
settled take-up has a closed form; with them, gradients run through the
simulated adjustment. The problem is not guaranteed convex, so it starts from
several points and keeps the cheapest package that verifies in a full
simulation. Offers that the solver leaves near zero, or that turn out not to
be needed, are removed.
"""

from dataclasses import dataclass
from typing import List, Optional

import autograd.numpy as anp
import numpy as np
from autograd import grad
from scipy.optimize import minimize

from maths.choice import Calibration
from maths.dynamics import settle, simulate, SETTLE_ROUNDS

TARGET_BUFFER = 1e-3      # aim 0.1% of the gap past the target
MAX_OFFER = 30.0          # largest offer per strategy, in multiples of the actor's tau
MAX_ITER = 200


@dataclass
class Package:
    incentive: np.ndarray    # G×K, £m (paid in proportion to take-up)
    spend: float             # expected £m paid once settled
    value: float             # settled metric
    found: bool              # reaches the target


class Problem:
    def __init__(self, base, delta, share0, valid, baseline, target, cal: Calibration, A=None, E=None):
        self.base, self.delta, self.share0, self.valid = base, delta, share0, valid
        self.baseline, self.target, self.cal, self.A, self.E = baseline, target, cal, A, E
        self.direction = -1 if target < baseline else 1
        self.gap = abs(target - baseline)
        self.scale = np.asarray(cal.tau, dtype=float)             # G, £m
        self.cost_scale = max(float(self.scale.sum()), 1e-9)
        self.shape = share0.shape

    def incentive(self, x):
        return anp.reshape(x, self.shape) * self.scale[:, None] * self.valid

    def settled(self, pi):
        return settle(self.base, self.delta, self.share0, self.valid, self.baseline, self.cal,
                      pi, self.A, self.E)

    def progress(self, P):
        """Share of the gap closed: 1 means the target is reached."""
        return self.direction * (P - self.baseline) / self.gap

    def evaluate(self, pi) -> Package:
        """Verify with a full simulation (from today's take-up)."""
        share, P = simulate(self.base, self.delta, self.share0, self.valid, self.baseline, self.cal,
                            pi, self.A, self.E, rounds=4 * SETTLE_ROUNDS)
        share, P = np.asarray(share), float(P)
        return Package(incentive=np.asarray(pi), spend=float(np.sum(pi * share)), value=P,
                       found=self.progress(P) >= 1 - 1e-6)


def _solve(prob: Problem, x0, goal):
    """SLSQP from x0: least spend with progress ≥ goal."""
    def spend(x):
        pi = prob.incentive(x)
        share, _ = prob.settled(pi)
        return anp.sum(pi * share) / prob.cost_scale

    def reach(x):
        _, P = prob.settled(prob.incentive(x))
        return prob.progress(P) - goal

    res = minimize(spend, x0, jac=grad(spend), method='SLSQP',
                   bounds=[(0.0, MAX_OFFER)] * x0.size,
                   constraints=[{'type': 'ineq', 'fun': reach, 'jac': grad(reach)}],
                   options={'maxiter': MAX_ITER, 'ftol': 1e-10})
    return np.clip(res.x, 0.0, MAX_OFFER)


def _furthest(prob: Problem, x0):
    """When the target is out of reach: the most progress, then the least spend for it."""
    def loss(x):
        pi = prob.incentive(x)
        share, P = prob.settled(pi)
        return -prob.progress(P) + 1e-4 * anp.sum(pi * share) / prob.cost_scale

    res = minimize(loss, x0, jac=grad(loss), method='L-BFGS-B', bounds=[(0.0, MAX_OFFER)] * x0.size)
    return np.clip(res.x, 0.0, MAX_OFFER)


def _tidy(prob: Problem, pkg: Package, goal) -> Package:
    """Drop offers that are not needed (smallest payment first) while the target still holds."""
    pi = pkg.incentive.copy()
    pi[pi < 1e-6 * max(pi.max(), 1e-12)] = 0.0
    share, _ = prob.settled(pi)
    paid = np.asarray(pi) * np.asarray(share)
    for idx in sorted(zip(*np.nonzero(pi)), key=lambda i: paid[i]):
        trial = pi.copy()
        trial[idx] = 0.0
        if prob.progress(prob.settled(trial)[1]) >= goal:
            pi = trial
    out = prob.evaluate(pi)
    return out if out.found and out.spend <= pkg.spend + 1e-9 else pkg


def _starts(prob: Problem) -> List[np.ndarray]:
    """No incentives, and moderate or strong offers on each actor's most helpful strategy."""
    G, K = prob.shape
    helpful = np.where(prob.valid, prob.direction * np.asarray(prob.delta), -np.inf).argmax(axis=1)
    starts = [np.zeros((G, K))]
    for level in (1.0, 4.0):
        x = np.zeros((G, K))
        x[np.arange(G), helpful] = level
        starts.append(x)
    return [s.ravel() for s in starts]


def optimise(base, delta, share0, valid, baseline, target, cal: Calibration, A=None, E=None,
             warm_starts: Optional[List[np.ndarray]] = None, goal: float = 1.0,
             cold_starts: bool = True) -> Package:
    """
    Cheapest package found whose settled metric closes `goal` × the gap
    (goal 1 = reach the target). `warm_starts` are incentive matrices (£m);
    with `cold_starts` False, only they and "no incentives" are tried.
    """
    prob = Problem(base, delta, share0, valid, baseline, target, cal, A, E)
    aim = goal * (1 + TARGET_BUFFER)
    cold = _starts(prob)
    starts = [np.clip(np.asarray(w) / prob.scale[:, None], 0, MAX_OFFER).ravel()
              for w in (warm_starts or [])] + (cold if cold_starts else cold[:1])

    best: Optional[Package] = None
    for x0 in starts:
        x = _solve(prob, x0, aim)
        pi = np.asarray(prob.incentive(x))
        pkg = prob.evaluate(pi)
        if prob.progress(pkg.value) < goal - 1e-6:
            continue
        pkg.found = True
        pkg = _tidy(prob, pkg, goal)
        if best is None or pkg.spend < best.spend:
            best = pkg
    if best is not None:
        return best

    x = _furthest(prob, starts[-1])
    pkg = prob.evaluate(np.asarray(prob.incentive(x)))
    pkg.found = prob.progress(pkg.value) >= goal - 1e-6
    return pkg


def cost_curve(base, delta, share0, valid, baseline, target, cal: Calibration, A=None, E=None,
               known: Optional[Package] = None,
               goals=(0.25, 0.5, 0.75, 1.0, 1.25, 1.5)) -> List[dict]:
    """
    Cheapest spend found for each share of the gap closed, stopping at the
    first unreachable goal. `known` is the package already found for goal 1.
    Each point starts from the previous one, so this is quicker than
    separate searches but may cost a little more than a full search.
    """
    points, warm = [], []
    for goal in goals:
        if goal == 1.0 and known is not None:
            pkg = known
        else:
            pkg = optimise(base, delta, share0, valid, baseline, target, cal, A, E,
                           warm_starts=warm, goal=goal, cold_starts=not warm)
        if not pkg.found:
            break
        points.append({"goal": goal, "spend": pkg.spend, "value": pkg.value})
        warm = [pkg.incentive]
    return points
