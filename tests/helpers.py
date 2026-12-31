"""
Shared helpers for the methodology tests: random problems shaped like the
app's, a brute-force benchmark to check the optimiser against, and the saved
real run.
"""

import contextlib
import io
import itertools
import json
import os

import numpy as np

from maths.choice import calibrate
from maths.dynamics import settle
from maths.uncertainty import UncertainInputs
from simulation import SystemModel


def random_problem(rng, G=6, K=3, baseline=100.0, target=70.0, value=5.0, reach=(0.10, 0.60)):
    """A problem shaped like the app's: high commitment helps most and costs most.
    Each actor's best strategy closes a `reach` share of the gap at full take-up."""
    gap = abs(target - baseline)
    direction = -1 if target < baseline else 1
    reach = rng.uniform(*reach, G)
    improvement = np.stack([reach,
                            reach * rng.uniform(0.3, 0.6, G),
                            reach * rng.uniform(-0.2, 0.1, G)], axis=1) * gap
    cost = np.stack([rng.uniform(20, 200, G), rng.uniform(5, 60, G), rng.uniform(0, 5, G)], axis=1)
    cols = [0, 2] if K == 2 else list(range(K))     # two strategies: high and low commitment
    improvement, cost = improvement[:, cols], cost[:, cols]
    weight = rng.uniform(0.1, 0.9, G)
    return dict(
        delta=direction * improvement,
        cost=cost,
        weight=weight,
        payoff=weight[:, None] * value * improvement - cost,
        share0=rng.dirichlet(np.ones(K) * 2, G),
        valid=np.ones((G, K), bool),
        baseline=baseline, target=target, value=value,
    )


def random_interactions(rng, G, K, n=5, scale=40.0):
    """n random pay-off interactions (£m) between strategies of different actors."""
    A = np.zeros((G, K, G, K))
    for _ in range(n):
        g, h = rng.choice(G, 2, replace=False)
        A[g, rng.integers(K), h, rng.integers(K)] = rng.normal(0, scale)
    return A


def model_of(p, A=None, E=None) -> SystemModel:
    G, K = p["payoff"].shape
    return SystemModel(
        actor_names=[f"A{g}" for g in range(G)],
        strategy_ids=[[f"A{g}-{k + 1}" for k in range(K)] for g in range(G)],
        descriptions=[[""] * K for _ in range(G)],
        delta=p["delta"], cost=p["cost"], payoff=p["payoff"], share0=p["share0"],
        valid=p["valid"], baseline=p["baseline"], target=p["target"], A=A, E=E,
    )


def uncertain_inputs(p, A=None) -> UncertainInputs:
    """Ranges of ±50% on effects, −30%/+50% on costs and −40%/+60% on value per unit;
    interactions (if any) ±50%."""
    lo, hi = p["delta"] * 0.5, p["delta"] * 1.5
    a = {} if A is None else dict(A=A, A_lo=np.minimum(A * 0.5, A * 1.5), A_hi=np.maximum(A * 0.5, A * 1.5))
    return UncertainInputs(
        delta=p["delta"], delta_lo=np.minimum(lo, hi), delta_hi=np.maximum(lo, hi),
        cost=p["cost"], cost_lo=p["cost"] * 0.7, cost_hi=p["cost"] * 1.5,
        weight=p["weight"], value=p["value"], value_lo=p["value"] * 0.6, value_hi=p["value"] * 1.6,
        share0=p["share0"], valid=p["valid"], baseline=p["baseline"], target=p["target"], **a,
    )


def grid_cheapest(p, A=None, levels=None, chunk=20000):
    """
    Cheapest expected spend over a grid of incentive packages (every strategy
    of every actor gets one of `levels` × its actor's tau), keeping only
    packages whose settled metric reaches the target. For small problems
    (G×K ≤ 4): a brute-force benchmark for the optimiser. None if no grid
    package reaches the target.
    """
    G, K = p["payoff"].shape
    cal = calibrate(p["payoff"], p["share0"], p["valid"], A)
    levels = np.concatenate([[0.0], np.geomspace(0.02, 30.0, 32)]) if levels is None else levels
    direction = -1 if p["target"] < p["baseline"] else 1
    combos = np.array(list(itertools.product(levels, repeat=G * K)))
    best = None
    for i in range(0, len(combos), chunk):
        x = combos[i:i + chunk].reshape(-1, G, K)
        pi = x * cal.tau[None, :, None]
        n = len(pi)
        A_b = None if A is None else np.broadcast_to(A, (n,) + A.shape)
        cal_b = type(cal)(np.broadcast_to(cal.tau, (n, G)), np.broadcast_to(cal.const, (n, G, K)),
                          cal.fit, cal.fallback)
        base = np.broadcast_to(p["payoff"], (n, G, K))
        share, P = settle(base, np.broadcast_to(p["delta"], (n, G, K)), p["share0"], p["valid"],
                          p["baseline"], cal_b, pi, A_b, None, rounds=200)
        ok = direction * (np.asarray(P) - p["target"]) >= 0
        if ok.any():
            spend = np.sum(pi * np.asarray(share), axis=(1, 2))[ok].min()
            best = spend if best is None else min(best, spend)
    return best


# ---- The saved real run -------------------------------------------------------

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
OVERCROWDING_RUN = os.path.join(FIXTURES, "overcrowding_run.json")
OVERCROWDING_BASELINE = os.path.join(FIXTURES, "overcrowding_baseline.json")


def load_fixture(path=OVERCROWDING_RUN) -> dict:
    with open(path) as f:
        data = json.load(f)
    data.pop("_note", None)
    return data


def analyse_quietly(model) -> dict:
    """simulation.analyse without writing or deleting any charts, and without its prints."""
    import simulation
    saved = simulation.generate_plots, simulation.plot_uncertainty
    simulation.generate_plots = lambda *a, **k: {}
    simulation.plot_uncertainty = lambda *a, **k: ""
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return simulation.analyse(model)
    finally:
        simulation.generate_plots, simulation.plot_uncertainty = saved


def key_numbers(out: dict) -> dict:
    """The headline results of an analysis, for comparing runs before and after a change."""
    unc = out.get("uncertainty") or {}
    robust = unc.get("robust")
    w = out["with_incentives"]
    return {
        "method": out["method"],
        "feasible": bool(out["feasible"]),
        "no_incentive_final_value": out["no_incentive"]["final_value"],
        "package_cost": w["total_cost"],
        "package_final_value": w["final_value"],
        "package_t_hit": w["t_hit"],
        "package": {r["strategy_id"]: r["incentive"] for r in w["rows"]},
        "success_rate": (unc.get("recommended") or {}).get("success_rate"),
        "robust_cost": robust["total_cost"] if robust else None,
    }
