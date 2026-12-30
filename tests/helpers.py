"""
Shared helpers for the methodology tests: random problems shaped like the
app's, and brute-force benchmarks to check the optimisers against.
"""

import contextlib
import io
import itertools
import json
import os

import numpy as np

from maths.dynamics import simulate
from maths.incentives import actor_margins, find_incentives, incentive_matrix
from maths.uncertainty import UncertainInputs
from simulation import SystemModel


def random_problem(rng, G=6, K=3, baseline=100.0, target=70.0, value=5.0):
    """A problem shaped like the app's: high commitment helps most and costs most."""
    gap = abs(target - baseline)
    direction = -1 if target < baseline else 1
    reach = rng.uniform(0.10, 0.60, G)          # each actor's best strategy closes 10-60% of the gap
    improvement = np.stack([reach,
                            reach * rng.uniform(0.3, 0.6, G),
                            reach * rng.uniform(-0.2, 0.1, G)], axis=1) * gap
    cost = np.stack([rng.uniform(20, 200, G), rng.uniform(5, 60, G), rng.uniform(0, 5, G)], axis=1)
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


def uncertain_inputs(p) -> UncertainInputs:
    """Ranges of ±50% on effects, −30%/+50% on costs and −40%/+60% on value per unit."""
    lo, hi = p["delta"] * 0.5, p["delta"] * 1.5
    return UncertainInputs(
        delta=p["delta"], delta_lo=np.minimum(lo, hi), delta_hi=np.maximum(lo, hi),
        cost=p["cost"], cost_lo=p["cost"] * 0.7, cost_hi=p["cost"] * 1.5,
        weight=p["weight"], value=p["value"], value_lo=p["value"] * 0.6, value_hi=p["value"] * 1.6,
        share0=p["share0"], valid=p["valid"], baseline=p["baseline"], target=p["target"],
    )


def brute_force_exact(p):
    """Cheapest package reaching the target with independent actors, by enumeration (None if none)."""
    payoff, delta, share0 = p["payoff"], p["delta"], p["share0"]
    G, K = payoff.shape
    direction = -1 if p["target"] < p["baseline"] else 1
    gap = abs(p["target"] - p["baseline"])
    inc = incentive_matrix(payoff, actor_margins(payoff, p["valid"]))
    gain = direction * (delta - (delta * share0).sum(axis=1, keepdims=True))
    idx, best = np.arange(G), None
    for choice in itertools.product(range(K), repeat=G):
        if gain[idx, choice].sum() >= gap - 1e-9:
            cost = inc[idx, choice].sum()
            if best is None or cost < best - 1e-12:
                best = cost
    return best


def equilibrium_benchmark(p, A, margin_frac=0.10):
    """
    Cheapest package found by enumeration when actors interact: for every
    combination of strategies, the incentives that make it a strict equilibrium
    (each actor's choice beats its alternatives, given the others' choices, by
    margin_frac of its pay-off spread), kept only if the simulated dynamics
    really reach it and the target from today's shares. None if none works.
    """
    G, K = p["payoff"].shape
    direction = -1 if p["target"] < p["baseline"] else 1
    best = None
    for choice in itertools.product(range(K), repeat=G):
        onehot = np.zeros((G, K))
        onehot[np.arange(G), choice] = 1
        settled = p["baseline"] + (p["delta"] * (onehot - p["share0"])).sum()
        if direction * (settled - p["target"]) < 0:
            continue
        pay = p["payoff"] + np.einsum("gkhj,hj->gk", A, onehot)
        spread = pay.max(axis=1) - pay.min(axis=1)
        pi = np.zeros((G, K))
        for g in range(G):
            others = np.delete(pay[g], choice[g]).max()
            pi[g, choice[g]] = max(0.0, others - pay[g, choice[g]] + max(margin_frac * spread[g], 1e-3))
        _, P = simulate(p["payoff"], p["delta"], p["share0"], p["valid"], p["baseline"], pi, A, None, epochs=300)
        if direction * (float(P) - p["target"]) >= -1e-9:
            cost = pi.sum()
            if best is None or cost < best:
                best = cost
    return best


def app_warm_starts(p, A):
    """The starting points simulation.analyse gives the gradient optimiser: the exact
    no-interaction answer, and the exact answer with pay-offs adjusted for what the
    other actors would then be doing."""
    G, K = p["payoff"].shape
    res = find_incentives(p["payoff"], p["delta"], p["share0"], p["baseline"], p["target"], n_alternatives=0)
    exact = np.zeros((G, K))
    exact[np.arange(G), res.best.choice] = res.best.incentives
    onehot = np.zeros((G, K))
    onehot[np.arange(G), res.best.choice] = 1.0
    adj = find_incentives(p["payoff"] + np.einsum("gkhj,hj->gk", A, onehot), p["delta"], p["share0"],
                          p["baseline"], p["target"], n_alternatives=0)
    adjusted = np.zeros((G, K))
    adjusted[np.arange(G), adj.best.choice] = adj.best.incentives
    return [exact, adjusted]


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
