"""
Measure the methodology's known limitations.

These are not pass/fail tests: each one prints a measurement of a design
limitation, so the effect of changing the methodology can be compared
before and after. Run from the project root:

    .venv/bin/python -m tests.methodology_findings          # random problems and the saved real run
    .venv/bin/python -m tests.methodology_findings --live   # also the run held by the app on :5001

The saved real run is tests/fixtures/overcrowding_run.json. --live reads the
app's current run (read-only) and re-runs the analysis without saving charts.
The results on main before the methodology changes are in
tests/fixtures/findings_baseline.txt.
"""

import sys
import time

import numpy as np

from maths.choice import calibrate
from maths.dynamics import end_states, settle, simulate
from maths.optimiser import optimise
from maths.uncertainty import Draws, check_uncertainty, outcome, reached
from simulation import run_simulation
from tests.helpers import (analyse_quietly, grid_cheapest, load_fixture, random_interactions, random_problem,
                           uncertain_inputs)


def show(name, detail):
    print(f"\n• {name}\n  {detail}")


def solve(p, A=None):
    cal = calibrate(p["payoff"], p["share0"], p["valid"], A)
    return cal, optimise(p["payoff"], p["delta"], p["share0"], p["valid"], p["baseline"], p["target"], cal, A)


def drift_without_incentives(rng, n=200):
    worst = 0.0
    for i in range(n):
        p = random_problem(rng)
        A = random_interactions(rng, 6, 3) if i % 2 else None
        cal = calibrate(p["payoff"], p["share0"], p["valid"], A)
        _, P = simulate(p["payoff"], p["delta"], p["share0"], p["valid"], p["baseline"], cal, 0.0, A, None,
                        rounds=300)
        worst = max(worst, abs(float(P) - p["baseline"]) / abs(p["target"] - p["baseline"]))
    show("Drift with no incentives (calibrated to today's take-up)",
         f"largest drift across {n} problems (half with interactions): {worst:.1e} of the gap")


def shares_matter(rng, n=100):
    change = []
    for _ in range(n):
        p = random_problem(rng)
        q = dict(p, share0=rng.dirichlet(np.ones(3) * 2, 6))
        a, b = solve(p)[1], solve(q)[1]
        if a.found and b.found:
            change.append(abs(b.spend / a.spend - 1))
    show("Today's take-up now shapes the answer",
         f"re-drawing today's take-up changes the package cost by {np.median(change):.0%} (median) "
         f"across {len(change)} problems")


def metric_unbounded():
    delta = np.array([[-6.0, -2.0, 1.0], [-5.0, -1.0, 0.4], [-4.0, -0.8, 0.2]])
    payoff = np.array([[5, 1, 0], [4, 1, 0], [3, 1, 0]], float)
    valid = np.ones((3, 3), bool)
    share0 = np.full((3, 3), 1 / 3)
    cal = calibrate(payoff, share0, valid)
    pi = np.zeros((3, 3))
    pi[:, 0] = 20 * cal.tau
    _, P = settle(payoff, delta, share0, valid, 5.0, cal, pi)
    show("The metric has no bounds", f"a 5% rate with three strong strategies can be pushed to {float(P):.2f}%")


def optimiser_vs_grid(rng, n=20):
    ratios, missed = [], 0
    for _ in range(n):
        p = random_problem(rng, G=2, K=2, reach=(0.7, 1.5))
        best = grid_cheapest(p)
        if best is None:
            continue
        _, pkg = solve(p)
        if pkg.found:
            ratios.append(pkg.spend / best)
        else:
            missed += 1
    r = np.array(ratios)
    show("Optimiser vs a brute-force grid (2 actors, 2 strategies)",
         f"{len(r) + missed} problems: missed {missed}; cost {np.median(r):.3f}× the grid's best (median), "
         f"{r.max():.3f}× worst")


def several_end_states(rng, n=30):
    count, tried = 0, 0
    for _ in range(n):
        p = random_problem(rng, target=80.0)
        A = random_interactions(rng, 6, 3, n=8, scale=80.0)
        cal, pkg = solve(p, A)
        if not pkg.found:
            continue
        tried += 1
        values = end_states(p["payoff"], p["delta"], p["share0"], p["valid"], p["baseline"], cal,
                            pkg.incentive, A)
        count += (max(values) - min(values)) > 0.01 * abs(p["target"] - p["baseline"])
    show("More than one resting point (strong interactions)",
         f"{count}/{tried} recommended packages could settle elsewhere from a different start")


def _correlated(inp, pi, n=2000):
    """Success rate if every effect and cost errs in the same direction in each draw."""
    rng = np.random.default_rng(7)
    u = rng.random((n, 1, 1))

    def at(lo, mid, hi):
        return np.where(u < 0.5, mid + (lo - mid) * (1 - 2 * u), mid + (hi - mid) * (2 * u - 1))

    d = at(inp.delta_lo[None], inp.delta[None], inp.delta_hi[None])
    c = at(inp.cost_lo[None], inp.cost[None], inp.cost_hi[None])
    direction = -1 if inp.target < inp.baseline else 1
    pay = inp.weight[None, :, None] * inp.value * direction * d - c
    cal = calibrate(pay, inp.share0, inp.valid)
    _, values = outcome(inp, Draws(d, pay, cal, None, None), pi)
    return float(reached(inp, values).mean())


def uncertainty_success(rng, n=20):
    central, independent, correlated = [], [], []
    for _ in range(n):
        p = random_problem(rng, target=80.0)
        cal, pkg = solve(p)
        if not pkg.found:
            continue
        inp = uncertain_inputs(p)
        mc = check_uncertainty(inp, pkg.incentive, cal, p["payoff"])
        central.append(mc["recommended"]["success_rate"])
        if mc["robust"]:
            independent.append(mc["robust"]["success_rate"])
            correlated.append(_correlated(inp, mc["robust"]["incentive"]))
    show("The cheapest (headline) package is a knife-edge",
         f"it reaches the target in {np.mean(central):.0%} of uncertainty draws ({len(central)} problems)")
    show("Robust package under systematic (correlated) estimation error",
         f"claimed {np.mean(independent):.0%} with independent errors; {np.mean(correlated):.0%} "
         f"(worst {min(correlated):.0%}) if every estimate errs in the same direction ({len(correlated)} problems)")


def real_run(data, label):
    """Measurements on a real run's simulation input, without saving charts."""
    import simulation
    model = simulation.model_from_payload(data)
    t = time.time()
    out = analyse_quietly(model)
    elapsed = time.time() - t
    w, unc = out["with_incentives"], out["uncertainty"] or {}
    robust = unc.get("robust")
    fits = [c["fit"] for c in out["calibration"]]
    fallbacks = sum(c["fallback"] for c in out["calibration"])
    costs = []
    for f in (0.5, 2.0):
        c2 = calibrate(model.payoff, model.share0, model.valid, model.A,
                       tau_scale=np.full(len(model.actor_names), f))
        pkg = optimise(model.payoff, model.delta, model.share0, model.valid, model.baseline, model.target, c2,
                       model.A, model.E)
        costs.append(f"£{pkg.spend:,.0f}m" if pkg.found else "not reachable")
    show(f"{label}: {data['metric_name']}",
         f"with no incentives the metric stays at {out['no_incentive']['final_value']:.2f} "
         f"(baseline {model.baseline:g})\n"
         f"  pay-offs explain {np.median(fits):.0%} of today's take-up (median actor); {fallbacks} actor(s) "
         f"use the default responsiveness\n"
         f"  package £{w['total_cost']:,.0f}m ({elapsed:.0f}s), reaches target {w['reaches_target']} after "
         f"{w['t_hit']} rounds; succeeds in {(unc.get('recommended') or {}).get('success_rate', float('nan')):.0%} "
         f"of draws; robust package: {'£%.0fm' % robust['total_cost'] if robust else 'none found'}\n"
         f"  if every actor were twice as responsive: {costs[0]}; half as responsive: {costs[1]}")


def live_run():
    import json
    import urllib.request
    try:
        data = json.load(urllib.request.urlopen("http://127.0.0.1:5001/get_simulation_data", timeout=5))
    except Exception as e:
        show("The run held by the app", f"skipped: could not read it ({e})")
        return
    real_run(data, "The run held by the app")


if __name__ == "__main__":
    start = time.time()
    drift_without_incentives(np.random.default_rng(2026))
    shares_matter(np.random.default_rng(2028))
    metric_unbounded()
    optimiser_vs_grid(np.random.default_rng(7))
    several_end_states(np.random.default_rng(31))
    uncertainty_success(np.random.default_rng(2026))
    real_run(load_fixture(), "The saved real run")
    if "--live" in sys.argv:
        live_run()
    print(f"\nDone in {time.time() - start:.0f}s")
