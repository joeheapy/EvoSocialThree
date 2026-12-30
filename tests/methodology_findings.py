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

import maths.incentives as incentives_mod
from maths.dynamic_optimiser import optimise
from maths.dynamics import simulate
from maths.incentives import find_incentives
from maths.uncertainty import check_uncertainty, settle, _reached
from simulation import run_simulation
from tests.helpers import analyse_quietly, app_warm_starts, load_fixture, equilibrium_benchmark, random_interactions, random_problem, uncertain_inputs


def show(name, detail):
    print(f"\n• {name}\n  {detail}")


def unsettled_near_ties(rng, n=300):
    unsettled = 0
    for _ in range(n):
        p = random_problem(rng)
        share = simulate(p["payoff"], p["delta"], p["share0"], p["valid"], p["baseline"], epochs=300)[0]
        best = p["payoff"].argmax(axis=1)
        unsettled += share[np.arange(len(best)), best].min() <= 0.99
    show("Near-ties do not settle within the 300 simulated rounds",
         f"{unsettled}/{n} problems had an actor still split after 300 rounds")


def margin_premium(rng, n=300):
    premium, original = [], incentives_mod.MARGIN_FRACTION
    try:
        for _ in range(n):
            p = random_problem(rng)
            incentives_mod.MARGIN_FRACTION = original
            a = find_incentives(p["payoff"], p["delta"], p["share0"], p["baseline"], p["target"], n_alternatives=0)
            incentives_mod.MARGIN_FRACTION = 0.0
            b = find_incentives(p["payoff"], p["delta"], p["share0"], p["baseline"], p["target"], n_alternatives=0)
            if a.feasible and b.feasible and b.best.total_cost > 0:
                premium.append(a.best.total_cost / b.best.total_cost - 1)
    finally:
        incentives_mod.MARGIN_FRACTION = original
    show(f"Cost of the fixed {original:.0%} safety margin",
         f"adds {np.median(premium):.0%} to the package cost (median), {np.percentile(premium, 90):.0%} at "
         f"the 90th percentile, across {len(premium)} problems")


def shares_and_endpoints(rng, n=200):
    same, change = 0, []
    for _ in range(n):
        p = random_problem(rng)
        q = dict(p, share0=rng.dirichlet(np.ones(3) * 2, 6))
        ends = [simulate(x["payoff"], x["delta"], x["share0"], x["valid"], x["baseline"], epochs=300)[0].argmax(1)
                for x in (p, q)]
        same += np.array_equal(*ends)
        a, b = (find_incentives(x["payoff"], x["delta"], x["share0"], x["baseline"], x["target"], n_alternatives=0)
                for x in (p, q))
        if a.feasible and b.feasible and a.best.total_cost > 0:
            change.append(abs(b.best.total_cost / a.best.total_cost - 1))
    show("Starting behaviour shares do not change where actors end up",
         f"{same}/{n} problems end on the same strategies after re-drawing every share; "
         f"the cheapest cost still moved by {np.median(change):.0%} (median)")


def metric_unbounded():
    delta = np.array([[-6.0, -2.0, 1.0], [-5.0, -1.0, 0.4], [-4.0, -0.8, 0.2]])
    payoff = np.array([[5, 1, 0], [4, 1, 0], [3, 1, 0]], float)
    _, P = simulate(payoff, delta, np.full((3, 3), 1 / 3), np.ones((3, 3), bool), 5.0, epochs=300)
    show("The metric has no bounds", f"a 5% rate with three strong strategies settles at {float(P):.2f}%")


def uncertainty_success(rng, n=25):
    central, independent, correlated = [], [], []
    for _ in range(n):
        p = random_problem(rng)
        inp = uncertain_inputs(p)
        res = find_incentives(p["payoff"], p["delta"], p["share0"], p["baseline"], p["target"], n_alternatives=0)
        if not res.feasible:
            continue
        mc = check_uncertainty(inp, res.best.choice, res.best.incentives, res.margins)
        central.append(mc["recommended"]["success_rate"])
        if not mc["robust"]:
            continue
        G, K = p["payoff"].shape
        pi = np.zeros((G, K))
        pi[np.arange(G), mc["robust"]["choice"]] = mc["robust"]["incentives"]
        independent.append(mc["robust"]["success_rate"])
        # Systematic error: one shared quantile per draw for every effect and cost, so all
        # estimates are optimistic or pessimistic together (high u = less helpful, dearer)
        u = np.random.default_rng(7).random((5000, 1, 1))

        def at(lo, mid, hi):
            return np.where(u < 0.5, mid + (lo - mid) * (1 - 2 * u), mid + (hi - mid) * (2 * u - 1))

        d = at(inp.delta_lo[None], inp.delta[None], inp.delta_hi[None])
        c = at(inp.cost_lo[None], inp.cost[None], inp.cost_hi[None])
        direction = -1 if inp.target < inp.baseline else 1
        pay = p["weight"][None, :, None] * p["value"] * direction * d - c
        correlated.append(_reached(inp, settle(inp, d, pay, pi)[0]).mean())
    show("The cheapest (headline) package is a knife-edge",
         f"it reaches the target in {np.mean(central):.0%} of uncertainty draws ({len(central)} problems)")
    show("Robust package under systematic (correlated) estimation error",
         f"claimed {np.mean(independent):.0%} with independent errors; {np.mean(correlated):.0%} "
         f"(worst {min(correlated):.0%}) if every estimate errs in the same direction ({len(correlated)} problems)")


def gradient_optimiser(rng, n=25):
    ratios, missed, tried, times = [], 0, 0, []
    while len(ratios) + missed < n and tried < 300:
        tried += 1
        p = random_problem(rng, G=4, target=80.0)
        G, K = p["payoff"].shape
        A = random_interactions(rng, G, K)
        bench = equilibrium_benchmark(p, A)
        if bench is None:
            continue
        t = time.time()
        pkg = optimise(p["payoff"], p["delta"], p["share0"], p["valid"], p["baseline"], p["target"],
                       A, None, warm_starts=app_warm_starts(p, A))
        times.append(time.time() - t)
        if pkg.found:
            ratios.append(pkg.spend / max(bench, 1e-9))
        else:
            missed += 1
    r = np.array(ratios)
    show("Gradient optimiser (actors interact) vs the cheapest equilibrium found by enumeration",
         f"{len(r) + missed} problems: no package found in {missed}; when found, cost {np.median(r):.2f}× the "
         f"benchmark (median), {r.max():.2f}× worst, >10% dearer in {np.mean(r > 1.10):.0%}; "
         f"{np.mean(times):.1f}s per run")


def real_run(data, label):
    """Measurements on a real run's simulation input, without saving charts."""
    import simulation
    model = simulation.model_from_payload(data)
    best = model.payoff.argmax(axis=1)
    drift = run_simulation(model, None, 300).P_series[-1]
    t = time.time()
    out = analyse_quietly(model)
    elapsed = time.time() - t
    w, unc = out["with_incentives"], out["uncertainty"] or {}
    robust = unc.get("robust")
    show(f"{label}: {data['metric_name']}",
         f"{np.mean(model.share0[np.arange(len(best)), best]):.0%} of today's effort is on each actor's best "
         f"strategy, so with no incentives the metric drifts {model.baseline:g} → {drift:.1f}\n"
         f"  package £{w['total_cost']:,.0f}m ({out['method']}, {elapsed:.0f}s), reaches target "
         f"{w['reaches_target']}; succeeds in {(unc.get('recommended') or {}).get('success_rate', float('nan')):.0%} "
         f"of draws; robust package: {'£%.0fm' % robust['total_cost'] if robust else 'none found'}")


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
    unsettled_near_ties(np.random.default_rng(2026))
    margin_premium(np.random.default_rng(2027))
    shares_and_endpoints(np.random.default_rng(2028))
    metric_unbounded()
    uncertainty_success(np.random.default_rng(2026))
    gradient_optimiser(np.random.default_rng(78))
    real_run(load_fixture(), "The saved real run")
    if "--live" in sys.argv:
        live_run()
    print(f"\nDone in {time.time() - start:.0f}s")
