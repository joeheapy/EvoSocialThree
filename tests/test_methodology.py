"""
Correctness tests for the incentive methodology.

Run from the project root:
    .venv/bin/python -m unittest discover tests -v

Random problems are seeded, so every run checks the same cases. These tests
check that the maths does what it claims; tests/methodology_findings.py
measures the method's known limitations.
"""

import unittest

import numpy as np

from api.llm.infer_payoffs import ActorEntry, Strategy
from maths.calculate_payoffs import compute_payoffs
from maths.dynamic_optimiser import optimise
from maths.dynamics import simulate
from maths.incentives import find_incentives
from maths.uncertainty import check_uncertainty, sample, settle, _reached
from simulation import run_simulation
from tests.helpers import (app_warm_starts, brute_force_exact, equilibrium_benchmark, model_of, random_interactions,
                           random_problem, uncertain_inputs)


class TestPayoffs(unittest.TestCase):
    def test_formula(self):
        """pay-off = weight × value per unit × improvement − cost; negative costs count as 0."""
        strategies = [
            Strategy(id="CG-1", description="", commitment_level="High", delta=-4.0, private_cost=30.0),
            Strategy(id="CG-2", description="", commitment_level="Low", delta=1.0, private_cost=-5.0),
        ]
        actor = ActorEntry(sector="Central Government", role_in_alleviating_child_poverty="",
                           actor_index="g=1", actor_id="CG", weight=0.6, strategies=strategies)
        out = compute_payoffs([actor], value_per_unit_gbp_m=10.0, direction=-1)[0]
        got = [s.payoff_epoch_0 for s in out.strategies]
        self.assertTrue(np.allclose(got, [0.6 * 10 * 4 - 30, 0.6 * 10 * -1 - 0]), got)

    def test_weight_clamped(self):
        strategies = [Strategy(id="X-1", description="", commitment_level="High", delta=-1.0, private_cost=0.0)]
        actor = ActorEntry(sector="X", role_in_alleviating_child_poverty="", actor_index="g=1",
                           actor_id="X", weight=1.7, strategies=strategies)
        self.assertEqual(compute_payoffs([actor], 1.0, -1)[0].weight, 1.0)


class TestDynamics(unittest.TestCase):
    def test_invariants_and_convergence(self):
        """Shares always sum to 1, the metric starts at the baseline, and every actor
        settles on its best strategy, except near-ties (best leads by < 2% of its spread)."""
        rng = np.random.default_rng(2026)
        for i in range(300):
            p = random_problem(rng)
            _, _, series, history = simulate(p["payoff"], p["delta"], p["share0"], p["valid"],
                                             p["baseline"], epochs=300, record=True)
            H = np.stack(history)
            self.assertTrue(np.allclose(H.sum(axis=-1), 1.0), f"problem {i}: shares do not sum to 1")
            self.assertAlmostEqual(float(series[0]), p["baseline"], msg=f"problem {i}: wrong start")
            best = p["payoff"].argmax(axis=1)
            final_on_best = H[-1, np.arange(len(best)), best]
            srt = np.sort(p["payoff"], axis=1)
            lead = (srt[:, -1] - srt[:, -2]) / (srt[:, -1] - srt[:, 0])
            unsettled = final_on_best <= 0.99
            self.assertTrue(np.all(lead[unsettled] < 0.02),
                            f"problem {i}: actor not settled despite a clear best strategy")


class TestExactSearch(unittest.TestCase):
    def test_matches_brute_force(self):
        """The knapsack search finds the true cheapest package (or none when none exists)."""
        rng = np.random.default_rng(7)
        feasible = 0
        for i in range(300):
            p = random_problem(rng)
            res = find_incentives(p["payoff"], p["delta"], p["share0"], p["baseline"], p["target"],
                                  n_alternatives=0)
            best = brute_force_exact(p)
            self.assertEqual(res.feasible, best is not None, f"problem {i}: feasibility differs")
            if best is not None:
                feasible += 1
                self.assertAlmostEqual(res.best.total_cost, best, places=6, msg=f"problem {i}")
        self.assertGreater(feasible, 100, "too few feasible problems to be a meaningful test")

    def test_alternatives_cost_at_least_the_best(self):
        rng = np.random.default_rng(8)
        for _ in range(50):
            p = random_problem(rng)
            res = find_incentives(p["payoff"], p["delta"], p["share0"], p["baseline"], p["target"])
            for alt in res.alternatives:
                self.assertGreaterEqual(alt.total_cost, res.best.total_cost - 1e-9)
                self.assertGreaterEqual(alt.gain, abs(p["target"] - p["baseline"]) - 1e-9)

    def test_recommended_package_reaches_target_in_simulation(self):
        """Applying the package and running the dynamics really reaches the target."""
        rng = np.random.default_rng(9)
        checked = 0
        for i in range(300):
            p = random_problem(rng)
            res = find_incentives(p["payoff"], p["delta"], p["share0"], p["baseline"], p["target"],
                                  n_alternatives=0)
            if not res.feasible:
                continue
            checked += 1
            G, K = p["payoff"].shape
            pi = np.zeros((G, K))
            pi[np.arange(G), res.best.choice] = res.best.incentives
            self.assertIsNotNone(run_simulation(model_of(p), pi, 300).t_hit, f"problem {i}: target missed")
        self.assertGreater(checked, 100)


class TestUncertainty(unittest.TestCase):
    def test_robust_package_holds_on_fresh_draws(self):
        """The robust package's success rate holds on 5,000 draws it was not fitted to."""
        rng = np.random.default_rng(2026)
        checked = 0
        for _ in range(25):
            p = random_problem(rng)
            inp = uncertain_inputs(p)
            res = find_incentives(p["payoff"], p["delta"], p["share0"], p["baseline"], p["target"],
                                  n_alternatives=0)
            if not res.feasible:
                continue
            mc = check_uncertainty(inp, res.best.choice, res.best.incentives, res.margins)
            if not mc["robust"]:
                continue
            checked += 1
            G, K = p["payoff"].shape
            pi = np.zeros((G, K))
            pi[np.arange(G), mc["robust"]["choice"]] = mc["robust"]["incentives"]
            delta, payoff = sample(inp, 5000, np.random.default_rng(999))
            fresh = _reached(inp, settle(inp, delta, payoff, pi)[0]).mean()
            self.assertGreaterEqual(fresh, mc["confidence"] - 0.02,
                                    f"claimed {mc['robust']['success_rate']:.1%}, fresh draws {fresh:.1%}")
        self.assertGreater(checked, 0, "no problem produced a robust package")

    def test_repeatable(self):
        """A fixed seed means the same inputs give the same answer."""
        p = random_problem(np.random.default_rng(3), target=85.0)
        res = find_incentives(p["payoff"], p["delta"], p["share0"], p["baseline"], p["target"], n_alternatives=0)
        a = check_uncertainty(uncertain_inputs(p), res.best.choice, res.best.incentives, res.margins)
        b = check_uncertainty(uncertain_inputs(p), res.best.choice, res.best.incentives, res.margins)
        self.assertEqual(a["recommended"]["success_rate"], b["recommended"]["success_rate"])
        self.assertEqual(a["robust"], b["robust"])


class TestGradientOptimiser(unittest.TestCase):
    def test_close_to_enumeration_benchmark(self):
        """With interactions, the optimiser usually finds a package close in cost to the
        cheapest one found by enumerating every equilibrium. Thresholds reflect today's
        behaviour (see tests/methodology_findings.py), so a regression fails the test."""
        rng = np.random.default_rng(78)
        ratios, missed, tried = [], 0, 0
        while len(ratios) + missed < 8 and tried < 100:
            tried += 1
            p = random_problem(rng, G=4, target=80.0)
            G, K = p["payoff"].shape
            A = random_interactions(rng, G, K)
            bench = equilibrium_benchmark(p, A)
            if bench is None:
                continue
            pkg = optimise(p["payoff"], p["delta"], p["share0"], p["valid"], p["baseline"], p["target"],
                           A, None, warm_starts=app_warm_starts(p, A))
            if pkg.found:
                ratios.append(pkg.spend / max(bench, 1e-9))
            else:
                missed += 1
        self.assertGreaterEqual(len(ratios), 6, f"optimiser missed {missed} of {len(ratios) + missed}")
        self.assertLessEqual(float(np.median(ratios)), 1.10)
        self.assertLessEqual(max(ratios), 1.60)


if __name__ == "__main__":
    unittest.main()
