"""
Correctness tests for the incentive methodology.

Run from the project root:
    .venv/bin/python -m unittest discover tests -v

Random problems are seeded, so every run checks the same cases. These tests
check that the maths does what it claims; tests/methodology_findings.py
measures the method's known limitations.
"""

import unittest

import autograd.numpy as anp
import numpy as np
from autograd import grad

from api.llm.infer_payoffs import ActorEntry, Strategy
from maths.calculate_payoffs import compute_payoffs
from maths.choice import calibrate, take_up
from maths.dynamics import end_states, settle, simulate
from maths.optimiser import optimise
from maths.uncertainty import check_uncertainty, outcome, reached, sample
from simulation import _several_end_states, run_simulation
from tests.helpers import grid_cheapest, model_of, random_interactions, random_problem, uncertain_inputs


def solve(p, A=None, **kw):
    cal = calibrate(p["payoff"], p["share0"], p["valid"], A)
    pkg = optimise(p["payoff"], p["delta"], p["share0"], p["valid"], p["baseline"], p["target"], cal, A,
                   **kw)
    return cal, pkg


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


class TestCalibration(unittest.TestCase):
    def test_no_drift_without_incentives(self):
        """Today's take-up is the resting point: with no incentives nothing moves,
        with or without interactions."""
        rng = np.random.default_rng(2026)
        for i in range(200):
            p = random_problem(rng)
            A = random_interactions(rng, 6, 3) if i % 2 else None
            cal = calibrate(p["payoff"], p["share0"], p["valid"], A)
            share, P = simulate(p["payoff"], p["delta"], p["share0"], p["valid"], p["baseline"], cal,
                                0.0, A, None, rounds=300)
            self.assertLess(np.abs(np.asarray(share) - p["share0"]).max(), 1e-9, f"problem {i}")
            self.assertLess(abs(float(P) - p["baseline"]), 1e-9 * abs(p["target"] - p["baseline"]))

    def test_recovers_responsiveness(self):
        """If today's take-up follows the pay-offs exactly, calibration finds that tau and a perfect fit."""
        rng = np.random.default_rng(3)
        for _ in range(50):
            payoff = rng.normal(0, 100, (4, 3))
            tau = rng.uniform(0.3, 3.0, 4) * (payoff.max(axis=1) - payoff.min(axis=1))
            valid = np.ones((4, 3), bool)
            share0 = np.asarray(take_up(payoff, tau, valid))
            cal = calibrate(payoff, share0, valid)
            self.assertTrue(np.allclose(cal.tau, tau, rtol=1e-6))
            self.assertTrue(np.allclose(cal.fit, 1.0))
            self.assertTrue(np.allclose(cal.const, 0.0, atol=1e-6 * np.abs(payoff).max()))

    def test_weak_fit_means_hard_to_move(self):
        """When pay-offs barely explain today's take-up, the actor is treated as unresponsive
        (large tau), not as hugely responsive."""
        payoff = np.array([[30.0, 10.0, 0.0]])
        share0 = np.array([[0.36, 0.30, 0.34]])     # nearly unrelated to the pay-offs
        cal = calibrate(payoff, share0, np.ones((1, 3), bool))
        self.assertLess(cal.fit[0], 0.5)
        self.assertAlmostEqual(cal.tau[0], 10 * 30.0)   # the upper limit: 10 × the pay-off spread

    def test_tau_is_the_inverse_slope_of_log_take_up_on_pay_offs(self):
        rng = np.random.default_rng(16)
        for _ in range(50):
            payoff = rng.normal(0, 100, (1, 4))
            share0 = rng.dirichlet(np.ones(4) * 2, 1)
            cal = calibrate(payoff, share0, np.ones((1, 4), bool))
            if cal.fallback[0]:
                continue
            slope = np.polyfit(payoff[0], np.log(share0[0]), 1)[0]
            spread = payoff.max() - payoff.min()
            self.assertAlmostEqual(cal.tau[0], np.clip(1 / slope, 0.1 * spread, 10 * spread),
                                   delta=1e-9 * spread)

    def test_disagreement_is_flagged(self):
        """When the best-paying strategies are the least used, tau falls back to the pay-off spread."""
        payoff = np.array([[100.0, 50.0, 0.0]])
        share0 = np.array([[0.1, 0.3, 0.6]])
        cal = calibrate(payoff, share0, np.ones((1, 3), bool))
        self.assertTrue(cal.fallback[0])
        self.assertEqual(cal.fit[0], 0.0)
        self.assertAlmostEqual(cal.tau[0], 100.0)

    def test_take_up_rises_with_its_incentive(self):
        rng = np.random.default_rng(4)
        p = random_problem(rng)
        cal = calibrate(p["payoff"], p["share0"], p["valid"])
        before = None
        for level in np.linspace(0, 5, 11):
            pi = np.zeros((6, 3))
            pi[:, 0] = level * cal.tau
            share, _ = settle(p["payoff"], p["delta"], p["share0"], p["valid"], p["baseline"], cal, pi)
            if before is not None:
                self.assertTrue(np.all(np.asarray(share)[:, 0] >= before - 1e-12))
            before = np.asarray(share)[:, 0]


class TestDynamics(unittest.TestCase):
    def test_invariants_and_resting_point(self):
        """Take-up sums to 1, the metric starts at the baseline, and without interactions the
        simulation settles where the closed form says."""
        rng = np.random.default_rng(5)
        for i in range(100):
            p = random_problem(rng)
            cal = calibrate(p["payoff"], p["share0"], p["valid"])
            pi = rng.uniform(0, 3, (6, 3)) * cal.tau[:, None]
            _, _, series, history = simulate(p["payoff"], p["delta"], p["share0"], p["valid"],
                                             p["baseline"], cal, pi, rounds=200, record=True)
            H = np.stack(history)
            self.assertTrue(np.allclose(H.sum(axis=-1), 1.0), f"problem {i}")
            self.assertAlmostEqual(float(series[0]), p["baseline"], msg=f"problem {i}")
            share, P = settle(p["payoff"], p["delta"], p["share0"], p["valid"], p["baseline"], cal, pi)
            self.assertTrue(np.allclose(H[-1], share, atol=1e-8), f"problem {i}")

    def test_several_resting_points_are_detected(self):
        """Two actors who each gain a lot when the other adopts strategy 1 (coordination) can
        settle with both on it or both off it, depending on the start; Step 6's warning fires.
        Without interactions there is one resting point and no warning."""
        p = dict(payoff=np.zeros((2, 2)), cost=np.zeros((2, 2)), delta=np.array([[-5.0, 0.0], [-5.0, 0.0]]),
                 share0=np.array([[0.2, 0.8], [0.2, 0.8]]), valid=np.ones((2, 2), bool),
                 baseline=100.0, target=90.0)
        A = np.zeros((2, 2, 2, 2))
        A[0, 0, 1, 0] = A[1, 0, 0, 0] = 60.0
        for interactions, several in ((A, True), (None, False)):
            cal = calibrate(p["payoff"], p["share0"], p["valid"], interactions)
            values = end_states(p["payoff"], p["delta"], p["share0"], p["valid"], p["baseline"], cal,
                                0.0, interactions)
            self.assertEqual(max(values) - min(values) > 1.0, several, values)
            self.assertEqual(_several_end_states(model_of(p, interactions), cal, np.zeros((2, 2))), several)
            # Whatever else is possible, from today's take-up nothing moves
            self.assertAlmostEqual(values[0], p["baseline"])

    def test_gradients_at_the_resting_point(self):
        """With interactions, gradients from the implicit function theorem match finite differences."""
        rng = np.random.default_rng(6)
        for _ in range(5):
            p = random_problem(rng, G=4)
            A = random_interactions(rng, 4, 3, n=6)
            cal = calibrate(p["payoff"], p["share0"], p["valid"], A)
            pi0 = rng.uniform(0, 2, (4, 3)) * cal.tau[:, None]

            def f(pi):
                share, P = settle(p["payoff"], p["delta"], p["share0"], p["valid"], p["baseline"],
                                  cal, pi, A)
                return P + 1e-3 * anp.sum(pi * share)

            g = grad(f)(pi0)
            fd = np.zeros_like(pi0)
            for idx in np.ndindex(pi0.shape):
                e = np.zeros_like(pi0)
                e[idx] = 1e-4 * cal.tau[idx[0]]
                fd[idx] = (f(pi0 + e) - f(pi0 - e)) / (2 * e[idx])
            self.assertTrue(np.allclose(g, fd, rtol=1e-4, atol=1e-7 * np.abs(fd).max()))


class TestOptimiser(unittest.TestCase):
    def test_matches_grid_search(self):
        """On small problems the optimiser is at least as cheap as a fine brute-force grid,
        and finds a package whenever the grid does."""
        rng = np.random.default_rng(7)
        checked = 0
        for i in range(25):
            p = random_problem(rng, G=2, K=2, reach=(0.7, 1.5))
            best = grid_cheapest(p)
            _, pkg = solve(p)
            if best is None:
                continue
            checked += 1
            self.assertTrue(pkg.found, f"problem {i}: grid found a package, optimiser did not")
            self.assertLessEqual(pkg.spend, best * 1.001, f"problem {i}")
        self.assertGreaterEqual(checked, 12)

    def test_matches_grid_search_with_interactions(self):
        rng = np.random.default_rng(8)
        levels = np.concatenate([[0.0], np.geomspace(0.05, 20.0, 16)])
        checked = 0
        for i in range(8):
            p = random_problem(rng, G=2, K=2, reach=(0.7, 1.5))
            A = random_interactions(rng, 2, 2, n=2)
            best = grid_cheapest(p, A, levels=levels)
            _, pkg = solve(p, A)
            if best is None:
                continue
            checked += 1
            self.assertTrue(pkg.found, f"problem {i}: grid found a package, optimiser did not")
            self.assertLessEqual(pkg.spend, best * 1.001, f"problem {i}")
        self.assertGreaterEqual(checked, 4)

    def test_package_reaches_target_in_simulation(self):
        """Every package reported as found reaches the target in the simulation the app runs."""
        rng = np.random.default_rng(9)
        found = 0
        for i in range(30):
            p = random_problem(rng)
            A = random_interactions(rng, 6, 3) if i % 3 == 0 else None
            cal, pkg = solve(p, A)
            if not pkg.found:
                continue
            found += 1
            run = run_simulation(model_of(p, A), cal, pkg.incentive)
            self.assertIsNotNone(run.t_hit, f"problem {i}: package does not reach the target")
        self.assertGreater(found, 15)

    def test_unreachable_target_is_reported(self):
        rng = np.random.default_rng(10)
        p = random_problem(rng, target=-500.0)
        _, pkg = solve(p)
        self.assertFalse(pkg.found)


class TestUncertainty(unittest.TestCase):
    def _problem(self, seed, A=False):
        rng = np.random.default_rng(seed)
        while True:
            p = random_problem(rng, target=80.0)
            inter = random_interactions(rng, 6, 3) if A else None
            cal, pkg = solve(p, inter)
            if pkg.found:
                return p, inter, cal, pkg

    def test_no_incentives_never_drifts(self):
        p, A, cal, pkg = self._problem(11)
        mc = check_uncertainty(uncertain_inputs(p, A), pkg.incentive, cal, p["payoff"])
        self.assertTrue(np.allclose(mc["free_values"], p["baseline"]))

    def test_robust_package_holds_on_fresh_draws(self):
        """The robust package's success rate holds on draws it was not fitted or tested on."""
        for seed, A in ((12, False), (13, False), (14, True)):
            p, inter, cal, pkg = self._problem(seed, A)
            inp = uncertain_inputs(p, inter)
            mc = check_uncertainty(inp, pkg.incentive, cal, p["payoff"])
            if mc["robust"] is None:
                continue
            fresh = sample(inp, 1000, np.random.default_rng(999))
            _, values = outcome(inp, fresh, mc["robust"]["incentive"])
            self.assertGreaterEqual(reached(inp, values).mean(), mc["confidence"] - 0.04, f"seed {seed}")

    def test_repeatable(self):
        p, A, cal, pkg = self._problem(15)
        inp = uncertain_inputs(p)
        a = check_uncertainty(inp, pkg.incentive, cal, p["payoff"])
        b = check_uncertainty(inp, pkg.incentive, cal, p["payoff"])
        self.assertEqual(a["recommended"], b["recommended"])
        self.assertEqual(a["robust"] is None, b["robust"] is None)
        if a["robust"]:
            self.assertEqual(a["robust"]["total_cost"], b["robust"]["total_cost"])


if __name__ == "__main__":
    unittest.main()
