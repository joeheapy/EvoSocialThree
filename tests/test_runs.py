"""
Tests for saving and loading runs, the simulation payload, and the saved real
run. Run from the project root:

    .venv/bin/python -m unittest discover -s tests -t .

After an intended change to the method, refresh the recorded results of the
saved run with:

    .venv/bin/python -m tests.test_runs --update-baseline
"""

import io
import json
import sys
import unittest
from unittest import mock

from api.llm.infer_actors import ActorsTable
from api.llm.infer_outcome_target import OutcomeTargets
from api.llm.infer_payoffs import ActorEntry as PayoffActor
from runs import PayoffsContainer, dump_run, load_run, simulation_payload
from simulation import model_from_payload
from tests.helpers import OVERCROWDING_BASELINE, analyse_quietly, key_numbers, load_fixture


def run_from_fixture(fixture: dict) -> dict:
    """A complete app run (the `results` dict) rebuilt around the saved simulation input."""
    actors = []
    for i, a in enumerate(fixture["actors"]):
        actor_id = a["strategies"][0]["id"].split("-")[0]
        actors.append({"sector": a["sector"], "role_in_alleviating_child_poverty": "",
                       "actor_index": f"g={i + 1}", "actor_id": actor_id,
                       "weight": a["weight"], "strategies": a["strategies"]})
    target = {"metric_name": fixture["metric_name"], "from_value": fixture["baseline"],
              "from_unit": fixture["unit"], "to_value": fixture["target"], "to_unit": fixture["unit"],
              "timeframe_years": fixture["timeframe_years"], "metric_type": fixture["metric_type"],
              "lower_bound": fixture["lower_bound"], "upper_bound": fixture["upper_bound"],
              "rationale": "", "sources": []}
    other = {**target, "metric_name": "Another target", "to_value": fixture["baseline"] - 1}
    objective = {"metric_name": fixture["metric_name"], "unit": fixture["unit"],
                 "baseline": fixture["baseline"], "target": fixture["target"],
                 "timeframe_years": fixture["timeframe_years"], "metric_type": fixture["metric_type"],
                 "lower_bound": fixture["lower_bound"], "upper_bound": fixture["upper_bound"]}
    table = PayoffsContainer([PayoffActor.model_validate(a) for a in actors],
                             fixture["value_per_unit_gbp_m"], "", objective,
                             fixture["value_per_unit_low"], fixture["value_per_unit_high"])
    table.interactions = fixture["interactions"]
    return {
        "problem": "Prison overcrowding in England and Wales.", "problem_submitted": True,
        "actors_table": ActorsTable.model_validate({"actors": actors}), "actors_table_error": False,
        "outcome_targets": OutcomeTargets.model_validate({"targets": [target, other, other]}),
        "outcome_targets_error": False, "system_objective_selected": True,
        "selected_objective_index": 0, "payoffs_table": table, "payoffs_table_error": False,
        "payoffs_analysis": None, "payoffs_analysis_error": False,
        "simulation_results": None, "simulation_error": False,
    }


class TestSaveAndLoad(unittest.TestCase):
    def setUp(self):
        self.fixture = load_fixture()
        self.run = run_from_fixture(self.fixture)

    def test_round_trip(self):
        saved = json.loads(json.dumps(dump_run(self.run)))
        loaded = load_run(saved)
        self.assertEqual(dump_run(loaded), saved)
        self.assertEqual(simulation_payload(loaded), simulation_payload(self.run))

    def test_payload_matches_the_saved_input(self):
        payload = simulation_payload(self.run)
        for key in ("baseline", "target", "unit", "metric_name", "timeframe_years", "metric_type",
                    "lower_bound", "upper_bound", "value_per_unit_gbp_m", "interactions"):
            self.assertEqual(payload[key], self.fixture[key], key)
        self.assertEqual([a["strategies"] for a in payload["actors"]],
                         [a["strategies"] for a in self.fixture["actors"]])

    def test_rejects_other_files(self):
        for bad in ({}, {"format": 99}, [], {"format": 1, "actors_table": {"actors": "x"}}):
            with self.assertRaises(ValueError):
                load_run(bad)

    def test_old_targets_without_metric_type_still_load(self):
        saved = json.loads(json.dumps(dump_run(self.run)))
        for t in saved["outcome_targets"]["targets"]:
            for key in ("metric_type", "lower_bound", "upper_bound"):
                t.pop(key)
        loaded = load_run(saved)
        payload = simulation_payload(loaded)
        self.assertEqual(payload["metric_type"], "other")
        self.assertIsNone(payload["upper_bound"])

    def test_drops_simulation_from_an_earlier_model(self):
        """Step 6 results saved before the take-up model can't be shown, so they are cleared."""
        self.run["simulation_results"] = {"success": True, "method": "gradient", "plot_files": {}}
        saved = json.loads(json.dumps(dump_run(self.run)))
        self.assertIsNone(load_run(saved)["simulation_results"])

    def test_drops_simulation_whose_charts_are_gone(self):
        self.run["simulation_results"] = {"success": True, "method": "take-up",
                                          "plot_files": {"metric": "missing.png"}}
        saved = json.loads(json.dumps(dump_run(self.run)))
        self.assertIsNotNone(load_run(saved)["simulation_results"])
        self.assertIsNone(load_run(saved, plot_dir="/nonexistent")["simulation_results"])


class TestRoutes(unittest.TestCase):
    def setUp(self):
        import main
        self.main = main
        self.client = main.app.test_client()
        self.saved_results = dict(main.results)
        main.results.clear()
        main.results.update(run_from_fixture(load_fixture()), load_error=None)

    def tearDown(self):
        self.main.results.clear()
        self.main.results.update(self.saved_results)

    def test_save_then_load(self):
        r = self.client.get("/run/save")
        self.assertEqual(r.status_code, 200)
        self.assertIn("attachment", r.headers["Content-Disposition"])
        before = self.client.get("/get_simulation_data").get_json()

        self.client.post("/reset")
        self.assertEqual(self.client.get("/get_simulation_data").status_code, 404)

        r = self.client.post("/run/load", data={"run_file": (io.BytesIO(r.data), "run.json")},
                             content_type="multipart/form-data")
        self.assertEqual(r.status_code, 302)
        self.assertEqual(self.client.get("/get_simulation_data").get_json(), before)

    def test_bad_file_keeps_the_run_and_shows_an_error(self):
        before = self.client.get("/get_simulation_data").get_json()
        self.client.post("/run/load", data={"run_file": (io.BytesIO(b"not json"), "x.json")},
                         content_type="multipart/form-data")
        self.assertIn(b"not valid JSON", self.client.get("/").data)
        self.assertEqual(self.client.get("/get_simulation_data").get_json(), before)
        self.assertNotIn(b"not valid JSON", self.client.get("/").data)   # shown once


class TestSimulationInput(unittest.TestCase):
    def test_timeframe_and_bounds_reach_the_model(self):
        model = model_from_payload(load_fixture())
        self.assertEqual(model.timeframe_years, 8)
        self.assertEqual(model.metric_type, "rate")
        self.assertEqual((model.lower_bound, model.upper_bound), (0.0, 100.0))

    def test_bounds_that_contradict_the_target_are_dropped(self):
        data = {**load_fixture(), "lower_bound": 12, "upper_bound": 20}   # target 10, baseline 25
        model = model_from_payload(data)
        self.assertIsNone(model.lower_bound)
        self.assertIsNone(model.upper_bound)


class TestBehaviourSharesPrompt(unittest.TestCase):
    def test_payoffs_are_not_sent(self):
        from api.llm import infer_behavior_shares as mod
        actors = run_from_fixture(load_fixture())["payoffs_table"].actors
        with mock.patch.object(mod, "structured_call", side_effect=RuntimeError("no call")) as call, \
                mock.patch("sys.stdout", io.StringIO()), mock.patch("sys.stderr", io.StringIO()):
            mod.infer_behavior_shares("problem", actors)
        prompt = call.call_args[0][0]
        self.assertNotIn("payoff_gbp_m", prompt)
        self.assertNotIn("payoff_epoch_0", prompt)


class TestSavedRealRun(unittest.TestCase):
    """The saved overcrowding run gives the results recorded for it (a change detector)."""

    def test_matches_recorded_results(self):
        with open(OVERCROWDING_BASELINE) as f:
            expected = json.load(f)
        expected.pop("_note", None)
        got = key_numbers(analyse_quietly(model_from_payload(load_fixture())))
        for key, want in expected.items():
            have = got[key]
            if isinstance(want, float):
                self.assertAlmostEqual(have, want, delta=1e-6 * max(1.0, abs(want)), msg=key)
            elif isinstance(want, dict):
                self.assertEqual(set(have), set(want), key)
                for sid in want:
                    self.assertAlmostEqual(have[sid], want[sid], delta=1e-6 * max(1.0, abs(want[sid])),
                                           msg=f"{key} {sid}")
            else:
                self.assertEqual(have, want, key)


def update_baseline():
    with open(OVERCROWDING_BASELINE) as f:
        note = json.load(f).get("_note")
    numbers = key_numbers(analyse_quietly(model_from_payload(load_fixture())))
    with open(OVERCROWDING_BASELINE, "w") as f:
        json.dump({"_note": note, **numbers}, f, indent=2)
        f.write("\n")
    print(json.dumps(numbers, indent=2))


if __name__ == "__main__":
    if "--update-baseline" in sys.argv:
        update_baseline()
    else:
        unittest.main()
