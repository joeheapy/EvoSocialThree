"""
runs.py
Save a run (everything the six steps produced) to JSON and load it back, and
build the simulation payload from a run. The app keeps its run in memory only,
so a saved file is the way to keep a run across restarts, compare runs, or use
a real run in tests.
"""

from __future__ import annotations

import os
from typing import Optional

from api.llm.infer_actors import ActorsTable
from api.llm.infer_outcome_target import OutcomeTargets
from api.llm.infer_payoffs import ActorEntry as PayoffActor
from api.llm.analyze_payoffs import PayoffAnalysisResponse

RUN_FORMAT = 1
SIMULATION_METHOD = "take-up"   # the `method` simulation.analyse reports

# Keys of the app's `results` dict that a run file stores as they are
_PLAIN_KEYS = (
    'problem', 'problem_submitted', 'actors_table_error', 'outcome_targets_error',
    'system_objective_selected', 'selected_objective_index', 'payoffs_table_error',
    'payoffs_analysis_error', 'simulation_results', 'simulation_error',
)


class PayoffsContainer:
    """Payoff results for the templates: actors plus problem-level values."""
    def __init__(self, actors, value_per_unit_gbp_m=None, value_rationale="", objective=None,
                 value_per_unit_low=None, value_per_unit_high=None):
        self.actors = actors
        self.value_per_unit_gbp_m = value_per_unit_gbp_m
        self.value_per_unit_low = value_per_unit_low
        self.value_per_unit_high = value_per_unit_high
        self.interactions = []   # filled by the interactions step
        self.value_rationale = value_rationale
        self.objective = objective or {}

    def to_dict(self) -> dict:
        return {
            'actors': [a.model_dump() for a in self.actors],
            'value_per_unit_gbp_m': self.value_per_unit_gbp_m,
            'value_per_unit_low': self.value_per_unit_low,
            'value_per_unit_high': self.value_per_unit_high,
            'value_rationale': self.value_rationale,
            'objective': self.objective,
            'interactions': self.interactions,
        }

    @classmethod
    def from_dict(cls, d: dict) -> 'PayoffsContainer':
        table = cls([PayoffActor.model_validate(a) for a in d.get('actors', [])],
                    d.get('value_per_unit_gbp_m'), d.get('value_rationale', ''), d.get('objective'),
                    d.get('value_per_unit_low'), d.get('value_per_unit_high'))
        table.interactions = list(d.get('interactions') or [])
        return table


def selected_objective(results: dict) -> Optional[dict]:
    """The selected outcome target as a dict, or None if none is selected."""
    idx = results.get('selected_objective_index')
    targets = results.get('outcome_targets')
    if idx is None or not targets:
        return None
    try:
        t = targets.targets[idx]
    except (IndexError, AttributeError):
        return None
    return {
        'metric_name': t.metric_name,
        'unit': t.from_unit,
        'baseline': float(t.from_value),
        'target': float(t.to_value),
        'timeframe_years': t.timeframe_years,
        'metric_type': getattr(t, 'metric_type', None),
        'lower_bound': getattr(t, 'lower_bound', None),
        'upper_bound': getattr(t, 'upper_bound', None),
    }


def simulation_payload(results: dict, include_interactions: bool = True) -> Optional[dict]:
    """The JSON /simulate takes, built from a run; None if the run has no pay-offs or target."""
    table = results.get('payoffs_table')
    if not table or not table.actors:
        return None
    objective = selected_objective(results) or table.objective
    if not objective:
        return None
    return {
        "success": True,
        "baseline": objective['baseline'],
        "target": objective['target'],
        "unit": objective.get('unit', ''),
        "metric_name": objective.get('metric_name', ''),
        "timeframe_years": objective.get('timeframe_years'),
        "metric_type": objective.get('metric_type'),
        "lower_bound": objective.get('lower_bound'),
        "upper_bound": objective.get('upper_bound'),
        "value_per_unit_gbp_m": table.value_per_unit_gbp_m,
        "value_per_unit_low": getattr(table, 'value_per_unit_low', None),
        "value_per_unit_high": getattr(table, 'value_per_unit_high', None),
        "interactions": getattr(table, 'interactions', []),
        "include_interactions": include_interactions,
        "actors": [
            {"sector": a.sector, "weight": a.weight,
             "strategies": [s.model_dump() for s in a.strategies]}
            for a in table.actors
        ],
    }


def dump_run(results: dict) -> dict:
    """The run as plain JSON-ready data."""
    def dumped(key):
        obj = results.get(key)
        return obj.model_dump() if obj is not None else None

    table = results.get('payoffs_table')
    return {
        'format': RUN_FORMAT,
        **{k: results.get(k) for k in _PLAIN_KEYS},
        'actors_table': dumped('actors_table'),
        'outcome_targets': dumped('outcome_targets'),
        'payoffs_table': table.to_dict() if table is not None else None,
        'payoffs_analysis': dumped('payoffs_analysis'),
    }


def load_run(data: dict, plot_dir: Optional[str] = None) -> dict:
    """
    Rebuild the app's results from dump_run's output. Raises ValueError if the
    data is not a run file. Simulation results are dropped, so the page asks
    for a fresh run (the simulation is repeatable), if they were made by an
    earlier model, or if `plot_dir` is given and a chart they refer to is no
    longer there.
    """
    if not isinstance(data, dict) or data.get('format') != RUN_FORMAT:
        raise ValueError("This is not a run file saved by this app")
    try:
        out = {k: data.get(k) for k in _PLAIN_KEYS}
        out['problem'] = out['problem'] or ''
        for k in ('problem_submitted', 'actors_table_error', 'outcome_targets_error',
                  'system_objective_selected', 'payoffs_table_error',
                  'payoffs_analysis_error', 'simulation_error'):
            out[k] = bool(out[k])
        out['actors_table'] = (ActorsTable.model_validate(data['actors_table'])
                               if data.get('actors_table') else None)
        out['outcome_targets'] = (OutcomeTargets.model_validate(data['outcome_targets'])
                                  if data.get('outcome_targets') else None)
        out['payoffs_table'] = (PayoffsContainer.from_dict(data['payoffs_table'])
                                if data.get('payoffs_table') else None)
        out['payoffs_analysis'] = (PayoffAnalysisResponse.model_validate(data['payoffs_analysis'])
                                   if data.get('payoffs_analysis') else None)
    except Exception as e:   # pydantic ValidationError, wrong types
        raise ValueError(f"The run file could not be read: {e}") from e

    sim = out.get('simulation_results')
    if sim and sim.get('method') != SIMULATION_METHOD:
        # Saved under an earlier model, whose results the page can no longer show
        out['simulation_results'] = None
        sim = None
    if sim and plot_dir is not None:
        files = (sim.get('plot_files') or {}).values()
        if any(f and not os.path.exists(os.path.join(plot_dir, f)) for f in files):
            out['simulation_results'] = None
    return out
