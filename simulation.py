"""
simulation.py
Evolutionary dynamics of the actor/strategy system and the incentive search.

Metric:   P_t = baseline + Σ_g Σ_k delta[g,k] × (share[g,k,t] − share[g,k,0])
          so the metric starts at the baseline and moves only when behaviour shifts.

Dynamics: exponential replicator update, per actor g,
          share[g,k] ← share[g,k] × exp(η × (payoff[g,k] − avg_payoff[g]) / spread[g])
          then renormalise. Pay-offs are in £m and may be negative; dividing by
          the actor's pay-off spread makes the speed independent of units.
          With fixed pay-offs each actor converges on its best strategy.

Incentives (maths/incentives.py) are added to pay-offs and the same dynamics are
re-run to confirm that the system reaches the target.
"""

import os
import re
import textwrap
import uuid
from dataclasses import dataclass
from typing import List, Optional

import matplotlib
matplotlib.use('Agg')  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np

from maths.incentives import find_incentives
from maths.uncertainty import UncertainInputs, check_uncertainty, check_uncertainty_dynamic
from maths.dynamics import simulate
from maths.dynamic_optimiser import optimise

TARGET_TOLERANCE = 0.01   # target counts as reached within 1% of the gap
DEFAULT_MAX_EPOCHS = 300


@dataclass
class SystemModel:
    actor_names: List[str]
    strategy_ids: List[List[str]]
    descriptions: List[List[str]]
    delta: np.ndarray        # G×K, metric units
    cost: np.ndarray         # G×K, £m
    payoff: np.ndarray       # G×K, £m
    share0: np.ndarray       # G×K
    valid: np.ndarray        # G×K bool, False for padding
    baseline: float
    target: float
    unit: str = ""
    metric_name: str = ""
    value_per_unit_gbp_m: float = 0.0
    # Uncertainty inputs (ranges default to the central values)
    delta_lo: Optional[np.ndarray] = None
    delta_hi: Optional[np.ndarray] = None
    cost_lo: Optional[np.ndarray] = None
    cost_hi: Optional[np.ndarray] = None
    weight: Optional[np.ndarray] = None   # G, None if not supplied
    value_lo: Optional[float] = None
    value_hi: Optional[float] = None
    # Interactions between actors (see maths/dynamics.py); None when there are none
    A: Optional[np.ndarray] = None
    A_lo: Optional[np.ndarray] = None
    A_hi: Optional[np.ndarray] = None
    E: Optional[np.ndarray] = None
    E_lo: Optional[np.ndarray] = None
    E_hi: Optional[np.ndarray] = None
    interactions: Optional[List[dict]] = None   # the validated list, for display
    # From the outcome target. Carried through for later use (years on the time
    # axis, a bounded metric); the analysis does not use them yet.
    timeframe_years: Optional[int] = None
    metric_type: Optional[str] = None
    lower_bound: Optional[float] = None
    upper_bound: Optional[float] = None

    @property
    def interacting(self) -> bool:
        return (self.A is not None and np.any(self.A)) or (self.E is not None and np.any(self.E))


@dataclass
class SimulationResult:
    P_series: List[float]
    share: np.ndarray        # G×K×T
    t_hit: Optional[int]


def model_from_payload(data: dict) -> SystemModel:
    """
    Build the model from the JSON produced by /get_simulation_data:
    {baseline, target, unit, metric_name, value_per_unit_gbp_m,
     value_per_unit_low, value_per_unit_high,
     timeframe_years, metric_type, lower_bound, upper_bound (optional),
     actors: [{sector, weight, strategies: [{id, description, delta, delta_low, delta_high,
               private_cost, cost_low, cost_high, payoff_epoch_0, behavior_share_epoch_0}]}]}
    Actors with fewer strategies are padded; padding is masked out by `valid`.
    """
    actors = [a for a in data.get("actors", []) if a.get("strategies")]
    if not actors:
        raise ValueError("No actor strategy data provided")
    G = len(actors)
    K = max(len(a["strategies"]) for a in actors)

    delta = np.zeros((G, K))
    cost = np.zeros((G, K))
    payoff = np.full((G, K), np.nan)
    share0 = np.zeros((G, K))
    valid = np.zeros((G, K), dtype=bool)
    delta_lo, delta_hi, cost_lo, cost_hi = (np.zeros((G, K)) for _ in range(4))
    weights = [a.get("weight") for a in actors]
    ids, descs = [], []

    def num(x, default):
        return default if x is None else float(x)

    for g, a in enumerate(actors):
        strats = a["strategies"]
        ids.append([s.get("id", f"S{k+1}") for k, s in enumerate(strats)])
        descs.append([s.get("description", "") for s in strats])
        for k, s in enumerate(strats):
            delta[g, k] = float(s.get("delta") or 0.0)
            cost[g, k] = float(s.get("private_cost") or 0.0)
            payoff[g, k] = float(s.get("payoff_epoch_0") or 0.0)
            lo, hi = num(s.get("delta_low"), delta[g, k]), num(s.get("delta_high"), delta[g, k])
            delta_lo[g, k], delta_hi[g, k] = min(lo, hi, delta[g, k]), max(lo, hi, delta[g, k])
            lo, hi = num(s.get("cost_low"), cost[g, k]), num(s.get("cost_high"), cost[g, k])
            cost_lo[g, k], cost_hi[g, k] = min(lo, hi, cost[g, k]), max(lo, hi, cost[g, k])
            sh = s.get("behavior_share_epoch_0")
            share0[g, k] = float(sh) if sh is not None else np.nan
        n = len(strats)
        valid[g, :n] = True
        # Missing shares: spread the remainder evenly
        known = share0[g, :n]
        if np.isnan(known).all():
            share0[g, :n] = 1.0 / n
        elif np.isnan(known).any():
            share0[g, :n] = np.where(np.isnan(known), np.nanmin(known), known)
        # Padding placeholders
        if n < K:
            payoff[g, n:] = np.nanmin(payoff[g, :n])
            share0[g, n:] = 0.0
        share0[g] = np.maximum(share0[g], 0.0)
        share0[g] /= share0[g].sum()

    baseline = float(data["baseline"])
    target = float(data["target"])
    if baseline == target:
        raise ValueError("Baseline and target cannot be equal")

    lower, upper = _bounds(data.get("lower_bound"), data.get("upper_bound"), baseline, target)
    years = data.get("timeframe_years")
    years = int(years) if years is not None and float(years) > 0 else None

    inter = {}
    if data.get("include_interactions", True):
        index = {sid: (g, k) for g in range(G) for k, sid in enumerate(ids[g])}
        inter = parse_interactions(data.get("interactions") or [], index, (G, K))

    return SystemModel(
        actor_names=[a.get("sector", f"Actor {g+1}") for g, a in enumerate(actors)],
        strategy_ids=ids, descriptions=descs,
        delta=delta, cost=cost, payoff=payoff, share0=share0, valid=valid,
        baseline=baseline, target=target,
        unit=data.get("unit", ""), metric_name=data.get("metric_name", ""),
        value_per_unit_gbp_m=float(data.get("value_per_unit_gbp_m") or 0.0),
        delta_lo=delta_lo, delta_hi=delta_hi, cost_lo=cost_lo, cost_hi=cost_hi,
        weight=None if any(w is None for w in weights) else np.array(weights, dtype=float),
        value_lo=data.get("value_per_unit_low"), value_hi=data.get("value_per_unit_high"),
        timeframe_years=years, metric_type=data.get("metric_type"),
        lower_bound=lower, upper_bound=upper,
        **inter,
    )


def _bounds(lower, upper, baseline: float, target: float):
    """The metric's natural limits, keeping only a limit that baseline and target respect."""
    lower = None if lower is None else float(lower)
    upper = None if upper is None else float(upper)
    if lower is not None and lower > min(baseline, target):
        lower = None
    if upper is not None and upper < max(baseline, target):
        upper = None
    return lower, upper


def parse_interactions(items: List[dict], index: dict, shape) -> dict:
    """
    Turn interaction records {source, target, kind, value, low, high, rationale}
    into A/E arrays. `source`/`target` are strategy ids. kind "payoff": the
    target strategy's pay-off changes by value (£m) when the source actor fully
    adopts the source strategy. kind "effect": the metric changes by an extra
    value (metric units) when both strategies are fully adopted together.
    Records naming unknown strategies, or two strategies of one actor, are skipped.
    """
    G, K = shape
    arrays = {name: np.zeros((G, K, G, K)) for name in ("A", "A_lo", "A_hi", "E", "E_lo", "E_hi")}
    kept, seen = [], set()
    for it in items:
        src, tgt, kind = index.get(it.get("source")), index.get(it.get("target")), it.get("kind")
        if src is None or tgt is None or src[0] == tgt[0] or kind not in ("payoff", "effect"):
            continue
        key = (kind, src, tgt) if kind == "payoff" else (kind,) + tuple(sorted([src, tgt]))
        if key in seen:
            continue
        seen.add(key)
        v = float(it.get("value") or 0.0)
        lo = float(it["low"]) if it.get("low") is not None else v
        hi = float(it["high"]) if it.get("high") is not None else v
        lo, hi = min(lo, hi, v), max(lo, hi, v)
        p = "A" if kind == "payoff" else "E"
        # A[g,k,h,j]: target (g,k) is affected by source (h,j)
        cell = (tgt[0], tgt[1], src[0], src[1])
        arrays[p][cell], arrays[p + "_lo"][cell], arrays[p + "_hi"][cell] = v, lo, hi
        kept.append({**it, "value": v, "low": lo, "high": hi})
    if not kept:
        return {}
    out = {k: (v if np.any(arrays[k[0]]) else None) for k, v in arrays.items()}
    out["interactions"] = kept
    return out


def run_simulation(model: SystemModel, incentives: Optional[np.ndarray] = None,
                   max_epochs: int = DEFAULT_MAX_EPOCHS) -> SimulationResult:
    """Run the dynamics (with any interactions) until shares settle or max_epochs.
    t_hit is the first round from which the target stays reached."""
    _, _, series, history = simulate(
        model.payoff, model.delta, model.share0, model.valid, model.baseline,
        0.0 if incentives is None else incentives, model.A, model.E,
        epochs=max_epochs, record=True)
    P_series = [float(p) for p in series]
    gap = abs(model.target - model.baseline)
    direction = -1 if model.target < model.baseline else 1
    reached = [direction * (p - model.target) >= -TARGET_TOLERANCE * gap for p in P_series]
    t_hit = None
    for t in range(len(reached) - 1, -1, -1):
        if not reached[t]:
            break
        t_hit = t
    return SimulationResult(P_series=P_series, share=np.stack(history, axis=2), t_hit=t_hit)


def _package_rows(model: SystemModel, pkg) -> List[dict]:
    rows = []
    for g, k in enumerate(pkg.choice):
        n = len(model.strategy_ids[g])
        rows.append({
            "actor": model.actor_names[g],
            "strategy_id": model.strategy_ids[g][k] if k < n else "-",
            "description": model.descriptions[g][k] if k < n else "",
            "payoff": float(model.payoff[g, k]),
            "incentive": float(pkg.incentives[g]),
            "delta": float(model.delta[g, k]),
        })
    return rows


def _uncertain_inputs(model: SystemModel) -> Optional[UncertainInputs]:
    if model.weight is None or not model.value_per_unit_gbp_m:
        return None
    return UncertainInputs(
        delta=model.delta, delta_lo=model.delta_lo, delta_hi=model.delta_hi,
        cost=model.cost, cost_lo=model.cost_lo, cost_hi=model.cost_hi,
        weight=model.weight, value=model.value_per_unit_gbp_m,
        value_lo=model.value_lo, value_hi=model.value_hi,
        share0=model.share0, valid=model.valid,
        baseline=model.baseline, target=model.target,
    )


def _sid(model, g, k):
    return model.strategy_ids[g][k] if k < len(model.strategy_ids[g]) else "-"


def _uncertainty_summary(model, mc, central_choice, central_pi, central_cost, robust_rows):
    return {
        "n_draws": mc["n_draws"],
        "confidence": mc["confidence"],
        "no_incentive": mc["no_incentive"],
        "recommended": {k: v for k, v in mc["recommended"].items() if k != "switch_rate"},
        "switch_rows": [
            {"actor": model.actor_names[g], "strategy_id": _sid(model, g, k),
             "incentive": float(central_pi[g, k]), "switch_rate": float(mc["recommended"]["switch_rate"][g])}
            for g, k in enumerate(central_choice)
        ],
        "cheapest_cost": mc["cheapest_cost"],
        "robust": None if mc["robust"] is None else {
            "total_cost": mc["robust"]["total_cost"],
            "success_rate": mc["robust"]["success_rate"],
            "extra_cost": mc["robust"]["total_cost"] - central_cost,
            "rows": robust_rows,
        },
    }


def _rows(model, choice, pi):
    """One row per actor: the strategy it settles on, its incentive, and any other offers."""
    rows = []
    for g, k in enumerate(choice):
        total = pi.sum()
        others = [f"{_sid(model, g, j)}: £{pi[g, j]:,.1f}m" for j in range(pi.shape[1])
                  if j != k and model.valid[g, j] and pi[g, j] > max(0.01 * total, 1e-9)]
        rows.append({
            "actor": model.actor_names[g],
            "strategy_id": _sid(model, g, k),
            "description": model.descriptions[g][k] if k < len(model.descriptions[g]) else "",
            "payoff": float(model.payoff[g, k]),
            "incentive": float(pi[g, k]),
            "delta": float(model.delta[g, k]),
            "other_offers": ", ".join(others),
        })
    return rows


def analyse(model: SystemModel, max_epochs: int = DEFAULT_MAX_EPOCHS) -> dict:
    """
    Simulate with no incentives, find the cheapest incentive package that
    reaches the target, simulate again with it, check it under uncertainty,
    and plot. Uses the exact search when actors are independent and the
    gradient optimiser when they interact.
    """
    G, K = model.payoff.shape
    inc = find_incentives(model.payoff, model.delta, model.share0, model.baseline, model.target,
                          valid=model.valid)
    exact_pi = np.zeros((G, K))
    exact_pi[np.arange(G), inc.best.choice] = inc.best.incentives

    if not model.interacting:
        pi, choice = exact_pi, inc.best.choice
        total_cost, feasible = inc.best.total_cost, inc.feasible
    else:
        # Warm starts: the exact answer ignoring interactions, and the exact answer
        # with pay-offs adjusted for what the other actors would then be doing.
        onehot = np.zeros((G, K))
        onehot[np.arange(G), inc.best.choice] = 1.0
        base_adj = model.payoff + (np.einsum('gkhj,hj->gk', model.A, onehot) if model.A is not None else 0.0)
        inc_adj = find_incentives(base_adj, model.delta, model.share0, model.baseline, model.target,
                                  n_alternatives=0, valid=model.valid)
        adj_pi = np.zeros((G, K))
        adj_pi[np.arange(G), inc_adj.best.choice] = inc_adj.best.incentives
        pkg = optimise(model.payoff, model.delta, model.share0, model.valid, model.baseline, model.target,
                       model.A, model.E, warm_starts=[exact_pi, adj_pi])
        pi, total_cost, feasible = pkg.incentive, pkg.spend, pkg.found

    free_run = run_simulation(model, None, max_epochs)
    nudged_run = run_simulation(model, pi, max_epochs)
    free_choice = free_run.share[:, :, -1].argmax(axis=1)
    if model.interacting:
        choice = nudged_run.share[:, :, -1].argmax(axis=1)
    plots = generate_plots(model, free_run, nudged_run, None if model.interacting else inc)

    uncertainty = None
    inputs = _uncertain_inputs(model)
    if inputs is not None:
        if model.interacting:
            # The robust package ignoring interactions is a cheap, strong warm start
            no_int = check_uncertainty(inputs, inc.best.choice, inc.best.incentives, inc.margins)
            warm = []
            if no_int["robust"]:
                w = np.zeros((G, K))
                w[np.arange(G), no_int["robust"]["choice"]] = no_int["robust"]["incentives"]
                warm.append(w)
            mc = check_uncertainty_dynamic(inputs, model.A, model.A_lo, model.A_hi,
                                           model.E, model.E_lo, model.E_hi, pi, list(choice),
                                           extra_warm_starts=warm)
            robust_rows = None
            if mc["robust"]:
                rpi = mc["robust"]["incentive"]
                robust_rows = [
                    {**row, "central_strategy_id": _sid(model, g, choice[g]),
                     "central_incentive": float(pi[g, choice[g]])}
                    for g, row in enumerate(_rows(model, mc["robust"]["choice"], rpi))
                ]
        else:
            mc = check_uncertainty(inputs, inc.best.choice, inc.best.incentives, inc.margins)
            robust_rows = None
            if mc["robust"]:
                rpi = np.zeros((G, K))
                rpi[np.arange(G), mc["robust"]["choice"]] = mc["robust"]["incentives"]
                robust_rows = [
                    {**row, "central_strategy_id": _sid(model, g, inc.best.choice[g]),
                     "central_incentive": float(inc.best.incentives[g])}
                    for g, row in enumerate(_rows(model, mc["robust"]["choice"], rpi))
                ]
        plots["uncertainty"] = plot_uncertainty(model, mc, total_cost)
        uncertainty = _uncertainty_summary(model, mc, choice, pi, total_cost, robust_rows)

    def summary(p):
        return {"total_cost": p.total_cost, "equilibrium_value": p.equilibrium_value,
                "strategies": [_sid(model, g, k) for g, k in enumerate(p.choice)]}

    return {
        "success": True,
        "method": "gradient" if model.interacting else "exact",
        "params": {
            "baseline": model.baseline, "target": model.target, "unit": model.unit,
            "metric_name": model.metric_name, "value_per_unit_gbp_m": model.value_per_unit_gbp_m,
            "max_epochs": max_epochs, "timeframe_years": model.timeframe_years,
            "metric_type": model.metric_type,
            "lower_bound": model.lower_bound, "upper_bound": model.upper_bound,
        },
        "interactions": model.interactions or [],
        "feasible": feasible,
        "no_incentive": {
            "equilibrium_value": free_run.P_series[-1],
            "reaches_target": free_run.t_hit is not None,
            "t_hit": free_run.t_hit,
            "final_value": free_run.P_series[-1],
            "rows": _rows(model, free_choice, np.zeros((G, K))),
        },
        "with_incentives": {
            "total_cost": float(total_cost),
            "equilibrium_value": nudged_run.P_series[-1],
            "reaches_target": nudged_run.t_hit is not None,
            "t_hit": nudged_run.t_hit,
            "final_value": nudged_run.P_series[-1],
            "rows": _rows(model, choice, pi),
        },
        "alternatives": [] if model.interacting else [summary(p) for p in inc.alternatives],
        "uncertainty": uncertainty,
        "plot_files": plots,
    }


# Charts this module writes: "<32 hex chars>_<name>.png"
_PLOT_FILE = re.compile(r"^[0-9a-f]{32}_[a-z]+\.png$")


def _clear_old_plots(plot_dir: str) -> None:
    """Delete the previous run's charts so the folder only holds the latest run.
    Only files matching this module's naming pattern are removed."""
    for name in os.listdir(plot_dir):
        if _PLOT_FILE.match(name):
            try:
                os.remove(os.path.join(plot_dir, name))
            except OSError:
                pass  # already gone, or locked; not worth failing the run


def _fit_axis_labels(fig, max_lines: int = 3, min_size: float = 7.0) -> None:
    """Make every axis label fit along its axis, so none is cut off.

    A label longer than its axis (a long metric name and unit on the y axis,
    say) is wrapped onto up to max_lines lines; if that isn't enough the font
    is made smaller, down to min_size, and then more lines are allowed."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        box = ax.get_window_extent(renderer)
        for label, room in ((ax.xaxis.label, box.width), (ax.yaxis.label, box.height)):
            text = " ".join(label.get_text().split())
            if not text:
                continue
            vertical = label.get_rotation() % 180 == 90

            def length():
                ext = label.get_window_extent(renderer)
                return ext.height if vertical else ext.width

            label.set_text(text)
            size, cap = label.get_fontsize(), max_lines
            while length() > room:
                # Widest wrap that fits, within the line cap; words are never split
                for width in range(len(text), 0, -1):
                    wrapped = textwrap.fill(text, width, break_long_words=False)
                    if wrapped.count("\n") >= cap:
                        break
                    label.set_text(wrapped)
                    if length() <= room:
                        break
                if length() <= room:
                    break
                if size > min_size:
                    size = max(min_size, size - 1)
                    label.set_fontsize(size)
                elif cap < len(text):
                    cap = len(text)  # smallest font: allow as many lines as it takes
                else:
                    break  # a single word longer than the axis; nothing more to do
                label.set_text(text)


def generate_plots(model: SystemModel, free_run: SimulationResult, nudged_run: SimulationResult, inc) -> dict:
    plot_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "plots")
    os.makedirs(plot_dir, exist_ok=True)
    _clear_old_plots(plot_dir)  # runs first in each simulation; the uncertainty chart is saved after
    unit = f" ({model.unit})" if model.unit else ""
    files = {}

    def save(fig, name):
        _fit_axis_labels(fig)
        filename = f"{uuid.uuid4().hex}_{name}.png"
        fig.savefig(os.path.join(plot_dir, filename), dpi=150, bbox_inches='tight')
        plt.close(fig)
        files[name] = filename

    # 1. Metric over time, with and without incentives
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(free_run.P_series, linewidth=2, color='#888888', label='No incentives')
    ax.plot(nudged_run.P_series, linewidth=2, color='#007cba', label='With incentive package')
    ax.axhline(model.target, color='#c0392b', linestyle='--', label=f'Target: {model.target:,.6g}')
    ax.axhline(model.baseline, color='#555555', linestyle=':', alpha=0.7, label=f'Baseline: {model.baseline:,.6g}')
    ax.set_xlabel('Round of adjustment')
    ax.set_ylabel(f'Metric{unit}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    save(fig, 'metric')

    # 2. Strategy shares per actor under the incentive package
    G = len(model.actor_names)
    fig, axes = plt.subplots(G, 1, figsize=(10, 1.8 * G), sharex=True, squeeze=False)
    epochs = range(nudged_run.share.shape[2])
    for g in range(G):
        ax = axes[g, 0]
        n = len(model.strategy_ids[g])
        ax.stackplot(epochs, *nudged_run.share[g, :n, :], alpha=0.8, labels=model.strategy_ids[g])
        ax.set_ylim(0, 1)
        ax.set_ylabel('Share')
        ax.set_title(model.actor_names[g], fontsize=10, loc='left')
        ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=8)
    axes[-1, 0].set_xlabel('Round of adjustment')
    fig.tight_layout()
    save(fig, 'shares')

    # 3. Cost of progress: cheapest incentive spend for each reachable metric value
    #    (exact method only; not available when actors interact)
    if inc is None:
        return files
    fig, ax = plt.subplots(figsize=(10, 5))
    costs = [p.total_cost for p in inc.frontier]
    values = [p.equilibrium_value for p in inc.frontier]
    ax.step(costs, values, where='post', color='#007cba', linewidth=2)
    ax.scatter(costs, values, color='#007cba', s=18, zorder=3)
    ax.scatter([inc.best.total_cost], [inc.best.equilibrium_value], color='#c0392b', s=70, zorder=4,
               label='Recommended package')
    ax.axhline(model.target, color='#c0392b', linestyle='--', label='Target')
    ax.set_xlabel('Total incentive spend (£m)')
    ax.set_ylabel(f'Metric where the system settles{unit}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    save(fig, 'frontier')

    return files


def plot_uncertainty(model: SystemModel, mc: dict, central_cost: float) -> str:
    """Where the system settles across draws, and the spread of the cheapest cost."""
    plot_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "plots")
    os.makedirs(plot_dir, exist_ok=True)
    unit = f" ({model.unit})" if model.unit else ""
    costs = mc["cheapest_costs"]
    if costs or not model.interacting:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    else:  # the cost spread is not calculated when actors interact
        fig, ax1 = plt.subplots(figsize=(8, 4.8))
        ax2 = None

    series = [("No incentives", mc["free_values"], '#888888'),
              ("Recommended package", mc["central_values"], '#007cba')]
    if mc["robust_values"] is not None:
        series.append((f"Robust package ({mc['confidence']:.0%})", mc["robust_values"], '#2e8b57'))
    all_vals = np.concatenate([v for _, v, _ in series] + [[model.target, model.baseline]])
    bins = np.linspace(all_vals.min(), all_vals.max(), 50)
    for label, vals, colour in series:
        ax1.hist(vals, bins=bins, alpha=0.55, color=colour, label=label)
    ax1.axvline(model.target, color='#c0392b', linestyle='--', label='Target')
    ax1.axvline(model.baseline, color='#555555', linestyle=':', label='Baseline')
    ax1.set_xlabel(f'Where the system settles{unit}')
    ax1.set_ylabel('Number of draws')
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    if ax2 is None:
        pass
    elif costs:
        ax2.hist(costs, bins=30, color='#7f8fa6', alpha=0.8)
        ax2.axvline(central_cost, color='#007cba', linewidth=2, label=f'Recommended: £{central_cost:,.0f}m')
        if mc["robust"]:
            ax2.axvline(mc["robust"]["total_cost"], color='#2e8b57', linewidth=2,
                        label=f'Robust: £{mc["robust"]["total_cost"]:,.0f}m')
        ax2.legend(fontsize=8)
    else:
        msg = ('Not calculated when actors interact' if model.interacting
               else 'Target not reachable in any draw')
        ax2.text(0.5, 0.5, msg, ha='center', va='center', transform=ax2.transAxes)
    if ax2 is not None:
        ax2.set_xlabel('Cheapest package if the true numbers were known (£m)')
        ax2.set_ylabel('Number of draws')
        ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    _fit_axis_labels(fig)

    filename = f"{uuid.uuid4().hex}_uncertainty.png"
    fig.savefig(os.path.join(plot_dir, filename), dpi=150, bbox_inches='tight')
    plt.close(fig)
    return filename
