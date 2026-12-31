"""
simulation.py
The actor/strategy system: building the model from the app's data, the
simulation, the incentive search and the charts.

Metric:   P_t = baseline + Σ_g Σ_k delta[g,k] × (take_up[g,k,t] − take_up[g,k,0])
          so the metric starts at the baseline and moves only when behaviour shifts.

Take-up (maths/choice.py): each sector is many organisations, and the share
          choosing each strategy follows a logit model of pay-offs plus
          incentives. It is calibrated so that today's take-up is where the
          system rests with no incentives.

Dynamics (maths/dynamics.py): each round a quarter of every sector reconsiders.

Incentives (maths/optimiser.py): the cheapest package, paid in proportion to
          take-up, whose settled metric reaches the target; then checked under
          uncertainty (maths/uncertainty.py).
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

from maths.choice import Calibration, calibrate
from maths.dynamics import end_states, simulate
from maths.optimiser import cost_curve, optimise
from maths.uncertainty import UncertainInputs, check_uncertainty
from runs import SIMULATION_METHOD

TARGET_TOLERANCE = 0.01   # target counts as reached within 1% of the gap
DEFAULT_MAX_EPOCHS = 100  # rounds simulated for the charts (the system settles well before)
SEVERAL_END_STATES = 0.01  # resting points further apart than 1% of the gap count as different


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


def run_simulation(model: SystemModel, cal: Calibration, incentives: Optional[np.ndarray] = None,
                   max_epochs: int = DEFAULT_MAX_EPOCHS) -> SimulationResult:
    """Run the dynamics (with any interactions) until take-up settles or max_epochs.
    t_hit is the first round from which the target stays reached."""
    _, _, series, history = simulate(
        model.payoff, model.delta, model.share0, model.valid, model.baseline, cal,
        0.0 if incentives is None else incentives, model.A, model.E,
        rounds=max_epochs, record=True)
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
        A=model.A, A_lo=model.A_lo, A_hi=model.A_hi, E=model.E, E_lo=model.E_lo, E_hi=model.E_hi,
    )


def _sid(model, g, k):
    return model.strategy_ids[g][k] if k < len(model.strategy_ids[g]) else "-"


def _encouraged(model: SystemModel, pi: np.ndarray) -> np.ndarray:
    """Each actor's strategy with the largest offer; with none, its most helpful strategy."""
    direction = -1 if model.target < model.baseline else 1
    helpful = np.where(model.valid, direction * model.delta, -np.inf).argmax(axis=1)
    return np.where(pi.max(axis=1) > 0, pi.argmax(axis=1), helpful)


def _rows(model: SystemModel, focus, pi, share):
    """One row per actor: the strategy it is paid to adopt, its offer and take-up, and any other offers."""
    rows = []
    for g, k in enumerate(focus):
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
            "take_up_today": float(model.share0[g, k]),
            "take_up": float(share[g, k]),
            "payment": float(np.sum(pi[g] * share[g])),
            "other_offers": ", ".join(others),
        })
    return rows


def _calibration_rows(model: SystemModel, cal: Calibration):
    return [{"actor": model.actor_names[g], "tau": float(cal.tau[g]), "fit": float(cal.fit[g]),
             "fallback": bool(cal.fallback[g])} for g in range(len(model.actor_names))]


def _uncertainty_summary(model, mc, pi, focus, central_cost):
    robust = mc["robust"]
    robust_rows = None
    if robust:
        rpi = robust["incentive"]
        robust_rows = [{**row, "central_incentive": float(pi[g, focus[g]])}
                       for g, row in enumerate(_rows(model, focus, rpi, np.zeros_like(rpi)))]
    return {
        "n_draws": mc["n_draws"],
        "confidence": mc["confidence"],
        "tau_noise": mc["tau_noise"],
        "no_incentive": mc["no_incentive"],
        "recommended": mc["recommended"],
        "take_up_rows": [
            {"actor": model.actor_names[g], "strategy_id": _sid(model, g, t["strategy"]),
             "incentive": float(pi[g, t["strategy"]]), "today": float(model.share0[g, t["strategy"]]),
             "p10": t["p10"], "p50": t["p50"], "p90": t["p90"]}
            for g, t in enumerate(mc["take_up"])
        ],
        "robust": None if robust is None else {
            "total_cost": robust["total_cost"],
            "success_rate": robust["success_rate"],
            "extra_cost": robust["total_cost"] - mc["recommended"]["expected_cost"],
            "rows": robust_rows,
        },
    }


def _several_end_states(model, cal, pi) -> bool:
    if model.A is None:
        return False
    values = end_states(model.payoff, model.delta, model.share0, model.valid, model.baseline, cal,
                        pi, model.A, model.E)
    return (max(values) - min(values)) > SEVERAL_END_STATES * abs(model.target - model.baseline)


def analyse(model: SystemModel, max_epochs: int = DEFAULT_MAX_EPOCHS) -> dict:
    """
    Calibrate take-up to today, simulate with no incentives, find the cheapest
    incentive package that reaches the target, simulate again with it, check
    it under uncertainty, and plot.
    """
    G, K = model.payoff.shape
    cal = calibrate(model.payoff, model.share0, model.valid, model.A)
    args = (model.payoff, model.delta, model.share0, model.valid, model.baseline, model.target, cal,
            model.A, model.E)
    pkg = optimise(*args)
    pi = pkg.incentive

    free_run = run_simulation(model, cal, None, max_epochs)
    nudged_run = run_simulation(model, cal, pi, max_epochs)
    focus = _encouraged(model, pi)
    curve = cost_curve(*args, known=pkg)
    plots = generate_plots(model, free_run, nudged_run, curve)

    uncertainty = None
    inputs = _uncertain_inputs(model)
    if inputs is not None:
        mc = check_uncertainty(inputs, pi, cal, model.payoff)
        plots["uncertainty"] = plot_uncertainty(model, mc)
        uncertainty = _uncertainty_summary(model, mc, pi, focus, pkg.spend)

    free_share = free_run.share[:, :, -1]
    nudged_share = nudged_run.share[:, :, -1]
    return {
        "success": True,
        "method": SIMULATION_METHOD,
        "params": {
            "baseline": model.baseline, "target": model.target, "unit": model.unit,
            "metric_name": model.metric_name, "value_per_unit_gbp_m": model.value_per_unit_gbp_m,
            "max_epochs": max_epochs, "timeframe_years": model.timeframe_years,
            "metric_type": model.metric_type,
            "lower_bound": model.lower_bound, "upper_bound": model.upper_bound,
        },
        "interactions": model.interactions or [],
        "calibration": _calibration_rows(model, cal),
        "feasible": bool(pkg.found),
        "no_incentive": {
            "equilibrium_value": free_run.P_series[-1],
            "reaches_target": free_run.t_hit is not None,
            "t_hit": free_run.t_hit,
            "final_value": free_run.P_series[-1],
            "several_end_states": _several_end_states(model, cal, np.zeros((G, K))),
            "rows": _rows(model, focus, np.zeros((G, K)), free_share),
        },
        "with_incentives": {
            "total_cost": float(pkg.spend),
            "equilibrium_value": nudged_run.P_series[-1],
            "reaches_target": nudged_run.t_hit is not None,
            "t_hit": nudged_run.t_hit,
            "final_value": nudged_run.P_series[-1],
            "several_end_states": _several_end_states(model, cal, pi),
            "rows": _rows(model, focus, pi, nudged_share),
        },
        "cost_curve": curve,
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


def generate_plots(model: SystemModel, free_run: SimulationResult, nudged_run: SimulationResult,
                   curve: List[dict]) -> dict:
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

    # 2. Take-up per actor under the incentive package
    G = len(model.actor_names)
    fig, axes = plt.subplots(G, 1, figsize=(10, 1.8 * G), sharex=True, squeeze=False)
    epochs = range(nudged_run.share.shape[2])
    for g in range(G):
        ax = axes[g, 0]
        n = len(model.strategy_ids[g])
        ax.stackplot(epochs, *nudged_run.share[g, :n, :], alpha=0.8, labels=model.strategy_ids[g])
        ax.set_ylim(0, 1)
        ax.set_ylabel('Take-up')
        ax.set_title(model.actor_names[g], fontsize=10, loc='left')
        ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=8)
    axes[-1, 0].set_xlabel('Round of adjustment')
    fig.tight_layout()
    save(fig, 'shares')

    # 3. Cost of progress: cheapest spend found for each level the metric settles at
    if len(curve) >= 2:
        fig, ax = plt.subplots(figsize=(10, 5))
        costs = [0.0] + [p["spend"] for p in curve]
        values = [model.baseline] + [p["value"] for p in curve]
        ax.plot(costs, values, color='#007cba', linewidth=2, marker='o', markersize=4)
        rec = next((p for p in curve if p["goal"] == 1.0), None)
        if rec:
            ax.scatter([rec["spend"]], [rec["value"]], color='#c0392b', s=70, zorder=4,
                       label='Recommended package')
        ax.axhline(model.target, color='#c0392b', linestyle='--', label='Target')
        ax.set_xlabel('Expected incentive spend (£m)')
        ax.set_ylabel(f'Metric where the system settles{unit}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        save(fig, 'frontier')

    return files


def plot_uncertainty(model: SystemModel, mc: dict) -> str:
    """Where the system settles across draws."""
    plot_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "plots")
    os.makedirs(plot_dir, exist_ok=True)
    unit = f" ({model.unit})" if model.unit else ""
    fig, ax = plt.subplots(figsize=(10, 4.8))

    series = [("Recommended package", mc["central_values"], '#007cba')]
    if mc["robust_values"] is not None:
        series.append((f"Robust package ({mc['confidence']:.0%})", mc["robust_values"], '#2e8b57'))
    all_vals = np.concatenate([v for _, v, _ in series] + [[model.target, model.baseline]])
    bins = np.linspace(all_vals.min(), all_vals.max(), 50)
    for label, vals, colour in series:
        ax.hist(vals, bins=bins, alpha=0.55, color=colour, label=label)
    ax.axvline(model.target, color='#c0392b', linestyle='--', label='Target')
    ax.axvline(model.baseline, color='#555555', linestyle=':', label='Baseline (no incentives)')
    ax.set_xlabel(f'Where the system settles{unit}')
    ax.set_ylabel('Number of draws')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _fit_axis_labels(fig)

    filename = f"{uuid.uuid4().hex}_uncertainty.png"
    fig.savefig(os.path.join(plot_dir, filename), dpi=150, bbox_inches='tight')
    plt.close(fig)
    return filename
