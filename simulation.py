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
import uuid
from dataclasses import dataclass
from typing import List, Optional

import matplotlib
matplotlib.use('Agg')  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np

from maths.incentives import find_incentives
from maths.uncertainty import UncertainInputs, check_uncertainty

LEARNING_RATE = 2.0
MIN_SHARE = 1e-6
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
    )


def run_simulation(model: SystemModel, incentives: Optional[np.ndarray] = None,
                   max_epochs: int = DEFAULT_MAX_EPOCHS) -> SimulationResult:
    """Replicator dynamics with fixed pay-offs (plus optional incentives, £m)."""
    payoff = model.payoff + (incentives if incentives is not None else 0.0)
    spread = model.payoff.max(axis=1) - model.payoff.min(axis=1)
    spread = np.where(spread > 1e-12, spread, 1.0)[:, None]

    gap = abs(model.target - model.baseline)
    direction = -1 if model.target < model.baseline else 1
    share = model.share0.copy()
    history, P_series, t_hit = [], [], None

    for t in range(max_epochs):
        P_t = model.baseline + float(np.sum(model.delta * (share - model.share0)))
        P_series.append(P_t)
        history.append(share.copy())
        if direction * (P_t - model.target) >= -TARGET_TOLERANCE * gap:
            t_hit = t
            break
        avg = np.sum(share * payoff, axis=1, keepdims=True)
        share = share * np.exp(np.clip(LEARNING_RATE * (payoff - avg) / spread, -50, 50))
        share = np.maximum(share, MIN_SHARE) * model.valid
        share /= share.sum(axis=1, keepdims=True)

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


def analyse(model: SystemModel, max_epochs: int = DEFAULT_MAX_EPOCHS) -> dict:
    """Run the no-incentive simulation, find incentives, re-simulate, and plot."""
    inc = find_incentives(model.payoff, model.delta, model.share0, model.baseline, model.target,
                          valid=model.valid)

    G, K = model.payoff.shape
    pi = np.zeros((G, K))
    for g, k in enumerate(inc.best.choice):
        pi[g, k] = inc.best.incentives[g]

    free_run = run_simulation(model, None, max_epochs)
    nudged_run = run_simulation(model, pi, max_epochs)
    plots = generate_plots(model, free_run, nudged_run, inc)

    uncertainty = None
    if model.weight is not None and model.value_per_unit_gbp_m:
        mc = check_uncertainty(UncertainInputs(
            delta=model.delta, delta_lo=model.delta_lo, delta_hi=model.delta_hi,
            cost=model.cost, cost_lo=model.cost_lo, cost_hi=model.cost_hi,
            weight=model.weight, value=model.value_per_unit_gbp_m,
            value_lo=model.value_lo, value_hi=model.value_hi,
            share0=model.share0, valid=model.valid,
            baseline=model.baseline, target=model.target,
        ), inc.best.choice, inc.best.incentives, inc.margins)
        plots["uncertainty"] = plot_uncertainty(model, mc, inc.best.total_cost)
        robust = mc["robust"]
        uncertainty = {
            "n_draws": mc["n_draws"],
            "confidence": mc["confidence"],
            "no_incentive": mc["no_incentive"],
            "recommended": {k: v for k, v in mc["recommended"].items() if k != "switch_rate"},
            "switch_rows": [
                {"actor": model.actor_names[g], "strategy_id": model.strategy_ids[g][k],
                 "incentive": float(inc.best.incentives[g]), "switch_rate": float(mc["recommended"]["switch_rate"][g])}
                for g, k in enumerate(inc.best.choice)
            ],
            "cheapest_cost": mc["cheapest_cost"],
            "robust": None if robust is None else {
                "total_cost": robust["total_cost"],
                "success_rate": robust["success_rate"],
                "extra_cost": robust["total_cost"] - inc.best.total_cost,
                "rows": [
                    {"actor": model.actor_names[g], "strategy_id": model.strategy_ids[g][k],
                     "description": model.descriptions[g][k], "incentive": float(robust["incentives"][g]),
                     "central_strategy_id": model.strategy_ids[g][inc.best.choice[g]],
                     "central_incentive": float(inc.best.incentives[g])}
                    for g, k in enumerate(robust["choice"])
                ],
            },
        }

    def summary(pkg):
        return {
            "total_cost": pkg.total_cost,
            "equilibrium_value": pkg.equilibrium_value,
            "strategies": [model.strategy_ids[g][k] if k < len(model.strategy_ids[g]) else "-"
                           for g, k in enumerate(pkg.choice)],
        }

    return {
        "success": True,
        "params": {
            "baseline": model.baseline, "target": model.target, "unit": model.unit,
            "metric_name": model.metric_name, "value_per_unit_gbp_m": model.value_per_unit_gbp_m,
            "max_epochs": max_epochs,
        },
        "feasible": inc.feasible,
        "no_incentive": {
            "equilibrium_value": inc.no_incentive.equilibrium_value,
            "reaches_target": free_run.t_hit is not None,
            "t_hit": free_run.t_hit,
            "final_value": free_run.P_series[-1],
            "rows": _package_rows(model, inc.no_incentive),
        },
        "with_incentives": {
            "total_cost": inc.best.total_cost,
            "equilibrium_value": inc.best.equilibrium_value,
            "reaches_target": nudged_run.t_hit is not None,
            "t_hit": nudged_run.t_hit,
            "final_value": nudged_run.P_series[-1],
            "rows": _package_rows(model, inc.best),
        },
        "alternatives": [summary(p) for p in inc.alternatives],
        "uncertainty": uncertainty,
        "plot_files": plots,
    }


def generate_plots(model: SystemModel, free_run: SimulationResult, nudged_run: SimulationResult, inc) -> dict:
    plot_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "plots")
    os.makedirs(plot_dir, exist_ok=True)
    unit = f" ({model.unit})" if model.unit else ""
    files = {}

    def save(fig, name):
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
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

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

    costs = mc["cheapest_costs"]
    if costs:
        ax2.hist(costs, bins=30, color='#7f8fa6', alpha=0.8)
        ax2.axvline(central_cost, color='#007cba', linewidth=2, label=f'Recommended: £{central_cost:,.0f}m')
        if mc["robust"]:
            ax2.axvline(mc["robust"]["total_cost"], color='#2e8b57', linewidth=2,
                        label=f'Robust: £{mc["robust"]["total_cost"]:,.0f}m')
        ax2.legend(fontsize=8)
    else:
        ax2.text(0.5, 0.5, 'Target not reachable in any draw', ha='center', va='center', transform=ax2.transAxes)
    ax2.set_xlabel('Cheapest package if the true numbers were known (£m)')
    ax2.set_ylabel('Number of draws')
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()

    filename = f"{uuid.uuid4().hex}_uncertainty.png"
    fig.savefig(os.path.join(plot_dir, filename), dpi=150, bbox_inches='tight')
    plt.close(fig)
    return filename
