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


@dataclass
class SimulationResult:
    P_series: List[float]
    share: np.ndarray        # G×K×T
    t_hit: Optional[int]


def model_from_payload(data: dict) -> SystemModel:
    """
    Build the model from the JSON produced by /get_simulation_data:
    {baseline, target, unit, metric_name, value_per_unit_gbp_m,
     actors: [{sector, strategies: [{id, description, delta, private_cost,
                                     payoff_epoch_0, behavior_share_epoch_0}]}]}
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
    ids, descs = [], []

    for g, a in enumerate(actors):
        strats = a["strategies"]
        ids.append([s.get("id", f"S{k+1}") for k, s in enumerate(strats)])
        descs.append([s.get("description", "") for s in strats])
        for k, s in enumerate(strats):
            delta[g, k] = float(s.get("delta") or 0.0)
            cost[g, k] = float(s.get("private_cost") or 0.0)
            payoff[g, k] = float(s.get("payoff_epoch_0") or 0.0)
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
