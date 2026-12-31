"""
choice.py
How each sector splits between its strategies: a logit take-up model,
calibrated so that today's split is where the system rests without incentives.

Each actor is a sector of many organisations. Each organisation picks the
strategy it values most: its pay-off, plus any incentive, plus a preference of
its own that varies from organisation to organisation. With those preferences
spread out (Gumbel-distributed, as in standard discrete-choice models), the
share of the sector choosing strategy k is

    take_up[g,k] = exp(U[g,k] / tau[g]) / Σ_j exp(U[g,j] / tau[g])
    U[g,k]       = payoff[g,k] + const[g,k] + incentive[g,k] + Σ_{h,j} A[g,k,h,j] take_up[h,j]

tau[g] (£m) is how far an actor's organisations disagree: the smaller it is,
the more strongly take-up follows money. A strategy worth tau more than
another is chosen e (about 2.7) times as often.

Calibration (fitting the model to today's take-up, share0):
  * tau is set so that pay-off differences explain as much of today's take-up
    as they can: a least-squares fit of log take-up on the pay-offs, whose
    slope is 1 / tau. The weaker the link between pay-offs and behaviour, the
    flatter the slope and the larger tau, so an actor whose behaviour the
    pay-offs barely explain is treated as hard to move with money. If the
    pay-offs and today's take-up disagree (the best-paying strategies are the
    least used) the fit says nothing about tau, so it falls back to the
    actor's pay-off spread, and the actor is flagged.
  * const[g,k] is the part of today's behaviour the pay-offs do not explain
    (habit, rules, capacity, politics). It is set exactly so that, with no
    incentives, today's take-up is the model's resting point: the system does
    not drift by itself.
  * fit[g] (0 to 1) is how much of the variation in today's log take-up the
    pay-offs explain. A low value means the Step 4 pay-offs and behaviour
    shares tell different stories, and tau is less certain.

With the constants set exactly, an incentive's effect depends on today's
take-up and tau; the Step 4 pay-offs matter through tau (and through
interactions). This is the usual way discrete-choice models are calibrated to
observed market shares.
"""

from dataclasses import dataclass

import autograd.numpy as anp
import numpy as np

TAU_LIMITS = (0.1, 10.0)   # tau is kept within these multiples of the actor's pay-off spread
MIN_TAKE_UP = 1e-4         # today's take-up is floored here before taking logs


@dataclass
class Calibration:
    tau: np.ndarray        # …×G, £m
    const: np.ndarray      # …×G×K, £m (0 for padding)
    fit: np.ndarray        # …×G, share of variation in log take-up explained by pay-offs (0-1)
    fallback: np.ndarray   # …×G bool, pay-offs and take-up disagree so tau is a default


def utility_today(base, share0, A=None):
    """Pay-offs at today's take-up, including any interactions."""
    if A is None:
        return base
    return base + np.einsum('...gkhj,hj->...gk', A, share0)


def pay_off_spread(u, valid):
    """Per-actor range of pay-offs over valid strategies (…×G), never zero."""
    hi = np.where(valid, u, -np.inf).max(axis=-1)
    lo = np.where(valid, u, np.inf).min(axis=-1)
    spread = hi - lo
    scale = np.maximum(np.abs(np.where(valid, u, 0.0)).max(axis=-1), 1.0)
    return np.where(spread > 1e-9 * scale, spread, scale)


def calibrate(base, share0, valid, A=None, tau_scale=None) -> Calibration:
    """
    Fit tau and the constants so that `share0` is the resting point with no
    incentives. `base` (and `A`) may carry leading draw dimensions.
    `tau_scale` (…×G) multiplies the fitted tau, for uncertainty draws; the
    constants are then set for the scaled tau, so take-up still rests at share0.
    """
    u0 = utility_today(base, share0, A)
    n_valid = valid.sum(axis=-1)
    log_s = np.log(np.clip(share0, MIN_TAKE_UP, None))
    log_s = np.where(valid, log_s, 0.0)

    def centred(x):
        mean = np.where(valid, x, 0.0).sum(axis=-1, keepdims=True) / n_valid[..., None]
        return np.where(valid, x - mean, 0.0)

    x = centred(log_s)                       # log take-up (same for every draw)
    y = centred(np.where(valid, u0, 0.0))    # pay-offs
    sxx = (x * x).sum(axis=-1)
    sxy = (x * y).sum(axis=-1)
    syy = (y * y).sum(axis=-1)

    spread = pay_off_spread(u0, valid)
    lo, hi = TAU_LIMITS[0] * spread, TAU_LIMITS[1] * spread
    with np.errstate(divide='ignore', invalid='ignore'):
        # log take-up = pay-off / tau + constant, fitted by least squares: tau = Syy / Sxy.
        # Equal pay-offs, or equal take-up, say nothing: the actor counts as unresponsive.
        fitted = np.where((sxy > 1e-12) & (syy > 1e-12), syy / sxy, np.inf)
        fit = np.where((sxx > 1e-12) & (syy > 1e-12) & (sxy > 0), sxy * sxy / (sxx * syy), 0.0)
    fallback = (sxy <= 0) & (sxx > 1e-12) & (syy > 1e-12)
    tau = np.where(fallback, spread, np.clip(fitted, lo, hi))
    if tau_scale is not None:
        tau = tau * tau_scale

    # Constants: tau × log take-up − pay-off, so that take_up(u0 + const) = share0
    const = tau[..., None] * log_s - np.where(valid, u0, 0.0)
    const = np.where(valid, centred(const), 0.0)
    return Calibration(tau=tau, const=const, fit=fit, fallback=fallback)


def take_up(utility, tau, valid):
    """Logit take-up (…×G×K) for utilities in £m; written with autograd.numpy."""
    z = utility / tau[..., None]
    z = anp.where(valid, z, -1e9)
    z = z - anp.max(z, axis=-1, keepdims=True)
    e = anp.exp(z) * valid
    return e / anp.sum(e, axis=-1, keepdims=True)
