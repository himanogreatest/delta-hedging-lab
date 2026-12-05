"""Self-financing hedge ledger, policies and pathwise short-option attribution."""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .pricing import Array, Greeks, Option, black_scholes, payoff
from .simulation import Paths

Policy = Literal["none", "daily", "weekly", "threshold", "ww"]
POLICIES: tuple[Policy, ...] = ("none", "daily", "weekly", "threshold", "ww")


@dataclass(frozen=True)
class HedgeSpec:
    strike: float
    option: Option = "call"
    policy: Policy = "daily"
    multiplier: float = 100
    rate: float = .04
    borrow_spread: float = .02
    dividend: float = 0
    iv: float = .55
    fee_bps: float = 5
    threshold: float = 10
    risk_aversion: float = .001
    rebalance_every: int = 1
    stochastic_marks: bool = False
    stock_borrow_bps: float = 0.0
    round_shares: bool = False


@dataclass(frozen=True)
class HedgeResult:
    pnl: Array
    fees: Array
    trades: Array
    attribution: dict[str, Array]


def ww_half_band(spot: Array, gamma: Array, fee_rate: float, aversion: float, discount: float = 1) -> Array:
    """Small proportional-cost half-band in shares for exponential terminal utility."""
    if fee_rate < 0 or aversion <= 0 or discount <= 0:
        raise ValueError("Require nonnegative costs and positive risk aversion and discount.")
    return np.cbrt(3 * fee_rate * spot * gamma**2 * discount / (2 * aversion))


def run_hedge(paths: Paths, spec: HedgeSpec) -> HedgeResult:
    """Sell one position at model mid and reconcile terminal cash path by path."""
    s = np.asarray(paths.spot, dtype=float)
    dt = paths.dt
    if (s.ndim != 2 or min(s.shape) < 1 or s.shape[1] < 2 or np.any(~np.isfinite(s) | (s <= 0))
            or not np.isfinite(dt) or dt <= 0):
        raise ValueError("Expect positive spot paths with at least one time step.")
    if (spec.policy not in POLICIES or spec.rebalance_every < 1
            or not np.isfinite([spec.multiplier, spec.fee_bps, spec.threshold, spec.borrow_spread,
                              spec.risk_aversion, spec.stock_borrow_bps]).all()
            or min(spec.multiplier, spec.risk_aversion) <= 0
            or min(spec.fee_bps, spec.threshold, spec.borrow_spread, spec.stock_borrow_bps) < 0):
        raise ValueError("Invalid hedge settings.")

    n, points = s.shape
    m = spec.multiplier
    fee_rate = spec.fee_bps / 10_000
    zero = np.zeros(n)
    shares = zero.copy()
    trades = np.zeros(n, dtype=int)
    names = ("delta_gap", "vol_mismatch", "model_carry", "vega", "funding", "stock_borrow",
             "dividends", "fees", "taylor_residual")
    attribution = {name: zero.copy() for name in names}
    vol = np.full(s.shape, spec.iv)
    if spec.stochastic_marks:
        variance = paths.variance
        if variance is None or variance.shape != s.shape or np.any(variance[:, 0] <= 0):
            raise ValueError("Stochastic marks require Heston variance with positive initial values.")
        vol = np.maximum(.01, spec.iv * np.sqrt(variance / variance[:, :1]))

    def mark(i: int) -> Greeks:
        return black_scholes(s[:, i], spec.strike, (points - 1 - i) * dt,
                             spec.rate, vol[:, i], spec.dividend, spec.option)

    current = mark(0)
    cash = m * current.value.copy()
    for i in range(points - 1):
        spot = s[:, i]
        tau = (points - 1 - i) * dt
        target = m * current.delta
        trade = _trade(shares, target, spot, m * current.gamma, tau, i, spec)
        fee = np.abs(trade * spot) * fee_rate
        cash -= trade * spot + fee
        shares += trade
        trades += trade != 0
        attribution["fees"] -= fee

        following = mark(i + 1)
        ds = s[:, i + 1] - spot
        implied_move = (vol[:, i] * spot)**2 * dt
        gamma_theta = -.5 * m * current.gamma * ds**2 - m * current.theta * dt
        mismatch = .5 * m * current.gamma * (implied_move - ds**2)
        vega = -m * current.vega * (vol[:, i + 1] - vol[:, i])
        interest = cash * np.expm1(np.where(cash < 0, spec.rate + spec.borrow_spread, spec.rate) * dt)
        dividend = shares * spot * spec.dividend * dt
        stock_borrow = np.maximum(-shares, 0) * spot * (spec.stock_borrow_bps / 10_000) * dt
        cash += interest + dividend - stock_borrow

        attribution["delta_gap"] += (shares - target) * ds
        attribution["vol_mismatch"] += mismatch
        attribution["model_carry"] += gamma_theta - mismatch
        attribution["vega"] += vega
        attribution["funding"] += interest
        attribution["stock_borrow"] -= stock_borrow
        attribution["dividends"] += dividend
        attribution["taylor_residual"] += -m * (following.value - current.value - current.delta * ds) - gamma_theta - vega
        current = following

    liquidation = shares * s[:, -1]
    fee = np.abs(liquidation) * fee_rate
    trades += shares != 0
    attribution["fees"] -= fee
    terminal = cash + liquidation - fee - m * payoff(s[:, -1], spec.strike, spec.option)
    return HedgeResult(terminal, -attribution["fees"], trades, attribution)


def _trade(shares: Array, target: Array, spot: Array, gamma: Array, tau: float, step: int, spec: HedgeSpec) -> Array:
    if spec.policy == "none":
        return np.zeros_like(shares)
    if spec.policy == "ww":
        width = ww_half_band(spot, gamma, spec.fee_bps / 10_000, spec.risk_aversion, np.exp(-spec.rate * tau))
        lower, upper = target - width, target + width
        if spec.round_shares:
            lower, upper = np.ceil(lower), np.floor(upper)
            position = np.where(lower <= upper, np.clip(shares, lower, upper), np.rint(target))
            return position - shares
        return np.clip(shares, lower, upper) - shares
    if spec.round_shares:
        target = np.rint(target)
    change = target - shares
    if spec.policy == "threshold":
        return change if step == 0 else np.where(np.abs(change) >= spec.threshold, change, 0)
    interval = 5 if spec.policy == "weekly" else spec.rebalance_every
    return change if step % interval == 0 else np.zeros_like(shares)


def lower_tail_mean(pnl: Array, alpha: float = .05) -> float:
    """Mean of the lowest ceil(alpha * n) P&L values, in P&L sign convention."""
    if not 0 < alpha <= 1 or pnl.ndim != 1 or len(pnl) == 0:
        raise ValueError("Expect a nonempty one-dimensional sample and alpha in (0, 1].")
    count = int(np.ceil(alpha * len(pnl)))
    return float(np.partition(pnl, count - 1)[:count].mean())
