"""Black–Scholes marks and Greeks per underlying share."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtr

Option = Literal["call", "put", "straddle"]
Array = NDArray[np.float64]


@dataclass(frozen=True)
class Greeks:
    value: Array
    delta: Array
    gamma: Array
    vega: Array
    theta: Array


def payoff(spot: ArrayLike, strike: float, option: Option) -> Array:
    """European payoff per share at expiry."""
    intrinsic = np.asarray(spot, dtype=float) - strike
    if option == "call":
        return np.maximum(intrinsic, 0)
    if option == "put":
        return np.maximum(-intrinsic, 0)
    if option == "straddle":
        return np.abs(intrinsic)
    raise ValueError(f"Unknown option: {option}")


def black_scholes(
    spot: ArrayLike, strike: float, tau: float, rate: float, vol: ArrayLike,
    dividend: float = 0.0, option: Option = "call",
) -> Greeks:
    """Return value, spot delta/gamma, vega per unit vol and calendar theta per year.

    At expiry return the intrinsic value, the midpoint delta at the strike,
    and zero for the remaining Greeks by convention.
    """
    s, sigma = np.broadcast_arrays(np.asarray(spot, dtype=float), np.asarray(vol, dtype=float))
    if (strike <= 0 or tau < 0 or not np.isfinite([strike, tau, rate, dividend]).all()
            or np.any(~np.isfinite(s) | (s < 0)) or np.any(~np.isfinite(sigma) | (sigma <= 0))):
        raise ValueError("Require finite inputs, S >= 0, K > 0, tau >= 0 and volatility > 0.")
    if option not in ("call", "put", "straddle"):
        raise ValueError(f"Unknown option: {option}")
    if tau == 0:
        call_delta = (np.sign(s - strike) + 1) / 2
        delta = {"call": call_delta, "put": call_delta - 1, "straddle": 2 * call_delta - 1}[option]
        zero = np.zeros_like(s)
        return Greeks(payoff(s, strike, option), delta, zero, zero, zero)

    sqrt_tau = np.sqrt(tau)
    ds, dk = np.exp(-dividend * tau), np.exp(-rate * tau)
    with np.errstate(divide="ignore"):
        d1 = (np.log(s) - np.log(strike) + (rate - dividend + sigma**2 / 2) * tau) / (sigma * sqrt_tau)
    d2 = d1 - sigma * sqrt_tau
    density = np.exp(-d1**2 / 2) / np.sqrt(2 * np.pi)
    gamma = np.divide(ds * density, s * sigma * sqrt_tau, out=np.zeros_like(s), where=s > 0)
    vega = s * ds * density * sqrt_tau
    common_theta = -s * ds * density * sigma / (2 * sqrt_tau)
    call_delta = ds * ndtr(d1)
    put_delta = -ds * ndtr(-d1)
    call_value = s * call_delta - strike * dk * ndtr(d2)
    put_value = strike * dk * ndtr(-d2) + s * put_delta
    call_theta = common_theta + dividend * s * call_delta - rate * strike * dk * ndtr(d2)
    put_theta = common_theta + dividend * s * put_delta + rate * strike * dk * ndtr(-d2)
    if option == "call":
        return Greeks(call_value, call_delta, gamma, vega, call_theta)
    if option == "put":
        return Greeks(put_value, put_delta, gamma, vega, put_theta)
    return Greeks(call_value + put_value, call_delta + put_delta, 2 * gamma, 2 * vega, call_theta + put_theta)
