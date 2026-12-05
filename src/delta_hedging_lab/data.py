"""Bundled prices and an optional Yahoo Finance adapter."""

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

import numpy as np

if TYPE_CHECKING:
    from pandas import Series

SNAPSHOT = (
    200.09, 197.58, 194.83, 195.55, 196.93, 204.12, 202.78, 210.96,
    203.53, 211.80, 212.50, 207.40, 202.81, 203.28, 207.29, 212.06,
    208.76, 206.84, 196.51, 197.01, 190.01, 195.04, 200.75, 206.64,
    211.94, 219.22, 218.99, 223.96, 217.55, 217.50, 224.09, 225.30,
    225.16, 225.01, 219.74, 217.56, 216.85, 214.72, 208.48, 213.05,
    209.66, 227.98, 217.55, 220.78, 217.44, 224.41, 228.45, 230.36,
    225.73, 223.67, 218.36, 218.29, 210.96, 212.17, 213.90, 219.34,
    222.27, 227.38, 228.87, 225.51, 224.58, 225.07, 228.86, 227.21,
    228.38, 230.86, 233.95, 238.90, 239.24, 237.47, 230.48, 229.28,
    226.32, 228.52,
)


@dataclass(frozen=True)
class Quote:
    price: float
    time: str
    source: str


@dataclass(frozen=True)
class PriceData:
    ticker: str
    closes: tuple[float, ...]
    history: str
    quote: Quote
    period: str = ""


BUILT_IN = PriceData("NVDA", SNAPSHOT, "Bundled NVDA input", Quote(SNAPSHOT[-1], "snapshot", "Bundled close"))


def _series(ticker: str, period: str, interval: str, keep_tz: bool = True) -> "Series":
    import yfinance as yf

    table = yf.download(ticker, period=period, interval=interval, auto_adjust=False, ignore_tz=not keep_tz,
                        multi_level_index=False, progress=False, threads=False, timeout=10)
    if table is None or table.empty or "Close" not in table:
        raise ValueError(f"{ticker}: Yahoo returned no {interval} prices.")
    prices = table["Close"].sort_index()
    return prices[np.isfinite(prices) & (prices > 0)]


def download_quote(ticker: str) -> Quote:
    prices = _series(ticker, "5d", "1m")
    if prices.empty:
        raise ValueError(f"{ticker}: no valid minute closes.")
    timestamp = prices.index[-1]
    return Quote(float(prices.iloc[-1]), timestamp.isoformat(timespec="minutes"), "Yahoo minute bar")


def download_history(ticker: str, period: str) -> PriceData:
    daily = _series(ticker, period, "1d")
    if daily.empty:
        raise ValueError(f"{ticker}: no valid daily closes.")
    zone = daily.index.tz or ZoneInfo("America/New_York")
    complete = daily[daily.index.date < datetime.now(zone).date()]
    if len(complete) < 30:
        raise ValueError("At least 30 completed daily bars are required.")
    try:
        quote = download_quote(ticker)
    except (ValueError, OSError):
        quote = Quote(float(daily.iloc[-1]), daily.index[-1].strftime("%Y-%m-%d"), "Yahoo daily bar")
    return PriceData(ticker, tuple(complete.to_numpy()), f"{complete.index[0]:%Y-%m-%d} to {complete.index[-1]:%Y-%m-%d}",
                     quote, period)
