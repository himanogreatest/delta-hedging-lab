"""One reproducible scenario comparison, shared by the GUI and the research code."""

from dataclasses import dataclass, replace

import numpy as np
from matplotlib.figure import Figure
from numpy.typing import ArrayLike

from .hedging import HedgeResult, HedgeSpec, lower_tail_mean, run_hedge
from .pricing import Array, black_scholes
from .simulation import PathSpec, Paths, generate_paths

STRATEGIES = (
    ("Unhedged", "#c8612c", "none"),
    ("Daily", "#13886e", "daily"),
    ("Every 5 days", "#4c7fc5", "weekly"),
    ("Fixed threshold", "#9369bb", "threshold"),
    ("Whalley–Wilmott", "#ad8840", "ww"),
)


@dataclass(frozen=True)
class Scenario:
    spot: float
    paths: PathSpec
    hedge: HedgeSpec
    jump: float = .20


@dataclass(frozen=True)
class Simulation:
    settings: Scenario
    premium: float
    observed_vol: float
    jump_day: int
    paths: Array
    stressed_paths: Array
    base: tuple[HedgeResult, ...]
    stress: tuple[HedgeResult, ...]


def simulate(closes: ArrayLike, settings: Scenario) -> Simulation:
    """Compare every hedge on identical scenarios and their stressed copies."""
    hedge = settings.hedge
    paths = generate_paths(settings.spot, replace(settings.paths, dividend=hedge.dividend), closes)
    stressed = paths.stressed(settings.jump)
    observed = np.std(np.diff(np.log(closes)), ddof=1) * np.sqrt(252)
    premium = black_scholes(settings.spot, hedge.strike, settings.paths.years,
                            hedge.rate, hedge.iv, hedge.dividend, hedge.option).value

    def compare(prices: Paths) -> tuple[HedgeResult, ...]:
        return tuple(run_hedge(prices, replace(hedge, policy=rule)) for _, _, rule in STRATEGIES)

    return Simulation(settings, float(premium) * hedge.multiplier, float(observed),
                      paths.spot.shape[1] // 2, paths.spot, stressed.spot,
                      compare(paths), compare(stressed))


def metrics(result: HedgeResult) -> tuple[float, float, float, float, float]:
    pnl = result.pnl
    return (float(pnl.mean()), float(np.quantile(pnl, .05)), lower_tail_mean(pnl),
            float((pnl < -1e-10).mean()), float(result.fees.mean()))


def plot_results(figure: Figure, result: Simulation) -> None:
    figure.clear()
    trajectory, base, stress = figure.subplots(1, 3)
    for paths, color, label in ((result.paths, "#13886e", "Base"), (result.stressed_paths, "#c8612c", "Stress")):
        lower, center, upper = np.quantile(paths, [.05, .50, .95], axis=0)
        days = np.arange(len(center))
        trajectory.plot(days, center, color=color, label=label)
        trajectory.fill_between(days, lower, upper, color=color, alpha=.17)
    trajectory.set(title="Spot scenarios · 5–95%", xlabel="Trading day", ylabel="Spot, quote units")
    trajectory.axvline(result.jump_day, color="#52625c", linestyle="--", linewidth=1)
    trajectory.legend(fontsize=8, loc="best")

    for axis, title, estimates in ((base, "Base", result.base), (stress, "Stress", result.stress)):
        for (label, color, _), estimate in zip(STRATEGIES, estimates):
            pnl = np.sort(estimate.pnl)
            positions = np.arange(1, len(pnl) + 1) / len(pnl)
            axis.plot(pnl, positions, color=color, label=label)
        axis.set(title=title, xlabel="Terminal P&L, quote units", ylim=(-.02, 1.02))
        axis.axvline(0, color="#52625c", linestyle="--", linewidth=1)
    base.set_ylabel("Fraction of outcomes ≤ P&L")
    stress.legend(fontsize=8, loc="best")
    for axis in figure.axes:
        axis.grid(alpha=.21)
        axis.tick_params(labelsize=8)
