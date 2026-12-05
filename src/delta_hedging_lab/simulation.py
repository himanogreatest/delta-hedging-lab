"""Reproducible spot and variance scenarios on a common time grid."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from .pricing import Array

Model = Literal["bootstrap", "gbm", "merton", "heston"]


@dataclass(frozen=True)
class PathSpec:
    model: Model = "bootstrap"
    years: float = 21 / 252
    steps: int = 21
    count: int = 10_000
    seed: int = 42
    vol: float = 0.40
    drift: float = 0.0
    dividend: float = 0.0
    block: int = 5
    jump_intensity: float = 2.0
    jump_mean: float = -0.06
    jump_vol: float = 0.10
    kappa: float = 3.0
    long_variance: float = 0.16
    vol_of_vol: float = 0.55
    rho: float = -0.65

    @property
    def dt(self) -> float:
        return self.years / self.steps


@dataclass(frozen=True)
class Paths:
    spot: Array
    dt: float
    variance: Array | None = None

    def stressed(self, jump: float) -> "Paths":
        """Apply one permanent spot shock halfway through each path."""
        if not np.isfinite(jump) or jump <= -1:
            raise ValueError("Stress jump must be above -100%.")
        spot = self.spot.copy()
        spot[:, spot.shape[1] // 2:] *= 1 + jump
        return Paths(spot, self.dt, self.variance)


def generate_paths(spot: float, spec: PathSpec, closes: ArrayLike | None = None) -> Paths:
    """Generate per-path spot observations, and variance for the Heston model."""
    if (not np.isfinite([spot, spec.years, spec.vol, spec.drift, spec.dividend]).all()
            or min(spot, spec.years, spec.vol, spec.steps, spec.count) <= 0):
        raise ValueError("Require positive spot, horizon, volatility, steps and path count.")
    rng = np.random.default_rng(spec.seed)
    shape = (spec.count, spec.steps)
    dt = spec.dt
    drift = spec.drift - spec.dividend
    if spec.model == "bootstrap":
        data = np.asarray(closes, dtype=float)
        if (data.ndim != 1 or spec.block < 1 or len(data) <= spec.block
                or np.any(~np.isfinite(data) | (data <= 0))):
            raise ValueError("Block bootstrap requires positive closes and at least one full block.")
        if not np.isclose(dt, 1 / 252):
            raise ValueError("Daily bootstrap requires one trading day per step.")
        returns = np.diff(np.log(data))
        count = (spec.steps + spec.block - 1) // spec.block
        starts = rng.integers(len(returns) - spec.block + 1, size=(spec.count, count))
        indices = starts[..., None] + np.arange(spec.block)
        moves = returns[indices].reshape(spec.count, -1)[:, :spec.steps]
        moves = moves - returns.mean() + drift * dt
    elif spec.model in ("gbm", "merton"):
        moves = (drift - spec.vol**2 / 2) * dt + spec.vol * np.sqrt(dt) * rng.standard_normal(shape)
        if spec.model == "merton":
            if (not np.isfinite([spec.jump_intensity, spec.jump_mean, spec.jump_vol]).all()
                    or min(spec.jump_intensity, spec.jump_vol) < 0):
                raise ValueError("Jump intensity and jump volatility must be finite and nonnegative.")
            hits = rng.poisson(spec.jump_intensity * dt, shape)
            compensator = spec.jump_intensity * np.expm1(spec.jump_mean + spec.jump_vol**2 / 2)
            moves += hits * spec.jump_mean + np.sqrt(hits) * spec.jump_vol * rng.standard_normal(shape)
            moves -= compensator * dt
    elif spec.model == "heston":
        if (not np.isfinite([spec.kappa, spec.long_variance, spec.vol_of_vol, spec.rho]).all()
                or min(spec.kappa, spec.long_variance, spec.vol_of_vol) < 0 or abs(spec.rho) > 1):
            raise ValueError("Invalid Heston parameters.")
        variance = np.empty((spec.count, spec.steps + 1))
        variance[:, 0] = spec.vol**2
        moves = np.empty(shape)
        for step in range(spec.steps):
            raw = variance[:, step]
            v = np.maximum(raw, 0)
            z_spot, z_independent = rng.standard_normal((2, spec.count))
            z_var = spec.rho * z_spot + np.sqrt(1 - spec.rho**2) * z_independent
            diffusion = np.sqrt(v * dt)
            moves[:, step] = (drift - v / 2) * dt + diffusion * z_spot
            variance[:, step + 1] = raw + spec.kappa * (spec.long_variance - v) * dt + spec.vol_of_vol * diffusion * z_var
        return Paths(_levels(spot, moves), dt, np.maximum(variance, 0))
    else:
        raise ValueError(f"Unknown path model: {spec.model}")
    return Paths(_levels(spot, moves), dt)


def _levels(spot: float, moves: Array) -> Array:
    return np.column_stack((np.full(len(moves), spot), spot * np.exp(np.cumsum(moves, axis=1))))
