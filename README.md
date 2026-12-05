# Delta Hedging Lab

How much downside protection does more frequent delta hedging buy after transaction costs? Delta Hedging Lab compares five hedging rules on identical price paths for a short European call, put, or straddle.

[Open the research notebook](notebooks/hedge_research.ipynb) · [Run locally](#run-locally) · [Read the model assumptions](#model-and-assumptions)

## Key findings

The notebook compares hedges for a 21-trading-day ATM short call on **20,000 shared GBM paths**. Path volatility and mark IV are both 40%. The experiment uses proportional stock fees, fractional shares, and zero funding, dividends, drift, and stock-borrow fees. Each P&L value is per contract.

| Stock fee | Daily hedge, worst 5% mean P&L | 10-share threshold, worst 5% mean P&L | Threshold advantage and paired 95% interval |
|---:|---:|---:|---:|
| 60 bps | −$399.22 | −$398.59 | +$0.63 [−$2.88, +$3.76] |
| 100 bps | −$538.39 | −$521.62 | +$16.77 [+$12.59, +$20.67] |

**60 bps was the first tested fee where the threshold edged ahead**, and its paired interval includes zero. At that same fee, Whalley–Wilmott cut mean stock fees from **$147.66 to $79.51** relative to daily hedging, while its worst 5% mean P&L fell to **−$521.16**. Cheaper execution and better downside protection ranked the policies differently in this experiment.

The intervals measure Monte Carlo sampling uncertainty conditional on this scenario model and chosen fee grid. The notebook also sweeps the rebalance interval and reports the terminal mean-to-standard-deviation ratio.

![Downside P&L and mean stock fees across three hedge rules](docs/policy-tail-risk.png)

[View the fee and rebalance-frequency heatmaps](docs/hedge-heatmaps.png)

## Run locally

Requires **Python 3.10+**. From the repository root, install the research and test extras:

```bash
python -m pip install -e ".[research,test]"
python -m pytest
python -m jupyterlab notebooks/hedge_research.ipynb
```

The notebook runs offline. Use **Restart Kernel and Run All Cells** to reproduce the figures and estimates.

For the desktop app:

```bash
python -m pip install -r requirements.txt
python app.py
```

The app opens with built-in NVDA prices. Select a path model and an option, set the stock fee, then click **Run simulation**. **Refresh prices** loads available Yahoo Finance data. In **Attribution**, choose a policy to see its mean P&L by factor.

## Model and assumptions

- **Pricing.** Black–Scholes with continuous dividend yield, delta, gamma, vega and theta. The engine prices calls and puts and combines them into a straddle. Tests check the dividend-adjusted put–call parity $C-P=Se^{-q\tau}-Ke^{-r\tau}$ and compare analytical Greeks with finite differences.
- **Scenarios.** Five-day moving-block bootstrap, exact lognormal GBM steps, Merton jumps, and Heston with full-truncation Euler. In Heston mode, simulated variance can scale Black–Scholes mark IV. This is a marking proxy for the hedge experiment.
- **Policies.** Unhedged, daily delta, every five days, a fixed share threshold, and Whalley–Wilmott. The last policy uses the small-proportional-cost half-band below, with the position moved to the nearest boundary when it falls outside the band.
- **Ledger.** Trades, proportional stock fees, borrowing or lending cash, dividends, and cash settlement are tracked per path. The current branch also supports optional whole-share execution and a separate annual fee for borrowing stock. Spreads and minimum order fees are outside the execution model.
- **Attribution.** Signed delta gap, volatility mismatch, model carry, vega, financing and execution costs explain terminal short-position P&L. A Taylor residual reconciles the Greek expansion with the exact modeled mark changes. Tests check the reconciliation path by path.

For contract gamma $\Gamma_m$, proportional stock fee $c$, and absolute risk aversion $a$, the Whalley–Wilmott half-width in shares is

$$
h_t=\left[\frac{3cS_t\Gamma_{m,t}^2e^{-r\tau}}{2a}\right]^{1/3}.
$$

## Code map

| Path | Role |
|---|---|
| [`pricing.py`](src/delta_hedging_lab/pricing.py) | European payoffs, marks and Greeks |
| [`simulation.py`](src/delta_hedging_lab/simulation.py) | Price and variance path generators |
| [`hedging.py`](src/delta_hedging_lab/hedging.py) | Trade rules, execution and P&L attribution |
| [`gui.py`](src/delta_hedging_lab/gui.py) | Optional Tkinter desktop interface |
| [`tests/`](tests/) | Pricing, reproducibility, ledger reconciliation and frictionless GBM hedge convergence |

## References

- Whalley and Wilmott (1997), [*An Asymptotic Analysis of an Optimal Hedging Model for Option Pricing with Transaction Costs*](https://doi.org/10.1111/1467-9965.00034).
- Whalley and Wilmott (1999), [*Optimal Hedging of Options with Small but Arbitrary Transaction Cost Structure*](https://doi.org/10.1017/S095679259900368X).
- Merton (1976), [*Option Pricing When Underlying Stock Returns Are Discontinuous*](https://doi.org/10.1016/0304-405X%2876%2990022-2).
- Lord, Koekkoek and van Dijk (2010), [*A Comparison of Biased Simulation Schemes for Stochastic Volatility Models*](https://repub.eur.nl/pub/18571).
