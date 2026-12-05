# Delta Hedging Lab

How much downside protection does discrete delta hedging buy after stock execution costs? This project compares five hedge rules for a short European call, put or straddle on shared Monte Carlo paths. It includes a research notebook, a tested pricing and cash-ledger core, and an optional desktop interface.

## Key findings

The [reproducible notebook](notebooks/hedge_research.ipynb) sells an ATM call on 20,000 common GBM paths with 21 trading days to expiry, 40% path volatility and 40% mark IV. Funding, dividend yield and drift are zero. Commissions are one-way proportional stock execution costs, including hedge liquidation.

- Daily delta hedging gave the highest lower-tail P&L across the time-based frequencies tested at both 0 and 100 bps. The terminal mean-to-standard-deviation ratio favoured a different trade-off as fees rose.
- The 10-share threshold first beat daily delta on the tested downside grid at **60 bps**. The advantage was **$0.63 per contract**, with a paired 95% resampling interval of **−$2.88 to +$3.76**. At **100 bps** the advantage was **$16.77**, with an interval of **+$12.59 to +$20.67**.
- Whalley–Wilmott reduced mean stock fees from **$147.66 to $79.51** at 60 bps. Its mean P&L in the worst 5% was **−$521.16**, versus **−$399.22** for daily hedging at the chosen risk aversion. The no-trade band comes from a utility objective, and the experiment measures tail P&L. High-fee results also stretch the small-cost approximation.

The bootstrap intervals quantify sampling uncertainty across paths conditional on the specified GBM. They leave model uncertainty and the selection of a crossover from a fee grid outside the interval.

![Heat maps of worst-tail P&L and mean-to-standard-deviation by fee and frequency](docs/hedge-heatmaps.png)

![Comparison of policy tail P&L and execution costs](docs/policy-tail-risk.png)

## Run the project

Python 3.10+.

```bash
python -m pip install -e ".[research,test]"
python -m pytest
python -m jupyterlab notebooks/hedge_research.ipynb
```

The notebook runs offline without a market data account. Re-run all cells to regenerate the results. The test suite also supports `python -m unittest discover -s tests -v`.

To open the English-language desktop app with light and dark themes:

```powershell
python -m pip install -r requirements.txt
python app.py
```

The app opens with embedded NVDA prices. Refresh to load a Yahoo symbol such as `NVDA`, `AAPL` or `AIR.PA` when available. Choose the option, path dynamics, fee, strike, dividend yield and risk aversion, then run all hedge policies and open **Attribution** to choose a policy and inspect its mean P&L decomposition. The displayed value uses the selected listing's quote units. The app uses a model multiplier of 100 shares and the same settlement and funding rules across listings.

## Pricing and simulation

With time to expiry $\tau$, volatility $\sigma$, dividend yield $q$, and funding rate $r$:

$$
d_1=\frac{\log(S/K)+(r-q+\sigma^2/2)\tau}{\sigma\sqrt{\tau}},
\qquad d_2=d_1-\sigma\sqrt{\tau}.
$$

$$
C=Se^{-q\tau}\Phi(d_1)-Ke^{-r\tau}\Phi(d_2),\qquad
C-P=Se^{-q\tau}-Ke^{-r\tau}.
$$

Call delta is $e^{-q\tau}\Phi(d_1)$. Gamma is $e^{-q\tau}\phi(d_1)/(S\sigma\sqrt{\tau})$ and vega is $Se^{-q\tau}\phi(d_1)\sqrt{\tau}$. Vega is per unit volatility and theta is the change per elapsed year. A straddle sums the call and put of the same strike and expiry.

| Dynamics | Implementation |
|---|---|
| Moving-block bootstrap | Resamples overlapping blocks of centred daily log returns, with five days per block by default |
| GBM | Exact lognormal step with total-return drift, dividend yield and constant volatility |
| Merton | Gaussian diffusion plus compensated compound Poisson log jumps |
| Heston | Correlated spot and variance shocks with full-truncation Euler for variance |

For GBM, the Merton zero-jump limit and Heston's constant-variance limit, drift in the price process is total-return drift minus dividend yield. Merton subtracts $\lambda[\exp(\mu_J+\sigma_J^2/2)-1]$ in the log drift to compensate jumps. Heston mode can rescale mark IV by $\sqrt{v_t/v_0}$, subject to a 1% floor. This is a scenario marking proxy. All options are marked with Black–Scholes and the project permits generator volatility and model IV to differ.

## Hedge policies and no-trade band

The comparison includes unhedged, daily delta, every five days, a fixed share-gap trigger, and Whalley–Wilmott. For contract gamma $\Gamma_m$, proportional stock fee rate $c$, and absolute CARA risk aversion $a$ per unit of terminal wealth:

$$
h_t=\left[\frac{3cS_t\Gamma_{m,t}^2e^{-r\tau}}{2a}\right]^{1/3},
\qquad
x_t=\operatorname{clip}(x_{t^-},\Delta_{m,t}-h_t,\Delta_{m,t}+h_t).
$$

The result is a discrete implementation of the small-proportional-cost asymptotic rule. The experiment applies it as a benchmark under richer scenarios. Fractional shares are the default. Whole-share mode rounds the target position. For Whalley–Wilmott it chooses the nearest feasible share count inside the band, or the nearest whole share to delta if the band contains no integer. Settlement is in cash and stock execution uses proportional fees, with no fixed minimum, bid–ask model or option execution spread.

## P&L attribution

The ledger starts with the model premium, buys or shorts stock, accrues cash interest and continuous dividend cash approximated per step, liquidates stock and settles the option payoff. All terms below are signed contributions to **short-position** P&L. $Theta_m$ is calendar theta for the long contract.

$$
\begin{aligned}
A_{\Delta} &= (x_t-\Delta_m)\Delta S, \\
A_{\sigma} &= \tfrac12\Gamma_m\bigl[(S\sigma)^2\Delta t-(\Delta S)^2\bigr], \\
A_{\text{carry}} &= -\Theta_m\Delta t-\tfrac12\Gamma_m(S\sigma)^2\Delta t, \\
A_{\mathrm{vega}} &= -\mathrm{Vega}_m\,\Delta\sigma.
\end{aligned}
$$

The volatility mismatch uses stepwise squared price moves. Volatility mismatch plus model carry equals the signed gamma/theta contribution. Delta gap measures shares held away from the instantaneous hedge. Financing, dividend cash and fees come directly from the ledger. An optional annual stock-borrow charge applies only to short share inventory and appears as a separate factor. The signed Taylor residual reconciles the Greek expansion to exact model mark changes. Reported factors sum to terminal cash P&L path by path.

## Repository layout

| Path | Responsibility |
|---|---|
| `src/delta_hedging_lab/pricing.py` | European payoffs, marks and Greeks |
| `src/delta_hedging_lab/simulation.py` | Four scenario generators on a common time grid |
| `src/delta_hedging_lab/hedging.py` | Execution rules, self-financing ledger and attribution |
| `src/delta_hedging_lab/gui.py` | Optional desktop interface |
| `notebooks/hedge_research.ipynb` | Reproducible study, paired intervals and figures |
| `tests/` | Pricing limits, parity, finite-difference Greeks, path reproducibility, ledger reconciliation and convergence on coupled GBM paths |

## References

- Whalley and Wilmott (1997), *An Asymptotic Analysis of an Optimal Hedging Model for Option Pricing with Transaction Costs*. [Paper](https://doi.org/10.1111/1467-9965.00034)
- Whalley and Wilmott (1999), *Optimal Hedging of Options with Small but Arbitrary Transaction Cost Structure*. [Working paper](https://users.ox.ac.uk/~ofrcinfo/file_links/mf_papers/1999mf09.pdf)
- Merton (1976), *Option Pricing When Underlying Stock Returns Are Discontinuous*. [Paper](https://doi.org/10.1016/0304-405X%2876%2990022-2)
- Lord, Koekkoek and van Dijk (2010), *A Comparison of Biased Simulation Schemes for Stochastic Volatility Models*. [Paper](https://repub.eur.nl/pub/18571)
