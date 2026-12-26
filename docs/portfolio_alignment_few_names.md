# Forecasts outside the risk model, portfolios with few names, and what constraints cost

Three additions to the optimizers of December 2026, and the comparison with skfolio that led to them. They answer four questions:

1. Which of skfolio's portfolio methods are worth having here? (section 1)
2. Does the risk model see the risk of the portfolio that a forecast makes the optimizer choose? (`factorlab.risk.alignment`, section 2)
3. What is the best portfolio with at most 10 or 20 names, and how far from the best can the answer be? (`max_names`, `min_position`, `names_frontier`, section 3)
4. What did each constraint do to the portfolio, and what is one more unit of it worth? (`attribution()`, section 4)

All figures on real data come from the point-in-time S&P 500 panel of `examples/equity_factor_zoo_real_prices.py` (prices from Yahoo, Tiingo and Massive, fundamentals from the SEC), 2016 to December 2026. The remaining survivorship of that panel is described in `docs/equity_factor_zoo.md`. The figures are net of 5 basis points per trade where they say net.

## 1. What skfolio has, and what is worth having

[skfolio](https://skfolio.org) 1.18.5 (BSD-3) was installed next to the library, both were run on the same returns, and 23 of its optimizers were traded monthly out of sample.

**The common methods agree.** On the same data the minimum variance, capped minimum variance, mean-variance utility, CVaR, CDaR, maximum drawdown, risk parity and maximum diversification portfolios of the two libraries differ by at most 0.00013 in any weight. The hierarchical methods (HRP, HERC) differ in their conventions for distance and linkage, not in their method.

**None of the others lowers the risk it is named after by a significant amount.** Long-only portfolios of 100 S&P 500 stocks with a cap of 5% per name, 132 monthly rebalances from three years of daily returns, for the 100 largest stocks and for 100 stocks drawn at random:

| Method | Volatility, 100 largest | Volatility, 100 random | Daily expected shortfall 95%, largest | random |
| :--- | ---: | ---: | ---: | ---: |
| Minimum variance (Ledoit-Wolf) | 13.9% | 14.4% | 2.03% | 2.09% |
| Semi-variance | 13.9% | 14.3% | 2.03% | 2.06% |
| CVaR 95% | 14.0% | 14.4% | 2.03% | 2.08% |
| Mean absolute deviation | 14.2% | 14.7% | 2.07% | 2.15% |
| Entropic VaR | 14.2% | 15.2% | 2.08% | 2.20% |
| Maximum drawdown | 14.4% | 14.9% | 2.11% | 2.17% |
| Distributionally robust CVaR | 14.4% | 15.3% | 2.15% | 2.27% |
| Entropic drawdown at risk | 14.5% | 14.7% | 2.10% | 2.13% |
| CDaR 95% | 14.7% | 14.7% | 2.13% | 2.12% |
| Ulcer index | 14.9% | 14.9% | 2.17% | 2.16% |
| Average drawdown | 15.0% | 15.1% | 2.21% | 2.22% |
| Schur complementary allocation | 14.9 to 15.0% | 15.9 to 16.1% | 2.22 to 2.24% | 2.37 to 2.41% |
| HRP | 15.1% | 16.4% | 2.27% | 2.46% |
| Nested clustered optimization | 15.2% | 15.6% | 2.26% | 2.33% |
| Maximum diversification | 15.3% | 16.0% | 2.30% | 2.34% |
| Risk budgeting (variance or CVaR) | 15.7 to 15.8% | 16.9 to 17.0% | 2.40 to 2.41% | 2.54 to 2.55% |
| HERC | 17.0% | 17.4% | 2.61% | 2.56% |
| Equal weights | 17.1% | 18.3% | 2.61% | 2.76% |

No tail measure has an expected shortfall significantly below that of minimum variance, whose estimate uses every return and not one in twenty. The drawdown methods did have a smaller maximum drawdown in both universes, by an amount that eleven years cannot tell from chance:

| Maximum drawdown | 100 largest | 100 random | Difference from minimum variance (standard error) |
| :--- | ---: | ---: | ---: |
| Minimum variance | 32.8% | 36.7% | |
| Maximum drawdown | 28.7% | 31.4% | -4.1 (4.3) and -5.3 (4.2) points |
| Entropic drawdown at risk | 28.3% | 33.6% | -4.5 (4.0) and -3.1 (2.8) points |
| CDaR 95% | 30.5% | 34.0% | -2.3 (2.6) and -2.7 (2.8) points |

Average drawdown, Schur, HRP, HERC, nested clustering and risk budgeting on variance have a significantly higher variance than minimum variance in both universes (p below 0.05, block bootstrap); CDaR and the ulcer index have it among the largest stocks, maximum diversification, risk budgeting on CVaR and distributionally robust CVaR among the random ones. No method's net return differs significantly from that of minimum variance in both universes.

| skfolio | Verdict | Why |
| :--- | :--- | :--- |
| Cardinality and minimum-position limits (mixed-integer) | **Built, in another form** (section 3) | Useful for a small account with a fee per order. skfolio hands the problem to a mixed-integer solver (SCIP or a commercial one, installed apart); the version here runs on the solver the library already has and reports how far from the best it can be. |
| Orthogonal covariance uncertainty set | **Built, with an estimated size** (section 2) | It charges risk outside the factors. In skfolio the user sets the amount; here the forecast's own past returns do, and a test says first whether it is needed. |
| Limits on the effective number of holdings | **Built** (`min_effective_holdings`) | One convex constraint. |
| Entropy pooling and opinion pooling | Possible later | A consistent way to put views on volatilities, tails and correlations into scenarios. No evidence here that such views exist. |
| Attribution of realised return to factors, with standard errors | Possible later | Useful for the daily report. |
| Tail and drawdown objectives beyond CVaR and CDaR (EVaR, EDaR, ulcer index, average drawdown, semi-variance) | Not worth it | Tables above. The library has CVaR, CDaR and maximum drawdown for those who want one. |
| Gini mean difference | Not tested | Its linear program grows with the square of the number of days. |
| Distributionally robust CVaR | Not worth it | Its variance is 8% (p 0.30) and 13% (p 0.004) above that of minimum variance, and its expected shortfall is higher in both universes; it mostly spreads the weights (50 effective names instead of 24). |
| Schur complementary allocation, stacking, other cluster variants | Not worth it | More risk than minimum variance, or a second layer of estimation on the same data. |
| Risk budgeting on tail measures | Not worth it | Volatility within about 0.1 points of the variance version. |
| Uncertainty sets for the mean | Already here | `alpha_uncertainty` of `ConstrainedMeanVarianceOptimizer`, Black-Litterman and EPO. |
| Multi-period and cost-aware trading | Already here | `GarleanuPedersenOptimizer`, holding-period costs. |

## 2. Alignment: risk in the part of a forecast that the factors do not explain

A risk model `Cov = B F B' + D` charges a portfolio for factor risk and for specific risk. An optimizer looks for the cheapest way to hold a forecast, and the cheapest is the part of the forecast that has no exposure to any factor, `a_perp = a - B (B' D^-1 B)^-1 B' D^-1 a`: specific risk only, which diversifies away. If the stocks in that part move together for a reason the model does not know, the optimizer loads on it and the realised risk comes out above the forecast (Lee and Stefek 2008; Saxena and Stubbs 2013).

### The test

`alignment_test` holds the portfolio `x = D^-1 a_perp / sqrt(a_perp' D^-1 a_perp)`, which is neutral to every factor and has a variance of exactly one under the model, and reports its realised over its predicted volatility. The control is the same number for signals of the same shape handed to random stocks.

```python
from factorlab.risk import alignment_test

alignment_test(model, {"momentum": momentum, "cash_flow_yield": cf_yield})      # model: a fitted FactorRiskModel
```

On the S&P 500, one-day forecasts on 2,752 days, for nine signals and two combinations of them (all nine; the six from the accounts are all but momentum, earnings yield and reversal). A ratio of 1.3 means that the model sees 1 / 1.3^2 = 59% of the variance:

| Signal | 12 industries, 8 styles | 12 industries, 18 styles | 49 industries, 18 styles |
| :--- | ---: | ---: | ---: |
| Combination of nine signals | 1.83 | 1.43 | 1.35 |
| Combination of six signals from the accounts | 1.73 | 1.24 | 1.20 |
| Cash-flow yield | 1.76 | 1.43 | 1.38 |
| Earnings yield | 1.65 | 1.42 | 1.34 |
| Momentum | 1.64 | 1.52 | 1.44 |
| Short-term reversal | 1.89 | 1.75 | 1.66 |
| Gross profitability | 1.52 | 1.41 | 1.30 |
| R&D to market | 1.32 | 1.30 | 1.23 |
| Net payout | 1.72 | 1.22 | 1.17 |
| Asset growth | 1.58 | 1.19 | 1.16 |
| Accruals | 1.37 | 1.14 | 1.12 |
| Random signal, mean of 19 | 1.03 | 1.03 | 1.02 |
| Random signal, largest of 19 | 1.12 to 1.15 | 1.08 to 1.09 | 1.06 |

Every signal exceeds all 19 of its controls in every model, and no 95% interval includes 1. More factors help, and do not remove the effect. It is present even for momentum and earnings yield, which are styles of the model already: the signal and the style differ in their definition, a tenth of the forecast is left over, and that tenth is where the optimizer goes when factor exposure is expensive.

### The correction

`AlphaAlignedRiskModel` wraps a fitted model. It follows the realised variance of `x` with a half-life of a year and charges the excess over one, `kappa`, from the next bar on:

```python
from factorlab.risk import AlphaAlignedRiskModel
from factorlab.portfolio.optimization import ConstrainedMeanVarianceOptimizer

aligned = AlphaAlignedRiskModel(model, signals)            # signals: the history of the forecast the optimizer will get
optimizer = ConstrainedMeanVarianceOptimizer(risk_model=aligned, benchmark=benchmark, tracking_error=0.03, ic=0.03)
```

* `mode="alpha"` charges `kappa` along the forecast only: the alpha alignment factor of Saxena and Stubbs, in a form that is neutral to the factors and counts nothing twice.
* `mode="orthogonal"` (default) charges it in every direction outside the factors: `Cov + kappa (D - B (B' D^-1 B)^-1 B')`.

The extra variance belongs to combinations of many stocks, not to a single one, so it does not enter the expected returns: `ic * volatility * score` keeps the volatilities of the wrapped model (`score_volatility`). The correction therefore usually lowers the risk that is taken. With a long-only limit or a benchmark the optimizer also moves from risk outside the factors to factor risk, and the total can then rise a little.

The two modes choose nearly the same portfolio when nothing constrains it. A long-only limit bends the unspanned part away from the forecast, where the first form no longer charges it, which is why the second is the default.

Realised over predicted active volatility of monthly portfolios on the same signals, 2016 to 2026 (1 is right). Long-only: against the capitalization-weighted index, predicted tracking error 3%, active weight at most 2%. Long-short: dollar neutral, predicted volatility 6%, gross 300%, 2% per name.

| Portfolio | Risk model | Signal | Model alone | Signal added as a style | `mode="alpha"` | `mode="orthogonal"` |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| Long-only | 12 industries, 8 styles | Combination of nine | 1.38 | | 1.22 | 1.05 |
| | | Cash-flow yield | 1.52 | | 1.34 | 1.17 |
| | 49 industries, 18 styles | Combination of nine | 1.17 | 1.09 | 1.15 | 1.06 |
| | | Cash-flow yield | 1.28 | 1.17 | 1.25 | 1.13 |
| | | Earnings yield | 1.22 | | 1.20 | 1.10 |
| | | Momentum | 1.06 | | 1.04 | 1.00 |
| Long-short | 12 industries, 8 styles | Combination of nine | 1.74 | | 1.24 | 1.21 |
| | | Cash-flow yield | 1.84 | | 1.31 | 1.28 |
| | 49 industries, 18 styles | Combination of nine | 1.31 | 1.14 | 1.21 | 1.15 |
| | | Cash-flow yield | 1.46 | 1.24 | 1.31 | 1.23 |
| | | Earnings yield | 1.29 | | 1.18 | 1.14 |
| | | Momentum | 1.15 | | 1.04 | 1.02 |

The corrected model is closer to 1 than the model alone in all twelve rows, with a significantly lower realised variance (p at most 0.004, block bootstrap), and `"orthogonal"` is closer than `"alpha"` in all twelve. It removes between half and all of the excess. In the four cases where the signal itself was added to the risk model as a style and the model fitted again, the wrapper did better in the two long-only cases and as well in the two long-short ones, without a new fit.

The information ratios do not separate the versions: of the 24 comparisons with the model alone the largest t-statistic is 2.2, in favour of the correction for the long-short combination, and the signs are mixed. What the correction buys is a tracking error that is close to the one asked for.

### All signals of the catalogue at once

The same question was asked of 114 signals of the catalogue, June 2014 to December 2026, with rules written down before the results. The return of the pure portfolio of each signal (no exposure to the factors of the model, 12 industries and 8 styles) was compared with the variance it would have if the signal moved nothing in common.

* 104 of the 114 have a realised variance above what 99% of the placebo signals show, in both halves of the period (98 with 24 finer industries). That a signal carries common risk is as good as certain, and it lasts: the ranking of the signals by this ratio has a correlation of 0.90 between the two halves. The ranking by Sharpe ratio has one of 0.09.
* Adding the five signals with the highest ratios to the model as styles does not improve the forecasts for other portfolios (industry lists: QLIKE -0.024, t -1.3; lists of the other signals: 0.000). No new style is proposed.
* Adding *the signal a list is built on* does. For the top 20 stocks of fifteen signals drawn at random (July 2020 to December 2026, 77 months) QLIKE falls by 0.035 (t -5.2, both halves), by 0.006 with other signals in its place. Realised over predicted variance goes from 1.99 to 1.26 for organizational capital and from 1.27 to 0.94 for net payout.

A forecast therefore belongs in the risk model of the portfolio that is built on it: as a style of its own, or through `AlphaAlignedRiskModel`, which needs no new fit.

## 3. Few names

"At most `k` names" turns a convex problem into a combinatorial one: 20 names out of 500 can be chosen in 10^35 ways. The usual shortcut keeps the largest weights of the unrestricted portfolio and says nothing about what it gave up.

```python
optimizer = ConstrainedMeanVarianceOptimizer(
    risk_model=model, benchmark=benchmark, fully_invested=True, risk_aversion=3.0, max_weight=0.10, ic=0.02,
    max_names=20,            # at most 20 stocks
    min_position=0.02,       # nothing, or at least 2%
)
weights = optimizer.fit(returns).transform(scores, current_weights)
optimizer.diagnostics_["names_cost"]     # utility per year given up against the portfolio without the two limits
optimizer.diagnostics_["names_gap"]      # no other choice of names can be better by more than this
```

The names come from a relaxation in which a name may be held in part. It uses the specific variances of the risk model to make a fraction of a name expensive (the perspective of `d_i x_i^2`), which is what makes its optimum a useful bound. The problem is then solved on the names chosen, and a local search adds, drops and swaps names until nothing improves. The bound holds for every portfolio with the same limits, so the gap is a certificate and not an estimate. No separate mixed-integer solver is needed. All other limits of the optimizer stay in force, trading costs and current holdings included.

**Checked by trying every set.** On 60 problems with 12 assets and at most 4 names, in five forms (plain, with a tracking-error limit, with costs and holdings, with a smallest position, index tracking), the search found the best of all sets in every one, and the bound was never on the wrong side. An independent script then mixed the limits at random (9 assets, up to 4 names, benchmarks, costs, turnover, groups, factors, volatility, cash, long-short): it found the best set in all 575 problems that have a solution. With bounds of single assets and cash as well (8 assets, 3 names) it found the best set in 1,314 of 1,321, and the gap covered the difference in the other seven. No bound was wrong, and no limit was given up that some set could have met.

**On the S&P 500** (500 stocks, 43 factors) one solve with the search takes about a second, and two to three with a tracking-error limit. The gap, in basis points of utility per year:

| | 10 names | 20 names | 30 names | 50 names |
| :--- | ---: | ---: | ---: | ---: |
| Combination of nine signals, median | 2.5 | 0.5 | 0.14 | |
| Combination of nine signals, largest of 132 months | 87 | 4.0 | 2.0 | |
| Index tracking, median | | 0.24 | 0.09 | 0.04 |
| Index tracking, largest of 132 months | | 1.2 | 0.35 | 0.22 |

**What it is worth.** Monthly portfolios from 2016 to 2026 on the combination of nine signals, against the two usual shortcuts. "Keep and re-optimize" keeps the largest weights and solves again on them; "cut and rescale" keeps them and scales them up.

| | 10 names | 20 names | 30 names |
| :--- | ---: | ---: | ---: |
| Realised active variance against keep and re-optimize | 10% lower (p 0.04) | 1% lower (p 0.49) | 2% higher (p 0.08) |
| Realised active variance against cut and rescale | 15% lower (p 0.02) | 7% lower (p 0.02) | 4% lower (p 0.003) |
| Predicted utility given up by keep and re-optimize, mean per year | 0.13% | 0.01% | 0.003% |
| ... in the worst month | 4.2% | 0.4% | 0.05% |
| Net return against keep and re-optimize, per year | +1.3% (t 0.7) | -0.9% (t -1.3) | -0.6% (t -1.5) |

The method matters at ten names and hardly at twenty: from there on, keeping the largest weights and solving again is almost as good, and what the bound adds is the knowledge that it is. The same holds for cash-flow yield and momentum alone (20 names, no significant difference in risk). Differences in return are noise: with a tracking error of this size, eleven years cannot separate them. Of the advantage over scaling up the largest weights, most comes from the choice of names at ten names and from solving again on the names kept at twenty and thirty.

**For index tracking it matters a great deal.** Against holding the largest companies with optimized weights, choosing the names lowers the realised variance of the tracking error by a third with 20, 30 and 50 names and by a sixth with 100 (p 0.001 and 0.014): 3.1% instead of 3.8% with 20 names, 1.7% instead of 2.1% with 50 (predicted: 2.7% and 1.5%). It trades more (17 to 27% a month against 8 to 9%), because the names change; pass `buy_cost` and `sell_cost` to hold that back.

### How many names, with a fee per order

A broker that charges a flat fee makes many small positions expensive for a small account. `names_frontier` puts what few names cost and what they save on one scale:

```python
optimizer.names_frontier(scores, current_weights, names=(5, 10, 15, 20, 30), order_fee=3.95, account=20_000, orders_per_name=12)
```

For the combination of nine signals with a modest skill (`ic=0.005` per day, risk aversion 3, average of 13 dates), the number of names with the highest utility after fees, from the grid 5, 8, 10, 15, 20, 30, 50:

| Account | 3.95 per order, monthly | 3.95, quarterly | 9.95, monthly | 9.95, quarterly |
| ---: | ---: | ---: | ---: | ---: |
| 10,000 | 5 | 8 | 5 | 5 |
| 20,000 | 8 | 10 | 5 | 8 |
| 50,000 | 10 | 20 | 8 | 10 |
| 100,000 | 15 | 20 | 10 | 15 |
| 250,000 | 20 | 30 | 15 | 20 |
| 1,000,000 | 30 | 50 | 30 | 30 |

At 10,000 the fees of twelve orders per name and year cost 2.4% a year with five names, more than the forecasts of most signals earn: a frontier whose best point is still deeply negative says to trade less often or to hold a fund, not to hold five stocks. The table counts risk that few names add at the risk aversion given; an investor who minds it more should hold more names. Whole shares and proportional costs are not in it.

## 4. What the constraints did

`optimizer.attribution()` splits the last portfolio into the part the forecasts want and one part per constraint and per cost, from the multipliers of the solver (Stubbs and Vandenbussche 2010). The parts add up to the portfolio exactly, so they split any linear quantity the same way.

```python
report = optimizer.attribution()
report.summary                   # expected return, share of the risk and size of each part
report.shadow_prices / 100       # utility per year for one more percentage point of each binding limit (min_effective_holdings: per name, not divided)
report.transfer_coefficient      # 1: the portfolio is what the forecasts want; 0.3: a third of the information ratio is left
report.implied_alpha             # the forecasts for which this portfolio would need no constraint
report.realized(next_month)      # what each part earned afterwards
```

A binding limit on tracking error or volatility does not show as a part of its own but as a higher risk aversion (`report.risk_aversion`), which is what it is. When the budget is fixed, every part is hedged with the minimum-variance portfolio, so each is self-financing.

Checked in `tests/test_constraint_attribution.py`: the parts add up to the weights within 0.0002 in twelve kinds of problem, each with a factor model and with a covariance matrix; shadow prices equal the change in utility when the limit is moved a little and the problem is solved again, within 3%; the transfer coefficient equals the correlation with the portfolio solved without limits.

A part is a marginal effect with everything else in place, not what removing the constraint would bring: the others would then bind differently. For that, solve again without it.

## 5. Limits

- The alignment test measures one direction per signal. A ratio near 1 does not say that the model is complete, only that this forecast does not lead into what it misses.
- The correction changes how much risk is taken, not how good the forecast is. The information ratios did not separate the versions.
- The extra variance follows the last year. When a signal's hidden risk rises suddenly the correction arrives late, like every estimate from past returns.
- With `mode="orthogonal"` the factor covariance returned by `factor_structure` is a device; only the asset covariance it implies has a meaning.
- The gap certifies the search under the forecasts and the risk model given. With ten names both matter more than the search.
- A covariance matrix without factors is split into a diagonal and the rest, and with a nearly singular matrix the diagonal is close to zero and the bound is loose. Use a factor model or a shrunk matrix.
- `min_position` is for long-only portfolios. An asset whose own cap in `asset_bounds` is lower is not held. `GarleanuPedersenOptimizer` refuses `max_names` and `min_position`, because it moves only part of the way to its aim portfolio and would hold more names than allowed.
- With a tracking-error limit there may be no portfolio of few names that meets it; the optimizer then relaxes the limit, says so, and reports no gap. When the relaxation does not rule such a portfolio out, the warning says that the search found none, which is not a proof. `names_frontier` leaves such rows empty.
- The comparison with skfolio is on 100 stocks, one market and eleven years, long-only.

## References

- Bertsimas, D. and Cory-Wright, R. (2022). A Scalable Algorithm for Sparse Portfolio Selection. INFORMS Journal on Computing 34(3).
- Clarke, R., de Silva, H. and Thorley, S. (2002). Portfolio Constraints and the Fundamental Law of Active Management. Financial Analysts Journal 58(5).
- DeMiguel, V., Garlappi, L., Nogales, F. and Uppal, R. (2009). A Generalized Approach to Portfolio Optimization: Improving Performance by Constraining Portfolio Norms. Management Science 55(5).
- Frangioni, A. and Gentile, C. (2006). Perspective cuts for a class of convex 0-1 mixed integer programs. Mathematical Programming 106.
- Günlük, O. and Linderoth, J. (2010). Perspective reformulations of mixed integer nonlinear programs with indicator variables. Mathematical Programming 124.
- Lee, J.-H. and Stefek, D. (2008). Do Risk Factors Eat Alphas? Journal of Portfolio Management 34(4).
- Lo, A. and Zhang, R. (2025). Performance Attribution for Portfolio Constraints. Management Science 71(9).
- Nicolini, C., Manzi, M. and Delatte, H. (2025). skfolio: Portfolio Optimization in Python. arXiv:2507.04176.
- Saxena, A. and Stubbs, R. (2013). The Alpha Alignment Factor: A Solution to the Underestimation of Risk for Optimized Active Portfolios. Journal of Risk 15(3).
- Stubbs, R. and Vandenbussche, D. (2010). Constraint Attribution. Journal of Portfolio Management 36(4).
