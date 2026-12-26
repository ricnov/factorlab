# Teach the model what the portfolio earns

A model that ranks stocks is trained on one thing and paid for another. The usual label is the rank of the stock's return over the next month, and part of that is beta: it explains 9% of the differences between the monthly ranks of the S&P 500 stocks on average, and about a quarter of the differences between their returns on a day when the market moves by 3%. The usual portfolio takes weights from the ranks of the scores, one dollar long and one short, and in a crisis it carries two or three times its normal risk. `factorlab.research.hedged_learning` puts label and portfolio on the same footing, with the exposures and risks of the library's own factor risk model, and measures which part of the change is worth something.

On the S&P 500 from 2016 to 2026 the same ridge regression on the same 132 factors has a Sharpe ratio after costs of -0.25 with return ranks and rank weights, and of 0.25 with all the changes (difference 0.50, standard error 0.24, p 0.04). For boosted trees it is 0.10 and 0.33 (difference 0.23, standard error 0.23, not distinguishable from zero). On 195 portfolios of the Ken French library it is 0.77 and 1.87 since 1966 (standard error 0.12), but most of that is old: since 2000 it is 0.07 and 0.41 (standard error 0.14), and since 2005 the one thing that helps and can be told from noise is trading less.

So the changes help over the full length of both benches, less surely with the trees, and two things limit them. The new label has added nothing on the long bench since 2000: what speaks for it today is the ridge regression on the S&P 500. And these factors do not become a strategy: from the middle of 2021 on every long-short version loses money on the S&P 500. The rest of this page says where the gain comes from, how sure it is, and what did not work.

## 1. The two maps

Write `G` for the exposures of the day's stocks to the factors to hedge (market and beta by default), `D` for their specific variances, and `P` for the projection that removes `D^(-1/2) G`.

| | Formula | Function |
| :--- | :--- | :--- |
| label | `z = P D^(-1/2) r`: the return with the hedge factors taken out, in units of the stock's own risk | `hedged_labels` |
| portfolio of a score `s` | `w = D^(-1/2) P s`, resized to a forecast volatility of 10% a year | `hedged_portfolio_weights` |

`P` is symmetric, so `w'r = s'z`: what the portfolio earns is the covariance of the score with the label. A least-squares fit of `z` therefore maximises the profit of the portfolio for a given size of score, and `G'w = 0`: the portfolio has no exposure to the hedge factors. This is exact for the two maps. The functions also standardize and cut the scores and the labels and rescale the portfolio every day, which keeps the sign on nearly all days (the correlation of the two sides is 0.92 to 0.997 on the panels tried).

The two maps are those of a generalised least squares regression in which stocks move together only through the hedge factors. Kozak and Nagel (2023) show that the portfolios of a regression with the full covariance matrix span the stochastic discount factor when expected returns are linear in the characteristics, and that sorted portfolios in general do not. The market and beta are two of the 26 factors of the risk model, so the default goes part of the way: with the exposures and covariances of the S&P 500 panel, and expected returns linear in the characteristics, plain weights reach 0.42 to 0.46 of the attainable squared Sharpe ratio (two checks) and this portfolio 0.55, against 1 for the regression with the full covariance matrix. Taking every factor out of the portfolio is not a way to get there: it did harm (section 5), because the styles are where much of the expected return sits. Ledoit, Wolf and Zhao (2019) use the covariance matrix to sharpen the test of single anomalies. The pairing of a residual label with the matching residual portfolio is also used by Gehling (2026), a model description on the leaderboard of the Common Task Framework of Jensen, Kelly and Pedersen, which is not a refereed paper.

Resizing to a constant volatility follows Barroso and Santa-Clara (2015), with the forecast of the risk model in place of the portfolio's own past. Moreira and Muir (2017) scale by the inverse of the variance, which trades more.

**Slow trading.** A portfolio can be held as overlapping cohorts: every day's portfolio is formed with that day's forecasts and held for 21 days, and the book is the average of the last 21. Or it can move towards the newest portfolio by a share of the gap every day (`trade_rate`), after Garleanu and Pedersen (2013), who show that with trading costs it is best to trade part of the way. With 5% a day half of a new position is built after 14 days, the weights that prices moved are hardly traded back, and turnover falls by about 40%. The rate counts days of the returns, also when there is a new target only once a week or month, and a stock whose exchange is closed waits. Holding the cohorts longer is the other way to trade less, and since 2000 it did as well (section 4). Baldi-Lanfranchi (2024, a working paper) trades published factors the same way, each at its own rate, and reports higher Sharpe ratios after costs for the usual factor models, though for fewer than half of the single factors significantly. Jensen, Kelly, Malamud and Pedersen (forthcoming) make the related point for machine learning: forecasts made without a thought for costs lean on fleeting characteristics. Here the forecasts are left as they are and only the trading is slowed.

```python
from factorlab.factors.analysis import net_portfolio_returns
from factorlab.research import design_ladder, hedged_labels, hedged_portfolio_weights, walk_forward_combination
from factorlab.risk import FactorRiskModel

risk = FactorRiskModel(style_factors=styles, industry_col="industry", weight_col="mkt_cap", universe_col="in_universe").fit(panel)

labels = hedged_labels(panel["ret"], risk, horizon=21, lag=1, hedge=("market", "beta"), universe=panel["in_universe"])
score = walk_forward_combination(factors, panel["ret"], target=labels, horizon=21, lag=1, universe=panel["in_universe"])
weights = hedged_portfolio_weights(score, risk, hedge=("market", "beta"), target_vol=0.10)      # dates x assets
result = net_portfolio_returns(weights, panel["ret"], cost_bps=costs, borrow_bps=30, lag=1, trade_rate=0.05)

ladder = design_ladder({"return rank": old_score, "hedged label": score}, panel["ret"], risk, cost_bps=costs)
ladder.table        # Sharpe before and after costs, return, risk, turnover, exposure of 2 scores x 6 portfolios
ladder.steps        # a paired test for every step
```

- `target=` takes any label with any estimator. Pass the `horizon` and `lag` the label was made with: they decide which days a fit may see. A label of `hedged_labels` remembers them, and a fit that would see it too early is refused.
- `hedge` takes names of factors, or kinds: `("market", "beta", "industry")` also makes the portfolio neutral to every industry. `"all"` hedges every factor of the model.
- `transform` says what is done to the scores of a day first: standardized and cut at three standard deviations (the default, for the forecasts of a model), centred ranks (for raw factors with long tails), or nothing.
- `constant_risk_weights` resizes any table of weights, and `net_portfolio_returns` runs any table of weights through the cost accounting of `net_factor_returns`, with overlapping cohorts or a trade rate, a borrow fee and the gross exposure.
- `evaluate_factor_zoo(..., risk_model=risk)` tests single factors through the hedged portfolio instead of the quintile spread; `holding_bars=1, trade_rate=0.05` trades either of the two slowly.
- A date on which a factor named in `hedge` has no exposures yet (beta needs some months of returns) gets no label and no portfolio. A factor that comes with its kind is left out until it has some: write `("beta", "all")` to wait for beta.
- A risk model that knows the earnings calendar (`event_col`) should be fitted with the `horizon` of the label.
- The risk model has to fit the universe. On a simulated market of 80 stocks a model with 13 styles forecast more than twice the risk that came, and the resizing did harm; with 4 styles the forecast was right within 4%. `factorlab.risk.size_factor_structure` gives the number of factors a universe can carry.

## 2. The S&P 500, 2016 to 2026

```bash
python examples/hedged_learning_real_prices.py                      # builds the panel (15 minutes when cold)
python examples/hedged_learning_real_prices.py --offline            # simulated market, no network, half a minute
```

Members on each day, departed companies included; 132 factors as centred ranks; a ridge regression (penalty 1.0) refitted every month and boosted trees refitted every year, on past data only; scores traded one day after the close, held as 21-day overlapping cohorts except in the last portfolio, which trades 5% of the gap every day; costs per stock and day (median 2.7 bp one way) and 30 bp a year on the short side; 4 January 2016 to 11 December 2026, 2,752 days (the trees start two days later).

| Model | Label | Portfolio | Sharpe before costs | after costs | risk | turnover | exposure | after costs, first half | second half |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ridge | return rank | rank weights | -0.18 | -0.25 | 11.7% | 19x | 1.9x | -0.22 | -0.29 |
| ridge | return rank | constant risk | -0.09 | -0.20 | 11.5% | 29x | 2.7x | 0.01 | -0.41 |
| ridge | return rank | hedged | 0.08 | -0.05 | 11.7% | 35x | 3.3x | 0.36 | -0.49 |
| ridge | return rank | specific risk | 0.08 | -0.06 | 11.4% | 38x | 3.6x | 0.30 | -0.44 |
| ridge | return rank | score size | 0.12 | -0.01 | 11.5% | 36x | 3.4x | 0.32 | -0.37 |
| ridge | return rank | slow trading | 0.08 | -0.01 | 11.0% | 21x | 3.2x | 0.23 | -0.29 |
| ridge | hedged label | rank weights | 0.03 | -0.03 | 12.8% | 17x | 1.9x | 0.01 | -0.09 |
| ridge | hedged label | constant risk | 0.30 | 0.21 | 11.7% | 22x | 2.4x | 0.42 | -0.02 |
| ridge | hedged label | hedged | 0.33 | 0.24 | 11.7% | 24x | 2.5x | 0.56 | -0.12 |
| ridge | hedged label | specific risk | 0.34 | 0.24 | 11.5% | 26x | 2.7x | 0.58 | -0.12 |
| ridge | hedged label | score size | 0.36 | 0.26 | 11.6% | 25x | 2.5x | 0.59 | -0.10 |
| ridge | hedged label | slow trading | 0.31 | 0.25 | 11.3% | 14x | 2.4x | 0.51 | -0.05 |
| trees | return rank | rank weights | 0.19 | 0.10 | 9.3% | 20x | 1.8x | 0.32 | -0.09 |
| trees | return rank | constant risk | 0.31 | 0.18 | 10.9% | 33x | 2.9x | 0.58 | -0.19 |
| trees | return rank | hedged | 0.43 | 0.29 | 11.1% | 38x | 3.3x | 0.70 | -0.12 |
| trees | return rank | specific risk | 0.46 | 0.31 | 10.8% | 40x | 3.5x | 0.73 | -0.11 |
| trees | return rank | score size | 0.45 | 0.31 | 10.9% | 36x | 3.0x | 0.77 | -0.16 |
| trees | return rank | slow trading | 0.32 | 0.22 | 10.3% | 22x | 2.9x | 0.67 | -0.22 |
| trees | hedged label | rank weights | 0.22 | 0.13 | 9.4% | 18x | 1.8x | 0.32 | -0.04 |
| trees | hedged label | constant risk | 0.48 | 0.36 | 10.9% | 29x | 2.8x | 0.76 | -0.03 |
| trees | hedged label | hedged | 0.46 | 0.34 | 11.3% | 32x | 3.0x | 0.82 | -0.16 |
| trees | hedged label | specific risk | 0.50 | 0.37 | 11.1% | 34x | 3.2x | 0.83 | -0.11 |
| trees | hedged label | score size | 0.50 | 0.38 | 11.1% | 30x | 2.7x | 0.90 | -0.16 |
| trees | hedged label | slow trading | 0.41 | 0.33 | 10.7% | 19x | 2.6x | 0.82 | -0.18 |

The halves meet on 22 June 2021, the middle of the sample.

What each step adds to the Sharpe ratio after costs, with its standard error and p-value (paired test of Ledoit and Wolf 2008):

| Step | Ridge regression | Boosted trees |
| :--- | :--- | :--- |
| Constant risk, return rank | +0.06 (0.14, p 0.68) | +0.09 (0.13, p 0.50) |
| Constant risk, hedged label | +0.24 (0.15, p 0.10) | +0.23 (0.13, p 0.08) |
| Hedge in the portfolio, return rank | +0.14 (0.17, p 0.40) | +0.11 (0.13, p 0.40) |
| Hedge in the portfolio, hedged label | +0.03 (0.08, p 0.73) | -0.02 (0.09, p 0.82) |
| Sizing by specific risk, return rank | -0.01 (0.06, p 0.92) | +0.02 (0.06, p 0.73) |
| Sizing by specific risk, hedged label | +0.01 (0.04, p 0.83) | +0.03 (0.05, p 0.57) |
| Size of the scores in place of ranks, return rank | +0.05 (0.03, p 0.06) | 0.00 (0.05, p 0.99) |
| Size of the scores in place of ranks, hedged label | +0.02 (0.02, p 0.27) | +0.01 (0.04, p 0.76) |
| Slow trading, return rank | 0.00 (0.06, p 0.96) | -0.09 (0.07, p 0.18) |
| Slow trading, hedged label | -0.02 (0.06, p 0.74) | -0.06 (0.06, p 0.35) |
| Hedged label, at `rank weights` | +0.22 (0.15, p 0.13) | +0.03 (0.16, p 0.85) |
| Hedged label, at `constant risk` | +0.41 (0.18, p 0.03) | +0.18 (0.17, p 0.30) |
| Hedged label, at `hedged` | +0.29 (0.15, p 0.05) | +0.05 (0.14, p 0.73) |
| Hedged label, at `specific risk` | +0.30 (0.15, p 0.04) | +0.06 (0.14, p 0.68) |
| Hedged label, at `score size` | +0.28 (0.15, p 0.06) | +0.07 (0.14, p 0.62) |
| Hedged label, at `slow trading` | +0.26 (0.14, p 0.06) | +0.11 (0.14, p 0.44) |
| All together | +0.50 (0.24, p 0.04) | +0.23 (0.23, p 0.32) |

These are 34 tests. Three have a p-value below 0.05 and none is significant after a correction for their number (smallest Holm p-value 0.91, smallest Benjamini-Hochberg value 0.30). The table says where a gain may sit, not that it is proven.

- **The label is the largest step for the ridge regression**: +0.22 to +0.41 with the same portfolio. For the trees, which can learn by themselves to look past beta, it adds little (+0.03 to +0.18, none significant).
- **Constant risk adds more to a score trained on the hedged label** (+0.24 and +0.23) than to one trained on return ranks (+0.06 and +0.09).
- **Hedging the portfolio adds nothing that can be seen here** once the label is hedged, and neither does sizing by specific risk or the size of the scores.
- **Slow trading leaves the Sharpe ratio about where it is and saves about 40% of the turnover.** These stocks cost 2.7 bp a trade, so the saving is worth 0.3% to 0.4% a year and the older positions lose as much or more before costs. By these point estimates slow trading breaks even at 3 to 11 bp a trade, depending on the score; where trading is dearer it pays (section 4).
- **The profit is that of a few years.** The year 2020 alone brings 84% of the profit of the last ridge portfolio and nearly all of the trees'; without it all steps together are worth +0.29 for the ridge regression (standard error 0.24). All 24 portfolios lose money in 2016 and in the second half of the sample. There the last ridge portfolio is still ahead of the first (-0.05 against -0.29), the last portfolio of the trees is not (-0.18 against -0.09), and neither difference means anything (p 0.47 and 0.76). None of the Sharpe ratios in the table is significantly above zero: over eleven years the standard error of a Sharpe ratio is 0.3.

For an investor who only buys, the top fifth of each score against all members in equal amounts, both after costs, 21-day cohorts:

| Model | Label | Active return a year | Tracking error | Ratio | Turnover | Ratio, first half | second half |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| ridge | return rank | -0.6% | 7.6% | -0.08 | 11x | -0.05 | -0.11 |
| ridge | hedged label | +1.1% | 7.9% | 0.14 | 10x | 0.17 | 0.11 |
| trees | return rank | +0.9% | 6.2% | 0.14 | 12x | 0.45 | -0.06 |
| trees | hedged label | +1.6% | 6.6% | 0.25 | 11x | 0.47 | 0.11 |

The hedged label adds 0.22 to the ratio for the ridge regression (standard error 0.14, p 0.11) and 0.11 for the trees (standard error 0.17, p 0.53). With it the bought stocks stay ahead of the average member in the second half too, by 0.8% and 0.9% a year, which is far from significant.

## 3. Single factors through the hedged portfolio

The factor zoo test of the 132 catalogue factors with the quintile spread and with the hedged portfolio (`evaluate_factor_zoo(..., risk_model=risk)`), each held as cohorts for the holding period of the factor and traded slowly instead, on the same data, days and costs:

| | Quintile spread, cohorts | 5% a day | 2% a day | Hedged portfolio, cohorts | 5% a day | 2% a day |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean Sharpe ratio before costs | 0.03 | 0.04 | 0.04 | 0.11 | 0.12 | 0.13 |
| Factors with a profit before costs | 48% | 52% | 54% | 61% | 66% | 67% |
| Median turnover a year | 12x | 8x | 6x | 22x | 13x | 9x |
| Mean Sharpe ratio after costs (standard error 0.05) | -0.08 | -0.03 | -0.01 | -0.06 | 0.00 | 0.04 |
| Factors with a profit after costs | 32% | 41% | 44% | 44% | 51% | 55% |
| Significant alone after costs (t of 2 or more, expected direction) | 2 | 2 | 2 | 3 | 6 | 7 |
| Hold after the correction for the number of trials | 0 | 0 | 0 | 0 | 0 | 0 |

The hedge takes noise away from the average factor: before costs its mean Sharpe ratio is 0.08 higher (standard error 0.03, block bootstrap of the days). In overlapping cohorts the trading it needs costs as much as that is worth, and after costs 0.02 is left (0.03). Slow trading helps both kinds of portfolio, and the hedged one more because it trades more: after costs +0.06 at 5% a day and +0.10 at 2% (standard errors 0.01 and 0.02), against +0.05 and +0.06 for the quintile spread (0.01 and 0.02). At the same speed the hedge is worth +0.03 at 5% and +0.05 at 2% (0.03 each), which cannot be told from nothing, and no version has a mean that can be told from zero. Nothing is lost before costs, so for the average single factor the slower position is as good as the fresh one, which was not so for the scores of the two models in section 2.

About half of what the hedged portfolio gains before costs, and two thirds of its extra turnover, come from holding the risk constant and not from the hedge. That was measured from rank weights: a mean Sharpe ratio before costs of 0.03, 0.08 at constant risk and 0.12 hedged, with a median turnover of 5, 10 and 13 times a year.

The verdict of the zoo does not change: no factor holds in any of the six versions, although the correction was applied to two halves of 66 factors, which is more lenient than all 132 at once. What changes is which factors lead. Through the hedged portfolio at 2% a day they are measures of investment, research spending, profitability and quality (`expected_investment_growth` 0.92 after costs, `rd_cash_self_funding` 0.74, `cash_operating_profitability` 0.71, `operating_cash_roic_momentum` 0.67, `operating_profitability` 0.65), next to `overnight_intraday_vol_ratio` (0.72) and `rd_to_market` (0.61, against 0.85 through the quintile spread).

Choose one of the versions before looking. Testing every factor in all six multiplies the number of trials by six.

## 4. 195 portfolios of the Ken French library since 1966

Eleven years cannot settle a question about Sharpe ratios. The second bench is long: the daily returns of 195 portfolios from nine 5x5 double sorts of the Ken French library (size with book-to-market, operating profitability, investment, momentum, short-term and long-term reversal, each without its smallest fifth; book-to-market with operating profitability and investment; operating profitability with investment). The 30 features are the position of a portfolio in the sorts, its own past returns, and products of the two. The risk model is the library's, with ten styles. One cost of 10 bp for every trade, November 1966 to October 2026, 15,098 days; the model is a ridge regression (penalty 0.1) refitted every month. No script of the repository reproduces this section and the next.

| Label | Portfolio | Sharpe before costs | after costs | turnover | Step after costs | p |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| return rank | rank weights | 1.13 | 0.77 | 19x | | |
| return rank | constant risk | 1.72 | 1.15 | 62x | +0.38 | below 0.001 |
| return rank | hedged | 2.07 | 1.38 | 77x | +0.23 | 0.002 |
| return rank | specific risk | 2.08 | 1.35 | 80x | -0.03 | 0.148 |
| return rank | score size | 2.29 | 1.66 | 68x | +0.31 | below 0.001 |
| return rank | slow trading | 2.21 | 1.81 | 42x | +0.15 | below 0.001 |
| hedged label | rank weights | 1.19 | 0.80 | 19x | | |
| hedged label | constant risk | 1.87 | 1.25 | 66x | +0.45 | below 0.001 |
| hedged label | hedged | 2.11 | 1.41 | 79x | +0.15 | 0.020 |
| hedged label | specific risk | 2.11 | 1.36 | 82x | -0.05 | 0.020 |
| hedged label | score size | 2.35 | 1.74 | 66x | +0.38 | below 0.001 |
| hedged label | slow trading | 2.27 | 1.87 | 40x | +0.14 | below 0.001 |

The hedged label adds +0.03, +0.10, +0.03, +0.01, +0.08 and +0.07 at the six portfolios (p 0.40, 0.04, 0.51, 0.82, 0.04, 0.06), all of it before 2000, and all steps together +1.11 with a standard error of 0.12.

**The size of these numbers belongs to the last century.** After costs by decade:

| Label | Portfolio | from 1966 | 1970s | 1980s | 1990s | 2000s | 2010s | 2020s |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| return rank | rank weights | 2.78 | 2.65 | 1.24 | 1.54 | 0.48 | -0.45 | -0.05 |
| return rank | slow trading | 4.04 | 4.17 | 1.99 | 2.65 | 0.83 | 0.05 | 0.21 |
| hedged label | rank weights | 2.60 | 2.89 | 1.36 | 1.58 | 0.52 | -0.45 | -0.08 |
| hedged label | constant risk | 2.65 | 3.35 | 1.54 | 1.89 | 0.49 | -0.44 | -0.05 |
| hedged label | hedged | 2.87 | 3.52 | 1.59 | 2.12 | 0.66 | -0.22 | 0.09 |
| hedged label | specific risk | 2.96 | 3.49 | 1.46 | 2.03 | 0.62 | -0.34 | 0.02 |
| hedged label | score size | 3.61 | 4.31 | 1.90 | 2.84 | 0.65 | -0.23 | 0.07 |
| hedged label | slow trading | 3.61 | 4.31 | 2.16 | 2.91 | 0.80 | 0.07 | 0.23 |

And the steps for the hedged label, with standard errors, before and after the end of 2004:

| Step after costs | from 1966 | to 2004 | from 2005 |
| :--- | ---: | ---: | ---: |
| constant risk | +0.45 (0.08) | +0.52 (0.12) | -0.07 (0.10) |
| hedge in the portfolio | +0.15 (0.07) | +0.15 (0.08) | +0.18 (0.11) |
| specific risk | -0.05 (0.02) | -0.06 (0.03) | -0.10 (0.03) |
| score size | +0.38 (0.04) | +0.56 (0.07) | +0.06 (0.03) |
| slow trading | +0.14 (0.03) | +0.11 (0.05) | +0.24 (0.05) |
| the label, at `slow trading` | +0.07 (0.04) | +0.11 (0.06) | 0.00 (0.02) |
| all together, with the label | +1.11 (0.12) | +1.38 (0.18) | +0.30 (0.16) |

- **For the last two decades two steps can be told from noise.** Slow trading helps, and sizing by specific risk costs 0.10 (0.07 since 2000). The sizing stays on by default because it makes label and portfolio exact mirrors of each other and does no harm on single stocks (+0.01 and +0.03 on the S&P 500); `specific_risk=False` turns it off in both.
- **The hedged label has earned nothing here since 2000**: -0.03 to 0.00 at the six portfolios (standard errors 0.02 to 0.03). In the years of the S&P 500 test, where it gives the ridge regression +0.22 to +0.41, it is worth -0.06 to +0.04 on these portfolios. They are averages of many stocks with less spread in beta than single stocks have, which may be the reason or not.
- The first four steps together, from the plain portfolio to `specific risk`, are worth +0.72 (0.17) to 2004 and -0.01 (0.15) from 2005. From 2000 on all steps together take the Sharpe ratio from 0.07 to 0.41 (+0.34, standard error 0.14, p 0.01).
- **Slow trading alone gets a good part of it.** The plain rank weights traded at 5% a day go from 0.07 to 0.20 since 2000; the last portfolio of the ladder is 0.21 above that, with a standard error of 0.13 (p 0.10).
- What slow trading adds since 2005 is what it saves: 26 times the capital less in trades a year at 10 bp each is 2.6% a year, a quarter of the risk of the portfolio. The dearer the trading, the more it is worth.
- **It is the lower turnover that helps, not the way to get it.** Holding the cohorts for longer than 21 days does as well since 2000:

| Last portfolio of the ladder, held as | turnover | Sharpe after costs, from 1966 | from 2000 | from 2005 |
| :--- | ---: | ---: | ---: | ---: |
| cohorts of 21 days | 66x | 1.74 | 0.19 | -0.11 |
| cohorts of 42 days | 38x | 1.74 | 0.40 | 0.13 |
| cohorts of 63 days | 28x | 1.71 | 0.46 | 0.23 |
| cohorts of 126 days | 19x | 1.72 | 0.48 | 0.29 |
| 5% of the gap a day | 40x | 1.88 | 0.41 | 0.13 |
| 3% | 27x | 1.88 | 0.49 | 0.25 |
| 2% | 19x | 1.88 | 0.52 | 0.31 |
| 1% | 10x | 1.89 | 0.53 | 0.35 |

At the same turnover the two are within 0.04 of each other since 2000 (standard errors 0.03 to 0.05); over the full sample trading part of the way is better by 0.14 to 0.17 (0.03 to 0.04). These are prototype runs (section 5).
- Part of the gain of constant risk over the full sample comes from carrying more exposure in the calm and profitable decades: of the +0.59 of the first four steps, 0.32 is left when the comparison is made within each decade. With all six steps it is 0.88 of 1.11.
- These portfolios are not a strategy: a turnover of 40 to 80 times a year could not have been traded at 10 bp in the 1970s.

## 5. What was tried

The main variants that were run on the two benches while this module was designed, so that the reader can discount the tables above. The numbers are those of the prototypes, whose portfolios used the standardized scores of `score size` with 21-day cohorts, and differ a little from the final runs. None of them was chosen by its result on the S&P 500 alone, but the choices were made after seeing both benches.

| Variant | Outcome |
| :--- | :--- |
| Hedge: market and beta | chosen: best or tied on both benches |
| Hedge: market, beta and industries (S&P 500) | with labels to match, the same for the ridge regression (0.33 against 0.35) and worse for the trees (0.15 against 0.40) |
| Hedge: all 26 factors, styles included | destroys the gain on both benches: much of the expected return sits in the styles |
| No hedge, or the dollar only, with the rank of the hedged label (S&P 500) | 0.44 for the ridge regression with constant risk, the best single number on that bench; within the noise of the others |
| Ranks of the scores against standardized scores in the hedged portfolio | standardized is better: +0.31 and +0.38 on the long bench (standard error 0.03 and 0.04), +0.06 and +0.02 on the S&P 500 (0.03 and 0.02) |
| Cohorts of 10, 21, 42, 63 and 126 days, trade rates of 20%, 10%, 5%, 3%, 2% and 1% a day | the table in section 4. A rate of 10%, whose positions are as old on average as those of 21-day cohorts, gains nothing since 2005. On the S&P 500 all lie between 0.22 and 0.28 |
| The top fifth of the scores, bought only, at slower rates | better on the long bench (+0.06 at 5% a day, +0.15 at 2%), worse on the S&P 500 (-0.07 to -0.13, standard errors 0.04 to 0.12) |
| Penalty of the ridge regression 0.1, 1 and 10 | the gain of the first four steps is the same: +0.58, +0.59 and +0.57 on the S&P 500 |
| Label in units of own risk, or not | no difference (0.35 against 0.33 on the S&P 500, 2.22 against 2.21 before costs on the long bench) |
| Label scaled by own risk without a hedge | no gain: it is the hedge that helps, not the scale |
| Labels not standardized day by day (S&P 500) | no difference (0.34 against 0.31) |
| Generalised least squares on daily moments with a prior on the largest Sharpe ratio (Kozak, Nagel and Santosh 2020), reverse regression for the horizon (Hodrick 1992) | no better than the ridge regression with the same portfolio |
| Averaging those models with weights from their predictive likelihood | the likelihood rewards models that describe risk better, not models that forecast returns better; no gain |
| Hedging and sizing the whole book again every day, instead of only the new portfolio | worse after costs: by 0.07 to 0.13 on the long bench (standard error 0.02) and by 0.01 to 0.07 on the S&P 500 (standard error 0.04); the realised volatility varies less from quarter to quarter, the turnover is higher by 13% to 28% |
| Training on the last 2, 5 or 10 years | worse than all history on the long bench (0.18, 0.35 and 0.50 against 0.73 after costs, for the quintile spread of a model of return ranks), no order on the S&P 500 |
| Ridge regression first, boosted trees on what it leaves over | no better than the plain average of the two models |
| Bayesian state-space filter for the premium of each factor (after Alti, Johnson and Titman 2026), on 153 published factors for the US and 139 for the world without the US | forecasts of the right size (slope 0.76 for the US and 1.04 for the world without the US, against 0.65 and 0.69 for the past mean), but a portfolio weighted by them earns a lower Sharpe ratio than one weighted by the past mean |

## 6. Limits

- Eleven years of one market. All steps together have a p-value of 0.04 for the ridge regression on the S&P 500 and of 0.32 for the trees, before any correction for the variants in section 5. The long bench settles that the steps earned a great deal before 2005 and leaves open how much of that is left, the lower turnover apart. The case for the hedged label is the ridge regression on the S&P 500 and the long bench before 2000; the trees and the long bench since 2000 do not add to it.
- The result moves with details that should not matter. In the first version the labels of 2013 were made before beta could be measured and were only hedged against the market. Leaving them out lowered the fourth portfolio of the ridge regression from 0.31 to 0.26 on the same data.
- The rate of 5% a day was not tuned, but it was chosen after seeing that rates from 1% to 5% do about the same. A slower rate and a longer hold do better since 2005 on the long bench, and nothing here says which one will be right.
- Trading 5% of the gap every day means many small orders. That suits costs that are proportional to the trade. An account that pays a minimum commission per order should trade less often instead of a little every day.
- A book that trades part of the way is neither exactly hedged nor exactly at its target risk: it carries what is left of older portfolios, as cohorts do.
- The portfolios need leverage: 2.4 to 3.6 times the capital on the S&P 500, long and short together, for 10% of risk a year, and 5 to 7 times on the long bench, whose portfolios are diversified already. Financing beyond the borrow fee is not charged.
- Constant risk means trading when risk changes, and more exposure in calm markets: turnover rises from 17 to 22 times a year on the S&P 500 with the ridge regression and the hedged label, and from 19 to 66 times on the long bench.
- An investor who only buys gets the label but not the portfolio: the last table of section 2.

## References

- Alti, A., Johnson, T. L., and Titman, S. (2026). The performance of characteristic-sorted portfolios: evaluating the past and predicting the future. *Journal of Financial and Quantitative Analysis*, forthcoming (version of August 2026).
- Baldi-Lanfranchi, F. (2024). Transaction-cost-aware factors. Working paper, EPFL and Swiss Finance Institute (version of 17 May 2024). Not refereed.
- Barroso, P., and Santa-Clara, P. (2015). Momentum has its moments. *Journal of Financial Economics* 116(1), 111-120.
- Garleanu, N., and Pedersen, L. H. (2013). Dynamic trading with predictable returns and transaction costs. *Journal of Finance* 68(6), 2309-2340.
- Gehling, F. (2026). Residual Books (LightGBM). Model description, Common Task Framework, jkpfactors.com. Not refereed.
- Hodrick, R. (1992). Dividend yields and expected stock returns: alternative procedures for inference and measurement. *Review of Financial Studies* 5(3), 357-386.
- Jensen, T. I., Kelly, B., Malamud, S., and Pedersen, L. H. Machine learning and the implementable efficient frontier. *Review of Financial Studies*, forthcoming (announced December 2025).
- Kozak, S., and Nagel, S. (2023). When do cross-sectional asset pricing factors span the stochastic discount factor? NBER Working Paper 31275.
- Kozak, S., Nagel, S., and Santosh, S. (2020). Shrinking the cross-section. *Journal of Financial Economics* 135(2), 271-292.
- Ledoit, O., and Wolf, M. (2008). Robust performance hypothesis testing with the Sharpe ratio. *Journal of Empirical Finance* 15(5), 850-859.
- Ledoit, O., Wolf, M., and Zhao, Z. (2019). Efficient sorting: a more powerful test for cross-sectional anomalies. *Journal of Financial Econometrics* 17(4), 645-686.
- Moreira, A., and Muir, T. (2017). Volatility-managed portfolios. *Journal of Finance* 72(4), 1611-1644.
