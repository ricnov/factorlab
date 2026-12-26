# Teach the model what the portfolio earns

A model that ranks stocks is trained on one thing and paid for another. The usual label is the rank of the stock's return over the next month; the usual portfolio buys the top fifth and sells the bottom fifth. On a day when the market moves by 3% the label is mostly a statement about beta, and in a crisis the same portfolio carries two or three times its normal risk. `factorlab.research.hedged_learning` puts label and portfolio on the same footing, with the exposures and risks of the library's own factor risk model, and measures which part of the change is worth something.

On the S&P 500 from 2016 to 2026 the same ridge regression on the same 132 factors has a Sharpe ratio after costs of -0.25 when it is trained and traded the usual way, and of 0.24 with the changes (difference 0.50, standard error 0.25). For boosted trees it is 0.12 and 0.36 (difference 0.24, standard error 0.24). On 195 portfolios of the Ken French library since 1966 it is 0.77 and 1.36 (difference 0.59, standard error 0.11). So the changes help, on both benches and with both models, but they do not turn these factors into a strategy: since June 2021 every version loses money on the S&P 500. The rest of this page says where the gain comes from, how sure it is, and what did not work.

## 1. The two maps

Write `G` for the exposures of the day's stocks to the factors to hedge (market and beta by default), `D` for their specific variances, and `P` for the projection that removes `D^(-1/2) G`.

| | Formula | Function |
| :--- | :--- | :--- |
| label | `z = P D^(-1/2) r`: the return with the hedge factors taken out, in units of the stock's own risk | `hedged_labels` |
| portfolio of a score `s` | `w = D^(-1/2) P s`, resized to a forecast volatility of 10% a year | `hedged_portfolio_weights` |

Every day's portfolio is hedged and sized with that day's forecasts and then held for the holding period. The book is the average of the portfolios of the last 21 days (overlapping cohorts), so its own forecast risk follows a jump in volatility with a delay, and a small exposure to the hedge factors builds up as betas move. Section 5 has the test of the alternative, sizing the whole book again every day: it costs more than it is worth.

`P` is symmetric, so `w'r = s'z`: what the portfolio earns is exactly the covariance of the score with the label. A least-squares fit of `z` therefore maximises the profit of the portfolio for a given size of score, and `G'w = 0`: the portfolio has no exposure to the hedge factors. The two maps are the two halves of a generalised least squares regression. Kozak and Nagel (2023) show that portfolios built this way span the stochastic discount factor when expected returns are linear in the characteristics, and that sorted portfolios in general do not; Ledoit, Wolf and Zhao (2019) use the covariance matrix to sharpen the test of single anomalies. The pairing of a residual label with the matching residual portfolio is also used by Gehling (2026), a model description on the leaderboard of the Common Task Framework of Jensen, Kelly and Pedersen, which is not a refereed paper.

```python
from factorlab.research import design_ladder, hedged_labels, hedged_portfolio_weights, walk_forward_combination
from factorlab.risk import FactorRiskModel

risk = FactorRiskModel(style_factors=styles, industry_col="industry", weight_col="mkt_cap", universe_col="in_universe").fit(panel)

labels = hedged_labels(panel["ret"], risk, horizon=21, lag=1, hedge=("market", "beta"), universe=panel["in_universe"])
score = walk_forward_combination(factors, panel["ret"], target=labels, horizon=21, lag=1, universe=panel["in_universe"])
weights = hedged_portfolio_weights(score, risk, hedge=("market", "beta"), target_vol=0.10)      # dates x assets

ladder = design_ladder({"return rank": old_score, "hedged label": score}, panel["ret"], risk, cost_bps=costs)
ladder.table        # Sharpe before and after costs, return, risk, turnover, exposure of 2 scores x 4 portfolios
ladder.steps        # a paired test for every step
```

- `target=` takes any label with any estimator. Pass the `horizon` and `lag` the label was made with: they decide which days a fit may see.
- `hedge` takes names of factors, or kinds: `("market", "beta", "industry")` also makes the portfolio neutral to every industry. `"all"` hedges every factor of the model.
- `constant_risk_weights` resizes any table of weights, and `net_portfolio_returns` runs any table of weights through the cost accounting of `net_factor_returns`, with overlapping cohorts, a borrow fee and the gross exposure.
- `evaluate_factor_zoo(..., risk_model=risk)` tests single factors through the hedged portfolio instead of the quintile spread.
- A date on which a factor to hedge has no exposures yet (beta needs a year of returns) gets no label and no portfolio. A risk model that knows the earnings calendar (`event_col`) should be fitted with the `horizon` of the label.
- The risk model has to fit the universe. On a simulated market of 80 stocks a model with 13 styles forecast more than twice the risk that came, and the resizing did harm; with 4 styles the forecast was right within 4%. `factorlab.risk.size_factor_structure` gives the number of factors a universe can carry.

## 2. The S&P 500, 2016 to 2026

```bash
python examples/hedged_learning_real_prices.py                      # builds the panel (15 minutes when cold)
python examples/hedged_learning_real_prices.py --offline            # simulated market, no network, half a minute
```

Members on each day, departed companies included; 132 factors as centred ranks; a ridge regression refitted every month and boosted trees refitted every year, on past data only; 21-day overlapping cohorts traded one day after the score; costs per stock and day (median 2.7 bp one way) and 30 bp a year on the short side; 4 January 2016 to 11 December 2026, 2,752 days.

| Model | Label | Portfolio | Sharpe before costs | after costs | risk | turnover | exposure | after costs, to June 2021 | from June 2021 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ridge | return rank | rank weights | -0.18 | -0.25 | 11.7% | 19x | 1.9x | -0.22 | -0.29 |
| ridge | return rank | constant risk | -0.09 | -0.20 | 11.6% | 29x | 2.7x | 0.01 | -0.41 |
| ridge | return rank | hedged | 0.08 | -0.06 | 11.7% | 35x | 3.3x | 0.36 | -0.49 |
| ridge | return rank | specific risk | 0.08 | -0.06 | 11.4% | 38x | 3.6x | 0.30 | -0.45 |
| ridge | hedged label | rank weights | 0.03 | -0.04 | 12.8% | 17x | 1.9x | 0.01 | -0.09 |
| ridge | hedged label | constant risk | 0.29 | 0.21 | 11.7% | 22x | 2.4x | 0.42 | -0.02 |
| ridge | hedged label | hedged | 0.33 | 0.23 | 11.7% | 24x | 2.5x | 0.56 | -0.13 |
| ridge | hedged label | specific risk | 0.34 | 0.24 | 11.5% | 26x | 2.7x | 0.58 | -0.12 |
| trees | return rank | rank weights | 0.21 | 0.12 | 9.5% | 20x | 1.8x | 0.33 | -0.07 |
| trees | return rank | constant risk | 0.32 | 0.19 | 11.0% | 32x | 2.8x | 0.57 | -0.17 |
| trees | return rank | hedged | 0.42 | 0.27 | 11.1% | 37x | 3.3x | 0.66 | -0.11 |
| trees | return rank | specific risk | 0.44 | 0.29 | 10.8% | 39x | 3.5x | 0.66 | -0.09 |
| trees | hedged label | rank weights | 0.19 | 0.10 | 9.3% | 18x | 1.8x | 0.32 | -0.10 |
| trees | hedged label | constant risk | 0.47 | 0.36 | 10.9% | 29x | 2.7x | 0.81 | -0.09 |
| trees | hedged label | hedged | 0.46 | 0.34 | 11.2% | 31x | 2.9x | 0.82 | -0.16 |
| trees | hedged label | specific risk | 0.49 | 0.36 | 11.0% | 33x | 3.1x | 0.82 | -0.12 |

What each step adds to the Sharpe ratio after costs, with its standard error and p-value (paired test of Ledoit and Wolf 2008):

| Step | Ridge regression | Boosted trees |
| :--- | :--- | :--- |
| Constant risk, return rank | +0.06 (0.14, p 0.68) | +0.08 (0.13, p 0.55) |
| Constant risk, hedged label | +0.24 (0.15, p 0.10) | +0.26 (0.13, p 0.04) |
| Hedge in the portfolio, return rank | +0.14 (0.17, p 0.40) | +0.08 (0.12, p 0.51) |
| Hedge in the portfolio, hedged label | +0.03 (0.08, p 0.73) | -0.02 (0.08, p 0.85) |
| Sizing by specific risk, return rank | -0.01 (0.06, p 0.93) | +0.01 (0.06, p 0.85) |
| Sizing by specific risk, hedged label | +0.01 (0.04, p 0.81) | +0.02 (0.05, p 0.72) |
| Hedged label, rank weights | +0.22 (0.15, p 0.13) | -0.02 (0.16, p 0.90) |
| Hedged label, constant risk | +0.40 (0.18, p 0.03) | +0.16 (0.17, p 0.33) |
| Hedged label, hedged portfolio | +0.29 (0.15, p 0.05) | +0.07 (0.14, p 0.63) |
| Hedged label, sized by specific risk | +0.30 (0.15, p 0.04) | +0.07 (0.14, p 0.60) |
| All together | +0.50 (0.25, p 0.05) | +0.24 (0.24, p 0.30) |

- **The label is the largest step for the ridge regression**: +0.22 to +0.40 with the same portfolio. For the trees, which can learn by themselves to look past beta, it adds little (-0.02 to +0.16, none significant).
- **Constant risk helps a score trained on the hedged label** (+0.24 and +0.26) and hardly helps one trained on return ranks.
- **Hedging the portfolio adds nothing that can be seen here** once the label is hedged, and neither does sizing by specific risk.
- **All of the profit comes before June 2021.** After that every one of the sixteen portfolios loses money after costs. The two changes make a bad score less bad, they do not make the 132 factors profitable: none of the Sharpe ratios in the table is significantly above zero.

For an investor who only buys, the top fifth of each score against all members in equal amounts, both after costs:

| Model | Label | Active return a year | Tracking error | Ratio | Turnover |
| :--- | :--- | ---: | ---: | ---: | ---: |
| ridge | return rank | -0.6% | 7.6% | -0.08 | 11x |
| ridge | hedged label | +1.1% | 7.9% | 0.14 | 10x |
| trees | return rank | +1.1% | 6.3% | 0.18 | 12x |
| trees | hedged label | +1.7% | 6.4% | 0.26 | 11x |

The hedged label adds 0.22 to the ratio for the ridge regression (standard error 0.14, p 0.11) and 0.09 for the trees (standard error 0.16, p 0.59).

## 3. Single factors through the hedged portfolio

The factor zoo test of the 132 catalogue factors, once with the quintile spread and once with the hedged portfolio (`evaluate_factor_zoo(..., risk_model=risk)`), on the same data, days and costs:

| | Quintile spread | Hedged portfolio |
| :--- | ---: | ---: |
| Mean Sharpe ratio before costs | 0.03 | 0.11 |
| Factors with a profit before costs | 48% | 61% |
| Median turnover a year | 12x | 22x |
| Mean Sharpe ratio after costs | -0.08 | -0.06 |
| Factors with a profit after costs | 32% | 44% |
| Significant alone after costs (t of 2 or more, expected direction) | 2 | 3 |
| Hold after the correction for 132 trials | 0 | 0 |

The gain before costs is 0.08 with a standard error of 0.03 (block bootstrap of the days), after costs 0.02 with a standard error of 0.03: the hedge takes noise away from the average factor, and the trading it needs costs as much as that is worth. The verdict of the zoo does not change, no factor holds. What changes is which factors lead. The first ten through the hedged portfolio are measures of investment, research spending, profitability and quality (`expected_investment_growth` 0.79 after costs, `rd_cash_self_funding` 0.69, `cash_operating_profitability` 0.62, `operating_profitability` 0.58), next to `overnight_intraday_vol_ratio` (0.73) and `rd_to_market` (0.52, down from 0.77). Accounts change slowly, so their hedged portfolios are cheap to hold.

Choose one of the two portfolios before looking. Testing every factor both ways doubles the number of trials.

## 4. 195 portfolios of the Ken French library since 1966

Eleven years cannot settle a question about Sharpe ratios. The second bench is long: the daily returns of 195 portfolios from nine 5x5 double sorts of the Ken French library (size with book-to-market, operating profitability, investment, momentum, short-term and long-term reversal; book-to-market with operating profitability and investment; operating profitability with investment), without the smallest fifth of companies. The 30 features are the position of a portfolio in the sorts, its own past returns, and products of the two. The risk model is the library's, with ten styles. One cost of 10 bp for every trade, November 1966 to October 2026, 15,098 days; the model is a ridge regression refitted every month.

| Label | Portfolio | Sharpe before costs | after costs | turnover | Step after costs | p |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| return rank | rank weights | 1.13 | 0.77 | 19x | | |
| return rank | constant risk | 1.72 | 1.15 | 62x | +0.38 | below 0.001 |
| return rank | hedged | 2.07 | 1.38 | 77x | +0.23 | 0.002 |
| return rank | specific risk | 2.08 | 1.35 | 80x | -0.03 | 0.148 |
| hedged label | rank weights | 1.19 | 0.80 | 19x | | |
| hedged label | constant risk | 1.87 | 1.25 | 66x | +0.45 | below 0.001 |
| hedged label | hedged | 2.11 | 1.41 | 79x | +0.15 | 0.020 |
| hedged label | specific risk | 2.11 | 1.36 | 82x | -0.05 | 0.020 |

The hedged label adds +0.03, +0.10, +0.03 and +0.01 at the four portfolios (p 0.40, 0.04, 0.51, 0.82), and all steps together +0.59 with a standard error of 0.11. On this bench the work is done by constant risk and by the hedge of the portfolio; on the S&P 500 it is done by the label and constant risk. The two halves are partly substitutes: a hedged portfolio does not pay for the market bets of a badly trained score. Sizing by specific risk lowers the result a little on both labels, and costs turnover.

After costs by decade:

| Label | Portfolio | from 1966 | 1970s | 1980s | 1990s | 2000s | 2010s | 2020s |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| return rank | rank weights | 2.78 | 2.65 | 1.24 | 1.54 | 0.48 | -0.45 | -0.05 |
| return rank | constant risk | 2.54 | 2.85 | 1.37 | 1.82 | 0.52 | -0.40 | 0.00 |
| return rank | hedged | 3.05 | 3.29 | 1.53 | 2.02 | 0.71 | -0.19 | 0.08 |
| hedged label | constant risk | 2.65 | 3.35 | 1.54 | 1.89 | 0.49 | -0.44 | -0.05 |
| hedged label | hedged | 2.87 | 3.52 | 1.59 | 2.12 | 0.66 | -0.22 | 0.09 |
| hedged label | specific risk | 2.96 | 3.49 | 1.46 | 2.03 | 0.62 | -0.34 | 0.02 |

Two warnings. These portfolios are not a strategy: most of the profit is made before 2005, all eight portfolios lose money in the 2010s, and a turnover of 60 to 80 times a year could not have been traded at 10 bp in the 1970s. And part of the gain of constant risk over the full sample comes from carrying more exposure in the calm and profitable decades: within a decade its gain is smaller. The whole ladder still beats its first rung in every one of the seven decades.

## 5. What was tried

Every variant that was run on the two benches while this module was designed, so that the reader can discount the tables above. The numbers are those of the prototypes and differ a little from the final runs. None of them was chosen by its result on the S&P 500 alone.

| Variant | Outcome |
| :--- | :--- |
| Hedge: market and beta | chosen: best or tied on both benches |
| Hedge: market, beta and industries (S&P 500) | the same with labels to match (0.33 against 0.35); a doubtful choice, not settled |
| Hedge: all 26 factors, styles included | destroys the gain on both benches: much of the expected return sits in the styles |
| Label in units of own risk, or not | no difference (0.35 against 0.33 on the S&P 500, 2.22 against 2.21 before costs on the long bench) |
| Label scaled by own risk without a hedge | no gain: it is the hedge that helps, not the scale |
| Generalised least squares on daily moments with a prior on the largest Sharpe ratio (Kozak, Nagel and Santosh 2020), reverse regression for the horizon (Hodrick 1992) | no better than the ridge regression with the same portfolio |
| Averaging those models with weights from their predictive likelihood | the likelihood rewards models that describe risk better, not models that forecast returns better; no gain |
| Hedging and sizing the whole book again every day, instead of only the new portfolio | worse after costs: by 0.07 to 0.13 on the long bench (standard error 0.02) and by 0.01 to 0.07 on the S&P 500 (standard error 0.04); the realised volatility varies less from quarter to quarter, the turnover is higher by 13% to 28% |
| Training on the last 2, 5 or 10 years | worse than all history on the long bench (0.42, 0.63 and 0.77 against 1.10), no order on the S&P 500 |
| Ridge regression first, boosted trees on what it leaves over | no better than the plain average of the two models |
| Bayesian state-space filter for the premium of each factor (after Alti, Johnson and Titman 2026), on 153 published factors | forecasts of the right size (slope 0.76 for the US and 1.04 for the world without the US, against 0.65 and 0.69 for the past mean), but a portfolio weighted by them earns a lower Sharpe ratio than one weighted by the past mean |

## 6. Limits

- Eleven years of one market. All steps together have a p-value of 0.05 for the ridge regression on the S&P 500 and of 0.30 for the trees, before any correction for the variants in section 5, and a Sharpe ratio over eleven years has itself a standard error of 0.3. The case for the method is the long bench and the equal signs, not the size of one number.
- The result moves with details that should not matter. In the first version the labels of 2013 were made before beta could be measured and were only hedged against the market. Leaving them out lowered the last portfolio of the ridge regression from 0.31 to 0.26 on the same data.
- The portfolios need leverage: 2.4 to 3.6 times the capital on the S&P 500, long and short together, for 10% of risk a year, and up to 7 times on the long bench, whose portfolios are diversified already. Financing beyond the borrow fee is not charged.
- Constant risk means trading when risk changes, and more exposure in calm markets: turnover rises from 17 to 22 times a year on the S&P 500 with the ridge regression and the hedged label, and from 19 to 66 times on the long bench.
- An investor who only buys gets the label but not the portfolio: the last table of section 2.

## References

- Alti, A., Johnson, T. L., and Titman, S. (2026). The performance of characteristic-sorted portfolios: evaluating the past and predicting the future. *Journal of Financial and Quantitative Analysis*, forthcoming (version of August 2026).
- Barroso, P., and Santa-Clara, P. (2015). Momentum has its moments. *Journal of Financial Economics* 116(1), 111-120.
- Gehling, F. (2026). Residual Books (LightGBM). Model description, Common Task Framework, jkpfactors.com. Not refereed.
- Hodrick, R. (1992). Dividend yields and expected stock returns: alternative procedures for inference and measurement. *Review of Financial Studies* 5(3), 357-386.
- Kozak, S., and Nagel, S. (2023). When do cross-sectional asset pricing factors span the stochastic discount factor? NBER Working Paper 31275.
- Kozak, S., Nagel, S., and Santosh, S. (2020). Shrinking the cross-section. *Journal of Financial Economics* 135(2), 271-292.
- Ledoit, O., and Wolf, M. (2008). Robust performance hypothesis testing with the Sharpe ratio. *Journal of Empirical Finance* 15(5), 850-859.
- Ledoit, O., Wolf, M., and Zhao, Z. (2019). Efficient sorting: a more powerful test for cross-sectional anomalies. *Journal of Financial Econometrics* 17(4), 645-686.
- Moreira, A., and Muir, T. (2017). Volatility-managed portfolios. *Journal of Finance* 72(4), 1611-1644.
