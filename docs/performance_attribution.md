# Where the return came from, and how much risk it deserves

`attribute_performance` splits the return of a history of positions into factors, stock picking and trading, with errors. `factorlab.analytics.capital` answers what comes next: how much risk such a strategy deserves, how deep it will fall, and how small an account may be. Both follow chapters 13 and 14 of Paleologo (2025) and chapters 8 to 10 of Paleologo (2021), with corrections noted below.

## 1. The split

```python
from factorlab.analytics import attribute_performance, drifted_weights

weights = drifted_weights(monthly_targets, returns)                 # weights at every close between two trades
result = attribute_performance(weights, model, returns, benchmark=index_weights, portfolio_returns=net_active_returns)
result.summary()          # total, market, industries, styles, specific, trading: return, volatility, t, error of the split
result.factor_table()     # by factor: mean exposure, return, and how much of it was held or timed
result.skill_table()      # the specific return as selection, sizing and timing
```

`model` is a fitted `FactorRiskModel`. For every day, with the exposures known at the close before:

    return of the portfolio = exposures x factor returns + specific return + trading

The parts add up exactly. Four things are reported that the plain sum leaves open.

- **The error of the split.** Factor returns are estimates. A part of the specific return ends up in the factors and back, with standard error `sqrt(b' P D P' b)` per day (`b` the exposures, `P` the factor portfolios of the regression, `D` the specific variances). A specific return within two of these errors of zero cannot be told from factor return even after the fact.
- **Luck.** `std_error` and `t_stat` are about the mean over time (Newey-West). This is a different and larger uncertainty, and it is the one that says whether there was skill.
- **The order of credit.** Factors move together. The nested split goes through market, industries, countries and styles: each group takes all that its factors explain of what is left, and passes on a rest that is uncorrelated with it.
- **The kind of skill.** `skill_table` writes the specific return, without a rest, as *selection* (being on the right side) times breadth, *sizing* (being large when right) and *timing* (more risk on the days that pay). `needed_years` says how long a record with this information ratio has to be for a t-statistic of two. Days in cash count in the returns and ratios of this table; days on which too few stocks traded for a regression are booked as *uncovered*.

**Results that are booked elsewhere**, such as those of an account with funds, currencies and fees, are divided one day at a time: `factor_day(model, day)` is what the model says about the returns of that day, `split_day` divides the return of some positions with it, and `link_parts` adds up the parts of many days so that they give the growth of the portfolio, or its difference to a reference, without a rest. This is the linking of Frongello (2002) with the roles of portfolio and reference exchanged; both add up, the totals of single parts differ. The daily report of the private account is built on them ([Where the result comes from](private_account.md#where-the-result-comes-from)).

With a benchmark all of this is about the active weights, and the specific return is divided into the names that are held and those that are not.

**Example.** The 20 stocks of the S&P 500 with the highest momentum, equal weights, renewed monthly, 2016 to 2026: the specific return is +0.6% a year with a standard error of 1.9%. The errors of the split were checked on simulated markets, where the 95% intervals hold the true factor and specific returns about 95% of the time (`tests/test_performance_attribution.py`).

## 2. How much risk, how deep, how small

```python
from factorlab.analytics import growth_optimal_volatility, drawdown_odds, drawdown_control_exposure, smallest_account

growth_optimal_volatility(sharpe=0.4, years=12)        # 0.21 a year, not 0.40
drawdown_odds(sharpe=0.5, volatility=0.18, years=10)
smallest_account(orders_per_year=24, fee=3.5, information_ratio=0.3, tracking_error=0.10)     # 3,360
```

**How much.** Wealth grows fastest when the volatility equals the Sharpe ratio, and the growth is gone at twice that. The Sharpe ratio is an estimate, and growth is linear in it, so the best volatility is the posterior mean: with a prior of 0 and a standard deviation of 0.3, a Sharpe ratio of 0.4 over twelve years deserves a volatility of 0.21, and taking 0.4 at its word has an expected growth of nearly zero.

**How deep.** A strategy with a Sharpe ratio of 0.5 and a volatility of 18% that works exactly as assumed:

| Fall from the peak | Probability within 5 years | within 10 years | Mean time until it happens |
| ---: | ---: | ---: | ---: |
| 10% | 100% | 100% | 0.5 years |
| 20% | 88% | 99% | 2.6 years |
| 30% | 44% | 72% | 8 years |
| 40% | 15% | 33% | 22 years |
| 50% | 4% | 12% | 62 years |

Look at this table before the start. A fall of 30% within ten years is what such a strategy does, and no evidence that it has stopped working. Real returns have volatile spells, in which falls are deeper.

**Drawdown limits.** `drawdown_control_exposure` is the rule of Grossman and Zhou (1993). On the US market from 1926 to 2026 it kept the largest loss at its limit of 20% (30%), against 39% (54%) for a constant exposure of the same average, and growth changed by -0.06% (-0.10%) a year with a standard error of 0.4% to 0.7%, before costs. A plain stop at 20% with a return after 63 days did not hold: the largest loss was 71%. In an account that pays a fee an order and tax on gains, a lower constant exposure is usually the better way to fall less.

**Stops on single stocks.** Tested on lists of 20 S&P 500 stocks, 2013 to 2026: selling a stock that has fallen by its own half-year volatility is no better than selling another stock of the list on the same day (+0.02% per half-year, t 0.1), and 0.4% worse than holding it (t -1.9).

**How small.** `smallest_account` is the capital at which the fixed fees of a year eat what the picks add over an index fund.

## 3. Differences from the books

- The error of the split is given for any regression weights, and the credit between correlated factors for groups in order.
- The nested split leaves out the directions in which the regression of the day cannot return anything. Industries and countries add up to the market, so their weighted sum is zero by construction, with weights that move with the market values. A covariance estimated over months has a sliver of variance there, and dividing by it gave single groups coefficients of 10 to 40 on some days.
- Sizing and timing are covariances that complete the sum. The simulation of a second portfolio with equal sizes (Paleologo 2021, section 8.2) leaves a rest.
- The hit-rate formula of Paleologo (2021), section 8.2.2, lacks a factor of 0.8 in the main text (its appendix has it): 51% right on 70 independent stocks a day is an information ratio of 2.1, not 2.6.
- The formula for the Grossman-Zhou exposure in a note of Paleologo (2021), chapter 9, is printed upside down; the version here is the one of the paper and of Paleologo (2025).

## References

- Broadie, M., Glasserman, P. & Kou, S. G. (1999). Connecting discrete and continuous path-dependent options. *Finance and Stochastics*, 3(1), 55-82.
- Frongello, A. S. B. (2002). Attribution linking: proofed and clarified. *Journal of Performance Measurement*, 7(1), 54-67.
- Grossman, S. J. & Zhou, Z. (1993). Optimal investment strategies for controlling drawdowns. *Mathematical Finance*, 3(3), 241-276.
- Paleologo, G. A. (2021). *Advanced Portfolio Management*. Wiley. Chapters 8 to 10.
- Paleologo, G. A. (2025). *The Elements of Quantitative Investing*. Wiley. Chapters 13 and 14.
- Taylor, H. M. (1975). A stopped Brownian motion formula. *Annals of Probability*, 3(2), 234-246.
