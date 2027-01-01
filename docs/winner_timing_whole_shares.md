# The winner, the calendar and whole shares

Three additions of December 2026 for the step between a backtest and an account. Each answers a question the library could not answer before:

1. What is the strategy I picked as the best of many really worth? (`factorlab.research.selection_inference`)
2. How much of a track record is the day of the month on which the portfolio happens to be rebalanced? (`factorlab.research.rebalance_timing`)
3. Which whole shares should a small account hold, when one share is several percent of it and every order costs the broker's minimum commission? (`factorlab.portfolio.construction.whole_shares`)

All figures on real data come from the point-in-time S&P 500 panel of `examples/equity_factor_zoo_real_prices.py` and `examples/factor_risk_model_real_prices.py` (prices from Yahoo, Tiingo and Massive, fundamentals from the SEC). The remaining survivorship of that panel is described in `docs/equity_factor_zoo.md`.

## 1. Inference on the winner

The corrections the library already had ask whether the best of many trials beats zero, given how many were tried (the Deflated Sharpe Ratio, Romano-Wolf), or shrink every trial by what the whole set shows (`empirical_bayes_sharpe`). Neither gives an estimate and a confidence interval for the one trial that was picked. `winner_inference` does, after Andrews, Kitagawa and McCloskey (2024).

**The idea.** The correction depends on the race actually run. A winner far ahead of the runner-up would have won in almost any sample, so its estimate is hardly biased. A winner in a pack won partly because its error was the largest, and the data say little about its true value. With estimates `X ~ N(mu, Sigma)` and the winner `w`, the event "`w` wins" is an interval `L <= X[w] <= U` whose ends are computed from the other estimates (their Proposition 1), so given the winner the estimate is a normal variable truncated to that interval. Inverting its distribution function gives a median-unbiased estimate and an interval with exact coverage given the winner. Both can be far from the data when the winner is barely ahead; the hybrid of the same paper bounds them by the interval that is valid for all trials at once, and it is the one to report. What the hybrid gives up is the condition: its coverage holds over repeated selections, not given which trial won. For a trial that was very unlikely to win (true values 0 and -4.5 with a standard error of 1, and the weak one won) the conditional interval covers in 95% of cases and the hybrid in 78%; the `conditional_` values are returned next to the `hybrid_` ones for that reading.

```python
from factorlab.research import sharpe_winner_inference, winner_inference

out = sharpe_winner_inference(returns_matrix, ann_factor=252)   # dates x trials, every trial that competed
out[["winner", "estimate", "hybrid_estimate", "hybrid_low", "hybrid_high", "p_value", "margin_se", "margin_trial"]]

registry.winner_inference()                                    # the same for the trials of a TrialRegistry
winner_inference(estimates, covariance)                        # any jointly normal estimates: mean returns, ICs
```

`sharpe_vector_covariance` supplies the covariance matrix of the Sharpe ratios' estimation errors by the delta method on the influence functions, so fat tails, skewness and correlation between trials are allowed for. Serial correlation of the returns enters through a Newey-West long-run covariance computed after an AR(1) filter per trial (Andrews and Monahan 1992): with a first-order autocorrelation of 0.2 and 250 days the variance is 10% too low with the lags alone and 1% with the filter. `margin_se` is the distance of the winner's estimate from the nearest point at which it would stop being the winner, in standard errors of that estimate: below about 1 the correction is large, above about 3 it is negligible. It is not the gap between the first two estimates: the point depends on how the winner's error moves with each rival's, and the rival that sets it (`margin_trial`) need not be the runner-up. With correlated trials of unequal precision the point can also lie above the estimate (`margin_side` says which).

**How a rival's error moves with the winner's** is the one setting of `sharpe_winner_inference` (`dependence`). The winner's standard error is the long-run one whatever the setting. What the setting decides is each rival's covariance with the winner: a rival whose Sharpe ratio moves less than one for one with the winner's bounds it from below and the correction is downwards, one that moves more than one for one bounds it from above. There are two ways to read that covariance, and each is wrong somewhere.

- `"same_period"` reads it from same-day returns. It is right for variants of one strategy, whose Sharpe ratios move almost one for one: the noise of the lag terms is small, but larger than the difference from one. With 50 variants correlated 0.995 and one year of data, `"long_run"` puts a bound above the winner in nine samples of ten and moves the corrected estimate up by more than half a standard error in one of twenty (in one sample from 0.8 to 3.3, the true value being 1.0); `"same_period"` moves it up in none.
- `"long_run"` reads it from the long-run covariance. It is right when returns relate across days. For trials that follow one another with a delay (markets that close at different hours) `"same_period"` takes them for less related than they are: its test refuses a true value in 0.1% of samples instead of 3%, and its corrected estimate is above the true value in 24% of samples instead of 44%. For trials that differ in serial correlation (a slow and a fast version of one signal: half the trials autocorrelated 0.4, shocks correlated 0.8) a slow rival truly bounds a fast winner from above, and `"same_period"` does not see it. Its intervals keep their coverage over all samples, but given the kind of winner the corrected estimate is above the true value in 58% of samples for slow winners and 25% for fast ones, and the test at 5% refuses a true value in 8% and 1%.
- `"auto"`, the default, decides rival by rival. Each rival starts from `"same_period"`; its long-run covariance with the winner is used when the part of it that comes from the lags is distinguishable from zero (at 5% over all rivals together). In the three simulations it reads 0.04 of the 49 near-copies from the long run, 6 of the 8 delayed rivals and 7 of the 9 rivals in the mixed set, and its results are those of the right setting in each: no upward move for near-copies, and 48% to 49% above the true value with 6% refusals for both kinds of winner. `n_long_run` in the result says how many rivals were read from the long run.

All three cover the true value in 94% to 96% of these samples. The design is the result of a second independent review, which showed the mixed case after the first review had shown the near-copies.

Four cases are handled apart. A trial whose returns are zero throughout (a rule that never traded) has no Sharpe ratio and is left out of the race, as `TrialRegistry.best()` leaves it out: the result is the one without it, and `n_idle` counts such trials. With `idle="zero"` it competes at exactly zero instead, which asks a stricter question (the winner must also have beaten doing nothing) and can change the answer: for a winner at 0.47 whose rivals are far below, the corrected estimate is 0.47 without the idle trial and 0.31 with it, and the p-value 0.17 and 0.33. A trial whose returns are the winner's own up to rounding (the variance of their difference is below a millionth of the winner's) cannot lose to it or beat it in any sample, so it is left out of the race and counted in `n_copies`. An exact tie for the first place leaves nothing to condition on: the function returns the limits of the interval that is valid for all trials at once and says so in a warning. And the hybrid's critical value is simulated (200,000 draws by default, more when `beta` is small), so hybrid figures carry an error of about 0.01 in the units of the estimate and are comparable between calls only with the same `beta` and seed.

**In simulation** (the tests): given the winner, the conditional interval covers the true value in 95% of cases and the conditional estimate is above it half of the time, with independent and with correlated trials, with equal and with unequal true values. The usual interval covers in fewer than 92% of cases when five equal trials compete, and the plain estimate is above the true value more than 60% of the time.

**On 120 catalogue factors of the S&P 500** (long-short returns, 2,752 days, the run of 23 December 2026):

| | Winner | Sharpe ratio | Usual 95% interval | Margin (`margin_se`) | Corrected estimate | Corrected 95% interval | p-value given the winner |
| :--- | :--- | ---: | :--- | ---: | ---: | :--- | ---: |
| Net of costs | `rd_to_market` | 0.77 | 0.21 to 1.33 | 0.81 standard errors | 0.63 | -0.33 to 1.32 | 0.12 |
| Before costs | `residual_peer_lead` | 0.84 | 0.17 to 1.51 | 0.07 standard errors | not informative | -0.53 to 1.14 | 0.82 |

- Net of costs the winner would have lost to `overnight_intraday_vol_ratio` with an estimate 0.81 of its standard error lower (0.54 instead of 0.77). Almost a fifth of its Sharpe ratio is selection, and the interval that allows for the selection reaches well below zero where the usual one does not.
- Before costs the winner is 0.07 of its standard error above the point at which `rd_to_market` would have won (0.816 against 0.840). The data cannot say which is the better one, so they say almost nothing about the winner given that it won: the interval runs from -0.53 to 1.14 and the point estimate (about -0.49, and it moves in the second decimal with the seed of the simulation) should not be read. This is the method working as intended, and the reason to read `margin_se` first.
- The two winners show the default at work. The returns of `rd_to_market` have no serial correlation (first autocorrelation -0.03), and none of its 119 rivals is read from the long-run covariance. Those of `residual_peer_lead` have (0.18, so that its long-run variance is 1.44 times the one-period one), and 108 of its 119 rivals are. Here the three settings agree to 0.04 in every figure of the table.
- The p-value given the winner (0.12) and the deflated p-value of the same factor (0.39, `docs/selection_shrinkage_adaptive_risk.md`) answer different questions. The deflated one asks how often the best of 120 factors without skill shows 0.77. The conditional one asks whether this factor's true Sharpe ratio is above zero, given that it was the one picked and by how much it won. Neither is below 5%.

**Limits.** The result is asymptotic and takes the covariance matrix of the estimates as known. It covers selection by the highest value among exactly the trials in the matrix: trials that were dropped before, or a winner chosen by another rule, are not covered. Two things make the intervals too short. Volatility that clusters for months puts serial correlation into the squared returns that a handful of lags does not reach: with a GARCH(1,1) of persistence 0.98 and a constant mean the standard error is 4% too small at an annual Sharpe ratio of 1, 12% at 2 and 21% at 3 (coverage 91% and 87% where 95% is stated). And a short sample: with 50 trials without an edge and one year of data, the test at 5% refuses the true value in 6% of samples with normal returns and 7% with fat tails (5% to 6% when the covariance is known), with or without serial correlation, and the corrected interval covers in 92% to 95%. `TrialRegistry.winner_inference` uses only the dates common to all trials: it reports the share of the longest trial that is left (`common_share`), warns below one half, and warns when the winner on those dates is not the trial `best()` names.

The figures of the table were computed again on 1 January 2027 with the code as it is after the two rounds of independent review (section "What was checked against the sources"). Against the first run the standard errors, the margins and the interval limits moved by up to 0.04, the corrected estimate net of costs from 0.64 to 0.63.

## 2. Rebalance timing luck

A strategy that rebalances every `period` bars can start on `period` different bars. The schedules follow one rule and differ only in the calendar, yet their track records drift apart (Blitz, van der Grient and van Vliet 2010; Hoffstein, Sibears and Faber 2019). A backtest reports one of them.

```python
from factorlab.research import timing_luck, timing_luck_sweep

res = timing_luck(returns_by_offset)                    # dates x offsets, the same strategy on every calendar
res["by_offset"]      # per calendar, and "all offsets": an account split in equal parts over every calendar
res["by_tranches"]    # what is left of the luck with 1, 3, 7 ... tranches; row 1 is the average single calendar
res["luck"]           # range and dispersion of the Sharpe ratio, against its standard error

res = timing_luck_sweep(lambda offset: my_backtest(start=first_day + offset), period=21)
```

`tranche_returns` gives the return of a portfolio split in equal parts between schedules, each part run on its own, and `rebalance_schedules(period, n_tranches)` the evenly spaced groups of offsets.

**On the S&P 500** (the 20 or 50 members with the highest return over months 2 to 12, equal weights that drift between rebalances, net of costs, January 2014 to December 2026):

| Portfolio | Calendars | Annual return, lowest to highest | Sharpe ratio, lowest to highest | Final wealth, best over worst | Account split over all calendars |
| :--- | ---: | :--- | :--- | ---: | :--- |
| 20 stocks, every 21 days | 21 | 10.3% to 13.7% | 0.48 to 0.59 | 1.47 | 11.9%, Sharpe ratio 0.54 |
| 50 stocks, every 21 days | 21 | 10.4% to 12.2% | 0.55 to 0.63 | 1.23 | 11.5%, 0.60 |
| 20 stocks, every 63 days | 63 | 7.5% to 15.6% | 0.39 to 0.65 | 2.54 | 11.6%, 0.53 |
| 20 stocks, every 5 days | 5 | 10.1% to 13.3% | 0.48 to 0.58 | 1.44 | 12.0%, 0.54 |

- **What it does not change.** The standard error of one of these Sharpe ratios is 0.26. The dispersion between calendars (0.02 to 0.05) is a small part of it, so the confidence interval of a single track record is nearly the same with or without it.
- **What it does change.** A comparison between variants of one strategy. Their returns are almost the same series, so the difference between them is measured far more precisely than either, and the calendar is most of what is left. The 20-stock and the 50-stock portfolios above differ by 0.06 in Sharpe ratio with all calendars together; on a single calendar the 20-stock one alone moves by 0.11. A parameter search on one calendar selects on this.
- **Tranches remove it.** Three tranches cut the range of the annual return of the monthly 20-stock portfolio from 3.4 points to 2.0, and seven to 0.5. The distance from the all-calendar portfolio (tracking error) goes from 3.7% a year to 1.4% and 0.7%.

**Use.** Never choose the calendar by its performance. Compare variants by the row "all offsets" and log it in the `TrialRegistry`, so that the calendar is not one more thing that was searched. That row is an account split over every calendar, not what one calendar earns: its volatility and drawdown are at or below a single calendar's, so its Sharpe ratio is a little above the average calendar's (0.538 against 0.534 for the monthly 20-stock portfolio, 0.528 against 0.520 for the quarterly one). A strategy that will run on one calendar is reported by row 1 of `by_tranches` (`ann_return_mean`, `sharpe_mean`).

`timing_luck` refuses what it cannot measure: fewer than four dates, repeated dates, schedules that never vary, a column already called "all offsets". When only some of the calendars were run (`period=` says how many exist), the dispersion is measured on those, tracking errors are against the portfolio of those and are understated, and a row of `by_tranches` with one schedule measured where several exist has no spread (missing, not zero).

In a live account tranches multiply the orders, which matters when each order pays a minimum commission: the cost model at the size of one tranche decides how many are worth having (Zarattini and Pagani find about two for an account of 25,000 dollars).

## 3. Whole shares for a small account

An optimizer returns weights and an account holds whole shares. With 5,000 dollars in 20 stocks a position is 250 dollars, one share of a 400-dollar stock is 8% of the account, and every order may cost the broker's minimum commission. The usual rules round each position on its own: down, to the nearest share (which the cash may not pay for), or down and then one share at a time of the stock furthest below its target while the cash lasts. They ignore what the rounding errors do together, and they trade whatever the target says, whatever an order costs.

`whole_share_portfolio` chooses the share counts together. With `d` the weights of the whole-share portfolio less the target (cash is the remainder and has no risk), it minimises

```
risk_aversion * horizon * d' S d  +  cost of the orders / capital
```

over whole shares, subject to the cash of the account. The first term is the tracking variance against the target under a covariance matrix `S`, charged as the library's optimizers charge risk (`mu' w - risk_aversion * w' S w`): for a target that maximises that utility, it is exactly the utility lost by holding something else. The second is what the orders cost once: the commission with its minimum (the formula of `PerTradeCommissionModel`), half the spread and a purchase tax. So an error in one bank is set against the opposite error in another bank, an order whose gain in tracking does not pay its minimum commission is not sent, and a position the account already holds is kept when moving it is not worth an order.

```python
from factorlab.portfolio.construction import OrderCosts, whole_share_portfolio

costs = OrderCosts(min_fee=1.0, per_share=0.005, max_fee_rate=0.01, half_spread=0.0003)
res = whole_share_portfolio(
    target_weights, prices, capital=2500.0,
    covariance=risk_model.covariance(date, list(names)),      # daily, so the horizon is in days
    current_shares=held, costs=costs, risk_aversion=3.0, horizon=63.0,
)
res.orders          # shares to buy (+) and sell (-)
res.shares, res.cash, res.cost, res.tracking_error
res.comparison      # the same figures for the three rounding rules
```

`horizon` is the time a position is expected to be kept, in the periods of the covariance matrix, and has to be given when orders cost something: a wrong unit would stop every trade or allow all. Other options: `cash_buffer`, `max_weight`, `lot_size` (0.0001 for a broker with fractional shares, 100 for board lots) and `substitutes=True`, which lets any stock of the covariance matrix stand in for one the account cannot buy. `round_to_whole_shares` gives the three usual rules.

**The search.** The problem is an integer quadratic programme with fixed charges, and it is solved by a local search, not to proven optimality: each stock's share count is set to its exact optimum given the others (a quadratic plus a piecewise linear cost), with a price on cash found by bisection when the account cannot pay for the result; then lots of one stock are exchanged against lots of another while that improves; then single stocks are pushed by a lot, or their order dropped, and the search repeated. In the 117 random problems of three to five stocks tried against an exhaustive search (without costs, with costs, with costs and holdings), it found the optimum in all. It takes a tenth of a second for 20 stocks and a second for 100.

### What the covariance matrix adds: realised tracking error on the S&P 500

A new account buys a target on 143 dates 21 trading days apart (31 December 2014 to 10 November 2026), without costs, and is compared with the target itself over the next 21 days. Annual tracking error realised, pooled over the dates:

| 20 stocks with the highest 12-1 momentum, equal weights | Round down | Round down, then most underweight first | Whole shares, no covariance | Whole shares, Ledoit-Wolf | Whole shares, factor risk model |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 dollars | 26.4% | 22.2% | 20.3% | 7.8% | 7.7% |
| 2,500 | 21.1% | 11.8% | 12.6% | 5.0% | 5.0% |
| 5,000 | 16.1% | 6.2% | 5.2% | 3.2% | 3.2% |
| 10,000 | 9.8% | 2.5% | 2.3% | 1.7% | 1.9% |
| 25,000 | 3.8% | 0.9% | 1.0% | 0.7% | 0.7% |
| 100,000 | 0.95% | 0.23% | 0.22% | 0.18% | 0.18% |

- With a covariance matrix the tracking error of a 2,500-dollar account is 5.0% instead of 11.8%, and that of a 1,000-dollar account 7.7% instead of 22.2%. The gain is about a quarter at 10,000 dollars and above, where little is left to gain.
- Which covariance matrix matters little: a Ledoit-Wolf estimate from two years of returns does as well as the factor risk model. Without one (the sum of squared weight differences) the result is no better than the usual rules, because nothing tells the search that cash and an under-weight in one stock add up.
- Rounding to the nearest share costs more than the account has on 13% of the dates at 2,500 dollars and on half of them from 10,000.
- The model predicts the ranking and is too low in level: it says 3.9% where 5.0% is realised at 2,500 dollars, and 6.5% for 7.7% at 1,000. A portfolio of a few whole shares is exactly the kind a risk model built for diversified portfolios under-predicts.
- For 30 low-volatility stocks with inverse-variance weights the figures are 2.4% for the usual rule against 1.6% at 2,500 dollars, and 5.0% against 3.1% at 1,000.

### What the minimum commission adds: an account that follows the target for twelve years

The same target, followed every month by one account from December 2014 with holdings carried over. Every order pays a commission of half a cent a share with a minimum of one dollar and at most 1% of its value, and 3 basis points of spread. The target itself, on paper and without costs, earned 11.0% a year. "Risk only" uses the covariance matrix but trades whatever the target says; the last three columns give the commission its weight against tracking, with `horizon=63` days and three values of `risk_aversion`.

| Start | | Most underweight first | Risk only | `risk_aversion` 10 | 3 | 1 |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 1,000 | costs, % of the account a year | 6.5 | 8.7 | 3.5 | 1.4 | 0.5 |
| | tracking error | 17.0% | 8.4% | 6.7% | 9.5% | 12.4% |
| | orders a month | 8.4 | 8.5 | 6.4 | 3.0 | 1.1 |
| | net return a year | 7.6% | 1.4% | 9.1% | 11.1% | 12.3% |
| | names held | 10 | 10 | 18 | 17 | 12 |
| 2,500 | costs, % of the account a year | 5.5 | 6.2 | 2.9 | 1.2 | 0.5 |
| | tracking error | 10.3% | 4.8% | 4.8% | 7.0% | 9.7% |
| | orders a month | 12.8 | 13.7 | 9.1 | 4.5 | 1.9 |
| | net return a year | 4.0% | 4.3% | 8.9% | 11.2% | 12.9% |
| | names held | 15 | 17 | 23 | 22 | 17 |
| 5,000 | costs, % of the account a year | 3.2 | 3.4 | 2.3 | 1.1 | 0.4 |
| | tracking error | 3.0% | 2.5% | 2.7% | 4.7% | 7.6% |
| | orders a month | 16.5 | 17.2 | 12.2 | 7.3 | 3.2 |
| | net return a year | 8.1% | 7.4% | 8.0% | 11.4% | 12.8% |
| | names held | 19 | 19 | 25 | 30 | 25 |
| 10,000 | costs, % of the account a year | 1.8 | 1.8 | 1.4 | 0.9 | 0.4 |
| | tracking error | 1.2% | 1.1% | 1.5% | 3.1% | 6.0% |
| | orders a month | 19.3 | 19.0 | 14.3 | 10.4 | 5.3 |
| | net return a year | 9.3% | 8.7% | 9.4% | 10.9% | 13.9% |
| | names held | 20 | 20 | 32 | 34 | 32 |
| 25,000 | costs, % of the account a year | 1.0 | 1.0 | 0.7 | 0.6 | 0.4 |
| | tracking error | 0.6% | 0.5% | 0.9% | 1.8% | 4.3% |
| | orders a month | 21.9 | 22.2 | 15.5 | 13.3 | 8.0 |
| | net return a year | 9.8% | 9.8% | 10.6% | 10.7% | 10.4% |
| | names held | 20 | 20 | 39 | 48 | 48 |
| 100,000 | costs, % of the account a year | 0.5 | 0.5 | 0.4 | 0.3 | 0.3 |
| | tracking error | 0.2% | 0.2% | 0.5% | 1.1% | 2.6% |
| | orders a month | 24.9 | 25.1 | 17.0 | 15.5 | 12.9 |
| | net return a year | 10.5% | 10.5% | 10.6% | 10.9% | 10.7% |
| | names held | 20 | 20 | 49 | 64 | 80 |

- **A monthly 20-stock target is not affordable below 5,000 dollars when followed literally.** The usual rule spends 5.5% of a 2,500-dollar account a year on commissions, and 6.5% of a 1,000-dollar one, against a paper return of 11%.
- **The same tracking for half the cost, or better tracking for a fifth of it.** At 2,500 dollars `risk_aversion=10` tracks as well as trading everything with the covariance matrix (4.8%) and pays 2.9% instead of 6.2%. `risk_aversion=3` pays 1.2%, a fifth of the usual rule, and still tracks better than it (7.0% against 10.3%).
- **From 10,000 dollars the usual rule is good enough for tracking**, and the commission-aware portfolio buys lower costs with tracking error: a choice, not a gain on both counts.
- **The net returns are not evidence.** Over these twelve years the accounts that traded least earned most (12.9% a year at 2,500 dollars with `risk_aversion=1`, against 4.0% for the usual rule), more than the paper target. Part of that is the commission saved, which will repeat. The rest is that old winners kept on doing well, which is one draw of a momentum strategy with a tracking error of 10%, and will not repeat on request.
- **Positions too small to be worth an order stay.** From 5,000 dollars the commission-aware accounts end up holding more names than the target (25 to 80 on average, against 20), each a remainder that costs less to keep than to sell; a 1,000-dollar account holds fewer than 20 under every rule, because it cannot afford them all. That is what the objective asks for; an account that should look tidy needs a pass that sells them.

**Choosing `risk_aversion`.** For a target that comes out of a mean-variance optimizer, use the optimizer's own value: then the trade-off is the optimizer's. For a target that does not (equal weights of a ranking, as here), it is a dial between tracking and commission, and the table shows what it buys.

**Limits.** Long-only cash accounts. No limit on the number of names. The covariance matrix is taken as given. The expected return of the target is not an input: the reason to trade is risk against the target, which understates the value of a trade when the stale holding has lost its expected return as well. The daily example (`examples/daily_alpha_forecast_and_portfolio.py`) has its own rounding with a no-trade band on the forecast; this function is not wired into it yet.

## What was checked against the sources

- **Inference on winners.** The truncation interval, the conditional estimator and interval and the hybrid with `beta = alpha / 10` were written from the NBER version of the paper (Proposition 1, sections 3.2 and 4) and checked by simulation for coverage given the winner and for median-unbiasedness. The paper's own code was not used.
- **Rebalance timing luck.** The definitions (offsets, tranches run without transfers) follow the two papers' descriptions; of Hoffstein, Sibears and Faber only the abstract was read, and of Zarattini and Pagani a summary, so their figures are quoted second hand.
- **Whole shares.** The formulation as an integer programme with fixed charges and lots is the textbook one (Kellerer, Mansini and Speranza 2000; Bonami and Lejeune 2009). The local search is the library's own, checked against an exhaustive search.

## References

- Andrews, D. W. K., & Monahan, J. C. (1992). An Improved Heteroskedasticity and Autocorrelation Consistent Covariance Matrix Estimator. Econometrica 60(4), 953-966.
- Andrews, I., Kitagawa, T., & McCloskey, A. (2024). Inference on Winners. Quarterly Journal of Economics 139(1), 305-358.
- Blitz, D., van der Grient, B., & van Vliet, P. (2010). Fundamental Indexation: Rebalancing Assumptions and Performance. Journal of Index Investing 1(2), 82-88.
- Bonami, P., & Lejeune, M. A. (2009). An Exact Solution Approach for Portfolio Optimization Problems Under Stochastic and Integer Constraints. Operations Research 57(3), 650-670.
- Garleanu, N., & Pedersen, L. H. (2013). Dynamic Trading with Predictable Returns and Transaction Costs. Journal of Finance 68(6), 2309-2340.
- Hoffstein, C., Sibears, D., & Faber, N. (2019). Rebalance Timing Luck: The Difference between Hired and Fired. Journal of Index Investing 10(1), 27-36.
- Kellerer, H., Mansini, R., & Speranza, M. G. (2000). Selecting Portfolios with Fixed Costs and Minimum Transaction Lots. Annals of Operations Research 99, 287-304.
- Ledoit, O., & Wolf, M. (2008). Robust Performance Hypothesis Testing with the Sharpe Ratio. Journal of Empirical Finance 15(5), 850-859.
- Lee, J. D., Sun, D. L., Sun, Y., & Taylor, J. E. (2016). Exact Post-Selection Inference, with Application to the Lasso. Annals of Statistics 44(3), 907-927.
- Zarattini, C., & Pagani, A. The Tranching Dilemma: A Cost-Aware Approach to Mitigate Rebalance Timing Luck in Factor Portfolios. SSRN working paper 5747964.
