# Evidence that may be read every day

`factorlab.research.anytime` holds tests and confidence bands that stay correct however often a record
is looked at. The paper portfolio of the daily alpha example uses them
(`factorlab.research.paper_portfolio.evidence_summary`); they work on any bounded series.

## The problem

A t-statistic is a statement about one look at a sample whose size was fixed in advance. A live record
is read every day, and the decision (trust the signal, distrust the risk model) is taken on the first
day the number looks convincing. Under that rule a 5% test is not a 5% test. In 400 simulated records
of ten years of daily observations with no skill in them (fat tails, a volatility that wanders), a
one-sided 5% t-test read after every day was passed at some point in **42%** of the records. The same holds for
the band `1 +/- sqrt(2 / n)` around a bias statistic: read daily, a calibrated risk model leaves it
sooner or later.

## The method: testing by betting

Start with one unit of imaginary capital. Before each observation `x_t` (bounded, here between
`lower` and `upper`), stake a share of the capital on the claim under test at odds that are fair if the
null hypothesis holds:

```
K_t = K_{t-1} * (1 + bet_t * (x_t - m))        bet_t fixed before x_t is seen
```

Under the null "the mean of `x_t` given the past is at most `m`" and with bets that are never
negative, `K_t` is a non-negative supermartingale, and Ville's inequality (1939) bounds the chance
that it **ever** reaches `1 / alpha` by `alpha`. Three readings follow (Shafer 2021; Ramdas, Grunwald,
Vovk & Shafer 2023; Waudby-Smith & Ramdas 2024):

* `K_t` is an **e-value**: 20 to 1 is evidence at the 5% level, on any day, under any stopping rule;
* `1 / max_{s <= t} K_s` is a p-value that survives daily monitoring;
* the candidate means whose capital never reached `1 / alpha` form a **confidence sequence**, a band
  that holds the true mean on every day at once with probability `1 - alpha`.

Nothing is assumed about the distribution of the observations: no normality, no independence, no
constant variance. Two things are needed. The observations must be bounded, and each must be new
information given the past. The second rules out overlapping forward returns (a 21-day return seen
today shares 20 days with yesterday's), which is why the paper portfolio scores single days (below).
What is tested is the mean of the observations, so the observation has to be the thing that matters:
for a signal that is a return and not a rank correlation (see "Why the evidence is a return").

How much to stake is the remaining choice. `betting_test` offers two rules that need no tuning:

* `bets="mixture"` (default) spreads the capital over a grid of constant bets and lets each run; the
  bets that grow fastest come to dominate (Robbins 1970; Cover 1991). No quantity is estimated.
* `bets="agrapa"` stakes the Kelly bet estimated from the observations already seen (Waudby-Smith &
  Ramdas 2024).

You may also pass your own bets, as long as each was fixed before its observation.

```python
import numpy as np
from factorlab.research import betting_test, betting_confidence_sequence, variance_forecast_test

# x: one bounded observation per day, e.g. a strategy's return over 8 times the volatility of the
# 63 days before, cut to [-1, 1]. Each must be scaled with numbers known before the day.
test = betting_test(x, null_mean=0.0, lower=-1.0, upper=1.0)          # null: the strategy earns nothing
test.e_value, test.p_value, test.rejected, test.first_rejection

band = betting_confidence_sequence(x, -1.0, 1.0, grid=np.linspace(-0.125, 0.125, 501))
band.iloc[-1] * 8 * np.sqrt(252)  # today's band for the annual Sharpe ratio; valid on every day at once

risk = variance_forecast_test(returns, predicted_daily_vol)            # null: risk is not under-predicted
```

## What the simulations show

All on series with a small mean and a large noise, the size of the daily record of a stock-selection
signal; the tests in `tests/test_anytime.py` repeat each check at a smaller size.

| Check | Result |
|---|---|
| False alarms, no skill, 2,500 days read daily (400 records) | 3.3% for both betting rules (bound: 5%); 42% for a one-sided 5% t-test read daily |
| Mean 0.01, sd 0.12 | 96% of records reach 20 to 1 within 2,500 days; median day 1,097 (mixture), 973 (aGRAPA) |
| Mean 0.008, sd 0.15 | median day 1,960 (mixture), 2,260 (aGRAPA); the arithmetic below gives 2,106 |
| Confidence sequence, 1,500 days, truth 0.02 (150 records) | truth never outside the band on any day; final width 0.024 against 0.012 for a 95% interval at a single look |
| Risk under-predicted by 30%, fat-tailed returns (300 records of 500 days) | flagged in 99.7%, median day 93; a calibrated model flagged in 1.0% |

## What it costs: the arithmetic of a track record

Validity on every day is paid for in sample size. For a mean that lies `d` beyond the null with a
standard deviation `s` per observation, the best constant bet grows the log capital by about
`d^2 / (2 s^2)` per observation (Kelly 1956), so the capital reaches `1 / alpha` after about

```
n = 2 ln(1 / alpha) s^2 / d^2          observations_to_decision(d, s, alpha)
```

observations: 5.99 `s^2 / d^2` at 5%, against 2.71 `s^2 / d^2` for a one-sided test with its sample
size fixed in advance and a power of 50%.

For a return this arithmetic is sobering, and the report prints it. A daily return divided by its own
volatility has `s = 1` and `d = SR / sqrt(252)`, where `SR` is the annual Sharpe ratio (for an account
measured against its benchmark, the information ratio). The record then needs `2 ln(1 / alpha) / SR^2`
years:

| Annual Sharpe or information ratio | Years of daily record to reach 20 to 1 |
|---|---|
| 0.25 | 96 |
| 0.5 | 24 |
| 0.75 | 11 |
| 1.0 | 6.0 |
| 1.5 | 2.7 |
| 2.0 | 1.5 |

How large is the Sharpe ratio of a stock-selection signal? The fundamental law (Grinold & Kahn 2000)
gives an upper limit: a signal with an IC of `IC_h` over `h` days on `N` stocks whose residual returns
are independent earns `IC_h * sqrt(N * 252 / h)`. An IC of 0.03 over 21 days is then worth 0.73 on 50
stocks (11 years to decide) and 2.3 on 500 (about one year). Residual returns are not independent, so
the truth is lower: on the two live 50-stock panels of the daily alpha example the forecasts
themselves claim a Sharpe ratio of about 0.5 for their long-short portfolio, which is 22 to 24 years.

Two conclusions for a small universe. The live record of a 50-stock portfolio cannot confirm a
realistic skill within a few years, whatever the test: the proof has to come from the longer
out-of-sample history, and the forecasts should stay shrunk toward zero meanwhile (`--ic-prior
sceptical`). And breadth is the lever: the same signal on the S&P 500 is decided ten times sooner.
What the live record can do within months is warn. An under-predicted risk shows in about 100 days,
and a record that falls short of what the forecasts claim shows as a band that lies below the claim.

## Why the evidence is a return

The first version of the skill check tested the mean daily rank IC of the stored scores. Replayed on
the out-of-sample history of two live runs (22 December 2026; walk-forward composite of the daily
alpha example, each day scored against the scores of the 21 trading days before), it would have
declared skill where the returns show none yet:

| | Eurozone, 50 stocks | US, 50 stocks |
|---|---|---|
| Days scored (from September 2022) | 1,082 | 1,079 |
| Mean daily rank IC (t-statistic) | +0.026 (3.9) | +0.009 (1.6) |
| Evidence from the rank ICs | 546 to 1 | 2.6 to 1 |
| Sharpe ratio of the long-short portfolio of the scores (t-statistic) | 0.75 (1.6) | 0.30 (0.7) |
| Evidence from its returns | 2.7 to 1 | 1.0 to 1 |
| Band of that Sharpe ratio, valid on every day at once | -0.8 to 2.4 | -1.2 to 1.9 |
| Sharpe ratio the forecasts claim | 0.50 | 0.48 |
| Years to reach 20 to 1 if the forecasts are right | 22 | 24 |

The reason is a weighting. The return of a portfolio that holds each stock in proportion to its score
is, day by day, the correlation between scores and returns **times the cross-sectional dispersion of
that day's returns**. A mean IC counts every day alike; the money is made or lost in proportion to how
far stocks move apart. In both markets the composite ranks returns on ordinary days and fails on the
fifth of days with the widest moves, which are the days that carry the most money:

| Days sorted by the dispersion of returns, calm to wide | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Eurozone: mean rank IC | +0.037 | +0.048 | +0.043 | +0.006 | -0.003 |
| Eurozone: return of the score portfolio, bp a day | +6.4 | +10.0 | +9.0 | -1.9 | -1.8 |
| US: mean rank IC | +0.019 | +0.039 | -0.006 | +0.006 | -0.014 |
| US: return of the score portfolio, bp a day | +5.2 | +12.0 | -3.1 | +4.2 | -13.3 |

So the t-statistic of the mean rank IC stood two to three times above the t-statistic of what the
scores earned, and a test on rank ICs, however valid its arithmetic, answers a question the investor
did not ask. The ledger therefore tests returns, and keeps the rank IC beside them for comparison.

This is a property of rank ICs on single days. A rank IC on a 21-day forward return, which is what sizes
the forecasts of the daily alpha example, is not affected, because a 21-day return already counts each
day by how far stocks moved. On the same histories the composite's 21-day rank IC is +0.048 (t 1.9) in
the Eurozone and +0.022 (t 0.9) in the US, and the cross-sectional regression slope of beta-adjusted
21-day returns, in units of residual risk, on the score is +0.070 (t 2.7) and +0.016 (t 0.6). Nor does
the weighting of the score portfolio matter: in proportion to the score, to the score over residual
volatility or to the score times residual volatility, the t-statistic of its daily return is 1.8, 1.8
and 1.4 in the Eurozone and 0.5 to 0.7 in the US.

Two cautions on the table: the histories are backtests of today's code on today's index members, so
they say how the two measures differ and not how good the signal is; and the wide days could not be
told in advance from the dispersion of the 21 days before (sorting on that shows no pattern, and
scaling the portfolio by it moves the Sharpe ratio by less than 0.1), so this is a lead for research on
what happens on those days, such as earnings dates and market-wide shocks, and not a trading rule.

## In the paper portfolio

Each day the ledger (`paper_portfolio.json`, key `evidence`) stores:

* `skill`: one row `[date, x, assumed, n_forecasts, n_names, ret, rank_ic]`. Every score vector stored
  on one of the previous 21 trading days is turned into the portfolio it stands for
  (`score_portfolio_weights`: one unit long and one unit short, each stock in proportion to its score
  less the mean, and orthogonal to the market betas stored with the scores, so that a tilt toward high
  or low beta on a day the market moves is not counted as skill). `ret` is the return of those
  portfolios on **that day alone**, averaged over the score vectors. This is the calendar-time
  counterpart of holding each forecast for its horizon (Jegadeesh & Titman 1993) and gives a series
  without overlap. `x` is the same after each return is divided by 8 times the volatility of its
  portfolio over the 63 days before and cut to [-1, 1]; `assumed` is that quantity for the returns the
  forecasts expected (`record_run(expected_returns=...)`); `rank_ic` is the mean rank correlation, kept
  for comparison. Weights and volatility are fixed before the day's returns exist, and a forecast is
  never scored against the day it was stored on.
* `z_total`, `z_active`: the day's return and active return divided by the volatility and the
  tracking error predicted the day before for the holdings carried through the day.

`evidence_summary(ledger)` (also under `"evidence"` of `paper_scorecard`) then reports:

* `skill`: the e-value of "the portfolios of the stored scores earn nothing", the day it first
  reached 20, their Sharpe ratio so far with its band (`sharpe`, `sharpe_band`; no band until the
  record can exclude something on both sides), the Sharpe ratio the forecasts claim
  (`assumed_sharpe`) and the years a record needs if they are right (`years_to_decision`). `status`
  is `shown`, `short` (the band lies wholly below what the forecasts claim: they are larger than the
  record supports) or `open`.
* `active`: the same test on the account itself, from `z_active`: the e-value of "the account does
  not beat its benchmark" and the information ratio with its band.
* `risk_total`, `risk_active`: the e-value of "the predicted volatility (tracking error) does not
  understate the realised one". The squared standardised return is cut at 16; cutting can only lower
  a mean, so the test stays exact with fat tails. The report's risk warning comes from this test and
  no longer from the single-look band.

Limits. `skill` is about the scores before costs and before the limits of the account; `active` is
about the account, and a long-only account uses only part of the signal (Clarke, de Silva & Thorley
2002), so its evidence grows more slowly still. Both standardise with a trailing volatility: when
volatility jumps, a day counts for more than one unit until the window catches up, and the cut at 8
keeps the observation bounded (no day of the two replays reached it). The opposite risk claim (risk
is over-predicted) has no exact test of this kind, because the cut lowers the mean of a calibrated
fat-tailed model too; the report mentions it from the bias statistic, as information. For
value-at-risk and expected shortfall the matching tools are the e-backtests of Wang, Wang & Ziegel
(2026), which are not part of this module. The ledger keeps 13,000 daily observations.

## On a history instead of a live record: `replay_evidence`

`replay_evidence(scores, total_returns, betas=None, expected_returns=None)` runs the ledger's daily
step over a history: `scores` is a dates x assets table of the scores known at each close (NaN for a
stock outside the universe on that day), `total_returns` the returns that include dividends, `betas`
and `expected_returns` the optional tables the ledger would have stored. It returns

* `observations`: one row a day (`x`, `assumed`, `n_forecasts`, `n_names`, `ret`, `rank_ic` as in the
  ledger, plus `dispersion`, the cross-sectional standard deviation of the day's returns),
* `skill`: the block `evidence_summary` gives for a ledger,
* `by_dispersion`: the mean return and rank IC by fifth of days, from the calmest to the widest.

```python
from factorlab.research.paper_portfolio import replay_evidence

out = replay_evidence(scores, total_returns, betas=betas)
out["skill"]["e_value"], out["skill"]["sharpe"], out["skill"]["sharpe_band"]
out["by_dispersion"]["ret"] * 1e4      # basis points a day, calm to wide
```

It calls the function the ledger calls and stores the scores with the ledger's rounding, so a ledger
filled by a run on each of those days holds the same observations (a test checks this). The daily
example prints the result for its own walk-forward composite as "Forecast history check".

What the number means on a history. The guarantee of the test is about a record that did not exist
when the method was fixed. A replay is a backtest: the scores are out of sample model by model, but
the code, the factor list and the universe were chosen by someone who had seen these years, and no
correction for that is inside the e-value. Use the replay for what a backtest can give: the units
(what a rank IC of this size is worth in money), the size check (do forecasts of today's size claim
more than the history holds) and the anatomy (on which days the scores earn). The evidence that the
scores work has to come from the days after today.

Three replays (live data of 22 and 24 December 2026, about 1,080 days from September 2022):

| | Eurozone 50 | US 50 | S&P 500 members, point in time |
|---|---|---|---|
| Stocks scored on a day (median) | 50 | 50 | 501 |
| Odds that the scores earn money | 2.7 to 1 | 1.0 to 1 | 1.4 to 1 |
| Sharpe ratio of the score portfolios (band) | +0.75 (-0.8 to +2.4) | +0.30 (-1.2 to +1.9) | +0.48 (-1.0 to +2.1) |
| t-statistic of the mean daily rank IC | 3.9 | 1.6 | 3.3 |
| t-statistic of the mean daily return in units of its volatility | 1.6 | 0.7 | 1.0 |
| Return by fifth of days, calm to wide (bp a day) | +6.4, +10.0, +9.0, -1.9, -1.8 | +5.2, +12.0, -3.1, +4.2, -13.3 | +11.0, +4.2, +7.8, -1.9, -14.0 |

The third column was run after the first two had shown the pattern, on ten times the stocks: the
rank IC again looks decisive and the return does not, and the scores again lose on the fifth of days
with the widest moves. Ten times the breadth did not bring the tenfold shorter record that
`5.99 / SR^2` promises for independent bets, because the Sharpe ratio hardly rose: the stocks of one
market share what the composite gets wrong on wide days.

Two things that looked like warnings on the 50-stock histories did not survive the larger sample
and are not built into anything: the day after a wide or turbulent day (the score portfolios earned
3 to 5 bp less a day in both small universes, each difference at t 1.5; on the S&P 500 members the
difference is -0.5 bp at t -0.1 after a wide day and -3.2 bp at t -0.6 after a turbulent one), and
the direction of the market on the wide days (losses came with a falling market on 50 stocks and
with a rising one on 500).

The market neutrality of the score portfolios is a forecast and holds as one. Without it the
composite is a low-beta tilt (beta of the score portfolios to the index -0.09 in the Eurozone 50,
-0.23 in the US 50, -0.37 on the S&P 500 members); with the stored betas the realised beta to the
index is +0.03 to +0.06, worth about 0.2 bp a day in a market that rises 10% a year. Against the
equal-weighted market of the S&P 500 members a beta of -0.11 remains, because the stored betas are
betas to the index: a day on which small stocks rally counts against the scores.

## References

* Clarke, R., de Silva, H. & Thorley, S. (2002). Portfolio constraints and the fundamental law of
  active management. *Financial Analysts Journal* 58(5), 48-66.
* Cover, T. M. (1991). Universal portfolios. *Mathematical Finance* 1(1), 1-29.
* Grinold, R. C. & Kahn, R. N. (2000). *Active Portfolio Management*, 2nd edition. McGraw-Hill.
* Howard, S. R., Ramdas, A., McAuliffe, J. & Sekhon, J. (2021). Time-uniform, nonparametric,
  nonasymptotic confidence sequences. *Annals of Statistics* 49(2), 1055-1080.
* Jegadeesh, N. & Titman, S. (1993). Returns to buying winners and selling losers: implications for
  stock market efficiency. *Journal of Finance* 48(1), 65-91.
* Kelly, J. L. (1956). A new interpretation of information rate. *Bell System Technical Journal*
  35(4), 917-926.
* Ramdas, A., Grunwald, P., Vovk, V. & Shafer, G. (2023). Game-theoretic statistics and safe
  anytime-valid inference. *Statistical Science* 38(4), 576-601.
* Robbins, H. (1970). Statistical methods related to the law of the iterated logarithm. *Annals of
  Mathematical Statistics* 41(5), 1397-1409.
* Shafer, G. (2021). Testing by betting: a strategy for statistical and scientific communication.
  *Journal of the Royal Statistical Society A* 184(2), 407-431.
* Ville, J. (1939). *Etude critique de la notion de collectif*. Gauthier-Villars, Paris.
* Wang, Q., Wang, R. & Ziegel, J. (2026). E-backtesting. *Management Science* 72(6), 4952-4973.
* Waudby-Smith, I. & Ramdas, A. (2024). Estimating means of bounded random variables by betting.
  *Journal of the Royal Statistical Society B* 86(1), 1-27.
