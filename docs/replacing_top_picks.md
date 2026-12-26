# A short list of top picks: how many, how much of each, and when to replace one

A small account that wants the stocks with the highest expected returns, and not a copy of the index, ends up with a list of 5 to 30 names. With forecasts as weak as real ones, what happens to that list depends less on the forecasts than on three decisions: how far a pick may fall before it is replaced, how many names there are, and what the forecasts are weighed against. This guide answers them with a formula, with an upper limit that shows how good any rule can be, and with real returns into which a known skill was planted. Its companion, [a short list of stocks to buy](top_picks.md), tests a fixed selling limit on the scores of real models and asks whether what such a list earns is more than a bet on risk.

| Question | Answer | Where |
| :--- | :--- | :--- |
| When is a pick replaced? | When another stock promises a certain return a year *more*: with costs of 0.6% for a replacement and scores that keep half of their information for three months, 4% to 5% a year more. | `replacement_band`, sections 1 and 2 |
| Is that the best that can be done? | It comes within 1% to 10% of a limit that no rule can beat. | section 2 |
| What if some markets cost more to trade? | Use the cost of the stock that is bought. One hurdle for the average cost loses up to half of the return. | section 3 |
| How many names, and what can they earn? | Fewer names earn more and swing more; between 5 and 20 names the odds of being ahead are about the same. The table shows returns, costs, risk, the odds and the skill at which the list only breaks even. | `plan_top_picks`, section 4 |
| How do I build the list? | `TopPicksOptimizer` | section 5 |
| And in whole shares, with a broker's fixed fees? | `--account fineco --hurdle auto` of the daily alpha script, or `SwitchRule` in `factorlab.portfolio.account` | [private account](private_account.md#working-out-what-a-switch-has-to-bring---hurdle-auto) |
| How do I compare two rules when the skill is so small? | Plant a known skill into real returns and compare with the same noise without it. | `PlantedSignals`, `skill_kept`, section 6 |

## 1. The rule

Take a score `x` that is standard normal across stocks, whose correlation with its own value of `t` years ago is `exp(-kappa t)`, and let one unit of it be worth `payoff` a year above the average stock. A pick comes in at a score of `b` and goes out at `a`. What it earns between is `payoff (b - a) / kappa`, how long it stays and how long it is away are known integrals, and together they give the return of the list for every pair of thresholds. The best pair depends on two numbers only: the share of the universe in the list, and

```
cost ratio = (cost of a replacement) * kappa / payoff
```

the cost of a replacement against what a score earns during its life. `payoff` follows from the information coefficient: `ic_per_bar(ic, horizon, half_life) * volatility * sqrt(252)`, where `ic_per_bar` allows for the score fading while the return is measured.

```python
from factorlab.portfolio.optimization import ic_per_bar, replacement_band

payoff = ic_per_bar(ic=0.02, horizon=21, half_life=63) * 0.28 * 252 ** 0.5      # 2.2% a year for one standard deviation
band = replacement_band(n_names=10, n_assets=800, round_trip_cost=0.006, payoff=payoff, half_life=63, look_every=5)
band.advantage       # 0.045: a replacement has to promise 4.5% a year more
band.leave_rank      # 0.22: a pick may fall to the 22nd percentile from the top
band.holding_period  # 0.43 years
```

Ten names out of 800, an information coefficient of 0.02 over 21 days, a volatility of 28%, a look every day:

| Half-life of the scores | Cost of a replacement | Advantage a year needed | The same, as a multiple of the cost over six months | A pick may fall to | Holding period | Return above the average stock, before and after costs |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: |
| 1 month | 0.3% | 6.3% | 10.5 | best 28% | 1.9 months | 5.3%, 3.4% |
| | 0.6% | 8.8% | 7.3 | best 56% | 3.3 months | 4.2%, 2.0% |
| | 1.2% | 12.6% | 5.2 | best 89% | 8.5 months | 2.3%, 0.6% |
| 3 months | 0.3% | 3.6% | 6.1 | best 13% | 3.5 months | 4.9%, 3.9% |
| | 0.6% | 4.9% | 4.1 | best 25% | 5.1 months | 4.5%, 3.1% |
| | 1.2% | 6.7% | 2.8 | best 49% | 8.3 months | 3.7%, 2.0% |
| 6 months | 0.3% | 2.7% | 4.5 | best 8% | 5.3 months | 4.9%, 4.2% |
| | 0.6% | 3.6% | 3.0 | best 14% | 7.3 months | 4.6%, 3.6% |
| | 1.2% | 4.9% | 2.0 | best 27% | 10.6 months | 4.2%, 2.8% |

Two things stand out. The best rule is far more patient than the usual ones (sell when a stock leaves the best 20, or when a better one earns the cost of the switch twice within six months). And the hurdle is not a multiple of the cost: it grows with a power of the cost between a third and a half, so a cheap market needs a larger multiple than a dear one.

**How often one looks.** The two thresholds are exact for a list that is watched all the time. Someone who looks once a week finds a pick already below the line and the next one already above it, and the longer he waits the more so. The thresholds then belong closer together, each by 0.5826 standard deviations of what a score moves between two looks, the correction that Chernoff and Petkau (1986) found for optimal stopping in discrete time. `look_every` applies it. For the middle row of the table (three months, 0.6%) the hurdle is 4.9% with a look a day, 4.5% with one a week and 3.8% with one a month. Simulated lists of 10 out of 400 stocks:

| A look | Half-life of the scores | Cost ratio (section 2) | Corrected hurdle, as a share of the one for a list watched all the time | Return with the corrected hurdle | With the uncorrected one | With the best of eight hurdles tried | Limit |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| weekly | 3 months | 0.3 | 77% | 1.64 | 1.61 | 1.64 | 1.71 |
| weekly | 3 months | 1 | 86% | 1.02 | 1.00 | 1.02 | 1.09 |
| weekly | 1 month | 0.3 | 63% | 1.60 | 1.53 | 1.60 | 1.71 |
| weekly | 1 month | 1 | 77% | 0.99 | 0.94 | 0.99 | 1.09 |
| monthly | 3 months | 0.3 | 57% | 1.57 | 1.48 | 1.56 | 1.71 |
| monthly | 3 months | 1 | 74% | 0.97 | 0.90 | 0.96 | 1.09 |
| monthly | 1 month | 0.3 | 39% | 1.35 | 1.21 | 1.35 | 1.71 |
| monthly | 1 month | 1 | 62% | 0.83 | 0.70 | 0.83 | 1.09 |

The corrected hurdle was the best one in all 16 cases tried (cost ratios of 0.1 to 2). Leaving the correction out costs 1% to 5% of the return with a look a week and a half-life of three months, and 6% to 24% with a look a month and a half-life of one month. A look a month instead of a look a week costs 5% to 7% of the return for scores with a half-life of three months, and 15% to 19% for one month.

## 2. How good the rule is

A list has exactly `n` names at all times. If it had to have `n` only on average, every stock could be judged on its own against a price for a place in the list, which is a problem with an exact answer (Whittle 1988). That answer can only be better than the best rule for exactly `n` names, and watching all the time can only be better than looking once in a while, so `band.net` is a limit for every rule that uses these scores. (A score is taken to earn `payoff` over the bar after it was made; `replacement_band` turns that into a rate that fades within the bar, without which the limit would be too low for scores that last a few days.) Simulated scores of 500 stocks, returns in units of `payoff`, a look every fiftieth of the life `1 / kappa` of a score:

| Names | Cost ratio | Limit | Replace when the gain is above `advantage` | Half of it | Twice of it | Gain has to pay the cost twice in the life `1 / kappa` | Always hold the best |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.03 | 2.30 | 2.25 | 2.23 | 2.20 | 2.15 | 2.10 |
| 10 | 0.3 | 1.80 | 1.74 | 1.55 | 1.41 | 1.45 | -0.66 |
| 10 | 1 | 1.16 | 1.09 | 0.65 | 0.40 | 1.05 | -7.79 |
| 10 | 2 | 0.64 | 0.58 | -0.11 | 0.01 | 0.51 | -17.99 |
| 20 | 0.03 | 2.04 | 2.02 | 1.99 | 1.97 | 1.92 | 1.88 |
| 20 | 0.3 | 1.60 | 1.56 | 1.39 | 1.27 | 1.31 | -0.52 |
| 20 | 1 | 1.02 | 0.98 | 0.57 | 0.39 | 0.94 | -6.72 |
| 20 | 2 | 0.56 | 0.52 | -0.13 | 0.02 | 0.45 | -15.59 |

What is left between the rule and the limit is 1% to 10%, so there is little to gain from a cleverer rule on the same scores. There is much to lose from no rule at all. (The last column depends on how often one trades: the more often, the worse.)

## 3. Markets that do not cost the same

A second currency, a wider spread or a tax on purchases can make one market three times as dear to trade as another. The limit extends to this case: every stock keeps its own two thresholds, with one common price for a place. Two markets of 300 stocks each, ten names, scores of the same quality:

| Cost ratios of the two markets | Limit | One hurdle, from the average cost | Half of each stock's own hurdle | Hurdle of the stock that is bought | Its share of picks from the cheap market |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 0.1 and 0.3 | 2.04 | 1.94 | 1.97 | 1.99 | 75% |
| 0.2 and 1.0 | 1.79 | 1.45 | 1.66 | 1.74 | 96% |
| 0.5 and 1.5 | 1.44 | 1.12 | 1.31 | 1.38 | 96% |
| 0.3 and 3.0 | 1.65 | 0.76 | 1.54 | 1.60 | 100% |

`round_trip_cost` of `TopPicksOptimizer` therefore takes a number or one cost per stock, and the hurdle of a replacement is the one that belongs to the stock to be bought. The consequence is worth knowing before one reads a list: with equally good forecasts nearly all picks come from the market that is cheap to trade, because there the money can follow the forecasts.

## 4. A plan before any backtest

```python
from factorlab.portfolio.optimization import plan_top_picks

plan_top_picks(n_assets=800, ic=0.02, half_life=90, volatility=0.28, capital=25_000, order_fee=3.4, cost_rate=0.002,
               ic_volatility=0.03, ic_error=0.01, common_tracking_error=0.055)
```

| Names | Cost of a replacement | Holding period, months | Orders a year | Return above the average stock before costs | Costs | After costs | Tracking error | Difference in compound growth | Break-even information coefficient | Ahead after 1, 3, 5 years |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 5 | 0.54% | 5.3 | 22 | 5.0% | 1.2% | 3.8% | 13.8% | 2.9% | 0.0078 | 58%, 63%, 67% |
| 10 | 0.67% | 6.5 | 37 | 4.5% | 1.2% | 3.2% | 10.6% | 2.7% | 0.0069 | 60%, 66%, 70% |
| 15 | 0.81% | 7.6 | 47 | 4.1% | 1.3% | 2.8% | 9.2% | 2.4% | 0.0069 | 60%, 66%, 70% |
| 20 | 0.94% | 8.7 | 55 | 3.8% | 1.3% | 2.5% | 8.5% | 2.1% | 0.0072 | 60%, 66%, 69% |
| 30 | 1.22% | 10.9 | 66 | 3.3% | 1.3% | 2.0% | 7.6% | 1.7% | 0.0081 | 59%, 64%, 67% |
| 40 | 1.49% | 13.3 | 72 | 2.9% | 1.3% | 1.6% | 7.2% | 1.3% | 0.0092 | 57%, 62%, 65% |

Going from 5 names to 20 costs a third of the return after costs and a quarter of the difference in growth, and takes the tracking error from 14% to 8%. The two balance: the odds of being ahead hardly change. Beyond 20 names an account of this size loses return, because the fixed fee weighs more, and gains little certainty. `ic_volatility` is the part of the risk that more names do not remove: the skill of the scores itself changes from month to month, for all picks at once (Qian and Hua 2004, Ding and Martin 2017). `ic_error` is the doubt about the average skill, and it matters more the longer the horizon.

The plan compares the list with the *average stock*. A capitalization-weighted index can be ahead or behind of that for a decade: from 2016 to 2026 the S&P 500 grew by 14.2% a year with dividends and the average of its members by 12.7%.

## 5. The optimizer

```python
from factorlab.portfolio.optimization import TopPicksOptimizer, ic_per_bar

optimizer = TopPicksOptimizer(
    n_names=10,
    half_life=63,                                   # of the scores, in bars: measure it, see below
    ic=ic_per_bar(0.02, horizon=21, half_life=63),  # signals are standardized scores; None if they are expected returns of one bar
    round_trip_cost=costs,                          # one number, or a Series by stock
    look_every=5,                                   # bars between two looks
    risk_model=risk_model,
    benchmark=index_weights,                        # default: the average stock
    groups=sectors, max_group_weight=0.30,
)
weights = optimizer.fit(returns).transform(scores, current_weights)
optimizer.diagnostics_["swaps"]                     # what was sold and bought, the gain a year, and the hurdle
```

It works in `BacktestEngine` like the other optimizers. Look as often as you like, once a week for instance: looking costs nothing, and the hurdle decides whether anything is traded. The half-life comes from the correlation of the scores with their own past, at a lag as long as the holding period:

```python
from factorlab.factors.analysis import factor_autocorrelation

rho = factor_autocorrelation(scores_by_date_and_asset, lag=63, method="pearson").mean()
half_life = -63 / np.log2(rho)
```

- **Weights.** Every place is worth the same. Prices then move the weights and nothing is traded to bring them back, except a pick that has grown above `max_weight` (one and a half places by default), which is cut to one place. New money, and what a sale leaves over, goes to empty places first, then to the smallest picks.
- **Risk.** A stock is judged by its expected return less what it adds to the variance *against the benchmark* (`risk_aversion`, in the convention of `ConstrainedMeanVarianceOptimizer`). This does not pull the list towards the index: with ten names the tracking error stays near 10%. It keeps the list from betting ten times on the same sector or style.
- **Limits per group.** `groups` takes one grouping, or several by name, each with its limit: `groups={"sector": sectors, "country": countries}, max_group_weight={"sector": 0.3, "country": 0.6}`. A limit stops purchases; it does not force a sale when prices have carried a group above it.
- **Missing scores.** A stock without a score today cannot be bought. For a pick that loses its score the last one counts, faded with the half-life: a gap of a few days is no reason to sell, and a pick that is no longer scored goes in the end. The optimizer remembers the scores of its earlier calls, so keep the same object from day to day. A pick that it has never seen with a score is kept and named in `diagnostics_["without_score"]`. A pick without a risk forecast is sold, with a warning. When fewer than twice `n_names` stocks have a score, nothing is replaced.
- **Closed exchanges.** With two markets one of them is closed on some days. `BacktestEngine` then tells the optimizer which picks cannot be traded (`hold_fixed`), so that they stay and their places are not filled a second time, and shows it the whole market, the closed part without scores, so that their risk still counts. Outside the engine do the same: leave the stocks of the closed exchange in `returns`, give them no score, and call `optimizer.hold_fixed(weights_of_those_picks)` before `transform`.

## 6. Comparing rules on real returns with a planted skill

With an information coefficient of 0.02 a decade of returns cannot tell a good rule from a bad one: the difference drowns in luck. `PlantedSignals` therefore builds scores from the stocks' own *future* returns and noise, in proportions that give the information coefficient asked for, on the real returns with their crises and their few giant stocks. The same noise without the skill is the placebo. The difference between the two runs is what a rule keeps of the skill, and the placebo alone shows costs and unintended bets.

```python
import numpy as np

from factorlab.research import PlantedSignals, skill_kept

bench = PlantedSignals(specific_returns, half_life=63, horizon=21, universe=members)
planted = 0.03
measured = np.mean([bench.realised_ic(bench.scores(planted, d), total_returns) - bench.realised_ic(bench.scores(0.0, d), total_returns)
                    for d in range(8)])                      # 0.0205: what 0.03 on specific returns is worth against total returns
table = skill_kept(run, bench, ics=planted * 0.02 / measured, draws=12, baseline="hurdle")      # run(scores): net returns by rule
```

An information coefficient is only as clear as the returns it is measured on. Against total returns, which is how most people measure it, the same skill reads a third lower than against the specific returns in which it was planted. In this guide 0.02 always means the rank correlation with total returns over 21 days.

The members of the S&P 500 from January 2016 to December 2026, returns with delistings, the skill planted in the specific returns of the factor risk model and set so that the rank correlation with the *total* returns of the next 21 days is 0.02, a half-life of 63 days, one look a week, 25,000 in the account, 3.40 per order plus 0.20% of its value, `TopPicksOptimizer` with the factor risk model and the capitalization-weighted index as benchmark, 12 draws of the noise. Growth is compound and after costs. Two standard errors stand in brackets: the first over the draws, for this decade; the second over time, for another decade like it.

| Rule | Growth a year | Without skill | Ahead of the first rule, points a year | Skill kept, points a year | Costs | Orders a year | Volatility | Beta | Tracking error |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **10 names, hurdle from `replacement_band`** | 14.5% | 9.6% |  | 4.3 (0.7, 0.7) | 1.7% | 53 | 22% | 1.08 | 10.8% |
| 10 names, any better stock replaces a pick | 6.4% | 0.9% | -8.1 (1.1, 0.9) | 5.3 (0.4, 0.4) | 11.2% | 337 | 22% | 1.07 | 10.7% |
| 10 names, a look a month | 15.5% | 9.9% | +1.4 (0.6, 0.8) | 4.9 (0.5, 0.5) | 1.5% | 47 | 22% | 1.08 | 10.9% |
| 5 names | 15.8% | 9.7% | +1.4 (0.9, 1.2) | 5.5 (0.7, 0.9) | 1.6% | 30 | 23% | 1.07 | 13.6% |
| 20 names | 13.7% | 9.1% | -0.8 (0.6, 0.7) | 4.1 (0.3, 0.4) | 1.8% | 79 | 21% | 1.07 | 8.4% |
| 30 names | 13.3% | 9.6% | -1.1 (0.6, 0.8) | 3.4 (0.2, 0.2) | 1.8% | 95 | 20% | 1.06 | 7.4% |
| 10 names, `risk_aversion=0` | 18.8% | 12.1% | +4.3 (1.0, 3.0) | 5.8 (0.8, 0.6) | 1.9% | 59 | 29% | 1.29 | 18.6% |
| 10 names, `risk_aversion=0.5` | 14.1% | 9.5% | -0.4 (0.7, 1.1) | 4.1 (0.6, 0.5) | 1.8% | 55 | 24% | 1.14 | 12.7% |
| 10 names, `risk_aversion=3` | 13.7% | 10.2% | -0.8 (0.8, 1.4) | 3.1 (0.5, 0.5) | 1.4% | 43 | 20% | 1.03 | 8.0% |
| 10 names, total variance (`benchmark=None`) | 12.9% | 7.5% | -1.5 (0.8, 1.4) | 4.9 (0.7, 0.6) | 1.7% | 54 | 20% | 0.94 | 11.6% |
| S&P 500, weighted by capitalization | 14.2% | | | | | | | | |
| Average member | 12.7% | | | | | | | | |

- **The hurdle is worth 8 points of growth a year** against a list that always follows the best scores (errors 1.1 and 0.9). It gives up a fifth of the skill, and a seventh of the costs is left.
- **Everything else is small next to it.** The number of names, how often one looks, the weight of risk and the benchmark move growth by 0.4 to 1.5 points, with errors as large as that. They are choices about how rough the ride may be. A look a month has cost nothing here; in simulation it costs a twentieth of the return (section 1), which these runs cannot see.
- **More return without a risk term is mostly more risk.** With `risk_aversion=0` the list has a beta of 1.3 and a tracking error of 19%. More than half of its extra growth is there without any skill as well: the decade was good to volatile stocks. The error over time says how little that promises.
- **A skill of 0.02 brought the list level with the index in this decade, and not ahead of it**: 0.2 points a year above the capitalization-weighted index (error over time 2.2) and 1.8 above the average member (1.5). It takes 0.03 to be 3.9 points ahead (2.6). Without skill the list grows 3.1 points a year less than the average member (1.6), of which 1.7 are costs.
- **The predicted tracking error (9.8%) is a little below the realised one (10.8%)**, as it must be for a portfolio chosen for its forecasts; `AlphaAlignedRiskModel` corrects for it.

What if the skill is not what one takes it for? Ten names, the hurdle and the weight of the forecasts from the information coefficient that the optimizer is given:

| True information coefficient | The one given to the optimizer | Growth a year | Without skill | Skill kept, points a year | Costs | Orders a year | Tracking error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.01 | 0.01 | 12.6% | 10.6% | 1.8 (0.5, 0.5) | 0.9% | 30 | 8.8% |
| 0.01 | 0.03 | 12.5% | 9.6% | 2.6 (0.5, 0.5) | 2.1% | 66 | 11.8% |
| 0.02 | 0.01 | 14.2% | 10.6% | 3.2 (0.8, 0.5) | 0.9% | 30 | 8.8% |
| 0.02 | 0.02 | 14.5% | 9.6% | 4.3 (0.7, 0.7) | 1.7% | 53 | 10.8% |
| 0.02 | 0.04 | 14.8% | 10.0% | 4.3 (0.6, 0.5) | 2.5% | 77 | 12.6% |
| 0.03 | 0.03 | 18.2% | 9.6% | 7.5 (0.6, 0.6) | 2.1% | 66 | 11.8% |

Growth is nearly the same whether the skill is taken for a half or for the double of what it is: what a lower hurdle adds in skill it costs in trades. Orders, costs and tracking error are not the same. A list that takes a skill of 0.01 for 0.03 pays twice the costs and runs a third more risk for the same growth, so in doubt the lower number is the better one.

## 7. The odds

How often is such a list ahead of the index after one, three or five years? Members of the S&P 500 from 2016 to mid 2026, weekly looks, an account of 25,000 with a fee of 3.40 per order plus 0.20% of its value, scores with a half-life of 14 weeks, 40 draws of the noise, every possible starting week (from a faster simulator that applies the same rule to portfolio weights):

| Names | Information coefficient over 21 days | Ahead of the average stock after 1, 3, 5 years | Ahead of the capitalization-weighted index after 1, 3, 5 years |
| ---: | ---: | :--- | :--- |
| 5 | none | 38%, 29%, 26% | 32%, 23%, 20% |
| 5 | 0.01 | 52%, 50%, 45% | 44%, 37%, 36% |
| 5 | 0.02 | 58%, 58%, 57% | 50%, 49%, 50% |
| 5 | 0.03 | 61%, 67%, 68% | 55%, 60%, 62% |
| 10 | none | 37%, 25%, 17% | 29%, 15%, 11% |
| 10 | 0.01 | 52%, 53%, 51% | 44%, 38%, 40% |
| 10 | 0.02 | 57%, 59%, 60% | 47%, 44%, 48% |
| 10 | 0.03 | 65%, 71%, 74% | 55%, 57%, 63% |
| 20 | none | 36%, 23%, 15% | 27%, 11%, 7% |
| 20 | 0.01 | 51%, 48%, 40% | 39%, 28%, 24% |
| 20 | 0.02 | 56%, 57%, 54% | 44%, 39%, 40% |
| 20 | 0.03 | 65%, 73%, 79% | 53%, 55%, 65% |

A list without skill loses to the index more surely the longer it runs, because it pays costs and carries risk that earns nothing. With an information coefficient of 0.02, which is a good result for a real signal, ten names beat the average stock in 60% of the five-year periods and the index in 48%: in this decade a handful of giant companies grew faster than the rest, and an equally weighted list holds few of them. A decade holds only two separate periods of five years, so the odds for five years are rough. The normal approximation in `plan_top_picks` gives about the same odds after one year, odds that are 3 to 8 points higher after three years and 6 to 17 points higher after five.

The lesson for reading a list of one's own: losing to the index for a year says almost nothing about the forecasts, and winning says no more. The information coefficient measured across all stocks (`factor_evidence`, `factorlab.research.anytime`) says far more in the same time.

## 8. What was tried and left out

- **Weights other than equal.** On the same test bench, weights in proportion to the forecast, to the score, to the inverse of the volatility, or from a full mean-variance solution kept no more of the skill than equal places, and the last two needed 20% to 70% more orders. A cap of 30% per sector cost nothing.
- **Other keys to rank by.** Expected return kept 3.9, 5.9 and 8.4 points a year of the same planted skill when the payoff of a score does not depend on volatility, grows with it, or grows with its square. The score alone kept 3.8, 4.6 and 4.7. The score divided by volatility, the expected growth (forecast less half of the *total* variance) and the probability of beating the index within a few years kept only 2.1 to 3.7. Twenty real signals could not say which of the three worlds is the true one. Expected return needs the correction for active risk, because on its own it picks volatile stocks (tracking error 16% instead of 11%).
- **Total variance instead of active variance.** It counts the risk of the market and not the return for bearing it. The list fills with stocks of low beta (0.9 instead of 1.05) and grows less.
- **Ranking by the upper end of a forecast interval, or by the probability of being among the best.** Proposed for long-short portfolios; for a long-only list both reward uncertainty. When every forecast has the same precision they change nothing.
- **Stop-losses.** They add return only if losses predict further losses (Kaminski and Lo 2014), and in single stocks they have not. A pick leaves for the same reason it came: its score.
- **Partial trades.** Right for costs in proportion to the amount, wrong for a fee per order.

## 9. Limits

- The limit and the hurdle are exact for scores that fade exponentially at one common rate, watched all the time. Scores with a fast and a slow part should be split, or the half-life measured at the horizon of the holding period (months, not days).
- The skill is an input. Taken for higher than it is, the hurdle looks low and the list trades more and runs more risk for no more growth (section 6). If in doubt take the lower end of what was measured.
- The planted scores know the future. They compare rules; they are no evidence that any real signal has this skill, and the growth figures of section 6 are no forecasts. What that test does not say:
  - It is one market and one history, a decade in which the largest companies led. More draws of the noise do not make the history longer.
  - The skill sits in the specific returns of the same risk model that the optimizer uses, so avoiding factor risk costs no skill, and the risk forecasts are better than those of a model that has to be guessed.
  - The payoff of a score grows with the volatility of the stock, which is what the optimizer assumes.
  - The rules are told the true half-life and, except where the table says otherwise, the true information coefficient, and the skill is the same in every year.
  - The fixed fee stays the same share of the account. Taxes, interest on cash and prices worse than the closing price by more than the 0.20% are left out.
- Costs are linear in the size of a trade plus a fee per order. Market impact is not included, which is right for accounts up to a few hundred thousand in large stocks and wrong for micro-caps.
- `TopPicksOptimizer` works with weights, not with whole shares, and taxes on gains are not part of the hurdle.
- Section 3 assumes equally good forecasts in both markets. If the dear market is easier to forecast, its scores should carry a higher expected return, which the optimizer takes when the signals are expected returns (`ic=None`).

## References

- Chernoff, H. and Petkau, A. J. (1986). Numerical Solutions for Bayes Sequential Decision Problems. *SIAM Journal on Scientific and Statistical Computing*, 7(1), 46–59.
- Whittle, P. (1988). Restless Bandits: Activity Allocation in a Changing World. *Journal of Applied Probability*, 25A, 287–298.
- Dixit, A. (1989). Entry and Exit Decisions under Uncertainty. *Journal of Political Economy*, 97(3), 620–638.
- Qian, E. and Hua, R. (2004). Active Risk and Information Ratio. *Journal of Investment Management*, 2(3).
- Ding, Z. and Martin, R. D. (2017). The Fundamental Law of Active Management: Redux. *Journal of Empirical Finance*, 43, 91–114.
- Novy-Marx, R. and Velikov, M. (2016). A Taxonomy of Anomalies and Their Trading Costs. *Review of Financial Studies*, 29(1), 104–147. The buy/hold range, the most effective of the simple ways to save costs.
- Kaminski, K. and Lo, A. W. (2014). When Do Stop-Loss Rules Stop Losses? *Journal of Financial Markets*, 18, 234–254.
- Altarovici, A., Muhle-Karbe, J. and Soner, H. M. (2015). Asymptotics for Fixed Transaction Costs. *Finance and Stochastics*, 19(2), 363–414.
