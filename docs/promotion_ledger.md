# When may a rule followed on paper start trading? The promotion ledger

`factorlab.research.promotion` answers one question of a research process that never ends: a rule is put
on paper, its record is read every day, new rules keep being added, and the first one whose numbers
convince gets money. How convincing must the numbers be, so that a rule without any edge is almost never
promoted?

`TrialRegistry` cannot answer it. It judges a search that has ended, from backtests. Here the search goes
on, the data are new, and the record is read daily. Every statistic with a fixed sample size fails under
that routine: read every day, a 5% test promotes a rule without an edge sooner or later with near
certainty, and each new candidate is one more chance.

The module implements the protocol of Benhamou, Ohana, Guez, Setrouk, Saadi and Jacquot (2026) on top of
the betting tests of `factorlab.research.anytime`, adds the arithmetic of how long a promotion takes, and
an alarm for the time after it. This guide gives the protocol, the use, what it costs in years, and what
it did on nine years of real factor returns.

## 1. The protocol

1. **Birth.** A candidate is registered with its definition (hashed: a changed rule is a new candidate), a
   birth date, a scale for its returns fixed from data before birth, and a share `pi` of a lifetime
   budget. The shares of all candidates ever registered sum to at most one. Abandoning a candidate
   refunds nothing, and a restart is a new candidate with a new share.
2. **Evidence.** Only returns after birth count. Each return, net of costs, becomes a bounded score
   `Y = clip(r / scale, -1, 1)`. The evidence is the capital of a bettor who spreads one unit over five
   fixed bets, `E_t = mean_k prod_s (1 + lambda_k Y_s)` with `lambda` in 0.025, 0.05, 0.10, 0.20, 0.35. It
   starts at one, is never reset and never restricted to a recent window.
3. **Promotion.** The candidate is promoted on the first day `E_t >= 1 / (alpha * pi)`. Trading may start
   the session after.

If the score of a candidate never had a positive mean given the past, its evidence is a bet at fair or
unfavourable odds, and the chance that it ever reaches `1 / (alpha * pi)` is at most `alpha * pi` (Ville's
inequality). Summed over the candidates, **the chance of ever promoting any rule without an edge is at
most `alpha`**. That holds however the candidates depend on each other, whenever they are born (a birth
may react to everything seen so far), and however often the ledger is read.

Three things the guarantee leaves to you, because the ledger cannot see them: the returns must be net of
the costs declared at birth; a return must be recorded whatever its sign, on every day the rule ran; and a
rule that was changed must be registered again, under a new name and with a new share.

Two things the guarantee does not say:

- It is about the clipped score. A rule that earns a little on most days and loses several times `scale`
  on rare days can have a positive clipped mean and a negative mean return. `status()` shows the share of
  observations cut (`clipped_share`) and the return the cut removed (`clipped_return`).
- It says nothing about the edge lasting. Section 5 is about that.

## 2. Use

```python
import numpy as np, pandas as pd
from factorlab.research import PromotionLedger

ledger = PromotionLedger(alpha=0.05, path="promotions.json")     # loaded if the file exists, saved on every change

# birth: the definition is frozen, the scale comes from the backtest, a quarter of the budget is spent
ledger.register(
    "momentum_v1",
    definition={"signal": "mom_12_1", "universe": "sp500", "top": 20, "rebalance": 21, "costs": "fineco_under30"},
    birth="2026-12-31",                    # the last date the design may have used
    share=0.25,
    pre_birth_returns=backtest_returns,    # fixes the scale: the larger of 0.5% and the 99.5th percentile of |return|
    healthy_mean=0.0002,                   # optional: the mean daily return it is expected to keep after promotion
)

# every day the rule ran, whatever the result
ledger.record("momentum_v1", 0.0031, date="2027-01-04")
ledger.record_all("2027-01-05", {"momentum_v1": -0.0012})

ledger.status()        # state, share, boundary, evidence, progress, years_left, Sharpe ratio, clipped share ...
ledger.promoted()      # names, in the order of promotion
ledger.events()        # births, promotions, alarms, abandonments with their dates
```

The file is append-only in effect: dates must follow each other, a value recorded once cannot be changed,
each candidate's returns are chained by a hash, and a file whose returns were edited, or that is opened
with another `alpha` or another grid of bets, is refused.

`share` can be any number decided at birth. `fraction_of_remaining=0.25` spends a quarter of what is left,
which never runs out but gives later candidates ever higher boundaries. `ledger.remaining()` is the budget
left.

## 3. What it costs: years

The evidence of a rule with an annual Sharpe ratio `SR` grows by about `SR^2 / 2` a year in logs, and the
boundary is `ln(1 / (alpha * pi))`. Expected years to promotion at `alpha` 5%, normal daily returns and a
scale of three standard deviations (`years_to_promotion`), and the chance of being promoted within 3, 5
and 10 years (`promotion_odds`, 4,000 simulated paths):

| Sharpe ratio | Share | Boundary | Expected years | Within 3 years | Within 5 | Within 10 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 1 | 20 | 33.8 | 6% | 11% | 22% |
| 0.5 | 1/4 | 80 | 45.9 | 1% | 3% | 9% |
| 0.5 | 1/12 | 240 | 55.3 | 1% | 1% | 4% |
| 1.0 | 1 | 20 | 8.3 | 23% | 42% | 73% |
| 1.0 | 1/4 | 80 | 11.5 | 9% | 23% | 54% |
| 1.0 | 1/12 | 240 | 13.8 | 3% | 13% | 39% |
| 1.5 | 1 | 20 | 3.6 | 53% | 79% | 99% |
| 1.5 | 1/4 | 80 | 5.0 | 30% | 62% | 94% |
| 1.5 | 1/12 | 240 | 6.1 | 18% | 47% | 89% |
| 2.0 | 1 | 20 | 2.1 | 82% | 97% | 100% |
| 2.0 | 1/4 | 80 | 2.9 | 62% | 91% | 100% |
| 2.0 | 1/12 | 240 | 3.5 | 46% | 85% | 100% |
| 3.0 | 1 | 20 | 1.1 | 99% | 100% | 100% |
| 3.0 | 1/12 | 240 | 1.8 | 94% | 100% | 100% |

Two readings. A rule with a Sharpe ratio of 0.5 after costs, which is what a good single equity factor
earns, cannot be promoted in a working lifetime by its daily returns alone: the protocol is honest about
what new data can show, and the same arithmetic binds any other valid test. And the budget is cheap next
to the edge: cutting the share from 1 to 1/12 adds about two thirds to the wait, while halving the Sharpe
ratio multiplies it by four. It pays to register few, strong candidates, and the budget does not forbid
registering many.

`plan_budget` splits a budget before anything is registered. Given expected Sharpe ratios and a horizon,
it funds the candidates that can make the horizon, cheapest first, and splits what is left so that the
sum of the expected waits is smallest:

```python
from factorlab.research import plan_budget
plan_budget({"a": 2.0, "b": 1.5, "c": 1.0, "d": 0.5}, horizon_years=10)
#    expected_sharpe  min_share  share  boundary  years  funded
# a              2.0      0.000  0.146     137.2    3.2    True
# b              1.5      0.002  0.274      73.0    4.9    True
# c              1.0      0.481  0.580      34.5    9.6    True
# d              0.5     11.631  0.000       inf    inf   False
```

The weakest candidate that can still make the horizon gets most of the budget, and the one that cannot
make it gets none.

Normal returns are a fair guide to the wait, not to the odds within a horizon. `promotion_odds(...,
returns=r, scale=s)` resamples the rule's own returns in blocks, moved to the Sharpe ratio asked for.
Section 4 shows by how much the answer moves.

## 4. On nine years of real factor returns

The sample is the 120 equity factors of the library on the point-in-time S&P 500, long-short, net of
costs. Each factor's scale is fixed on 2016 and 2017 (503 days; the median scale is 1.88% a day, 3.5
standard deviations). The record runs from 2 January 2018 to 11 December 2026, 2,249 days.

**Replay.** All 120 registered at birth with equal shares (boundary 2,400): no promotion. The largest
evidence at the end is 3.7 (`rd_to_market`, Sharpe ratio 0.72 over the record); the highest ever reached
was 14.8 (`margin_stability_moat`, which then fell back to 0.56). Only the 12 best factors of 2016 and
2017 registered (boundary 240): no promotion, largest evidence 3.7. That agrees with what the factor zoo
test says of the same data: none of the 120 holds after costs and correction.

A t-test at 5%, one-sided, read every day on the same records promotes 34 of the 120 factors, half of
them within 231 days. After their promotion those 34 have a median Sharpe ratio of -0.05, and 44% of them
a positive one.

**Rules without an edge.** Each factor's daily returns with their signs flipped by one coin per day for
all factors, which removes every mean and keeps volatility clustering, fat tails and the correlation
between factors. Share of 2,000 such histories in which at least one factor is promoted:

| Rule | 120 candidates | 12 candidates |
|---|---:|---:|
| Ledger, `alpha` 5% | 0.3% | 1.4% |
| Each record against a boundary of 20, no budget | 66.9% | 16.5% |
| t-test at 5% read daily | 100% | 98.5% |

The ledger is far inside its 5%: the bound must hold for the worst distribution, and real returns are
not that.

**Rules with an edge.** The same histories with a constant mean added to each of the 12 factors, share
1/12, 8.9 years:

| Sharpe ratio added | Promoted, per candidate | Median years to promotion, if promoted |
|---:|---:|---:|
| 1.0 | 51% | 5.9 |
| 1.5 | 93% | 3.6 |
| 2.0 | 99.9% | 2.0 |
| 3.0 | 100% | 1.2 |

**Why the odds differ from the normal case.** At a Sharpe ratio of one, normal returns give 34% within
8.9 years where the resampled real returns give 49%. Taking the real returns apart (mean over the 12
factors):

| Returns simulated as | Promoted within 8.9 years |
|---|---:|
| Normal | 34% |
| Real, drawn day by day with random signs (fat tails only) | 42% |
| Real, in their order with one sign per day (fat tails and volatility clustering) | 49% |
| Real, drawn day by day as they are (fat and lopsided tails) | 31% |

Fat tails and volatility clustering both help, because quiet periods give scores far inside the bounds,
where the larger bets earn more. Lopsided tails hurt: the scale is fixed before birth, and a factor whose
large days are mostly gains loses more to the cut than it keeps (the cut removes 0.12 of annual Sharpe
ratio on average in this sample, 0.35 at worst). By factor the last line ranges from 15% to 56%. So read
`clipped_return` in `status()`, and ask `promotion_odds` with the rule's own returns before registering
it.

## 5. After a promotion: the alarm

`decay_detector`, and `healthy_mean` in `register`, raise an alarm when a record stops being consistent
with an expectation declared in advance (an e-detector, Shin, Ramdas and Rinaldo 2024). The promise is of
another kind than the promotion's: not "the chance of ever raising a false alarm is small", which no
monitor can keep for ever and still detect anything late, but "false alarms are rare": while the rule
earns its declared mean, the average time to a false alarm is at least `1 / alpha` observations. The
default is twenty years of daily data.

What it can find, measured on simulated normal daily returns for a rule that is declared at a Sharpe
ratio of 0.5, earns 1.0 for five years and then changes (2,000 paths):

| Setting | False alarm in 5 years, still earning 1.0 | Fall to 0 found within 3 years | Fall to -1 | Fall to -2 | Median delay, fall to -1 |
|---|---:|---:|---:|---:|---:|
| Shiryaev-Roberts, 1 / `alpha` = 1,260 | 23% | 84% | 100% | 100% | 0.8 years |
| Shiryaev-Roberts, 2,520 | 5% | 47% | 94% | 100% | 1.3 |
| **Shiryaev-Roberts, 5,040 (default)** | 1% | 19% | 79% | 99% | 2.0 |
| Shiryaev-Roberts, 12,600 | 0.2% | 7% | 55% | 96% | 2.8 |
| CUSUM, 1,260 | 0% | 0% | 13% | 68% | 5.5 |
| CUSUM, 63 | 0.2% | 6% | 52% | 95% | 2.9 |
| CUSUM, 20 | 2% | 19% | 74% | 99% | 1.9 |

The alarm is a tripwire for a rule that turns clearly bad, not a test of whether an edge has halved.
Daily returns cannot tell a Sharpe ratio of 0 from one of 0.5 in less than decades, whatever the method,
and every setting that finds the fall to zero quickly also stops a healthy rule often. The two forms lie
on the same curve: the CUSUM form is the stricter reading of the same evidence, so it needs a much larger
`alpha` for the same behaviour (`decay_kind="cusum"`, `decay_alpha=1/20` behaves like the default).
Qu, Chen and Wang (2026) retire factors with the Shiryaev-Roberts form at a level of 1,260 sessions, the
first line of the table: it finds a decay soonest and stops a rule that is doing well about once in four
times within five years.

After an alarm the state of the candidate is `alarm`. What follows is a decision, not a rule of the
ledger: look at the rule, then `restart_monitor` to keep it with a new detector, or `abandon`.

`factorlab.research.anytime.retirement_betting_test` is a different instrument for the same worry: a test
whose chance of ever retiring a viable rule is at most `alpha`. That stronger promise is paid for with
power against a late decay, since a change after many years has to overcome the small share of the stake
left for it.

## 6. The shortlist

`ledger.shortlist(alpha)` is a wider net than promotion. Among the candidates it lists, the expected
share without an edge is at most `alpha`: a false discovery rate, where promotion bounds the chance of a
single error. It is for looking, not for funding.

The procedure is the e-value form of Benjamini and Hochberg's (Wang and Ramdas 2022), with each candidate
weighted by its share of the budget: with `k` the largest number such that `k` candidates have
`share * evidence >= 1 / (alpha * k)`, those `k` are listed. With `k = 1` that is the promotion rule, so
the list holds the promotions that still stand and adds to them when several candidates are strong at
once. Two candidates with shares 1/2 and 1/8 and evidence 30 and 100 are both listed at 5%, though
neither is past its own boundary (40 and 160).

The shares are what keeps the list honest in a ledger whose number of candidates depends on what was
seen. It holds under any dependence between candidates, with births that react to the past, and at a
reading time chosen by any rule that looks only at the past (Wang, Dandapanthula and Ramdas 2025 give
the condition: the evidence of each candidate must be a fair bet given everything recorded, not only its
own record, which is how the ledger defines a rule without an edge). It does not hold for the union of
the lists of several days. On the replay of section 4 the list is empty at 10%.

`factorlab.research.anytime.online_ebh_discoveries` is the general form of the same procedure for any set
of e-values, with a fixed number of slots in place of shares.

## 7. What was checked against the sources

- Benhamou and others (2026) was read in full (author preprint, accepted at ICAIF 2026): the score and
  the default scale, the grid of bets and the equal mixture (their equation 4), the budget shares and
  their sum (equation 5), the boundary (equation 6), Theorem 1 and the statement that abandoning refunds
  nothing and a restart is a new candidate (Proposition 2). The paper gives no code, so nothing was
  compared with an implementation of theirs. One passage of the paper contradicts its own table 5 on a
  figure of the market replay, which does not touch the method.
- Their numbers and ours are not the same experiment. They report, on simulated rules without an edge, at
  least one promotion in 94.5% of runs for a repeated test at 5% and in 0.0% for the gate, and a median
  of 2,327 sessions to promote an edge of 15 basis points a day at 70% power. Ours are in section 4.
- Shin, Ramdas and Rinaldo: the definition of an e-detector, the Shiryaev-Roberts and CUSUM recursions,
  the average-run-length theorem and the statement that mixtures of e-detectors are e-detectors were read
  in the arXiv version 4 (sections 1 and 2); the journal record was read on the journal's page. The
  factor used here for the null "the mean is at least the declared one", `1 - lambda (Y - m0)`, is ours;
  it is non-negative and has a mean of at most one under that null, which is all the theorem needs.
- Qu, Chen and Wang (2026) and Wang, Dandapanthula and Ramdas (2025) were read for the passages used
  here: the retirement alarm and its level, the list by false discovery rate over a fixed number of
  slots, and the condition under which the procedure stays valid at a reading time chosen from the data.
  The weighting of the shortlist by budget shares, and the argument that it survives births that react
  to the past, are ours: the unspent budget and the shares times the evidence of the candidates without
  an edge add up to a fair bet that starts at one.
- The tests check Ville's bound on 4,000 simulated histories against a daily t-test, adaptive births with
  a budget on 300 simulated research programs (promotions and shortlist), the average run length of both
  detector forms, and the false discovery rate of the weighted procedure under dependence.
- `years_to_promotion` follows the growth of the mixture along its expected path. It is within about 10%
  of the simulated mean wait and is not a median; the odds within a horizon come from simulation
  (`promotion_odds`), because a closed formula for them was tried and was too pessimistic where it
  matters, in the lucky paths.

## Limits

- One sample of real returns, one universe, and a null made by flipping signs. Rules with returns of
  another kind (options, carry with crash risk) are exactly the ones the cut treats worst.
- The scale is fixed at birth from the backtest. A rule whose volatility doubles afterwards is cut more,
  which lowers its evidence and is conservative, but the wait then is longer than section 3 says.
- Nothing here uses cross-sectional information, such as the daily rank correlation between scores and
  returns, which is measured more precisely than a portfolio return and could shorten the wait. The
  daily rank correlation overstates what the scores earn on this data, so it is not a drop-in
  replacement.

## References

- Benhamou, E., Ohana, J.-J., Guez, B., Setrouk, E., Saadi, C. and Jacquot, T. (2026). Can We Stop the
  Backtest Yet? Anytime-Valid Promotion Tests for Adaptive Financial Research Agents. arXiv:2611.03384.
- Qu, B., Chen, M. and Wang, L. (2026). Propose, Don't Judge: An Anytime-Valid Referee for LLM Agents
  That Mine Investment Factors. arXiv:2609.27051.
- Shin, J., Ramdas, A. and Rinaldo, A. (2024). E-detectors: a nonparametric framework for sequential
  change detection. The New England Journal of Statistics in Data Science 2(2), 229-260.
  arXiv:2203.03532.
- Ville, J. (1939). Etude critique de la notion de collectif. Gauthier-Villars.
- Wang, H., Dandapanthula, S. and Ramdas, A. (2025). Anytime-valid FDR control with the stopped e-BH
  procedure. arXiv:2502.08539.
- Wang, R. and Ramdas, A. (2022). False discovery rate control with e-values. Journal of the Royal
  Statistical Society B 84(3), 822-852.
