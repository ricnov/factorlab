# Signals on trial: two signals followed on paper

The daily script (`--account fineco`) follows two stock signals on paper. **They change no pick, no order and no forecast.**
Both did well from 2015 to 2026, but that is why they were chosen: more than a hundred signals were tested on those years,
and the best of so many looks good by luck alone. Only months that nobody had seen can settle it, so the rule was written down
on 27 December 2026, before the first list that counts.

| Signal | Buys | Where it comes from |
|---|---|---|
| `rd_to_market`, research spending against market value | companies that spend much on research for what the market pays for them | Chan, Lakonishok and Sougiannis (2001); the best of the [factor zoo](equity_factor_zoo.md) |
| `abnormal_fund_ownership`, active funds hold more than usual | companies of which hedge-fund-like managers hold more than they did over the year before | Chen, Da and Huang (2019); the best of the [ownership factors](ownership_factors.md) |

## On the page

The section *Signals on trial, on paper only* stands after the skill of the forecasts.

| Column | What it tells you |
|---|---|
| Followed since | The first purchase on paper: 4 January 2027 for the list of 31 December 2026. Until then the page shows a preview, which does not count |
| Ranking, before costs | All candidates, the good ones held long and the bad ones short, in proportion to their rank. It shows whether the signal says anything. It is a measure, not something to buy |
| Best fifth less average, after costs | What a buyer of the best fifth would have had, less all candidates with equal weights. Beside it, what the same rule earned a year in the past |
| Evidence | The odds against "it earns nothing or loses", from the ranking. 20 is what a verdict needs. It may be read every day without raising the chance of a false alarm ([anytime-valid evidence](anytime_valid_evidence.md)) |
| Verdict | *none yet*, *works*, *weaker than in the past*, or both of the last two |
| Years to a verdict | How long it takes if the signal is as good as in the past, or half as good |

Below the table stand the best ten names of each signal, and which of today's picks are in its best or its worst fifth. That is
information, not advice: nothing is known yet that would justify buying them for the signal.

## The rule

- **Candidates**: members of the S&P 500 at the last session of the month, with a value of the signal. In smaller US companies
  neither signal earned anything reliable, and research spending did not work in the Eurozone ([tests](stock_picking_tests.md)).
- **Purchase** at the close of the next session. A list is held for three months; one third of the money is renewed each month.
- **Fund holdings** of a quarter enter with the list of the third month after its end (September's with the one of 31 December).
  Reports are due after 45 days, but the SEC's file with all of them appeared 2 to 14 days after the end of February, May,
  August and November in 2024 to 2026: too late for a list of that month.
- **Costs** of the best fifth: 0.15% of each purchase and sale for companies above 10 billion dollars, 0.20% above 2 billion, 0.40%
  below, as in the tests. Fineco's costs of changing euros into dollars are not in it.
- **Verdicts**: *works* at odds of 20 to 1 against "earns nothing or loses", *weaker than in the past* at 20 to 1 against "at least as strong
  as from 2015 to 2026". Before *works* appears, neither signal should get a weight of its own in the forecasts.

## The same rule in the past

`SignalTrial` run over the S&P 500 of each day, January 2015 to 11 December 2026. This is the past the signals were chosen on, so
it is what to compare with, not evidence.

| | Research spending | Active funds |
|---|---:|---:|
| Ranking, before costs, a year | +7.2% | +3.3% |
| its Sharpe ratio (each day over the volatility of the 63 before) | 0.62 | 0.94 |
| Best fifth less average, after costs, a year | +4.0% | +1.6% |
| its volatility | 6.8% | 3.1% |
| Years to a verdict if this is the truth | 16 | 7 |
| Years to a verdict at half the strength | 62 | 27 |

PLACEBO

**Expect no quick answer.** Returns of published signals were 26% lower on data their authors had not seen and 58% lower after publication
(McLean and Pontiff 2016), so half the strength is the better guess. What the record gives in the first years is a warning if
a signal turns out worthless, and a rule that nobody can bend afterwards.

## The file

The record is `signal_trials.json` in the report folder. Keep it: it cannot be made again as it was. The script may be run
daily or once a month; days and lists in between are filled in by the same rule, from data that carry their publication
dates. A list is never changed once it is made, and a day is final five sessions later. When a source does not answer, or
a download has holes, the record waits and the page says why. Pages for a day in the past (`--as-of`), simulated prices and the
small universe (`--us-universe us_50`) leave it alone.

Research spending and fund holdings come from the SEC and need `SEC_USER_AGENT` ([data guide](free_data_layer.md)). The first run
downloads five quarters of fund holdings, about 500 MB, and takes some minutes longer; after that one file of about 110 MB
a quarter. `--no-signal-trials` switches the section off.

## In your own code

```python
from factorlab.research.signal_trial import SignalTrial, TrialData, TrialSignal

mine = TrialSignal("my_signal", "My signal", "what it buys", score=lambda data, day: ..., past_sharpe=0.8, past_buyer=0.02,
                   past_years="2015 to 2026", first="2027-01")
trial = SignalTrial.load("my_trial.json", [mine])
trial.advance(TrialData.from_panel(panel, members))          # makes the lists that are due, moves to the last session
trial.evidence("my_signal")                                  # odds, verdict, years needed
```

A changed definition needs a new `rule` text, and with it a new record: the old file is refused.

## Limits

- A share that leaves the market is taken out at its last price. A bankruptcy between two closes would be missed; in the S&P 500 that is rare.
- A ticker that changes its name counts as leaving and is back with the next list.
- The candidates of a list filled in late come from the download of that day. Yahoo no longer has some companies that have
  been taken over since; a month in which more than 5% of the members lack a price makes no list.
- Two signals, each with a chance of at most 5% of a false *works*, over the whole life of the record.

## References

- Chan, L., Lakonishok, J. and Sougiannis, T. (2001), "The stock market valuation of research and development expenditures",
  Journal of Finance 56(6), 2431-2456.
- Chen, Y., Da, Z. and Huang, D. (2019), "Arbitrage trading: the long and the short of it", Review of Financial Studies 32(4), 1608-1646.
- McLean, R. D. and Pontiff, J. (2016), "Does academic research destroy stock return predictability?", Journal of Finance 71(1), 5-32.
- Waudby-Smith, I. and Ramdas, A. (2024), "Estimating means of bounded random variables by betting", Journal of the Royal
  Statistical Society B 86(1), 1-27.
