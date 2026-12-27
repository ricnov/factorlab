# Signals on trial: two signals followed on paper

The daily script (`--account fineco`) follows two stock signals on paper. **They change no pick, no order and no forecast.**
Both did well from 2015 to 2026, but that is why they were chosen: more than a hundred signals were tested on those years,
and the best of so many looks good by luck alone. Only months that nobody had seen can settle it, so the rule was written down
on 27 December 2026, before the first list that counts. **Expect nothing from the second one**: in the 14 years before 2015 it did not work
([below](#the-active-funds-before-2015)).

| Signal | Buys | Where it comes from |
|---|---|---|
| `rd_to_market`, research spending against market value | companies that spend much on research for what the market pays for them | Chan, Lakonishok and Sougiannis (2001); the best of the [factor zoo](equity_factor_zoo.md) |
| `abnormal_fund_ownership`, active funds hold more than usual | companies of which hedge-fund-like managers hold more than they did over the year before | Chen, Da and Huang (2019); the best of the [ownership factors](ownership_factors.md) |

## On the page

The section *Signals on trial, on paper only* stands after the skill of the forecasts, with one column for each signal.

| Row | What it tells you |
|---|---|
| Followed since | The first purchase on paper: 4 January 2027 for the list of 31 December 2026. Until then the page shows a preview, which does not count |
| Ranking, before costs | All candidates, the good ones held long and the bad ones short, in proportion to their rank and without a bet on the market. It shows whether the signal says anything. It is a measure, not something to buy |
| Best fifth less average, after costs | What a large buyer of the best fifth would have had, less all candidates with equal weights. Beside it, what the same rule earned a year in the past |
| In other years or markets | What is known from years or markets the signal was not chosen on. It weighs more than the past figures above it |
| Evidence that it works | What 1 euro has become that was staked, day after day and at fair odds, on the ranking earning more than nothing. It starts at 1. 20 is needed, once, on a settled day. It may be read every day without raising the chance of a false alarm ([anytime-valid evidence](anytime_valid_evidence.md)) |
| Evidence that it is weaker than in the past | The same for a stake on the ranking being weaker than from 2015 to 2026 |
| Verdict | *none yet*, *works*, *weaker than in the past*, or both of the last two |
| Years until a verdict | How long *works* takes from the start if the signal is as good as in the past, or half as good (in half of the cases it takes longer), and how many years have passed |

How to read it:

- **Evidence is no probability.** Of five signals without any value one may reach 5 by luck, of twenty one may reach 20.
- **"None yet" says nothing for or against a signal.** It is what the page will show for years.
- **"Works" is about the ranking before costs.** It does not say that the best fifth pays: that is the row above, and it moves too much for a
  verdict of its own (20 to 30 years at the strength of the past).
- **The warning is as slow as the proof.** Of worthless signals with the past of research spending one in eight is flagged within five years and
  four in ten within ten; with the past of the active funds one in four and seven in ten.

Below the table stand the ten highest names of each signal, and which of today's picks are in its highest or its lowest fifth. That is
no advice to buy: nothing is known yet that would justify it.

## The rule

- **Candidates**: members of the S&P 500 at the last session of the month, with a value of the signal. In smaller US companies
  neither signal earned anything reliable, and research spending showed nothing in the Eurozone, where too few companies report it ([tests](stock_picking_tests.md)).
- **Purchase** at the close of the next session. A list is held for three months; one third of the money is renewed each month.
- **No bet on the market**: the weights of the ranking are made orthogonal to the betas of the 252 sessions before. Companies that do
  much research rise and fall more than the market; without this step the record would partly tell how the market did.
- **Market value** is that of the whole company for research spending. For what funds hold it is divided by the number of share classes in the
  download (Alphabet, Fox and News Corp have two); Berkshire, Brown-Forman and Lennar, of which only one class is read, count whole.
- **Fund holdings** of a quarter enter with the list of the third month after its end (September's with the one of 31 December).
  Reports are due after 45 days, but the SEC's file with all of them appeared 2 to 14 days after the end of February, May,
  August and November in 2024 to 2026: too late for a list of that month.
- **Costs** of the best fifth: 0.15% of each purchase and sale for companies above 10 billion dollars, 0.20% above 2 billion, 0.40%
  below, as in the tests. **Not in it: a broker's fee for each order, the cost of
  changing euros into dollars, and taxes.** The best fifth is about 45 shares (research spending) or 130 (active funds) at a time and some 500 or
  1,700 orders a year. At 3.95 dollars an order that is about 2,000 or 6,600 dollars a year, so nobody with a small account could have had this result.
- **Verdicts**: *works* at odds of 20 to 1 against "earns nothing or loses", *weaker than in the past* at 20 to 1 against "at least as strong
  as from 2015 to 2026". Before *works* appears, neither signal should get a weight of its own in the forecasts.

## The same rule in the past

`SignalTrial` run over the S&P 500 of each day, January 2015 to 11 December 2026. This is the past the signals were chosen on, so
it is what to compare with, not evidence.

| | Research spending | Active funds |
|---|---:|---:|
| Ranking, before costs, a year | +5.8% | +3.0% |
| its Sharpe ratio (each day over the volatility of the 63 before) | 0.68 | 0.94 |
| Best fifth less average, after costs, a year | +3.7% | +1.5% |
| its volatility | 6.9% | 3.1% |
| the same until the end of 2025 | +2.1% | +1.6% |
| Years to a verdict if this is the truth | 13 | 7 |
| Years to a verdict at half the strength | 52 | 27 |

Nearly half of what the best fifth of research spending gained in twelve years came in 2026 alone.

**Against chance.** Sixty random signals that change as slowly as these went through the same program and the same twelve years. Three reached
*works*, where the rule allows one in twenty; 46 were found *weaker than in the past* against the past of the active funds.

### The active funds before 2015

On 27 December 2026, after the rule above was fixed, the signal of the active funds was measured on years nobody here had looked at: fund reports from
1999 on and the S&P 500 of each quarter from October 2000 to December 2014, companies that no longer exist included. The rule and the limits were written down before the
first result. **The ranking lost 0.9% a year (t -1.1)**; the same crude measurement shows +2.2% for 2015 to 2026. A second program with another copy of the reports
found -0.5%, and -0.7% is left when all mistakes found since are repaired. By the limits set beforehand that is *clearly weaker*, and close to nothing.
The best fifth gained 0.5% a year on the average after costs in the first program and lost 0.5% in the second: nothing that chance does not explain. Details: [ownership factors, section 3](ownership_factors.md).

The good years of this signal were therefore probably luck of the choice for the most part. It stays on the page because following it costs nothing and its rule was
fixed before this test; the record can still surprise.

### What to expect

Luck alone gives the best of more than a hundred signals a Sharpe ratio of about 0.8 on these stocks and years, so the
truth may be half of the table, or nothing. For the active funds it is probably nothing. Returns of published signals were 26% lower on data their authors had not seen and 58% lower
after publication (McLean and Pontiff 2016). Research spending has more behind it than its twelve years: in the developed markets
outside the United States companies with much research earned 4.6% a year more than those with little from 1986 to 2025 (t 3.6, long and short, before
costs). In the euro area it showed nothing since 2016, where too few companies report it to rule it out ([tests](stock_picking_tests.md)). For someone
who only buys large US stocks for their research, half a point to one and a half points a year is a fair guess. If that is the truth, the proof would
take 80 years or more, so expect none for this signal. The record will not give a quick answer. What it gives is an honest one, by a rule
nobody can bend afterwards.

## The file

The record is `signal_trials.json` in the report folder. **Keep a copy of it**: it cannot be made again as it was. The script may be run
daily or once a month; days and lists in between are filled in by the same rule, from data that carry their publication dates. The
section is made after the picks and the orders are written, and an error in it only leaves a remark.

- A day is settled five sessions later. A list is final with the first settled day it is held; until then each run makes it again and takes the
  new one if that is more complete. A list that was filled in later is marked with the day it was made.
- A share has left the market when its prices end, or when two downloads at least five sessions apart lack it. Its last returns count even
  when the source has dropped the company since, if a run saw them. This is a reason to run the script often.
- When more than 5% of the prices or 20% of the values are missing, the record waits and the page says why. After 21 sessions the gap is taken as
  final: the days count without those shares, and a month without a list keeps the shares it had. The page names both.
- A source that does not answer at all is waited for as long as it takes, and the months are then filled in.
- Research spending waits when the companies' reports come from Yahoo instead of the SEC, because these figures have other
  definitions and dates. Both signals wait when the members of the index could not be read.
- Pages for a day in the past (`--as-of`), simulated prices and the small universe (`--us-universe us_50`) leave the record alone.

Research spending and fund holdings come from the SEC and need `SEC_USER_AGENT` ([data guide](free_data_layer.md)). The first run
downloads five quarters of fund holdings, about 500 MB, and takes some minutes longer; after that one file of about 110 MB
a quarter. `--no-signal-trials` switches the section off.

## In your own code

```python
import json
from pathlib import Path

from factorlab.research.signal_trial import SignalTrial, TrialData, TrialSignal

mine = TrialSignal("my_signal", "My signal", "what it buys", score=lambda data, day: ..., past_sharpe=0.8, past_ranking=0.04,
                   past_buyer=0.02, past_years="2015 to 2026", first="2027-01")
trial = SignalTrial.load("my_trial.json", [mine])
trial.advance(TrialData.from_panel(panel, members))          # makes the lists that are due, moves to the last session
Path("my_trial.json").write_text(json.dumps(trial.to_dict()))
trial.evidence("my_signal")                                  # odds, verdict, years needed
```

A changed definition needs a new `rule` text, and with it a new record: the old file is refused.

## Limits

- A share that leaves the market is taken out at its last price. A bankruptcy between two closes would be missed; in the S&P 500 that is rare. So
  is a halt of more than five sessions, after which a record that is moved daily has taken the share out at the old price.
- A price that only one download lacks, on the very day that is being settled, can drop a day's return of that share or count it twice.
- A ticker that changes its name counts as leaving and is back with the next list.
- The candidates of a list filled in late come from the download of that day. Yahoo no longer has some companies that have
  been taken over since. The page names shares that today's download lacks.
- Two signals, each with a chance of at most 5% of a false *works*, over the whole life of the record.

## References

- Chan, L., Lakonishok, J. and Sougiannis, T. (2001), "The stock market valuation of research and development expenditures",
  Journal of Finance 56(6), 2431-2456.
- Chen, Y., Da, Z. and Huang, D. (2019), "Arbitrage trading: the long and the short of it", Review of Financial Studies 32(4), 1608-1646.
- McLean, R. D. and Pontiff, J. (2016), "Does academic research destroy stock return predictability?", Journal of Finance 71(1), 5-32.
- Waudby-Smith, I. and Ramdas, A. (2024), "Estimating means of bounded random variables by betting", Journal of the Royal
  Statistical Society B 86(1), 1-27.
