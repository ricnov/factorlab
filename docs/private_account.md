# A private account in euro: top picks among US and euro-area shares and ETFs, at Fineco

`examples/daily_alpha_forecast_and_portfolio.py` normally plans one portfolio in one market. With
`--account fineco` it makes **one ranking and one account**: long only, in euro, over the S&P 500, the Nasdaq-100, the
50 large euro-area companies and the UCITS ETFs on US sectors, the Nasdaq-100, euro-area countries and banks. Every
share and ETF is compared by the return it is expected to have after the commissions, the currency spread and the taxes
on purchases and dividends of an account at FinecoBank (Italy).

The page opens with the **ten candidates with the highest expected return over the next six months** and then lists
the orders, in whole shares, that bring the account there. Broad index funds are the yardstick, not a pick.

## Quick start

```bash
# 1. A new account: 20,000 euro in cash
python examples/daily_alpha_forecast_and_portfolio.py --account fineco --fineco-plan standard --capital 20000

# 2. From then on: what the account really holds, read from a file
python examples/daily_alpha_forecast_and_portfolio.py --account fineco --fineco-plan standard --holdings my_account.csv

# 3. Once, and again when you change a setting: the same rules in the past (some minutes; stays in later reports)
python examples/daily_alpha_forecast_and_portfolio.py --account fineco --holdings my_account.csv --simulate

# 4. No money in yet: a hypothetical account that follows the orders day by day
python examples/daily_alpha_forecast_and_portfolio.py --account fineco --capital 20000 --paper --report-dir paper_account
```

**The account of this page is the money for picks.** Put into `--capital` or the holdings file only that part. An index
fund you want to keep stays out of the file: an account of picks would sell it.

On Windows write `examples\daily_alpha_forecast_and_portfolio.py`; the options are the same. Open
`factorlab_account/latest.html` afterwards.

Set your price list once instead of typing it every time: `FACTORLAB_FINECO_PLAN=trading` in the environment
(PowerShell: `[Environment]::SetEnvironmentVariable("FACTORLAB_FINECO_PLAN", "trading", "User")`).

US accounts and filings come from the SEC, which wants to know who asks: set `SEC_USER_AGENT` to a name and an e-mail
address as described in [the data guide](free_data_layer.md). Without it Yahoo's statements are used. API keys for
Finnhub, Tiingo or Massive are optional.

**How long it takes.** About a quarter of an hour on a computer with four cores: two or three minutes for the day's data,
the rest for the models of the 518 US shares. The first run needs about ten minutes more, because it downloads the
prices since 2021 and the accounts of 650 companies; keep the cache folder (`FACTORLAB_CACHE_DIR`). `--simulate` adds about
five minutes. `--us-universe us_50` is much faster.

## The price lists

| `--fineco-plan` | Account | Italy, Xetra, ETFs | Euronext shares | US shares |
|---|---|---:|---:|---:|
| `standard` (default) | current account, up to €100 of commissions a month | €19 | €19 | $12.95 |
| `band2` | €100 to €1,500 a month, and the first weeks of a new account | €9.95 | €12.95 | $9.95 |
| `band3` | €1,500 to €2,500 a month | €6.95 | €9.95 | $8.95 |
| `band4` | above €2,500 a month | €2.95 | €9.95 | $3.95 |
| `under30` | every holder under 30 | €2.95 | €9.95 | $3.95 |
| `trading` | Conto Trading | 0.19%, from €2.95 to €19 | 0.19%, from €9.95 | 0.19%, from €2.95 to €19 |

- **Dollars.** Every order in dollars converts at the market rate worsened by 0.0033 dollars per euro, once when you
  buy and once when you sell: about 0.3% each way. On an order of €2,000 that is more than the commission of the
  cheap price lists.
- **`--multicurrency`** is for an account with Fineco's Multicurrency service. The dollars of a sale stay in the
  account and pay for the next purchase, so only the net amount is changed. Write the dollars in a `CASH.USD` row.
- **`--free-etfs VUAA.MI,XNAS.MI`** names ETFs whose purchase is free this month. The bank's list changes every
  month, so the script does not know it.
- Sources: the bank's information sheet "Conto Fineco" of 11 February 2026 for the current accounts, and two reviews
  that report the sheet of 2 November 2026 for the Conto Trading. **Compare the first order with the cost preview of
  the bank's order ticket**; if they differ, trust the ticket and correct `FINECO_PLANS`.

**Taxes** of an investor who lives in Italy and is taxed by the bank: purchase tax on Italian (0.2%, 0.4% from 2027 as
the budget bill stands), French (0.4%) and Spanish (0.2%) shares; dividends taxed twice, by the company's country
and then 26% in Italy, which an accumulating fund avoids; 26% on realised gains, with losses set against later gains
on shares but not against gains on funds. This is a cost model, not tax advice.

## The holdings file

```text
ticker;shares;avg_cost
QDVE.DE;60;33,50
ENEL.MI;250;7,12
AAPL;10;182,40
CASH;1.500,00
CASH.USD;400
```

- Start from [`examples/my_account_template.csv`](../examples/my_account_template.csv).
- In a file with commas between the columns write decimal points: `7.12`, not `7,12`. If your spreadsheet writes decimal
  commas, use semicolons between the columns, as above.
- Tickers as on Yahoo Finance: `ENEL.MI` (Milan), `SAP.DE` (Xetra), `MC.PA` (Paris), `ASML.AS` (Amsterdam), `AAPL`.
- `avg_cost` is the average purchase price **in euro**. It may be left out; a sale is then planned as if it had no
  gain to tax. After a share split it falls with the number of shares; it also tells the script which of the two numbers
  a file has that was read on the day of the split.
- `CASH` is the money not invested. A number that can be read two ways, such as `1.500` where no decimal comma shows
  what the point means, is an error.
- Lines that start with `#` are notes. A share bought twice may have two lines.
- A number or a column that cannot be read stops the run with the line that is wrong. Nothing is guessed.
- A share outside the researched universe is listed, valued when Yahoo knows it, and left alone.
- Exchanges trade whole shares: of 7.5 shares the script plans with 7 and says so.
- **After a share split** correct the number of shares. The page notices the split and says `DO NOT TRADE` until you
  do. A spin-off changes old prices too but not your number of shares: run once with `--shares-checked GE`.
  Free shares (one new share for ten held, say) are a small split: the page asks for the new number and lets you trade.
  Until the file has the new number, the record of [your own account](#where-the-result-comes-from) stands still, and the
  page says so.

Update the file after every order that was really filled. The script never sees your account.

## Reading the page

| Part | What it tells you |
|---|---|
| `DO NOT TRADE` | Shown first, with exit code 3, when the data are not good enough: prices days old, an incomplete download, no exchange rate, a share split the file does not know, or a run that did not finish |
| Top picks | The list, best first. *Above index fund* is what counts: how much the pick should beat the fund of its own market after buying, selling and the tax on dividends. *Chance*: how likely it ends above that fund; a share that swings more than its index ends below it more often than above, even when the forecast is right. *Total return* adds what the whole market should earn and looks much better than it is; the 26% tax on a gain, which the index fund pays too, is not taken off. The text below says how many picks earn their costs, what the whole account should do against index funds, and the range that is normal |
| Where each expected return comes from | Market, sector, the share's own signals, costs; and in words which groups of factors speak for and against it, and how many of the eight models agree |
| Ranked higher, but not on the list | Who was kept out by a limit, and by which |
| What such lists earned in the past | A list like today's for every month since late 2022, each held for six months. Beside it stand two lists that need no model: last year's winners, and the shares that move most with their index. Read the sentence on US shares: only for them are the members of each past day known (not with `--us-universe us_50`, a fixed list of today) |
| Orders | Sales first, because they pay for the purchases. The limit is 1% beyond the last close, on the exchange's price step. The day of that close is shown |
| Checks | What to look at before you place them, and what the data of the day lack |
| What the account holds afterwards | Every position with its forecast, what it needs to pay for itself, and the difference |
| What rates, oil and the dollar did to these holdings | What the holdings of today did in the past year, beyond the index mix, on a usual month's rise of the US 10-year yield, of the oil price and of the dollar: the return, its margin of error, how much of such a reading came back later and how often its direction held. It describes the holdings; no pick and no order depends on it ([guide](macro_reading.md)) |
| Sectors, from the top down | Which sectors are slightly favoured, and how much of the account is in each, also through ETFs |
| The whole ranking | Every researched share and ETF. `--ideas NVDA,ENEL.MI` puts your own ideas at the top; `--ticket 3000` sets the size of the order they are costed at |
| The same money in index funds | The account beside index funds only, and beside the same account with the Multicurrency service |
| How much the forecasts can be trusted | The measured skill of the forecasts out of sample, with its t statistic |
| Signals on trial, on paper only | Two signals that did well in the past, followed on new months only. They change no pick and no order ([guide](signals_on_trial.md)) |
| Where the result comes from | Your account, the paper account and the lists of the past against the index funds, divided into markets, exchange rates, industries, styles, the choice of the shares, funds, costs and taxes. [More below](#where-the-result-comes-from) |
| The same rules in the past | From `--simulate`: the account against the same money in the core funds, after all fees and taxes |

The same content is in `latest_picks.csv`, `orders_<date>.md`, `latest_orders.csv`, `latest_ideas.csv`,
`latest_positions.csv` and `latest.json`. The page of every day stays in the folder as `account_<date>.html`.

## Where the result comes from

An account that ends the year ahead of the index funds may have picked the right companies, or it may have held more
technology shares in a year in which those rose. The second can be had with one ETF. The page divides the difference to
the index funds of every day, so that the parts add up to it:

| Part | What it stands for |
|---|---|
| Markets | More or less money in shares, or in the US or the euro area, and shares that move more than their index |
| Exchange rates | More or less in dollars |
| Industries, Countries, Styles | Groups that are larger or smaller than in the index. Styles are size, momentum, value, volatility and the like |
| **Choice of the shares** | The own return of the single shares, which no factor explains, on what the account holds of them above their weight in the index. This is what the forecasts of the companies are for |
| Shares not chosen | The own return of the shares of which the account holds less than the index, and of those inside its ETFs |
| Funds | Their costs, and the hours in which they are closed while New York trades. Those even out |
| Costs of the orders, Taxes | As booked |
| Not divided | Holdings and days for which there is no risk model; usually empty |

There is one column for each record:

- **Your account**, from the first run with a holdings file on (`account_diary.json` in the report folder). The script
  compares the file with the one of the run before: what is new has been bought, what is gone has been sold. It counts
  each order at the closing price of the first trading day after the file before, with the fees of the price list, because
  it does not know what you really paid. Money that the orders and dividends do not explain counts as paid in or out and
  changes the size of the account, not its return. The yardstick is the two core funds in the mix of `--us-share`. Run it
  on the evening of every day on which you trade, after correcting the file. The hour does not matter: before 22:15 New
  York has no closing prices yet, so the file waits and counts with the next run. A second run on the same day replaces
  the first. A share whose price is missing on one evening keeps its last one; it is sold when it is gone from the file.
- **Paper account**, with `--paper`. A ledger from before this was added goes on, and is divided from the next run.
- **Past lists**: the lists of every month since late 2022, after costs. Each share is compared with its own index in its
  own currency, so there is no part for exchange rates. Their taxes are those on dividends, as far as they are higher than
  what the index fund pays and costs; a tax on gains is not counted.
- **Simulation**, after a run with `--simulate`.

How to read it:

- `t` compares each part with its own ups and downs. Between -2 and 2 it cannot be told from luck, and most parts of most
  years are in that range. It is left out for less than 60 trading days, and costs and taxes have none.
- Records of a year or more show returns a year, shorter ones the total.
- The line between the industries and styles and the shares' own return is itself an estimate. A share is a part of its
  industry, so in a small universe (`--us-universe us_50`) some of its own return is counted there and the choice of the
  shares looks smaller than it was, for good and for bad.

## How the picks are chosen

**From the bottom up.** Stages 1 to 4 of the script run for each market: up to 132 factors, a risk model, eight
walk-forward models that combine the factors, and forecasts sized by the skill they have shown out of sample (rank
correlation × the share's own volatility × its score). Both markets are measured with **one yardstick**: the euro-area
list is the one of today, which already knows who did well, so a skill of its own would be too high and would fill the
account with euro-area shares.

**From the top down.** The forecast of a share is split into its sector against the market and the share against its
sector. Sectors that led over the past 6 to 12 months get a small extra return, at most 0.5% over half a year, and
only for the part that the forecasts of their shares do not contain already. This is small because the effect is: on
sector returns since 2000 the rank correlation is 0.03 to 0.04 with a t statistic of about 1. Countries, and the US
against the euro area, showed nothing that could be used and get no view.

**After costs.** The ranking goes by the sector part plus the own part, less buying now, selling later, and the tax on
dividends. No candidate gets credit for a high beta. With the cheap price lists a round trip of €2,500 costs about 0.3% for
ETFs and shares on Xetra, 0.3% to 0.5% in Milan, 0.9% for US shares (two thirds of it for changing euros into dollars
and back), 0.8% to 1.0% in Amsterdam, Brussels, Helsinki and Madrid, and 1.2% in Paris, tax included. That, and not a view on the
markets, is why German shares and ETFs do well in the ranking and French ones rarely reach the list.

**The list** has ten names (`--top`), at most three of one sector, seven of one market and three ETFs (an account below
about €2,000 may take one or two more, when whole shares would leave too much of it in cash). A share listed for
less than half a year is not bought: neither its forecast nor its risk is known yet. Shares that swing
more than twice as much as the middle share of their market stay out: a forecast grows with volatility, so without
this limit the list would fill with the wildest shares whatever the signals say.

**The account** holds the list in places of about the same size, at least 90% invested, in whole shares. It maximises
forecast, less dividend tax, less today's costs and the cost of selling later. The limits spread the risk; a US
and a euro-area share of the same industry or style count as related, as they are in the data
([how](linked_and_residual_risk.md)); a very small
charge for the distance from the index mix (`--risk-aversion 0.1`) only decides between forecasts that are nearly
equal, because the aim is to beat the index and not to follow it. With `--risk-aversion 1` the account stays closer to
the index and sometimes sells a good pick for that reason alone. ETFs are looked through to their shares, and the search
is checked against full enumeration in small cases. What is held stays until a better pick **earns
the cost of the switch three times** (`--hurdle 3`). That gives about four orders a year, not a new list every month: a
place on yesterday's list is no reason to buy, and falling off it is no reason to sell. A small account can let the
script work out what a switch has to bring ([`--hurdle auto`](#working-out-what-a-switch-has-to-bring---hurdle-auto)).

**An index fund you already hold** is sold to make room for the picks, and the bank then takes 26% of its gain. The page
warns when that is more than 1% of the account. A gain that stays in the fund is taxed later or never, so with a large
one put only new money into picks, or keep part of the fund with a lower `--stock-share`.

### `--style core`

The other style is an account of index funds in which a single share or a sector ETF has to earn its place. With a small
account and forecasts like today's it holds mostly the two index funds. Choose it for money that must not fall behind
the market.

## How often to look, and why an order has to earn its costs three times

The forecasts move every day. An account that trades at the first gain that covers the fees will trade again before
that gain has arrived. We measured it in simulated markets where the true skill of the forecasts is known (100
shares, €20,000, the price list with €2.95 and $3.95, three markets of one year each). The table shows what is left
after fees, a year, in percentage points (an account of the `core` style):

| Costs an order has to earn | Good forecasts: monthly | weekly | daily | The same, half as good as believed: monthly | weekly | daily |
|---|---:|---:|---:|---:|---:|---:|
| once | 5.0 | 4.5 | 3.7 | 0.7 | -0.6 | -1.7 |
| 1.5 times | 5.4 | 5.8 | 4.8 | 1.5 | 1.1 | -0.1 |
| twice | 5.1 | 5.9 | 5.8 | 1.6 | 1.5 | 1.2 |
| **3 times (default)** | 4.5 | **5.5** | 5.7 | 1.7 | **1.9** | 1.9 |
| 4 times | 3.0 | 4.2 | 4.5 | 1.2 | 1.6 | 1.7 |

The forecasts of this table are good: a daily rank correlation of 0.02 with the next day's returns, fading over 50
days. With half of that (0.01) and twice the costs the account earned 0.4 to 0.7 points, between -0.03 and 0.1 when even
that was believed to be twice as good as it is, and held mostly funds; at four times the costs it bought no share at all.

- **Look once a week.** With the default, looking every day brings in little more than looking every week, and once a
  month leaves good forecasts unused. A daily run does no harm as long as it only *shows* the orders.
- The right half is the case to plan for: forecasts half as good as the script believes. Without the hurdle an account
  that looks every week then loses money by trading, and three times is the best row.
- These markets are a test bench for the rules, not a promise. The skill measured on real data is lower and
  uncertain; see the page's own table.

### Working out what a switch has to bring: `--hurdle auto`

Three times the costs is a number that fits most accounts and no account exactly. With `--hurdle auto` the script asks
every day how much more a better pick has to promise over the next 126 trading days. Four things decide:

- **What it costs to buy the new share and to sell it again.** A switch that costs three times as much needs a larger
  gain, but not three times as large.
- **How far the forecasts of today's candidates lie apart.** Weak forecasts lie close together. A gain that no candidate
  promises is never reached, and nothing is traded.
- **How long a forecast lasts**, measured on the forecasts until that day.
- **How often you look.** The page and the paper account take a week; the past simulation takes its own step.

It plans with 60% of what the forecasts promise. In a model of this account that was the best compromise between forecasts
that are worth all, half or none of what they say.

On 24 December 2026, with €2,500 a place and the price list of €2.95 and $3.95, the forecasts lay 0.4% apart (one standard
deviation), half of one was gone after 105 trading days, and the best was 0.9%:

| A switch into a | Costs, buying and selling | Has to promise | Three times the costs would be |
|---|---:|---:|---:|
| share on Xetra | 0.3% | 0.7% more | 0.8% |
| ETF | 0.3% | 0.8% more | 0.9% |
| share in Milan | 0.5% | 1.0% more | 1.4% |
| US share | 0.9% | 1.6% more | 2.8% |
| share in Paris | 1.2% | 2.0% more | 3.7% |

**It is an option and not the default, because it earns about the same.** The table compares both in the whole account, with
all fees and limits, on real prices of both markets from December 2022 to December 2026 and a look a week. Random scores took
the place of the forecasts, so that what each pick was worth is known (four draws for each line). "As today" claims a
correlation of 0.01 with the returns of the next 21 days and loses half of it in 105 days, "twice as good" claims 0.02 and
loses half in 63 days. The table shows the return a year above the index funds that is left after the fees, in percentage
points:

| Account | Forecasts | Worth what they say: 3 times | `auto` | Worth half: 3 times | `auto` | Orders a year: 3 times | `auto` |
|---|---|---:|---:|---:|---:|---:|---:|
| €5,000 | as today | 0.3 | 0.3 | 0.1 | 0.1 | 3 | 3 |
| | twice as good | 0.6 | 1.0 | 0.2 | 0.4 | 3 | 7 |
| €10,000 | as today | 0.3 | 0.5 | 0.1 | 0.2 | 3 | 5 |
| | twice as good | 0.9 | 1.3 | 0.4 | 0.6 | 6 | 9 |
| €25,000 | as today | 0.5 | 0.6 | 0.3 | 0.3 | 5 | 6 |
| | twice as good | 1.5 | 1.4 | 0.7 | 0.6 | 11 | 13 |

The difference between the two has a standard error of about 0.1 point (0.3 for €5,000 with the better forecasts). With
€25,000 they cannot be told apart. With €10,000 `auto` leaves 0.2 to 0.4 points more, because three times the costs then
asks for more than the forecasts usually promise. Forecasts that are worth nothing cost up to 0.3 points a year either way, and
with the real forecasts of these four years the two accounts ended within luck of each other. What decides the result is the
quality of the forecasts, not this rule.

With places for half of the candidates, or forecasts that do not tell them apart, the rule has nothing to work with and
three times the costs apply. The mathematics, and how close it comes to the best that any rule can do, are in
[Replacing top picks](replacing_top_picks.md).

## What to expect

**The list is the best guess of the models, and today that guess is weak.** On the prices of 24 December 2026, with the
price list of €2.95 and $3.95, five of about 580 candidates were expected to beat the index fund of their
market after costs, the best by 0.6% over half a year. The account of ten picks was expected to end where the index
funds end, with anything from 10% below to 13% above as a normal result.

| A new list every month, each held six months, December 2022 to December 2026 | Before costs | After costs | t statistic |
|---|---:|---:|---:|
| Both markets, ten names | +2.9% | +2.4% | +1.2 |
| US shares alone, ten names | -1.5% | -2.3% | -0.9 |
| Euro-area shares alone, ten names | +3.8% | +3.4% | +1.8 |
| Both markets, the same scores shuffled among the shares | +1.2% | +0.6% | |
| No model: the shares that rose most over the past year | | +5.5% | |
| No model: the shares that move most with their index | | +2.7% | |

The returns are against the indices of the markets, over six months. None of them can be told from luck: four years hold
only eight half-years. The euro-area list contains only companies that are in the index today, a list that already knows
who did well (the average share on it beat the index by 1.9% every six months). For US shares the members of every past
day are known, and **there the lists fell behind the index**. A simple list of last year's winners did better than the
models in both markets; the page shows it beside the record every day.

**What was in these results** ([how to read it](#where-the-result-comes-from)). The same lists, December 2022 to
December 2026, €2,000 a place, percentage points a year against the indices, t statistics in brackets:

| | Both markets | US alone | Euro area alone |
|---|---:|---:|---:|
| Industries | +4.3 (1.4) | -3.7 (-1.0) | +6.1 (2.9) |
| Countries | -2.2 (-1.1) | | -3.0 (-1.0) |
| Styles | +3.2 (0.9) | -0.8 (-0.2) | +4.3 (1.2) |
| Markets | +0.8 (0.8) | +0.6 (0.4) | +0.9 (1.2) |
| **Choice of the shares** | **-0.4 (-0.2)** | **-0.1 (-0.0)** | **-1.0 (-0.6)** |
| Shares not chosen | +0.3 (1.0) | +0.2 (0.4) | +0.0 (0.0) |
| Costs and taxes | -1.2 | -1.9 | -1.0 |
| Difference | +4.7 (1.1) | -5.7 (-1.1) | +6.4 (1.6) |

In no market did the choice of the companies add anything that can be measured. What the lists won or lost came from the
industries and styles they leaned to. The industries of the euro-area list look strong, but that list knows today's index
members. The numbers move by about a point when the prices are downloaded again, because places near the end of a list change
hands on small differences.

- **Put into picks only what you can leave behind the market for years.** For today's numbers the usual rule for mixing
  picks with an index fund (Treynor and Black) puts nearly nothing into picks; the page shows the figure of the day.
- **Ten names are a preference, not an optimum.** In tests with a planted signal, 10 and 20 names did equally well after
  costs, 5 and 30 a little worse. Below €10,000 take `--top 8`: the fee of an order weighs more.
- **The dollar exchange is the largest cost you can avoid.** With the Multicurrency service and `--multicurrency` a US
  share bought with euros needs about two thirds of the cost, and about a third when it is paid with the dollars of an
  earlier sale. The page shows what the same day would look like.
- It takes years to tell skill from luck in one account. `--paper` keeps the record that would show it. It moves to a
  day only when every market open on that day has closed, so a run at 19:00 brings it to the day before.

## What the model does not know

- **Earnings days.** The horizon is half a year, in which every company reports twice, so the risk model that sizes
  the picks does not treat one date differently. The page does: when a share it would hold reports within ten
  days, a warning gives the date, how far the share has moved on such days against an ordinary day (its own
  part, apart from market and sector; one standard deviation) and what that is of the account in euro. Later
  dates within 45 days are listed on one line of the notes, and a note per market says how the figures were
  checked ([details](daily_signal_report.md#9-days-of-results)). A company that reports after the close moves
  on the next session. None of this changes a pick or an order.
- **The rule of each fund.** Weights inside sector and country funds are worked out from the researched shares, and
  the difference to the fund's real returns is counted as extra risk.
- **Who left the index.** US constituents are known day by day (removed companies included, when their prices can
  still be downloaded); the euro-area list is the one of today, which flatters its past.
- **Which company is behind a new receipt.** Foreign companies quoted in New York through receipts for more or less than
  one share (PDD, JD, NetEase, Baidu) are in a table, `SHARES_PER_RECEIPT`; a new one has to be added by hand.
- **What a very narrow industry shares.** The risk model knows broad industries. Three shares of the same small
  industry move together more than it says, so the limit of three names a sector does work that the forecast of risk
  does not.
- **Your other accounts**, your tax credits from past losses, and stamp duty (0.2% a year whatever you hold).
- **Execution.** Orders are assumed to fill near the close with half the usual spread. The 1% limits protect you from
  a jump overnight, not from a slow drift.

## All options of the account

| Option | Default | Meaning |
|---|---|---|
| `--account fineco` | | Switches to the account mode |
| `--fineco-plan` | `standard` | Price list (or `FACTORLAB_FINECO_PLAN`) |
| `--multicurrency` | off | The account keeps dollars |
| `--holdings FILE` | | What the account holds. Without it `--capital` starts a new account |
| `--account-markets` | `us,eurozone` | One or both markets |
| `--us-universe` | `us_large` | S&P 500 and Nasdaq-100. `us_50`: fifty large companies, much faster |
| `--style` | `picks` | `core`: index funds, and shares only where they pay for themselves |
| `--top` | 10 | Number of picks, each about the same part of the account |
| `--max-sector-weight` | 0.30 | Part of the places that one sector may take, rounded down: 3 of 10. By weight up to a tenth more, because a place of whole shares may be a little larger. Counts what is inside ETFs too |
| `--max-etf-share` | 0.30 | The same for ETFs; 0 for no ETF at all |
| `--us-share` | 0.70 | US part of the yardstick |
| `--holding-days` | 126 | Trading days over which an order has to pay |
| `--hurdle` | 3 | How many times an order has to earn its costs. `auto`, for picks: worked out every day |
| `--risk-aversion` | 0.1 (core: 3) | Charge for the distance from the index mix |
| `--max-stock-weight` | 1.1 / `--top` (core: 0.10) | Largest weight of a pick when it is bought |
| `--max-stocks` | `--top` (core: none) | Largest number of picks |
| `--stock-share` | 0.9 (core: 0) | Least part of the account in picks |
| `--cash-buffer` | 0.01 | Part kept in cash |
| `--fund-menu` | `all` | `core`: only the market funds |
| `--free-etfs` | | ETFs whose purchase is free this month |
| `--ideas`, `--ticket` | | Your own ideas, and the size of order they are costed at (default: one place of the account) |
| `--shares-checked` | | Tickers whose number of shares is right although old prices changed (a spin-off) |
| `--simulate` | off | Run the rules over the past |
| `--paper` | off | Keep a hypothetical account |
| `--no-signal-trials` | followed | Do not follow the two [signals on trial](signals_on_trial.md); saves about 500 MB of downloads the first time |
| `--report-dir` | `factorlab_account` | One folder for each account |
| `--offline` | off | Simulated prices, no network; the page is marked and refuses to be traded |

## In Python

`factorlab.portfolio.account` has the parts on their own: `fineco_fees`, `pick_table`, `top_list`, `decide`,
`picks_record`, `attribute_account` and `attribute_lists`, `AccountDiary`, `sector_view`, `account_inputs` (`link=False` for US and euro-area risk that is joined through the indices
only), `optimize_account`, `simulate_account`, `plan_day`, `read_holdings`, `PaperAccount`, and in `factorlab.portfolio.account.macro`
`account_macro_reading` and `macro_block` (what rates, oil and the currencies did to the holdings).
Another broker is one more `BrokerFees`; the group `phone` holds for every exchange that is not named:

```python
from factorlab.portfolio.account import BrokerFees, OrderFee

mine = BrokerFees(
    key="mine", name="My broker",
    fees={
        "us": OrderFee(minimum=1.0, currency="USD"),
        "etf": OrderFee(rate=0.001, minimum=5.0, maximum=20.0),
        "phone": OrderFee(rate=0.0015, minimum=6.0),
    },
    fx_points={"USD": 0.002},
)
mine.commission("ENEL.MI", 2_000.0)                # 6.0 euro
```
