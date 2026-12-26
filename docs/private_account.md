# A private account in euro: US and euro-area shares and ETFs at Fineco

`examples/daily_alpha_forecast_and_portfolio.py` normally plans one portfolio in one market. With
`--account fineco` it plans **one private account**: long only, in euro, over the S&P 500, the Nasdaq-100, the 50
large euro-area companies and 22 index funds a European investor can buy, in whole shares, with every fee, currency
spread and tax of an account at FinecoBank (Italy).

It answers one question each time it runs: *which orders, if any, are worth their costs today?* For a small account
the answer is often "none" or "the index fund", and the page says so.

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

On Windows write `examples\daily_alpha_forecast_and_portfolio.py`; the options are the same. Open
`factorlab_account/latest.html` afterwards.

Set your price list once instead of typing it every time: `FACTORLAB_FINECO_PLAN=trading` in the environment
(PowerShell: `[Environment]::SetEnvironmentVariable("FACTORLAB_FINECO_PLAN", "trading", "User")`).

US accounts and filings come from the SEC, which wants to know who asks: set `SEC_USER_AGENT` to a name and an e-mail
address as described in [the data guide](free_data_layer.md). Without it Yahoo's statements are used. API keys for
Finnhub, Tiingo or Massive are optional.

**How long it takes.** RUNTIME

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
VUAA.MI;40;100,50
ENEL.MI;250;7,12
AAPL;10;182,40
CASH;1.500,00
CASH.USD;400
```

- Start from [`examples/my_account_template.csv`](../examples/my_account_template.csv).
- Tickers as on Yahoo Finance: `ENEL.MI` (Milan), `SAP.DE` (Xetra), `MC.PA` (Paris), `ASML.AS` (Amsterdam), `AAPL`.
- `avg_cost` is the average purchase price **in euro**. It may be left out; a sale is then planned as if it had no
  gain to tax.
- `CASH` is the money not invested. A file with semicolons, as Excel saves it in Italy, uses decimal commas; with
  commas between the columns, use decimal points. A number that can be read two ways, such as `1.500` where no
  decimal comma shows what the point means, is an error.
- Lines that start with `#` are notes. A share bought twice may have two lines.
- A number or a column that cannot be read stops the run with the line that is wrong. Nothing is guessed.
- A share outside the researched universe is listed, valued when Yahoo knows it, and left alone.
- Exchanges trade whole shares: of 7.5 shares the script plans with 7 and says so.
- **After a share split** correct the number of shares. The page notices the split and says `DO NOT TRADE` until you
  do. A spin-off changes old prices too but not your number of shares: run once with `--shares-checked GE`.

Update the file after every order that was really filled. The script never sees your account.

## Reading the page

| Part | What it tells you |
|---|---|
| Checks | Anything that speaks against trading today. **`DO NOT TRADE`** and exit code 3 mean the data are not good enough: prices days old, an incomplete download, no exchange rate, a share split the file does not know |
| Orders | Sales first, because they pay for the purchases. The limit is 1% beyond the last close, on the exchange's price step |
| What the account holds afterwards | Every position with its forecast, what it needs to pay for itself, and the difference |
| Investment ideas after all costs | Every researched share for one order: forecast, cost of buying and selling, dividend tax, and how much it has to beat its market by. `--ideas NVDA,ENEL.MI` puts your own ideas at the top; `--ticket 3000` sets the size of the order |
| What the fees decide | The same day with index funds only, and with at least a quarter in single shares |
| How much the forecasts can be trusted | The measured skill of the forecasts out of sample, with its t statistic |
| The same rules in the past | From `--simulate`: the account against the same money in the core funds, after all fees and taxes |

The same content is in `orders_<date>.md`, `latest_orders.csv`, `latest_ideas.csv`, `latest_positions.csv` and
`latest.json`.

## How the orders are chosen

1. **Forecasts.** Stages 1 to 4 of the script run for each market: factors, risk model, walk-forward combination,
   and forecasts sized by the skill they have shown out of sample. A signal without a record gives a forecast of
   zero. The forecasts are shifted so that the index of each market has an expected excess return of zero: holding
   the index fund is worth nothing extra and costs nothing extra.
2. **The yardstick** is a mix of index funds, 70% US and 30% euro area (`--us-share`).
3. **The choice.** In whole shares, the account maximises, over a holding period of 126 trading days
   (`--holding-days`): forecast, less dividend tax against holding the fund, less a charge for the distance from the
   index mix (`--risk-aversion`), less today's order costs, less the cost of selling each share later. Funds are
   looked through to their shares, and the dollar is a risk like any other. The search is checked against full
   enumeration in small cases.
4. **An order has to earn its costs twice** (`--hurdle 2`), for the reason in the next section.

A forecast of +1% over half a year for a share with 0.8% of costs is not a purchase. Most days end without an order.

## How often to look, and why an order has to earn its costs twice

The forecasts move every day. An account that trades at the first gain that covers the fees will trade again before
that gain has arrived. We measured it in simulated markets where the true skill of the forecasts is known (100
shares, €20,000, the price list with €2.95 and $3.95, three markets of one year each). The table shows what is left
after fees, a year, in percentage points:

| Costs an order has to earn | Good forecasts: monthly | weekly | daily | The same, half as good as believed: monthly | weekly | daily |
|---|---:|---:|---:|---:|---:|---:|
| once | 5.0 | 4.5 | 3.7 | 0.7 | -0.6 | -1.7 |
| 1.5 times | 5.4 | 5.8 | 4.8 | 1.5 | 1.1 | -0.1 |
| **twice (default)** | 5.1 | **5.9** | 5.8 | 1.6 | **1.5** | 1.2 |
| 3 times | 4.5 | 5.5 | 5.7 | 1.7 | 1.9 | 1.9 |
| 4 times | 3.0 | 4.2 | 4.5 | 1.2 | 1.6 | 1.7 |

The forecasts of this table are good: a daily rank correlation of 0.02 with the next day's returns, fading over 50
days. With half of that (0.01) the account earns 0.4 to 0.7 points at the default, between -0.03 and 0.1 when even
that is believed to be twice as good as it is, and holds mostly funds; at four times the costs it buys no share at all.

- **Look once a week.** With the default, looking every day brings in nothing more than looking every week, and once a
  month leaves good forecasts unused. A daily run does no harm as long as it only *shows* the orders.
- The right half is the case to plan for: forecasts half as good as the script believes. Without the hurdle an account
  that looks every week then loses money by trading.
- These markets are a test bench for the rules, not a promise. The skill measured on real data is lower and
  uncertain; see the page's own table.

## What to expect

- With the fees of a small account and forecasts whose skill is not proven, the honest plan is **mostly index
  funds**, with a single share now and then. That is the result of the arithmetic, not a fault. On 24 December 2026
  the best of 100 researched shares was worth +0.4% over half a year after costs, and all but two were below zero.
- `--stock-share 0.25` puts at least a quarter into single shares whatever the fees say. The page shows what that
  is expected to cost. `--fund-menu core` keeps only the two market funds.
- It takes years to tell skill from luck in one account. `--paper` keeps the record that would show it. It moves to
  a day only when every market open on that day has closed, so a run at 19:00 brings it to the day before.

## What the model does not know

- **Earnings days.** The horizon is half a year, in which every company reports twice, so the risk model does not
  treat one date differently. The page warns when a share it would hold reports within ten days.
- **The rule of each fund.** Weights inside sector and country funds are worked out from the researched shares, and
  the difference to the fund's real returns is counted as extra risk.
- **Who left the index.** US constituents are known day by day (removed companies included, when their prices can
  still be downloaded); the euro-area list is the one of today, which flatters its past.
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
| `--us-share` | 0.70 | US part of the yardstick |
| `--holding-days` | 126 | Trading days over which an order has to pay |
| `--hurdle` | 2 | How many times an order has to earn its costs |
| `--risk-aversion` | 3 | Charge for the distance from the index mix |
| `--max-stock-weight` | 0.10 | Largest weight of a share when it is bought |
| `--max-stocks` | none | Largest number of single shares |
| `--stock-share` | 0 | Least part in single shares |
| `--cash-buffer` | 0.01 | Part kept in cash |
| `--fund-menu` | `all` | `core`: only the market funds |
| `--free-etfs` | | ETFs whose purchase is free this month |
| `--ideas`, `--ticket` | | Your own ideas, and the size of order they are costed at |
| `--shares-checked` | | Tickers whose number of shares is right although old prices changed (a spin-off) |
| `--simulate` | off | Run the rules over the past |
| `--paper` | off | Keep a hypothetical account |
| `--report-dir` | `factorlab_account` | One folder for each account |
| `--offline` | off | Simulated prices, no network; the page is marked and refuses to be traded |

## In Python

`factorlab.portfolio.account` has the parts on their own: `fineco_fees`, `optimize_account`, `simulate_account`,
`plan_day`, `read_holdings`, `PaperAccount`. Another broker is one more `BrokerFees`; the group `phone` holds for
every exchange that is not named:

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
