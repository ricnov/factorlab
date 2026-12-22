# Eurozone example and daily run

The end-to-end equities example runs on two markets. `--market eurozone` runs the same eleven
stages as the US run on the 50 members of the EURO STOXX 50, priced in euro on their home
exchanges, with free data only.

```bash
# The full run: data, 40 factors, signals, machine learning, risk, 15 optimizer backtests, 20 charts
python examples/equities_etf_end_to_end_eurozone.py --output-dir ./eurozone_charts

# Once a day, after the European close: the signal report only (about a minute)
python examples/equities_etf_end_to_end_eurozone.py --daily
open factorlab_reports_eurozone/latest.html

# Without a network connection, on a simulated market (the numbers are not market data)
python examples/equities_etf_end_to_end_eurozone.py --daily --offline
```

`examples/equities_etf_end_to_end_eurozone.py` is a short entry script. The stages live in
`examples/equities_etf_end_to_end_yfinance.py`, and
`python examples/equities_etf_end_to_end_yfinance.py --market eurozone` is the same run. Every
option of the US run works (`--daily`, `--report-dir`, `--score`, `--tickers`, `--cache-dir`,
`--offline`, `--start`, `--eval-start`); see `docs/daily_signal_report.md` for the report itself.

## What the run uses

| Piece | US run | Eurozone run |
|---|---|---|
| Stocks | 20 large caps | The 50 EURO STOXX 50 members listed on 13 December 2026 |
| Prices | Yahoo Finance | Yahoo Finance, each stock on its home exchange (`.DE`, `.PA`, `.AS`, `.BR`, `.MC`, `.MI`, `.HE`), all in euro |
| Benchmark | SPY | `EXW1.DE`, iShares Core EURO STOXX 50 (DE) |
| Risk-free rate | 13-week Treasury bill (`^IRX`) | Euro short-term rate from the ECB Data Portal (no key) |
| Fundamentals | SEC EDGAR when `SEC_USER_AGENT` is set, Yahoo statements otherwise | Yahoo statements (European companies do not file with the SEC) |
| Reporting lag | 60 days | 120 days for annual accounts, 90 days for interim accounts |
| Trading days | The days SPY has a price | The days on which at least 75% of the stocks traded |
| Trading costs | Commission, spread, impact, borrow | The same, plus the purchase taxes of France, Italy and Spain |
| Daily report folder | `factorlab_reports` | `factorlab_reports_eurozone` |

The style factors are fund spreads, as in the US run:

| Factor | Long | Short |
|---|---|---|
| `MKT_RF` | `EXW1.DE` EURO STOXX 50 | euro short-term rate |
| `SMB` | `SXRJ.DE` MSCI EMU Small Cap | `SXR7.DE` MSCI EMU |
| `HML` | `CEMS.DE` MSCI Europe Value Factor | `EUNK.DE` MSCI Europe |
| `MOM` | `CEMR.DE` MSCI Europe Momentum Factor | `EUNK.DE` |
| `BAB` | `EUN0.DE` MSCI Europe Minimum Volatility | `EUNK.DE` |
| `QUAL` | `CEMQ.DE` MSCI Europe Quality Factor | `EUNK.DE` |
| `TERM` | `IBCL.DE` euro government bonds 15-30 years | euro short-term rate |

All of this is one object, `factorlab.data.EUROZONE_LARGE_CAP`, an `EquityMarket`. The US run reads
`US_LARGE_CAP` and gives the same numbers as before the two markets shared the code.

## What differs from the US, and how the run handles it

**Seven exchanges, five holiday calendars.** Milan is closed on 15 August, Helsinki on Epiphany,
Ascension, Midsummer eve and 6 December, and on 24 and 31 December Frankfurt, Milan and Helsinki
are closed while Paris, Amsterdam, Brussels and Madrid trade half a day. A day is a trading day
when at least 75% of the stocks have a price. A stock whose exchange was closed has no row that
day: no price is filled in, and the next bar carries the move. In the daily report such a stock
keeps the scores of its latest bar for up to three days, and the report says which stocks and
which exchange. On real prices from June 2022 to 11 December 2026 this left 1,157 trading days,
50 missing bars and four days left out (24 and 31 December of 2024 and of 2025). The factor risk
model of Stage 7 keeps such a stock in place for the same three bars, with its latest exposures and
specific risk (`holiday_bars=3`, the model's `max_stale_bars`), so the predicted risk of the day's
long-short portfolio covers it too.

**Sectors and countries in the risk model.** Stage 7 fits `FactorRiskModel` on the 50 stocks. A
factor return is estimated from one day's cross-section, so the run gives the model one free
factor per three stocks: 16 for 50 stocks. A sector or a country is a factor of its own when it
has five stocks. That is the case for three sectors (`ConsDisc`, `Financials`, `Industrials`) and
four countries (France, Germany, Italy, the Netherlands); the seven other sectors are pooled as
"Other sectors" and Belgium, Finland and Spain as "Other countries". The eight places left go to
style factors in a fixed order, skipping a style that the accounts do not cover for four stocks
in five and the 21-day reversal, whose exposures do not last a month. On the simulated market
they are beta, momentum, size, leverage, residual volatility, liquidity, dividend yield and
book-to-price. The run prints the model, the reason for every factor it left out, and the
predicted risk of the universe and of the signal's long-short portfolio split into market,
sectors, countries, styles and stock-specific risk; chart 20 and the daily report show the last
of these factor by factor. A shorter `--tickers` list gets a smaller model by the same rules: 16
stocks of which six are German carry the market, Germany against the other countries and three
styles.

**Interest rates below zero.** The euro short-term rate was negative until July 2022 (−0.59% in
June 2022) and the run keeps it negative; only the US definition clips the rate at zero. Before
1 October 2019 the rate did not exist: `EcbClient.euro_short_term_rate` uses EONIA minus 8.5 basis
points, the spread the ECB fixed between the two. A day's rate is published the next morning, so
each trading day sees the rate of the day before. If the ECB cannot be reached, the rate is read
from the return of `XEON.DE` (a fund that accrues the overnight rate) over the last three months,
and if that fails too a flat 2% is used. Both cases print a warning and are named in the report.

**Slower and less frequent accounts.** EU rules give companies four months for the annual report
and three for the half-year report, and many companies publish no quarterly accounts. Yahoo's
"quarterly" table is empty for 14 of the 50 (most French companies), so their earnings and revenue
come from the annual accounts. A trailing-year figure is built from quarters only when the four
quarters are consecutive. Yahoo serves four years of statements, as restated today: on the run
above the market capitalisation is known on 79% of the rows, mostly from May 2023.

**Accounts in dollars.** Anheuser-Busch InBev, argenx, Prosus and TotalEnergies state their
accounts in US dollars while their shares trade in euro. Book equity, earnings and revenue are
converted at the day's `EURUSD=X` rate. Without an exchange rate they are left unknown; nothing is
substituted.

**Taxes on share purchases.** France charges 0.4% on purchases of shares of large French
companies, Italy 0.2% on regulated markets and Spain 0.2%. The tax follows the registered office,
so Airbus, Ferrari, argenx and Prosus (Dutch companies) pay none. `TransactionTaxModel` charges 23
of the 50 stocks in the backtests of Stage 8. The rates are those in force in December 2026; the
Italian budget bill for 2027 proposes 0.4%. Check them before relying on the cost figures.

## Limits

- **The stock list is today's index, applied to the whole history.** Companies that left the
  EURO STOXX 50 are missing, which flatters every result. On the run above the equal-weighted
  portfolio of today's 50 members returned 20.7% a year since January 2024 against 13.6% for the
  index fund, and most of that gap is this bias. The run prints the audit and the report carries a
  warning on every run. A point-in-time member list is the next step.
- **The value, momentum, quality and low-volatility funds hold all of Europe**, the UK and
  Switzerland included, because no euro-area fund of that kind has a long history on Yahoo. Both
  legs hold the same region, so the spreads are European style returns without a country bet.
- **Sector and country labels are today's.** The panel carries a `sector` and a `country` column
  for each stock; `EUROZONE_LARGE_CAP.classification(tickers)` returns them with the exchange.
  The country is the one of the listing (Airbus counts as France, Ferrari as Italy).
- **50 names is a small cross-section.** On the run above none of the 49 tested factors passed
  the multiple-testing check, which is the expected result for 50 stocks and four years.
- **The risk model of Stage 7 has not been scored on live Eurozone prices.** Its rules were
  checked on the simulated Eurozone market and on US prices (README, section 7.1). Which styles
  the 50 stocks carry depends on what Yahoo's statements cover on the day of the run, and the run
  prints it.
- **The benchmark fund can lack a day.** Yahoo has no bar for `EXW1.DE` on 24 October 2025
  although every stock traded. The fund's return is zero that day and the next bar carries the
  move; the run warns.
- **The ECB Data Portal is slow at times** (7 seconds for a request is normal, and it sometimes
  stalls). The client asks for data only, tries three times, and the run then falls back as
  described above.

## Run it every day

`.github/workflows/daily-signals.yml` runs the Eurozone report at 17:45 UTC and the US report at
22:30 UTC from Monday to Friday. Each market has its own history, report folder and artifact
(`daily-signal-report-eurozone`). To start a run by hand, open the Actions tab, choose
"daily-signals", "Run workflow" and pick the market.

On your own machine:

```cron
# 18:45 Central European Time on weekdays, an hour after the European close
45 18 * * 1-5  cd /path/to/factorlab && .venv/bin/python examples/equities_etf_end_to_end_eurozone.py --daily --report-dir "$HOME/factorlab_reports_eurozone" >> "$HOME/factorlab_reports_eurozone/run.log" 2>&1
```

Keep one report folder per market. The state file in it holds the names and factors of the market
it was written for.

## Use the pieces on their own

```python
from factorlab.data import EUROZONE_LARGE_CAP, get_market
from factorlab.data.sources import EcbClient
from factorlab.portfolio.cost_models import TransactionTaxModel

market = get_market("eurozone")
market.tickers                         # the 50 members
market.classification(market.tickers)  # sector, country, exchange
market.style_legs["SMB"]               # ("SXRJ.DE", "SXR7.DE")

ecb = EcbClient()
ecb.euro_short_term_rate("2014-01-01")                    # percent a year, negative from 2014 to 2022
ecb.risk_free_rate(start="2022-06-01", calendar=days)     # per-day return on your trading days

tax = TransactionTaxModel(market.transaction_tax)         # add it to a CompositeCostModel
```

A market of your own is `dataclasses.replace(EUROZONE_LARGE_CAP, key="my-market", tickers=(...))`
or a new `EquityMarket(...)`; pass it as `market=` to `run_end_to_end_yfinance_showcase`.

## Eurozone daily alpha forecasting and FTT-aware portfolio construction

`examples/daily_alpha_forecast_and_portfolio.py --market eurozone` extends the Eurozone setup to the full 132-factor `EQUITY_FACTORS` catalogue, macro-residual walk-forward `cost_aware_sdf_combination` & `nonlinear_rff_sdf_combination`, `IPCA` and `RandomFourierFeaturesRidge` alpha sleeves, the fundamental `FactorRiskModel` (with simultaneous industry and country factors, `max_stale_bars=3` holiday carry, and exact Euler risk attribution), calibrated `%` return forecasts, FTT- & Ceria-Stubbs `alpha_uncertainty`-aware portfolio optimization (with whole-share small-account affordability filtering, causal Empirical-Bayes AR(1) sleeve decays, and pure-alpha `EXW1.DE` market-hedge overlay diagnostics), practitioner order controls (`--max-names`, `--no-trade-band`, `--fractional`, `CASH` holdings row, broker-ready `orders_<as_of>.md`), and optional `--backtest` / `--cpcv` validation:

```bash
# Live EURO STOXX 50 daily forecast, €250,000 benchmark-relative portfolio, Euler attribution & EUR order blotter
python examples/daily_alpha_forecast_and_portfolio.py --market eurozone --capital 250000 --backtest

# Offline deterministic smoke run over simulated Eurozone exchange holidays
python examples/daily_alpha_forecast_and_portfolio.py --market eurozone --offline
```

Key Eurozone-specific mechanisms used by the forecasting & portfolio runner:

- **35-field IFRS multi-statement fundamentals (`fetch_yahoo_pit_fundamentals`)**: supports both 4-quarter and 2-period semi-annual IFRS interim TTM flows (90-day interim lag, 120-day annual lag), normalizes Yahoo's negative cash outflows (`capex`, `dividends_paid`, `buybacks`, `debt_repaid`) to positive magnitudes, and translates non-EUR statements (`ABI.BR`, `ARGX.BR`, `PRX.AS`, `TTE.PA`, plus any live foreign-currency reporter) under **IAS 21** (period-end FX for balance-sheet instants, trailing period-average FX for income/cash-flow flows).
- **Asymmetric European FTT in conic & dynamic optimization**: `ConstrainedMeanVarianceOptimizer` and `GarleanuPedersenOptimizer` charge `buy_cost = commission + half_spread + FTT` (40 bps France, 20 bps Italy & Spain) on share purchases (`max(w - w_prev, 0)`) and `sell_cost = commission + half_spread` on sales (`max(w_prev - w, 0)`), amortized over the rebalance horizon, while enforcing simultaneous `groups={"sector": ..., "country": ...}` active bounds.
- **Holiday position holding in backtests**: `BacktestEngine(..., holiday_hold_bars=3)` holds existing positions across single-exchange closures (such as Borsa Italiana on 15 August or Nasdaq Helsinki on 6 December) so closed-exchange stocks are never spuriously liquidated and re-purchased (avoiding double FTT charges).
