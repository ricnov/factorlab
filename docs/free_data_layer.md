# Free equity data layer

`factorlab.data.sources` builds an equity research panel from public sources that need no API key, and `factorlab.data.universe` keeps that panel honest about survivorship bias. Two providers with free accounts, Tiingo and Massive, add prices for stocks that no longer trade. This page explains the rules the layer follows and the limits it cannot remove.

## The two biases it is built around

**Look-ahead in fundamentals.** A balance sheet for the quarter ending 31 March is not known on 31 March. It becomes public weeks later, and may be restated months after that. Using the period-end date, or a fixed 60-day lag, leaks information or wastes it.

**Survivorship in the universe.** A list of today's tickers contains only companies that still exist. Backtesting on it leaves out every bankruptcy, delisting and takeover, and the names that remain were picked with hindsight. Returns and factor premia measured this way are too high.

## Sources

| Source | Module | Used for | Survivorship |
| :--- | :--- | :--- | :--- |
| SEC EDGAR `companyfacts` | `EdgarClient.fundamentals` | Reported fundamentals with filing dates | Covers delisted companies |
| SEC EDGAR `submissions` | `EdgarClient.sic_codes` | SIC industry code | Covers delisted companies |
| SEC EDGAR `full-index` | `EdgarClient.filer_universe` | Who was filing 10-K/10-Q reports, by date | Covers delisted companies |
| Wikipedia | `fetch_sp500_universe` | S&P 500 membership through time | Removed members restored |
| Ken French data library | `KenFrenchLibrary` | Factor and industry returns, industry definitions | CRSP-based, bias-free |
| JKP Global Factor Data | `JkpClient` | 13 theme and 153 factor returns across 95 countries and 5 regions (CC BY-NC 4.0) | CRSP / Compustat Global, bias-free |
| Open Source Asset Pricing | `OpenAssetPricingClient` | Chen-Zimmermann 212 US predictor returns (`PredictorLSretWide.parquet`) and `SignalDoc.csv` on Hugging Face (no key) | CRSP v2 (CIZ), bias-free |
| FRED | `FredClient` | Treasury yields, risk-free rate; ten-year yield, oil and the dollar index for the risk model's macro sensitivities (`macro_levels`) | Not applicable |
| ECB Data Portal | `EcbClient` | Euro short-term rate (the euro risk-free rate), euro yields and exchange rates; ten-year AAA yield and the euro against the dollar for the macro sensitivities (`macro_levels`) | Not applicable |
| Yahoo Finance | `fetch_yfinance_prices` | Daily prices, dividends, splits | **Survivors only** |
| Tiingo (free key) | `TiingoClient`, `fetch_tiingo_prices` | Daily prices, dividends, splits, back to the 1960s | Keeps delisted stocks, unless the ticker was reused |
| Massive, formerly Polygon.io (free key) | `MassiveClient`, `fetch_massive_prices` | Daily prices, dividends, splits for the last two years; list of delisted tickers | Keeps delisted stocks |
| Finnhub (free key) | `FinnhubClient`, `finnhub_pit_panel` | Quarterly consensus EPS surprises, monthly analyst recommendation trends/revisions, 10-year monthly SEC Form 4 insider MSPR, and live quotes (60 req/min) | Append-only local `pit_archive` |
| FINRA (files without a key, or the query API with a free credential) | `FinraClient`, `FinraApiClient`, `finra_short_panel` | Twice-monthly short interest from the end of 2017; daily short-sale volume of off-exchange trades (API: the last 12 months) | Keeps delisted stocks, under the symbols of their time |
| SEC Insider Transactions Data Sets (no key) | `SecInsiderClient`, `insider_panel` | Trades of officers, directors and large holders (Forms 3, 4 and 5) from 2006 | Covers delisted companies |
| SEC Form 13F Data Sets (no key) | `Sec13FClient`, `fund_books`, `fund_ownership_panel` | Quarterly holdings of every large investment manager from mid-2013 | Covers delisted companies |
| SEC fails-to-deliver files (no key) | `SecFailsClient`, `match_cusips` | Which CUSIP belongs to which stock, found by comparing prices | Covers delisted companies |
| SEC fails-to-deliver files (no key) | `company_prices`, `companies_of_cusips`, `issuer_symbols` | Closing prices of US companies since July 2009, on two days in five | Keeps the companies that disappeared |
| Price waterfall | `fetch_delisting_aware_prices` | Yahoo first, Tiingo then Massive for what Yahoo lacks | Measured by the audit |

## Point-in-time fundamentals

`EdgarClient.company_facts(cik)` returns every number a company reported, one row per fact and filing, with the date the filing was made public (`filed`). `point_in_time_fundamentals` turns that into a timeline of what was known when:

- **Knowledge date.** A value is usable from `filed` plus `availability_lag` business days (default 1). EDGAR publishes the filing date, not the time, and most reports arrive after the close.
- **Restatements.** If a later filing changes a number, the new value takes effect on the later filing's date. The earlier value stays in force until then, exactly as an investor would have seen it.
- **Periods are identified by their dates.** The `fy`/`fp` fields of the feed describe the filing, not the fact (a 2020 10-K reports 2019 comparatives with `fy=2020`), so they are ignored.
- **Trailing twelve months.** A 10-K gives the fiscal year. A 10-Q gives the year-to-date and the same span a year earlier, so `TTM = last fiscal year + year-to-date - prior year-to-date`. This also works for cash-flow items, which 10-Qs report year-to-date only. If a piece is missing, four consecutive discrete quarters are summed; if that fails too, the value is left unknown.
- **Tag changes.** Each field lists several XBRL tags in priority order (revenue moved from `SalesRevenueNet` to `RevenueFromContractWithCustomerExcludingAssessedTax` in 2018). Within one filing the preferred tag wins.
- **Staleness.** `fundamentals_as_of` drops a value 456 days after it became available, so a company that stops filing does not carry its last numbers forever.
- **No back-fill.** Dates before a company's first filing are `NaN`.

The default fields are `total_assets`, `total_liabilities`, `book_equity`, `cash`, `current_assets`, `current_liabilities`, `long_term_debt`, `shares_outstanding`, `public_float`, `revenue`, `cost_of_revenue`, `gross_profit`, `operating_income`, `net_income`, `operating_cash_flow`, `capex`, `dividends_paid`, `rd_expense`, `sga_expense` and `weighted_shares`. Add your own with `FundamentalConcept`:

```python
from factorlab.data.sources import EdgarClient, FundamentalConcept

inventory = FundamentalConcept("inventory", ("us-gaap:InventoryNet",), kind="instant")
panel = EdgarClient().fundamentals(["AAPL", "MSFT"], dates, fields=["inventory", "revenue"],
                                   concepts={"inventory": inventory})
```

## Market capitalisation and splits

Yahoo's `close` is restated for every split up to the day you download it. A share count from a filing is as reported on its own date. Multiplying the two is wrong by the split ratio for every date before a split.

`market_cap` first restates the reported share count for the splits that the count does not include yet, which puts price and shares on the same basis. The result equals traded price times shares outstanding on every date. It uses nothing that was unknown that day, with one exception: what kind of event a split entry stands for can be read from a later filing (rule 5 below). `fetch_yfinance_prices` downloads through today and adds `split_factor` so that `close * split_factor` is the price that actually traded.

### Which splits a share count already includes

The date a count refers to does not tell. Accounts released after a split state all their share counts in new shares, also for a period that ended before the split (SEC Staff Accounting Bulletin Topic 4.C; ASC 260-10-55-12 for averages). Alphabet split 20 for 1 on 18 July 2022 and filed its June quarter eight days later: the count of 30 June has the new shares. Multiplied by 20 once more, it made Alphabet worth 28.8 trillion dollars instead of 1.44 until the next report. The count on the cover of a filing is the opposite case. It is dated a few days before the filing, and if a split falls in between it is in old shares.

`market_cap` therefore reads the count of a period's end as including every split up to the day it was filed, and a count dated at most 14 days before its filing, which is the one on the cover, by its own date. Where a split lies between the two dates it compares both readings with the company's previous report and takes the other one if that leaves less than half the change: a share count does not change by a factor of 20 from one quarter to the next. In the same way it notices a report that states new shares before the split takes place. A. O. Smith did so on 6 May 2013, ten days ahead. A first report has nothing to be compared with, and a large change of the share count in the same quarter can hide which reading is right.

Ask for the filing dates together with the period ends: `EdgarClient.fundamentals(..., period_end_for=[...], filed_for=[...])` adds `<field>_period_end` and `<field>_filed`, `load_us_equity_panel` does it for you, and `build_equity_panel` drops the columns once they are used. Without a filing date a count is taken as filed when the first row shows it, with the same comparison. The count that is there on a stock's first row is then read by its own date, so it can be wrong until the next report. A share count without any date is taken to be as of each row's date.

### Spin-offs are listed as splits

For US and Canadian stocks Yahoo puts spin-offs into the same column as splits. On 2 April 2024, when General Electric handed out GE Vernova, it says 1.253: older prices are divided by that number, but nobody's number of shares changed. Counting it as a split makes the share count 25% too high until the next filing. The market values of S&P 500 members were wrong 87 times since 2013 for this reason, and the next filing came 47 trading days later at the median.

Each event therefore has two numbers (CRSP keeps the same two apart):

| Number | Meaning | GE, April 2024 | A 4-for-1 split |
| :--- | :--- | ---: | ---: |
| `ratio` | what older prices were divided by; multiplied up in `split_factor` | 1.253 | 4 |
| `share_ratio` | what one share became; multiplied up in `share_factor` | 1 | 4 |

`market_cap` and `build_equity_panel` work out `share_ratio` themselves, `build_equity_panel` adds the column `share_factor`, and the factors and risk styles on share issuance use it. The rules are in `factorlab.data.share_basis`:

1. A `share_ratio` you give in `split_events` is kept.
2. Outside North America the ratio is a share ratio. Yahoo lists no spin-offs there, so an odd ratio is a bonus issue or a stock dividend (Air Liquide, 11 for 10).
3. A ratio that a split has (2, 10, 1/8, 3/2, 4/5) is a split.
4. A few events with two parts are listed by hand in `KNOWN_SHARE_RATIOS`. Honeywell did a 1-for-2 reverse split and a spin-off on 29 June 2026, and Yahoo shows one number, 0.9535. SL Green paid a dividend in shares in January 2021 and made it good with a reverse split; Yahoo shows the reverse split alone.
5. The share counts filed before and after the event decide, if they clearly fit one reading. The terms were public on the day; the later count only tells which of them Yahoo's number stands for. An average count (`weighted_shares`) is read where a company files no other. A count that was published after the event may include it already, so after such a count only a change says something.
6. Otherwise a ratio above one is a spin-off. A ratio below one is taken as it is, with a warning, because a spin-off or a stock dividend on the same day would be hidden in it. Pass a `share_ratio` to settle it.

Rule 6 is a guess, and until a later share count settles it the guess can be wrong. A US split that few companies choose (6 for 5, 7 for 2) and a small stock dividend look like a spin-off: the capitalization is then too low by that ratio until the next filing. A ratio above one can also hide a reverse split, if the spin-off was the larger part. The shares of a stock dividend are issued weeks after the day it is listed on, and a count dated in between speaks for a spin-off (Iron Mountain in 2014, now in the table).

`fetch_yahoo_pit_fundamentals` applies the same rules with the share counts of Yahoo's statements, which are sometimes restated for later splits and sometimes not. Where they are, they settle nothing, and the capitalization before a split of an unusual ratio is too high by that ratio.

Three things this cannot repair:

- **Spin-offs in Europe.** Yahoo adjusts older prices for them (Siemens Energy, Daimler Truck) and lists nothing. The market value before such a spin-off is too low by the value that was handed out.
- **New shares in a merger.** They are counted from the next filing on.
- **Value ratios after a spin-off.** The market value drops on the day; the book value and the earnings on file still include the company that left, until the next report. Book-to-market of the parent is too high in between.

**Weights need a rule for the stocks without a count.** Free share counts start late and arrive one company at a time (Yahoo's statements reach back about four years; Berkshire Hathaway reports no single count at all). Weights that are the capitalisation where it is known and nothing elsewhere turn the weeks in which the first counts of a history arrive into an index of one stock. `cap_weight_basis(panel)` returns a positive number to weight by on every row: the capitalisation once at least half the universe (and three stocks) have one, the median of the known ones for a stock without, and 1.0 for every stock on the dates before. Use it for index weights and for the `weight_col` of `FactorRiskModel`; keep `mkt_cap` itself for the size and valuation factors, where a median is no measurement.

## Point-in-time universes

`PointInTimeUniverse` holds membership as half-open intervals `[start, end)` per asset. Members that left stay in the object.

```python
universe.members("2012-06-29")             # the index on that day
universe.ever_members("2010-01-01", "2020-12-31")   # request prices for all of these
universe.departed()                        # the names a survivor-only dataset is missing
universe.mask(panel.index)                 # boolean, aligned to a (date, ticker) panel
```

Three ways to build one:

- `fetch_sp500_universe(start="2000-01-01")` rolls today's S&P 500 back through Wikipedia's log of additions and removals. It reads two articles: "List of S&P 500 companies" for today's members and "Historical components of the S&P 500" for the log, which Wikipedia moved out of the list article. If neither page has a log it raises instead of returning today's members as the whole history.
- `EdgarClient.filer_universe(start, end)` lists every company filing annual or quarterly reports. A company is a member on date `t` when it filed a 10-K/10-Q in the 400 days before `t` and has not filed a Form 15 deregistration since. Both conditions look backwards only. Ids are CIK numbers; `universe.rename_ids(edgar.cik_to_ticker())` labels the ones that are listed today. The list includes trusts and shells as well as listed stocks: screen it with SIC codes or the `public_float` field, which exist for dead companies too, and never on whether a survivor-only price source has data.
- `PointInTimeUniverse.from_changes`, `.from_snapshots`, `.from_intervals` or `.read_csv` for your own records.

`PointInTimeUniverse.static([...])` wraps a plain ticker list. It is marked `survivor_only` and every loader warns about it.

The panel keeps rows from outside membership and flags them with `in_universe`, because signals usually need the price history from before a stock joined. Filter on the flag, or use `UniverseFilter` in a `Pipeline`, when forming portfolios.

## The survivorship audit

`audit_survivorship(panel, universe)` compares a price panel with the membership history:

| Finding | Meaning | Severity |
| :--- | :--- | :--- |
| `SURVIVOR-ONLY DATA` | No membership history, and every asset trades to the last date | high |
| `SURVIVOR-ONLY PRICES` | Point-in-time universe, but no departed member has a price | high |
| `NO DEPARTURES` | The universe never loses a member over several years | high |
| `PARTIAL SURVIVORSHIP BIAS` | Some departed members have no price | moderate or high |
| `INCOMPLETE PRICES` | Members lack prices on part of their membership dates | moderate or high |

Any finding raises a `SurvivorshipBiasWarning`. Pass `on_bias="raise"` to turn it into a `SurvivorshipBiasError` in pipelines that must not continue, or `on_bias="ignore"` for benchmark series. The report gives the per-date coverage (`report.coverage`), the missing ids and a plain-language summary, and is stored in `panel.attrs["survivorship"]`.

## Prices of delisted stocks

Yahoo Finance has no prices for a company that stopped trading. For the S&P 500 since 2010 that is 212 of the 322 companies that left the index. Tiingo and Massive keep them, and both give a free API key. Set the keys as environment variables; they are sent in a request header and never appear in a URL, a cache file or an error message.

| | Tiingo | Massive (formerly Polygon.io) |
| :--- | :--- | :--- |
| Environment variable | `TIINGO_API_KEY` | `MASSIVE_API_KEY` |
| History on the free plan | From the 1960s | The last two years |
| Free allowance | 50 requests an hour, 1,000 a day, 500 different symbols a month | 5 requests a minute |
| Delisted stocks | Kept. A ticker that was later reused serves only its latest holder | Kept, under the ticker of the time |
| Adjusted close | Splits and dividends | Splits only; the dividend adjustment is computed here |
| Also useful | A public file of every ticker with its first and last price date | Delisted tickers with their last trading day; the whole market for one day in one request |

```python
from factorlab.data.sources import delisting_aware_price_loader, fetch_sp500_universe, load_us_equity_panel

universe = fetch_sp500_universe(start="2015-01-01")
panel = load_us_equity_panel(universe, "2015-01-01", price_loader=delisting_aware_price_loader(universe))

panel.attrs["source_counts"]       # tickers from yahoo, tiingo, massive, and still missing
panel.attrs["price_sources"]       # {ticker: source}
panel.attrs["recycled_tickers"]    # ticker reused: no source could serve the old company
panel.attrs["name_mismatches"]     # {ticker: (name in the index, name at the source)}: another company, left out
panel.attrs["partial_tickers"]     # {ticker: share of its member days with a price}, where under 90%
panel.attrs["not_fetched"]         # left for the next run because Tiingo's allowance ran out
print(panel.attrs["survivorship"].summary())
```

`fetch_delisting_aware_prices` does the work. It asks Yahoo for everything, then Tiingo for the tickers Yahoo does not cover on the dates they were index members, then Massive for what is still missing. A ticker counts as covered when it has prices on at least 90% of the business days it was a member (`min_coverage`). Any price at all is not enough: Yahoo keeps one stale row, the last trading day, for a stock delisted in the last months. Where two sources have a ticker, the one with more of its member days is kept, and each ticker comes from one source for the whole window. All three are put on the same conventions (`close` restated for splits, `adj_close` for splits and dividends, `close * split_factor` the traded price); checked against Yahoo on Apple, Tiingo's close differs by more than 0.01% on one day in twelve years (30 September 2015, by 0.3%) and Massive's on none in two; the twelve-year total return from Tiingo's and Yahoo's `adj_close` is the same to the fourth digit.

**Keeping the wrong company out.** Exchanges hand a dead company's ticker to a new one, and a source asked for a ticker answers with whoever holds it today. Two checks keep the newcomer out. Both need a `PointInTimeUniverse`, and both are applied to Yahoo's answers as well as Tiingo's.

- **Dates.** `S` was Sprint until 2020 and is SentinelOne today. Every ticker is tied to the dates it was a member: a price series that only begins after the company left, or that resumes after a pause of more than 45 days, is another security and is dropped.
- **Names.** Dates say nothing when the newcomer brings a price history of its own. `KG` was King Pharmaceuticals until Pfizer bought it in 2011, and Yahoo answers with Kestrel Group, prices from 2010 included. `LSI` was LSI Corporation until Avago bought it in 2014, and Tiingo answers with Life Storage, which traded under another ticker through LSI's years. So for every ticker that has left the universe and still has prices, the company name the source gives is compared with `universe.metadata["name"]` (the S&P 500 universe takes it from Wikipedia's change log), and the ticker is dropped from that source when the two share nothing. `attrs["name_mismatches"]` lists what was dropped, with both names.

The name comparison (`names_agree`) is a screen, not proof. A company renamed after it left the index can fail it: Aimco is "Apartment Investment and Management Company" at Yahoo. Keep such a ticker with `aliases={"AIV": "AIV"}`; a ticker you list in `aliases` is taken at your word. `verify_names=False` switches the check off. It costs one request per ticker checked: at Yahoo about 110 for the S&P 500 since 2010, kept for a month; at Tiingo about 50 out of its hourly allowance, kept for good once the ticker is dead.

Without a universe neither check can be made, so pass one. `fetch_yfinance_prices` on its own applies neither. `fetch_delisting_aware_prices` works without API keys and applies both to Yahoo's answers.

**Tiingo's allowance.** `TiingoClient.availability(tickers, start, end, universe=universe)` reads Tiingo's public ticker file and says, without spending a request, which tickers it can serve, which it serves under another symbol and which were reused. One request then fetches a ticker's whole history. It is cached, for good once the ticker has stopped trading, so a ticker costs one request ever and a later backtest over other dates costs nothing. When the hourly allowance runs out the run continues with what it has, lists the rest in `attrs["not_fetched"]` and warns; running again an hour later picks up from the cache. The S&P 500 since 2010 needs about 200 Tiingo requests (150 price histories and 50 company names), four hours of allowance spread over as many runs.

**Bankruptcies.** A bankrupt company usually continues off-exchange under its ticker with a `Q` added, and Tiingo files the whole history under the new symbol: Silicon Valley Bank is `SIVBQ`. When a ticker is unknown, the same ticker with a `Q` is tried, provided it is a stock listed off the main exchanges with prices on the dates needed. The matches are reported in `attrs["ticker_aliases"]` and go through the name check. Other renames need `aliases={"FRC": "FRCB"}`.

**Rows after the last trade.** Tiingo goes on repeating the last price of some delisted stocks with a volume of zero: for a few days in most cases, for a year after Medco's takeover in 2012. `TiingoClient.daily` cuts the rows that follow the last day with a trade, so a stock's prices stop when it stopped trading.

**What Massive adds.** Two years is too short for a backtest, so Massive is the last resort: it serves the stocks whose ticker was reused within those two years (Ansys, `ANSS`, in the S&P 500), which Tiingo cannot. `MassiveClient.grouped_daily(date)` returns every US stock for one day in a single request and caches it for good. Calling it once per trading day builds a price history that keeps every stock whatever happens to it later, which no free source offers for the past. `MassiveClient.tickers(active=False)` lists delisted tickers with their last trading day.

### Measured coverage

S&P 500 members from Wikipedia's change log, 4 January 2010 to 11 December 2026, measured on 12 December 2026 with free keys and the default settings. 322 companies left the index in that period. A company is covered when it has prices on at least 90% of the business days it was a member, and partly covered when it has prices on fewer.

| Departed members (322) | Covered | Partly covered | No price |
| :--- | ---: | ---: | ---: |
| Yahoo Finance as it answers | 102 | 8 | 212 |
| Yahoo Finance after the name check | 97 | 7 | 218 |
| With Tiingo and Massive | 231 | 12 | 79 |

Averaged over days, the share of index members with a price goes from 83.8% to 95.0%: from 65.7% to 84.9% in 2010, 76.4% to 92.4% in 2015, 89.9% to 98.1% in 2020 and 97.3% to 100.0% in 2025.

**What the checks removed.** Of the 110 departed tickers Yahoo answers for, five are another company today (`KG`, `EP`, `SII`, `CPWR`, `GENZ`) and four are a single stale row (`AVB`, `EA`, `TECH`, `WBD`, all delisted in 2026; Tiingo has their full history). Tiingo files four tickers under another company (`LSI`, `MIL`, `CPWR`, `GENZ`). `AIV` is dropped at both by mistake, the one false alarm in about 160 names compared: `aliases={"AIV": "AIV"}` brings it back.

**The 79 without a price.** By year of departure: 42 of the 73 that left in 2010 to 2014, 28 of 123 in 2015 to 2019, 9 of 126 since 2020. Tiingo's ticker file does not have 33 of them, has 15 only on other dates and lists 24 under a later holder; 5 failed the name check and 2 came back empty (`MDP`, `NYX`). About ten of those it does not have are companies that only changed ticker and still trade (`ADS`, `FBHS`, `GPS`, `HFC`, `WLTW`): pass `aliases=` to `fetch_sp500_universe` for those.

**The 12 partly covered.** Tiingo's history is short for `BRCM`, `PCP`, `CVC`, `HOT`, `LLTC` and `HAR` (it starts on 4 January 2016) and for `DISCA`; `ANSS` comes from Massive's two years. `CPRI`, `DAY` and `UA` changed ticker while they were members, and their earlier prices sit under the old ticker. `SUN` is the one known error left in: 14 days of Sunoco LP under the ticker of Sunoco Inc, which the dates and the names both let through. `attrs["partial_tickers"]` lists these, and also current members whose ticker belonged to an earlier member (`DOW`, `DELL`, `CEG`, `SNDK`, `Q`): the membership history shows one ticker for two companies, and no source has the first.

**Cost.** 153 price requests and 48 descriptions at Tiingo, about four hours of free allowance, once: everything is kept in the cache. About 110 name lookups at Yahoo, a minute or two, once a month.

### What is still not covered

- **79 of the 322 departed S&P 500 members since 2010 (25%)**, and more before: reused tickers, and stocks delisted before Tiingo's coverage begins in earnest (Lehman Brothers, Bear Stearns and Enron have no prices). Results remain biased upwards by the missing names, by less than before. The audit states by how much.
- **What a holder received after the last trade.** A stock's prices stop on its last trading day. For a takeover the last price is close to the offer. For a bankruptcy that continued off-exchange, Tiingo's history contains the loss itself: Silicon Valley Bank closed at 267.83 on 8 March 2023, was halted at 106.04 and reopened below one dollar. For a company that simply vanished, nothing says what was recovered.
- **What the backtest does with a position whose prices have stopped** is decided by `BacktestEngine(max_stale_bars=..., delisting_return=...)`. The default write-off of 30% suits a failure and is far too harsh for a takeover, which is how most companies leave the S&P 500. `universe.metadata["removal_reason"]` holds Wikipedia's reason for each removal.
- **Identity.** Sources are queried by ticker. The dates and the names catch a reused ticker in the cases described above. They cannot settle a ticker that passed from one index member to another (the membership history then shows one ticker for two companies), and they cannot prove that two series are the same company.

## Markets other than the US

`factorlab.data.markets` describes a market as one `EquityMarket`: its stocks with sector and country, the benchmark fund, the funds behind each style factor, the source of the risk-free rate, the reporting lags, the currency of the accounts, the trading-calendar rule and the taxes on purchases. `US_LARGE_CAP` and `EUROZONE_LARGE_CAP` ship with the library and `get_market("eurozone")` finds them by name.

For the euro area the pieces are:

- **Risk-free rate.** `EcbClient().risk_free_rate(start, calendar=trading_days)` returns the euro short-term rate as a per-day return. Each day sees the latest rate published by then (a day's rate is published the next morning). Before 1 October 2019 it is EONIA minus 8.5 basis points. The rate was negative from 2014 to 2022 and is never clipped.
- **Prices.** Yahoo Finance serves the euro-area exchanges under suffixes (`.DE`, `.PA`, `.AS`, `.BR`, `.MC`, `.MI`, `.HE`). `fetch_yfinance_prices` works unchanged. The exchanges have different holidays, so a panel is ragged: decide what a trading day is (the example keeps days on which 75% of the stocks traded) and do not fill the missing bars.
- **Fundamentals.** No free source gives European accounts as first filed. Yahoo's statements cover four years, are restated, and are empty at the quarterly frequency for companies that report twice a year. The example lags them by 120 days (annual) and 90 days (interim).
- **Membership.** The stock list of `EUROZONE_LARGE_CAP` is the EURO STOXX 50 of 13 December 2026: survivors only, and the audit says so. A point-in-time list is not in the library yet.

`docs/eurozone_example.md` walks through the run built on these pieces.

## Limits of free data

- **Prices of dead companies.** Yahoo Finance drops most delisted stocks. Tiingo and Massive fill most of the gap, not all of it (see "Prices of delisted stocks"). `load_us_equity_panel(..., price_loader=my_loader)` accepts any function `loader(tickers, start, end)` returning a `(date, ticker)` panel with a `close` column, so another source can be plugged in.
- **Delisting returns.** Even with prices for dead companies, the last return (often a large loss) is missing unless the stock went on trading off-exchange. See Shumway (1997).
- **Tickers of dead companies.** The SEC's ticker file lists current tickers only. Dead companies are identified by CIK.
- **Reorganisations.** A restructuring that creates a new legal entity appears as one CIK ending and another starting.
- **SIC history.** EDGAR serves the SIC code on file today.
- **Share classes.** Companies with several share classes often report no single share count in XBRL. `mkt_cap` then falls back on the weighted average share count of the latest period, which can understate or miss a class.
- **XBRL coverage.** Structured fundamentals begin in 2009 for the largest companies and 2011 for all. Figures reported in a currency other than USD are skipped.
- **Wikipedia.** The change log is volunteer-maintained, reliable from about 2000, and uses the tickers of the time. Pass `aliases={"FB": "META"}` for renamed companies.
- **Ken French library.** Updated monthly with a one to two month lag, and historical values are revised.
- **FRED.** Both endpoints serve the latest vintage. That is exact for market rates and prices. Revised macro series need first-release data. The CSV endpoint (`fred.stlouisfed.org`) needs no key but does not answer from every cloud network; with a free key in `FRED_API_KEY` the client uses the API (`api.stlouisfed.org`) instead, and `FredClient(api_key="")` forces the CSV endpoint. The key travels as a query parameter only: it is not part of a cache file's name and is removed from error messages. The oil price (`DCOILWTICO`) is published about a week late and was negative on 20 April 2020; the broad dollar index (`DTWEXBGS`) is a noon rate. `macro_shocks` therefore treats a price that is not positive as missing, and the sensitivities use returns of five bars.

## Practicalities

- **SEC identification.** The SEC requires automated clients to send a `User-Agent` naming the caller. Pass `EdgarClient(user_agent="Your Name you@example.com")` or set `SEC_USER_AGENT`. There is no built-in default. Requests are limited to 8 per second (the SEC's ceiling is 10).
- **API keys.** `TIINGO_API_KEY` and `MASSIVE_API_KEY` (free accounts at tiingo.com and massive.com). Without them the layer works as before, on Yahoo alone. `FINRA_API_CLIENT_ID` and `FINRA_API_CLIENT_SECRET` for FINRA's query API.
- **Licences.** Tiingo's free data is for internal use and Massive's free plan for personal, non-professional use. Keep what you download in the local cache; do not commit it to a public repository.
- **Cache.** Downloads are cached in `~/.cache/factorlab` (override with `FACTORLAB_CACHE_DIR` or `cache_dir=`). Finished quarters of the filing index, the price history of a delisted stock and finished days of Massive's market file are kept permanently; company data is refreshed daily.
- **Reproducibility.** Yahoo re-adjusts history after each split and dividend, and the French library is revised. Save the panel with your results when they must be reproducible.
- **Tests.** `pytest tests/data` runs 158 offline tests on fixtures written in each service's real layout, plus 9 live checks against the services themselves that are skipped when a host is unreachable. The Tiingo and Massive checks are skipped unless their API keys are set.

## JKP Global Factor Data

`JkpClient` reads the factor returns of Jensen, Kelly and Pedersen (2023, *Journal of Finance*, "Is There a Replication Crisis in Finance?") from https://jkpfactors.com/data: long-short returns of 153 characteristics and of the 13 themes they cluster into (accruals, debt_issuance, investment, low_leverage, low_risk, momentum, profit_growth, profitability, quality, seasonality, size, short_term_reversal, value), plus the market, for 95 countries (93 in the paper) and five regions (world, world_ex_us, developed, emerging, frontier). Monthly and daily, with capped value (`vw_cap`, JKP's default), value (`vw`) or equal (`ew`) weights. Every euro-area market the Eurozone example uses (FRA, DEU, NLD, ITA, ESP, BEL, FIN, IRL, PRT, AUT) has its own files from the late 1980s; the US goes back to 1926.

- **Access and licence.** No account and no key. The data is licensed CC BY-NC 4.0: cite the paper, non-commercial use only, and do not redistribute the files in a public repository.
- **Files.** `https://data.jkpfactors.com/public/[{location}]_[{name}]_[{frequency}]_[{weighting}].zip` (brackets percent-encoded; a `.parquet` twin exists). `name` is a factor (`be_me`), a theme, `mkt`, `all_themes` or `all_factors`; the site's manifest is `public/availability.json` (`JkpClient().available_locations()`, `available_names(loc)`). Each zip holds one long CSV (`location,name,freq,weighting,...,date,ret`). The theme file of a country is under 0.2 MB zipped; the US `all_factors` file is 2.7 MB monthly and about 50 MB daily (a daily `all_themes` file is 1.7 MB for France, 4.4 MB for the US). A combination that is not published raises `DataNotFoundError` (a `DataSourceError`).
- **Units.** `ret` is a decimal USD return of a zero-cost portfolio, signed JKP's way (long the side the literature found to earn more, so `low_risk` is long low beta), hence already an excess return. `mkt` is the market return over the US T-bill. Euro-based users get USD returns: a long-short return is close to currency-neutral, the market series is not.
- **Latency and point in time.** The files are not updated month by month. One release rebuilds the whole history: the files online in December 2026 were built on 14 April 2026 (`attrs["file_date"]`), announced on 16 April 2026 and end in December 2025, so the newest month anyone could read in December 2026 was twelve months old. Every reader takes `as_of=` and drops the rows not available by then. Available means, by default, the release that first held the row (`JKP_RELEASES`; `jkp_available_from` computes the stamps). For a year with no release on record the stamp is 30 April of the following year, an assumption taken from the one release on record, and at the latest the build date of the file that was read. `publication_lag_bdays=n` replaces the releases with "month end plus n business days", which is the caller's own assumption: the old default of 1 let a signal read up to eleven months that were not public, and 70 business days still up to eight. Each download is also a revised vintage, not the data as first published. The latest months are usually missing: check `attrs["last_date"]`.
- **What the timing does to factor momentum.** On the files of April 2026 the sign rule on the 13 US themes (1965 to 2025) earns a Sharpe ratio of 0.54 when a month counts as known one business day after it ends, 0.28 with 70 business days and 0.16 (t 1.2) when the data arrives once a year. For the developed markets the figures are 0.66, 0.30 and 0.30 (t 1.8). `jkp_factor_momentum_prior` therefore returns NaN when the newest published month is more than `max_stale_months=6` months old: with one release a year the signal is on from the release until June. The long-run premia do not depend on the newest months and are not affected.

```python
from factorlab.data.sources import (
    FACTORLAB_THEME_TO_JKP, JkpClient, jkp_factor_momentum_prior, jkp_long_run_premia,
)

jkp = JkpClient()
themes = jkp.theme_returns("fra", as_of="2026-12-15")          # 480 x 13, 1986-01 .. 2025-12 (release of 16 April 2026)
value_factors = jkp.factor_returns("usa", factors=["be_me", "ni_me"], start="2000-01-01")
daily_mom = jkp.factor_returns("deu", factors="momentum", frequency="daily")

# Ehsani and Linnainmaa (2022): +1 / -1 by the sign of each theme's trailing 12-month return,
# using only months published by as_of ("vol_scaled" gives mean / std instead). In December the
# newest month is a year old, so the default answer is NaN; max_stale_months=None lifts the guard.
prior = jkp_factor_momentum_prior(themes, as_of="2026-12-15", lookback_months=12, min_months=6)

# Long-run annualised mean and Sharpe per theme, shrunk toward the cross-theme average with
# empirical-Bayes weights (or a fixed weight: shrink=0.5).
premia = jkp_long_run_premia(themes, as_of="2026-12-15")

# Country -> region, as in JKP's hierarchy: shrink each French theme toward the developed-market
# estimate of the same theme (the 13-theme cross-section of one country is a noisy prior).
developed = jkp_long_run_premia(jkp.theme_returns("developed", as_of="2026-12-15"), as_of="2026-12-15")
premia_fra = jkp_long_run_premia(themes, as_of="2026-12-15", target=developed)

# FactorLab theme -> JKP theme (None: no counterpart), e.g. to tilt a FactorLab factor by the prior.
FACTORLAB_THEME_TO_JKP["risk"]   # "low_risk"
```

`FACTORLAB_THEME_TO_JKP` follows JKP's own cluster membership: `issuance` maps to `value` (JKP put net share issuance and payout yields there; their `debt_issuance` theme is debt growth), `earnings` to `profit_growth` (standardised earnings and revenue surprises), `intangibles` (`organizational_capital`) to `quality`, and `volume`, `peers` and `filings` have no counterpart (JKP split turnover into `low_risk` and Amihud illiquidity into `size`). JKP themes are long the anomaly side, as FactorLab factors are once multiplied by their `sign` (`market_beta` has `sign=-1`, i.e. long low beta like `low_risk`), so a theme prior applies to signed FactorLab factors without a flip.

In the December 2026 vintage (monthly, `vw_cap`, `as_of="2026-12-15"`) the US file is 1200 months x 13 themes (1926-01 to 2025-12) and the French one 480 x 13 (1986-01 to 2025-12). The French single-country Sharpe ratios are noisy enough that the empirical-Bayes weights are close to 1 (almost full shrinkage to the prior), while the US weights are about 0.16: use `target=` for euro-area countries.

## Open Source Asset Pricing (Chen & Zimmermann)

`OpenAssetPricingClient` reads Chen and Zimmermann's (2022, *Critical Finance Review*, "Open Source Cross-Sectional Asset Pricing") replicated US anomaly dataset directly from Hugging Face (`https://huggingface.co/datasets/OpenSourceAP/CrossSection`, CRSP v2 CIZ release) with **no account or API key**:

- **`signal_doc(predictors_only=True)`**: `SignalDoc.csv` metadata for 212 replicated predictors (and 119 placebos when `predictors_only=False`), including original authors, publication year, economic category (`Cat.Economic`), and original-paper sign and t-statistic.
- **`long_short_returns(predictors=..., as_of=..., publication_lag_bdays=...)`**: monthly original-paper-signed long-short returns from `Portfolios/Full Sets OP/PredictorLSretWide.parquet`, converted from percentage points into decimal returns and filtered by `openap_available_from(dates)`.
- **Point in time.** The data comes out once a year and each release ends in December of the year before: the releases on record (`OPENAP_RELEASES`) are 2021.04, 2022.03, 2023.08, 2024.08, 2025.10 and 2026.10. A month therefore becomes public 4 to 20 months after it ends. By default every reader stamps a month with the end of the release month that first held it (months after the last release on record: 31 October of the following year). `publication_lag_bdays=n` replaces that with "month end plus n business days", the caller's own assumption. `openap_factor_momentum_prior` returns NaN when the newest published month is more than `max_stale_months=6` months old, which with these release dates is most of the time: read it as a research series, not as a live signal. Reading the Parquet file needs `pyarrow` (`pip install "factorlab[openap]"`).
- **`theme_returns(...)`, `openap_long_run_premia(...)`, `openap_factor_momentum_prior(...)`**: aggregates the 212 predictors into FactorLab's catalogue themes via `FACTORLAB_THEME_TO_OPENAP` and computes Empirical-Bayes shrunk Sharpe priors and 12-month volatility-scaled factor momentum tilts (wired into `examples/daily_alpha_forecast_and_portfolio.py --openap-prior`).

## Finnhub Free-Tier Consensus, Analyst & Insider Data

`FinnhubClient` (`FINNHUB_API_KEY`, free account at `https://finnhub.io/register` with **60 requests/minute**) adds three alpha signal families that SEC XBRL financial statements alone do not carry — Wall Street consensus expectations, analyst recommendation revisions, and aggregated SEC Form 4 insider buying — plus a third independent US live quote check (`/quote`):

- **Header-only authentication & rate limiting.** `FINNHUB_API_KEY` is sent strictly in the `X-Finnhub-Token` HTTP header (never in URLs, cache filenames, or error messages) under a sliding-window limiter (`55 calls / 60s`).
- **Append-only local `pit_archive`.** Finnhub's free `/stock/earnings` and `/stock/recommendation` endpoints serve rolling recent windows (while `/stock/insider-sentiment` serves 10+ years of monthly Form 4 aggregates). Every call merges fresh rows into `~/.cache/factorlab/finnhub/pit_archive/{kind}/{SYMBOL}.csv` without overwriting older periods, building a growing point-in-time local database automatically.
- **Strict point-in-time placement (`finnhub_pit_panel`).** Builds six `(date, ticker)` columns (`FINNHUB_PANEL_COLUMNS`: `finnhub_insider_mspr`, `finnhub_analyst_consensus`, `finnhub_analyst_revision`, `finnhub_analyst_dispersion`, `finnhub_analyst_breadth`, `finnhub_eps_surprise_pct`) with conservative causal availability lags and calendar-month windows: Form 4 monthly MSPR becomes usable `insider_lag_bdays=10` business days after month-end; monthly recommendation buckets `YYYY-MM-01` (including Diether-Malloy-Scherbina cross-analyst rating dispersion when `total_analysts >= 3` and bullish coverage breadth + revision) become usable `recommendation_lag_bdays=3` business days after `MonthEnd`; and quarterly EPS surprises become usable `earnings_lag_bdays=1` business day after the stock's matched SEC 8-K Item 2.02 `earnings_announcement` date in `[period + 12d, period + 120d]` (or `fallback_earnings_lag_days=90` calendar days after fiscal period-end when no announcement date is on file, preventing pre-announcement leakage).

## FINRA short selling data

Two datasets, for every US-listed security, departed companies included:

- **Short interest**: shares held short on two settlement dates a month, published on the 7th business day after. From 29 December 2017.
- **Daily short-sale volume**: shares sold short and all shares in the trades reported to FINRA's facilities. These are the off-exchange trades, about a third of the volume of a large stock, and not a position: a market maker that sells short to fill a buy order counts.

`FinraClient` reads the files on FINRA's website, whose terms restrict bulk and automated use. `FinraApiClient` reads FINRA's official query API and is the way to load a history:

```python
from factorlab.data.sources import FinraApiClient, finra_short_panel

client = FinraApiClient()                    # FINRA_API_CLIENT_ID and FINRA_API_CLIENT_SECRET
short = finra_short_panel(panel, client=client, follow_symbols=True)
panel = panel.join(short)                    # short_volume, short_total_volume, short_interest, ...
```

- **Credential.** A free "Public" credential from the API Console of FINRA Gateway. The secret is a password you choose yourself through a link that FINRA e-mails; the link expires after 24 hours and the password after a year.
- **History.** On 26 December 2026 the API held 216 short interest reports (29 December 2017 to 15 December 2026) and 251 days of short volume. The daily data is one rolling year: the oldest day disappears every day. The client keeps every answer on disk, so a store updated at least once a year grows into a longer history. `FinraApiClient(offline=True)` reads a copied store without a credential.
- **Symbols.** FINRA names a security by the symbol of the day. A panel that names a company's history with its latest ticker finds nothing before a change, or another company. `trace_finra_symbols` follows each company back through the reports, which carry the position of the report before: FB to META, Gardner Denver's `GDI` to Ingersoll Rand's `IR` in March 2020 while the old `IR` became `TT`.
- **Check it.** The trace can fail: FINRA carried the position of the letters `DOC` on when they passed from Physicians Realty to Healthpeak. `check_finra_symbols` compares FINRA's average daily volume with the panel's. On the S&P 500 members of 2018 to 2026 the ratio is 1.00 at the median, and the changes of nine companies had to be named by hand (`former_symbols`; the list is in `examples/short_selling_factors_real_prices.py`). With them every company that could be compared passes, and 99.97% of the member rows have short interest.
- **Terms.** FINRA's specific terms for equity data allow one's own non-commercial use and derived data, with FINRA named as the source. Do not commit the data.

What the five factors built on it are worth: `docs/short_selling_factors.md`.

## Insiders and investment managers (SEC)

Two sets of reports say who trades and who owns a stock. Both are free and need no key, only the contact line the SEC asks for (`SEC_USER_AGENT`).

```python
from factorlab.data.sources import (
    Sec13FClient, SecFailsClient, SecInsiderClient, fund_books, fund_ownership_panel, fund_ownership_table, insider_panel, match_cusips,
)

# insiders: 5 to 17 MB a quarter; start three years or more before the panel, to know who trades by habit
trades = SecInsiderClient().trades("2009-01-01", ciks=panel["cik"].dropna().unique())
panel = panel.join(insider_panel(panel, trades))           # insider_buys, insider_sales, insider_silent_sellers, insider_silent_buyers

# managers: Form 13F names a stock by its CUSIP, so the map comes first
cusips = match_cusips(SecFailsClient().fails("2013-01-01"), panel["close_unadj"])
filings, holdings = Sec13FClient().reports("2013-01-01", cusips=cusips["cusip"].unique())      # up to 110 MB a file, 3.2 GB in all
books = fund_books(filings, holdings, cusips, panel)
panel = panel.join(fund_ownership_panel(panel.index, fund_ownership_table(books)))      # fund_ownership, fund_conviction, ...
```

- **When a value is known.** A trade counts from the first session after the day it was filed. A quarter's holdings count from the first session after the reporting deadline (45 days after the quarter, moved past weekends and federal holidays). Reports after the deadline are left out. A corrected report filed by the deadline replaces the first one.
- **Which insiders.** Officers and directors, purchases and sales in the open market. Left out: insiders who traded in the same calendar month in each of the last three years, trades under a plan fixed in advance (Rule 10b5-1), and prices more than a factor of two away from that day's close (the forms are typed by hand). A trade that a fund, its manager and its director each report counts once. A company without any form in the files is missing, not quiet.
- **Share counts are checked against values.** Form 13F is typed by hand too: one manager "held" 43% of Nike at the end of 2014. `fund_books` keeps a position when its value and its number of shares agree with the stock's price within a factor of two. When they don't, it uses the one that fits what the manager held a quarter before, and drops the position when neither does; a report in which most positions stay doubtful is dropped whole. When all managers together hold more than 125% of a company, or a later number of shares outstanding is more than 15% higher without a split and brings the total closer to the quarter before, the number of shares outstanding is out of date (a merger paid in shares, a second share class); the number known at the deadline is used, or the stock is missing for the quarter. `books.counts` says how often each happened.
- **Not for the last weeks.** The SEC publishes both sets by the quarter. After the last quarter of the insider files the columns are missing, not zero, so a daily signal from insiders would need the single Form 4 filings, which the library doesn't read yet. The 13F file with a quarter's reports appears weeks after the deadline too, so a live run with these files trades later than a backtest, which counts a quarter from the day after the deadline. All reports are on EDGAR by then.
- **CUSIPs without a licence.** The fails-to-deliver files give CUSIP, symbol and the close of the day before. `match_cusips` compares that close with the panel's, day by day, and accepts a pair after five different prices agree to the cent and at least 70% of all days do. On the S&P 500 panel 730 of 732 tickers got their numbers this way, through every rename and merger.
- **Hedge funds without a list.** There is no free list of hedge funds, and one made of today's famous names would look ahead. `focused_managers` takes managers that hold 10 to 200 stocks and trade at least 20% of their book in an average quarter: 825 to 1,665 managers a quarter. Most well-known stock pickers are in it; the index houses and the large banks are not.
- **What is not there.** Short positions, swaps, cash and most foreign shares. The holdings are 45 to 135 days old when they are used.
- **A company that changed its SEC number.** After a merger or a new holding company, the earlier trades are filed under the former number. `insider_panel(former_ciks=...)` joins them; the list for the S&P 500 is in `examples/ownership_factors_real_prices.py`.

What the factors built on it are worth: `docs/ownership_factors.md`.

## Prices of US companies since July 2009, dead ones included (SEC)

A test outside the S&P 500 needs prices of small companies that went bankrupt or were taken over years ago. Yahoo has dropped them, Tiingo's free plan allows 500 tickers a month and Massive's two years. The SEC's fails-to-deliver files are free and give the closing price of every security with an open fail on that day, whatever became of it later. The library reads them from July 2009; older files are packed by the quarter and have no prices before April 2007.

```python
from factorlab.data.sources import (
    MassiveClient, SecFailsClient, SecInsiderClient, companies_of_cusips, company_prices,
)

fails = SecFailsClient().fails("2013-01-01")                           # date, cusip, symbol, name, price
issuers = SecInsiderClient().issuers("2011-10-01")                     # who used which ticker when, from the insiders' forms
companies = companies_of_cusips(fails, issuers)                        # cusip -> SEC number of the company, by ticker and name
massive = MassiveClient()                                              # splits and dividends of dead tickers too, on the free plan
tickers = fails.loc[fails["cusip"].isin(companies["cusip"]), "symbol"].unique()
prices = company_prices(fails, companies, splits=massive.splits(tickers), dividends=massive.dividends(tickers))
```

`prices` has one series per company: `close_unadj`, `close`, `adj_close`, `split_factor`, the `cusip` and `symbol` of the day, and `company`, the SEC number of the day, by which the fundamentals of `EdgarClient` are joined. From 2013 to 2026 it holds 12,163 companies, many of them tiny: leave out what you would not buy (a price of at least 5 dollars, enough holders in the 13F files) before you compute anything. The first run is long: 330 files from the SEC, and about 17,000 tickers at Massive take 350 calls, more than an hour at 5 calls a minute. Asking only for the tickers that pass your filter saves most of it. Pass all rows of `fails`, not only those of your companies: they show which fund or foreign company had a ticker before. The whole table needs about 5 GB of memory and 90 seconds.

- **How good the prices are.** On S&P 500 members they equal the known close to 0.1% on 99.8% of the days. For the 4,381 companies that still trade, the return of a quarter agrees with Yahoo's within 2% in 98% of the quarters and within 5% in 99.5% (prices of at least 1 dollar). The rest are mostly spin-offs.
- **Not every day.** A price exists only on days with a fail. A company of more than 300 million dollars has one on 42% of the days (the median company on 40%, one in ten on fewer than 14%), and since 2024 on about 30%. That is enough for monthly tests, not for daily ones. There is no volume.
- **The date is the settlement date.** Its price is the close of the session before. `company_prices` moves it there, by the calendar of the US exchanges unless you give `sessions`.
- **After a split the old price stays for up to three sessions**, until the trades from before the split have settled. The step is looked for in the prices. A reverse split brings a new security number and is taken there, unless the old number shows the new price already; stock dividends of up to 10% are taken on their day; a split in a pause of more than 20 sessions is taken after it. Any other split without a step is left out: 537 of 4,767, of which about 440 fall before the first or after the last price of the company. `.attrs["prices"]` counts them.
- **Splits that Massive's list lacks.** Among the shares above 20 dollars seven were found, three of them new class C shares handed out like a split. Without them the series loses a third to two thirds on that day. Add them by hand:

  ```python
  missing = pd.DataFrame(
      [("2013-12-30", "PZZA", 2.0), ("2014-02-10", "MGEE", 1.5), ("2014-04-03", "GOOG", 2.0),   # Papa John's, MGE Energy, Google
       ("2014-05-20", "BHB", 1.5), ("2014-07-10", "ALK", 2.0), ("2014-07-24", "LMCA", 3.0),     # Bar Harbor, Alaska Air, Liberty Media
       ("2015-05-15", "NYLD", 2.0)],                                                            # NRG Yield
      columns=["date", "ticker", "ratio"]).astype({"date": "datetime64[ns]"})
  splits = pd.concat([massive.splits(tickers), missing])
  ```
- **A bankruptcy ends a series.** The new shares go to the creditors. Arch Coal went from 0.05 to 67.70 dollars that way. Joined to the old ones, the new shares of 55 such companies make the average stock of this table earn 2.6% a month instead of 0.9%. When a new number costs more than three times as much as the old one and no listed split explains it, a new series starts (`"0001037676/2"`). That also happens after reverse splits that the list lacks or gives by half: FitLife exchanged 8,000 shares for one and that one for 800 on the same day in 2019, and the list has the 1:8000 only.
- **A crash stays in its series.** About 20 blank-check companies lost more than half between the last price under the old name and the first one after their merger. That loss is real, so a fall never starts a new series.
- **A company can change its SEC number** (Google to Alphabet, BlackRock in 2024). When another number takes over ticker and price within two weeks, the series goes on: 71 times from 2013 to 2026.
- **False prices.** Many new numbers open at 1.00 dollar, some for weeks, which nobody paid. These are left out, and so is a price more than 1.8 times away from two neighbours that agree with each other (1.4 times when it comes three times or more to the cent, 3 times below a dollar): 1,971 of 8.5 million. Of those that Yahoo can check, one in ten was a true jump that was gone at the next price. With 1.4 times for single prices it was one in two.
- **Shares with a class letter.** The SEC's files write `BRK.B` as `BRKB`. `company_prices` compares letters only, but a data source has to be asked for `BRK.B`.
- **One share class for the whole life of a company.** Without this rule dozens of series jump between classes. Give the dollars that Form 13F managers hold of each CUSIP as `size=` to keep the class that investors use.
- **Spin-offs and payouts look like losses.** No free list has them. In a monthly test on 2015 to 2026 (`docs/stock_picking_tests.md`) 48 had to be taken out by hand (Newcastle Investment -80% in November 2014, Home Loan Servicing Solutions -96% in April 2015, Equity Commonwealth -91% in December 2024).
- **A dividend of more than 10% of the price has to fit the prices.** The list has typing errors (5.05 instead of 0.05 dollars for Peapack-Gladstone in 2014). Such a dividend is moved to the fall that it explains, up to 40 sessions later, or left out when there is none (11 of 161,574).
- **A list can keep a company's dividends under its latest ticker.** Laclede took the ticker SR in 2016, and Massive has its dividends since 2013 under SR, which until 2015 was Standard Register, a share of 7 dollars. By ticker and day alone about 20 companies would get another one's dividends (LSI, Primo Water, TCF, Gannett) and the true owners none (Symantec, Tyco, ACE). `company_prices` gives such rows to the later user of the ticker when their amounts run on into its later dividends and the list shows no others of it in those years.
- **Dividends are not complete.** Massive has no dividends, or only the latest, for some companies that later disappeared (HollyFrontier, CoreSite): about 150 in that test. Of the companies that still trade about 125 lack them for years: Public Storage, Kimco, Welltower and KKR before 2022, Blackstone before 2019, MPLX and other partnerships altogether. That is 3% of the years in which they paid one.
- **The end of a company.** The series ends with the last price. After a takeover that is close to what was paid. After a bankruptcy the last price is often still too high (SVB Financial: 106 dollars), so set a delisting return for those.
- **Who is missing.** Companies whose insiders file nothing with the SEC: most foreign ones, and banks that report to their own supervisor (First Republic, Signature Bank). Also companies whose name in the files looks like no other (Wabtec for Westinghouse Air Brake); add such pairs to `companies` by hand.
- **Several share classes on the cover page.** The SEC's company facts leave out numbers that are stated per class, so Visa or Constellation Brands have no number of shares there and no market value (2% to 5% of companies with a price and enough holders).
