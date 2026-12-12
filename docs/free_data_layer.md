# Free equity data layer

`factorlab.data.sources` builds an equity research panel from public sources that need no API key, and `factorlab.data.universe` keeps that panel honest about survivorship bias. This page explains the rules the layer follows and the limits it cannot remove.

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
| FRED | `FredClient` | Treasury yields, risk-free rate | Not applicable |
| Yahoo Finance | `fetch_yfinance_prices` | Daily prices, dividends, splits | **Survivors only** |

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

`market_cap` first restates the reported share count for the splits that happened after the share count's own date, which puts price and shares on the same basis. The result equals traded price times shares outstanding on every date and uses nothing that was unknown that day. `fetch_yfinance_prices` downloads through today and adds `split_factor` so that `close * split_factor` is the price that actually traded.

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

## Limits of free data

- **Prices of dead companies.** Yahoo Finance drops most delisted stocks. The universe and the fundamentals are survivorship-free; the prices are not. `load_us_equity_panel(..., price_loader=my_loader)` accepts any function `loader(tickers, start, end)` returning a `(date, ticker)` panel with a `close` column, so a source that keeps delisted stocks can be plugged in.
- **Delisting returns.** Even with prices for dead companies, the last return (often a large loss) is frequently missing. See Shumway (1997).
- **Tickers of dead companies.** The SEC's ticker file lists current tickers only. Dead companies are identified by CIK.
- **Reorganisations.** A restructuring that creates a new legal entity appears as one CIK ending and another starting.
- **SIC history.** EDGAR serves the SIC code on file today.
- **Share classes.** Companies with several share classes often report no single share count in XBRL. `mkt_cap` then falls back on the weighted average share count of the latest period, which can understate or miss a class.
- **XBRL coverage.** Structured fundamentals begin in 2009 for the largest companies and 2011 for all. Figures reported in a currency other than USD are skipped.
- **Wikipedia.** The change log is volunteer-maintained, reliable from about 2000, and uses the tickers of the time. Pass `aliases={"FB": "META"}` for renamed companies.
- **Ken French library.** Updated monthly with a one to two month lag, and historical values are revised.
- **FRED.** The CSV endpoint serves the latest vintage. That is exact for market rates. Revised macro series need first-release data.

## Practicalities

- **SEC identification.** The SEC requires automated clients to send a `User-Agent` naming the caller. Pass `EdgarClient(user_agent="Your Name you@example.com")` or set `SEC_USER_AGENT`. There is no built-in default. Requests are limited to 8 per second (the SEC's ceiling is 10).
- **Cache.** Downloads are cached in `~/.cache/factorlab` (override with `FACTORLAB_CACHE_DIR` or `cache_dir=`). Finished quarters of the filing index are kept permanently; company data is refreshed daily.
- **Reproducibility.** Yahoo re-adjusts history after each split and dividend, and the French library is revised. Save the panel with your results when they must be reproducible.
- **Tests.** `pytest tests/data` runs 81 offline tests on fixtures written in each service's real layout, plus 7 live checks against the services themselves that are skipped when a host is unreachable.
