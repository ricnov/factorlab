# Daily signal report

The equities example can be run once a day. Each run downloads prices through today, recomputes
the factors and the stock ranking, compares itself with the previous run, and writes one HTML page
that starts with **what is new**.

```bash
python examples/equities_etf_end_to_end_yfinance.py --daily
open factorlab_reports/latest.html
```

A daily run takes about half a minute for the 20 default stocks. It runs the data, factor, signal
and risk stages only; the machine-learning, backtest and chart stages are for the full run
(without `--daily`), which also writes the report when `--report-dir` is given.

The same report exists for the Eurozone: the 50 EURO STOXX 50 members in euro, with the euro
short-term rate from the ECB. It takes about a minute and keeps its own history.

```bash
python examples/equities_etf_end_to_end_eurozone.py --daily      # or: ...yfinance.py --market eurozone --daily
open factorlab_reports_eurozone/latest.html
```

`docs/eurozone_example.md` explains what differs in that market (several exchanges and holiday
calendars, negative rates, half-yearly accounts, accounts in dollars, purchase taxes).

| Option | Meaning |
|---|---|
| `--market NAME` | `us` (default) or `eurozone` |
| `--daily` | Daily mode: data, factors, signals, regimes and the report |
| `--report-dir DIR` | Where the report and its history go (default with `--daily`: `./factorlab_reports`, or `./factorlab_reports_eurozone` for the Eurozone). One folder per market |
| `--score NAME` | Column the stocks are ranked on: `composite_alpha` (default), `blended_alpha`, `signal`, or any factor |
| `--tickers A,B,C` | Replace the market's default stocks |
| `--cache-dir DIR` | Keep the day's download, so a second run on the same day does not download again |
| `--fundamentals` | `auto` (EDGAR when `SEC_USER_AGENT` is set, Yahoo statements otherwise), `edgar`, `yfinance`. The Eurozone always uses Yahoo statements |
| `--offline` | Simulated market, no network. The report is marked as simulated on every page |

## What the run writes

| File | Content |
|---|---|
| `latest.html` | The report: one self-contained page (charts embedded), safe to email or archive |
| `signals_<date>.html` | The same page, kept per signal date |
| `whats_new.md` | The "what is new" section as text, for a terminal, an email or a chat message |
| `latest.json` | The run's numbers (evidence table, ranking, changes, predicted risk) for other programs |
| `signal_state.json` | One summary per signal date. This file is what lets tomorrow's run say what changed. Keep it |

## How to read the page

**What is new** comes first and uses four labels.

| Label | Meaning |
|---|---|
| WARNING | The data needs attention before the numbers do: simulated data, a survivor-only universe, prices that did not refresh, history that was revised |
| NEW | Something changed since the previous run: a factor started or stopped passing, a stock entered or left the long or short group, the market regime changed, the predicted risk of the long-short portfolio moved by more than a quarter |
| WATCH | A factor passes on its whole history but its recent information coefficient has the opposite sign |
| NOTE | Context: first run, groups unchanged, current regime, predicted risk of the long-short portfolio |

**Evidence for each factor** tests every factor, the six style sleeves and the three combined
signals against the returns that followed.

- The information coefficient (IC) is the rank correlation, on each day, between the factor and the
  return over the next 21 trading days.
- Only returns that have fully played out are used, so the last 21 trading days of signals are
  never scored. A report for today therefore says nothing about how today's signal will do.
- Returns over 21 days overlap from one day to the next, so the t-statistic uses a Newey-West
  standard error with 20 lags and a Student's t with (number of days / 21) - 1 degrees of freedom.
- About fifty factors are tested at once, so some would look significant by luck. The q-value is
  the Benjamini-Yekutieli false discovery rate, which holds under any dependence between the
  tests. A factor **passes** when its q-value is at most 0.10.
- "Recent IC" is the mean over the last 252 scored days. "Runs in a row" is the number of
  consecutive daily runs with the same verdict.

**Today's signal** lists the long group (top fifth by score) and the short group (bottom fifth)
with each stock's score, its rank, the places it moved up or down over 1, 5 and 21 trading days,
and the style sleeves behind the score. A heatmap puts each stock's score next to its sleeves, and
a second chart shows the stocks whose score moved most since the previous day.

**Risk of the long-short portfolio** takes the long group and the short group of today's signal,
each equally weighted, and gives the volatility that the factor risk model of Stage 7 predicts for
that portfolio: a forecast for the next day, stated per year.

- The first table splits the predicted variance into its sources: market, sectors, countries,
  styles and stock-specific risk. The shares sum to 100%, and a negative share means that the
  exposure offsets other risk.
- The second table lists the factors that add most or offset most, with the portfolio's exposure
  to each: for a style in standard deviations of that style across stocks, for a sector or a
  country the net weight held in it.
- The two sides are equal in size, so the market factor contributes nothing. What is left is the
  point of the section: the smaller the stock-specific share, the more the position is a bet on
  a few common factors (momentum, beta, one sector) and the less it is spread over stocks.
- A NEW line appears when the predicted volatility rose or fell by more than a quarter since the
  previous run.
- When an exchange is closed (Milan on 15 August), its stocks keep their place in the model with
  their latest exposures, so the figure still covers the whole portfolio. If the model has no
  forecast for a held stock on the day, the report uses the latest of the five dates before on
  which every stock has one, and says which.

The model is sized to the universe: twenty stocks carry the market and five styles, fifty stocks
in several countries about four sectors, five countries and eight styles (README, section 7.1).
When no model can be fitted (fewer than six stocks, too short a history) or the stage fails on a
daily run, the report is written without this section and the data notes say why.

**How the signal has predicted** plots the score's own IC day by day, with its rolling mean and
its cumulative sum. A cumulative line that keeps rising is a signal that keeps working; a flat
stretch is a signal that has stopped.

**Strategy built on the signal** shows what trading the score would have earned, net of costs:
top fifth minus bottom fifth, held 21 days in overlapping cohorts, traded one bar after the signal,
10 basis points one way.

**Market regime** shades the stress periods of the online statistical jump model on the market's
benchmark fund (SPY, or the EURO STOXX 50 fund), with the fund's 21-day volatility underneath.

**Recent runs** lists the last runs from the state file, so a factor that flickers in and out is
visible.

## What the report cannot tell you

- **The evidence is in-sample.** The test asks whether a factor predicted returns over the
  history in the panel. It does not correct for the choices made while building the factor
  library. For a strategy you intend to trade, use `BacktestEngine.run_cpcv`, the `TrialRegistry`
  and the Deflated Sharpe ratio.
- **A daily check is a sequence of tests.** Looking every day gives a factor many chances to
  cross the line once. Treat a factor that has passed for one run as a candidate, and look at
  "Runs in a row".
- **The default universe is 20 large companies chosen today.** They are survivors, which flatters
  every factor, and the report says so on every run. With 20 names each day's IC is noisy, so only
  strong and persistent effects can pass. `factorlab.data.sources.load_us_equity_panel` builds a
  point-in-time S&P 500 panel (see the free data layer guide).
- **Past signals are revised.** Adjusted prices change after dividends and splits, and Yahoo
  statements are restated. Each run stores the scores it saw; the next run recomputes them and
  warns when they differ by more than 0.10. The stored scores are the ones that were known at the
  time.
- **Yahoo fundamentals cover about four years and carry a fixed 60-day lag.** Set
  `SEC_USER_AGENT="Your Name you@example.com"` to use SEC EDGAR filings keyed on their filing date.
- **The predicted risk is a forecast for a normal day.** On US prices the model's one-day
  forecasts for portfolios of 20 and 50 stocks were within 9% of calibrated over three and over
  nine years (README, section 7.1), but no forecast of this kind holds through a crash (section 7.5),
  and a volatility says nothing about the size of the worst days.
- **The Eurozone universe is today's EURO STOXX 50**, applied to the whole history: the same
  survivor bias, stated on every run. Its fundamentals are Yahoo statements only, taken as public
  120 days after a fiscal year and 90 days after an interim period. A stock whose exchange is
  closed on a trading day (Milan on 15 August) keeps the scores of its latest bar in the report,
  and a note names it.

## Run it every day

### On your machine (cron)

```cron
# 23:30 on weekdays, after the US close in Europe
30 23 * * 1-5  cd /path/to/factorlab && .venv/bin/python examples/equities_etf_end_to_end_yfinance.py --daily --report-dir "$HOME/factorlab_reports" >> "$HOME/factorlab_reports/run.log" 2>&1
# 18:45 Central European Time on weekdays, an hour after the European close
45 18 * * 1-5  cd /path/to/factorlab && .venv/bin/python examples/equities_etf_end_to_end_eurozone.py --daily --report-dir "$HOME/factorlab_reports_eurozone" >> "$HOME/factorlab_reports_eurozone/run.log" 2>&1
```

Running twice on the same day is safe: the second run replaces the first, and both compare
themselves with the last earlier signal date.

### On GitHub Actions

`.github/workflows/daily-signals.yml` runs the daily mode from Monday to Friday, once for each
market after its close: the Eurozone at 17:45 UTC and the US at 22:30 UTC. It also runs on demand
from the Actions tab ("Run workflow", with the market and optional tickers and score).

- The "what is new" text is shown on the run's summary page.
- The full signal-monitor report is attached to the run as the artifact `daily-signal-report` (US) or
  `daily-signal-report-eurozone` (kept 90 days), and the parallel `alpha-portfolio` job runs
  `examples/daily_alpha_forecast_and_portfolio.py` on `us_50` ($100,000) or `eurozone` (€250,000) and
  uploads `daily-alpha-portfolio` / `daily-alpha-portfolio-eurozone` (HTML dashboard, calibrated `%`
  return forecasts CSV, and whole-share order blotter CSV).
- The `alpha-portfolio` job carries two hypothetical portfolios per market from run to run with
  `--paper` (see "Paper portfolio" below): the index with tilts (`benchmark_relative`, the artifact
  names above) and the concentrated long-only portfolio (`long_only`, artifacts
  `daily-alpha-portfolio-long-only` / `daily-alpha-portfolio-eurozone-long-only`). Each ledger
  (`paper_portfolio.json`) travels in the Actions cache; when the cache has none, the job takes it
  from the newest artifact of an earlier run before it starts a new one.
- Optional repository secrets used by the `alpha-portfolio` job when present: `FINNHUB_API_KEY`,
  `TIINGO_API_KEY`, `MASSIVE_API_KEY` (a key saved only in a cloud development environment is not
  visible to GitHub Actions).
- The history file travels from run to run in the Actions cache. Each market has its own, and a
  manual run with its own tickers or score gets a separate one, so it cannot disturb the scheduled
  history. GitHub removes a cache that has not been used for seven days; the next run then starts
  a new history and says "First run".
- GitHub disables scheduled workflows in a repository with no activity for 60 days. Re-enable it
  from the Actions tab.
- Optional: add a repository secret named `SEC_USER_AGENT` (`Your Name you@example.com`) to use
  EDGAR fundamentals. Without it the run uses Yahoo's statements.

## Replay an earlier day

`run_signal_monitor_stage(..., as_of="2026-11-20")` rebuilds the report as it would have been on
that day from today's panel: rows after that day are dropped and returns that had not been
realised by then are ignored. The test `test_the_daily_run_compares_each_day_with_the_one_before`
checks that the replay reproduces the long group and the scores of the run made on the day, and
`test_the_daily_run_on_a_day_milan_is_closed` does the same for a Eurozone day on which one
exchange was closed.

## Use it on your own panel

The example is one caller. The monitor works on any `(date, asset)` panel of factor columns.

```python
from factorlab.research import (
    build_signal_report, load_signal_state, previous_summary, write_signal_report,
)

state = load_signal_state("reports/signal_state.json")
report = build_signal_report(
    panel[factor_columns],            # every column is tested
    panel["fwd_ret_21"],              # return over the next 21 days, NaN where not yet realised
    score="composite_alpha",          # column the assets are ranked on
    horizon=21,
    components=["momentum", "value"], # shown next to each asset's score
    previous=previous_summary(state, as_of=None),
    risk_model=model,                 # optional: a fitted factorlab.risk.FactorRiskModel on the same assets
)
print(report.to_markdown())
if report.has_news:
    ...                               # send whats_new.md wherever you read alerts
write_signal_report(report, "reports")
```

The pieces are available on their own: `factor_evidence` (IC, HAC t-statistic, q-value),
`signal_snapshot` and `signal_changes` (ranking and group changes), `long_short_weights` and
`signal_risk` (the long-short portfolio of a snapshot and its predicted risk by source),
`benjamini_yekutieli`, `describe_regime`, and `factorlab.visualization.HtmlReport` for
self-contained pages.

## Charts

`factorlab.visualization` has 14 research charts next to the six general ones. Each returns
`(fig, ax)` or `(fig, axes)`.

| Function | Shows |
|---|---|
| `plot_drawdown` | Underwater curves: how far each strategy sits below its previous peak |
| `plot_rolling_sharpe` | Rolling annualised Sharpe ratio per strategy |
| `plot_return_distribution` | Histogram of returns with value-at-risk and expected shortfall, against a normal curve |
| `plot_ic_series` | Each date's IC with its rolling mean, and the cumulative IC |
| `plot_ic_decay` | Mean IC by forecast horizon |
| `plot_quantile_returns` | Mean return of each quantile portfolio, and the growth of one unit invested in each |
| `plot_factor_evidence` | One bar per factor ranked by t-statistic, the ones passing the multiple-testing check picked out |
| `plot_signal_heatmap` | Signed scores, one row per asset and one column per signal |
| `plot_signal_changes` | The assets whose signal moved most between two dates |
| `plot_weights_history` | Stacked portfolio weights through time, small holdings summed into "Other" |
| `plot_risk_contributions` | Share of portfolio risk by asset or factor |
| `plot_correlation_matrix` | Correlation heatmap on a fixed scale, optionally clustered |
| `plot_regime_timeline` | A price with stress periods shaded, and the indicator behind the flag |
| `plot_strategy_tearsheet` | One page: headline numbers, growth against a benchmark, drawdown, rolling Sharpe, monthly returns |

The full example run writes 20 PNG files to `--output-dir`; the last one is the predicted risk of the
long-short portfolio by factor.

## Full daily alpha forecasting and portfolio construction (`examples/daily_alpha_forecast_and_portfolio.py`)

When you want calibrated `%` expected active return forecasts across multiple horizons (`5d`, `21d`, `63d`, and annualized), fundamental risk-model covariance forecasts, Euler risk decomposition, tax-/cost-aware target weights, a whole-share `BUY` / `SELL` order blotter for a real capital amount or existing holdings file, and optional walk-forward historical backtesting (`--backtest`, `--cpcv`), run `examples/daily_alpha_forecast_and_portfolio.py`:

```bash
# US 50-stock 11-sector leaders, $100,000 benchmark-relative portfolio
python examples/daily_alpha_forecast_and_portfolio.py --market us_50 --capital 100000

# Eurozone EURO STOXX 50, €250,000 FTT-aware dynamic Gârleanu-Pedersen portfolio + walk-forward backtest
python examples/daily_alpha_forecast_and_portfolio.py --market eurozone --capital 250000 --backtest

# Rebalance from an existing holdings CSV (ticker,shares or ticker,weight)
python examples/daily_alpha_forecast_and_portfolio.py --market us_50 \
    --portfolio-mode benchmark_relative --holdings my_holdings.csv --capital 150000

# Offline deterministic smoke test (no network required)
python examples/daily_alpha_forecast_and_portfolio.py --market eurozone --offline

# Top picks for one private account in euro at FinecoBank: US and euro-area shares and ETFs in one ranking, all fees and taxes
python examples/daily_alpha_forecast_and_portfolio.py --account fineco --holdings my_account.csv
```

The last command is a mode of its own, described in [A private account in euro](private_account.md). The rest of this
page is about one portfolio in one market.

What `daily_alpha_forecast_and_portfolio.py` adds on top of the signal monitor:

1. **Multi-statement point-in-time accounting (`fetch_yahoo_pit_fundamentals` or `EdgarClient`)**: 35 balance-sheet, income-statement, and cash-flow concepts (plus earnings announcement dates and fiscal period timestamps), with positive cash-outflow normalization, quarterly & semi-annual European IFRS TTM aggregation, and IAS 21 FX translation (period-end FX for instants, trailing period-average FX for flows).
2. **Full 132-factor `EQUITY_FACTORS` catalogue (+ optional US Finnhub PIT signals)**: computes every available factor (~127 on Yahoo panels, all 132 with SEC EDGAR: 8 styles, 88 published SOTA, and 36 novel FactorLab hypotheses, plus up to 6 Finnhub consensus/analyst/Form 4 insider columns when `FINNHUB_API_KEY` is set) and carries scores across up to 3 single-exchange holiday bars.
3. **Barra-style `FactorRiskModel` + online regime scaling**: a model sized to the universe by `size_factor_structure` (one free parameter per three stocks: the market, the industries and Eurozone countries with five stocks, then the `style_characteristics` that are known and last a month; 6 parameters for the 20 US stocks, about 16 for 50), Eigenfactor adjustment, 21-day volatility regime, and causal 5-year `StatisticalJumpModel` + `turbulence_index` risk budget scaling.
4. **Multi-horizon, macro-residual ML, trade-canceling Cost-Aware SDF & Nonlinear RFF SDF combinations & calibrated `%` forecasts**: trains supervised models on strictly date-by-date causal macro-residual returns (stripping Market + lagged CAPM Beta + Sector + Country variance after Paleologo 2025), combining `cost_aware_sdf_combination` (Kozak, Nagel & Santosh 2020; DeMiguel et al. 2020; Ehsani & Linnainmaa 2022), `nonlinear_rff_sdf_combination` (Didisheim et al. 2024; Jensen et al. 2024 *RFS*), `equal_weight_composite`, `factor_momentum_composite`, `walk_forward_combination` (Ridge and `HistGradientBoostingRegressor`), `IPCA` (Kelly, Pruitt & Su 2019 *JFE*, `horizon=23` purged), `RandomFourierFeaturesRidge` (Kelly, Malamud & Zhou 2024 *JF*, `horizon=23` purged), `principal_portfolios(..., singular_value_weighted=True)`, and optional causal Jensen-Kelly-Pedersen (2023) global theme priors (`--jkp-prior`) and Chen-Zimmermann Open Source Asset Pricing US theme priors (`--openap-prior`) at `5d`, `21d`, and `63d`, then maps scores into expected active returns (`%`) via Empirical-Bayes Newey-West shrunk OOS IC $\times$ stock specific volatility $\hat{\sigma}_{\text{spec},i}\sqrt{h}$, alongside cross-model epistemic disagreement `alpha_se_1d_bps` and round-trip spread + FTT hurdles.
5. **Dual portfolio construction, Ceria-Stubbs / Markowitz++ alpha-uncertainty SOCP, Euler risk attribution, order blotter & optional walk-forward validation**: solves both `ConstrainedMeanVarianceOptimizer` (asymmetric `buy_cost` with 40 bps FR / 20 bps IT & ES FTT and `sell_cost`, Ceria & Stubbs 2006 / Boyd et al. 2024 net-zero ellipsoidal `alpha_uncertainty` SOCP cone, simultaneous sector & country active bounds, tracking-error cap) and `GarleanuPedersenOptimizer` (causal Empirical-Bayes AR(1) `estimate_sleeve_decays` aim portfolio and closed-form Riccati partial trade rate), decomposes total & active risk via `FactorRiskModel.decompose` (per-asset Euler risk shares summing to `100.0%` + systematic vs specific variance shares + Ledoit-Wolf `qis_covariance` cross-check), optionally runs causal `BacktestEngine` + `PSR`/`DSR`/`MinTRL`/`CPCV` validation (`--backtest`, `--cpcv`), and writes `latest.html`, `latest_forecasts.csv`, `latest_orders.csv`, `orders_<as_of>.md`, `whats_new.md`, `latest.json`, and `signal_state.json`.

### Running your own portfolio (Windows PowerShell)

This section walks through a small personal account from start to finish: EUR 2,500 in Eurozone stocks long-only, or a US account. It covers setup, the daily loop and how to read the broker ticket list. The script produces suggestions only. It never sends orders anywhere. You place every order yourself.

#### 1. One-time setup

```powershell
# from the folder you cloned factorlab into
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip
pip install -e .
```

The API keys are optional. Without them the script uses Yahoo Finance only. With them it can fill US tickers that Yahoo lacks (for example S&P 500 names that were later delisted), cross-check the latest prices, and use SEC EDGAR fundamentals.

```powershell
# permanent (new terminals pick these up; the current one does not)
setx TIINGO_API_KEY  "your-tiingo-token"
setx MASSIVE_API_KEY "your-massive-key"
setx SEC_USER_AGENT  "Your Name your.email@example.com"

# current terminal only
$env:TIINGO_API_KEY  = "your-tiingo-token"
$env:MASSIVE_API_KEY = "your-massive-key"
$env:SEC_USER_AGENT  = "Your Name your.email@example.com"
```

Tiingo's free plan allows about 50 requests per hour, 1,000 per day and 500 distinct symbols per month. The script caps new Tiingo downloads at `--max-tiingo-requests` (default 40) per run, and cached tickers don't count against that. Massive's free plan allows 5 calls per minute and holds about 2 years of history. Both sources cover **US listings only**, so Eurozone runs always use Yahoo.

#### 2. Your holdings file

Copy [`examples/my_holdings_template.csv`](../examples/my_holdings_template.csv) and fill in your broker positions:

```csv
ticker,shares
ALV.DE,2
SAN.MC,40
ENEL.MI,25
SAP.DE,1
CASH,1234.56
```

* Use Yahoo tickers (`ALV.DE`, `SAN.MC`, `AAPL`). Fractional share counts are fine.
* The `CASH` row holds your uninvested broker cash in the account currency. When it is present (and the file has positive account NAV), the account value is `positions at the last close + CASH`, and that value **replaces `--capital`**. `CASH_USD`, `CASH_EUR`, `EUR` and `CASH_BALANCE` work as row names too (`USD` is left for the ProShares Ultra Semiconductors ETF).
* Excel exports from European locales also parse: `;` separator, decimal comma, UTF-8 BOM. A `ticker,weight` file or a JSON `{"AAPL": 10, "CASH": 500}` works as well.
* Positions that drop out of the universe are sold. Their rows appear in the order list with reason `exit`.

#### 3. Daily commands

```powershell
# Eurozone, EUR 2,500, long-only, at most 15 names, whole shares
python examples\daily_alpha_forecast_and_portfolio.py --market eurozone --start 2020-01-01 `
    --capital 2500 --portfolio-mode long_only --max-names 15 --no-trade-band 0.005 `
    --report-dir reports\ez --cache-dir cache --quiet

# The next day (and every day after): feed your actual positions + cash back in
python examples\daily_alpha_forecast_and_portfolio.py --market eurozone --start 2020-01-01 `
    --holdings my_holdings.csv --portfolio-mode long_only --max-names 15 --no-trade-band 0.005 `
    --report-dir reports\ez --cache-dir cache --quiet

# US: 50 leaders, or point-in-time S&P 500 membership with delisted names filled from Tiingo/Massive
python examples\daily_alpha_forecast_and_portfolio.py --market us_50 --start 2020-01-01 `
    --holdings my_us_holdings.csv --portfolio-mode long_only --max-names 20 `
    --report-dir reports\us --cache-dir cache --quiet
python examples\daily_alpha_forecast_and_portfolio.py --market us_50 --universe sp500_pit `
    --start 2020-01-01 --capital 25000 --portfolio-mode long_only --max-names 25 `
    --report-dir reports\us_pit --cache-dir cache --quiet
```

```powershell
# No money in yet: let the script keep a hypothetical portfolio and follow it day by day
python examples\daily_alpha_forecast_and_portfolio.py --market eurozone --start 2020-01-01 `
    --capital 25000 --portfolio-mode long_only --max-names 15 --paper `
    --report-dir reports\ez_paper --cache-dir cache --quiet
```

Run the script after the close (Europe after about 18:00 CET, US after about 22:30 CET). Its signals use the latest **closed** bar. Then place the orders the next morning. When your broker shows the fills, update `my_holdings.csv`, including the new `CASH`, before the next run.

On EUR 2,500 with whole shares, a few expensive names (ASML, Rheinmetall and so on) may be impossible to buy. The order logic shrinks or skips them and spends the stranded cash on the next-best affordable targets within budget, so the cash left over is usually below the price of one share. If your broker supports fractional shares, `--fractional` lets you hold the exact target weights.

#### 4. Reading `orders_<date>.md`

Every run writes `orders_<as_of>.md` next to `latest.html`. The dashboard links to it, and `whats_new.md` mentions it. The file is the ticket list to work through at your broker:

* **Header**: account value, cash before → estimated cash after, number of trades, one-way turnover, minimum order size and the no-trade band.
* **Warnings**: read these first. They cover simulated data, a non-calm volatility regime, **REVIEW** flags, survivorship-bias notes, price-source fallbacks, tickers with missing prices and negative estimated cash.
* **`## 1. SELL orders (execute first)`**, then **`## 2. BUY orders`**. Sell first so the buys are funded. Each row shows ticker, name, shares, a **limit price** suggestion (last close −0.3% for sells, +0.3% for buys; change it with your own judgement), estimated value, estimated cost (spread/commission plus the French/Italian/Spanish FTT on buys where modelled) and the reason (alpha z-score and rank, or `exit`).
* **REVIEW**: on live US runs with a key set, the latest Yahoo close of up to 15 of the largest orders is compared with Tiingo/Massive. If they differ by more than 2%, the order is marked `REVIEW` in `latest_orders.csv`, `orders_<date>.md`, `whats_new.md` and `latest.json["data_quality"]`. Check the price yourself before you trade it. A frequent harmless cause is Yahoo serving an intraday bar for today.
* **Band-skipped**: trades below the no-trade band, or whose expected 21-day alpha does not cover the round-trip cost, are listed separately. Those positions stay as they are.

#### 5. Schedule it (Task Scheduler)

Save the daily command as `run_daily.ps1` in the repo folder:

```powershell
Set-Location "C:\Users\you\factorlab"
.\.venv\Scripts\Activate.ps1
python examples\daily_alpha_forecast_and_portfolio.py --market eurozone --start 2020-01-01 `
    --holdings my_holdings.csv --portfolio-mode long_only --max-names 15 --no-trade-band 0.005 `
    --report-dir reports\ez --cache-dir cache --quiet *>> reports\ez\run.log
```

Then register it to run on weekdays at 18:45:

```powershell
$action  = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -File C:\Users\you\factorlab\run_daily.ps1"
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At 18:45
Register-ScheduledTask -TaskName "FactorLab daily EZ" -Action $action -Trigger $trigger
# or, classic: schtasks /Create /SC WEEKLY /D MON,TUE,WED,THU,FRI /ST 18:45 /TN "FactorLab daily EZ" /TR "powershell -NoProfile -ExecutionPolicy Bypass -File C:\Users\you\factorlab\run_daily.ps1"
```

Variables set with `setx` are visible to scheduled tasks that run as your user.

#### 6. Price-source and order flags

| Flag | Default | Effect |
|---|---|---|
| `--price-source {auto,yahoo,delisting_aware}` | `auto` | `auto`: Yahoo. On live US runs with `TIINGO_API_KEY` / `MASSIVE_API_KEY` set, tickers that Yahoo lacks or covers thinly (delisted `sp500_pit` members such as SIVB, FRC, SBNY) are filled from Tiingo, then Massive. The data is converted to Yahoo conventions (`Close` split-adjusted, `Adj Close` total-return, `Dividends`, `Stock Splits`), so dividend yield and split handling stay consistent. Point-in-time membership windows are checked. `yahoo`: Yahoo only. `delisting_aware`: like `auto`, but warns when no key is set. Offline/synthetic runs never touch the network. The source is part of the cache key. |
| `--max-tiingo-requests N` | 40 | Cap on new Tiingo downloads per run. Names over the cap are listed as `not_fetched`. |
| `--max-massive-requests N` | 10 | Cap on tickers fetched from Massive per run. |
| `--no-price-check` | off | Skips the cross-source check (more than 2% discrepancy → REVIEW). |
| `--jkp-prior` | off | Tilts cross-sectional theme composites by causal point-in-time Jensen-Kelly-Pedersen (2023) global theme priors (`usa` for US, `developed` for Eurozone; no API key required, CC BY-NC 4.0 non-commercial license). |
| `--market-vol {default,garch,gjr,none}` | `default` | Market-factor volatility forecast in `FactorRiskModel` (`garch` / `gjr` enable expanding out-of-sample GARCH(1,1) / GJR-GARCH scaling per the Barra Risk Model Handbook; `default` follows `FactorRiskModel`'s library default). |
| `--max-names N` | none | Keeps only the N highest-priority target positions and re-solves the constrained portfolio within that support. Recommended for small accounts. |
| `--no-trade-band X` | 0 | Skips trades with \|Δw\| < X (fraction of NAV, e.g. `0.005`), or whose expected 21-day alpha gain is below the round-trip cost. In-band holdings are kept. Exits of names leaving the universe or outside `--max-names`, and buys that deploy idle cash in a long-only book, are exempt from freezing / the alpha hurdle. |
| `--fractional` | off | Fractional share quantities (4 decimals), if your broker supports them. |
| `--min-order V` | `max(10, min(150, 0.5% of NAV), 0.15% of NAV)` | Minimum order value in account currency. |
| `--holdings PATH` | none | Current positions, with an optional `CASH` row (see above). |
| `--paper` | off | Keeps a hypothetical portfolio in `<report-dir>/paper_portfolio.json` and starts each run from its positions (see "Paper portfolio" below). `--capital` only funds a new ledger. Not with `--holdings`. |
| `--commission-bps B` | 2 (US), 5 (Eurozone) | Broker commission in basis points of the trade value. It enters the cost-aware combiners, both optimizers, the order sheet and `--backtest`. |
| `--min-commission V` | 1.00 (US), 3.00 (Eurozone) | Broker's minimum commission per order, in account currency. Each order is charged `max(V, rate x value)`; the cash budget and the alpha hurdle of `--no-trade-band` use the same amount, and unless `--min-order` is given no order is sent on which the minimum is more than 1% of the value (so no order under 100 x V). `0` switches it off. |
| `--ic-prior {sceptical,literature}` | `sceptical` | Belief the measured out-of-sample IC is shrunk toward (see "Forecast calibration" below). |
| `--long-only-guard {evidence,sign,off}` | `evidence` | Which stocks `--portfolio-mode long_only` may not open a position in (see "Long-only bar" below). |

#### 7. Forecast calibration, sizing guide and paper portfolio

**Forecast calibration (`--ic-prior`).** A score becomes a return forecast through
`E[r] = IC x specific volatility x sqrt(horizon) x z-score`, so the IC decides how large every forecast,
every target weight and every order is. The script measures each combined signal's IC out of sample
and shrinks it for its sampling error (`weight = tau^2 / (tau^2 + se^2)` with `tau = 0.025`). Forward
returns of neighbouring days overlap, so the standard error counts every autocovariance up to the
horizon in full (Hansen & Hodrick 1980); Newey-West weights understate it by 10% to 18% on such a
series, which gave the record too much weight. What the IC shrinks toward is the prior:

* `sceptical` (default): zero. A signal has no skill until its own record shows it, which is the
  reading of the replication literature for an untested signal (Harvey, Liu & Zhu 2016; McLean &
  Pontiff 2016; Hou, Xue & Zhang 2020). A shrunk IC of zero or less switches the forecast off: it is
  never turned into a forecast of the opposite sign. With every horizon at zero the target is the
  lowest-active-risk portfolio the limits allow.
* `literature`: the IC of published composite signals (0.020 at 5 days, 0.028 at 21, 0.035 at 63) with
  a floor of 0.005. This was the behaviour before; it produces forecasts even where the measured IC is
  negative, so keep it for demonstrations.

The report states the measured IC, its t-statistic, the weight its record carries and the IC used
("Forecast calibration" under "What Is New"); `latest.json["calibration"]` holds the same numbers.

**Sizing guide.** The line "Sizing guide (Treynor-Black)" answers how much of an account the stock
portfolio deserves next to the index fund. For a portfolio with expected active return `alpha` (net of
trading costs), market beta `beta` and residual variance `s2` against an index with premium `ERP`
(4.5% a year) and variance `v`, Treynor & Black (1973) give the Sharpe-maximising share
`w0 / (1 + (1 - beta) w0)` with `w0 = (alpha / s2) / (ERP / v)`, held between 0 and 1. Trading costs
are the target's weighted round-trip cost times a yearly one-way turnover, 100% until the paper
portfolio has 60 invested days and its own turnover is used. The guide does not change the orders,
which are sized for the whole capital; `latest.json["sizing_guide"]` carries the inputs.

**Long-only limits.** `--portfolio-mode long_only` caps each name (`min(15%, max(6%, 2.5 / n))`), each
sector (30%) and country (40%), and holds the style-beta exposure within 0.25 of a reference. The
exposure is a z-score against the cap-weighted universe, so the index sits at zero; where the per-name
cap keeps the portfolio from holding a concentrated index (seven stocks are over 60% of `us_50`) the
reference is the lowest-active-risk portfolio under the same caps, and the report says so. Any limit
the optimizer still has to give way on is listed as a warning: a target built that way follows the
limits more than the forecasts.

**Long-only bar (`--long-only-guard`).** A long-only portfolio cannot short the stock it likes least;
the strongest view it can express is to leave the stock out, and for a large index member that is a
large bet. A limit of that kind takes the same active risk whether the signal's IC is 0.03 or 0.002,
where theory sizes active risk in proportion to skill (Grinold & Kahn 2000) and every hard limit
lowers the share of the skill that reaches the portfolio (Clarke, de Silva & Thorley 2002). The flag
sets which stocks may not be bought:

* `evidence` (default): a stock whose forecast lies more than one standard error below zero. The
  ratio is `t = m z / sqrt(z^2 s^2 + m^2 d^2)`, with `m` the IC used, `s` its posterior standard
  deviation (`sqrt(weight) x se` of the calibration above), `z` the stock's composite score and `d`
  the standard deviation of that score across the combined models. Its size never exceeds `m / s`:
  no forecast is more certain than the record of the signal behind it, so a signal within one
  standard error of no skill bars nothing, and the number of barred stocks grows with the record.
* `sign`: every stock with a forecast or score of zero or less, whatever its size. This was the
  behaviour before.
* `off`: no stock. The optimizer alone trades forecast against active risk.

A stock already held is never barred (the optimizer sells it at its own pace, with the costs
counted), and no stock is barred unless those left can fill the caps: enough names, four sectors and,
in a market of several countries, three countries. Live runs on prices of 23 Dec 2026, composite IC
used +0.011 (US) and +0.023 (Eurozone):

| Market | Rule | Barred (share of index) | Tracking error | Beta | Expected active return | Return per unit of tracking error |
|---|---|---|---|---|---|---|
| `us_50` | `sign` | 26 stocks (72%) | 14.05% | 0.62 | +0.72% a year | 0.052 |
| `us_50` | `evidence` | none | 4.13% | 0.92 | +0.24% a year | 0.059 |
| Eurozone | `sign` | 22 stocks (41%) | 4.62% | 0.99 | +0.98% a year | 0.213 |
| Eurozone | `evidence` | 6 stocks (8%) | 3.63% | 1.00 | +0.83% a year | 0.228 |

Under `sign` the US portfolio was a low-beta portfolio whose shape came from the bar; under `evidence`
it stays near the index and tilts toward the forecasts in proportion to what the signal has shown.
The expected return is smaller because the risk taken is smaller; per unit of tracking error it is
higher in both markets. `latest.json["long_only_guard"]` lists the rule, the barred stocks and their
index weight, the report states them under "What Is New", and `latest_forecasts.csv` carries each
stock's ratio as `forecast_t`.

**Paper portfolio (`--paper`).** A run without holdings builds a fresh portfolio from cash every day,
which shows nothing about how the forecasts and the risk numbers hold up. With `--paper` the report
folder keeps a ledger, `paper_portfolio.json`, and each run:

1. fills the previous run's orders at the close of the next trading day, charging the commission (and
   its minimum), the half-spread and the purchase tax; sells first, and a buy that no longer fits the
   cash is cut to what the cash buys;
2. credits cash dividends on the ex-date, rescales the shares after a split, and marks every day since
   the last run to market;
3. compares the account with a benchmark account that put the same capital into the index fund at the
   close of the first fills (it pays no costs, so the comparison leans against the paper portfolio);
4. starts today's optimisation and order sheet from the ledger's positions and cash;
5. stores today's scores, the IC the run assumed and the predicted volatility and tracking error of the
   holdings.

The section "Paper Portfolio" of the dashboard then shows the value of both accounts, realised against
predicted volatility and tracking error, the bias statistic (standard deviation of daily returns
divided by the volatility predicted the day before; 1 means calibrated, and the report warns when it
leaves the 95% band `1 +/- sqrt(2 / days)`), turnover, costs, dividends, and the realised rank IC of
the stored forecasts once 5 and 21 trading days have passed, next to the IC the runs assumed.
Under 60 invested days the numbers are a log, not evidence: the standard error of a yearly return is
the yearly volatility divided by the square root of the years observed.

**Evidence that may be read every day.** A record that is looked at daily needs tests that stay valid
under daily reading: a t-statistic or a 95% band checked every day is passed by chance sooner or
later (42% of ten-year records with no skill, in a simulation). The paper portfolio therefore keeps
series that are new information each day and tests them by betting (`factorlab.research.anytime`,
guide: `anytime_valid_evidence.md`):

* "Forecast check": every day each score vector stored on the previous 21 trading days is turned into
  a portfolio, long the stocks it favours and short those it disfavours with no market exposure, and
  that portfolio's return on the day alone is measured in units of its own recent volatility. The
  line gives the evidence against "these portfolios earn nothing" as odds; 20 to 1 is the 5% level and
  holds whenever it is read. Next to it: the Sharpe ratio so far with a band valid on every day at
  once, the Sharpe ratio the forecasts claim, and how many years a record needs to reach 20 to 1 if
  the forecasts are right (`5.99 / SR^2`: 24 years at a Sharpe ratio of 0.5, which is what the
  forecasts of the two 50-stock universes claim). The live record of a small universe can warn, it
  cannot prove, and the report says so. A warning appears when the band lies wholly below what the
  forecasts claim. The check is on returns and not on the daily rank IC, which is shown beside it: on
  four years of out-of-sample history of both markets the rank IC counted calm days and wide days
  alike and stood two to three times above what the scores earned (the guide has the table).
* The same odds for the account itself: its daily return over the benchmark's, in units of the
  tracking error predicted the day before, with the information ratio and its band.
* "Risk check": the day's return and active return divided by the volatility and tracking error
  predicted the day before. The warning that risk is under-predicted now comes from this test (about
  100 days to flag a volatility 30% above the forecasts) and no longer from the band of the bias
  statistic, which is shown for information.

`latest.json["paper_portfolio"]["evidence"]` carries the numbers (`skill`, `active`, `risk_total`,
`risk_active`); the ledger keeps the daily observations under `evidence`.

**The same check on the forecast history ("Forecast history check").** A new ledger has no record, so
every run also replays the check on the out-of-sample history of the composite score that the run
itself produced (walk-forward: every model was trained on earlier data only). Each past day is scored
as the paper portfolio scores a live day, with the same function
(`factorlab.research.paper_portfolio.replay_evidence`); it needs no `--paper` and at least 120
out-of-sample days. The line and the dashboard table "Forecast Evidence on the Out-of-Sample History"
give the odds, the Sharpe ratio of the scores' long-short portfolio with its band, the Sharpe ratio
that forecasts of today's size claim, the years a daily record needs, the mean daily rank IC for
comparison, and the return of that portfolio by fifth of days sorted by how far stocks moved apart on
the day (calm to wide). On the live histories of 22 December 2026 (about 1,080 days from September
2022):

| | Eurozone 50 | US 50 |
|---|---|---|
| Odds that the scores earn money | 2.7 to 1 | 1.0 to 1 |
| Sharpe ratio of the long-short portfolio (band) | +0.75 (-0.8 to +2.4) | +0.30 (-1.2 to +1.9) |
| Sharpe ratio the forecasts claim | +0.47 | +0.44 |
| Return by fifth of days, calm to wide (bp a day) | +6.4, +10.0, +9.0, -1.9, -1.8 | +5.2, +12.0, -3.1, +4.2, -13.3 |

Read it for two things. First, where the money is made and lost: in both markets the scores earn on
calm and ordinary days and give it back on the days when stocks move furthest apart, so a good run in
a calm market says less than it seems. Second, whether the size of the forecasts is in line with what
the scores earned; the line warns when the band lies wholly below the claim. Do not read it as a
track record. It is a backtest of today's code on today's universe (survivors, where the universe is
a current member list), the code was written with this history in view, and the IC that sizes the
forecasts was measured on the same days, so agreement between claim and record is expected and proves
nothing. The live paper record is the only evidence that accumulates honestly, and it starts at zero.
`latest.json["history_evidence"]` carries `skill` (same fields as the paper portfolio's),
`by_dispersion` (five rows: `n`, `dispersion`, `ret`, `rank_ic`), `wide_fifth_ret` and
`other_days_ret`.

Limits: fills are at the close (no limit-price logic, no partial fills for liquidity), dividends are
credited gross on the ex-date, short positions pay no borrow fee in the ledger, and the ledger cannot
be rewound (a run dated before its last mark needs another `--report-dir`). The functions live in
`factorlab.research.paper_portfolio` and work on any panel.

New outputs:

* `paper_portfolio.json`, `paper_portfolio_history.csv` (with `--paper`): the ledger and the daily value of both accounts.
* `latest.json`: `calibration`, `commission`, `sizing_guide`, `relaxed_constraints`, `long_only_no_view`, `long_only_guard`, `paper_portfolio`, `history_evidence`.
* `latest_forecasts.csv`: new column `forecast_t` (standard errors between the composite forecast and zero).
* `orders_<as_of>.md`: the broker ticket list.
* `latest_orders.csv`: new columns `limit_price`, `rank`, `reason`, `status` (`OK` / `REVIEW`, empty for `HOLD`), `review_reason`.
* `latest.json`: new keys
  * `price_source`: `mode`, `reason`, per-ticker `price_sources`, `source_counts`, `recovered`, `recovered_delisted`, `not_fetched`, `name_mismatches`, `warnings`.
  * `data_quality`: cross-source `checked`, `compared`, `flags`, `unverified`, `errors`, `skipped_reason`.
  * `order_controls`: `max_names`, `max_names_dropped`, `no_trade_band_pct`, `fractional`, `min_order_value`, `limit_buffer_bps`.
  * `review_orders`.
  * `jkp_prior`.
  * `orders_md`.
* Blotter summary: `cash_before` / `cash_after`.

#### 8. Forecast intervals, execution columns and tax lots

**The 21-day composite.** The 21-day sleeve blends ten combinations with fixed weights. Since 30 December
2026 one of them is `wf_imp_sdf_21d` (`implementable_sdf_combination`, 8% of the sleeve, taken from the
cost-aware SDF, the RFF SDF, the ridge and the trees), and the catalogue has 156 factors, of which 133
enter the fitted combinations on a Yahoo-only Eurozone panel. Every forecast, pick and order depends on the sleeve, so a change
of its weights starts a new record: the evidence a paper portfolio had gathered belongs to the signal
before the change. On the 50 Eurozone stocks from 2021 to 2026 the 21-day rank IC was 0.030 before and
0.034 after, a difference of 0.9 standard errors, and the eight highest-ranked stocks earned the same.

**Forecast intervals.** `latest_forecasts.csv` carries `conformal_low_21d_pct`, `conformal_high_21d_pct`
and `conformal_half_width_21d_pct`: a band around `exp_active_21d_pct` meant to hold the stock's 21-day
return against the average stock four times in five (`AdaptiveConformalAlpha`, after Gibbs & Candès
2021). The half width is a multiplier times the stock's volatility against the average stock over the
last 63 days; the multiplier is the quantile that gave 80% on the 21-day returns that are already
known, and only those. With an IC of a few hundredths the forecast moves the centre of the band by a
fraction of a percent and the band is several percent wide on either side: it is a statement about
risk, and the honest reading of a forecast of +0.2% with a band from -9% to +9% (a typical Eurozone
large cap) is that the stock may do either. `latest.json["conformal_diagnostics"]` gives the multiplier and the share of past bands that
held their outcome. The band changes no weight and no order.

**Execution columns.** `latest_orders.csv` carries, for every order, `adv_20d` (median daily turnover
of the last 20 sessions, in the market's currency), `pct_adv` (the order as a percentage of it),
`pred_impact_bps` (half the stock's daily specific volatility times the square root of that share),
`urgency` (`HIGH` when the 5-day score agrees strongly with the order or the stock leaves the
portfolio, `LOW` when it disagrees) and `exec_style`. The style names are those of an institutional
desk (`PASSIVE_LIMIT`, `IS_ADAPTIVE`, `TWAP_FULL_DAY` from 1% of the daily turnover, `VWAP_MULTI_DAY`
from 5%). For a private account every order is far below 1%, and the two styles that remain mean: a
limit order at the price of the order sheet, or, for `IS_ADAPTIVE`, an order to fill today. The columns
do not change the orders.

**Tax lots (`--tax-lots lots.csv`).** Columns `ticker, shares, cost_basis, acquired_date` and
optionally `lot_id`; `cost_basis` is per share. Without `--holdings` the lots are the account's
positions, `--capital` is the whole account value and what the lots do not cover counts as cash. In the `long_only` and `benchmark_relative` modes the target then comes from
`TaxAwarePortfolioOptimizer` (Moehle, Kochenderfer, Boyd & Ang 2021) under the same limits as the
ordinary target, and `latest_tax_lot_disposals.csv` names the lots to sell with their gain and tax;
`latest.json["tax_summary"]` adds the totals. Three things to know before using it:

* The rules are those of a US taxable account and the script passes no others: 37% on lots held up to
  a year, 20% on older lots, the 30-day wash sale, and lots sold one by one. They are applied in every
  market, also to a Eurozone run. An Italian account under the *regime amministrato* is taxed at 26%
  whatever the holding period, on the average cost of all purchases of the security, so there is no lot
  to choose; losses offset later gains on shares for four years and never the gain of an ETF; there is
  no wash-sale rule. For that reason `--account fineco` refuses the option.
* The limits per stock, sector and country stay hard. A position above the limit per stock is cut to
  it whatever the tax: the optimizer only decides which lots to take and what to do with the room the
  limits leave.
* The lot list is in the optimizer's fractions of a share, the order sheet in whole shares: sell the
  number of the order sheet, from the lots in the order of the list.

`--tax-lots` does not go with `--paper`.

#### 9. Days of results

**What the risk figures leave out.** The risk model of the page takes every day alike, so a share's
specific risk is an average over its ordinary days and the four days a year on which it reports. On
the day of its results a share moves three to five times its ordinary amount (Beaver 1968; Patton &
Verardo 2012). Measured on the script's own panels from 2021 to 2026, index members only: over 12,233
release days of the S&P 500 with the Nasdaq-100 the move was 4.0 times what the model expected of any
day, and over 842 release days of the 50 Eurozone shares 2.7 times. With the calendar in the model
the two figures are 1.01 and 1.07 (1 is right), and dates drawn at random change nothing.

**What the run adds.** After Stage 3 the same model is fitted a second time with the calendar
(`FactorRiskModel(event_col=...)`, about five seconds for 50 shares). From it come

- two columns of `latest_forecasts.csv`: `ordinary_day_vol_pct` and `release_day_vol_pct`, the
  share's daily move apart from its market and sector (one standard deviation) on an ordinary day and
  on the day of its results;
- a status line "Days of results" with the check above for today's panel;
- for every share the portfolio holds after the orders and that reports within 10 days, a warning in
  the status and on the order sheet, such as "ASML.AS reports earnings on 2027-01-27: on such a day
  the share has moved about 4.6% up or down apart from its market and sector, against 1.1% on an
  ordinary day. At 5% of the portfolio that is 0.23% of it, about 230 EUR."; later dates within 45
  days go on one line;
- `latest.json["release_risk"]`: the multiple of variance by place in the release window (0 the day
  of the results, 1 the day after), the check, and the dates ahead.

The figure is one standard deviation: about two release days in three stay inside it, one in twenty
goes beyond twice that. It is the share's own part, and what the market does that day comes on top.

**Where the dates come from.** Past dates are the panel's `earnings_announcement` column (for US
shares the 8-K filings with item 2.02 at SEC EDGAR, for Eurozone shares Yahoo's earnings dates), set
on the first session on which the results could be traded. Dates ahead come from Yahoo's calendar, in
live runs, for the 40 largest positions; a company that reports after the close moves on the next
session. A share without a past date in the data gets the multiple of the other shares, and its
sentence says so. When the release days of a panel move less than twice the variance of an ordinary
day (simulated data, or a calendar that is wrong), the status line says so and no figure per share is
given.

**What it does not change.** No forecast, weight or order reads the calendar. The forecasts are sized
with each share's specific volatility (`IC x volatility x score`), so a risk model that quadruples a
share's risk on the eve of its results would quadruple its forecast too. Moving the portfolio's risk
model to the calendar is a change of the signal and needs its own test on the paper record first.
