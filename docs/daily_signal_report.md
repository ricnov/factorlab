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
```

What `daily_alpha_forecast_and_portfolio.py` adds on top of the signal monitor:

1. **Multi-statement point-in-time accounting (`fetch_yahoo_pit_fundamentals` or `EdgarClient`)**: 35 balance-sheet, income-statement, and cash-flow concepts (plus earnings announcement dates and fiscal period timestamps), with positive cash-outflow normalization, quarterly & semi-annual European IFRS TTM aggregation, and IAS 21 FX translation (period-end FX for instants, trailing period-average FX for flows).
2. **Full 85-factor `EQUITY_FACTORS` catalogue**: computes every available factor (~80 on Yahoo panels, all 85 with SEC EDGAR: 8 styles, 57 published SOTA, and 20 novel FactorLab hypotheses) and carries scores across up to 3 single-exchange holiday bars.
3. **Barra-style `FactorRiskModel` + online regime scaling**: wide 15-style `style_characteristics`, `fold_thin_groups` industries, Eurozone country factors, Eigenfactor adjustment, 21-day volatility regime, and causal `StatisticalJumpModel` + `turbulence_index` risk budget scaling.
4. **Multi-horizon & high-complexity ML walk-forward combinations & calibrated `%` forecasts**: combines `equal_weight_composite`, `factor_momentum_composite`, `walk_forward_combination` (Ridge and `HistGradientBoostingRegressor`), `IPCA` (Kelly, Pruitt & Su 2019 *JFE*, `horizon=23` purged), `RandomFourierFeaturesRidge` (Kelly, Malamud & Zhou 2024 *JF*, `horizon=23` purged), and `principal_portfolios(..., singular_value_weighted=True)` at `5d`, `21d`, and `63d`, then maps scores into expected active returns (`%`) via Empirical-Bayes Newey-West shrunk OOS IC $\times$ stock specific volatility $\hat{\sigma}_{\text{spec},i}\sqrt{h}$, compared directly against each stock's round-trip spread + FTT hurdle.
5. **Dual portfolio construction, Euler risk attribution, order blotter & optional walk-forward validation**: solves both `ConstrainedMeanVarianceOptimizer` (asymmetric `buy_cost` with 40 bps FR / 20 bps IT & ES FTT and `sell_cost`, simultaneous sector & country active bounds, tracking-error cap) and `GarleanuPedersenOptimizer` (multi-horizon `sleeve_decays` aim portfolio and closed-form Riccati partial trade rate), decomposes total & active risk via `FactorRiskModel.decompose` (per-asset Euler risk shares summing to `100.0%` + systematic vs specific variance shares + Ledoit-Wolf `qis_covariance` cross-check), optionally runs causal `BacktestEngine` + `PSR`/`DSR`/`MinTRL`/`CPCV` validation (`--backtest`, `--cpcv`), and writes `latest.html`, `latest_forecasts.csv`, `latest_orders.csv`, `whats_new.md`, `latest.json`, and `signal_state.json`.
