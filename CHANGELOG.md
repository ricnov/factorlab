# Changelog

<!--next-version-placeholder-->

## Unreleased

- `BacktestEngine`: delisting write-offs (`max_stale_bars`, `delisting_return`), point-in-time `tradable` column, `signal_lag`, `fill="next_open"`, ADV participation cap, minimum trade size, walk-forward refits (`refit_every`, `fit_window`), `strict` mode, recorded rebalance failures and optimizer warnings, optional `registry` logging. All options default to the previous behaviour.
- `BaseTransform.is_stateful` declaration; `PerTradeCommissionModel`; one-time warnings when cost models fall back to default inputs; `max_leverage` cap for volatility-targeted optimizers.
- `factorlab.factors.analysis`: `ic_decay`, `factor_portfolio_weights`, `net_factor_returns`, `cost_sensitivity`; `create_factor_tear_sheet` gains optional net-of-cost sections.
- `factorlab.research`: `TrialRegistry`, `effective_n_trials`, `expected_max_sharpe`, `deflated_sharpe_table`, `sharpe_difference_test`, `describe_backtest`. The Deflated Sharpe benchmark is simulated from the correlation between trials by default; the ONC, average-correlation and raw trial counts remain available (`examples/trial_count_calibration.py` compares them). `factor_param_grid_search` and `strategy_param_grid_search` accept a `registry` and log the return series of every grid point.
- `BacktestEngine.run_cpcv()`: Combinatorial Purged Cross-Validation of the whole strategy (`factorlab.backtesting.cpcv`). Fitted pipeline steps are retrained for every train/test split, the out-of-sample signals are stitched into complete paths and each path runs through the full simulation. Returns a `CPCVResult` with the per-path returns and the distribution of path Sharpe ratios. The default purge covers the label horizon, the signal lag and the holding period. `TrialRegistry.log_cpcv()` records the median-Sharpe path as one trial per configuration. `examples/strategy_cpcv_calibration.py` compares in-sample, walk-forward and CPCV estimates with a known truth.
- Fix: `describe_backtest` no longer includes the random `target_id` / `feature_id` of pipeline steps, which made every re-run of a pipeline with a `Target` or `Feature` step a new trial.
- Tests: engine realism, generic look-ahead test for the factor library, net-of-cost analysis, overfitting controls. GitHub Actions workflow.
- Fixed: `fetch_sp500_universe` failed with "layout has changed" because Wikipedia moved the log of index additions and removals from "List of S&P 500 companies" to the article "Historical components of the S&P 500". The log is now read from that article when the list has none; `read_sp500_tables` accepts the second page as `changes_html`.
- Fixed: `describe_backtest` included the random `feature_id` / `target_id` of library factors and targets in the fingerprint, so `TrialRegistry` counted every re-run of such a pipeline as a new trial.
- Performance: the `BacktestEngine` bar loop runs on NumPy arrays and builds pandas objects only on rebalance bars; cost models skip the pandas alignment when current and target weights share an index; `EqualWeighted` and `SignalWeighted` no longer clean the whole lookback window to list their assets. A 10-year daily backtest on 500 names is about 14 times faster with monthly rebalancing and 5 times faster with daily rebalancing, with unchanged results (`tests/test_engine_bar_loop.py`, `benchmarks/bench_backtest_engine.py`).

- Prices for delisted stocks: `TiingoClient` and `MassiveClient` (free API keys in `TIINGO_API_KEY` and `MASSIVE_API_KEY`), and `fetch_delisting_aware_prices` / `delisting_aware_price_loader`, which ask Yahoo first and the other two only for the stocks Yahoo no longer has. A ticker that was later reused by another company is detected from the membership dates and left without prices rather than filled with the wrong company. Measured on the S&P 500 since 2010: Yahoo alone has no price for 212 of 322 departed members; Tiingo lists 141 of those. See `docs/free_data_layer.md`.
- `HttpClient`: `rate_limit=(n, seconds)` for allowances stated per minute; `DataSourceError.status` carries the HTTP status; new `DataQuotaError`.
- Fixed: `fetch_sp500_universe` kept stray characters that Wikipedia leaves on some symbols (`"ITT |"`), producing ids no price source knows.

## v0.1.0 (05/10/2022)

- First release of `factorlab`!